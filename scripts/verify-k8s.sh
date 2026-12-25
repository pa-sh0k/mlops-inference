#!/usr/bin/env bash
# Deploy k8s/ into a temporary namespace of the current cluster and check it the way an
# operator would: replicas, networking, configuration, storage, probes, rollout and
# rollback, autoscaling, and the feature database. The namespace is deleted at the end.
#
#   scripts/verify-k8s.sh                 (KEEP=1 keeps the namespace)
#
# Needs kubectl, curl and python3. Exits non-zero if any check fails.
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
NS="${NS:-inference-verify-$(date +%s)}"
SECOND_IMAGE="${SECOND_IMAGE:-ghcr.io/pa-sh0k/mlops-inference:1.2.0}"
LOAD_RPS="${LOAD_RPS:-100}"
WORK="$(mktemp -d)"
forward_pid=""
failures=0

k() { kubectl -n "$NS" "$@"; }

stop_forward() {
    if [[ -n "$forward_pid" ]]; then
        kill "$forward_pid" 2>/dev/null
        wait "$forward_pid" 2>/dev/null
        forward_pid=""
    fi
}
cleanup() {
    stop_forward
    rm -rf "$WORK"
    if [[ "${KEEP:-}" == 1 ]]; then
        echo "namespace $NS is kept"
    else
        kubectl delete namespace "$NS" --wait=true --timeout=120s
    fi
}
trap cleanup EXIT

section() { printf '\n[%4ds] %s\n' "$SECONDS" "$1"; }

# check DESCRIPTION EXPECTED ACTUAL
check() {
    if [[ "$2" == "$3" ]]; then
        printf '  ok    %s: %s\n' "$1" "$3"
    else
        printf '  FAIL  %s: expected "%s", got "%s"\n' "$1" "$2" "$3"
        failures=$((failures + 1))
    fi
}

# Print one value of a JSON document read from stdin; the expression sees it as `d`.
json() { python3 -c "import json, sys; d = json.load(sys.stdin); print($1)" 2>/dev/null; }
LABEL='next(o for o in d["outputs"] if o["name"] == "label")["data"][0]'

# Forward a local port to svc/... or pod/...; sets $url.
forward() {
    stop_forward
    : >"$WORK/forward"
    kubectl -n "$NS" port-forward "$1" :8080 >"$WORK/forward" 2>&1 &
    forward_pid=$!
    for _ in $(seq 50); do
        local port
        port="$(sed -n 's/^Forwarding from 127.0.0.1:\([0-9]*\).*/\1/p' "$WORK/forward")"
        [[ -n "$port" ]] && url="http://127.0.0.1:$port" && return
        sleep 0.1
    done
    echo "  port-forward to $1 did not start: $(cat "$WORK/forward")"
    url="http://127.0.0.1:9"
}
get() { curl -s --max-time 10 "$url$1"; }
infer() { curl -s --max-time 10 -H 'Content-Type: application/json' -d "@$ROOT/examples/$2" "$url/v2/models/$1/infer"; }
status() { curl -s -o /dev/null -w '%{http_code}' --max-time 10 "$url$1"; }

pods() { k get pods -l app=inference --field-selector=status.phase=Running -o name; }
rolled_out() { k rollout status deployment/inference --timeout=180s >/dev/null && echo yes; }
ready_replicas() { k get deployment inference -o jsonpath='{.status.readyReplicas}'; }
jsonpath() { k get "$1" "$2" -o jsonpath="$3"; }

# Wait until the Deployment has exactly $1 ready replicas and no other Pods; prints the seconds.
wait_replicas() {
    local start=$SECONDS
    while ((SECONDS - start < $2)); do
        if [[ "$(ready_replicas)" == "$1" && "$(pods | wc -l | tr -d ' ')" == "$1" ]]; then
            echo $((SECONDS - start))
            return
        fi
        sleep 1
    done
    echo "timeout"
}
number() { [[ "$1" =~ ^[0-9]+$ ]] && echo yes || echo "$1"; }

echo "context $(kubectl config current-context), namespace $NS"
kubectl create namespace "$NS" >/dev/null || exit 1
k apply -f "$ROOT/k8s/" || exit 1

section "1. Deployment: two ready replicas, pinned image, resources"
check "model-download finishes" yes \
    "$(k wait --for=condition=complete job/model-download --timeout=180s >/dev/null && echo yes)"
check "rollout completes" yes "$(rolled_out)"
check "ready replicas" 2 "$(ready_replicas)"
image="$(jsonpath deployment inference '{.spec.template.spec.containers[0].image}')"
tag="${image##*:}"
check "image tag is a version" yes "$([[ "$tag" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] && echo yes)"
for kind in requests limits; do
    for resource in cpu memory; do
        value="$(jsonpath deployment inference "{.spec.template.spec.containers[0].resources.$kind.$resource}")"
        check "$resource $kind set ($value)" yes "$([[ -n "$value" ]] && echo yes)"
    done
done
model="$(jsonpath configmap inference-config '{.data.MODEL_NAME}')"

section "2. Service: DNS from another Pod, metadata and inference through port-forward"
check "http://inference:8080 from another Pod" '{"ready":true}' "$(k run dns-probe --quiet -i --rm \
    --restart=Never --image="$image" --command -- python -c \
    'import urllib.request as r; print(r.urlopen("http://inference:8080/v2/health/ready", timeout=5).read().decode())' \
    2>/dev/null | tr -d '\r\n')"
forward svc/inference
check "metadata name" "$model" "$(get "/v2/models/$model" | json 'd["name"]')"
check "metadata version" "$tag" "$(get "/v2/models/$model" | json 'd["versions"][0]')"
check "inference label" 7 "$(infer "$model" infer-request.json | json "$LABEL")"

section "3. ConfigMap: a renamed model shows up after a restart"
k patch configmap inference-config --type merge -p '{"data":{"MODEL_NAME":"renamed-model"}}' >/dev/null
k rollout restart deployment/inference >/dev/null
check "rollout completes" yes "$(rolled_out)"
check "only the new Pods are left" yes "$(number "$(wait_replicas 2 90)")"
forward svc/inference
check "metadata name" renamed-model "$(get /v2/models/renamed-model | json 'd["name"]')"
check "inference under the new name" 7 "$(infer renamed-model infer-request.json | json "$LABEL")"
check "the old name is gone" 404 "$(status "/v2/models/$model")"
k patch configmap inference-config --type merge -p "{\"data\":{\"MODEL_NAME\":\"$model\"}}" >/dev/null
k rollout restart deployment/inference >/dev/null
check "rollout back completes" yes "$(rolled_out)"
check "only the new Pods are left" yes "$(number "$(wait_replicas 2 90)")"

section "4. Storage: one download, read-only volume, reused by a recreated Pod"
job_uid="$(jsonpath job model-download '{.metadata.uid}/{.status.succeeded}/{.status.completionTime}')"
for pod in $(pods); do
    name="${pod#pod/}"
    check "$name mounts inference-data read-only" "inference-data true true" "$(jsonpath pod "$name" \
        '{.spec.volumes[?(@.name=="models")].persistentVolumeClaim.claimName} {.spec.volumes[?(@.name=="models")].persistentVolumeClaim.readOnly} {.spec.containers[0].volumeMounts[?(@.name=="models")].readOnly}')"
    check "$name cannot write to /models" "Read-only file system" \
        "$(k exec "$name" -- sh -c 'touch /models/probe' 2>&1 | grep -o 'Read-only file system')"
    forward "$pod"
    check "$name answers on its own" 7 "$(infer "$model" infer-request.json | json "$LABEL")"
done
victim="$(pods | head -1)"
k delete "$victim" --wait=true >/dev/null
seconds="$(wait_replicas 2 120)"
check "two ready replicas after deleting a Pod (${seconds}s)" yes "$(number "$seconds")"
check "the deleted Pod is gone" "" "$(pods | grep -x "$victim")"
for pod in $(pods); do
    forward "$pod"
    check "${pod#pod/} serves" 7 "$(infer "$model" infer-request.json | json "$LABEL")"
done
check "the Job did not run again" "$job_uid" \
    "$(jsonpath job model-download '{.metadata.uid}/{.status.succeeded}/{.status.completionTime}')"

section "5. Probes"
check "readiness" /v2/health/ready \
    "$(jsonpath deployment inference '{.spec.template.spec.containers[0].readinessProbe.httpGet.path}')"
check "liveness" /v2/health/live \
    "$(jsonpath deployment inference '{.spec.template.spec.containers[0].livenessProbe.httpGet.path}')"

section "6. Update to ${SECOND_IMAGE##*:} and rollback, visible in the metadata"
k set image deployment/inference "inference=$SECOND_IMAGE" >/dev/null
check "update completes" yes "$(rolled_out)"
check "only the new Pods are left" yes "$(number "$(wait_replicas 2 90)")"
forward svc/inference
check "version after the update" "${SECOND_IMAGE##*:}" "$(get "/v2/models/$model" | json 'd["versions"][0]')"
k rollout undo deployment/inference >/dev/null
check "rollback completes" yes "$(rolled_out)"
check "only the new Pods are left" yes "$(number "$(wait_replicas 2 90)")"
forward svc/inference
check "version after the rollback" "$tag" "$(get "/v2/models/$model" | json 'd["versions"][0]')"

section "7. Feature database: credentials from the Secret, changed features change the answer"
for variable in FEATURE_DB_USERNAME FEATURE_DB_PASSWORD; do
    check "$variable comes from" inference-db "$(jsonpath deployment inference \
        "{.spec.template.spec.containers[0].env[?(@.name==\"$variable\")].valueFrom.secretKeyRef.name}")"
done
entity_label() { infer "$model" infer-entity-request.json | json "$LABEL"; }
check "database is ready" yes \
    "$(k rollout status deployment/inference-db --timeout=60s >/dev/null && echo yes)"
check "demo entity before" 7 "$(entity_label)"
k exec deployment/inference-db -- redis-cli COPY features:digit-3 features:demo REPLACE >/dev/null
check "demo entity after" 3 "$(entity_label)"

section "8. Autoscaling under $LOAD_RPS requests/s: 2 -> 3 -> 2"
start=$SECONDS
until [[ "$(jsonpath hpa inference '{.status.currentMetrics[0].resource.current.averageUtilization}')" =~ ^[0-9]+$ ]] ||
    ((SECONDS - start > 120)); do sleep 2; done
check "replicas before the load" yes "$(number "$(wait_replicas 2 120)")"
echo "  CPU utilization without load: $(jsonpath hpa inference '{.status.currentMetrics[0].resource.current.averageUtilization}')%"
k create configmap load --from-file=request.json="$ROOT/examples/infer-request.json" \
    --from-file=load.py=/dev/stdin >/dev/null <<'PY'
import http.client
import sys
import threading
import time

rps, path, threads = float(sys.argv[1]), sys.argv[2], 10
body = open("/load/request.json", "rb").read()


def worker(offset):
    period, due = threads / rps, time.monotonic() + offset / rps
    connection, sent = None, 0
    while True:
        time.sleep(max(0, due - time.monotonic()))
        due = max(due + period, time.monotonic() - 1)
        try:
            if connection is None or sent % 20 == 0:  # reconnect often to reach new Pods
                connection = http.client.HTTPConnection("inference", 8080, timeout=5)
            connection.request("POST", path, body)
            connection.getresponse().read()
            sent += 1
        except OSError:
            connection = None


for i in range(threads):
    threading.Thread(target=worker, args=(i,), daemon=True).start()
time.sleep(900)
PY
k apply -f - >/dev/null <<YAML
apiVersion: v1
kind: Pod
metadata:
  name: load
spec:
  restartPolicy: Never
  terminationGracePeriodSeconds: 0
  containers:
    - name: load
      image: $image
      command: ["python", "/load/load.py", "$LOAD_RPS", "/v2/models/$model/infer"]
      volumeMounts:
        - {name: load, mountPath: /load}
  volumes:
    - name: load
      configMap: {name: load}
YAML
k wait --for=condition=ready pod/load --timeout=60s >/dev/null
seconds="$(wait_replicas 3 180)"
echo "  CPU utilization under load: $(jsonpath hpa inference '{.status.currentMetrics[0].resource.current.averageUtilization}')%"
check "three ready replicas (${seconds}s after the load started)" yes "$(number "$seconds")"
k delete pod load --wait=true >/dev/null
seconds="$(wait_replicas 2 300)"
check "back to two replicas (${seconds}s after the load stopped)" yes "$(number "$seconds")"

section "done: $failures failed check(s)"
[[ "$failures" -eq 0 ]]
