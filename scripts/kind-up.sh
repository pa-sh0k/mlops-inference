#!/usr/bin/env bash
# Create (or reuse) a local single-node Kubernetes cluster for the manifests in k8s/:
# a kind cluster named "mlops" with metrics-server, which the autoscaler needs.
# Safe to run again. Switches the current kubectl context to kind-mlops.
set -euo pipefail

CLUSTER="${CLUSTER:-mlops}"
METRICS_SERVER_VERSION="${METRICS_SERVER_VERSION:-v0.9.2}"
# Optional cap for the node container, e.g. NODE_MEMORY=2500m on a busy Docker VM.
NODE_MEMORY="${NODE_MEMORY:-}"
CONTEXT="kind-$CLUSTER"

if kind get clusters 2>/dev/null | grep -qx "$CLUSTER"; then
    echo "cluster $CLUSTER already exists"
else
    kind create cluster --name "$CLUSTER" --wait 120s
fi
if [[ -n "$NODE_MEMORY" ]]; then
    docker update --memory "$NODE_MEMORY" --memory-swap "$NODE_MEMORY" "$CLUSTER-control-plane" >/dev/null
fi
kubectl config use-context "$CONTEXT" >/dev/null

# kind's kubelet certificates are self-signed, hence --kubelet-insecure-tls.
curl -fsSL "https://github.com/kubernetes-sigs/metrics-server/releases/download/$METRICS_SERVER_VERSION/components.yaml" |
    awk '{ print } /^ *- --metric-resolution=/ { sub(/--.*/, "--kubelet-insecure-tls"); print }' |
    kubectl --context "$CONTEXT" apply -f - >/dev/null
kubectl --context "$CONTEXT" -n kube-system rollout status deployment/metrics-server --timeout=180s

echo "waiting for node metrics"
for _ in $(seq 60); do
    kubectl --context "$CONTEXT" top nodes 2>/dev/null && break
    sleep 2
done
kubectl --context "$CONTEXT" top nodes >/dev/null
echo "default StorageClass: $(kubectl --context "$CONTEXT" get storageclass \
    -o jsonpath='{.items[?(@.metadata.annotations.storageclass\.kubernetes\.io/is-default-class=="true")].metadata.name}')"
echo "cluster administrator: $(kubectl --context "$CONTEXT" auth can-i '*' '*' --all-namespaces)"
echo "current context: $(kubectl config current-context)"
