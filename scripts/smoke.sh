#!/usr/bin/env bash
# End-to-end check of every REST route against a running server.
#
#   scripts/smoke.sh [BASE_URL]        (default http://localhost:8080)
#
# Needs only bash and curl. Exits non-zero if any check fails.
set -u

URL="${1:-http://localhost:8080}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REQUEST="$ROOT/examples/infer-request.json"
WAIT_SECONDS="${WAIT_SECONDS:-60}"
passed=0
failed=0

# check DESCRIPTION EXPECTED_STATUS EXPECTED_SUBSTRING curl-args...
check() {
    local description="$1" status="$2" expected="$3"
    shift 3
    local response code body
    response="$(curl -sS --max-time 10 -w $'\n%{http_code}' "$@" 2>&1)"
    code="${response##*$'\n'}"
    body="${response%$'\n'*}"
    if [[ "$code" == "$status" && "$body" == *"$expected"* ]]; then
        passed=$((passed + 1))
        printf 'ok    %s\n' "$description"
    else
        failed=$((failed + 1))
        printf 'FAIL  %s\n      expected %s containing %s\n      got      %s %s\n' \
            "$description" "$status" "$expected" "$code" "${body:0:300}"
    fi
}

echo "waiting for $URL/v2/health/ready"
for ((i = 0; i < WAIT_SECONDS; i++)); do
    [[ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 2 "$URL/v2/health/ready")" == 200 ]] && break
    sleep 1
done

model="$(curl -s --max-time 10 "$URL/v2/models" | sed -n 's/.*"models":\["\([^"]*\)".*/\1/p')"
version="$(curl -s --max-time 10 "$URL/v2/models/$model" | sed -n 's/.*"versions":\["\([^"]*\)".*/\1/p')"
echo "model=$model version=$version"
if [[ -z "$model" || -z "$version" ]]; then
    echo "FAIL  could not discover the model name and version"
    exit 1
fi
M="$URL/v2/models/$model"
V="$M/versions/$version"

check "server live"              200 '"live":true'  "$URL/v2/health/live"
check "server ready"             200 '"ready":true' "$URL/v2/health/ready"
check "server metadata"          200 '"extensions":' "$URL/v2"
check "model list"               200 "\"$model\"" "$URL/v2/models"
check "repository index"         200 '"state":"READY"' -X POST "$URL/v2/repository/index"
check "model ready"              200 '"ready":true' "$M/ready"
check "model ready (version)"    200 '"ready":true' "$V/ready"
check "model metadata"           200 '"shape":[1,1,28,28]' "$M"
check "model metadata (version)" 200 "\"versions\":[\"$version\"]" "$V"
check "openapi document"         200 '"openapi":"3.1.0"' "$URL/openapi.json"
check "docs page"                200 'swagger' "$URL/docs"

check "infer: label 7"           200 '"name":"label","datatype":"INT64","shape":[1],"data":[7]' \
    -H 'Content-Type: application/json' --data-binary "@$REQUEST" "$M/infer"
check "infer (version)"          200 "\"model_version\":\"$version\"" \
    -H 'Content-Type: application/json' --data-binary "@$REQUEST" "$V/infer"
check "infer echoes id"          200 '"id":"digit-7"' --data-binary "@$REQUEST" "$M/infer"

check "empty body"               400 '"error":' -X POST "$M/infer"
check "truncated JSON"           400 '"error":' --data-binary '{"inputs": [' "$M/infer"
check "no inputs"                400 '"error":' --data-binary '{}' "$M/infer"
check "wrong shape"              400 '"error":' --data-binary \
    '{"inputs":[{"name":"image","datatype":"FP32","shape":[784],"data":[0]}]}' "$M/infer"
check "unknown model"            404 '"error":' "$URL/v2/models/no-such-model"
check "unknown version"          404 '"error":' "$M/versions/no-such-version"
check "infer on unknown model"   404 '"error":' --data-binary "@$REQUEST" "$URL/v2/models/no-such-model/infer"
check "unknown route"            404 '"error":' "$URL/v2/nope"
check "wrong method"             405 '"error":' -X DELETE "$M"
check "GET on infer"             405 '"error":' "$M/infer"

echo "$passed passed, $failed failed"
[[ "$failed" -eq 0 ]]
