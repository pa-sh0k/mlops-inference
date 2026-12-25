// Shared pieces of the k6 scenarios.
import http from 'k6/http';
import { check } from 'k6';

export const BASE = __ENV.BASE_URL || 'http://inference:8080';
export const MODEL = __ENV.MODEL || 'mnist-mlp';
export const INFER = `${BASE}/v2/models/${MODEL}/infer`;
export const BODY = JSON.stringify(JSON.parse(open('/repo/examples/infer-request.json')));
const JSON_HEADERS = { headers: { 'Content-Type': 'application/json' } };

export const trendStats = ['avg', 'min', 'med', 'p(90)', 'p(95)', 'p(99)', 'max'];

export function infer() {
  const response = http.post(INFER, BODY, JSON_HEADERS);
  check(response, {
    'status 200': (r) => r.status === 200,
    'label is 7': (r) => r.status === 200 && r.json('outputs.1.data.0') === 7,
  });
}

// k6 writes the end-of-test summary next to the other raw results.
export function saveSummary(data) {
  return { [`/repo/loadtest/results/${__ENV.RESULT}.json`]: JSON.stringify(data, null, 1) + '\n' };
}
