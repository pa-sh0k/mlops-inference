// Invalid traffic next to valid traffic: half of the requests are malformed. Every one
// of them must get a 400 while valid requests keep succeeding.
import http from 'k6/http';
import { check } from 'k6';
import { BODY, INFER, infer, saveSummary, trendStats } from './common.js';

const valid = JSON.parse(BODY);
const change = (tensor) => JSON.stringify({ inputs: [{ ...valid.inputs[0], ...tensor }] });
const BAD = [
  '',
  '{',
  '{}',
  '[]',
  BODY.slice(0, 1000),
  change({ data: valid.inputs[0].data.slice(1) }),
  change({ data: valid.inputs[0].data.map(String) }),
  change({ shape: [784] }),
  change({ datatype: 'INT64' }),
  '['.repeat(20000),
];
const rate = Math.round(Number(__ENV.RATE) / 2);
const load = {
  executor: 'constant-arrival-rate',
  rate,
  timeUnit: '1s',
  duration: `${__ENV.DURATION || 45}s`,
  preAllocatedVUs: 50,
  maxVUs: 200,
};

export const options = {
  scenarios: { valid: { exec: 'good', ...load }, invalid: { exec: 'bad', ...load } },
  thresholds: {
    'http_req_duration{scenario:valid}': ['max>=0'],
    'http_req_duration{scenario:invalid}': ['max>=0'],
    'checks{scenario:valid}': ['rate==1'],
    'checks{scenario:invalid}': ['rate==1'],
  },
  summaryTrendStats: trendStats,
};

export const good = infer;
export function bad() {
  const response = http.post(INFER, BAD[__ITER % BAD.length], {
    responseCallback: http.expectedStatuses(400),
  });
  check(response, {
    'status 400 with an error': (r) => r.status === 400 && typeof r.json('error') === 'string',
  });
}
export const handleSummary = saveSummary;
