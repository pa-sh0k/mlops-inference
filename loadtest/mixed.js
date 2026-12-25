// Mixed traffic: 80% inference, 10% metadata, 10% health checks.
import http from 'k6/http';
import { check } from 'k6';
import { BASE, MODEL, infer, saveSummary, trendStats } from './common.js';

const get = (url) => check(http.get(url), { 'status 200': (r) => r.status === 200 });

export const options = {
  scenarios: {
    infer: { exec: 'inference', ...load(0.8) },
    metadata: { exec: 'metadata', ...load(0.1) },
    health: { exec: 'health', ...load(0.1) },
  },
  thresholds: {
    'http_req_duration{scenario:infer}': ['max>=0'],
    'http_req_duration{scenario:metadata}': ['max>=0'],
    'http_req_duration{scenario:health}': ['max>=0'],
  },
  summaryTrendStats: trendStats,
};

function load(share) {
  return {
    executor: 'constant-arrival-rate',
    rate: Math.round(Number(__ENV.RATE) * share),
    timeUnit: '1s',
    duration: `${__ENV.DURATION || 45}s`,
    preAllocatedVUs: 40,
    maxVUs: 150,
  };
}

export const inference = infer;
export const metadata = () => get(`${BASE}/v2/models/${MODEL}`);
export const health = () => get(`${BASE}/v2/health/ready`);
export const handleSummary = saveSummary;
