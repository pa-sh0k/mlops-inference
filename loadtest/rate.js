// Open-loop load: requests arrive at a given rate whatever the server does.
//   steady: RATE for DURATION
//   spike:  RATE -> PEAK within 2 s, hold, back to RATE
import { infer, saveSummary, trendStats } from './common.js';

const RATE = Number(__ENV.RATE);
const PEAK = Number(__ENV.PEAK || 0);
const vus = { preAllocatedVUs: 100, maxVUs: 400 };

const spike = {
  executor: 'ramping-arrival-rate',
  startRate: RATE,
  timeUnit: '1s',
  stages: [
    { duration: '15s', target: RATE },
    { duration: '2s', target: PEAK },
    { duration: '15s', target: PEAK },
    { duration: '2s', target: RATE },
    { duration: '20s', target: RATE },
  ],
  ...vus,
};
const steady = {
  executor: 'constant-arrival-rate',
  rate: RATE,
  timeUnit: '1s',
  duration: __ENV.DURATION || '3m',
  ...vus,
};

export const options = {
  scenarios: { main: PEAK ? spike : steady },
  summaryTrendStats: trendStats,
};
export default infer;
export const handleSummary = saveSummary;
