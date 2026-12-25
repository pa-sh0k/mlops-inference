// Open-loop load: requests arrive at a given rate whatever the server does.
//   steady: RATE for DURATION seconds
//   spike:  15 s at RATE, 15 s at PEAK, 20 s at RATE again; reported per phase
import { infer, saveSummary, trendStats } from './common.js';

const RATE = Number(__ENV.RATE);
const PEAK = Number(__ENV.PEAK || 0);
const phases = PEAK
  ? { before: [RATE, 15], peak: [PEAK, 15], after: [RATE, 20] }
  : { steady: [RATE, Number(__ENV.DURATION || 180)] };

const scenarios = {};
const thresholds = {};
const seconds = {};
let start = 0;
for (const [name, [rate, duration]] of Object.entries(phases)) {
  scenarios[name] = {
    executor: 'constant-arrival-rate',
    rate,
    timeUnit: '1s',
    duration: `${duration}s`,
    startTime: `${start}s`,
    gracefulStop: '5s',
    preAllocatedVUs: 100,
    maxVUs: 300,
  };
  start += duration;
  seconds[name] = duration;
  // Thresholds that always pass: they only make k6 report the sub-metrics.
  thresholds[`http_req_duration{scenario:${name}}`] = ['max>=0'];
  thresholds[`http_reqs{scenario:${name}}`] = ['count>=0'];
  thresholds[`dropped_iterations{scenario:${name}}`] = ['count>=0'];
}

export const options = { scenarios, thresholds, summaryTrendStats: trendStats };
export default infer;
export const handleSummary = (data) => saveSummary({ ...data, scenario_seconds: seconds });
