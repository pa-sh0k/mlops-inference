// Closed-loop ramp: a fixed number of virtual users without think time per step.
// Per-step metrics come out as tagged sub-metrics; the knee is the saturation point.
import { infer, saveSummary, trendStats } from './common.js';

const STEPS = (__ENV.STEPS || '1,2,4,8,16,32,64,128').split(',').map(Number);
const SECONDS = Number(__ENV.STEP_SECONDS || 8);

const scenarios = {};
const thresholds = {};
STEPS.forEach((vus, i) => {
  const name = `vus_${vus}`;
  scenarios[name] = {
    executor: 'constant-vus',
    vus,
    duration: `${SECONDS}s`,
    startTime: `${i * (SECONDS + 1)}s`,
    gracefulStop: '1s',
  };
  // Thresholds that always pass: they only make k6 report the sub-metrics.
  thresholds[`http_req_duration{scenario:${name}}`] = ['max>=0'];
  thresholds[`http_reqs{scenario:${name}}`] = ['count>=0'];
  thresholds[`http_req_failed{scenario:${name}}`] = ['rate>=0'];
});

export const options = { scenarios, thresholds, summaryTrendStats: trendStats };
export default infer;
export const handleSummary = (data) => saveSummary({ ...data, step_seconds: SECONDS });
