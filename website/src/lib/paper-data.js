// Numbers from the paper (arXiv 2612.04462v1) behind the charts. `npm test` checks them against the claims the
// paper's text makes about them.

// Table 1. [value, error]; IQM and median errors are bootstrap standard errors, mean errors are seed standard deviations.
export const T1 = {
  order: ['LOCAL', 'MDPO', 'PPO', 'ACKTR', 'V-MPO'],
  atari: {
    iqm: { LOCAL: [151.39, 5.53], 'V-MPO': [45.86, 2.08], ACKTR: [74.24, 3.64], PPO: [104.19, 3.15], MDPO: [105.12, 4.84] },
    mean: { LOCAL: [812.96, 177.62], 'V-MPO': [226.79, 7.43], ACKTR: [296.79, 18.12], PPO: [322.49, 30.01], MDPO: [426.62, 52.38] },
    median: { LOCAL: [141.53, 4.83], 'V-MPO': [34.5, 3.55], ACKTR: [77.14, 7.24], PPO: [93.03, 9.4], MDPO: [86.49, 7.97] },
  },
  procgen: {
    iqm: { LOCAL: [42.48, 2.69], 'V-MPO': [5.87, 1.76], ACKTR: [5.15, 1.42], PPO: [26.0, 3.4], MDPO: [6.23, 1.02] },
    mean: { LOCAL: [43.56, 4.75], 'V-MPO': [3.57, 8.13], ACKTR: [11.09, 10.51], PPO: [34.25, 7.03], MDPO: [11.21, 2.89] },
    median: { LOCAL: [39.12, 3.68], 'V-MPO': [7.61, 2.93], ACKTR: [3.83, 1.29], PPO: [18.8, 4.23], MDPO: [5.37, 1.7] },
  },
};

export const METRIC = {
  iqm: {
    name: 'IQM', err: 'bootstrap SE',
    note: 'Interquartile mean of the normalised scores over 5 seeds, with whiskers and ± values giving bootstrap standard errors from 200,000 resamples of the seeds within each environment.',
  },
  mean: {
    name: 'Mean', err: 'seed SD',
    note: 'Mean normalised score over 5 seeds, with whiskers and ± values giving the standard deviation across seeds. Most of the large deviation of LOCAL on Atari comes from VideoPinball and Gopher, and leaving those two games out brings it down to 18.74.',
  },
  median: {
    name: 'Median', err: 'bootstrap SE',
    note: 'Median normalised score over 5 seeds, with whiskers and ± values giving bootstrap standard errors from 200,000 resamples of the seeds within each environment.',
  },
};

// Table 2. v = [MATH-500, MATH-Hard, GSM8K, GSM-P1, GSM-P2, AMC23, Math Avg., General Avg.], mean over three training
// seeds, sd the standard deviation (the base model is evaluated once).
export const T2_COLS = ['MATH-500', 'MATH-Hard', 'GSM8K', 'GSM-P1', 'GSM-P2', 'AMC23', 'Math Avg.', 'General Avg.'];
const N = [null, null, null, null, null, null, null, null];
export const T2 = [
  { model: 'Llama-3.2-3B', adv: 'Base', method: 'Base', v: [47.35, 26.02, 76.18, 54.85, 34.14, 46.56, 47.52, 30.26], sd: N },
  { model: 'Llama-3.2-3B', adv: 'PPO', method: 'PPO', v: [55.63, 31.68, 80.96, 61.66, 42.89, 53.02, 54.31, 34.27], sd: [1.48, 2.57, 0.72, 2.39, 3.74, 7.02, 2.36, 0.94] },
  { model: 'Llama-3.2-3B', adv: 'PPO', method: 'LOCAL', v: [56.5, 33.25, 80.58, 59.54, 40.83, 56.35, 54.51, 34.58], sd: [1.33, 1.57, 0.94, 2.33, 2.2, 4.45, 1.91, 0.42] },
  { model: 'Llama-3.2-3B', adv: 'GRPO', method: 'GRPO', v: [58.77, 34.22, 82.14, 63.07, 43.91, 54.58, 56.11, 34.2], sd: [4.41, 4.08, 1.2, 1.87, 1.82, 11.39, 3.89, 0.84] },
  { model: 'Llama-3.2-3B', adv: 'GRPO', method: 'LOCAL', v: [60.68, 37.01, 82.22, 64.88, 47.43, 56.98, 58.2, 34.45], sd: [1.61, 0.87, 0.21, 1.36, 0.85, 3.21, 1.11, 0.52] },
  { model: 'Llama-3.1-8B', adv: 'Base', method: 'Base', v: [56.27, 34.43, 87.59, 73.93, 55.68, 61.56, 61.58, 39.46], sd: N },
  { model: 'Llama-3.1-8B', adv: 'PPO', method: 'PPO', v: [59.01, 36.02, 87.82, 75.2, 56.82, 61.88, 62.79, 41.0], sd: [0.2, 0.2, 0.07, 0.21, 0.23, 1.9, 0.23, 0.16] },
  { model: 'Llama-3.1-8B', adv: 'PPO', method: 'LOCAL', v: [59.11, 36.03, 87.99, 75.09, 56.84, 63.23, 63.05, 40.99], sd: [0.64, 0.14, 0.03, 0.06, 0.32, 0.36, 0.15, 0.22] },
  { model: 'Llama-3.1-8B', adv: 'GRPO', method: 'GRPO', v: [60.38, 36.99, 88.17, 75.89, 57.87, 60.63, 63.32, 41.7], sd: [0.29, 0.19, 0.23, 0.15, 0.17, 0.31, 0.08, 0.21] },
  { model: 'Llama-3.1-8B', adv: 'GRPO', method: 'LOCAL', v: [60.32, 37.6, 88.34, 76.15, 58.34, 63.33, 64.01, 41.78], sd: [0.3, 0.09, 0.15, 0.17, 0.48, 0.72, 0.18, 0.26] },
  { model: 'Qwen2.5-3B', adv: 'Base', method: 'Base', v: [67.97, 45.19, 86.14, 73.1, 52.18, 58.44, 63.84, 37.89], sd: N },
  { model: 'Qwen2.5-3B', adv: 'PPO', method: 'PPO', v: [68.66, 45.94, 86.97, 74.09, 53.18, 57.92, 64.46, 38.36], sd: [0.61, 0.34, 0.08, 0.15, 0.15, 0.48, 0.1, 0.08] },
  { model: 'Qwen2.5-3B', adv: 'PPO', method: 'LOCAL', v: [68.89, 45.84, 86.78, 73.54, 52.73, 59.79, 64.59, 38.51], sd: [0.54, 0.13, 0.08, 0.15, 0.12, 2.13, 0.44, 0.28] },
  { model: 'Qwen2.5-3B', adv: 'GRPO', method: 'GRPO', v: [70.5, 48.28, 88.46, 76.27, 57.16, 59.58, 66.71, 38.95], sd: [0.75, 0.27, 0.16, 1.58, 2.93, 0.48, 0.78, 0.28] },
  { model: 'Qwen2.5-3B', adv: 'GRPO', method: 'LOCAL', v: [71.57, 49.06, 88.25, 76.01, 56.35, 59.58, 66.8, 40.11], sd: [1.01, 1.03, 0.48, 1.2, 1.81, 2.51, 0.72, 0.69] },
  { model: 'Qwen2.5-7B', adv: 'Base', method: 'Base', v: [75.75, 56.3, 92.94, 84.03, 71.81, 70.94, 75.3, 43.79], sd: N },
  { model: 'Qwen2.5-7B', adv: 'PPO', method: 'PPO', v: [76.53, 57.01, 93.27, 84.13, 72.16, 72.6, 75.95, 43.9], sd: [0.09, 0.2, 0.12, 0.09, 0.09, 2.08, 0.32, 0.41] },
  { model: 'Qwen2.5-7B', adv: 'PPO', method: 'LOCAL', v: [76.65, 56.73, 93.23, 84.21, 72.19, 72.71, 75.95, 44.1], sd: [0.41, 0.29, 0.16, 0.03, 0.37, 1.98, 0.17, 0.34] },
  { model: 'Qwen2.5-7B', adv: 'GRPO', method: 'GRPO', v: [76.86, 57.2, 93.39, 84.33, 72.26, 71.67, 75.95, 43.9], sd: [0.43, 0.38, 0.08, 0.13, 0.34, 0.79, 0.16, 0.03] },
  { model: 'Qwen2.5-7B', adv: 'GRPO', method: 'LOCAL', v: [76.88, 57.24, 93.4, 84.33, 72.53, 73.13, 76.25, 43.79], sd: [0.13, 0.23, 0.1, 0.16, 0.32, 0.63, 0.12, 0.32] },
];

/** LOCAL minus its baseline (same advantages) on column `col` of Table 2, for the eight paired comparisons. */
export function pairedDiffs(col) {
  return T2.filter((r) => r.method === 'LOCAL').map((loc) => {
    const base = T2.find((r) => r.model === loc.model && r.adv === loc.adv && r.method === loc.adv);
    const d = Math.round((loc.v[col] - base.v[col]) * 100) / 100;
    return { model: loc.model, adv: loc.adv, d, base: [base.v[col], base.sd[col]], local: [loc.v[col], loc.sd[col]] };
  });
}

// Figure 2, last panel. Final accuracy on MATH-500, improvement over the base model (%), base accuracy 59.95%.
export const ABL = [
  { eta: '0.1', zero: -0.5, uniform: -3.3, local: -0.8 },
  { eta: '1', zero: -36.1, uniform: -49.6, local: 3.7 },
  { eta: '10', zero: -44.5, uniform: -59.3, local: 6.4 },
];
