// `npm test`: checks that the functions behind the interactive figures reproduce Example 1 of the paper, and that the
// chart data agree with the numbers the paper states in its text. The deploy workflow runs it before each build.
import { rules, offsetSetup, residual } from '../src/lib/example.js';
import { pairedDiffs, T1, ABL } from '../src/lib/paper-data.js';

const fails = [];
const near = (name, got, want, tol = 1e-12) => { if (!(Math.abs(got - want) <= tol)) fails.push(`${name}: got ${got}, want ${want}`); };

// Example 1. Fisher residuals 3/80 (profiled) < 5119/115600 (uniform) << 3511/10000 (zero), and AMPO 3/80 + 4/25 (V - 7/5)^2.
for (const V of [-1, 0, 0.5, 1.4, 2, 3]) {
  const r = Object.fromEntries(rules(V).map((x) => [x.key, x.res]));
  near('profiled', r.local, 3 / 80);
  near('uniform', r.uniform, 5119 / 115600);
  near('zero', r.zero, 3511 / 10000);
  near(`AMPO at V = ${V}`, r.ampo, 3 / 80 + (4 / 25) * (V - 7 / 5) ** 2);
}
// The profiled fit is the minimiser of the Fisher residual over alpha.
const a = rules(0).find((x) => x.key === 'local').alpha;
near('profiled alpha', a, 1.75);
for (const d of [-1e-3, 1e-3]) if (residual(a + d) <= residual(a)) fails.push('the profiled alpha is not the minimiser');

// The hero widget. c* = E_pi[r] = 1.4, the policy part is 3/80, and the total error at c = 0 is 3/80 + 1.4^2.
const o = offsetSetup();
near('c*', o.cStar, 1.4);
near('Fisher part', o.fisher, 3 / 80);
near('offset part at c = 0', o.split(0).offset, 1.96);
near('target policy sums to 1', o.q.reduce((s, x) => s + x, 0), 1);

// RLVR text. Math Avg. differences range from 0.00 to +2.09 points, General Avg. from -0.11 to +1.16 points.
const math = pairedDiffs(6).map((r) => r.d), gen = pairedDiffs(7).map((r) => r.d);
near('Math Avg. min', Math.min(...math), 0, 1e-9); near('Math Avg. max', Math.max(...math), 2.09, 1e-9);
near('General Avg. min', Math.min(...gen), -0.11, 1e-9); near('General Avg. max', Math.max(...gen), 1.16, 1e-9);
if (math.length !== 8) fails.push(`expected eight RLVR comparisons, got ${math.length}`);

// Atari text. LOCAL exceeds the strongest baseline by 44.0% (IQM), 90.6% (mean) and 52.1% (median), and the Procgen
// IQM rises from 26.00 (PPO) to 42.48.
for (const [m, pct] of [['iqm', 44.0], ['mean', 90.6], ['median', 52.1]]) {
  const best = Math.max(...T1.order.filter((n) => n !== 'LOCAL').map((n) => T1.atari[m][n][0]));
  near(`Atari ${m} gain`, Math.round((T1.atari[m].LOCAL[0] / best - 1) * 1000) / 10, pct, 1e-9);
}
near('Procgen IQM, PPO', T1.procgen.iqm.PPO[0], 26.0); near('Procgen IQM, LOCAL', T1.procgen.iqm.LOCAL[0], 42.48);

// Ablation. At eta = 1 and 10 the profiled offset alone improves on the base model.
for (const g of ABL.filter((g) => g.eta !== '0.1')) if (!(g.local > 0 && g.zero < 0 && g.uniform < 0)) fails.push(`ablation at eta = ${g.eta}`);

console.log(fails.length ? fails.join('\n') : 'example and chart data: ok, the paper’s numbers reproduce');
process.exit(fails.length ? 1 : 0);
