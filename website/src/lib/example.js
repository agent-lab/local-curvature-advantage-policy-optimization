// The single state of Example 1 in the paper, and the closed forms behind the two interactive figures. Plain
// JavaScript, so `npm test` (scripts/test-example.mjs) checks these same functions against the paper's numbers.

export const P = [0.8, 0.15, 0.05];      // old policy at the state
export const A = [0.35, -1.65, -0.65];   // advantages, which have mean zero under P
export const ETA = 1;
const E1 = [1, 0, 0];                    // the model can move the first logit alone, by alpha

const wsum = (w, v) => w.reduce((s, x, i) => s + x * v[i], 0);

/** Fisher residual of the logit displacement (alpha, 0, 0), which is the variance of r = alpha e1 - eta A under P. */
export function residual(alpha) {
  const r = E1.map((x, i) => alpha * x - ETA * A[i]);
  const mu = wsum(P, r);
  return wsum(P, r.map((x) => (x - mu) ** 2));
}

/** The alpha a rule selects when its offset is c = m . r and it minimises E_P[(r - c)^2] against the target T. */
export function alphaFor(m, T) {
  const u = E1.map((x) => x - wsum(m, E1));
  const t = T.map((x) => x - wsum(m, T));
  return wsum(P, u.map((x, i) => x * t[i])) / wsum(P, u.map((x) => x * x));
}

/** The four offset rules of Example 1, for a state value V (which only negative-entropy AMPO depends on). */
export function rules(V) {
  const TA = A.map((x) => ETA * x);
  return [
    { key: 'local', name: 'Profiled (LOCAL)', short: 'profiled', alpha: alphaFor(P, TA), mark: 'accent' },
    { key: 'uniform', name: 'Uniform centring', short: 'uniform', alpha: alphaFor([1 / 3, 1 / 3, 1 / 3], TA), mark: 'neutral' },
    { key: 'zero', name: 'Zero offset', short: 'zero', alpha: alphaFor([0, 0, 0], TA), mark: 'neutral' },
    { key: 'ampo', name: 'AMPO, Q target', short: 'AMPO', alpha: alphaFor([0, 0, 0], A.map((x) => ETA * (x + V))), mark: 'hollow' },
  ].map((r) => ({ ...r, res: residual(r.alpha) }));
}

/** The hero widget. The fitted logits are those of the profiled fit, held fixed while the target moves with c. */
export function offsetSetup() {
  const zOld = P.map((p) => Math.log(p / P[0]) + 2);          // one representative of the old logits
  const disp = [alphaFor(P, A.map((x) => ETA * x)), 0, 0];    // (1.75, 0, 0)
  const zFit = zOld.map((z, i) => z + disp[i]);
  const r0 = disp.map((d, i) => d - ETA * A[i]);              // residual when c = 0
  const cStar = wsum(P, r0);                                  // E_P[r] = 1.4
  const fisher = wsum(P, r0.map((x) => (x - cStar) ** 2));    // 3/80
  const qRaw = P.map((p, i) => p * Math.exp(ETA * A[i]));
  const qSum = qRaw.reduce((a, b) => a + b, 0);
  const q = qRaw.map((v) => v / qSum);                        // the target policy, the same for all c
  // The squared error of the fit against the target shifted by c splits into the Fisher residual and (c - c*)^2.
  const split = (c) => ({ policy: fisher, offset: (c - cStar) ** 2 });
  return { zOld, zFit, cStar, fisher, q, split };
}
