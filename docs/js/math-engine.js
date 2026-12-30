/**
 * Faithful JavaScript mirrors of numethods/*.py algorithms for instant,
 * 60fps interactive visual laboratories (paired with live Pyodide execution
 * of the real Python package).
 */

export const EPS = Number.EPSILON; // 2.220446049250313e-16

export function relTolReached(delta, value, tol) {
  return Math.abs(delta) <= tol * (1.0 + Math.abs(value));
}

export function maxAbsMat(A) {
  let m = 0;
  for (const row of A) {
    for (const v of row) {
      const a = Math.abs(v);
      if (a > m) m = a;
    }
  }
  return m;
}

export function pivotTol(scale, n) {
  return Math.max(n, 1) * EPS * scale;
}

export function cloneMat(A) {
  return A.map((r) => r.slice());
}

export function matMul(A, B) {
  const m = A.length;
  const k = A[0].length;
  const n = B[0].length;
  const C = Array.from({ length: m }, () => new Array(n).fill(0));
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < n; j++) {
      let s = 0;
      for (let t = 0; t < k; t++) s += A[i][t] * B[t][j];
      C[i][j] = s;
    }
  }
  return C;
}

export function matVec(A, x) {
  return A.map((row) => row.reduce((acc, v, j) => acc + v * x[j], 0));
}

export function transpose(A) {
  const m = A.length;
  const n = A[0].length;
  return Array.from({ length: n }, (_, j) => Array.from({ length: m }, (__, i) => A[i][j]));
}

export function vecNorm2(v) {
  let s = 0;
  for (const x of v) s += x * x;
  return Math.sqrt(s);
}

export function dot(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

export function froNorm(A) {
  let s = 0;
  for (const r of A) for (const v of r) s += v * v;
  return Math.sqrt(s);
}

export function residualNorm(A, x, b) {
  const Ax = matVec(A, x);
  let s = 0;
  for (let i = 0; i < b.length; i++) {
    const d = Ax[i] - b[i];
    s += d * d;
  }
  return Math.sqrt(s);
}

/* =========================================================================
   1. Linear System Solvers (numethods/solvers.py)
   ========================================================================= */

export function forwardSub(L, b) {
  const n = L.length;
  const tol = pivotTol(maxAbsMat(L), n);
  const x = new Array(n).fill(0);
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let j = 0; j < i; j++) s += L[i][j] * x[j];
    if (Math.abs(L[i][i]) <= tol) throw new Error('SingularMatrixError: zero pivot');
    x[i] = (b[i] - s) / L[i][i];
  }
  return x;
}

export function backwardSub(U, b) {
  const n = U.length;
  const tol = pivotTol(maxAbsMat(U), n);
  const x = new Array(n).fill(0);
  for (let i = n - 1; i >= 0; i--) {
    let s = 0;
    for (let j = i + 1; j < n; j++) s += U[i][j] * x[j];
    if (Math.abs(U[i][i]) <= tol) throw new Error('SingularMatrixError: zero pivot');
    x[i] = (b[i] - s) / U[i][i];
  }
  return x;
}

export function luDecompose(A) {
  const n = A.length;
  const U = cloneMat(A);
  const L = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (__, j) => (i === j ? 1 : 0)));
  const perm = Array.from({ length: n }, (_, i) => i);
  let swaps = 0;
  const tol = pivotTol(maxAbsMat(U), n);

  for (let k = 0; k < n; k++) {
    let pivotRow = k;
    let maxVal = Math.abs(U[k][k]);
    for (let i = k + 1; i < n; i++) {
      if (Math.abs(U[i][k]) > maxVal) {
        maxVal = Math.abs(U[i][k]);
        pivotRow = i;
      }
    }
    if (maxVal <= tol) throw new Error('SingularMatrixError: matrix is singular');
    if (pivotRow !== k) {
      [U[k], U[pivotRow]] = [U[pivotRow], U[k]];
      [perm[k], perm[pivotRow]] = [perm[pivotRow], perm[k]];
      for (let j = 0; j < k; j++) {
        [L[k][j], L[pivotRow][j]] = [L[pivotRow][j], L[k][j]];
      }
      swaps++;
    }
    const pkk = U[k][k];
    for (let i = k + 1; i < n; i++) {
      const m = U[i][k] / pkk;
      L[i][k] = m;
      if (m !== 0) {
        for (let j = k + 1; j < n; j++) U[i][j] -= m * U[k][j];
      }
      U[i][k] = 0;
    }
  }

  let det = swaps % 2 === 1 ? -1 : 1;
  for (let i = 0; i < n; i++) det *= U[i][i];

  function solve(b) {
    const Pb = perm.map((p) => b[p]);
    const y = forwardSub(L, Pb);
    return backwardSub(U, y);
  }

  const P = Array.from({ length: n }, () => new Array(n).fill(0));
  perm.forEach((p, k) => {
    P[k][p] = 1;
  });

  return { L, U, P, perm, swaps, det, solve };
}

export function choleskyDecompose(A) {
  const n = A.length;
  const scale = maxAbsMat(A);
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      if (Math.abs(A[i][j] - A[j][i]) > 1e-12 * scale) {
        return { ok: false, reason: 'NotSymmetricError' };
      }
    }
  }
  const L = Array.from({ length: n }, () => new Array(n).fill(0));
  const tol = pivotTol(scale, n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let s = 0;
      for (let k = 0; k < j; k++) s += L[i][k] * L[j][k];
      if (i === j) {
        const val = A[i][i] - s;
        if (val <= tol) return { ok: false, reason: 'NotPositiveDefiniteError' };
        L[i][j] = Math.sqrt(val);
      } else {
        L[i][j] = (A[i][j] - s) / L[j][j];
      }
    }
  }
  const LT = transpose(L);
  return {
    ok: true,
    L,
    solve: (b) => backwardSub(LT, forwardSub(L, b)),
  };
}

export function jacobiSolve(A, b, tol = 1e-10, maxIter = 200) {
  const n = A.length;
  const diagTol = pivotTol(maxAbsMat(A), n);
  const normA = froNorm(A);
  const normB = vecNorm2(b);
  let x = new Array(n).fill(0);
  const history = [];
  for (let iter = 0; iter < maxIter; iter++) {
    const xn = new Array(n).fill(0);
    for (let i = 0; i < n; i++) {
      if (Math.abs(A[i][i]) <= diagTol) return { converged: false, x, history, reason: 'Zero diagonal' };
      let s = 0;
      for (let j = 0; j < n; j++) if (j !== i) s += A[i][j] * x[j];
      xn[i] = (b[i] - s) / A[i][i];
    }
    const res = residualNorm(A, xn, b);
    history.push(res);
    if (!Number.isFinite(res) || res > 1e12 * Math.max(1, normB)) {
      return { converged: false, x: xn, history, reason: 'Diverged' };
    }
    const scale = normB + normA * vecNorm2(xn);
    if (scale === 0 ? res <= tol : res <= tol * scale) return { converged: true, x: xn, history };
    x = xn;
  }
  return { converged: false, x, history, reason: 'max_iter reached' };
}

export function sorSolve(A, b, omega = 1.0, tol = 1e-10, maxIter = 200) {
  const n = A.length;
  const diagTol = pivotTol(maxAbsMat(A), n);
  const normA = froNorm(A);
  const normB = vecNorm2(b);
  const x = new Array(n).fill(0);
  const history = [];
  for (let iter = 0; iter < maxIter; iter++) {
    for (let i = 0; i < n; i++) {
      if (Math.abs(A[i][i]) <= diagTol) return { converged: false, x, history, reason: 'Zero diagonal' };
      let s = 0;
      for (let j = 0; j < n; j++) if (j !== i) s += A[i][j] * x[j];
      const gs = (b[i] - s) / A[i][i];
      x[i] = omega === 1.0 ? gs : (1.0 - omega) * x[i] + omega * gs;
    }
    const res = residualNorm(A, x, b);
    history.push(res);
    if (!Number.isFinite(res) || res > 1e12 * Math.max(1, normB)) {
      return { converged: false, x: x.slice(), history, reason: 'Diverged' };
    }
    const scale = normB + normA * vecNorm2(x);
    if (scale === 0 ? res <= tol : res <= tol * scale) return { converged: true, x: x.slice(), history };
  }
  return { converged: false, x: x.slice(), history, reason: 'max_iter reached' };
}

export function conjugateGradient(A, b, tol = 1e-10, maxIter = null, preconditioner = null) {
  const n = A.length;
  const scaleMat = maxAbsMat(A);
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      if (Math.abs(A[i][j] - A[j][i]) > 1e-12 * scaleMat) {
        return { converged: false, x: new Array(n).fill(0), history: [], reason: 'NotSymmetricError' };
      }
    }
  }
  const lim = maxIter ?? Math.max(2 * n, 100);
  const normA = froNorm(A);
  const normB = vecNorm2(b);
  const diagTol = pivotTol(scaleMat, n);
  let invDiag = null;
  if (preconditioner === 'jacobi') {
    invDiag = [];
    for (let i = 0; i < n; i++) {
      if (A[i][i] <= diagTol) {
        return { converged: false, x: new Array(n).fill(0), history: [], reason: 'NotPositiveDefiniteError' };
      }
      invDiag.push(1.0 / A[i][i]);
    }
  }
  const applyM = (r) => (invDiag ? r.map((v, i) => v * invDiag[i]) : r.slice());

  const x = new Array(n).fill(0);
  let r = b.slice();
  const history = [];
  const r0Norm = vecNorm2(r);
  if (normB === 0 ? r0Norm <= tol : r0Norm <= tol * normB) {
    history.push(r0Norm);
    return { converged: true, x, history };
  }
  let z = applyM(r);
  let p = z.slice();
  let rz = dot(r, z);

  for (let iter = 0; iter < lim; iter++) {
    const Ap = matVec(A, p);
    const pAp = dot(p, Ap);
    if (pAp <= pivotTol(scaleMat, n) * dot(p, p)) {
      return { converged: false, x: x.slice(), history, reason: 'NotPositiveDefiniteError' };
    }
    const alpha = rz / pAp;
    for (let i = 0; i < n; i++) {
      x[i] += alpha * p[i];
      r[i] -= alpha * Ap[i];
    }
    const res = vecNorm2(r);
    history.push(res);
    const scale = normB + normA * vecNorm2(x);
    if (scale === 0 ? res <= tol : res <= tol * scale) {
      return { converged: true, x: x.slice(), history };
    }
    z = applyM(r);
    const rzNew = dot(r, z);
    const beta = rzNew / rz;
    for (let i = 0; i < n; i++) p[i] = z[i] + beta * p[i];
    rz = rzNew;
  }
  return { converged: false, x: x.slice(), history, reason: 'max_iter reached' };
}

/* =========================================================================
   2. Orthogonalization & QR (numethods/orthogonal.py)
   ========================================================================= */

export function qrClassicalGS(A) {
  const m = A.length;
  const n = A[0].length;
  const Qcols = [];
  const R = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let j = 0; j < n; j++) {
    const a = A.map((row) => row[j]);
    let v = a.slice();
    for (let k = 0; k < j; k++) {
      const qk = Qcols[k];
      const r = dot(qk, a); // Classical GS projects the original column
      R[k][j] = r;
      v = v.map((vi, idx) => vi - r * qk[idx]);
    }
    const nrm = vecNorm2(v);
    R[j][j] = nrm;
    Qcols.push(v.map((vi) => vi / nrm));
  }
  const Q = Array.from({ length: m }, (_, i) => Array.from({ length: n }, (__, j) => Qcols[j][i]));
  return { Q, R };
}

export function qrModifiedGS(A) {
  const m = A.length;
  const n = A[0].length;
  const V = Array.from({ length: n }, (_, j) => A.map((row) => row[j]));
  const Q = Array.from({ length: m }, () => new Array(n).fill(0));
  const R = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    const nrm = vecNorm2(V[i]);
    R[i][i] = nrm;
    const qi = V[i].map((v) => v / nrm);
    for (let r = 0; r < m; r++) Q[r][i] = qi[r];
    for (let j = i + 1; j < n; j++) {
      const r = dot(qi, V[j]);
      R[i][j] = r;
      V[j] = V[j].map((vj, k) => vj - r * qi[k]);
    }
  }
  return { Q, R };
}

export function qrHouseholder(A) {
  const m = A.length;
  const n = A[0].length;
  const R = cloneMat(A);
  const Q = Array.from({ length: m }, (_, i) => Array.from({ length: m }, (__, j) => (i === j ? 1 : 0)));
  const lim = Math.min(m, n);
  for (let k = 0; k < lim; k++) {
    const x = [];
    for (let i = k; i < m; i++) x.push(R[i][k]);
    const normx = vecNorm2(x);
    if (normx === 0) continue;
    const sign = x[0] >= 0 ? 1 : -1;
    const u1 = x[0] + sign * normx;
    const v = x.map((xi, idx) => (idx === 0 ? 1 : xi / u1));
    const normv = vecNorm2(v);
    for (let i = 0; i < v.length; i++) v[i] /= normv;

    for (let j = k + 1; j < n; j++) {
      let s = 0;
      for (let i = 0; i < v.length; i++) s += v[i] * R[k + i][j];
      for (let i = 0; i < v.length; i++) R[k + i][j] -= 2 * s * v[i];
    }
    R[k][k] = -sign * normx;
    for (let i = k + 1; i < m; i++) R[i][k] = 0;

    for (let j = 0; j < m; j++) {
      let s = 0;
      for (let i = 0; i < v.length; i++) s += v[i] * Q[j][k + i];
      for (let i = 0; i < v.length; i++) Q[j][k + i] -= 2 * s * v[i];
    }
  }
  return { Q, R };
}

export function leastSquaresQR(A, b) {
  const m = A.length;
  const n = A[0].length;
  const { Q, R } = qrHouseholder(A);
  const Qtb = new Array(n).fill(0);
  for (let j = 0; j < n; j++) {
    let s = 0;
    for (let i = 0; i < m; i++) s += Q[i][j] * b[i];
    Qtb[j] = s;
  }
  const Rtop = R.slice(0, n).map((row) => row.slice(0, n));
  return backwardSub(Rtop, Qtb);
}

export function orthogonalityError(Q) {
  const QtQ = matMul(transpose(Q), Q);
  let mx = 0;
  for (let i = 0; i < QtQ.length; i++) {
    for (let j = 0; j < QtQ[0].length; j++) {
      const e = Math.abs(QtQ[i][j] - (i === j ? 1 : 0));
      if (e > mx) mx = e;
    }
  }
  return mx;
}

/* =========================================================================
   3. Root-Finding (numethods/roots.py)
   ========================================================================= */

function sameSign(u, v) {
  return (u > 0 && v > 0) || (u < 0 && v < 0);
}

export function bisection(f, a, b, tol = 1e-10, maxIter = 200) {
  let fa = f(a);
  let fb = f(b);
  if (sameSign(fa, fb)) return { converged: false, steps: [], root: NaN, reason: 'Same sign endpoints' };
  const steps = [];
  if (fa === 0) return { converged: true, steps: [{ iter: 0, x: a, fx: 0, err: 0 }], root: a };
  if (fb === 0) return { converged: true, steps: [{ iter: 0, x: b, fx: 0, err: 0 }], root: b };
  for (let k = 0; k < maxIter; k++) {
    const c = 0.5 * (a + b);
    const fc = f(c);
    steps.push({ iter: k, a, b, x: c, fx: fc, err: 0.5 * (b - a) });
    if (Math.abs(fc) <= tol || relTolReached(0.5 * (b - a), c, tol) || c <= a || c >= b) {
      return { converged: true, steps, root: c };
    }
    if (sameSign(fa, fc)) {
      a = c;
      fa = fc;
    } else {
      b = c;
      fb = fc;
    }
  }
  return { converged: false, steps, root: 0.5 * (a + b) };
}

export function regulaFalsi(f, a, b, tol = 1e-10, maxIter = 200, illinois = true) {
  let fa = f(a);
  let fb = f(b);
  if (sameSign(fa, fb)) return { converged: false, steps: [], root: NaN, reason: 'Same sign endpoints' };
  const steps = [];
  let side = 0;
  let cOld = null;
  for (let k = 0; k < maxIter; k++) {
    const c = (a * fb - b * fa) / (fb - fa);
    const fc = f(c);
    const err = cOld === null ? b - a : Math.abs(c - cOld);
    steps.push({ iter: k, a, b, x: c, fx: fc, err });
    if (fc === 0 || (cOld !== null && relTolReached(c - cOld, c, tol)) || relTolReached(b - a, c, tol)) {
      return { converged: true, steps, root: c };
    }
    cOld = c;
    if (sameSign(fc, fb)) {
      b = c;
      fb = fc;
      if (illinois && side === -1) fa *= 0.5;
      side = -1;
    } else {
      a = c;
      fa = fc;
      if (illinois && side === 1) fb *= 0.5;
      side = 1;
    }
  }
  return { converged: false, steps, root: cOld ?? 0.5 * (a + b) };
}

export function brentRoot(f, aIn, bIn, tol = 1e-10, maxIter = 200) {
  let a = aIn;
  let b = bIn;
  let fa = f(a);
  let fb = f(b);
  if (sameSign(fa, fb)) return { converged: false, steps: [], root: NaN, reason: 'Same sign endpoints' };
  let c = b;
  let fc = fb;
  let d = b - a;
  let e = d;
  const steps = [];
  for (let k = 0; k < maxIter; k++) {
    if (sameSign(fb, fc)) {
      c = a;
      fc = fa;
      d = e = b - a;
    }
    if (Math.abs(fc) < Math.abs(fb)) {
      a = b; b = c; c = a;
      fa = fb; fb = fc; fc = fa;
    }
    const tol1 = 2 * EPS * Math.abs(b) + 0.5 * tol * (1 + Math.abs(b));
    const xm = 0.5 * (c - b);
    if (Math.abs(xm) <= tol1 || fb === 0) {
      return { converged: true, steps, root: b };
    }
    let stepType = 'bisection';
    if (Math.abs(e) >= tol1 && Math.abs(fa) > Math.abs(fb)) {
      const s = fb / fa;
      let p, q;
      if (a === c) {
        p = 2 * xm * s;
        q = 1 - s;
      } else {
        q = fa / fc;
        const r = fb / fc;
        p = s * (2 * xm * q * (q - r) - (b - a) * (r - 1));
        q = (q - 1) * (r - 1) * (s - 1);
      }
      if (p > 0) q = -q;
      p = Math.abs(p);
      if (2 * p < Math.min(3 * xm * q - Math.abs(tol1 * q), Math.abs(e * q))) {
        e = d;
        d = p / q;
        stepType = 'interpolation';
      } else {
        d = xm;
        e = d;
      }
    } else {
      d = xm;
      e = d;
    }
    a = b;
    fa = fb;
    b = Math.abs(d) > tol1 ? b + d : b + (xm >= 0 ? tol1 : -tol1);
    fb = f(b);
    steps.push({ iter: k, x: b, fx: fb, err: Math.abs(c - b), step: stepType });
  }
  return { converged: false, steps, root: b };
}

export function newtonRoot(f, df, x0, tol = 1e-10, maxIter = 100) {
  let x = x0;
  const steps = [];
  for (let k = 0; k < maxIter; k++) {
    const fx = f(x);
    if (fx === 0) return { converged: true, steps, root: x };
    const dfx = df(x);
    if (dfx === 0 || !Number.isFinite(dfx)) return { converged: false, steps, root: x, reason: 'Zero derivative' };
    const xNew = x - fx / dfx;
    if (!Number.isFinite(xNew)) return { converged: false, steps, root: x, reason: 'Diverged' };
    const err = Math.abs(xNew - x);
    steps.push({ iter: k, x: xNew, xPrev: x, fx: f(xNew), dfx, err });
    if (relTolReached(xNew - x, xNew, tol)) return { converged: true, steps, root: xNew };
    x = xNew;
  }
  return { converged: false, steps, root: x };
}

export function secantRoot(f, x0, x1, tol = 1e-10, maxIter = 100) {
  let a = x0;
  let b = x1;
  let fa = f(a);
  let fb = f(b);
  const steps = [];
  for (let k = 0; k < maxIter; k++) {
    if (fb === 0) return { converged: true, steps, root: b };
    const denom = fb - fa;
    if (denom === 0) return { converged: false, steps, root: b, reason: 'Zero denominator' };
    const x2 = b - (fb * (b - a)) / denom;
    if (!Number.isFinite(x2)) return { converged: false, steps, root: b, reason: 'Diverged' };
    const err = Math.abs(x2 - b);
    steps.push({ iter: k, x: x2, fx: f(x2), err });
    if (relTolReached(x2 - b, x2, tol)) return { converged: true, steps, root: x2 };
    a = b;
    fa = fb;
    b = x2;
    fb = f(b);
  }
  return { converged: false, steps, root: b };
}

function fdJacobian(F, x) {
  const n = x.length;
  const J = Array.from({ length: n }, () => new Array(n).fill(0));
  const stepBase = Math.cbrt(EPS);
  for (let j = 0; j < n; j++) {
    const h = stepBase * Math.max(1.0, Math.abs(x[j]));
    const xp = x.slice();
    const xm = x.slice();
    xp[j] += h;
    xm[j] -= h;
    const fp = F(xp);
    const fm = F(xm);
    const denom = xp[j] - xm[j];
    for (let i = 0; i < n; i++) J[i][j] = (fp[i] - fm[i]) / denom;
  }
  return J;
}

export function newtonSystem(F, x0, J = null, tol = 1e-10, maxIter = 80, damping = true) {
  let x = x0.slice();
  let fx = F(x);
  let fnorm = vecNorm2(fx);
  const steps = [{ iter: 0, x: x.slice(), fnorm, stepNorm: 0, alpha: 1.0 }];
  if (fnorm <= tol) return { converged: true, x, steps };

  for (let k = 1; k <= maxIter; k++) {
    const Jmat = J ? J(x) : fdJacobian(F, x);
    let dx;
    try {
      dx = luDecompose(Jmat).solve(fx.map((v) => -v));
    } catch (e) {
      return { converged: false, x, steps, reason: e.message };
    }
    let alpha = 1.0;
    let xNew = x.map((v, i) => v + dx[i]);
    let fNew = F(xNew);
    let fnNew = vecNorm2(fNew);
    if (damping) {
      const phi0 = 0.5 * fnorm * fnorm;
      for (let bt = 0; bt < 20; bt++) {
        if (Number.isFinite(fnNew) && 0.5 * fnNew * fnNew <= (1.0 - 2e-4 * alpha) * phi0) break;
        alpha *= 0.5;
        xNew = x.map((v, i) => v + alpha * dx[i]);
        fNew = F(xNew);
        fnNew = vecNorm2(fNew);
      }
    }
    const stepNorm = alpha * vecNorm2(dx);
    x = xNew;
    fx = fNew;
    fnorm = fnNew;
    steps.push({ iter: k, x: x.slice(), fnorm, stepNorm, alpha });
    if (fnorm <= tol || stepNorm <= tol * (1.0 + vecNorm2(x))) {
      return { converged: true, x, steps };
    }
  }
  return { converged: false, x, steps, reason: 'max_iter reached' };
}

export function broydenSystem(F, x0, J0 = null, tol = 1e-10, maxIter = 120) {
  let x = x0.slice();
  const n = x.length;
  let fx = F(x);
  let fnorm = vecNorm2(fx);
  const steps = [{ iter: 0, x: x.slice(), fnorm, stepNorm: 0 }];
  if (fnorm <= tol) return { converged: true, x, steps };

  const invertMat = (M) => {
    const lu = luDecompose(M);
    const inv = Array.from({ length: n }, () => new Array(n).fill(0));
    for (let j = 0; j < n; j++) {
      const e = new Array(n).fill(0);
      e[j] = 1;
      const col = lu.solve(e);
      for (let i = 0; i < n; i++) inv[i][j] = col[i];
    }
    return inv;
  };

  let Binv;
  try {
    Binv = invertMat(J0 ? J0(x) : fdJacobian(F, x));
  } catch (e) {
    return { converged: false, x, steps, reason: e.message };
  }

  for (let k = 1; k <= maxIter; k++) {
    const s = matVec(Binv, fx.map((v) => -v));
    const stepNorm = vecNorm2(s);
    const xNew = x.map((v, i) => v + s[i]);
    const fNew = F(xNew);
    const fnNew = vecNorm2(fNew);
    if (!Number.isFinite(fnNew)) {
      return { converged: false, x, steps, reason: 'Diverged' };
    }
    const y = fNew.map((v, i) => v - fx[i]);
    const By = matVec(Binv, y);
    const denom = dot(s, By);
    if (Math.abs(denom) > 1e-14 * stepNorm * vecNorm2(By)) {
      const diff = s.map((v, i) => v - By[i]);
      const sTB = new Array(n).fill(0);
      for (let j = 0; j < n; j++) {
        let acc = 0;
        for (let i = 0; i < n; i++) acc += s[i] * Binv[i][j];
        sTB[j] = acc;
      }
      for (let i = 0; i < n; i++) {
        for (let j = 0; j < n; j++) {
          Binv[i][j] += (diff[i] * sTB[j]) / denom;
        }
      }
    } else {
      try {
        Binv = invertMat(J0 ? J0(xNew) : fdJacobian(F, xNew));
      } catch {
        // Keep previous inverse approximation
      }
    }
    x = xNew;
    fx = fNew;
    fnorm = fnNew;
    steps.push({ iter: k, x: x.slice(), fnorm, stepNorm });
    if (fnorm <= tol || stepNorm <= tol * (1.0 + vecNorm2(x))) {
      return { converged: true, x, steps };
    }
  }
  return { converged: false, x, steps, reason: 'max_iter reached' };
}

/* =========================================================================
   4. Interpolation (numethods/interpolation.py)
   ========================================================================= */

export function chebyshevNodes(n, a = -1, b = 1) {
  const mid = 0.5 * (a + b);
  const half = 0.5 * (b - a);
  const out = [];
  for (let k = n - 1; k >= 0; k--) {
    out.push(mid + half * Math.cos(((2 * k + 1) * Math.PI) / (2 * n)));
  }
  return out;
}

export function newtonInterp(xs, ys) {
  const n = xs.length;
  const dd = ys.slice();
  const coeffs = [dd[0]];
  for (let j = 1; j < n; j++) {
    for (let i = n - 1; i >= j; i--) {
      dd[i] = (dd[i] - dd[i - 1]) / (xs[i] - xs[i - j]);
    }
    coeffs.push(dd[j]);
  }
  return {
    coeffs,
    evaluate(t) {
      let res = 0;
      for (let i = n - 1; i >= 0; i--) res = res * (t - xs[i]) + coeffs[i];
      return res;
    },
  };
}

export function barycentricLagrange(xs, ys) {
  const n = xs.length;
  const logMag = new Array(n).fill(0);
  const sign = new Array(n).fill(1);
  for (let i = 0; i < n; i++) {
    let lm = 0;
    let sg = 1;
    for (let j = 0; j < n; j++) {
      if (j === i) continue;
      const d = xs[i] - xs[j];
      if (d < 0) sg = -sg;
      lm -= Math.log(Math.abs(d));
    }
    logMag[i] = lm;
    sign[i] = sg;
  }
  const maxLog = Math.max(...logMag);
  const w = logMag.map((lm, i) => sign[i] * Math.exp(lm - maxLog));
  return {
    weights: w,
    evaluate(t) {
      let num = 0;
      let den = 0;
      for (let i = 0; i < n; i++) {
        const d = t - xs[i];
        if (d === 0) return ys[i];
        const q = w[i] / d;
        num += q * ys[i];
        den += q;
      }
      return num / den;
    },
  };
}

function solveTridiagonal(sub, diag, sup, rhs) {
  const n = diag.length;
  const c = new Array(n).fill(0);
  const d = new Array(n).fill(0);
  c[0] = n > 1 ? sup[0] / diag[0] : 0;
  d[0] = rhs[0] / diag[0];
  for (let i = 1; i < n; i++) {
    const denom = diag[i] - sub[i] * c[i - 1];
    c[i] = i < n - 1 ? sup[i] / denom : 0;
    d[i] = (rhs[i] - sub[i] * d[i - 1]) / denom;
  }
  const x = new Array(n).fill(0);
  x[n - 1] = d[n - 1];
  for (let i = n - 2; i >= 0; i--) x[i] = d[i] - c[i] * x[i + 1];
  return x;
}

export function cubicSpline(xIn, yIn, bc = 'natural', fprime = null) {
  const order = xIn.map((_, i) => i).sort((a, b) => xIn[a] - xIn[b]);
  const x = order.map((i) => xIn[i]);
  const y = order.map((i) => yIn[i]);
  const n = x.length - 1;
  const h = Array.from({ length: n }, (_, i) => x[i + 1] - x[i]);
  const slope = Array.from({ length: n }, (_, i) => (y[i + 1] - y[i]) / h[i]);
  const sub = new Array(n + 1).fill(0);
  const diag = new Array(n + 1).fill(0);
  const sup = new Array(n + 1).fill(0);
  const rhs = new Array(n + 1).fill(0);
  for (let i = 1; i < n; i++) {
    sub[i] = h[i - 1];
    diag[i] = 2 * (h[i - 1] + h[i]);
    sup[i] = h[i];
    rhs[i] = 6 * (slope[i] - slope[i - 1]);
  }
  if (bc === 'natural') {
    diag[0] = 1;
    diag[n] = 1;
  } else {
    const [d0, dn] = fprime;
    diag[0] = 2 * h[0];
    sup[0] = h[0];
    rhs[0] = 6 * (slope[0] - d0);
    sub[n] = h[n - 1];
    diag[n] = 2 * h[n - 1];
    rhs[n] = 6 * (dn - slope[n - 1]);
  }
  const M = solveTridiagonal(sub, diag, sup, rhs);
  return {
    M,
    evaluate(t) {
      let i = 0;
      while (i < n - 1 && t > x[i + 1]) i++;
      const hi = x[i + 1] - x[i];
      const A = (x[i + 1] - t) / hi;
      const B = (t - x[i]) / hi;
      return (
        A * y[i] +
        B * y[i + 1] +
        (((A * A * A - A) * M[i] + (B * B * B - B) * M[i + 1]) * hi * hi) / 6
      );
    },
  };
}

/* =========================================================================
   5. Eigenvalues & One-Sided Jacobi SVD (numethods/eigen.py)
   ========================================================================= */

function deterministicStart(n) {
  // Reproducible non-symmetric start vector
  const v = Array.from({ length: n }, (_, i) => 0.5 + ((Math.sin(i * 12.9898 + 2024) * 43758.5453) % 1 + 1) % 1);
  const nrm = vecNorm2(v);
  return v.map((x) => x / nrm);
}

export function powerIteration(A, tol = 1e-12, maxIter = 200) {
  let x = deterministicStart(A.length);
  let Ax = matVec(A, x);
  let lamOld = 0;
  const history = [];
  for (let k = 0; k < maxIter; k++) {
    const nrm = vecNorm2(Ax);
    if (nrm === 0) break;
    x = Ax.map((v) => v / nrm);
    Ax = matVec(A, x);
    const lam = dot(x, Ax);
    const err = Math.abs(lam - lamOld);
    history.push({ iter: k, lambda: lam, error: err });
    if (relTolReached(err, lam, tol)) return { eigenvalue: lam, eigenvector: x, history };
    lamOld = lam;
  }
  return { eigenvalue: lamOld, eigenvector: x, history };
}

export function inversePowerIteration(A, shift = 0, tol = 1e-12, maxIter = 200) {
  const n = A.length;
  let effShift = shift;
  let lu;
  const shifted = (s) => A.map((r, i) => r.map((v, j) => v - (i === j ? s : 0)));
  try {
    lu = luDecompose(shifted(shift));
  } catch {
    effShift = shift + Math.sqrt(EPS) * Math.max(1, Math.abs(shift), maxAbsMat(A));
    lu = luDecompose(shifted(effShift));
  }
  let x = deterministicStart(n);
  let muOld = null;
  const history = [];
  for (let k = 0; k < maxIter; k++) {
    const y = lu.solve(x);
    const nrm = vecNorm2(y);
    x = y.map((v) => v / nrm);
    const mu = dot(x, matVec(A, x));
    const err = muOld === null ? Infinity : Math.abs(mu - muOld);
    history.push({ iter: k, mu, error: err });
    if (muOld !== null && relTolReached(err, mu, tol)) {
      return { eigenvalue: mu, eigenvector: x, history, effectiveShift: effShift };
    }
    muOld = mu;
  }
  return { eigenvalue: muOld, eigenvector: x, history, effectiveShift: effShift };
}

export function rayleighQuotientIteration(A, tol = 1e-13, maxIter = 40) {
  const n = A.length;
  let x = deterministicStart(n);
  let mu = dot(x, matVec(A, x));
  const history = [];
  for (let k = 0; k < maxIter; k++) {
    const M = A.map((r, i) => r.map((v, j) => v - (i === j ? mu : 0)));
    let y;
    try {
      y = luDecompose(M).solve(x);
    } catch {
      history.push({ iter: k, mu, error: 0 });
      return { eigenvalue: mu, eigenvector: x, history };
    }
    const nrm = vecNorm2(y);
    x = y.map((v) => v / nrm);
    const muNew = dot(x, matVec(A, x));
    const err = Math.abs(muNew - mu);
    history.push({ iter: k, mu: muNew, error: err });
    if (relTolReached(err, muNew, tol)) return { eigenvalue: muNew, eigenvector: x, history };
    mu = muNew;
  }
  return { eigenvalue: mu, eigenvector: x, history };
}

// Francis Double-Shift QR Eigenvalues (exact port of numethods/eigen.py)
function houseVec(vec) {
  const alpha = vecNorm2(vec);
  if (alpha === 0) return null;
  const sign = vec[0] >= 0 ? 1 : -1;
  const u0 = vec[0] + sign * alpha;
  const v = [1, ...vec.slice(1).map((vi) => vi / u0)];
  const beta = 2 / dot(v, v);
  return { v, beta, top: -sign * alpha };
}

function applyLeft(H, v, beta, r0, c0, c1) {
  for (let j = c0; j < c1; j++) {
    let s = 0;
    for (let i = 0; i < v.length; i++) s += v[i] * H[r0 + i][j];
    s *= beta;
    if (s !== 0) {
      for (let i = 0; i < v.length; i++) H[r0 + i][j] -= s * v[i];
    }
  }
}

function applyRight(H, v, beta, c0, r0, r1) {
  for (let i = r0; i < r1; i++) {
    let s = 0;
    for (let j = 0; j < v.length; j++) s += H[i][c0 + j] * v[j];
    s *= beta;
    if (s !== 0) {
      for (let j = 0; j < v.length; j++) H[i][c0 + j] -= s * v[j];
    }
  }
}

function eig2(a, b, c, d) {
  const halfTr = 0.5 * (a + d);
  const p = 0.5 * (a - d);
  const disc = p * p + b * c;
  if (disc >= 0) {
    const s = Math.sqrt(disc);
    const l1 = halfTr + (halfTr >= 0 ? s : -s);
    const det = a * d - b * c;
    const l2 = l1 !== 0 ? det / l1 : halfTr - (halfTr >= 0 ? s : -s);
    return [{ re: l1, im: 0 }, { re: l2, im: 0 }];
  }
  const s = Math.sqrt(-disc);
  return [{ re: halfTr, im: s }, { re: halfTr, im: -s }];
}

export function qrEigenvalues(A, maxIter = 500) {
  const scale = maxAbsMat(A);
  const n = A.length;
  if (scale === 0) {
    return { eigenvalues: Array.from({ length: n }, () => ({ re: 0, im: 0 })), sweeps: 0, schur: cloneMat(A) };
  }
  const H = A.map((r) => r.map((v) => v / scale));
  // Hessenberg reduction
  for (let k = 0; k < n - 2; k++) {
    const col = [];
    for (let i = k + 1; i < n; i++) col.push(H[i][k]);
    const h = houseVec(col);
    if (!h) continue;
    applyLeft(H, h.v, h.beta, k + 1, k + 1, n);
    applyRight(H, h.v, h.beta, k + 1, 0, n);
    H[k + 1][k] = h.top;
    for (let i = k + 2; i < n; i++) H[i][k] = 0;
  }

  const norm = maxAbsMat(H);
  let p = n - 1;
  let total = 0;
  let its = 0;
  while (p >= 0) {
    let l = p;
    while (l > 0) {
      let s = Math.abs(H[l - 1][l - 1]) + Math.abs(H[l][l]);
      if (s === 0) s = norm;
      if (Math.abs(H[l][l - 1]) <= EPS * s) {
        H[l][l - 1] = 0;
        break;
      }
      l--;
    }
    if (l === p) {
      p--;
      its = 0;
      continue;
    }
    if (l === p - 1) {
      p -= 2;
      its = 0;
      continue;
    }
    if (total >= maxIter) break;
    its++;
    total++;

    let tr, det;
    if (its > 0 && its % 10 === 0) {
      const ex = Math.abs(H[p][p - 1]) + Math.abs(H[p - 1][p - 2]);
      const h = 0.75 * ex + H[p][p];
      tr = 2 * h;
      det = h * h + 0.4375 * ex * ex;
    } else {
      tr = H[p - 1][p - 1] + H[p][p];
      det = H[p - 1][p - 1] * H[p][p] - H[p - 1][p] * H[p][p - 1];
    }

    let x = H[l][l] * H[l][l] + H[l][l + 1] * H[l + 1][l] - tr * H[l][l] + det;
    let y = H[l + 1][l] * (H[l][l] + H[l + 1][l + 1] - tr);
    let z = H[l + 1][l] * H[l + 2][l + 1];

    for (let k = l; k < p - 1; k++) {
      const h = houseVec([x, y, z]);
      if (h) {
        const c0 = Math.max(l, k - 1);
        applyLeft(H, h.v, h.beta, k, c0, n);
        applyRight(H, h.v, h.beta, k, 0, Math.min(k + 4, p + 1));
        if (k > l) {
          H[k][k - 1] = h.top;
          H[k + 1][k - 1] = 0;
          H[k + 2][k - 1] = 0;
        }
      }
      x = H[k + 1][k];
      y = H[k + 2][k];
      if (k < p - 2) z = H[k + 3][k];
    }
    const h2 = houseVec([x, y]);
    if (h2) {
      applyLeft(H, h2.v, h2.beta, p - 1, Math.max(0, p - 2), n);
      applyRight(H, h2.v, h2.beta, p - 1, 0, p + 1);
      if (p - 2 >= l) {
        H[p - 1][p - 2] = h2.top;
        H[p][p - 2] = 0;
      }
    }
  }

  const vals = [];
  let i = 0;
  while (i < n) {
    if (i + 1 < n && Math.abs(H[i + 1][i]) > 1e-13 * (norm || 1)) {
      const pair = eig2(H[i][i], H[i][i + 1], H[i + 1][i], H[i + 1][i + 1]);
      vals.push(...pair.map((z) => ({ re: z.re * scale, im: z.im * scale })));
      i += 2;
    } else {
      vals.push({ re: H[i][i] * scale, im: 0 });
      i++;
    }
  }
  vals.sort((a, b) => Math.hypot(b.re, b.im) - Math.hypot(a.re, a.im) || b.re - a.re);
  return { eigenvalues: vals, sweeps: total, schur: H.map((r) => r.map((v) => v * scale)) };
}

export function svdJacobi(AIn, tol = 1e-12, maxSweeps = 100) {
  const m = AIn.length;
  const n = AIn[0].length;
  const scale = maxAbsMat(AIn);
  const transposed = m < n;
  const raw = transposed ? transpose(AIn) : cloneMat(AIn);
  const rows = raw.length;
  const k = raw[0].length;
  if (scale === 0) {
    const U = Array.from({ length: rows }, (_, i) => Array.from({ length: k }, (__, j) => (i === j ? 1 : 0)));
    const V = Array.from({ length: k }, (_, i) => Array.from({ length: k }, (__, j) => (i === j ? 1 : 0)));
    const sig = new Array(k).fill(0);
    return transposed ? { U: V, S: sig, V: U, sweeps: 0 } : { U, S: sig, V, sweeps: 0 };
  }
  const A = raw.map((r) => r.map((v) => v / scale));
  const W = Array.from({ length: k }, (_, j) => A.map((r) => r[j]));
  const Vc = Array.from({ length: k }, (_, i) => Array.from({ length: k }, (__, j) => (i === j ? 1 : 0)));

  let sweeps = 0;
  for (let sweep = 1; sweep <= maxSweeps; sweep++) {
    sweeps = sweep;
    let rotated = false;
    for (let i = 0; i < k - 1; i++) {
      for (let j = i + 1; j < k; j++) {
        const wi = W[i];
        const wj = W[j];
        const alpha = dot(wi, wi);
        const beta = dot(wj, wj);
        const gamma = dot(wi, wj);
        if (gamma === 0 || Math.abs(gamma) <= tol * Math.sqrt(alpha) * Math.sqrt(beta)) continue;
        rotated = true;
        const zeta = (beta - alpha) / (2 * gamma);
        const t = (zeta >= 0 ? 1 : -1) / (Math.abs(zeta) + Math.sqrt(1 + zeta * zeta));
        const c = 1 / Math.sqrt(1 + t * t);
        const s = c * t;
        W[i] = wi.map((a, idx) => c * a - s * wj[idx]);
        W[j] = wi.map((a, idx) => s * a + c * wj[idx]);
        const vi = Vc[i];
        const vj = Vc[j];
        Vc[i] = vi.map((a, idx) => c * a - s * vj[idx]);
        Vc[j] = vi.map((a, idx) => s * a + c * vj[idx]);
      }
    }
    if (!rotated) break;
  }

  let sigScaled = W.map((col) => vecNorm2(col));
  const order = sigScaled.map((_, i) => i).sort((a, b) => sigScaled[b] - sigScaled[a]);
  sigScaled = order.map((i) => sigScaled[i]);
  const Wo = order.map((i) => W[i]);
  const Vo = order.map((i) => Vc[i]);
  const sigTol = pivotTol(1.0, Math.max(rows, k));
  const Uo = Wo.map((col, idx) => (sigScaled[idx] > sigTol ? col.map((v) => v / sigScaled[idx]) : new Array(rows).fill(0)));
  const U = Array.from({ length: rows }, (_, r) => Array.from({ length: k }, (__, j) => Uo[j][r]));
  const V = Array.from({ length: k }, (_, r) => Array.from({ length: k }, (__, j) => Vo[j][r]));
  const sig = sigScaled.map((s) => s * scale);
  return transposed ? { U: V, S: sig, V: U, sweeps } : { U, S: sig, V, sweeps };
}

/* =========================================================================
   6. ODE Solvers (numethods/ode.py)
   ========================================================================= */

function addState(a, b, scale = 1) {
  if (Array.isArray(a)) return a.map((v, i) => v + scale * b[i]);
  return a + scale * b;
}

function odeGrid(t0, tEnd, h) {
  const span = tEnd - t0;
  const dir = span >= 0 ? 1 : -1;
  const ratio = Math.abs(span) / h;
  let n = Math.round(ratio);
  const exact = n >= 1 && Math.abs(ratio - n) <= 1e-9 * Math.max(1, ratio);
  if (!exact) n = Math.floor(ratio);
  const ts = [];
  for (let i = 0; i <= n; i++) ts.push(t0 + dir * i * h);
  if (exact) ts[ts.length - 1] = tEnd;
  else ts.push(tEnd);
  return ts;
}

export function odeSolveFixed(method, f, t0, y0, h, tEnd) {
  const ts = odeGrid(t0, tEnd, h);
  const ys = [Array.isArray(y0) ? y0.slice() : y0];
  let y = ys[0];

  function rk4Step(t, yc, hs) {
    const k1 = f(t, yc);
    const k2 = f(t + 0.5 * hs, addState(yc, k1, 0.5 * hs));
    const k3 = f(t + 0.5 * hs, addState(yc, k2, 0.5 * hs));
    const k4 = f(t + hs, addState(yc, k3, hs));
    if (Array.isArray(yc)) {
      return yc.map((v, i) => v + (hs / 6) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]));
    }
    return yc + (hs / 6) * (k1 + 2 * k2 + 2 * k3 + k4);
  }

  function implicitScalar(tNew, base, ch, guess) {
    let yn = guess;
    for (let it = 0; it < 40; it++) {
      const fy = f(tNew, yn);
      const g = yn - base - ch * fy;
      const d = Math.sqrt(EPS) * Math.max(1, Math.abs(yn));
      const df = (f(tNew, yn + d) - fy) / d;
      const denom = 1 - ch * df;
      if (denom === 0) break;
      const dy = -g / denom;
      yn += dy;
      if (Math.abs(dy) <= 1e-10 * (1 + Math.abs(yn))) return yn;
    }
    return yn;
  }

  const fs = [f(ts[0], y)];
  for (let i = 0; i < ts.length - 1; i++) {
    const t = ts[i];
    const hs = ts[i + 1] - t;
    let yn;
    if (method === 'euler') {
      yn = addState(y, f(t, y), hs);
    } else if (method === 'heun') {
      const k1 = f(t, y);
      const k2 = f(t + hs, addState(y, k1, hs));
      yn = addState(addState(y, k1, 0.5 * hs), k2, 0.5 * hs);
    } else if (method === 'rk2') {
      const k1 = f(t, y);
      const k2 = f(t + 0.5 * hs, addState(y, k1, 0.5 * hs));
      yn = addState(y, k2, hs);
    } else if (method === 'rk4') {
      yn = rk4Step(t, y, hs);
    } else if (method === 'backward_euler') {
      yn = implicitScalar(t + hs, y, hs, y);
    } else if (method === 'trapezoidal') {
      const base = y + 0.5 * hs * f(t, y);
      yn = implicitScalar(t + hs, base, 0.5 * hs, y);
    } else if (method === 'ab2') {
      if (i === 0) yn = rk4Step(t, y, hs);
      else yn = y + hs * (1.5 * fs[i] - 0.5 * fs[i - 1]);
    } else if (method === 'pc') {
      if (i === 0) yn = rk4Step(t, y, hs);
      else {
        const yPred = y + hs * (1.5 * fs[i] - 0.5 * fs[i - 1]);
        yn = y + 0.5 * hs * (fs[i] + f(ts[i + 1], yPred));
      }
    } else {
      yn = rk4Step(t, y, hs);
    }
    // Clamp blow-up for plotting readability
    if (!Array.isArray(yn) && (!Number.isFinite(yn) || Math.abs(yn) > 1e6)) {
      ys.push(Math.sign(yn || 1) * 1e6);
      return { ts: ts.slice(0, ys.length), ys, unstable: true };
    }
    y = yn;
    ys.push(y);
    if (method === 'ab2' || method === 'pc') fs.push(f(ts[i + 1], y));
  }
  return { ts, ys, unstable: false };
}

export function odeSolveAdaptive(kind, f, t0, y0, h0, tEnd, rtol = 1e-6, atol = 1e-9) {
  // Exact Fehlberg RK45 or Dormand-Prince DOPRI5 tableaux from numethods/ode.py
  const tab =
    kind === 'dopri'
      ? {
          C: [0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1, 1],
          A: [
            [],
            [1 / 5],
            [3 / 40, 9 / 40],
            [44 / 45, -56 / 15, 32 / 9],
            [19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729],
            [9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656],
            [35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84],
          ],
          B5: [35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84, 0],
          B4: [5179 / 57600, 0, 7571 / 16695, 393 / 640, -92097 / 339200, 187 / 2100, 1 / 40],
          fsal: true,
        }
      : {
          C: [0, 1 / 4, 3 / 8, 12 / 13, 1, 1 / 2],
          A: [
            [],
            [1 / 4],
            [3 / 32, 9 / 32],
            [1932 / 2197, -7200 / 2197, 7296 / 2197],
            [439 / 216, -8, 3680 / 513, -845 / 4104],
            [-8 / 27, 2, -3544 / 2565, 1859 / 4104, -11 / 40],
          ],
          B5: [16 / 135, 0, 6656 / 12825, 28561 / 56430, -9 / 50, 2 / 55],
          B4: [25 / 216, 0, 1408 / 2565, 2197 / 4104, -1 / 5, 0],
          fsal: false,
        };

  let t = t0;
  let y = y0;
  let hAbs = Math.abs(h0);
  const ts = [t];
  const ys = [y];
  const hs = [];
  let rejected = 0;
  let evals = 0;
  let fy = null;

  for (let steps = 0; steps < 5000; steps++) {
    const rem = Math.abs(tEnd - t);
    if (rem <= 4 * EPS * Math.max(1, Math.abs(tEnd))) break;
    const last = hAbs >= rem;
    const hStep = last ? rem : hAbs;
    if (fy === null) {
      fy = f(t, y);
      evals++;
    }
    const ks = [fy];
    for (let s = 1; s < tab.C.length; s++) {
      let yStage = y;
      for (let j = 0; j < tab.A[s].length; j++) {
        if (tab.A[s][j] !== 0) yStage += hStep * tab.A[s][j] * ks[j];
      }
      ks.push(f(t + tab.C[s] * hStep, yStage));
      evals++;
    }
    let y5 = y;
    let err = 0;
    for (let j = 0; j < tab.B5.length; j++) {
      y5 += hStep * tab.B5[j] * ks[j];
      err += hStep * (tab.B5[j] - tab.B4[j]) * ks[j];
    }
    const errNorm = Math.abs(err) / (atol + rtol * Math.max(Math.abs(y), Math.abs(y5)) || EPS);
    if (errNorm <= 1) {
      t = last ? tEnd : t + hStep;
      y = y5;
      ts.push(t);
      ys.push(y);
      hs.push(hStep);
      fy = tab.fsal ? ks[ks.length - 1] : null;
      const factor = errNorm === 0 ? 5.0 : Math.min(5.0, Math.max(0.2, 0.84 * Math.pow(errNorm, -0.2)));
      if (!last) hAbs = hStep * factor;
    } else {
      rejected++;
      hAbs = hStep * Math.max(0.2, 0.84 * Math.pow(errNorm, -0.2));
    }
  }
  return { ts, ys, hs, rejected, evals };
}

/* =========================================================================
   7. Differentiation & Quadrature (differentiation.py & quadrature.py)
   ========================================================================= */

export function optStep(x, power) {
  const h = Math.pow(EPS, power) * Math.max(1, Math.abs(x));
  return x + h - x;
}

export const diffMethods = {
  forward: (f, x, h = optStep(x, 1 / 2)) => (f(x + h) - f(x)) / h,
  backward: (f, x, h = optStep(x, 1 / 2)) => (f(x) - f(x - h)) / h,
  central: (f, x, h = optStep(x, 1 / 3)) => (f(x + h) - f(x - h)) / (2 * h),
  central4th: (f, x, h = optStep(x, 1 / 5)) => (-f(x + 2 * h) + 8 * f(x + h) - 8 * f(x - h) + f(x - 2 * h)) / (12 * h),
  richardson: (f, x, h = optStep(x, 1 / 5)) => (4 * diffMethods.central(f, x, h / 2) - diffMethods.central(f, x, h)) / 3,
  second: (f, x, h = optStep(x, 1 / 4)) => (f(x + h) - 2 * f(x) + f(x - h)) / (h * h),
};

export function trapezoidal(f, a, b, n) {
  const h = (b - a) / n;
  let s = 0.5 * (f(a) + f(b));
  for (let i = 1; i < n; i++) s += f(a + i * h);
  return h * s;
}

export function simpson(f, a, b, n) {
  const nn = n % 2 === 0 ? n : n + 1;
  const h = (b - a) / nn;
  let s = f(a) + f(b);
  for (let i = 1; i < nn; i++) s += (i % 2 === 1 ? 4 : 2) * f(a + i * h);
  return (h * s) / 3;
}

const glCache = new Map();
export function gaussLegendreNodes(n) {
  if (glCache.has(n)) return glCache.get(n);
  const x = new Array(n).fill(0);
  const w = new Array(n).fill(0);
  for (let i = 0; i < Math.floor((n + 1) / 2); i++) {
    let z = Math.cos((Math.PI * (i + 0.75)) / (n + 0.5));
    for (let it = 0; it < 100; it++) {
      let p1 = 1;
      let p2 = 0;
      for (let j = 1; j <= n; j++) {
        const next = ((2 * j - 1) * z * p1 - (j - 1) * p2) / j;
        p2 = p1;
        p1 = next;
      }
      const dp = (n * (z * p1 - p2)) / (z * z - 1);
      const dz = p1 / dp;
      z -= dz;
      if (Math.abs(dz) <= 4 * EPS) break;
    }
    let p1 = 1;
    let p2 = 0;
    for (let j = 1; j <= n; j++) {
      const next = ((2 * j - 1) * z * p1 - (j - 1) * p2) / j;
      p2 = p1;
      p1 = next;
    }
    const dp = (n * (z * p1 - p2)) / (z * z - 1);
    x[i] = -z;
    x[n - 1 - i] = z;
    w[i] = w[n - 1 - i] = 2 / ((1 - z * z) * dp * dp);
  }
  if (n % 2 === 1) x[Math.floor(n / 2)] = 0;
  const res = { x, w };
  glCache.set(n, res);
  return res;
}

export function gaussLegendre(f, a, b, n = 4, panels = 1) {
  const { x, w } = gaussLegendreNodes(n);
  const h = (b - a) / panels;
  const half = 0.5 * h;
  let total = 0;
  for (let k = 0; k < panels; k++) {
    const mid = a + (k + 0.5) * h;
    let s = 0;
    for (let i = 0; i < n; i++) s += w[i] * f(mid + half * x[i]);
    total += half * s;
  }
  return total;
}

export function adaptiveSimpson(f, a, b, tol = 1e-8, maxDepth = 30) {
  let evals = 0;
  const samplePoints = [];
  const evalF = (x) => {
    evals++;
    samplePoints.push(x);
    return f(x);
  };
  const fa = evalF(a);
  const fb = evalF(b);
  const m = 0.5 * (a + b);
  const fm = evalF(m);
  const whole = ((b - a) / 6) * (fa + 4 * fm + fb);

  function recurse(xa, xb, fxa, fxm, fxb, w, t, depth) {
    const xm = 0.5 * (xa + xb);
    const lm = 0.5 * (xa + xm);
    const rm = 0.5 * (xm + xb);
    const flm = evalF(lm);
    const frm = evalF(rm);
    const left = ((xm - xa) / 6) * (fxa + 4 * flm + fxm);
    const right = ((xb - xm) / 6) * (fxm + 4 * frm + fxb);
    const delta = left + right - w;
    if (Math.abs(delta) <= 15 * t || depth <= 0) {
      return left + right + delta / 15;
    }
    return (
      recurse(xa, xm, fxa, flm, fxm, left, 0.5 * t, depth - 1) +
      recurse(xm, xb, fxm, frm, fxb, right, 0.5 * t, depth - 1)
    );
  }

  const value = recurse(a, b, fa, fm, fb, whole, tol, maxDepth);
  return { value, evals, samplePoints };
}

export function romberg(f, a, b, tol = 1e-10, maxLevels = 10) {
  let h = b - a;
  const R = [[0.5 * h * (f(a) + f(b))]];
  for (let k = 1; k <= maxLevels; k++) {
    h *= 0.5;
    const nNew = 1 << (k - 1);
    let s = 0;
    for (let i = 0; i < nNew; i++) s += f(a + (2 * i + 1) * h);
    const row = [0.5 * R[k - 1][0] + h * s];
    for (let j = 1; j <= k; j++) {
      const p = Math.pow(4, j);
      row.push((p * row[j - 1] - R[k - 1][j - 1]) / (p - 1));
    }
    R.push(row);
    if (k >= 2 && relTolReached(row[k] - R[k - 1][k - 1], row[k], tol)) {
      return { value: row[k], table: R };
    }
  }
  return { value: R[R.length - 1][R.length - 1], table: R };
}

/* =========================================================================
   8. Curve Fitting & Levenberg-Marquardt (numethods/fitting.py)
   ========================================================================= */

export function polyFit(x, y, degree) {
  const lo = Math.min(...x);
  const hi = Math.max(...x);
  const shift = 0.5 * (lo + hi);
  const scale = hi > lo ? 0.5 * (hi - lo) : 1;
  const s = x.map((xi) => (xi - shift) / scale);
  const A = s.map((si) => Array.from({ length: degree + 1 }, (_, j) => Math.pow(si, j)));
  const scaledCoeffs = leastSquaresQR(A, y);
  return {
    scaledCoeffs,
    shift,
    scale,
    evaluate(t) {
      const st = (t - shift) / scale;
      let res = 0;
      for (let i = scaledCoeffs.length - 1; i >= 0; i--) res = res * st + scaledCoeffs[i];
      return res;
    },
  };
}

export function expFit(x, y) {
  const Y = y.map((v) => Math.log(v));
  const A = x.map((xi) => [1, xi]);
  const c = leastSquaresQR(A, Y);
  const a = Math.exp(c[0]);
  const b = c[1];
  return { a, b, evaluate: (t) => a * Math.exp(b * t) };
}

export function nonlinearFitLM(model, x, y, initParams, { lam0 = 1e-3, tol = 1e-8, maxIter = 80 } = {}) {
  let params = initParams.slice();
  let lam = lam0;
  const residuals = (p) => x.map((xi, i) => model(xi, p) - y[i]);
  let r = residuals(params);
  let resNorm = vecNorm2(r);
  const history = [];
  let converged = resNorm <= tol;
  let J = null;

  const computeJ = (p) => {
    const m = x.length;
    const n = p.length;
    return Array.from({ length: m }, (_, i) =>
      Array.from({ length: n }, (__, j) => {
        const h = optStep(p[j], 1 / 3);
        const pp = p.slice();
        const pm = p.slice();
        pp[j] += h;
        pm[j] -= h;
        return (model(x[i], pp) - model(x[i], pm)) / (2 * h);
      })
    );
  };

  for (let k = 0; k < maxIter && !converged; k++) {
    if (!J) J = computeJ(params);
    const n = params.length;
    const root = Math.sqrt(lam);
    const augA = [
      ...J,
      ...Array.from({ length: n }, (_, i) => Array.from({ length: n }, (__, j) => (i === j ? root : 0))),
    ];
    const augB = [...r.map((v) => -v), ...new Array(n).fill(0)];
    let delta;
    try {
      delta = leastSquaresQR(augA, augB);
    } catch {
      lam *= 10;
      if (lam > 1e16) break;
      continue;
    }
    const newParams = params.map((p, i) => p + delta[i]);
    const newR = residuals(newParams);
    const newNorm = vecNorm2(newR);
    const accepted = Number.isFinite(newNorm) && newNorm < resNorm;
    history.push({ iter: k, params: params.slice(), resNorm: newNorm, lam, status: accepted ? 'accepted' : 'rejected' });
    const stepSmall = Math.max(...delta.map((d, i) => Math.abs(d) / (1 + Math.abs(params[i])))) <= tol;
    if (accepted) {
      const decSmall = resNorm - newNorm <= tol * resNorm;
      params = newParams;
      r = newR;
      resNorm = newNorm;
      J = null;
      lam = Math.max(lam / 10, 1e-12);
      if (resNorm <= tol || stepSmall || decSmall) converged = true;
    } else {
      if (stepSmall) converged = true;
      lam *= 10;
      if (lam > 1e16) break;
    }
  }
  return {
    params,
    resNorm,
    converged,
    history,
    evaluate: (t) => model(t, params),
  };
}

/* =========================================================================
   9. Boundary Value Problems (numethods/bvp.py)
   ========================================================================= */

export function solveTridiagonalPivoted(subIn, diagIn, supIn, rhsIn) {
  const n = diagIn.length;
  const sub = subIn.slice();
  const diag = diagIn.slice();
  const sup = supIn.slice();
  const sup2 = new Array(n).fill(0);
  const rhs = rhsIn.slice();

  let scale = 0;
  for (let i = 0; i < n; i++) {
    scale = Math.max(scale, Math.abs(sub[i]), Math.abs(diag[i]), Math.abs(sup[i]));
  }
  const tol = pivotTol(scale, n);

  for (let i = 0; i < n - 1; i++) {
    if (Math.abs(sub[i + 1]) > Math.abs(diag[i])) {
      [diag[i], sub[i + 1]] = [sub[i + 1], diag[i]];
      [sup[i], diag[i + 1]] = [diag[i + 1], sup[i]];
      [sup2[i], sup[i + 1]] = [sup[i + 1], sup2[i]];
      [rhs[i], rhs[i + 1]] = [rhs[i + 1], rhs[i]];
    }
    if (Math.abs(diag[i]) <= tol) throw new Error('SingularMatrixError: singular tridiagonal system');
    const mult = sub[i + 1] / diag[i];
    if (mult !== 0) {
      diag[i + 1] -= mult * sup[i];
      sup[i + 1] -= mult * sup2[i];
      rhs[i + 1] -= mult * rhs[i];
    }
  }
  if (Math.abs(diag[n - 1]) <= tol) throw new Error('SingularMatrixError: singular tridiagonal system');

  const x = new Array(n).fill(0);
  x[n - 1] = rhs[n - 1] / diag[n - 1];
  if (n >= 2) x[n - 2] = (rhs[n - 2] - sup[n - 2] * x[n - 1]) / diag[n - 2];
  for (let i = n - 3; i >= 0; i--) {
    x[i] = (rhs[i] - sup[i] * x[i + 1] - sup2[i] * x[i + 2]) / diag[i];
  }
  return x;
}

export function linearBVP(p, q, r, a, b, ya, yb, n = 50, bc = ['dirichlet', 'dirichlet']) {
  const h = (b - a) / n;
  const invH2 = 1 / (h * h);
  const inv2H = 1 / (2 * h);
  const xs = Array.from({ length: n + 1 }, (_, i) => (i === n ? b : a + i * h));
  const sub = new Array(n + 1).fill(0);
  const diag = new Array(n + 1).fill(0);
  const sup = new Array(n + 1).fill(0);
  const rhs = new Array(n + 1).fill(0);

  if (bc[0] === 'dirichlet') {
    diag[0] = 1;
    rhs[0] = ya;
  } else {
    const p0 = p(xs[0]);
    const q0 = q(xs[0]);
    const r0 = r(xs[0]);
    diag[0] = -2 * invH2 + q0;
    sup[0] = 2 * invH2;
    rhs[0] = r0 + (2 / h - p0) * ya;
  }

  for (let i = 1; i < n; i++) {
    const pi = p(xs[i]);
    const qi = q(xs[i]);
    const ri = r(xs[i]);
    sub[i] = invH2 - pi * inv2H;
    diag[i] = -2 * invH2 + qi;
    sup[i] = invH2 + pi * inv2H;
    rhs[i] = ri;
  }

  if (bc[1] === 'dirichlet') {
    diag[n] = 1;
    rhs[n] = yb;
  } else {
    const pn = p(xs[n]);
    const qn = q(xs[n]);
    const rn = r(xs[n]);
    sub[n] = 2 * invH2;
    diag[n] = -2 * invH2 + qn;
    rhs[n] = rn - (2 / h + pn) * yb;
  }

  const ys = solveTridiagonalPivoted(sub, diag, sup, rhs);
  return { xs, ys };
}

export function shootingBVP(f, a, b, ya, yb, s0 = 0, s1 = 1, h = 0.02, tol = 1e-9, maxIter = 50) {
  const sys = (t, y) => [y[1], f(t, y[0], y[1])];
  const shoot = (s) => {
    const sol = odeSolveFixed('rk4', sys, a, [ya, s], h, b);
    return { xs: sol.ts, ys: sol.ys.map((v) => v[0]), yEnd: sol.ys[sol.ys.length - 1][0] };
  };
  const history = [];
  const g = (s) => {
    const res = shoot(s);
    const miss = res.yEnd - yb;
    history.push({ iter: history.length, slope: s, residual: miss });
    return miss;
  };
  const g0 = g(s0);
  const g1 = g(s1);
  let slope;
  if (Math.abs(g0) <= tol) {
    slope = s0;
  } else if (Math.abs(g1) <= tol) {
    slope = s1;
  } else if ((g0 < 0 && g1 > 0) || (g0 > 0 && g1 < 0)) {
    const r = brentRoot(g, s0, s1, tol, maxIter);
    slope = r.root;
  } else {
    const r = secantRoot(g, s0, s1, tol, maxIter);
    slope = r.root;
  }
  const finalSol = shoot(slope);
  const converged = Number.isFinite(finalSol.yEnd) && Math.abs(finalSol.yEnd - yb) <= Math.max(tol * 100, 1e-5);
  return { converged, xs: finalSol.xs, ys: finalSol.ys, slope, history };
}

export function finiteDifferenceBVP(f, a, b, ya, yb, n = 50, tol = 1e-10, maxIter = 50, yInit = null) {
  const h = (b - a) / n;
  const invH2 = 1 / (h * h);
  const inv2H = 1 / (2 * h);
  const xs = Array.from({ length: n + 1 }, (_, i) => (i === n ? b : a + i * h));
  let y = yInit ? yInit.slice() : xs.map((x) => ya + ((yb - ya) * (x - a)) / (b - a));
  y[0] = ya;
  y[n] = yb;

  const evalRes = (yv) => {
    const res = new Array(n - 1).fill(0);
    for (let i = 1; i < n; i++) {
      const yp = (yv[i + 1] - yv[i - 1]) * inv2H;
      const ypp = (yv[i - 1] - 2 * yv[i] + yv[i + 1]) * invH2;
      res[i - 1] = ypp - f(xs[i], yv[i], yp);
    }
    return res;
  };

  let r = evalRes(y);
  let rnorm = vecNorm2(r);
  const history = [{ iter: 0, resNorm: rnorm, stepNorm: 0, alpha: 1 }];
  const stepBase = Math.cbrt(EPS);

  for (let k = 1; k <= maxIter; k++) {
    if (rnorm <= tol) return { converged: true, xs, ys: y, history };
    const m = n - 1;
    const sub = new Array(m).fill(0);
    const diag = new Array(m).fill(0);
    const sup = new Array(m).fill(0);
    const negR = r.map((v) => -v);

    for (let i = 1; i < n; i++) {
      const yi = y[i];
      const ypi = (y[i + 1] - y[i - 1]) * inv2H;
      const dy = stepBase * Math.max(1, Math.abs(yi));
      const dyp = stepBase * Math.max(1, Math.abs(ypi));
      const dfDy = (f(xs[i], yi + dy, ypi) - f(xs[i], yi - dy, ypi)) / (2 * dy);
      const dfDyp = (f(xs[i], yi, ypi + dyp) - f(xs[i], yi, ypi - dyp)) / (2 * dyp);
      const row = i - 1;
      if (row > 0) sub[row] = invH2 + dfDyp * inv2H;
      diag[row] = -2 * invH2 - dfDy;
      if (row < m - 1) sup[row] = invH2 - dfDyp * inv2H;
    }

    let delta;
    try {
      delta = solveTridiagonalPivoted(sub, diag, sup, negR);
    } catch (e) {
      return { converged: false, xs, ys: y, history, reason: e.message };
    }

    let alpha = 1.0;
    let yNew = y.slice();
    let rNew = r;
    let rnNew = Infinity;
    for (let bt = 0; bt < 16; bt++) {
      yNew = y.slice();
      for (let i = 1; i < n; i++) yNew[i] += alpha * delta[i - 1];
      rNew = evalRes(yNew);
      rnNew = vecNorm2(rNew);
      if (Number.isFinite(rnNew) && rnNew < (1 - 1e-4 * alpha) * rnorm) break;
      alpha *= 0.5;
    }

    const stepNorm = alpha * vecNorm2(delta);
    y = yNew;
    r = rNew;
    rnorm = rnNew;
    history.push({ iter: k, resNorm: rnorm, stepNorm, alpha });
    if (rnorm <= tol || stepNorm <= tol * (1 + vecNorm2(y))) {
      return { converged: true, xs, ys: y, history };
    }
  }
  return { converged: false, xs, ys: y, history, reason: 'max_iter reached' };
}

/* =========================================================================
   10. Optimization (numethods/optimization.py)
   ========================================================================= */

export function goldenSection(f, aIn, bIn, tol = 1e-10, maxIter = 500) {
  const phi = 0.5 * (Math.sqrt(5) - 1);
  let a = aIn;
  let b = bIn;
  let x1 = b - phi * (b - a);
  let x2 = a + phi * (b - a);
  let f1 = f(x1);
  let f2 = f(x2);
  const history = [];
  for (let k = 0; k < maxIter; k++) {
    const mid = 0.5 * (a + b);
    const width = b - a;
    history.push({ iter: k, a, b, x: f1 <= f2 ? x1 : x2, fx: Math.min(f1, f2), width });
    if (width <= tol * (1 + Math.abs(mid))) {
      const xm = f1 <= f2 ? x1 : x2;
      return { converged: true, x: xm, fx: Math.min(f1, f2), history };
    }
    if (f1 <= f2) {
      b = x2;
      x2 = x1;
      f2 = f1;
      x1 = b - phi * (b - a);
      f1 = f(x1);
    } else {
      a = x1;
      x1 = x2;
      f1 = f2;
      x2 = a + phi * (b - a);
      f2 = f(x2);
    }
  }
  const xm = f1 <= f2 ? x1 : x2;
  return { converged: false, x: xm, fx: Math.min(f1, f2), history };
}

export function brentMinimize(f, aIn, bIn, tol = 1e-10, maxIter = 500) {
  const cg = 0.5 * (3 - Math.sqrt(5));
  let a = aIn;
  let b = bIn;
  let x = a + cg * (b - a);
  let w = x;
  let v = x;
  let fx = f(x);
  let fw = fx;
  let fv = fx;
  let d = 0;
  let e = 0;
  const history = [];

  for (let k = 0; k < maxIter; k++) {
    const xm = 0.5 * (a + b);
    const tol1 = tol * Math.abs(x) + 1e-12;
    const tol2 = 2 * tol1;
    history.push({ iter: k, a, b, x, fx, width: b - a });
    if (Math.abs(x - xm) <= tol2 - 0.5 * (b - a)) {
      return { converged: true, x, fx, history };
    }
    let useGolden = true;
    if (Math.abs(e) > tol1) {
      const r = (x - w) * (fx - fv);
      let q = (x - v) * (fx - fw);
      let p = (x - v) * q - (x - w) * r;
      q = 2 * (q - r);
      if (q > 0) p = -p;
      q = Math.abs(q);
      const etemp = e;
      e = d;
      if (Math.abs(p) < Math.abs(0.5 * q * etemp) && p > q * (a - x) && p < q * (b - x)) {
        d = p / q;
        const u = x + d;
        if (u - a < tol2 || b - u < tol2) d = x < xm ? tol1 : -tol1;
        useGolden = false;
      }
    }
    if (useGolden) {
      e = x >= xm ? a - x : b - x;
      d = cg * e;
    }
    const u = Math.abs(d) >= tol1 ? x + d : x + (d >= 0 ? tol1 : -tol1);
    const fu = f(u);
    if (fu <= fx) {
      if (u >= x) a = x;
      else b = x;
      v = w; fv = fw;
      w = x; fw = fx;
      x = u; fx = fu;
    } else {
      if (u < x) a = u;
      else b = u;
      if (fu <= fw || w === x) {
        v = w; fv = fw;
        w = u; fw = fu;
      } else if (fu <= fv || v === x || v === w) {
        v = u; fv = fu;
      }
    }
  }
  return { converged: false, x, fx, history };
}

function fdGrad(f, x) {
  const stepBase = Math.cbrt(EPS);
  return x.map((xi, i) => {
    const h = stepBase * Math.max(1, Math.abs(xi));
    const xp = x.slice();
    const xm = x.slice();
    xp[i] += h;
    xm[i] -= h;
    return (f(xp) - f(xm)) / (xp[i] - xm[i]);
  });
}

function fdHess(f, x) {
  const n = x.length;
  const h = x.map((xi) => Math.pow(EPS, 0.25) * Math.max(1, Math.abs(xi)));
  const H = Array.from({ length: n }, () => new Array(n).fill(0));
  const fx = f(x);
  for (let i = 0; i < n; i++) {
    const xp = x.slice();
    const xm = x.slice();
    xp[i] += h[i];
    xm[i] -= h[i];
    H[i][i] = (f(xp) - 2 * fx + f(xm)) / (h[i] * h[i]);
    for (let j = i + 1; j < n; j++) {
      const pp = x.slice(); pp[i] += h[i]; pp[j] += h[j];
      const pm = x.slice(); pm[i] += h[i]; pm[j] -= h[j];
      const mp = x.slice(); mp[i] -= h[i]; mp[j] += h[j];
      const mm = x.slice(); mm[i] -= h[i]; mm[j] -= h[j];
      const val = (f(pp) - f(pm) - f(mp) + f(mm)) / (4 * h[i] * h[j]);
      H[i][j] = H[j][i] = val;
    }
  }
  return H;
}

function armijoLineSearch(f, x, fx, g, d, alphaInit = 1.0, c1 = 1e-4) {
  const slope = dot(g, d);
  if (slope >= 0) return { alpha: 0, xNew: x.slice(), fNew: fx };
  let alpha = alphaInit;
  for (let bt = 0; bt < 40; bt++) {
    const xNew = x.map((v, i) => v + alpha * d[i]);
    const fNew = f(xNew);
    if (Number.isFinite(fNew) && fNew <= fx + c1 * alpha * slope) {
      return { alpha, xNew, fNew };
    }
    alpha *= 0.5;
  }
  const xNew = x.map((v, i) => v + alpha * d[i]);
  return { alpha, xNew, fNew: f(xNew) };
}

export function steepestDescent(f, x0, grad = null, tol = 1e-8, maxIter = 2000) {
  let x = x0.slice();
  let fx = f(x);
  let g = grad ? grad(x) : fdGrad(f, x);
  let gnorm = vecNorm2(g);
  const path = [x.slice()];
  const history = [{ iter: 0, fx, gnorm, alpha: 0 }];
  if (gnorm <= tol) return { converged: true, x, fx, history, path };

  let alphaInit = 1.0;
  for (let k = 1; k <= maxIter; k++) {
    const d = g.map((v) => -v);
    const { alpha, xNew, fNew } = armijoLineSearch(f, x, fx, g, d, alphaInit);
    const s = xNew.map((v, i) => v - x[i]);
    const gNew = grad ? grad(xNew) : fdGrad(f, xNew);
    const y = gNew.map((v, i) => v - g[i]);
    const sy = dot(s, y);
    if (sy > 1e-14) {
      alphaInit = Math.min(10, Math.max(1e-6, dot(s, s) / sy));
    } else {
      alphaInit = 1.0;
    }
    x = xNew;
    fx = fNew;
    g = gNew;
    gnorm = vecNorm2(g);
    path.push(x.slice());
    history.push({ iter: k, fx, gnorm, alpha });
    if (gnorm <= tol || (vecNorm2(s) <= tol * (1 + vecNorm2(x)) && gnorm <= Math.max(tol, 1e-6) * (1 + Math.abs(fx)))) {
      return { converged: true, x, fx, history, path };
    }
  }
  return { converged: false, x, fx, history, path };
}

export function bfgsOptimize(f, x0, grad = null, tol = 1e-8, maxIter = 500) {
  const n = x0.length;
  let x = x0.slice();
  let fx = f(x);
  let g = grad ? grad(x) : fdGrad(f, x);
  let gnorm = vecNorm2(g);
  const path = [x.slice()];
  const history = [{ iter: 0, fx, gnorm, alpha: 0 }];
  if (gnorm <= tol) return { converged: true, x, fx, history, path };

  let H = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (__, j) => (i === j ? 1 : 0)));
  let scaledInit = false;

  for (let k = 1; k <= maxIter; k++) {
    let d = matVec(H, g).map((v) => -v);
    if (dot(g, d) >= 0) {
      H = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (__, j) => (i === j ? 1 : 0)));
      d = g.map((v) => -v);
    }
    const { alpha, xNew, fNew } = armijoLineSearch(f, x, fx, g, d, 1.0);
    const s = xNew.map((v, i) => v - x[i]);
    const gNew = grad ? grad(xNew) : fdGrad(f, xNew);
    const y = gNew.map((v, i) => v - g[i]);
    const sy = dot(s, y);
    const yy = dot(y, y);
    if (!scaledInit && sy > 1e-14 && yy > 1e-14) {
      const gamma = sy / yy;
      for (let i = 0; i < n; i++) H[i][i] = gamma;
      scaledInit = true;
    }
    if (sy > 1e-14 * vecNorm2(s) * vecNorm2(y)) {
      const rho = 1 / sy;
      const Hy = matVec(H, y);
      const yHy = dot(y, Hy);
      const c1 = (1 + rho * yHy) * rho;
      for (let i = 0; i < n; i++) {
        for (let j = 0; j < n; j++) {
          H[i][j] += c1 * s[i] * s[j] - rho * (s[i] * Hy[j] + Hy[i] * s[j]);
        }
      }
    }
    x = xNew;
    fx = fNew;
    g = gNew;
    gnorm = vecNorm2(g);
    path.push(x.slice());
    history.push({ iter: k, fx, gnorm, alpha });
    if (gnorm <= tol || (vecNorm2(s) <= tol * (1 + vecNorm2(x)) && gnorm <= Math.max(tol, 1e-6) * (1 + Math.abs(fx)))) {
      return { converged: true, x, fx, history, path };
    }
  }
  return { converged: false, x, fx, history, path };
}

export function newtonOptimize(f, x0, grad = null, hess = null, tol = 1e-10, maxIter = 200) {
  const n = x0.length;
  let x = x0.slice();
  let fx = f(x);
  let g = grad ? grad(x) : fdGrad(f, x);
  let gnorm = vecNorm2(g);
  const path = [x.slice()];
  const history = [{ iter: 0, fx, gnorm, alpha: 0 }];
  if (gnorm <= tol) return { converged: true, x, fx, history, path };

  for (let k = 1; k <= maxIter; k++) {
    const Hraw = hess ? hess(x) : fdHess(f, x);
    // Symmetrize
    const H = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (__, j) => 0.5 * (Hraw[i][j] + Hraw[j][i])));
    let chol = choleskyDecompose(H);
    if (!chol.ok) {
      let minDiag = Infinity;
      for (let i = 0; i < n; i++) if (H[i][i] < minDiag) minDiag = H[i][i];
      let tau = minDiag <= 0 ? -minDiag + 1e-3 : 1e-3;
      for (let tries = 0; tries < 25; tries++) {
        const Hshift = H.map((row, i) => row.map((v, j) => (i === j ? v + tau : v)));
        chol = choleskyDecompose(Hshift);
        if (chol.ok) break;
        tau = Math.max(2 * tau, 1e-3);
      }
    }
    const d = chol.ok ? chol.solve(g.map((v) => -v)) : g.map((v) => -v);
    const { alpha, xNew, fNew } = armijoLineSearch(f, x, fx, g, d, 1.0);
    const s = xNew.map((v, i) => v - x[i]);
    x = xNew;
    fx = fNew;
    g = grad ? grad(x) : fdGrad(f, x);
    gnorm = vecNorm2(g);
    path.push(x.slice());
    history.push({ iter: k, fx, gnorm, alpha });
    if (gnorm <= tol || (vecNorm2(s) <= tol * (1 + vecNorm2(x)) && gnorm <= Math.max(tol, 1e-6) * (1 + Math.abs(fx)))) {
      return { converged: true, x, fx, history, path };
    }
  }
  return { converged: false, x, fx, history, path };
}

/* =========================================================================
   10B. Advanced Unconstrained, Nonsmooth & Global Optimization (v0.4.0)
   ========================================================================= */

function strongWolfeSearch(f, grad, x, fx, g, p, c1 = 1e-4, c2 = 0.9, maxIter = 25) {
  const g0 = dot(g, p);
  if (g0 >= 0) return { alpha: 0, xNew: x.slice(), fNew: fx, gNew: g.slice() };
  const evalAt = (a) => {
    const xn = x.map((v, i) => v + a * p[i]);
    const fn = f(xn);
    const gn = grad ? grad(xn) : fdGrad(f, xn);
    return { a, xn, fn, gn, dg: dot(gn, p) };
  };
  const zoom = (lo, hi) => {
    for (let z = 0; z < 20; z++) {
      const a = 0.5 * (lo.a + hi.a);
      const cur = evalAt(a);
      if (!Number.isFinite(cur.fn) || cur.fn > fx + c1 * a * g0 || cur.fn >= lo.fn) {
        hi = cur;
      } else {
        if (Math.abs(cur.dg) <= -c2 * g0) return cur;
        if (cur.dg * (hi.a - lo.a) >= 0) hi = lo;
        lo = cur;
      }
      if (Math.abs(hi.a - lo.a) <= 1e-13 * Math.max(1, Math.abs(lo.a))) return lo;
    }
    return lo;
  };
  let prev = { a: 0, xn: x.slice(), fn: fx, gn: g.slice(), dg: g0 };
  let alpha = 1.0;
  for (let i = 0; i < maxIter; i++) {
    const cur = evalAt(alpha);
    if (!Number.isFinite(cur.fn) || cur.fn > fx + c1 * alpha * g0 || (i > 0 && cur.fn >= prev.fn)) {
      const res = zoom(prev, cur);
      return { alpha: res.a, xNew: res.xn, fNew: res.fn, gNew: res.gn };
    }
    if (Math.abs(cur.dg) <= -c2 * g0) {
      return { alpha: cur.a, xNew: cur.xn, fNew: cur.fn, gNew: cur.gn };
    }
    if (cur.dg >= 0) {
      const res = zoom(cur, prev);
      return { alpha: res.a, xNew: res.xn, fNew: res.fn, gNew: res.gn };
    }
    prev = cur;
    alpha = Math.min(2 * alpha, 1e4);
  }
  return { alpha: prev.a, xNew: prev.xn, fNew: prev.fn, gNew: prev.gn };
}

export function lbfgsOptimize(f, x0, grad = null, m = 7, tol = 1e-9, maxIter = 400) {
  let x = x0.slice();
  let fx = f(x);
  let g = grad ? grad(x) : fdGrad(f, x);
  let gnorm = vecNorm2(g);
  const path = [x.slice()];
  const history = [{ iter: 0, fx, gnorm }];
  const sHist = [];
  const yHist = [];
  const rHist = [];

  for (let k = 1; k <= maxIter; k++) {
    if (gnorm <= tol * (1 + Math.abs(fx))) return { converged: true, x, fx, history, path };
    const q = g.slice();
    const len = sHist.length;
    const alphas = new Array(len);
    for (let i = len - 1; i >= 0; i--) {
      alphas[i] = rHist[i] * dot(sHist[i], q);
      for (let j = 0; j < q.length; j++) q[j] -= alphas[i] * yHist[i][j];
    }
    let gamma = 1.0;
    if (len > 0) {
      const yy = dot(yHist[len - 1], yHist[len - 1]);
      if (yy > 1e-18) gamma = dot(sHist[len - 1], yHist[len - 1]) / yy;
    }
    const r = q.map((v) => gamma * v);
    for (let i = 0; i < len; i++) {
      const beta = rHist[i] * dot(yHist[i], r);
      for (let j = 0; j < r.length; j++) r[j] += sHist[i][j] * (alphas[i] - beta);
    }
    let p = r.map((v) => -v);
    if (dot(g, p) >= 0) p = g.map((v) => -v);

    const ls = strongWolfeSearch(f, grad, x, fx, g, p);
    const s = ls.xNew.map((v, i) => v - x[i]);
    const y = ls.gNew.map((v, i) => v - g[i]);
    const sy = dot(s, y);
    if (sy > 1e-14 * vecNorm2(s) * vecNorm2(y)) {
      if (sHist.length >= m) {
        sHist.shift(); yHist.shift(); rHist.shift();
      }
      sHist.push(s); yHist.push(y); rHist.push(1 / sy);
    }
    x = ls.xNew; fx = ls.fNew; g = ls.gNew; gnorm = vecNorm2(g);
    path.push(x.slice());
    history.push({ iter: k, fx, gnorm });
    if (gnorm <= tol * (1 + Math.abs(fx))) return { converged: true, x, fx, history, path };
  }
  return { converged: false, x, fx, history, path };
}

export function nonlinearCG(f, x0, grad = null, betaMethod = 'pr+', tol = 1e-8, maxIter = 500) {
  let x = x0.slice();
  let fx = f(x);
  let g = grad ? grad(x) : fdGrad(f, x);
  let p = g.map((v) => -v);
  let gnorm = vecNorm2(g);
  const path = [x.slice()];
  const history = [{ iter: 0, fx, gnorm }];

  for (let k = 1; k <= maxIter; k++) {
    if (gnorm <= tol * (1 + Math.abs(fx))) return { converged: true, x, fx, history, path };
    if (dot(g, p) >= 0) p = g.map((v) => -v);
    const ls = strongWolfeSearch(f, grad, x, fx, g, p, 1e-4, 0.1);
    const gNew = ls.gNew;
    const y = gNew.map((v, i) => v - g[i]);
    const gg = dot(g, g);
    let beta = 0;
    if (gg > 1e-30) {
      if (betaMethod === 'fr') beta = dot(gNew, gNew) / gg;
      else if (betaMethod === 'hs') {
        const denom = dot(p, y);
        beta = Math.abs(denom) > 1e-30 ? Math.max(0, dot(gNew, y) / denom) : 0;
      } else {
        beta = Math.max(0, dot(gNew, y) / gg);
      }
    }
    p = gNew.map((v, i) => -v + beta * p[i]);
    x = ls.xNew; fx = ls.fNew; g = gNew; gnorm = vecNorm2(g);
    path.push(x.slice());
    history.push({ iter: k, fx, gnorm });
    if (gnorm <= tol * (1 + Math.abs(fx))) return { converged: true, x, fx, history, path };
  }
  return { converged: false, x, fx, history, path };
}

function trBoundaryStep(z, d, delta) {
  const dd = dot(d, d);
  const zd = dot(z, d);
  const zz = dot(z, z);
  const disc = Math.max(0, zd * zd - dd * (zz - delta * delta));
  const tau = dd > 0 ? (-zd + Math.sqrt(disc)) / dd : 0;
  return z.map((zi, i) => zi + tau * d[i]);
}

function trSteihaug(g, B, delta) {
  const n = g.length;
  const gnorm = vecNorm2(g);
  if (gnorm === 0) return new Array(n).fill(0);
  const tol = Math.min(0.5, Math.sqrt(gnorm)) * gnorm;
  let z = new Array(n).fill(0);
  let r = g.slice();
  let d = r.map((v) => -v);
  let rr = dot(r, r);
  for (let i = 0; i < Math.max(2 * n, 12); i++) {
    const Bd = matVec(B, d);
    const dBd = dot(d, Bd);
    if (dBd <= 0) return trBoundaryStep(z, d, delta);
    const alpha = rr / dBd;
    const zNext = z.map((v, j) => v + alpha * d[j]);
    if (vecNorm2(zNext) >= delta) return trBoundaryStep(z, d, delta);
    const rNext = r.map((v, j) => v + alpha * Bd[j]);
    const rrNext = dot(rNext, rNext);
    if (Math.sqrt(rrNext) <= tol) return zNext;
    const beta = rrNext / rr;
    d = rNext.map((v, j) => -v + beta * d[j]);
    z = zNext; r = rNext; rr = rrNext;
  }
  return z;
}

function trDogleg(g, B, delta) {
  const chol = choleskyDecompose(B);
  if (!chol.ok) return trSteihaug(g, B, delta);
  const pb = chol.solve(g.map((v) => -v));
  if (vecNorm2(pb) <= delta) return pb;
  const gBg = dot(g, matVec(B, g));
  if (gBg <= 0) return trSteihaug(g, B, delta);
  const au = dot(g, g) / gBg;
  const pu = g.map((v) => -au * v);
  if (vecNorm2(pu) >= delta) {
    const gn = vecNorm2(g);
    return g.map((v) => -(delta / gn) * v);
  }
  return trBoundaryStep(pu, pb.map((v, i) => v - pu[i]), delta);
}

export function trustRegionOptimize(f, x0, grad = null, hess = null, subproblem = 'steihaug', tol = 1e-9, maxIter = 200) {
  let x = x0.slice();
  let fx = f(x);
  let g = grad ? grad(x) : fdGrad(f, x);
  let delta = 1.0;
  const path = [x.slice()];
  const history = [{ iter: 0, fx, gnorm: vecNorm2(g), delta, rho: 1 }];

  for (let k = 1; k <= maxIter; k++) {
    const gnorm = vecNorm2(g);
    if (gnorm <= tol * (1 + Math.abs(fx))) return { converged: true, x, fx, history, path };
    const B = hess ? hess(x) : fdHess(f, x);
    const p = subproblem === 'dogleg' ? trDogleg(g, B, delta) : trSteihaug(g, B, delta);
    const pnorm = vecNorm2(p);
    const pred = -(dot(g, p) + 0.5 * dot(p, matVec(B, p)));
    const xt = x.map((v, i) => v + p[i]);
    const ft = f(xt);
    const ared = fx - ft;
    const rho = pred > 0 && Number.isFinite(ared) ? ared / pred : -1;
    if (rho < 0.25) delta *= 0.25;
    else if (rho > 0.75 && Math.abs(pnorm - delta) <= 1e-6 * Math.max(1, delta)) delta = Math.min(2 * delta, 100);
    if (rho > 0.1 && Number.isFinite(ft)) {
      x = xt; fx = ft; g = grad ? grad(x) : fdGrad(f, x);
      path.push(x.slice());
    }
    history.push({ iter: k, fx, gnorm: vecNorm2(g), delta, rho });
    if (vecNorm2(g) <= tol * (1 + Math.abs(fx))) return { converged: true, x, fx, history, path };
  }
  return { converged: false, x, fx, history, path };
}

export function nelderMead(f, x0, tol = 1e-8, maxIter = 500) {
  const n = x0.length;
  const simp = [x0.slice()];
  for (let i = 0; i < n; i++) {
    const v = x0.slice();
    v[i] += Math.abs(v[i]) > 1e-8 ? 0.05 * v[i] : 0.25;
    simp.push(v);
  }
  let fv = simp.map((v) => f(v));
  const simplices = [simp.map((v) => v.slice())];
  const path = [x0.slice()];
  const history = [{ iter: 0, fx: Math.min(...fv), spread: 1 }];

  for (let k = 1; k <= maxIter; k++) {
    const ord = fv.map((_, i) => i).sort((a, b) => fv[a] - fv[b]);
    const S = ord.map((i) => simp[i]);
    const F = ord.map((i) => fv[i]);
    for (let i = 0; i <= n; i++) { simp[i] = S[i]; fv[i] = F[i]; }

    const spread = fv[n] - fv[0];
    const diam = Math.max(...simp.slice(1).map((v) => vecNorm2(v.map((c, j) => c - simp[0][j]))));
    path.push(simp[0].slice());
    simplices.push(simp.map((v) => v.slice()));
    history.push({ iter: k, fx: fv[0], spread, diam });
    if (spread <= tol * (1 + Math.abs(fv[0])) && diam <= Math.sqrt(tol) * (1 + vecNorm2(simp[0]))) {
      return { converged: true, x: simp[0], fx: fv[0], history, path, simplices };
    }

    const cen = new Array(n).fill(0);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) cen[j] += simp[i][j] / n;
    const xr = cen.map((c, j) => c + (c - simp[n][j]));
    const fr = f(xr);
    if (fr < fv[0]) {
      const xe = cen.map((c, j) => c + 2 * (xr[j] - c));
      const fe = f(xe);
      if (fe < fr) { simp[n] = xe; fv[n] = fe; } else { simp[n] = xr; fv[n] = fr; }
    } else if (fr < fv[n - 1]) {
      simp[n] = xr; fv[n] = fr;
    } else {
      const xc = fr < fv[n]
        ? cen.map((c, j) => c + 0.5 * (xr[j] - c))
        : cen.map((c, j) => c + 0.5 * (simp[n][j] - c));
      const fc = f(xc);
      if (fc < Math.min(fr, fv[n])) {
        simp[n] = xc; fv[n] = fc;
      } else {
        for (let i = 1; i <= n; i++) {
          simp[i] = simp[0].map((c, j) => c + 0.5 * (simp[i][j] - c));
          fv[i] = f(simp[i]);
        }
      }
    }
  }
  return { converged: false, x: simp[0], fx: fv[0], history, path, simplices };
}

export function softThreshold(v, lam) {
  return v.map((x) => (x > lam ? x - lam : x < -lam ? x + lam : 0));
}

export function proximalGradientLasso(A, b, lam, accelerated = true, tol = 1e-9, maxIter = 400) {
  const m = A.length;
  const n = A[0].length;
  const AT = transpose(A);
  const fObj = (x) => {
    const r = matVec(A, x).map((v, i) => v - b[i]);
    return 0.5 * dot(r, r);
  };
  const gObj = (x) => {
    const r = matVec(A, x).map((v, i) => v - b[i]);
    return matVec(AT, r);
  };
  const fullObj = (x) => fObj(x) + lam * x.reduce((s, v) => s + Math.abs(v), 0);

  let x = new Array(n).fill(0);
  let y = x.slice();
  let t = 1.0;
  let step = 0.5;
  const history = [];

  for (let k = 0; k < maxIter; k++) {
    const fy = fObj(y);
    const gy = gObj(y);
    let xNext = x;
    for (let bt = 0; bt < 30; bt++) {
      xNext = softThreshold(y.map((v, i) => v - step * gy[i]), lam * step);
      const diff = xNext.map((v, i) => v - y[i]);
      const rhs = fy + dot(gy, diff) + (0.5 / step) * dot(diff, diff);
      if (fObj(xNext) <= rhs + 1e-12) break;
      step *= 0.5;
    }
    const diffX = xNext.map((v, i) => v - x[i]);
    const gMap = vecNorm2(diffX) / step;
    const Fval = fullObj(xNext);
    history.push({ iter: k, F: Fval, gMap });

    if (accelerated) {
      if (dot(y.map((v, i) => v - xNext[i]), diffX) > 0) {
        t = 1.0;
        y = xNext.slice();
      } else {
        const tNext = 0.5 * (1 + Math.sqrt(1 + 4 * t * t));
        const mom = (t - 1) / tNext;
        y = xNext.map((v, i) => v + mom * diffX[i]);
        t = tNext;
      }
    } else {
      y = xNext.slice();
    }
    x = xNext;
    step = Math.min(step * 1.15, 2.0);
    if (gMap <= tol * (1 + vecNorm2(x))) return { converged: true, x, F: Fval, history };
  }
  return { converged: false, x, F: fullObj(x), history };
}

export function admmLasso(A, b, lam, rho = 1.5, tolAbs = 1e-9, tolRel = 1e-7, maxIter = 400) {
  const n = A[0].length;
  const AT = transpose(A);
  const AtA = matMul(AT, A);
  for (let i = 0; i < n; i++) AtA[i][i] += rho;
  const chol = choleskyDecompose(AtA);
  const Atb = matVec(AT, b);
  const fullObj = (z) => {
    const r = matVec(A, z).map((v, i) => v - b[i]);
    return 0.5 * dot(r, r) + lam * z.reduce((s, v) => s + Math.abs(v), 0);
  };

  let x = new Array(n).fill(0);
  let z = new Array(n).fill(0);
  let u = new Array(n).fill(0);
  const thresh = lam / rho;
  const sqn = Math.sqrt(n);
  const history = [];

  for (let k = 0; k < maxIter; k++) {
    x = chol.solve(Atb.map((v, i) => v + rho * (z[i] - u[i])));
    const zOld = z;
    z = softThreshold(x.map((v, i) => v + u[i]), thresh);
    const rVec = x.map((v, i) => v - z[i]);
    u = u.map((v, i) => v + rVec[i]);
    const rNorm = vecNorm2(rVec);
    const sNorm = rho * vecNorm2(z.map((v, i) => v - zOld[i]));
    const Fval = fullObj(z);
    history.push({ iter: k, F: Fval, rNorm, sNorm });
    if (
      rNorm <= sqn * tolAbs + tolRel * Math.max(vecNorm2(x), vecNorm2(z)) &&
      sNorm <= sqn * tolAbs + tolRel * rho * vecNorm2(u)
    ) {
      return { converged: true, x: z, F: Fval, history };
    }
  }
  return { converged: false, x: z, F: fullObj(z), history };
}

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function differentialEvolution(f, bounds, popSize = 28, maxIter = 160, seed = 7) {
  const rng = mulberry32(seed);
  const n = bounds.length;
  const pop = Array.from({ length: popSize }, () => bounds.map(([lo, hi]) => lo + rng() * (hi - lo)));
  const fv = pop.map((ind) => f(ind));
  let bestIdx = 0;
  for (let i = 1; i < popSize; i++) if (fv[i] < fv[bestIdx]) bestIdx = i;
  const history = [];
  const bestPath = [pop[bestIdx].slice()];

  for (let gen = 0; gen < maxIter; gen++) {
    for (let i = 0; i < popSize; i++) {
      let r1, r2, r3;
      do { r1 = Math.floor(rng() * popSize); } while (r1 === i);
      do { r2 = Math.floor(rng() * popSize); } while (r2 === i || r2 === r1);
      do { r3 = Math.floor(rng() * popSize); } while (r3 === i || r3 === r1 || r3 === r2);
      const jRand = Math.floor(rng() * n);
      const trial = bounds.map(([lo, hi], j) => {
        if (rng() < 0.8 || j === jRand) {
          let v = pop[r1][j] + 0.7 * (pop[r2][j] - pop[r3][j]);
          if (v < lo || v > hi) v = lo + rng() * (hi - lo);
          return v;
        }
        return pop[i][j];
      });
      const ft = f(trial);
      if (Number.isFinite(ft) && ft <= fv[i]) {
        pop[i] = trial;
        fv[i] = ft;
        if (ft < fv[bestIdx]) {
          bestIdx = i;
          bestPath.push(trial.slice());
        }
      }
    }
    const meanF = fv.reduce((a, b) => a + b, 0) / popSize;
    const stdF = Math.sqrt(fv.reduce((s, v) => s + (v - meanF) ** 2, 0) / popSize);
    history.push({ gen, fBest: fv[bestIdx], stdF });
    if (stdF <= 1e-7 * (1 + Math.abs(fv[bestIdx]))) break;
  }
  return { x: pop[bestIdx], fx: fv[bestIdx], history, bestPath, population: pop };
}

export function simulatedAnnealing(f, bounds, x0, temp0 = 25, cooling = 0.997, maxIter = 3000, seed = 42) {
  const rng = mulberry32(seed);
  const widths = bounds.map(([lo, hi]) => hi - lo);
  const gauss = () => {
    const u1 = Math.max(rng(), 1e-12);
    const u2 = rng();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  };
  let x = x0.slice();
  let fx = f(x);
  let xBest = x.slice();
  let fBest = fx;
  let temp = temp0;
  const history = [];
  const bestPath = [xBest.slice()];
  const stride = Math.max(1, Math.floor(maxIter / 80));

  for (let k = 0; k < maxIter; k++) {
    const scale = 0.25 * Math.sqrt(Math.max(temp / temp0, 1e-10));
    const cand = bounds.map(([lo, hi], i) => {
      let v = x[i] + gauss() * scale * widths[i];
      if (v < lo) v = lo + ((lo - v) % widths[i]);
      else if (v > hi) v = hi - ((v - hi) % widths[i]);
      return Math.min(Math.max(v, lo), hi);
    });
    const fc = f(cand);
    const df = fc - fx;
    if (Number.isFinite(fc) && (df <= 0 || rng() < Math.exp(-df / Math.max(temp, 1e-30)))) {
      x = cand; fx = fc;
      if (fx < fBest) {
        xBest = x.slice(); fBest = fx;
        bestPath.push(xBest.slice());
      }
    }
    if (k % stride === 0 || k === maxIter - 1) history.push({ iter: k, fBest, fCurr: fx, temp });
    temp *= cooling;
  }
  return { x: xBest, fx: fBest, history, bestPath };
}

/* =========================================================================
   11. Constrained Optimization (numethods/constrained.py)
   ========================================================================= */

function projectBox(x, bounds) {
  return x.map((v, i) => {
    const [lo, hi] = bounds[i];
    if (lo !== null && v < lo) return lo;
    if (hi !== null && v > hi) return hi;
    return v;
  });
}

function projGradNorm(x, g, bounds) {
  const px = projectBox(x.map((v, i) => v - g[i]), bounds);
  return vecNorm2(x.map((v, i) => v - px[i]));
}

export function projectedGradient(f, x0, bounds, grad = null, tol = 1e-7, maxIter = 800) {
  let x = projectBox(x0, bounds);
  let fx = f(x);
  let g = grad ? grad(x) : fdGrad(f, x);
  const path = [x.slice()];
  const history = [{ iter: 0, fx, pgNorm: projGradNorm(x, g, bounds) }];
  let alphaInit = 1.0;

  for (let k = 1; k <= maxIter; k++) {
    const pg = projGradNorm(x, g, bounds);
    if (pg <= tol * (1 + Math.abs(fx))) return { converged: true, x, fx, history, path };
    let alpha = alphaInit;
    let xNew = x;
    let fNew = fx;
    for (let bt = 0; bt < 40; bt++) {
      xNew = projectBox(x.map((v, i) => v - alpha * g[i]), bounds);
      fNew = f(xNew);
      const s = xNew.map((v, i) => v - x[i]);
      if (Number.isFinite(fNew) && fNew <= fx + 1e-4 * dot(g, s)) break;
      alpha *= 0.5;
    }
    const s = xNew.map((v, i) => v - x[i]);
    const gNew = grad ? grad(xNew) : fdGrad(f, xNew);
    const y = gNew.map((v, i) => v - g[i]);
    const sy = dot(s, y);
    alphaInit = sy > 1e-14 ? Math.min(10, Math.max(1e-6, dot(s, s) / sy)) : 1.0;
    x = xNew; fx = fNew; g = gNew;
    path.push(x.slice());
    history.push({ iter: k, fx, pgNorm: projGradNorm(x, g, bounds) });
    if (projGradNorm(x, g, bounds) <= tol * (1 + Math.abs(fx))) return { converged: true, x, fx, history, path };
  }
  return { converged: false, x, fx, history, path };
}

export function projectedNewton(f, x0, bounds, grad = null, hess = null, tol = 1e-9, maxIter = 150) {
  let x = projectBox(x0, bounds);
  let fx = f(x);
  let g = grad ? grad(x) : fdGrad(f, x);
  const n = x.length;
  const path = [x.slice()];
  const history = [{ iter: 0, fx, pgNorm: projGradNorm(x, g, bounds) }];

  for (let k = 1; k <= maxIter; k++) {
    const pg = projGradNorm(x, g, bounds);
    if (pg <= tol * (1 + Math.abs(fx))) return { converged: true, x, fx, history, path };
    const epsAct = Math.min(1e-6, pg);
    const freeIdx = [];
    const bindingIdx = [];
    for (let i = 0; i < n; i++) {
      const [lo, hi] = bounds[i];
      const atLo = lo !== null && x[i] <= lo + epsAct && g[i] > 0;
      const atHi = hi !== null && x[i] >= hi - epsAct && g[i] < 0;
      if (atLo || atHi) bindingIdx.push(i);
      else freeIdx.push(i);
    }
    const H = hess ? hess(x) : fdHess(f, x);
    const p = new Array(n).fill(0);
    for (const i of bindingIdx) p[i] = -g[i];
    if (freeIdx.length > 0) {
      const nf = freeIdx.length;
      const Hff = Array.from({ length: nf }, (_, a) => Array.from({ length: nf }, (__, b) => 0.5 * (H[freeIdx[a]][freeIdx[b]] + H[freeIdx[b]][freeIdx[a]])));
      const gf = freeIdx.map((i) => g[i]);
      let chol = choleskyDecompose(Hff);
      if (!chol.ok) {
        let tau = 1e-3;
        for (let t = 0; t < 20 && !chol.ok; t++) {
          chol = choleskyDecompose(Hff.map((r, a) => r.map((v, b) => (a === b ? v + tau : v))));
          tau *= 4;
        }
      }
      const pf = chol.ok ? chol.solve(gf.map((v) => -v)) : gf.map((v) => -v);
      freeIdx.forEach((idx, a) => { p[idx] = pf[a]; });
    }
    let alpha = 1.0;
    let xNew = x;
    let fNew = fx;
    for (let bt = 0; bt < 40; bt++) {
      xNew = projectBox(x.map((v, i) => v + alpha * p[i]), bounds);
      fNew = f(xNew);
      const s = xNew.map((v, i) => v - x[i]);
      if (Number.isFinite(fNew) && fNew <= fx + 1e-4 * dot(g, s)) break;
      alpha *= 0.5;
    }
    x = xNew; fx = fNew; g = grad ? grad(x) : fdGrad(f, x);
    path.push(x.slice());
    history.push({ iter: k, fx, pgNorm: projGradNorm(x, g, bounds) });
    if (projGradNorm(x, g, bounds) <= tol * (1 + Math.abs(fx))) return { converged: true, x, fx, history, path };
  }
  return { converged: false, x, fx, history, path };
}

export function simplexLP2D(c, Aub, bub) {
  // Two-Phase Simplex (Bland's rule) for min c^T x s.t. Aub x <= bub, x >= 0
  const n = c.length;
  const m = Aub.length;
  const nSlacks = m;
  const nReal = n + nSlacks;
  const artCols = [];
  let artCol = nReal;
  const rows = [];
  for (let i = 0; i < m; i++) {
    let row = Aub[i].slice();
    let rhs = bub[i];
    let sgn = 1;
    if (rhs < 0) {
      row = row.map((v) => -v);
      rhs = -rhs;
      sgn = -1;
    }
    rows.push({ row, rhs, sgn, idx: i });
    if (sgn < 0) artCols.push(artCol++);
  }
  const nTot = artCol;
  let tab = Array.from({ length: m + 1 }, () => new Array(nTot + 1).fill(0));
  let basis = new Array(m).fill(0);
  let aPtr = nReal;
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < n; j++) tab[i][j] = rows[i].row[j];
    tab[i][n + i] = rows[i].sgn;
    tab[i][nTot] = rows[i].rhs;
    if (rows[i].sgn > 0) basis[i] = n + i;
    else { tab[i][aPtr] = 1; basis[i] = aPtr++; }
  }

  const extractX = (tb, bs, cols) => {
    const xv = new Array(n).fill(0);
    for (let i = 0; i < bs.length; i++) if (bs[i] < n) xv[bs[i]] = Math.max(0, tb[i][cols]);
    return xv;
  };

  const pivot = (tb, bs, r, col) => {
    const pv = tb[r][col];
    for (let j = 0; j < tb[r].length; j++) tb[r][j] /= pv;
    for (let i = 0; i < tb.length; i++) {
      if (i === r) continue;
      const f = tb[i][col];
      if (f !== 0) for (let j = 0; j < tb[i].length; j++) tb[i][j] -= f * tb[r][j];
    }
    bs[r] = col;
  };

  const path = [];
  const history = [];
  const runPhase = (tb, bs, cols, phase) => {
    const mm = bs.length;
    for (let it = 0; it < 200; it++) {
      let enter = -1;
      for (let j = 0; j < cols; j++) if (tb[mm][j] < -1e-10) { enter = j; break; }
      if (enter < 0) return;
      let leave = -1;
      let minR = Infinity;
      for (let i = 0; i < mm; i++) {
        if (tb[i][enter] > 1e-10) {
          const ratio = tb[i][cols] / tb[i][enter];
          if (ratio < minR - 1e-12 || (Math.abs(ratio - minR) <= 1e-12 && bs[i] < bs[leave])) {
            minR = ratio; leave = i;
          }
        }
      }
      if (leave < 0) return;
      pivot(tb, bs, leave, enter);
      const curX = extractX(tb, bs, cols);
      if (phase === 'Phase II') path.push(curX.slice());
      history.push({ iter: history.length, phase, enter, leave, obj: dot(c, curX), x: curX });
    }
  };

  if (artCols.length > 0) {
    for (const ac of artCols) tab[m][ac] = 1;
    for (let i = 0; i < m; i++) if (basis[i] >= nReal) for (let j = 0; j <= nTot; j++) tab[m][j] -= tab[i][j];
    runPhase(tab, basis, nTot, 'Phase I');
    tab = tab.slice(0, m).map((r) => r.slice(0, nReal).concat([r[nTot]])).concat([new Array(nReal + 1).fill(0)]);
  }
  path.push(extractX(tab, basis, nReal));
  tab[m] = new Array(nReal + 1).fill(0);
  for (let j = 0; j < n; j++) tab[m][j] = c[j];
  for (let i = 0; i < m; i++) {
    const cb = tab[m][basis[i]];
    if (cb !== 0) for (let j = 0; j <= nReal; j++) tab[m][j] -= cb * tab[i][j];
  }
  runPhase(tab, basis, nReal, 'Phase II');
  const x = extractX(tab, basis, nReal);
  return { x, obj: dot(c, x), path, history };
}

export function interiorPointLP(cOrig, Aub, bub, tol = 1e-9, maxIter = 80) {
  const n0 = cOrig.length;
  const m = Aub.length;
  const n = n0 + m;
  const c = cOrig.concat(new Array(m).fill(0));
  const A = Aub.map((r, i) => r.concat(Array.from({ length: m }, (__, j) => (i === j ? 1 : 0))));
  const b = bub.slice();

  const solveNormal = (d2, rhs) => {
    const M = Array.from({ length: m }, (_, i) =>
      Array.from({ length: m }, (__, j) => {
        let s = 0;
        for (let k = 0; k < n; k++) s += A[i][k] * d2[k] * A[j][k];
        return s;
      })
    );
    let reg = 0;
    for (let t = 0; t < 8; t++) {
      const Mt = M.map((r, i) => r.map((v, j) => (i === j ? v + reg : v)));
      const chol = choleskyDecompose(Mt);
      if (chol.ok) return chol.solve(rhs);
      reg = reg === 0 ? 1e-12 : reg * 100;
    }
    return luDecompose(M).solve(rhs);
  };
  const Atv = (v) => Array.from({ length: n }, (_, j) => A.reduce((s, row, i) => s + row[j] * v[i], 0));
  const maxStep = (v, dv) => {
    let a = 1;
    for (let i = 0; i < v.length; i++) if (dv[i] < 0) a = Math.min(a, -v[i] / dv[i]);
    return Math.max(0, a);
  };

  // Mehrotra starting point
  const ones = new Array(n).fill(1);
  let x = Atv(solveNormal(ones, b));
  let y = solveNormal(ones, A.map((r) => dot(r, c)));
  let s = Atv(y).map((v, j) => c[j] - v);
  const dx = Math.max(-1.5 * Math.min(...x), 0);
  const ds = Math.max(-1.5 * Math.min(...s), 0);
  x = x.map((v) => v + dx); s = s.map((v) => v + ds);
  const xs = dot(x, s);
  const dxh = 0.5 * xs / Math.max(s.reduce((a, b) => a + b, 0), 1e-12);
  const dsh = 0.5 * xs / Math.max(x.reduce((a, b) => a + b, 0), 1e-12);
  x = x.map((v) => Math.max(v + dxh, 1));
  s = s.map((v) => Math.max(v + dsh, 1));

  const path = [x.slice(0, n0)];
  const history = [];
  const nb = vecNorm2(b);
  const nc = vecNorm2(c);

  for (let k = 0; k < maxIter; k++) {
    const rb = A.map((r, i) => dot(r, x) - b[i]);
    const rc = Atv(y).map((v, j) => v + s[j] - c[j]);
    const mu = dot(x, s) / n;
    const pRes = vecNorm2(rb) / (1 + nb);
    const dRes = vecNorm2(rc) / (1 + nc);
    const obj = dot(cOrig, x.slice(0, n0));
    history.push({ iter: k, obj, pRes, dRes, mu });
    if (pRes <= tol && dRes <= tol && mu <= tol * (1 + Math.abs(obj))) {
      return { converged: true, x: x.slice(0, n0), obj, path, history };
    }
    const d2 = x.map((v, j) => v / s[j]);
    const rhsAff = rb.map((rbi, i) => -rbi + A[i].reduce((acc, aij, j) => acc + aij * (x[j] - d2[j] * rc[j]), 0));
    const dyAff = solveNormal(d2, rhsAff);
    const dsAff = Atv(dyAff).map((v, j) => -rc[j] - v);
    const dxAff = dsAff.map((v, j) => -x[j] - d2[j] * v);
    const apAff = maxStep(x, dxAff);
    const adAff = maxStep(s, dsAff);
    const muAff = x.reduce((acc, xj, j) => acc + (xj + apAff * dxAff[j]) * (s[j] + adAff * dsAff[j]), 0) / n;
    const sigma = Math.min(Math.max((muAff / mu) ** 3, 0), 1);

    const rxs = x.map((xj, j) => xj * s[j] + dxAff[j] * dsAff[j] - sigma * mu);
    const rhsCor = rb.map((rbi, i) => -rbi + A[i].reduce((acc, aij, j) => acc + aij * (rxs[j] / s[j] - d2[j] * rc[j]), 0));
    const dy = solveNormal(d2, rhsCor);
    const dsStep = Atv(dy).map((v, j) => -rc[j] - v);
    const dxStep = dsStep.map((v, j) => -rxs[j] / s[j] - d2[j] * v);
    const ap = Math.min(1, 0.995 * maxStep(x, dxStep));
    const ad = Math.min(1, 0.995 * maxStep(s, dsStep));
    x = x.map((v, j) => Math.max(v + ap * dxStep[j], 1e-24));
    y = y.map((v, i) => v + ad * dy[i]);
    s = s.map((v, j) => Math.max(v + ad * dsStep[j], 1e-24));
    path.push(x.slice(0, n0));
  }
  return { converged: false, x: x.slice(0, n0), obj: dot(cOrig, x.slice(0, n0)), path, history };
}

export function activeSetQP(Q, c, Aub = [], bub = [], x0 = null, Aeq = [], beq = [], tol = 1e-10, maxIter = 100) {
  const n = Q.length;
  const mEq = Aeq.length;
  const mUb = Aub.length;
  let x = x0 ? x0.slice() : new Array(n).fill(0);
  if (mUb > 0 && x0 === null) {
    // Simple feasible center fallback or caller provides feasible x0
    const res = simplexLP2D(new Array(n).fill(0), Aub, bub);
    x = res.x;
  }
  const solveKKT = (W, g) => {
    const rows = Aeq.concat(W.map((idx) => Aub[idx]));
    const mw = rows.length;
    const K = Array.from({ length: n + mw }, () => new Array(n + mw).fill(0));
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) K[i][j] = Q[i][j];
    for (let i = 0; i < mw; i++) {
      for (let j = 0; j < n; j++) { K[i + n][j] = rows[i][j]; K[j][i + n] = rows[i][j]; }
    }
    const rhs = g.map((v) => -v).concat(new Array(mw).fill(0));
    try {
      const sol = luDecompose(K).solve(rhs);
      return { p: sol.slice(0, n), lamEq: sol.slice(n, n + mEq), lamW: sol.slice(n + mEq) };
    } catch {
      return null;
    }
  };

  let W = [];
  for (let i = 0; i < mUb; i++) if (Math.abs(dot(Aub[i], x) - bub[i]) <= 1e-8) W.push(i);
  const path = [x.slice()];
  const history = [];

  for (let k = 0; k < maxIter; k++) {
    const g = matVec(Q, x).map((v, i) => v + c[i]);
    let res = solveKKT(W, g);
    while (!res && W.length > 0) { W.pop(); res = solveKKT(W, g); }
    if (!res) break;
    const { p, lamEq, lamW } = res;
    const obj = 0.5 * dot(x, matVec(Q, x)) + dot(c, x);
    if (vecNorm2(p) <= tol * (1 + vecNorm2(x))) {
      let minIdx = -1;
      let minVal = -tol;
      lamW.forEach((v, idx) => { if (v < minVal) { minVal = v; minIdx = idx; } });
      history.push({ iter: k, obj, pNorm: vecNorm2(p), alpha: 0, active: W.length });
      if (minIdx < 0) {
        const muUb = new Array(mUb).fill(0);
        W.forEach((ci, idx) => { muUb[ci] = Math.max(0, lamW[idx]); });
        return { converged: true, x, obj, muEq: lamEq, muUb, workingSet: W.slice(), path, history };
      }
      W.splice(minIdx, 1);
    } else {
      let alpha = 1.0;
      let block = -1;
      for (let i = 0; i < mUb; i++) {
        if (W.includes(i)) continue;
        const ap = dot(Aub[i], p);
        if (ap > 1e-12) {
          const step = (bub[i] - dot(Aub[i], x)) / ap;
          if (step < alpha) { alpha = Math.max(0, step); block = i; }
        }
      }
      x = x.map((v, i) => v + alpha * p[i]);
      if (block >= 0) W.push(block);
      path.push(x.slice());
      history.push({ iter: k, obj: 0.5 * dot(x, matVec(Q, x)) + dot(c, x), pNorm: vecNorm2(p), alpha, active: W.length });
    }
  }
  return { converged: false, x, obj: 0.5 * dot(x, matVec(Q, x)) + dot(c, x), muEq: [], muUb: new Array(mUb).fill(0), workingSet: W, path, history };
}

function evalVecC(cs, x) { return cs.map((fn) => fn(x)); }
function fdJacC(cs, x) { return cs.map((fn) => fdGrad(fn, x)); }
function cViol(ceq, cin) {
  return Math.max(0, ...ceq.map(Math.abs), ...cin.map((v) => Math.max(0, -v)));
}

export function penaltyMethodNLP(f, x0, grad, eqs = [], ineqs = [], mu0 = 1, muFactor = 10, tol = 1e-5, maxIter = 8) {
  let x = x0.slice();
  let mu = mu0;
  const path = [x.slice()];
  const history = [];
  for (let k = 0; k < maxIter; k++) {
    const qf = (v) => {
      const ceq = evalVecC(eqs, v);
      const cin = evalVecC(ineqs, v);
      const pen = ceq.reduce((s, c) => s + c * c, 0) + cin.reduce((s, c) => s + Math.min(0, c) ** 2, 0);
      return f(v) + 0.5 * mu * pen;
    };
    const qg = (v) => {
      const gv = grad(v).slice();
      if (eqs.length) {
        const ceq = evalVecC(eqs, v); const J = fdJacC(eqs, v);
        ceq.forEach((c, i) => { for (let d = 0; d < v.length; d++) gv[d] += mu * c * J[i][d]; });
      }
      if (ineqs.length) {
        const cin = evalVecC(ineqs, v); const J = fdJacC(ineqs, v);
        cin.forEach((c, j) => { if (c < 0) for (let d = 0; d < v.length; d++) gv[d] += mu * c * J[j][d]; });
      }
      return gv;
    };
    const sub = bfgsOptimize(qf, x, qg, Math.max(tol * 0.1, Math.min(1e-2, 1 / mu)), 300);
    x = sub.x;
    const viol = cViol(evalVecC(eqs, x), evalVecC(ineqs, x));
    path.push(x.slice());
    history.push({ iter: k, mu, fx: f(x), violation: viol });
    if (viol <= tol && k >= 1) return { converged: true, x, fx: f(x), path, history };
    mu *= muFactor;
  }
  return { converged: false, x, fx: f(x), path, history };
}

export function logBarrierNLP(f, x0, grad, ineqs, mu0 = 1, muFactor = 0.2, tol = 1e-7, maxIter = 14) {
  let x = x0.slice();
  let mu = mu0;
  const path = [x.slice()];
  const history = [];
  for (let k = 0; k < maxIter; k++) {
    const bf = (v) => {
      const cin = evalVecC(ineqs, v);
      if (cin.some((c) => c <= 0)) return Infinity;
      return f(v) - mu * cin.reduce((s, c) => s + Math.log(c), 0);
    };
    const bg = (v) => {
      const cin = evalVecC(ineqs, v);
      const gv = grad(v).slice();
      const J = fdJacC(ineqs, v);
      cin.forEach((c, j) => {
        const w = mu / Math.max(c, 1e-15);
        for (let d = 0; d < v.length; d++) gv[d] -= w * J[j][d];
      });
      return gv;
    };
    const sub = bfgsOptimize(bf, x, bg, Math.max(tol * 0.1, Math.min(1e-3, mu * 0.1)), 250);
    x = sub.x;
    const cin = evalVecC(ineqs, x);
    path.push(x.slice());
    history.push({ iter: k, mu, fx: f(x), gap: ineqs.length * mu, minSlack: Math.min(...cin) });
    if (ineqs.length * mu <= tol * (1 + Math.abs(f(x)))) {
      return { converged: true, x, fx: f(x), duals: cin.map((c) => mu / c), path, history };
    }
    mu *= muFactor;
  }
  const cin = evalVecC(ineqs, x);
  return { converged: true, x, fx: f(x), duals: cin.map((c) => mu / c), path, history };
}

export function augmentedLagrangianNLP(f, x0, grad, eqs = [], ineqs = [], mu0 = 1, muFactor = 5, tol = 1e-8, maxIter = 25) {
  let x = x0.slice();
  let lamEq = new Array(eqs.length).fill(0);
  let lamIn = new Array(ineqs.length).fill(0);
  let mu = mu0;
  let omega = Math.max(tol * 0.1, Math.min(1e-2, 1 / (1 + mu)));
  let prevEff = Infinity;
  const path = [x.slice()];
  const history = [];

  for (let k = 0; k < maxIter; k++) {
    const af = (v) => {
      let val = f(v);
      evalVecC(eqs, v).forEach((ci, i) => { val += -lamEq[i] * ci + 0.5 * mu * ci * ci; });
      evalVecC(ineqs, v).forEach((cj, j) => {
        if (cj <= lamIn[j] / mu) val += -lamIn[j] * cj + 0.5 * mu * cj * cj;
        else val += -(lamIn[j] * lamIn[j]) / (2 * mu);
      });
      return val;
    };
    const ag = (v) => {
      const gv = grad(v).slice();
      if (eqs.length) {
        const ceq = evalVecC(eqs, v); const J = fdJacC(eqs, v);
        ceq.forEach((ci, i) => { const w = -lamEq[i] + mu * ci; for (let d = 0; d < v.length; d++) gv[d] += w * J[i][d]; });
      }
      if (ineqs.length) {
        const cin = evalVecC(ineqs, v); const J = fdJacC(ineqs, v);
        cin.forEach((cj, j) => { const eff = Math.max(0, lamIn[j] - mu * cj); if (eff > 0) for (let d = 0; d < v.length; d++) gv[d] -= eff * J[j][d]; });
      }
      return gv;
    };
    const sub = bfgsOptimize(af, x, ag, omega, 250);
    x = sub.x;
    const ceq = evalVecC(eqs, x);
    const cin = evalVecC(ineqs, x);
    const viol = cViol(ceq, cin);
    const effViol = Math.max(0, ...ceq.map(Math.abs), ...cin.map((cj, j) => Math.abs(Math.min(cj, lamIn[j] / mu))));
    lamEq = lamEq.map((li, i) => li - mu * ceq[i]);
    lamIn = lamIn.map((lj, j) => Math.max(0, lj - mu * cin[j]));

    const gLag = grad(x).slice();
    if (eqs.length) { const J = fdJacC(eqs, x); lamEq.forEach((li, i) => { for (let d = 0; d < x.length; d++) gLag[d] -= li * J[i][d]; }); }
    if (ineqs.length) { const J = fdJacC(ineqs, x); lamIn.forEach((lj, j) => { for (let d = 0; d < x.length; d++) gLag[d] -= lj * J[j][d]; }); }
    const kktRes = vecNorm2(gLag);
    path.push(x.slice());
    history.push({ iter: k, mu, fx: f(x), violation: viol, kktRes });
    if (viol <= tol && kktRes <= tol * (1 + Math.abs(f(x)) + vecNorm2(lamEq.concat(lamIn)))) {
      return { converged: true, x, fx: f(x), lamEq, lamIn, path, history };
    }
    if (effViol > 0.25 * prevEff && effViol > tol) mu = Math.min(mu * muFactor, 1e8);
    omega = Math.max(tol * 0.1, Math.min(omega * 0.25, 1 / (1 + mu)));
    prevEff = effViol;
  }
  return { converged: false, x, fx: f(x), lamEq, lamIn, path, history };
}

export function sqpNLP(f, x0, grad, eqs = [], ineqs = [], tol = 1e-8, maxIter = 50) {
  const n = x0.length;
  let x = x0.slice();
  let B = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (__, j) => (i === j ? 1 : 0)));
  let lamEq = new Array(eqs.length).fill(0);
  let lamIn = new Array(ineqs.length).fill(0);
  let rhoMerit = 10.0;
  const path = [x.slice()];
  const history = [];

  for (let k = 0; k < maxIter; k++) {
    const fx = f(x);
    const gx = grad(x);
    const ceq = evalVecC(eqs, x);
    const cin = evalVecC(ineqs, x);
    const Jeq = eqs.length ? fdJacC(eqs, x) : [];
    const Jin = ineqs.length ? fdJacC(ineqs, x) : [];
    const viol = cViol(ceq, cin);

    const gLag = gx.slice();
    lamEq.forEach((li, i) => { for (let d = 0; d < n; d++) gLag[d] -= li * Jeq[i][d]; });
    lamIn.forEach((lj, j) => { for (let d = 0; d < n; d++) gLag[d] -= lj * Jin[j][d]; });
    const kktRes = vecNorm2(gLag);
    history.push({ iter: k, fx, violation: viol, kktRes });
    if (k > 0 && viol <= tol && kktRes <= tol * (1 + Math.abs(fx) + vecNorm2(lamEq.concat(lamIn)))) {
      return { converged: true, x, fx, lamEq, lamIn, path, history };
    }

    // QP subproblem: min 0.5 p^T B p + g^T p s.t. Jeq p = -ceq, -Jin p <= cin
    const Aub = Jin.map((r) => r.map((v) => -v));
    const bub = cin.slice();
    const beq = ceq.map((v) => -v);

    // Find feasible p0 for active-set QP
    let p0 = new Array(n).fill(0);
    if (Jeq.length > 0) {
      const mE = Jeq.length;
      const JJT = Array.from({ length: mE }, (_, a) => Array.from({ length: mE }, (__, b) => dot(Jeq[a], Jeq[b]) + (a === b ? 1e-12 : 0)));
      const y = luDecompose(JJT).solve(beq);
      p0 = Array.from({ length: n }, (_, d) => Jeq.reduce((s, r, a) => s + r[d] * y[a], 0));
    }
    for (let rep = 0; rep < 5; rep++) {
      let moved = false;
      for (let j = 0; j < Aub.length; j++) {
        const violJ = dot(Aub[j], p0) - bub[j];
        if (violJ > 1e-12) {
          const nn = dot(Aub[j], Aub[j]);
          if (nn > 1e-18) {
            const step = (violJ + 1e-9) / nn;
            for (let d = 0; d < n; d++) p0[d] -= step * Aub[j][d];
            moved = true;
          }
        }
      }
      if (!moved) break;
    }
    let qpRes = activeSetQP(B, gx, Aub, bub, p0, Jeq, beq, 1e-10, 60);
    if (Aub.some((r, j) => dot(r, qpRes.x) > bub[j] + 1e-6)) {
      // Fallback: solve linearized active constraints via projected step
      qpRes = { x: gx.map((v) => -v / Math.max(vecNorm2(gx), 1)), muEq: lamEq.map((v) => -v), muUb: lamIn };
    }
    const p = qpRes.x;
    const newLamEq = qpRes.muEq.map((v) => -v);
    const newLamIn = qpRes.muUb.slice();
    const maxLam = Math.max(0, ...newLamEq.map(Math.abs), ...newLamIn.map(Math.abs));
    rhoMerit = Math.max(rhoMerit, maxLam + 1.0);

    const merit = (v) => {
      const ce = evalVecC(eqs, v); const ci = evalVecC(ineqs, v);
      return f(v) + rhoMerit * (ce.reduce((s, c) => s + Math.abs(c), 0) + ci.reduce((s, c) => s + Math.max(0, -c), 0));
    };
    const phi0 = merit(x);
    const l1v = ceq.reduce((s, c) => s + Math.abs(c), 0) + cin.reduce((s, c) => s + Math.max(0, -c), 0);
    const Dphi = dot(gx, p) - rhoMerit * l1v;
    let alpha = 1.0;
    let xNew = x.map((v, i) => v + p[i]);
    for (let bt = 0; bt < 20; bt++) {
      xNew = x.map((v, i) => v + alpha * p[i]);
      if (merit(xNew) <= phi0 + 1e-4 * alpha * Math.min(Dphi, -1e-12)) break;
      alpha *= 0.5;
    }

    // Powell-damped BFGS update
    const s = xNew.map((v, i) => v - x[i]);
    const gLagOld = gx.slice();
    newLamEq.forEach((li, i) => { for (let d = 0; d < n; d++) gLagOld[d] -= li * Jeq[i][d]; });
    newLamIn.forEach((lj, j) => { for (let d = 0; d < n; d++) gLagOld[d] -= lj * Jin[j][d]; });
    const gLagNew = grad(xNew).slice();
    if (eqs.length) { const Jn = fdJacC(eqs, xNew); newLamEq.forEach((li, i) => { for (let d = 0; d < n; d++) gLagNew[d] -= li * Jn[i][d]; }); }
    if (ineqs.length) { const Jn = fdJacC(ineqs, xNew); newLamIn.forEach((lj, j) => { for (let d = 0; d < n; d++) gLagNew[d] -= lj * Jn[j][d]; }); }
    const y = gLagNew.map((v, i) => v - gLagOld[i]);
    const Bs = matVec(B, s);
    const sBs = dot(s, Bs);
    const sy = dot(s, y);
    if (sBs > 1e-16) {
      const theta = sy >= 0.2 * sBs ? 1.0 : (0.8 * sBs) / Math.max(sBs - sy, 1e-16);
      const r = y.map((yi, i) => theta * yi + (1 - theta) * Bs[i]);
      const sr = dot(s, r);
      if (sr > 1e-16) {
        for (let i = 0; i < n; i++) {
          for (let j = 0; j < n; j++) {
            B[i][j] += (r[i] * r[j]) / sr - (Bs[i] * Bs[j]) / sBs;
          }
        }
      }
    }
    x = xNew; lamEq = newLamEq; lamIn = newLamIn;
    path.push(x.slice());
  }
  return { converged: false, x, fx: f(x), lamEq, lamIn, path, history };
}


