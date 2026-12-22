/**
 * Live In-Browser Python Execution Engine (Pyodide WebAssembly CPython)
 * Fetches the ACTUAL numethods/*.py source files from the repository and mounts
 * them into CPython's virtual filesystem so users execute genuine package code.
 */

import { PACKAGE_FILES } from './catalog.js';

const PYODIDE_INDEX = 'https://cdn.jsdelivr.net/pyodide/v0.26.4/full/';
const RAW_GH_BASE = 'https://raw.githubusercontent.com/denizd1/numethods/main/numethods/';

export const PRESET_SCRIPTS = {
  linear: `from numethods import Matrix, Vector, LUDecomposition, GaussJordan, Cholesky, Jacobi, GaussSeidel, SOR, ConjugateGradient

# System from examples/demo.py
A = Matrix([[4, -1, 0],
            [-1, 4, -1],
            [0, -1, 3]])
b = Vector([15, 10, 10])

lu = LUDecomposition(A, record_steps=True)
x_lu = lu.solve(b)
print(f"LU solution:    {[round(v, 6) for v in x_lu.data]}")
print(f"det(A) = {lu.det():.4f},  cond_2(A) = {A.condition_number('2'):.6f}")
print(f"Cholesky:       {[round(v, 6) for v in Cholesky(A).solve(b).data]}")
print(f"Gauss-Jordan:   {[round(v, 6) for v in GaussJordan(A).solve(b).data]}")

print("\\nIterative convergence (scale-invariant tol=1e-12):")
for name, solver in [
    ("Jacobi",          Jacobi(A, b, tol=1e-12)),
    ("Gauss-Seidel",    GaussSeidel(A, b, tol=1e-12)),
    ("SOR (w=1.10)",    SOR(A, b, omega=1.10, tol=1e-12)),
    ("CG (Krylov)",     ConjugateGradient(A, b, tol=1e-12)),
    ("PCG (Jacobi)",    ConjugateGradient(A, b, tol=1e-12, preconditioner="jacobi")),
]:
    x = solver.solve()
    print(f"  {name:<15}: {len(solver.history):3d} iterations -> {[round(v, 6) for v in x.data]}")`,

  lauchli: `from numethods import Matrix, QRGramSchmidt, QRModifiedGramSchmidt, QRHouseholder

# Tutorial 3: Loss of orthogonality on the Läuchli matrix
def orth_error(Q):
    QtQ = Q.T @ Q
    return max(abs(QtQ[i, j] - (1.0 if i == j else 0.0))
               for i in range(QtQ.m) for j in range(QtQ.n))

print(f"{'eps':>8} | {'Classical GS':>14} | {'Modified GS':>14} | {'Householder':>14}")
print("-" * 60)
for eps in [1e-2, 1e-4, 1e-6, 1e-7, 1e-8]:
    L = Matrix([[1, 1, 1], [eps, 0, 0], [0, eps, 0], [0, 0, eps]])
    e_cgs = orth_error(QRGramSchmidt(L).Q)
    e_mgs = orth_error(QRModifiedGramSchmidt(L).Q)
    e_hh  = orth_error(QRHouseholder(L).Q)
    print(f"{eps:8.0e} | {e_cgs:14.3e} | {e_mgs:14.3e} | {e_hh:14.3e}")`,

  roots: `from numethods import Bisection, RegulaFalsi, Brent, NewtonRoot, NewtonSystem, Broyden, print_trace

# 1. Tutorial 4: Flat-left 1D equation g(x) = x^10 - 1 on [0, 1.3]
g  = lambda x: x**10 - 1
dg = lambda x: 10 * x**9

for name, solver in [
    ("Bisection",               Bisection(g, 0, 1.3, tol=1e-12)),
    ("RegulaFalsi (plain)",     RegulaFalsi(g, 0, 1.3, tol=1e-12, illinois=False, max_iter=10000)),
    ("RegulaFalsi (Illinois)",  RegulaFalsi(g, 0, 1.3, tol=1e-12)),
    ("Brent",                   Brent(g, 0, 1.3, tol=1e-12)),
    ("NewtonRoot (x0=0.8)",     NewtonRoot(g, dg, x0=0.8, tol=1e-12)),
]:
    steps = solver.trace()
    print(f"{name:<24}: root = {solver.solve():.15f}  ({len(steps)} steps)")

# 2. Multidimensional nonlinear system F(x, y) = [x^2 + y^2 - 4, x*y - 1] = 0
F = lambda v: [v[0]**2 + v[1]**2 - 4.0, v[0] * v[1] - 1.0]
ns = NewtonSystem(F, [2.0, 0.5], tol=1e-12)
br = Broyden(F, [2.0, 0.5], tol=1e-12)
print(f"\\n2D System NewtonSystem: {[round(c, 8) for c in ns.solve().data]}  ({len(ns.trace())-1} iters)")
print(f"2D System Broyden:      {[round(c, 8) for c in br.solve().data]}  ({len(br.trace())-1} iters)")`,

  interp: `from numethods import NewtonInterpolation, LagrangeInterpolation, CubicSpline, chebyshev_nodes

# Tutorial 5: Runge phenomenon on f(x) = 1 / (1 + 25x^2)
runge = lambda x: 1.0 / (1.0 + 25.0 * x**2)
grid = [-1.0 + 2.0 * i / 499 for i in range(500)]

print(f"{'nodes':>6} | {'Equispaced Poly':>16} | {'Chebyshev Poly':>16} | {'Natural Spline':>16}")
print("-" * 64)
for m in [6, 11, 21, 31]:
    xs_eq = [-1.0 + 2.0 * i / (m - 1) for i in range(m)]
    xs_ch = chebyshev_nodes(m, -1.0, 1.0)
    p_eq = NewtonInterpolation(xs_eq, [runge(x) for x in xs_eq])
    p_ch = LagrangeInterpolation(xs_ch, [runge(x) for x in xs_ch])
    spl  = CubicSpline(xs_eq, [runge(x) for x in xs_eq], bc="natural")
    err = lambda obj: max(abs(obj.evaluate(t) - runge(t)) for t in grid)
    print(f"{m:6d} | {err(p_eq):16.3e} | {err(p_ch):16.3e} | {err(spl):16.3e}")`,

  eigen: `import math
from numethods import Matrix, PowerIteration, InversePowerIteration, RayleighQuotientIteration, QREigenvalues, SVD
from numethods.exceptions import ConvergenceError

# Tutorial 6: Complex eigenvalues via scale-safe Francis double-shift QR
for name, M in [
    ("Symmetric 3x3",      Matrix([[6, 2, 1], [2, 3, 1], [1, 1, 1]])),
    ("Rotation (2x2)",     Matrix([[0, -1], [1, 0]])),
    ("Cyclic perm (3x3)",  Matrix([[0, 0, 1], [1, 0, 0], [0, 1, 0]])),
]:
    ev = QREigenvalues(M).eigenvalues()
    print(f"{name:<20}: {ev}")

# One-sided Jacobi SVD preserves tiny singular values where A^T A collapses
eps = 1e-9
A_2x2 = Matrix([[1.0, 1.0], [0.0, eps]])
s_j = SVD(A_2x2).singular_values()
AtA = A_2x2.T @ A_2x2
s_ata = [math.sqrt(max(l, 0.0)) for l in QREigenvalues(AtA).eigenvalues()]
print(f"\\n2x2 [[1, 1], [0, {eps:.0e}]]  (|det A| = sigma_1 * sigma_2 = {eps:.0e}):")
print(f"  float64 (A^T A)[1,1] = {AtA[1, 1]:.16f}  (rounded to 1 -> rank 1!)")
print(f"  One-sided Jacobi SVD : sigma_min = {s_j[1]:.6e},  s1*s2 = {s_j[0]*s_j[1]:.6e}")
print(f"  Naive sqrt(eig(A^TA)): sigma_min = {s_ata[1]:.6e},  s1*s2 = {s_ata[0]*s_ata[1]:.6e}")`,

  ode_stiff: `import math
from numethods import Euler, RK4, BackwardEuler, ODETrapezoidal, RK45, DormandPrince

# 1. Stiff IVP from Tutorial 7: y' = -100(y - sin t) + cos t
f_stiff = lambda t, y: -100.0 * (y - math.sin(t)) + math.cos(t)
exact = math.sin(2.0)
print("=== Stiff IVP (h = 0.05, |h*lambda| = 5.0) ===")
for name, cls in [("Euler", Euler), ("RK4", RK4), ("BackwardEuler", BackwardEuler), ("ODETrapezoidal", ODETrapezoidal)]:
    _, ys = cls(f_stiff, 0.0, 0.0, 0.05).solve(2.0)
    y2 = ys[-1]
    err = f"{abs(y2 - exact):.3e}" if math.isfinite(y2) and abs(y2) < 1e6 else "UNSTABLE"
    print(f"  {name:<16}: y(2) = {y2:12.5g}  |  err = {err}")

# 2. Radioactive decay chain system: A -> B -> C
lam_A, lam_B, A0 = math.log(2)/10.0, math.log(2)/3.0, 1000.0
decay = lambda t, y: [-lam_A * y[0], lam_A * y[0] - lam_B * y[1]]
ts, ys = DormandPrince(decay, 0.0, [A0, 0.0], h=0.5, rtol=1e-8).solve(50.0)
B_exact = A0 * lam_A / (lam_B - lam_A) * (math.exp(-lam_A * 50) - math.exp(-lam_B * 50))
print(f"\\n=== Decay Chain System (DormandPrince FSAL, {len(ts)-1} adaptive steps) ===")
print(f"  A(50) = {ys[-1][0]:.4f},  B(50) = {ys[-1][1]:.6f}  (Bateman exact = {B_exact:.6f})")`,

  quad_grav: `import math
from numethods import Simpson, GaussLegendre, AdaptiveSimpson, Romberg

# Tutorial 8: Buried horizontal cylinder gravity anomaly (Blakely 1995)
G, rho, z0, R, TO_MGAL = 6.674e-11, 2700.0, 50.0, 10.0, 1e5
gz_exact = 2 * G * rho * math.pi * R**2 * z0 / (z0**2) * TO_MGAL

def strip(zp):
    w = math.sqrt(max(R**2 - (zp - z0)**2, 0.0))
    return 2.0 * math.atan(w / zp)

g_th = lambda th: strip(z0 + R * math.sin(th)) * R * math.cos(th)
gl6  = 2 * G * rho * GaussLegendre(g_th, -math.pi/2, math.pi/2, n=6).integrate() * TO_MGAL
sp40 = 2 * G * rho * Simpson(strip, z0 - R, z0 + R, n=40).integrate() * TO_MGAL
print(f"Buried Cylinder Peak Gravity Anomaly g_z(0):")
print(f"  Exact analytical   = {gz_exact:.10f} mGal")
print(f"  GaussLegendre(n=6) = {gl6:.10f} mGal  (err = {abs(gl6 - gz_exact):.2e})")
print(f"  Simpson(n=40)      = {sp40:.10f} mGal  (err = {abs(sp40 - gz_exact):.2e})")

# Kink singularity: sqrt(|x - 1/3|)
c = 1.0 / 3.0
kink = lambda x: math.sqrt(abs(x - c))
exact_k = (2.0 / 3.0) * (c**1.5 + (1.0 - c)**1.5)
q = AdaptiveSimpson(kink, 0.0, 1.0, tol=1e-7)
print(f"\\nKink sqrt(|x-1/3|): AdaptiveSimpson err = {abs(q.integrate() - exact_k):.2e} ({q.evaluations} evals)")
print(f"Romberg(e^x, 0, 1): {Romberg(math.exp, 0, 1, tol=1e-12).integrate():.14f} (exact = {math.e - 1:.14f})")`,

  fit_lm: `import math
from numethods import PolyFit, LinearFit, ExpFit, NonlinearFit

# Tutorial 9: Nonlinear sinusoidal fit via Levenberg-Marquardt (augmented Householder QR)
def sin_model(x, params):
    A, omega, phi = params
    return A * math.sin(omega * x + phi)

x_sin = [0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.4, 2.8, 3.2, 3.6, 4.0, 4.4, 4.8, 5.2, 5.6, 6.0]
y_sin = [1.1786, 2.1325, 2.4591, 2.3401, 1.3371, -0.0928, -1.2421, -2.2633,
         -2.5170, -2.1426, -1.2586, 0.0686, 1.4046, 2.2564, 2.3574, 1.8832]

nf = NonlinearFit(sin_model, x_sin, y_sin, init_params=[2.0, 1.0, 0.0], lam=1e-3, tol=1e-8)
print("True parameters:   A = 2.5000,  omega = 1.3000,  phi = 0.5000")
print(f"Fitted parameters: A = {nf.params[0]:.4f},  omega = {nf.params[1]:.4f},  phi = {nf.params[2]:.4f}")
print(f"Converged = {nf.converged} in {len(nf.history)} LM trials\\n")
nf.trace()`,

  bvp: `import math
from numethods import LinearBVP, ShootingBVP, FiniteDifferenceBVP

# 1. Insulated thermal fin (Mixed Dirichlet-Neumann BVP): y'' - 4y = 0, y(0)=1, y'(1)=0
xs, ys = LinearBVP(lambda x: 0.0, lambda x: -4.0, lambda x: 0.0,
                   0.0, 1.0, 1.0, 0.0, n=40, bc=("dirichlet", "neumann")).solve()
exact_fin = lambda x: math.cosh(2.0 * (1.0 - x)) / math.cosh(2.0)
err_fin = max(abs(y - exact_fin(x)) for x, y in zip(xs, ys))
print(f"LinearBVP (Dirichlet-Neumann, n=40): y(1) = {ys[-1]:.6f}, max err = {err_fin:.3e}")

# 2. Nonlinear Bratu combustion BVP: y'' = -lam * exp(y), y(0)=y(1)=0
lam = 2.0
bratu = lambda x, y, yp: -lam * math.exp(y)
fd = FiniteDifferenceBVP(bratu, 0.0, 1.0, 0.0, 0.0, n=50, tol=1e-11)
xf, yf = fd.solve()
sh = ShootingBVP(bratu, 0.0, 1.0, 0.0, 0.0, s0=0.5, s1=2.0, h=0.02, tol=1e-10)
xs2, ys2 = sh.solve()
print(f"\\nBratu (lambda={lam}):")
print(f"  FiniteDifferenceBVP: y(0.5) = {yf[25]:.8f}  ({len(fd.history)-1} Newton iters)")
print(f"  ShootingBVP (RK4):   y(0.5) = {ys2[25]:.8f}  (slope y'(0) = {sh.slope:.8f})")`,

  opt: `from numethods import GoldenSection, BrentMinimize, SteepestDescent, BFGS, NewtonOptimize

# 1. 1D derivative-free minimization on f(x) = x^4 - 3x^3 + 2 (exact min at x = 2.25)
f1d = lambda x: x**4 - 3.0 * x**3 + 2.0
gs = GoldenSection(f1d, 0.0, 4.0, tol=1e-10)
bm = BrentMinimize(f1d, 0.0, 4.0, tol=1e-10)
x_gs, _ = gs.solve()
x_bm, _ = bm.solve()
print(f"1D Minimization (exact x* = 2.25):")
print(f"  GoldenSection : x* = {x_gs:.10f}  ({len(gs.history)} iters)")
print(f"  BrentMinimize : x* = {x_bm:.10f}  ({len(bm.history)} iters)")

# 2. 2D Rosenbrock banana valley: f(x, y) = (1 - x)^2 + 100*(y - x^2)^2
rosen  = lambda v: (1.0 - v[0])**2 + 100.0 * (v[1] - v[0]**2)**2
r_grad = lambda v: [-2.0 * (1.0 - v[0]) - 400.0 * v[0] * (v[1] - v[0]**2),
                    200.0 * (v[1] - v[0]**2)]
r_hess = lambda v: [[2.0 - 400.0 * v[1] + 1200.0 * v[0]**2, -400.0 * v[0]],
                    [-400.0 * v[0], 200.0]]

x0 = [-1.2, 1.0]
print("\\n2D Rosenbrock from x0 = [-1.2, 1.0] (exact x* = [1, 1]):")
for name, solver in [
    ("SteepestDescent", SteepestDescent(rosen, x0, grad=r_grad, tol=1e-6, max_iter=5000)),
    ("BFGS",            BFGS(rosen, x0, grad=r_grad, tol=1e-9)),
    ("NewtonOptimize",  NewtonOptimize(rosen, x0, grad=r_grad, hess=r_hess, tol=1e-10)),
]:
    x_opt, f_opt = solver.solve()
    print(f"  {name:<16}: x* = [{x_opt[0]:.6f}, {x_opt[1]:.6f}], f = {f_opt:.2e} ({len(solver.history)-1} iters)")`,
};

const sourceCache = new Map();

export async function fetchRealSourceFile(filename) {
  if (sourceCache.has(filename)) return sourceCache.get(filename);
  const candidates = [
    `./pkg/numethods/${filename}`,
    `../numethods/${filename}`,
    `${RAW_GH_BASE}${filename}`,
  ];
  for (const url of candidates) {
    try {
      const resp = await fetch(url);
      if (resp.ok) {
        const text = await resp.text();
        if (text && !text.trimStart().startsWith('<!DOCTYPE')) {
          sourceCache.set(filename, text);
          return text;
        }
      }
    } catch {
      // Try next fallback
    }
  }
  throw new Error(`Could not fetch numethods/${filename}`);
}

function loadPyodideScript() {
  if (window.loadPyodide) return Promise.resolve();
  return new Promise((resolve, reject) => {
    const s = document.createElement('script');
    s.src = `${PYODIDE_INDEX}pyodide.js`;
    s.async = true;
    s.onload = resolve;
    s.onerror = () => reject(new Error('Failed to load Pyodide CDN script.'));
    document.head.appendChild(s);
  });
}

export function initPyodidePlayground() {
  const presetSel = document.getElementById('py-preset');
  const editor = document.getElementById('py-editor');
  const output = document.getElementById('py-output');
  const runBtn = document.getElementById('py-run-btn');
  const resetBtn = document.getElementById('py-reset-btn');
  const clearBtn = document.getElementById('py-clear-btn');
  const statusDot = document.getElementById('py-status-dot');
  const statusText = document.getElementById('py-status-text');
  const loadedFilesEl = document.getElementById('py-loaded-files');

  let pyodide = null;
  let loadingPromise = null;

  function setStatus(state, text) {
    statusDot.className = `status-dot ${state}`;
    statusText.textContent = text;
  }

  async function ensureRuntime() {
    if (pyodide) return pyodide;
    if (loadingPromise) return loadingPromise;

    loadingPromise = (async () => {
      setStatus('loading', 'Loading Pyodide (CPython WebAssembly)...');
      output.textContent = 'Initializing CPython WebAssembly runtime (Pyodide)...\nFetching real numethods/*.py source files...\n';
      await loadPyodideScript();
      const py = await window.loadPyodide({ indexURL: PYODIDE_INDEX });

      // Mount real numethods/*.py files into CPython virtual filesystem
      py.FS.mkdirTree('/home/pyodide/numethods');
      const mounted = [];
      for (const fname of PACKAGE_FILES) {
        const src = await fetchRealSourceFile(fname);
        py.FS.writeFile(`/home/pyodide/numethods/${fname}`, src, { encoding: 'utf8' });
        mounted.push(fname);
      }

      await py.runPythonAsync(`
import sys
if '/home/pyodide' not in sys.path:
    sys.path.insert(0, '/home/pyodide')
import numethods
`);
      const ver = await py.runPythonAsync('numethods.__version__');
      loadedFilesEl.innerHTML = mounted
        .map((f) => `<span class="file-chip">numethods/${f}</span>`)
        .join('');
      setStatus('ready', `Ready · CPython + numethods v${ver} (${mounted.length} files mounted)`);
      pyodide = py;
      return py;
    })().catch((err) => {
      loadingPromise = null;
      setStatus('error', `Runtime error: ${err.message}`);
      throw err;
    });

    return loadingPromise;
  }

  async function runCode(customCode) {
    if (typeof customCode === 'string') {
      editor.value = customCode;
    }
    const code = editor.value;
    runBtn.disabled = true;
    try {
      const py = await ensureRuntime();
      output.textContent = '';
      setStatus('loading', 'Running Python...');

      let stdoutBuf = '';
      let stderrBuf = '';
      py.setStdout({ batched: (msg) => { stdoutBuf += msg + '\n'; } });
      py.setStderr({ batched: (msg) => { stderrBuf += msg + '\n'; } });

      const t0 = performance.now();
      await py.runPythonAsync(code);
      const dt = (performance.now() - t0).toFixed(1);

      output.innerHTML = '';
      if (stdoutBuf) {
        output.appendChild(document.createTextNode(stdoutBuf));
      } else if (!stderrBuf) {
        output.appendChild(document.createTextNode('(Executed with no stdout output)\n'));
      }
      if (stderrBuf) {
        const span = document.createElement('span');
        span.className = 'py-stderr';
        span.textContent = stderrBuf;
        output.appendChild(span);
      }
      setStatus('ready', `Executed in ${dt} ms · real numethods`);
    } catch (err) {
      output.innerHTML = `<span class="py-stderr">${String(err).replace(/</g, '&lt;')}</span>`;
      setStatus('error', 'Execution error');
    } finally {
      runBtn.disabled = false;
    }
  }

  // Wire controls
  editor.value = PRESET_SCRIPTS[presetSel.value];
  presetSel.addEventListener('change', () => {
    editor.value = PRESET_SCRIPTS[presetSel.value];
  });
  resetBtn.addEventListener('click', () => {
    editor.value = PRESET_SCRIPTS[presetSel.value];
  });
  clearBtn.addEventListener('click', () => {
    output.textContent = '';
  });
  runBtn.addEventListener('click', () => runCode());

  editor.addEventListener('keydown', (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
      e.preventDefault();
      runCode();
    } else if (e.key === 'Tab') {
      e.preventDefault();
      const s = editor.selectionStart;
      const end = editor.selectionEnd;
      editor.value = editor.value.substring(0, s) + '    ' + editor.value.substring(end);
      editor.selectionStart = editor.selectionEnd = s + 4;
    }
  });

  return {
    sendAndRun(code) {
      document.getElementById('playground')?.scrollIntoView({ behavior: 'smooth' });
      runCode(code);
    },
    loadPreset(key) {
      if (PRESET_SCRIPTS[key]) {
        presetSel.value = key;
        editor.value = PRESET_SCRIPTS[key];
      }
    },
  };
}
