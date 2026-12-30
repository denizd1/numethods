/**
 * Complete verified catalog of numethods v0.4.0:
 * - All 100 public classes, functions, and exceptions in numethods.__all__
 * - All 11 Jupyter tutorials in tutorials/
 * - Real academic textbooks & seminal numerical analysis literature
 */

export const GH_BLOB = 'https://github.com/denizd1/numethods/blob/main';

export const PACKAGE_FILES = [
  '__init__.py',
  'utils.py',
  'exceptions.py',
  'linalg.py',
  'solvers.py',
  'orthogonal.py',
  'roots.py',
  'interpolation.py',
  'eigen.py',
  'ode.py',
  'bvp.py',
  'optimization.py',
  'constrained.py',
  'quadrature.py',
  'differentiation.py',
  'fitting.py',
];

export const API_CATALOG = [
  // linalg.py (4)
  {
    name: 'Vector', mod: 'linalg', file: 'linalg.py', line: 11,
    sig: 'Vector(data: Iterable[float])',
    desc: 'Dense real vector backed by a Python list of floats. Enforces strict type checks (TypeError on non-Vector/bool) and supports +, -, unary -, scalar */÷, ==, dot(), norm()/norm1(), norm2(), norm_inf(), and copy().',
    note: 'Mutable container · O(n) ops',
  },
  {
    name: 'Matrix', mod: 'linalg', file: 'linalg.py', line: 95,
    sig: 'Matrix(rows: List[Iterable[float]])',
    desc: 'Dense real matrix supporting @ (matrix-matrix and matrix-vector multiply), .T, A[i, j], A[i], zeros(), identity(), inverse(), condition_number("1"|"inf"|"2"), and norms (1, 2, inf, Frobenius).',
    note: 'norm2 & cond("2") via Jacobi SVD',
  },
  {
    name: 'forward_substitution', mod: 'linalg', file: 'linalg.py', line: 340,
    sig: 'forward_substitution(L: Matrix, b: Vector) -> Vector',
    desc: 'Solves lower-triangular system Lx = b with scale-aware zero-pivot detection (pivot_tolerance).',
    note: 'O(n²) · raises SingularMatrixError',
  },
  {
    name: 'backward_substitution', mod: 'linalg', file: 'linalg.py', line: 358,
    sig: 'backward_substitution(U: Matrix, b: Vector) -> Vector',
    desc: 'Solves upper-triangular system Ux = b with scale-aware zero-pivot detection.',
    note: 'O(n²) · raises SingularMatrixError',
  },

  // solvers.py (7)
  {
    name: 'LUDecomposition', mod: 'solvers', file: 'solvers.py', line: 15,
    sig: 'LUDecomposition(A: Matrix, record_steps: bool = False)',
    desc: 'LU factorization with partial pivoting (PA = LU). Stores permutation vector perm (builds P on demand), provides solve(b), det(), inverse(), and structured trace(print_output=True).',
    note: '2/3 n³ flops · backward stable',
  },
  {
    name: 'GaussJordan', mod: 'solvers', file: 'solvers.py', line: 108,
    sig: 'GaussJordan(A: Matrix, record_steps: bool = False)',
    desc: 'Full Gauss–Jordan row reduction with partial pivoting on augmented matrix [A | b], with optional column-by-column trace(print_output=True).',
    note: 'O(n³) · educational trace',
  },
  {
    name: 'Cholesky', mod: 'solvers', file: 'solvers.py', line: 440,
    sig: 'Cholesky(A: Matrix, record_steps: bool = False)',
    desc: 'Cholesky factorization A = LLᵀ for symmetric positive-definite matrices. Validates symmetry (1e-12 relative) and positive definiteness, caches Lᵀ for fast solve(b).',
    note: '1/3 n³ flops · SPD required',
  },
  {
    name: 'Jacobi', mod: 'solvers', file: 'solvers.py', line: 230,
    sig: 'Jacobi(A: Matrix, b: Vector, tol=1e-10, max_iter=10_000)',
    desc: 'Stationary Jacobi iteration for Ax = b. Records ||Ax - b||₂ in history and uses scale-invariant backward-error stopping ||Ax - b||₂ ≤ tol(||b||₂ + ||A||_F ||x||₂).',
    note: 'Scale-invariant residual test',
  },
  {
    name: 'GaussSeidel', mod: 'solvers', file: 'solvers.py', line: 288,
    sig: 'GaussSeidel(A: Matrix, b: Vector, tol=1e-10, max_iter=10_000)',
    desc: 'In-place Gauss–Seidel stationary iteration (implemented as SOR with ω = 1.0) with scale-invariant backward-error stopping and trace(print_output=True).',
    note: 'Converges for all SPD matrices',
  },
  {
    name: 'SOR', mod: 'solvers', file: 'solvers.py', line: 252,
    sig: 'SOR(A: Matrix, b: Vector, omega=1.5, tol=1e-10, max_iter=10_000)',
    desc: 'Successive over-relaxation for 0 < ω < 2 with scale-invariant backward-error convergence test. Dramatic acceleration near optimal ω for SPD and elliptic PDE discretizations.',
    note: 'Requires 0 < ω < 2',
  },
  {
    name: 'ConjugateGradient', mod: 'solvers', file: 'solvers.py', line: 299,
    sig: 'ConjugateGradient(A: Matrix, b: Vector, tol=1e-10, max_iter=None, preconditioner=None)',
    desc: 'Krylov subspace Conjugate Gradient solver for symmetric positive-definite systems Ax = b, with optional Jacobi diagonal preconditioning (preconditioner="jacobi"), symmetry/SPD validation, and scale-invariant stopping.',
    note: 'Exact in ≤ n steps · PCG support',
  },

  // orthogonal.py (5)
  {
    name: 'QRGramSchmidt', mod: 'orthogonal', file: 'orthogonal.py', line: 8,
    sig: 'QRGramSchmidt(A: Matrix)',
    desc: 'Classical Gram–Schmidt thin QR (Q is m×n, R is n×n), explicitly projecting original columns a_j (educational contrast for orthogonality loss).',
    note: 'Error ~ κ(A)² ε_mach',
  },
  {
    name: 'QRModifiedGramSchmidt', mod: 'orthogonal', file: 'orthogonal.py', line: 38,
    sig: 'QRModifiedGramSchmidt(A: Matrix)',
    desc: 'Modified Gram–Schmidt thin QR orthogonalizing remaining columns incrementally for improved stability over CGS.',
    note: 'Error ~ κ(A) ε_mach',
  },
  {
    name: 'QRHouseholder', mod: 'orthogonal', file: 'orthogonal.py', line: 66,
    sig: 'QRHouseholder(A: Matrix)',
    desc: 'Full QR factorization (Q is m×m, R is m×n) via Householder reflections with sign choice preventing cancellation. Numerically stable for arbitrary condition numbers.',
    note: 'Unconditionally backward stable',
  },
  {
    name: 'QRSolver', mod: 'orthogonal', file: 'orthogonal.py', line: 120,
    sig: 'QRSolver(qr: QRHouseholder | QRGramSchmidt | QRModifiedGramSchmidt)',
    desc: 'Solves Ax = b from a precomputed thin or full QR factorization: exact for square A, least-squares for tall A (m > n).',
    note: 'Solves R[:n,:n] x = (Qᵀb)[:n]',
  },
  {
    name: 'LeastSquaresSolver', mod: 'orthogonal', file: 'orthogonal.py', line: 135,
    sig: 'LeastSquaresSolver(A: Matrix, b: Vector)',
    desc: 'Overdetermined linear least squares min ||Ax - b||₂ via Householder QR (avoids squaring condition number via normal equations AᵀA).',
    note: 'Requires m ≥ n, full column rank',
  },

  // roots.py (9)
  {
    name: 'Bisection', mod: 'roots', file: 'roots.py', line: 23,
    sig: 'Bisection(f, a, b, tol=1e-10, max_iter=10_000)',
    desc: 'Guaranteed bracketing root finder on [a, b] with f(a)f(b) ≤ 0. Records exact endpoint roots at iter 0 and guards against floating-point midpoint exhaustion.',
    note: 'Linear rate 1/2 · .solve() / .trace()',
  },
  {
    name: 'RegulaFalsi', mod: 'roots', file: 'roots.py', line: 92,
    sig: 'RegulaFalsi(f, a, b, tol=1e-10, max_iter=10_000, illinois=True)',
    desc: 'False position bracketing solver. Default illinois=True halves stale endpoint values to prevent one-sided stalling; records exact endpoint roots consistently.',
    note: 'Illinois: superlinear ~ 1.442',
  },
  {
    name: 'Brent', mod: 'roots', file: 'roots.py', line: 169,
    sig: 'Brent(f, a, b, tol=1e-10, max_iter=10_000)',
    desc: 'Brent’s hybrid method combining inverse quadratic interpolation and secant steps safeguarded by bisection. Guaranteed convergence with superlinear speed.',
    note: 'Recommended 1D derivative-free',
  },
  {
    name: 'FixedPoint', mod: 'roots', file: 'roots.py', line: 259,
    sig: 'FixedPoint(g, x0, tol=1e-10, max_iter=10_000)',
    desc: 'Fixed-point iteration x_{k+1} = g(x_k) with divergence checks and relative stopping criterion.',
    note: 'Converges when |g\'(r)| < 1',
  },
  {
    name: 'Secant', mod: 'roots', file: 'roots.py', line: 290,
    sig: 'Secant(f, x0, x1, tol=1e-10, max_iter=10_000)',
    desc: 'Two-point derivative-free secant method using finite-difference slope approximations.',
    note: 'Superlinear order φ ≈ 1.618',
  },
  {
    name: 'NewtonRoot', mod: 'roots', file: 'roots.py', line: 337,
    sig: 'NewtonRoot(f, df, x0, tol=1e-10, max_iter=10_000)',
    desc: 'Newton–Raphson iteration x_{k+1} = x_k - f(x_k)/f\'(x_k) with zero-derivative and overflow guards.',
    note: 'Quadratic order 2 for simple roots',
  },
  {
    name: 'NewtonSystem', mod: 'roots', file: 'roots.py', line: 400,
    sig: 'NewtonSystem(F, x0, J=None, tol=1e-10, max_iter=100, damping=True)',
    desc: 'Multidimensional Newton–Raphson solver for nonlinear systems F(x) = 0 in ℝⁿ. Accepts analytical Jacobian J or builds central-FD Jacobian, solves via LU with partial pivoting, and applies Armijo backtracking damping.',
    note: 'Quadratic in ℝⁿ · Armijo damping',
  },
  {
    name: 'Broyden', mod: 'roots', file: 'roots.py', line: 511,
    sig: 'Broyden(F, x0, J0=None, tol=1e-10, max_iter=200)',
    desc: 'Good Broyden quasi-Newton solver for F(x) = 0 updating the inverse Jacobian in O(n²) via Sherman–Morrison rank-1 updates with automatic Jacobian refresh safeguards.',
    note: 'Superlinear · O(n²) per step',
  },
  {
    name: 'print_trace', mod: 'roots', file: 'roots.py', line: 618,
    sig: 'print_trace(steps: List[Dict[str, Any]]) -> None',
    desc: 'Pretty-prints tabular iteration history returned by any 1D or multidimensional root solver’s .trace() method.',
    note: 'Formatted CLI table utility',
  },

  // interpolation.py (4)
  {
    name: 'NewtonInterpolation', mod: 'interpolation', file: 'interpolation.py', line: 19,
    sig: 'NewtonInterpolation(x: List[float], y: List[float])',
    desc: 'Newton divided-difference polynomial interpolation evaluated with Horner nesting. Supports O(n) incremental node addition via add_point(x, y).',
    note: 'O(n) incremental update',
  },
  {
    name: 'LagrangeInterpolation', mod: 'interpolation', file: 'interpolation.py', line: 58,
    sig: 'LagrangeInterpolation(x: List[float], y: List[float])',
    desc: 'Barycentric Lagrange interpolation with log-magnitude + sign normalized weights (max|w_i| = 1) that eliminate underflow/overflow at high degree or narrow intervals, plus O(n) evaluation and O(n) add_point().',
    note: 'Log-scaled barycentric weights',
  },
  {
    name: 'CubicSpline', mod: 'interpolation', file: 'interpolation.py', line: 174,
    sig: 'CubicSpline(x, y, bc="natural", fprime=None)',
    desc: 'C² piecewise cubic spline solved in O(n) via Thomas tridiagonal algorithm. Supports natural (S\'\'=0) and clamped boundary conditions plus derivative(t, order=1|2|3).',
    note: 'O(h⁴) accuracy · no Runge oscillation',
  },
  {
    name: 'chebyshev_nodes', mod: 'interpolation', file: 'interpolation.py', line: 141,
    sig: 'chebyshev_nodes(n: int, a=-1.0, b=1.0) -> List[float]',
    desc: 'Returns n Chebyshev nodes of the first kind on [a, b] in strictly increasing order (validates a < b), minimizing the Lebesgue constant and eliminating the Runge phenomenon.',
    note: 'Optimal node distribution',
  },

  // eigen.py (5)
  {
    name: 'PowerIteration', mod: 'eigen', file: 'eigen.py', line: 47,
    sig: 'PowerIteration(A: Matrix, tol=1e-10, max_iter=5000)',
    desc: 'Finds dominant eigenvalue/eigenvector using a deterministic start vector and one matrix-vector product per iteration via Rayleigh quotient. Structured trace(print_output=True).',
    note: 'Rate |λ₂/λ₁| · .trace() returns list',
  },
  {
    name: 'InversePowerIteration', mod: 'eigen', file: 'eigen.py', line: 90,
    sig: 'InversePowerIteration(A: Matrix, shift=0.0, tol=1e-10, max_iter=5000)',
    desc: 'Finds the eigenvalue closest to shift. Factorizes (A - shift·I) once with LU, safely perturbs exact-eigenvalue shifts by √ε, and exposes structured trace(print_output=True).',
    note: 'Single O(n³) LU + O(n²) per step',
  },
  {
    name: 'RayleighQuotientIteration', mod: 'eigen', file: 'eigen.py', line: 154,
    sig: 'RayleighQuotientIteration(A: Matrix, tol=1e-12, max_iter=1000)',
    desc: 'Updates the shift to the Rayleigh quotient at every step. Achieves cubic convergence on symmetric matrices and exits cleanly when A - μI becomes singular.',
    note: 'Cubic convergence (3–5 iterations)',
  },
  {
    name: 'QREigenvalues', mod: 'eigen', file: 'eigen.py', line: 381,
    sig: 'QREigenvalues(A: Matrix, tol=1e-10, max_iter=10000, shifted=True)',
    desc: 'Computes all eigenvalues (including complex conjugate pairs) with internal max_abs(A) overflow/underflow scaling, Hessenberg reduction, Francis double-shift QR, and periodic exceptional shifts (every 10 steps).',
    note: 'Scale-safe Schur · complex pairs',
  },
  {
    name: 'SVD', mod: 'eigen', file: 'eigen.py', line: 501,
    sig: 'SVD(A: Matrix, tol=1e-12, max_iter=100)',
    desc: 'Thin singular value decomposition A = U diag(σ) Vᵀ via scale-safe one-sided Hestenes–Jacobi rotations directly on columns of A (never forms AᵀA; handles extreme matrix scales 1e±160).',
    note: 'Overflow-safe · full σ_min precision',
  },

  // ode.py (11)
  {
    name: 'Euler', mod: 'ode', file: 'ode.py', line: 191,
    sig: 'Euler(f, t0, y0, h)',
    desc: 'Explicit first-order Euler method. Supports scalar floats or Vector systems of ODEs, backward integration (t_end < t0), and exact landing on t_end.',
    note: 'Order 1 · 1 eval/step',
  },
  {
    name: 'Heun', mod: 'ode', file: 'ode.py', line: 196,
    sig: 'Heun(f, t0, y0, h)',
    desc: 'Improved Euler (explicit trapezoidal predictor-corrector Runge–Kutta method).',
    note: 'Order 2 · 2 evals/step',
  },
  {
    name: 'RK2', mod: 'ode', file: 'ode.py', line: 204,
    sig: 'RK2(f, t0, y0, h)',
    desc: 'Explicit midpoint second-order Runge–Kutta integrator.',
    note: 'Order 2 · 2 evals/step',
  },
  {
    name: 'RK4', mod: 'ode', file: 'ode.py', line: 211,
    sig: 'RK4(f, t0, y0, h)',
    desc: 'Classic fourth-order Runge–Kutta workhorse for non-stiff scalar and vector ODE systems.',
    note: 'Order 4 · 4 evals/step',
  },
  {
    name: 'BackwardEuler', mod: 'ode', file: 'ode.py', line: 223,
    sig: 'BackwardEuler(f, t0, y0, h, newton_tol=1e-10, newton_max_iter=50)',
    desc: 'Implicit L-stable first-order method solving y_{n+1} = y_n + h f(t_{n+1}, y_{n+1}) via Newton’s method with configurable newton_tol / newton_max_iter.',
    note: 'Order 1 · A-stable / L-stable (stiff)',
  },
  {
    name: 'ODETrapezoidal', mod: 'ode', file: 'ode.py', line: 244,
    sig: 'ODETrapezoidal(f, t0, y0, h, newton_tol=1e-10, newton_max_iter=50)',
    desc: 'Implicit trapezoidal rule (Crank–Nicolson) solved with configurable Newton iteration at each step.',
    note: 'Order 2 · A-stable (stiff)',
  },
  {
    name: 'AdamsBashforth', mod: 'ode', file: 'ode.py', line: 274,
    sig: 'AdamsBashforth(f, t0, y0, h, order=2)',
    desc: 'Explicit 2- or 3-step linear multistep solver. Bootstraps with RK4, caches f evaluations, and recomputes variable-step Lagrange weights if the final step is shortened.',
    note: 'Order 2 or 3 · 1 eval/step',
  },
  {
    name: 'AdamsMoulton', mod: 'ode', file: 'ode.py', line: 316,
    sig: 'AdamsMoulton(f, t0, y0, h, steps=2, newton_tol=1e-10, newton_max_iter=50)',
    desc: 'Implicit Adams–Moulton solver (steps=2 gives 3rd-order method; steps=1 gives 2nd-order trapezoidal rule) with configurable Newton solve and cached evaluations.',
    note: 'Order 3 (steps=2) · implicit',
  },
  {
    name: 'PredictorCorrector', mod: 'ode', file: 'ode.py', line: 377,
    sig: 'PredictorCorrector(f, t0, y0, h)',
    desc: 'PECE multistep scheme pairing an AB2 explicit predictor with a trapezoidal corrector (2 evaluations per step, RK4 bootstrap).',
    note: 'Order 2 · 2 evals/step',
  },
  {
    name: 'RK45', mod: 'ode', file: 'ode.py', line: 417,
    sig: 'RK45(f, t0, y0, h, rtol=1e-6, atol=1e-9, ...)',
    desc: 'Adaptive Runge–Kutta–Fehlberg 4(5) embedded integrator with scaled error norm, local extrapolation, step rejection tracking (.rejected), and h_min protection.',
    note: 'Order 5(4) · 6 stages',
  },
  {
    name: 'DormandPrince', mod: 'ode', file: 'ode.py', line: 523,
    sig: 'DormandPrince(f, t0, y0, h, rtol=1e-6, atol=1e-9, ...)',
    desc: 'Adaptive Dormand–Prince 5(4) (DOPRI5) with smaller error constants than RK45 and the FSAL (First Same As Last) stage reuse optimization.',
    note: 'Order 5(4) · FSAL (6 evals/step)',
  },

  // bvp.py (3)
  {
    name: 'LinearBVP', mod: 'bvp', file: 'bvp.py', line: 71,
    sig: 'LinearBVP(p, q, r, a, b, ya, yb, n=50, bc=("dirichlet", "dirichlet"))',
    desc: 'Second-order central finite-difference solver for linear two-point BVPs y\'\' + p(x)y\' + q(x)y = r(x). Supports Dirichlet and 2nd-order ghost-point Neumann boundary conditions solved in O(n) via pivoted tridiagonal elimination.',
    note: 'O(h²) · O(n) pivoted tridiagonal',
  },
  {
    name: 'ShootingBVP', mod: 'bvp', file: 'bvp.py', line: 151,
    sig: 'ShootingBVP(f, a, b, ya, yb, s0=0.0, s1=1.0, h=0.02, tol=1e-9, max_iter=50, solver="rk4")',
    desc: 'Nonlinear shooting method for y\'\' = f(x, y, y\') converting the BVP into a root-finding problem on the initial slope y\'(a) = s via RK4 or DormandPrince + Brent/Secant.',
    note: 'RK4/DOPRI5 + Brent/Secant · .trace()',
  },
  {
    name: 'FiniteDifferenceBVP', mod: 'bvp', file: 'bvp.py', line: 255,
    sig: 'FiniteDifferenceBVP(f, a, b, ya, yb, n=50, tol=1e-10, max_iter=50, y_init=None)',
    desc: 'Nonlinear central finite-difference BVP solver for y\'\' = f(x, y, y\') using damped Newton iteration with O(n) tridiagonal Jacobian solves and backtracking line search.',
    note: 'O(h²) · damped tridiagonal Newton',
  },

  // optimization.py (18)
  {
    name: 'GoldenSection', mod: 'optimization', file: 'optimization.py', line: 37,
    sig: 'GoldenSection(f, a, b, tol=1e-10, max_iter=500)',
    desc: 'Derivative-free 1D unimodal minimization reusing one interior function evaluation per iteration with golden-ratio bracket shrinkage φ ≈ 0.618.',
    note: '1 eval/step · guaranteed linear',
  },
  {
    name: 'BrentMinimize', mod: 'optimization', file: 'optimization.py', line: 108,
    sig: 'BrentMinimize(f, a, b, tol=1e-10, max_iter=500)',
    desc: 'Brent\'s derivative-free 1D minimizer combining successive parabolic interpolation with golden-section safeguards for superlinear convergence.',
    note: 'Brent (1973) · superlinear 1D',
  },
  {
    name: 'strong_wolfe_line_search', mod: 'optimization', file: 'optimization.py', line: 361,
    sig: 'strong_wolfe_line_search(f, grad, x, fx, g, p, alpha0=1.0, c1=1e-4, c2=0.9)',
    desc: 'Nocedal & Wright Algorithm 3.5-3.6 bracket-and-zoom line search enforcing both Armijo decrease and strong curvature conditions to guarantee positive-definite quasi-Newton updates.',
    note: 'Alg. 3.5-3.6 · curvature safe',
  },
  {
    name: 'SteepestDescent', mod: 'optimization', file: 'optimization.py', line: 540,
    sig: 'SteepestDescent(f, x0, grad=None, tol=1e-8, max_iter=5000)',
    desc: 'Unconstrained gradient descent in R^n with Armijo backtracking line search, Barzilai-Borwein initial step heuristic, and automatic central-FD gradients when grad is omitted.',
    note: 'Armijo + BB step · .trace()',
  },
  {
    name: 'NonlinearCG', mod: 'optimization', file: 'optimization.py', line: 590,
    sig: 'NonlinearCG(f, x0, grad=None, beta_method="pr+", tol=1e-8, max_iter=2000)',
    desc: 'Large-scale O(n)-memory nonlinear conjugate gradient supporting Polak-Ribiere+ (pr+), Fletcher-Reeves (fr), and Hestenes-Stiefel (hs) with Strong Wolfe line search and automatic descent restarts.',
    note: 'O(n) memory · PR+/FR/HS',
  },
  {
    name: 'BFGS', mod: 'optimization', file: 'optimization.py', line: 691,
    sig: 'BFGS(f, x0, grad=None, tol=1e-8, max_iter=1000)',
    desc: 'Quasi-Newton BFGS minimizer maintaining a positive-definite inverse Hessian approximation H_k with scaled initialization, Strong Wolfe line search, and curvature safeguards.',
    note: 'Superlinear · Strong Wolfe',
  },
  {
    name: 'LBFGS', mod: 'optimization', file: 'optimization.py', line: 760,
    sig: 'LBFGS(f, x0, grad=None, m=10, tol=1e-8, max_iter=1000)',
    desc: 'Limited-memory BFGS using Nocedal\'s O(mn) two-loop recursion over the m most recent (s_k, y_k) curvature pairs with Strong Wolfe line search.',
    note: 'O(mn) memory · Alg. 7.4',
  },
  {
    name: 'DFP', mod: 'optimization', file: 'optimization.py', line: 859,
    sig: 'DFP(f, x0, grad=None, tol=1e-8, max_iter=1000)',
    desc: 'Davidon-Fletcher-Powell dual rank-2 quasi-Newton minimizer paired with Strong Wolfe line search for side-by-side comparison against BFGS.',
    note: 'Dual of BFGS · rank-2',
  },
  {
    name: 'NewtonOptimize', mod: 'optimization', file: 'optimization.py', line: 924,
    sig: 'NewtonOptimize(f, x0, grad=None, hess=None, tol=1e-10, max_iter=200)',
    desc: 'Damped Newton minimizer using exact or finite-difference Hessian with modified Cholesky diagonal shifting (H + tau*I) to guarantee descent even in non-convex regions.',
    note: 'Quadratic · modified Cholesky',
  },
  {
    name: 'TrustRegion', mod: 'optimization', file: 'optimization.py', line: 1082,
    sig: 'TrustRegion(f, x0, grad=None, hess=None, subproblem="steihaug", delta0=1.0, ...)',
    desc: 'Trust-region Newton solver (Alg. 4.1) adapting radius delta_k via actual-to-predicted reduction rho_k. Supports Steihaug-Toint truncated CG (indefinite Hessians), Powell Dogleg, and Cauchy point.',
    note: 'Steihaug / Dogleg / Cauchy',
  },
  {
    name: 'SR1', mod: 'optimization', file: 'optimization.py', line: 1207,
    sig: 'SR1(f, x0, grad=None, delta0=1.0, r=1e-8, tol=1e-8, max_iter=500)',
    desc: 'Symmetric Rank-1 quasi-Newton trust-region solver (Alg. 6.2) allowing indefinite Hessian models B_k to capture negative curvature with denominator safeguard and Steihaug subproblem solves.',
    note: 'Indefinite Hessian · Alg. 6.2',
  },
  {
    name: 'NelderMead', mod: 'optimization', file: 'optimization.py', line: 1327,
    sig: 'NelderMead(f, x0, tol=1e-8, max_iter=2000)',
    desc: 'Derivative-free simplex minimizer (Lagarias et al., 1998) applying reflection, expansion, outside/inside contraction, and shrink moves. Works on nonsmooth objectives.',
    note: 'Derivative-free · nonsmooth OK',
  },
  {
    name: 'Powell', mod: 'optimization', file: 'optimization.py', line: 1481,
    sig: 'Powell(f, x0, tol=1e-8, max_iter=500)',
    desc: 'Powell\'s derivative-free conjugate-direction minimizer pairing exact 1D BrentMinimize line searches with Powell\'s linear-independence direction-replacement safeguard.',
    note: 'Derivative-free · conjugate dirs',
  },
  {
    name: 'soft_threshold', mod: 'optimization', file: 'optimization.py', line: 1586,
    sig: 'soft_threshold(x: Sequence[float], lam: float) -> Vector',
    desc: 'Elementwise shrinkage operator sign(x_i) * max(|x_i| - lam, 0), the exact proximal operator of the nonsmooth L1 norm lam * ||x||_1.',
    note: 'Proximal operator of L1 norm',
  },
  {
    name: 'ProximalGradient', mod: 'optimization', file: 'optimization.py', line: 1602,
    sig: 'ProximalGradient(f, grad, prox, x0, step=None, accelerated=True, g=None, ...)',
    desc: 'Composite convex minimizer for f(x) + g(x) supporting both ISTA (accelerated=False, O(1/k)) and Beck & Teboulle FISTA (accelerated=True, O(1/k^2)) with O\'Donoghue-Candes adaptive restart and backtracking.',
    note: 'ISTA O(1/k) & FISTA O(1/k^2)',
  },
  {
    name: 'ADMM', mod: 'optimization', file: 'optimization.py', line: 1731,
    sig: 'ADMM(A, b, l1_reg=0.1, rho=1.0, bounds=None, tol_abs=1e-8, tol_rel=1e-6, ...)',
    desc: 'Alternating Direction Method of Multipliers (Boyd et al., 2011) for LASSO and box-constrained regularized least squares. Factorizes (A^T A + rho I) once via Cholesky and tracks primal/dual residuals.',
    note: 'Single Cholesky · LASSO + box',
  },
  {
    name: 'SimulatedAnnealing', mod: 'optimization', file: 'optimization.py', line: 1866,
    sig: 'SimulatedAnnealing(f, bounds, x0=None, temp0=10.0, cooling=0.995, ..., seed=42)',
    desc: 'Deterministic-seed Metropolis-Hastings global minimizer inside box bounds with geometric cooling, reflecting boundaries, and adaptive temperature-scaled Gaussian proposals.',
    note: 'Global search · reproducible seed',
  },
  {
    name: 'DifferentialEvolution', mod: 'optimization', file: 'optimization.py', line: 1953,
    sig: 'DifferentialEvolution(f, bounds, pop_size=None, F=0.7, CR=0.8, tol=1e-7, ..., seed=42)',
    desc: 'Storn & Price (1997) DE/rand/1/bin evolutionary global minimizer inside box bounds. Reliably escapes multimodal local minima such as 2D Rastrigin.',
    note: 'Global population search · DE',
  },

  // constrained.py (9)
  {
    name: 'ProjectedGradient', mod: 'constrained', file: 'constrained.py', line: 116,
    sig: 'ProjectedGradient(f, x0, bounds, grad=None, tol=1e-8, max_iter=3000)',
    desc: 'Box-constrained minimizer (l <= x <= u) using Armijo backtracking along the projected-gradient arc Pi_[l,u](x - alpha*grad) with Barzilai-Borwein scaling.',
    note: 'Box constraints · projected arc',
  },
  {
    name: 'ProjectedNewton', mod: 'constrained', file: 'constrained.py', line: 236,
    sig: 'ProjectedNewton(f, x0, bounds, grad=None, hess=None, tol=1e-9, max_iter=300)',
    desc: 'Bertsekas (1982) two-metric active-set projected Newton solver separating binding bounds from free variables and applying modified-Cholesky Newton steps on the free subspace.',
    note: 'Bertsekas active-set · quadratic',
  },
  {
    name: 'SimplexLP', mod: 'constrained', file: 'constrained.py', line: 432,
    sig: 'SimplexLP(c, A_ub=None, b_ub=None, A_eq=None, b_eq=None, bounds=None, ...)',
    desc: 'Two-Phase Simplex linear programming solver supporting mixed inequalities, equalities, arbitrary variable bounds, Bland\'s anti-cycling rule, dual extraction, and infeasibility/unboundedness detection.',
    note: 'Two-Phase Simplex · Bland rule',
  },
  {
    name: 'InteriorPointLP', mod: 'constrained', file: 'constrained.py', line: 759,
    sig: 'InteriorPointLP(c, A_eq=None, b_eq=None, A_ub=None, b_ub=None, tol=1e-10, ...)',
    desc: 'Mehrotra predictor-corrector primal-dual interior-point LP solver (Alg. 14.3) following the central path via regularized Cholesky normal equations (A D^2 A^T) dy = rhs.',
    note: 'Mehrotra IPM · Alg. 14.3',
  },
  {
    name: 'QuadraticProgram', mod: 'constrained', file: 'constrained.py', line: 986,
    sig: 'QuadraticProgram(Q, c, A_eq=None, b_eq=None, A_ub=None, b_ub=None, x0=None, ...)',
    desc: 'Convex QP solver for 0.5 x^T Q x + c^T x: solves equality-only QPs via direct KKT LU factorization and inequality QPs via Primal Active-Set (Alg. 16.3) with automatic Phase-I SimplexLP feasibility start.',
    note: 'Direct KKT & Active-Set QP',
  },
  {
    name: 'PenaltyMethod', mod: 'constrained', file: 'constrained.py', line: 1249,
    sig: 'PenaltyMethod(f, x0, eq_constraints=None, ineq_constraints=None, grad=None, ...)',
    desc: 'Quadratic exterior penalty method (Alg. 17.1) driving mu -> inf with inner BFGS solves. Tracks outer penalty, violation, and inner work to illustrate classical ill-conditioning.',
    note: 'Alg. 17.1 · exterior penalty',
  },
  {
    name: 'LogBarrier', mod: 'constrained', file: 'constrained.py', line: 1353,
    sig: 'LogBarrier(f, x0, ineq_constraints, grad=None, mu0=1.0, mu_factor=0.1, ...)',
    desc: 'Logarithmic barrier interior-point solver following the central path B(x; mu) = f(x) - mu sum ln(c_j(x)) as mu -> 0 from a strictly feasible interior start, recovering dual multipliers mu / c_j(x).',
    note: 'Strict interior · central path',
  },
  {
    name: 'AugmentedLagrangian', mod: 'constrained', file: 'constrained.py', line: 1470,
    sig: 'AugmentedLagrangian(f, x0, eq_constraints=None, ineq_constraints=None, grad=None, ...)',
    desc: 'Powell-Hestenes-Rockafellar smooth C1 Augmented Lagrangian solver (Alg. 17.4) with dual multiplier updates, shifted primal-complementarity residual checks, and geometric inner tolerance tightening.',
    note: 'PHR ALM · moderate mu · KKT',
  },
  {
    name: 'SQP', mod: 'constrained', file: 'constrained.py', line: 1629,
    sig: 'SQP(f, x0, eq_constraints=None, ineq_constraints=None, grad=None, tol=1e-8, ...)',
    desc: 'Sequential Quadratic Programming solver (Ch. 18) combining QuadraticProgram subproblems, Powell-damped BFGS Lagrangian Hessian updates, and Armijo backtracking on the exact l1 merit function.',
    note: 'Ch. 18 · superlinear NLP + KKT',
  },

  // quadrature.py (6)
  {
    name: 'Trapezoidal', mod: 'quadrature', file: 'quadrature.py', line: 26,
    sig: 'Trapezoidal(f, a, b, n=100)',
    desc: 'Composite trapezoidal numerical integration over n equal panels.',
    note: 'O(h²) · exact for degree ≤ 1',
  },
  {
    name: 'Simpson', mod: 'quadrature', file: 'quadrature.py', line: 37,
    sig: 'Simpson(f, a, b, n=100)',
    desc: 'Composite Simpson’s 1/3 rule over an even number n of subintervals.',
    note: 'O(h⁴) · requires even n',
  },
  {
    name: 'GaussLegendre', mod: 'quadrature', file: 'quadrature.py', line: 85,
    sig: 'GaussLegendre(f, a, b, n=2, panels=1)',
    desc: 'Arbitrary n-point (and optionally composite via panels > 1) Gauss–Legendre quadrature with dynamically computed Legendre polynomial roots and weights.',
    note: 'Exact for deg ≤ 2n-1 · O(h^{2n})',
  },
  {
    name: 'gauss_legendre_nodes', mod: 'quadrature', file: 'quadrature.py', line: 52,
    sig: 'gauss_legendre_nodes(n: int) -> Tuple[Tuple[float,...], Tuple[float,...]]',
    desc: 'Cached computation of n Gauss–Legendre nodes and weights on [-1, 1] using Newton’s method on P_n(x).',
    note: '@lru_cache · full IEEE precision',
  },
  {
    name: 'AdaptiveSimpson', mod: 'quadrature', file: 'quadrature.py', line: 110,
    sig: 'AdaptiveSimpson(f, a, b, tol=1e-10, max_depth=50)',
    desc: 'Recursive adaptive Simpson quadrature with local Richardson correction (delta/15), evaluation counter (.evaluations), and max_depth_reached guard.',
    note: 'Refines locally near kinks/peaks',
  },
  {
    name: 'Romberg', mod: 'quadrature', file: 'quadrature.py', line: 170,
    sig: 'Romberg(f, a, b, tol=1e-10, max_levels=20)',
    desc: 'Richardson extrapolation applied recursively to composite trapezoidal refinements, reusing function samples and storing the full triangle in .table.',
    note: 'Order O(h^{2k+2}) on smooth f',
  },

  // differentiation.py (6)
  {
    name: 'ForwardDiff', mod: 'differentiation', file: 'differentiation.py', line: 26,
    sig: 'ForwardDiff(f, x: float, h: Optional[float] = None) -> float',
    desc: 'First-order forward finite difference (f(x+h)-f(x))/h with automatic optimal step h = ε^(1/2) max(1, |x|).',
    note: 'O(h) · auto h ≈ 1.5e-8',
  },
  {
    name: 'BackwardDiff', mod: 'differentiation', file: 'differentiation.py', line: 32,
    sig: 'BackwardDiff(f, x: float, h: Optional[float] = None) -> float',
    desc: 'First-order backward finite difference (f(x)-f(x-h))/h with automatic optimal step.',
    note: 'O(h) · auto h ≈ 1.5e-8',
  },
  {
    name: 'CentralDiff', mod: 'differentiation', file: 'differentiation.py', line: 38,
    sig: 'CentralDiff(f, x: float, h: Optional[float] = None) -> float',
    desc: 'Second-order central difference (f(x+h)-f(x-h))/(2h) with automatic optimal step h = ε^(1/3) max(1, |x|).',
    note: 'O(h²) · auto h ≈ 6.1e-6',
  },
  {
    name: 'CentralDiff4th', mod: 'differentiation', file: 'differentiation.py', line: 44,
    sig: 'CentralDiff4th(f, x: float, h: Optional[float] = None) -> float',
    desc: 'Five-point stencil fourth-order central difference with automatic optimal step h = ε^(1/5) max(1, |x|).',
    note: 'O(h⁴) · auto h ≈ 7.4e-4',
  },
  {
    name: 'SecondDerivative', mod: 'differentiation', file: 'differentiation.py', line: 55,
    sig: 'SecondDerivative(f, x: float, h: Optional[float] = None) -> float',
    desc: 'Second-order central approximation of f\'\'(x) using optimal step h = ε^(1/4) max(1, |x|).',
    note: 'O(h²) · auto h ≈ 1.2e-4',
  },
  {
    name: 'RichardsonExtrap', mod: 'differentiation', file: 'differentiation.py', line: 66,
    sig: 'RichardsonExtrap(f, x: float, h: Optional[float] = None) -> float',
    desc: 'Combines CentralDiff at step h and h/2 via (4 D_{h/2} - D_h)/3 to cancel O(h²) error and achieve 4th-order accuracy.',
    note: 'O(h⁴) · Richardson acceleration',
  },

  // fitting.py (6)
  {
    name: 'PolyFit', mod: 'fitting', file: 'fitting.py', line: 11,
    sig: 'PolyFit(x, y, degree: int)',
    desc: 'Polynomial least squares fit solved via Householder QR in scaled variable s = (x - shift)/scale for superior conditioning. Evaluates via Horner’s rule; structured trace(print_output=True).',
    note: 'Scaled Vandermonde · .summary()/.trace()',
  },
  {
    name: 'LinearFit', mod: 'fitting', file: 'fitting.py', line: 91,
    sig: 'LinearFit(x, y, basis: List[Callable[[float], float]])',
    desc: 'General linear least squares fit for arbitrary user-defined basis functions φ_j(x) solved via Householder QR.',
    note: 'Any linear-in-parameters model',
  },
  {
    name: 'ExpFit', mod: 'fitting', file: 'fitting.py', line: 143,
    sig: 'ExpFit(x, y)',
    desc: 'Exponential model y ≈ a·exp(bx) fitted via log-linearization and QR least squares (validates y_i > 0).',
    note: 'Fast closed-form initialization',
  },
  {
    name: 'NonlinearFit', mod: 'fitting', file: 'fitting.py', line: 187,
    sig: 'NonlinearFit(model, x, y, init_params, max_iter=100, tol=1e-8, lam=1e-3, derivative_method="central", verbose=False)',
    desc: 'Adaptive Levenberg–Marquardt nonlinear least squares solving augmented damped QR systems without forming JᵀJ. Includes one-sided boundary-safe FD Jacobians, guarded domain handling, and structured trace(print_output=True).',
    note: 'Boundary-safe QR LM · .converged',
  },
  {
    name: 'plot_fit', mod: 'fitting', file: 'fitting.py', line: 411,
    sig: 'plot_fit(x, y, fit_objects, labels=None, true_func=None, num_points=200, ax=None, show=None)',
    desc: 'Optional matplotlib visualization helper plotting observations, fitted curves, and optional ground truth on a new or existing Axes.',
    note: 'Optional extra: matplotlib',
  },
  {
    name: 'plot_residuals', mod: 'fitting', file: 'fitting.py', line: 455,
    sig: 'plot_residuals(x, y, fit_objects, labels=None, mode="line", ax=None, show=None)',
    desc: 'Optional matplotlib helper comparing residual curves ("line") or absolute residual bars ("bar") across multiple fit objects.',
    note: 'Optional extra: matplotlib',
  },

  // exceptions.py (7)
  {
    name: 'NumericalError', mod: 'exceptions', file: 'exceptions.py', line: 1,
    sig: 'class NumericalError(Exception)',
    desc: 'Base exception class for all numerical and domain errors raised across numethods.',
    note: 'Root of exception hierarchy',
  },
  {
    name: 'NonSquareMatrixError', mod: 'exceptions', file: 'exceptions.py', line: 5,
    sig: 'class NonSquareMatrixError(NumericalError)',
    desc: 'Raised when a non-square matrix is passed to operations requiring square matrices (LU, Cholesky, ConjugateGradient, inverse, eigenvalues).',
    note: 'Subclass of NumericalError',
  },
  {
    name: 'SingularMatrixError', mod: 'exceptions', file: 'exceptions.py', line: 9,
    sig: 'class SingularMatrixError(NumericalError)',
    desc: 'Raised when a matrix is singular or rank-deficient within scale-aware working precision pivot_tolerance.',
    note: 'Subclass of NumericalError',
  },
  {
    name: 'NotSymmetricError', mod: 'exceptions', file: 'exceptions.py', line: 13,
    sig: 'class NotSymmetricError(NumericalError)',
    desc: 'Raised by Cholesky and ConjugateGradient when |a_ij - a_ji| exceeds 1e-12 · max|a|.',
    note: 'Subclass of NumericalError',
  },
  {
    name: 'NotPositiveDefiniteError', mod: 'exceptions', file: 'exceptions.py', line: 17,
    sig: 'class NotPositiveDefiniteError(NumericalError)',
    desc: 'Raised by Cholesky when a diagonal radicand is non-positive or by ConjugateGradient when pᵀAp ≤ 0.',
    note: 'Subclass of NumericalError',
  },
  {
    name: 'ConvergenceError', mod: 'exceptions', file: 'exceptions.py', line: 21,
    sig: 'class ConvergenceError(NumericalError)',
    desc: 'Raised when iterative solvers (Jacobi, SOR, CG, roots, BVP, optimization, QR, SVD, implicit ODE Newton, RK45 h_min) fail to converge.',
    note: 'Subclass of NumericalError',
  },
  {
    name: 'DomainError', mod: 'exceptions', file: 'exceptions.py', line: 25,
    sig: 'class DomainError(NumericalError)',
    desc: 'Raised when inputs violate mathematical domain assumptions (same-sign root brackets, invalid interval a ≥ b, underdetermined least squares m < n, NaN/domain failures).',
    note: 'Subclass of NumericalError',
  },
];

export const TUTORIALS = [
  {
    num: '01',
    title: 'Vectors & Matrices',
    file: 'tutorial1_vectors_matrices.ipynb',
    mod: 'numethods.linalg',
    summary: 'Foundations of Matrix and Vector data structures, operator overloading (@, .T, indexing), and vector/matrix norms (1, 2, ∞, Frobenius).',
    topics: ['Dot products & Euclidean / L₁ / L∞ norms', 'Matrix-vector & matrix-matrix products', 'Spectral norm & condition number via SVD'],
    lab: 'linear',
  },
  {
    num: '02',
    title: 'Linear Systems & Conjugate Gradient',
    file: 'tutorial2_linear_systems.ipynb',
    mod: 'numethods.solvers',
    summary: 'Direct factorizations, stationary relaxation (Jacobi/GS/SOR), and Krylov Conjugate Gradient (plain & Jacobi-preconditioned) on SPD systems.',
    topics: ['Gauss–Jordan, PA = LU & Cholesky', 'Scale-invariant Jacobi, Gauss–Seidel & SOR', 'ConjugateGradient & Jacobi PCG on 1D Poisson SPD'],
    lab: 'linear',
  },
  {
    num: '03',
    title: 'Orthogonalization & QR Factorization',
    file: 'tutorial3_orthogonalization.ipynb',
    mod: 'numethods.orthogonal',
    summary: 'Why normal equations lose accuracy and how Classical GS, Modified GS, and Householder reflections behave on the ill-conditioned Läuchli matrix.',
    topics: ['Inner products & orthonormal bases', 'Loss of orthogonality: CGS vs MGS vs Householder', 'Overdetermined linear least squares'],
    lab: 'qr',
  },
  {
    num: '04',
    title: 'Scalar & Multidimensional Root Finding',
    file: 'tutorial4_root_finding.ipynb',
    mod: 'numethods.roots',
    summary: 'Bracketing, fixed-point, Brent, and Newton methods in 1D, plus damped NewtonSystem and O(n²) Broyden quasi-Newton for nonlinear systems F(x) = 0.',
    topics: ['Bisection, Illinois Regula Falsi, Brent, Newton', 'Damped NewtonSystem with FD/exact Jacobian', 'Good Broyden rank-1 updates in ℝⁿ'],
    lab: 'roots',
  },
  {
    num: '05',
    title: 'Interpolation & Splines',
    file: 'tutorial5_interpolation.ipynb',
    mod: 'numethods.interpolation',
    summary: 'Log-scaled barycentric Lagrange, Newton divided differences, overcoming the Runge phenomenon with Chebyshev nodes, and geophysical velocity profiles.',
    topics: ['Overflow-safe barycentric Lagrange & Newton DD', 'Runge phenomenon & chebyshev_nodes', 'Natural/clamped CubicSpline & borehole velocity'],
    lab: 'interp',
  },
  {
    num: '06',
    title: 'Eigenvalues & SVD',
    file: 'tutorial6_eigenvalues_svd.ipynb',
    mod: 'numethods.eigen',
    summary: 'From power iteration and cubic Rayleigh Quotient Iteration to scale-safe Francis double-shift QR for complex spectra and one-sided Jacobi SVD denoising.',
    topics: ['Power, Shifted Inverse & cubic RQI', 'Hessenberg + scale-safe Francis double-shift QR', 'One-sided Jacobi SVD & low-rank denoising'],
    lab: 'eigen',
  },
  {
    num: '07',
    title: 'ODE Initial Value Solvers',
    file: 'tutorial7_ode_solvers.ipynb',
    mod: 'numethods.ode',
    summary: 'Explicit Runge–Kutta, stiff stability with implicit Newton solvers, Adams multistep schemes, adaptive RK45/DOPRI5, and radioactive decay chains.',
    topics: ['Euler, Heun, RK2, RK4 convergence orders', 'Stiffness: BackwardEuler & ODETrapezoidal', 'RK45, Dormand–Prince (FSAL) & Bateman decay chain'],
    lab: 'ode',
  },
  {
    num: '08',
    title: 'Differentiation & Quadrature',
    file: 'tutorial8_quadrature_differentiation.ipynb',
    mod: 'differentiation & quadrature',
    summary: 'Truncation vs. floating-point cancellation V-curves, Richardson extrapolation, Gauss–Legendre, Romberg, Adaptive Simpson, and buried-cylinder gravity anomalies.',
    topics: ['Optimal automatic finite-difference step h*', 'Composite rules, Gauss–Legendre & Romberg', 'Geophysical gravity anomaly & kink singularities'],
    lab: 'calc',
  },
  {
    num: '09',
    title: 'Curve Fitting & Nonlinear Least Squares',
    file: 'tutorial9_curve_fitting.ipynb',
    mod: 'numethods.fitting',
    summary: 'Scaled Vandermonde polynomials, custom linear bases, log-linear exponential regression, boundary-safe Levenberg–Marquardt, and AICc model selection.',
    topics: ['PolyFit, LinearFit & ExpFit error structure', 'Damped QR Levenberg–Marquardt (NonlinearFit)', 'Overfitting (AICc) & seismic velocity gradient'],
    lab: 'fitting',
  },
  {
    num: '10',
    title: 'Boundary Value Problems & Optimization',
    file: 'tutorial10_bvp_optimization.ipynb',
    mod: 'bvp & optimization',
    summary: 'Two-point linear and nonlinear BVPs (Dirichlet, ghost-point Neumann, Bratu combustion, shooting vs. finite differences) and 1D/nD unconstrained optimization.',
    topics: ['LinearBVP (O(h²) Dirichlet/Neumann), ShootingBVP & FiniteDifferenceBVP', 'GoldenSection vs. BrentMinimize in 1D', 'SteepestDescent, BFGS & Modified-Cholesky NewtonOptimize on Rosenbrock'],
    lab: 'bvp',
  },
  {
    num: '11',
    title: 'Advanced & Constrained Optimization',
    file: 'tutorial11_constrained_optimization.ipynb',
    mod: 'optimization & constrained',
    summary: 'Strong Wolfe line search, L-BFGS, Trust-Region, Nelder-Mead, FISTA/ADMM LASSO, Differential Evolution, box ProjectedNewton, Simplex/Interior-Point LP, Active-Set QP, ALM, and SQP.',
    topics: ['LBFGS, NonlinearCG, TrustRegion (Steihaug/Dogleg) & NelderMead', 'Sparse LASSO via ISTA/FISTA/ADMM & global DE on Rastrigin', 'ProjectedNewton, SimplexLP vs. InteriorPointLP, Active-Set QP, ALM & SQP'],
    lab: 'constrained',
  },
];

export const REFERENCES = [
  {
    id: '[1]',
    cite: 'Golub, G. H., & Van Loan, C. F. (2013). <em>Matrix Computations</em> (4th ed.). Johns Hopkins University Press.',
    modules: ['linalg.py', 'solvers.py', 'orthogonal.py', 'eigen.py'],
    note: 'LU partial pivoting, Cholesky, Conjugate Gradient, Householder QR, Hessenberg reduction, Francis double-shift QR, and one-sided Jacobi SVD.',
  },
  {
    id: '[2]',
    cite: 'Trefethen, L. N., & Bau, D. (1997). <em>Numerical Linear Algebra</em>. SIAM.',
    modules: ['orthogonal.py', 'eigen.py', 'linalg.py', 'solvers.py'],
    note: 'Loss of orthogonality in CGS vs. MGS vs. Householder, Rayleigh Quotient Iteration cubic convergence, Krylov subspaces, and conditioning.',
  },
  {
    id: '[3]',
    cite: 'Hestenes, M. R., & Stiefel, E. (1952). "Methods of Conjugate Gradients for Solving Linear Systems." <em>Journal of Research of the National Bureau of Standards</em>, 49(6), 409-436.',
    modules: ['solvers.py', 'optimization.py'],
    note: 'Krylov Conjugate Gradient and preconditioned CG for symmetric positive-definite linear systems in ConjugateGradient, plus Hestenes-Stiefel nonlinear CG.',
  },
  {
    id: '[4]',
    cite: 'Burden, R. L., Faires, J. D., & Burden, A. M. (2015). <em>Numerical Analysis</em> (10th ed.). Cengage Learning.',
    modules: ['roots.py', 'interpolation.py', 'quadrature.py', 'differentiation.py', 'bvp.py'],
    note: 'Bisection, Newton-Raphson, Secant, divided differences, cubic splines, Romberg integration, Adams multistep, and two-point BVP methods.',
  },
  {
    id: '[5]',
    cite: 'Brent, R. P. (1973). <em>Algorithms for Minimization without Derivatives</em> (Ch. 3-5). Prentice-Hall.',
    modules: ['roots.py', 'optimization.py'],
    note: 'Safeguarded root finding (Brent) and parabolic-interpolation 1D minimization (BrentMinimize).',
  },
  {
    id: '[6]',
    cite: 'Dowell, M., & Jarratt, P. (1971). "A modified regula falsi method for computing the root of an equation." <em>BIT Numerical Mathematics</em>, 11(2), 168-174.',
    modules: ['roots.py'],
    note: 'The Illinois endpoint-halving modification used by default in RegulaFalsi.',
  },
  {
    id: '[7]',
    cite: 'Broyden, C. G. (1965). "A Class of Methods for Solving Nonlinear Simultaneous Equations." <em>Mathematics of Computation</em>, 19(92), 577-593.',
    modules: ['roots.py'],
    note: 'Good Broyden rank-1 quasi-Newton inverse Jacobian updates via Sherman-Morrison in Broyden.',
  },
  {
    id: '[8]',
    cite: 'Berrut, J.-P., & Trefethen, L. N. (2004). "Barycentric Lagrange Interpolation." <em>SIAM Review</em>, 46(3), 501-517.',
    modules: ['interpolation.py'],
    note: 'Numerically stable O(n) second barycentric evaluation and overflow-safe weight scaling in LagrangeInterpolation.',
  },
  {
    id: '[9]',
    cite: 'Francis, J. G. F. (1961-1962). "The QR Transformation: A Unitary Analogue to the LR Transformation, Parts I & II." <em>The Computer Journal</em>, 4(3-4), 265-271, 332-345.',
    modules: ['eigen.py'],
    note: 'Implicit double-shift bulge chasing for real Schur form and complex conjugate eigenvalues in QREigenvalues.',
  },
  {
    id: '[10]',
    cite: 'Hestenes, M. R. (1958). "Inversion of matrices by biorthogonalization and related results." <em>Journal of the Society for Industrial and Applied Mathematics</em>, 6(1), 51-90.',
    modules: ['eigen.py'],
    note: 'One-sided Jacobi column orthogonalization directly on A in SVD without squaring the condition number.',
  },
  {
    id: '[11]',
    cite: 'Fehlberg, E. (1969). <em>Low-order classical Runge-Kutta formulas with stepsize control</em>. NASA Technical Report R-315; and Dormand, J. R., & Prince, P. J. (1980). <em>J. Comput. Appl. Math.</em>, 6(1), 19-26.',
    modules: ['ode.py'],
    note: 'Exact Butcher tableaux for RK45 (Fehlberg) and DormandPrince (DOPRI5 with FSAL stage reuse).',
  },
  {
    id: '[12]',
    cite: 'Hairer, E., Nørsett, S. P., & Wanner, G. (1993). <em>Solving Ordinary Differential Equations I: Nonstiff Problems</em> (2nd ed.). Springer.',
    modules: ['ode.py'],
    note: 'Adaptive step-size controllers, variable-step Adams multistep weights, and stiff vs. non-stiff stability regions.',
  },
  {
    id: '[13]',
    cite: 'Ascher, U. M., Mattheij, R. M. M., & Russell, R. D. (1995). <em>Numerical Solution of Boundary Value Problems for Ordinary Differential Equations</em>. SIAM.',
    modules: ['bvp.py'],
    note: 'Second-order finite differences with ghost-point Neumann conditions, shooting methods, and damped tridiagonal Newton in bvp.py.',
  },
  {
    id: '[14]',
    cite: 'Nocedal, J., & Wright, S. J. (2006). <em>Numerical Optimization</em> (2nd ed.). Springer.',
    modules: ['optimization.py', 'constrained.py', 'roots.py', 'fitting.py'],
    note: 'Strong Wolfe line search, Nonlinear CG, BFGS/L-BFGS/DFP/SR1, Trust-Region (Steihaug/Dogleg), Simplex/Mehrotra IPM LP, Active-Set QP, Penalty/Barrier/ALM, and SQP.',
  },
  {
    id: '[15]',
    cite: 'Marquardt, D. W. (1963). "An Algorithm for Least-Squares Estimation of Nonlinear Parameters." <em>J. SIAM</em>, 11(2), 431-441; and Moré, J. J. (1978). <em>Lecture Notes in Mathematics</em>, 630, 105-116.',
    modules: ['fitting.py'],
    note: 'Damped Gauss-Newton trust-region updates solved via augmented Householder QR in NonlinearFit.',
  },
  {
    id: '[16]',
    cite: 'Blakely, R. J. (1995). <em>Potential Theory in Gravity and Magnetic Applications</em>. Cambridge University Press.',
    modules: ['quadrature.py'],
    note: 'Analytical and strip-integrated vertical gravity anomaly of a buried horizontal cylinder (Tutorial 8).',
  },
  {
    id: '[17]',
    cite: 'Bertsekas, D. P. (1999). <em>Nonlinear Programming</em> (2nd ed.). Athena Scientific.',
    modules: ['constrained.py'],
    note: 'Two-metric active-set ProjectedNewton for box constraints and Augmented Lagrangian duality analysis.',
  },
  {
    id: '[18]',
    cite: 'Beck, A., & Teboulle, M. (2009). "A Fast Iterative Shrinkage-Thresholding Algorithm for Linear Inverse Problems." <em>SIAM Journal on Imaging Sciences</em>, 2(1), 183-202.',
    modules: ['optimization.py'],
    note: 'ISTA and FISTA accelerated proximal gradient with backtracking majorization in ProximalGradient.',
  },
  {
    id: '[19]',
    cite: 'Boyd, S., Parikh, N., Chu, E., Peleato, B., & Eckstein, J. (2011). "Distributed Optimization and Statistical Learning via the Alternating Direction Method of Multipliers." <em>Foundations and Trends in Machine Learning</em>, 3(1), 1-122.',
    modules: ['optimization.py'],
    note: 'Scaled-dual ADMM splitting, single Cholesky factorization, and primal/dual residual stopping in ADMM.',
  },
  {
    id: '[20]',
    cite: 'Lagarias, J. C., Reeds, J. A., Wright, M. H., & Wright, P. E. (1998). "Convergence Properties of the Nelder-Mead Simplex Method in Low Dimensions." <em>SIAM Journal on Optimization</em>, 9(1), 112-147.',
    modules: ['optimization.py'],
    note: 'Canonical reflection, expansion, contraction, and shrink rules implemented in NelderMead.',
  },
  {
    id: '[21]',
    cite: 'Storn, R., & Price, K. (1997). "Differential Evolution: A Simple and Efficient Heuristic for Global Optimization over Continuous Spaces." <em>Journal of Global Optimization</em>, 11(4), 341-359.',
    modules: ['optimization.py'],
    note: 'DE/rand/1/bin population-based global optimizer implemented in DifferentialEvolution.',
  },
];
