/**
 * Complete verified catalog of numethods v0.2.0:
 * - All 67 public classes, functions, and exceptions in numethods.__all__
 * - All 9 Jupyter tutorials in tutorials/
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
  'quadrature.py',
  'differentiation.py',
  'fitting.py',
];

export const API_CATALOG = [
  // linalg.py (4)
  {
    name: 'Vector', mod: 'linalg', file: 'linalg.py', line: 11,
    sig: 'Vector(data: Iterable[float])',
    desc: 'Dense real vector backed by a Python list of floats. Supports +, -, unary -, scalar */÷, ==, dot(), norm()/norm1(), norm2(), norm_inf(), and copy().',
    note: 'Mutable container · O(n) ops',
  },
  {
    name: 'Matrix', mod: 'linalg', file: 'linalg.py', line: 89,
    sig: 'Matrix(rows: List[Iterable[float]])',
    desc: 'Dense real matrix supporting @ (matrix-matrix and matrix-vector multiply), .T, A[i, j], A[i], zeros(), identity(), inverse(), condition_number("1"|"inf"|"2"), and norms (1, 2, inf, Frobenius).',
    note: 'norm2 & cond("2") via Jacobi SVD',
  },
  {
    name: 'forward_substitution', mod: 'linalg', file: 'linalg.py', line: 334,
    sig: 'forward_substitution(L: Matrix, b: Vector) -> Vector',
    desc: 'Solves lower-triangular system Lx = b with scale-aware zero-pivot detection (pivot_tolerance).',
    note: 'O(n²) · raises SingularMatrixError',
  },
  {
    name: 'backward_substitution', mod: 'linalg', file: 'linalg.py', line: 352,
    sig: 'backward_substitution(U: Matrix, b: Vector) -> Vector',
    desc: 'Solves upper-triangular system Ux = b with scale-aware zero-pivot detection.',
    note: 'O(n²) · raises SingularMatrixError',
  },

  // solvers.py (6)
  {
    name: 'LUDecomposition', mod: 'solvers', file: 'solvers.py', line: 15,
    sig: 'LUDecomposition(A: Matrix, record_steps: bool = False)',
    desc: 'LU factorization with partial pivoting (PA = LU). Stores permutation vector perm (builds P on demand), provides solve(b), det(), inverse(), and optional trace().',
    note: '2/3 n³ flops · backward stable',
  },
  {
    name: 'GaussJordan', mod: 'solvers', file: 'solvers.py', line: 106,
    sig: 'GaussJordan(A: Matrix, record_steps: bool = False)',
    desc: 'Full Gauss–Jordan row reduction with partial pivoting on augmented matrix [A | b], with optional column-by-column trace().',
    note: 'O(n³) · educational trace',
  },
  {
    name: 'Cholesky', mod: 'solvers', file: 'solvers.py', line: 277,
    sig: 'Cholesky(A: Matrix, record_steps: bool = False)',
    desc: 'Cholesky factorization A = LLᵀ for symmetric positive-definite matrices. Validates symmetry (1e-12 relative) and positive definiteness, caches Lᵀ for fast solve(b).',
    note: '1/3 n³ flops · SPD required',
  },
  {
    name: 'Jacobi', mod: 'solvers', file: 'solvers.py', line: 208,
    sig: 'Jacobi(A: Matrix, b: Vector, tol=1e-10, max_iter=10_000)',
    desc: 'Stationary Jacobi iteration for Ax = b. Records ||Ax - b||₂ in history and uses relative stopping test |r| ≤ tol(1 + ||x||₂).',
    note: 'Converges for strictly diag. dom. A',
  },
  {
    name: 'GaussSeidel', mod: 'solvers', file: 'solvers.py', line: 266,
    sig: 'GaussSeidel(A: Matrix, b: Vector, tol=1e-10, max_iter=10_000)',
    desc: 'In-place Gauss–Seidel stationary iteration (implemented as SOR with ω = 1.0). Typically converges roughly twice as fast as Jacobi.',
    note: 'Converges for all SPD matrices',
  },
  {
    name: 'SOR', mod: 'solvers', file: 'solvers.py', line: 230,
    sig: 'SOR(A: Matrix, b: Vector, omega=1.5, tol=1e-10, max_iter=10_000)',
    desc: 'Successive over-relaxation for 0 < ω < 2. Dramatic acceleration near optimal ω for SPD and elliptic PDE discretizations.',
    note: 'Requires 0 < ω < 2',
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

  // roots.py (7)
  {
    name: 'Bisection', mod: 'roots', file: 'roots.py', line: 23,
    sig: 'Bisection(f, a, b, tol=1e-10, max_iter=10_000)',
    desc: 'Guaranteed bracketing root finder on [a, b] with f(a)f(b) ≤ 0. Handles exact endpoint roots and floating-point midpoint exhaustion.',
    note: 'Linear rate 1/2 · .solve() / .trace()',
  },
  {
    name: 'RegulaFalsi', mod: 'roots', file: 'roots.py', line: 92,
    sig: 'RegulaFalsi(f, a, b, tol=1e-10, max_iter=10_000, illinois=True)',
    desc: 'False position bracketing solver. Default illinois=True halves stale endpoint values to prevent one-sided stalling.',
    note: 'Illinois: superlinear ~ 1.442',
  },
  {
    name: 'Brent', mod: 'roots', file: 'roots.py', line: 165,
    sig: 'Brent(f, a, b, tol=1e-10, max_iter=10_000)',
    desc: 'Brent’s hybrid method combining inverse quadratic interpolation and secant steps safeguarded by bisection. Guaranteed convergence with superlinear speed.',
    note: 'Recommended derivative-free solver',
  },
  {
    name: 'FixedPoint', mod: 'roots', file: 'roots.py', line: 247,
    sig: 'FixedPoint(g, x0, tol=1e-10, max_iter=10_000)',
    desc: 'Fixed-point iteration x_{k+1} = g(x_k) with divergence checks and relative stopping criterion.',
    note: 'Converges when |g\'(r)| < 1',
  },
  {
    name: 'Secant', mod: 'roots', file: 'roots.py', line: 278,
    sig: 'Secant(f, x0, x1, tol=1e-10, max_iter=10_000)',
    desc: 'Two-point derivative-free secant method using finite-difference slope approximations.',
    note: 'Superlinear order φ ≈ 1.618',
  },
  {
    name: 'NewtonRoot', mod: 'roots', file: 'roots.py', line: 320,
    sig: 'NewtonRoot(f, df, x0, tol=1e-10, max_iter=10_000)',
    desc: 'Newton–Raphson iteration x_{k+1} = x_k - f(x_k)/f\'(x_k) with zero-derivative and overflow guards.',
    note: 'Quadratic order 2 for simple roots',
  },
  {
    name: 'print_trace', mod: 'roots', file: 'roots.py', line: 361,
    sig: 'print_trace(steps: List[Dict[str, Any]]) -> None',
    desc: 'Pretty-prints tabular iteration history returned by any root solver’s .trace() method.',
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
    desc: 'Lagrange polynomial evaluated via the numerically stable second barycentric formula. Precomputes weights in O(n²); O(n) evaluation and O(n) add_point().',
    note: 'Berrut & Trefethen (2004)',
  },
  {
    name: 'CubicSpline', mod: 'interpolation', file: 'interpolation.py', line: 145,
    sig: 'CubicSpline(x, y, bc="natural", fprime=None)',
    desc: 'C² piecewise cubic spline solved in O(n) via Thomas tridiagonal algorithm. Supports natural (S\'\'=0) and clamped boundary conditions plus derivative(t, order=1|2|3).',
    note: 'O(h⁴) accuracy · no Runge oscillation',
  },
  {
    name: 'chebyshev_nodes', mod: 'interpolation', file: 'interpolation.py', line: 114,
    sig: 'chebyshev_nodes(n: int, a=-1.0, b=1.0) -> List[float]',
    desc: 'Returns n Chebyshev nodes of the first kind on [a, b] in increasing order, minimizing the Lebesgue constant and eliminating the Runge phenomenon.',
    note: 'Optimal node distribution',
  },

  // eigen.py (5)
  {
    name: 'PowerIteration', mod: 'eigen', file: 'eigen.py', line: 47,
    sig: 'PowerIteration(A: Matrix, tol=1e-10, max_iter=5000)',
    desc: 'Finds dominant eigenvalue/eigenvector using a deterministic pseudo-random start vector and one matrix-vector product per iteration via Rayleigh quotient.',
    note: 'Rate |λ₂/λ₁| · .trace() available',
  },
  {
    name: 'InversePowerIteration', mod: 'eigen', file: 'eigen.py', line: 88,
    sig: 'InversePowerIteration(A: Matrix, shift=0.0, tol=1e-10, max_iter=5000)',
    desc: 'Finds the eigenvalue closest to shift. Factorizes (A - shift·I) once with LU and safely perturbs exact-eigenvalue shifts by √ε.',
    note: 'Single O(n³) LU + O(n²) per step',
  },
  {
    name: 'RayleighQuotientIteration', mod: 'eigen', file: 'eigen.py', line: 150,
    sig: 'RayleighQuotientIteration(A: Matrix, tol=1e-12, max_iter=1000)',
    desc: 'Updates the shift to the Rayleigh quotient at every step. Achieves cubic convergence on symmetric matrices and exits cleanly when A - μI becomes singular.',
    note: 'Cubic convergence (3–5 iterations)',
  },
  {
    name: 'QREigenvalues', mod: 'eigen', file: 'eigen.py', line: 375,
    sig: 'QREigenvalues(A: Matrix, tol=1e-10, max_iter=10000, shifted=True)',
    desc: 'Computes all eigenvalues (including complex conjugate pairs). Default shifted=True reduces to upper Hessenberg and runs Francis implicit double-shift QR; shifted=False runs unshifted R_k Q_k.',
    note: 'Real Schur form · complex pairs',
  },
  {
    name: 'SVD', mod: 'eigen', file: 'eigen.py', line: 488,
    sig: 'SVD(A: Matrix, tol=1e-12, max_iter=100)',
    desc: 'Thin singular value decomposition A = U diag(σ) Vᵀ via one-sided Hestenes–Jacobi rotations directly on columns of A (never forms AᵀA). Completes orthonormal U even when rank-deficient.',
    note: 'Full precision for small σ_min',
  },

  // ode.py (11)
  {
    name: 'Euler', mod: 'ode', file: 'ode.py', line: 187,
    sig: 'Euler(f, t0, y0, h)',
    desc: 'Explicit first-order Euler method. Supports scalar floats or Vector systems of ODEs, backward integration (t_end < t0), and exact landing on t_end.',
    note: 'Order 1 · 1 eval/step',
  },
  {
    name: 'Heun', mod: 'ode', file: 'ode.py', line: 192,
    sig: 'Heun(f, t0, y0, h)',
    desc: 'Improved Euler (explicit trapezoidal predictor-corrector Runge–Kutta method).',
    note: 'Order 2 · 2 evals/step',
  },
  {
    name: 'RK2', mod: 'ode', file: 'ode.py', line: 200,
    sig: 'RK2(f, t0, y0, h)',
    desc: 'Explicit midpoint second-order Runge–Kutta integrator.',
    note: 'Order 2 · 2 evals/step',
  },
  {
    name: 'RK4', mod: 'ode', file: 'ode.py', line: 207,
    sig: 'RK4(f, t0, y0, h)',
    desc: 'Classic fourth-order Runge–Kutta workhorse for non-stiff scalar and vector ODE systems.',
    note: 'Order 4 · 4 evals/step',
  },
  {
    name: 'BackwardEuler', mod: 'ode', file: 'ode.py', line: 219,
    sig: 'BackwardEuler(f, t0, y0, h)',
    desc: 'Implicit L-stable first-order method solving y_{n+1} = y_n + h f(t_{n+1}, y_{n+1}) via Newton’s method with a finite-difference Jacobian.',
    note: 'Order 1 · A-stable / L-stable (stiff)',
  },
  {
    name: 'ODETrapezoidal', mod: 'ode', file: 'ode.py', line: 227,
    sig: 'ODETrapezoidal(f, t0, y0, h)',
    desc: 'Implicit trapezoidal rule (Crank–Nicolson) solved with Newton iteration at each step.',
    note: 'Order 2 · A-stable (stiff)',
  },
  {
    name: 'AdamsBashforth', mod: 'ode', file: 'ode.py', line: 244,
    sig: 'AdamsBashforth(f, t0, y0, h, order=2)',
    desc: 'Explicit 2- or 3-step linear multistep solver. Bootstraps with RK4, caches f evaluations, and recomputes variable-step Lagrange weights if the final step is shortened.',
    note: 'Order 2 or 3 · 1 eval/step',
  },
  {
    name: 'AdamsMoulton', mod: 'ode', file: 'ode.py', line: 281,
    sig: 'AdamsMoulton(f, t0, y0, h, steps=2)',
    desc: 'Implicit Adams–Moulton solver (steps=2 gives 3rd-order method; steps=1 gives 2nd-order trapezoidal rule) with Newton solve and cached evaluations.',
    note: 'Order 3 (steps=2) · implicit',
  },
  {
    name: 'PredictorCorrector', mod: 'ode', file: 'ode.py', line: 326,
    sig: 'PredictorCorrector(f, t0, y0, h)',
    desc: 'PECE multistep scheme pairing an AB2 explicit predictor with a trapezoidal corrector (2 evaluations per step, RK4 bootstrap).',
    note: 'Order 2 · 2 evals/step',
  },
  {
    name: 'RK45', mod: 'ode', file: 'ode.py', line: 361,
    sig: 'RK45(f, t0, y0, h, rtol=1e-6, atol=1e-9, ...)',
    desc: 'Adaptive Runge–Kutta–Fehlberg 4(5) embedded integrator with scaled error norm, local extrapolation, step rejection tracking (.rejected), and h_min protection.',
    note: 'Order 5(4) · 6 stages',
  },
  {
    name: 'DormandPrince', mod: 'ode', file: 'ode.py', line: 467,
    sig: 'DormandPrince(f, t0, y0, h, rtol=1e-6, atol=1e-9, ...)',
    desc: 'Adaptive Dormand–Prince 5(4) (DOPRI5) with smaller error constants than RK45 and the FSAL (First Same As Last) stage reuse optimization.',
    note: 'Order 5(4) · FSAL (6 evals/step)',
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
    desc: 'Polynomial least squares fit solved via Householder QR in scaled variable s = (x - shift)/scale for superior conditioning. Evaluates via Horner’s rule.',
    note: 'Scaled Vandermonde · .summary()/.trace()',
  },
  {
    name: 'LinearFit', mod: 'fitting', file: 'fitting.py', line: 85,
    sig: 'LinearFit(x, y, basis: List[Callable[[float], float]])',
    desc: 'General linear least squares fit for arbitrary user-defined basis functions φ_j(x) solved via Householder QR.',
    note: 'Any linear-in-parameters model',
  },
  {
    name: 'ExpFit', mod: 'fitting', file: 'fitting.py', line: 131,
    sig: 'ExpFit(x, y)',
    desc: 'Exponential model y ≈ a·exp(bx) fitted via log-linearization and QR least squares (validates y_i > 0).',
    note: 'Fast closed-form initialization',
  },
  {
    name: 'NonlinearFit', mod: 'fitting', file: 'fitting.py', line: 172,
    sig: 'NonlinearFit(model, x, y, init_params, max_iter=100, tol=1e-8, lam=1e-3, derivative_method="central", verbose=False)',
    desc: 'Adaptive Levenberg–Marquardt nonlinear least squares solving augmented damped QR systems without forming JᵀJ. Accepts only residual-reducing steps and stores full .history.',
    note: 'Damped QR LM · .converged flag',
  },
  {
    name: 'plot_fit', mod: 'fitting', file: 'fitting.py', line: 373,
    sig: 'plot_fit(x, y, fit_objects, labels=None, true_func=None, num_points=200, ax=None, show=None)',
    desc: 'Optional matplotlib visualization helper plotting observations, fitted curves, and optional ground truth on a new or existing Axes.',
    note: 'Optional extra: matplotlib',
  },
  {
    name: 'plot_residuals', mod: 'fitting', file: 'fitting.py', line: 417,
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
    desc: 'Raised when a non-square matrix is passed to operations requiring square matrices (LU, Cholesky, inverse, eigenvalues).',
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
    desc: 'Raised by Cholesky when |a_ij - a_ji| exceeds 1e-12 · max|a|.',
    note: 'Subclass of NumericalError',
  },
  {
    name: 'NotPositiveDefiniteError', mod: 'exceptions', file: 'exceptions.py', line: 17,
    sig: 'class NotPositiveDefiniteError(NumericalError)',
    desc: 'Raised by Cholesky when a diagonal square-root radicand falls below working precision.',
    note: 'Subclass of NumericalError',
  },
  {
    name: 'ConvergenceError', mod: 'exceptions', file: 'exceptions.py', line: 21,
    sig: 'class ConvergenceError(NumericalError)',
    desc: 'Raised when iterative solvers (Jacobi, SOR, roots, QR, SVD, implicit ODE Newton, RK45 h_min) fail to converge.',
    note: 'Subclass of NumericalError',
  },
  {
    name: 'DomainError', mod: 'exceptions', file: 'exceptions.py', line: 25,
    sig: 'class DomainError(NumericalError)',
    desc: 'Raised when inputs violate mathematical domain assumptions (same-sign root brackets, underdetermined least squares m < n, NaN evaluations).',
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
    title: 'Linear Systems of Equations',
    file: 'tutorial2_linear_systems.ipynb',
    mod: 'numethods.solvers',
    summary: 'Direct factorizations vs. stationary iterative solvers, step-by-step elimination traces, and convergence conditions.',
    topics: ['Gauss–Jordan & PA = LU partial pivoting', 'Cholesky factorization for SPD systems', 'Jacobi, Gauss–Seidel & SOR convergence'],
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
    title: 'Root-Finding Methods',
    file: 'tutorial4_root_finding.ipynb',
    mod: 'numethods.roots',
    summary: 'Bracketing, fixed-point, superlinear, and quadratic solvers with convergence order proofs and multiplicity analysis.',
    topics: ['Bisection, Fixed-Point, Secant, Newton', 'Plain vs. Illinois Regula Falsi on x¹⁰ − 1', 'Brent’s hybrid method & trace tables'],
    lab: 'roots',
  },
  {
    num: '05',
    title: 'Interpolation & Splines',
    file: 'tutorial5_interpolation.ipynb',
    mod: 'numethods.interpolation',
    summary: 'Lagrange barycentric form, Newton divided differences, overcoming the Runge phenomenon with Chebyshev nodes, and geophysical velocity profiles.',
    topics: ['Barycentric Lagrange & Newton divided diffs', 'Runge phenomenon & chebyshev_nodes', 'Natural/clamped CubicSpline & borehole velocity'],
    lab: 'interp',
  },
  {
    num: '06',
    title: 'Eigenvalues & SVD',
    file: 'tutorial6_eigenvalues_svd.ipynb',
    mod: 'numethods.eigen',
    summary: 'From power iteration and cubic Rayleigh Quotient Iteration to Francis double-shift QR for complex spectra and one-sided Jacobi SVD denoising.',
    topics: ['Power, Shifted Inverse & cubic RQI', 'Hessenberg + Francis double-shift QR', 'One-sided Jacobi SVD & low-rank denoising'],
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
    summary: 'Scaled Vandermonde polynomials, custom linear bases, log-linear exponential regression, Levenberg–Marquardt optimization, and AICc model selection.',
    topics: ['PolyFit, LinearFit & ExpFit error structure', 'Damped QR Levenberg–Marquardt (NonlinearFit)', 'Overfitting (AICc) & seismic velocity gradient'],
    lab: 'fitting',
  },
];

export const REFERENCES = [
  {
    id: '[1]',
    cite: 'Golub, G. H., & Van Loan, C. F. (2013). <em>Matrix Computations</em> (4th ed.). Johns Hopkins University Press.',
    modules: ['linalg.py', 'solvers.py', 'orthogonal.py', 'eigen.py'],
    note: 'LU partial pivoting, Cholesky, Householder QR, Hessenberg reduction, Francis double-shift QR, and one-sided Jacobi SVD.',
  },
  {
    id: '[2]',
    cite: 'Trefethen, L. N., & Bau, D. (1997). <em>Numerical Linear Algebra</em>. SIAM.',
    modules: ['orthogonal.py', 'eigen.py', 'linalg.py'],
    note: 'Loss of orthogonality in CGS vs. MGS vs. Householder, Rayleigh Quotient Iteration cubic convergence, and conditioning.',
  },
  {
    id: '[3]',
    cite: 'Burden, R. L., Faires, J. D., & Burden, A. M. (2015). <em>Numerical Analysis</em> (10th ed.). Cengage Learning.',
    modules: ['roots.py', 'interpolation.py', 'quadrature.py', 'differentiation.py'],
    note: 'Bisection, Newton–Raphson, Secant, divided differences, natural/clamped cubic splines, Romberg integration, and Adams multistep methods.',
  },
  {
    id: '[4]',
    cite: 'Brent, R. P. (1973). <em>Algorithms for Minimization without Derivatives</em> (Ch. 3–4). Prentice-Hall.',
    modules: ['roots.py'],
    note: 'Inverse quadratic interpolation and secant steps safeguarded by bisection in Brent.',
  },
  {
    id: '[5]',
    cite: 'Dowell, M., & Jarratt, P. (1971). "A modified regula falsi method for computing the root of an equation." <em>BIT Numerical Mathematics</em>, 11(2), 168–174.',
    modules: ['roots.py'],
    note: 'The Illinois endpoint-halving modification used by default in RegulaFalsi.',
  },
  {
    id: '[6]',
    cite: 'Berrut, J.-P., & Trefethen, L. N. (2004). "Barycentric Lagrange Interpolation." <em>SIAM Review</em>, 46(3), 501–517.',
    modules: ['interpolation.py'],
    note: 'Numerically stable O(n) second barycentric evaluation and O(n) weight update in LagrangeInterpolation.',
  },
  {
    id: '[7]',
    cite: 'Francis, J. G. F. (1961–1962). "The QR Transformation: A Unitary Analogue to the LR Transformation, Parts I & II." <em>The Computer Journal</em>, 4(3–4), 265–271, 332–345.',
    modules: ['eigen.py'],
    note: 'Implicit double-shift bulge chasing for real Schur form and complex conjugate eigenvalues in QREigenvalues.',
  },
  {
    id: '[8]',
    cite: 'Hestenes, M. R. (1958). "Inversion of matrices by biorthogonalization and related results." <em>Journal of the Society for Industrial and Applied Mathematics</em>, 6(1), 51–90.',
    modules: ['eigen.py'],
    note: 'One-sided Jacobi column orthogonalization directly on A in SVD without squaring the condition number.',
  },
  {
    id: '[9]',
    cite: 'Fehlberg, E. (1969). <em>Low-order classical Runge–Kutta formulas with stepsize control</em>. NASA Technical Report R-315; and Dormand, J. R., & Prince, P. J. (1980). <em>J. Comput. Appl. Math.</em>, 6(1), 19–26.',
    modules: ['ode.py'],
    note: 'Exact Butcher tableaux for RK45 (Fehlberg) and DormandPrince (DOPRI5 with FSAL stage reuse).',
  },
  {
    id: '[10]',
    cite: 'Hairer, E., Nørsett, S. P., & Wanner, G. (1993). <em>Solving Ordinary Differential Equations I: Nonstiff Problems</em> (2nd ed.). Springer.',
    modules: ['ode.py'],
    note: 'Adaptive step-size controllers, variable-step Adams multistep weights, and stiff vs. non-stiff stability regions.',
  },
  {
    id: '[11]',
    cite: 'Marquardt, D. W. (1963). "An Algorithm for Least-Squares Estimation of Nonlinear Parameters." <em>J. SIAM</em>, 11(2), 431–441; and Moré, J. J. (1978). <em>Lecture Notes in Mathematics</em>, 630, 105–116.',
    modules: ['fitting.py'],
    note: 'Damped Gauss–Newton trust-region updates solved via augmented Householder QR in NonlinearFit.',
  },
  {
    id: '[12]',
    cite: 'Blakely, R. J. (1995). <em>Potential Theory in Gravity and Magnetic Applications</em>. Cambridge University Press.',
    modules: ['quadrature.py'],
    note: 'Analytical and strip-integrated vertical gravity anomaly of a buried horizontal cylinder (Tutorial 8).',
  },
];
