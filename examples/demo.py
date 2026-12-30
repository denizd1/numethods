from numethods import Matrix, Vector
from numethods.orthogonal import (
    QRHouseholder,
    QRModifiedGramSchmidt,
    LeastSquaresSolver,
)
from numethods.solvers import (
    LUDecomposition,
    GaussJordan,
    Jacobi,
    GaussSeidel,
    SOR,
    Cholesky,
)
from numethods.roots import (
    Bisection,
    RegulaFalsi,
    Brent,
    FixedPoint,
    Secant,
    NewtonRoot,
    print_trace,
)
from numethods.interpolation import (
    NewtonInterpolation,
    LagrangeInterpolation,
    CubicSpline,
)
from numethods.quadrature import (
    Trapezoidal,
    Simpson,
    GaussLegendre,
    AdaptiveSimpson,
    Romberg,
)
from numethods.eigen import (
    PowerIteration,
    InversePowerIteration,
    RayleighQuotientIteration,
    QREigenvalues,
    SVD,
)
from numethods.ode import (
    Euler,
    Heun,
    RK2,
    RK4,
    BackwardEuler,
    ODETrapezoidal,
    AdamsBashforth,
    AdamsMoulton,
    PredictorCorrector,
    RK45,
    DormandPrince,
)
from numethods.differentiation import (
    ForwardDiff,
    BackwardDiff,
    CentralDiff,
    CentralDiff4th,
    SecondDerivative,
    RichardsonExtrap,
)
from numethods.fitting import (
    LinearFit,
    NonlinearFit,
    PolyFit,
    ExpFit,
    plot_fit,
    plot_residuals,
)
import math


def run_solver(Solver, name, **kwargs):
    # Test problem: y' = -2y + t, y(0) = 1
    f = lambda t, y: -2 * y + t
    t0, y0, h, t_end = 0.0, 1.0, 0.1, 2.0
    solver = Solver(f, t0, y0, h, **kwargs)
    ts, ys = solver.solve(t_end)
    print(f"{name:20s} final y({t_end}) ≈ {ys[-1]:.6f}")
    return ts, ys


def demo_ode():
    print("Solving y' = -2y + t,  y(0)=1,  over [0, 2]")
    print("=" * 60)

    run_solver(Euler, "Euler")
    run_solver(Heun, "Heun (Improved Euler)")
    run_solver(RK2, "RK2 (Midpoint)")
    run_solver(RK4, "RK4 (Classic)")
    run_solver(BackwardEuler, "Backward Euler")
    run_solver(ODETrapezoidal, "Trapezoidal Rule")
    run_solver(AdamsBashforth, "Adams-Bashforth (2-step)", order=2)
    run_solver(AdamsMoulton, "Adams-Moulton (2-step)")
    run_solver(PredictorCorrector, "Predictor-Corrector")
    run_solver(RK45, "RK45 (adaptive)", rtol=1e-6)
    run_solver(DormandPrince, "Dormand-Prince", rtol=1e-6)

    print("=" * 60)
    print("All solvers finished.")

    # Systems: y0 is a list and f returns a list (harmonic oscillator)
    osc = lambda t, y: [y[1], -y[0]]
    ts, ys = RK4(osc, 0.0, [1.0, 0.0], 0.01).solve(math.pi)
    print(f"Harmonic oscillator with RK4: y(pi) ≈ {ys[-1]} (exact [-1, 0])")


def demo_differentiation():
    f = lambda x: x**3  # f'(x) = 3x^2, f''(x) = 6x
    x0 = 2.0

    print("Forward  :", ForwardDiff(f, x0))
    print("Backward :", BackwardDiff(f, x0))
    print("Central  :", CentralDiff(f, x0))
    print("4th order:", CentralDiff4th(f, x0))
    print("Richardson:", RichardsonExtrap(f, x0))
    print("Second derivative:", SecondDerivative(f, x0))


def demo_qr():
    A = Matrix([[2, -1], [1, 2], [1, 1]])

    b = Vector([1, 2, 3])

    # Factorization
    qr = QRHouseholder(A)
    Q, R = qr.Q, qr.R
    print("Q =", Q)
    print("R =", R)

    qrm = QRModifiedGramSchmidt(A)
    Qm, Rm = qrm.Q, qrm.R
    print("Qm =", Qm)
    print("Rm =", Rm)
    print("Q^T Q =", Q.T @ Q)
    print("Qm^T Qm =", Qm.T @ Qm)
    print("A=Qm Rm =", Qm @ Rm)
    print("A=Q R =", Q @ R)

    # Solve Ax = b (least squares, since A is tall)
    x_ls = LeastSquaresSolver(A, b).solve()
    print("Least squares solution:", x_ls)


def demo_eigen():
    A = Matrix([[4, 1, 1], [1, 3, 0], [1, 0, 2]])
    print("\n=== Power Iteration ===")
    solver_pi = PowerIteration(A, tol=1e-12, max_iter=100)
    lam, x = solver_pi.solve()
    solver_pi.trace()
    print(f"Dominant eigenvalue ≈ {lam:.6f}, eigenvector ≈ {x}\n")

    print("\n=== Inverse Power Iteration (shift=0) ===")
    solver_ip = InversePowerIteration(A, shift=0.0, tol=1e-12, max_iter=100)
    mu, x = solver_ip.solve()
    solver_ip.trace()
    print(f"Smallest eigenvalue ≈ {mu:.6f}, eigenvector ≈ {x}\n")

    print("\n=== Rayleigh Quotient Iteration ===")
    solver_rqi = RayleighQuotientIteration(A, tol=1e-12, max_iter=20)
    mu, x = solver_rqi.solve()
    solver_rqi.trace()
    print(f"Eigenvalue ≈ {mu:.6f}, eigenvector ≈ {x}\n")

    print("\n=== QR algorithm (all eigenvalues) ===")
    print("Eigenvalues:", QREigenvalues(A).eigenvalues())
    print("Rotation matrix:", QREigenvalues(Matrix([[0, -1], [1, 0]])).eigenvalues())

    M = Matrix([[3, 1, 1], [-1, 3, 1], [1, 1, 3], [0, 2, 1]])
    U, S, V = SVD(M).solve()
    print("Singular values:", S)


def demo_linear_solvers():
    A = Matrix([[4, -1, 0], [-1, 4, -1], [0, -1, 3]])
    b = Vector([15, 10, 10])

    lu = LUDecomposition(A)
    print("LU:", lu.solve(b), " det(A) =", lu.det())
    print("Gauss-Jordan:", GaussJordan(A).solve(b))
    print("Cholesky:", Cholesky(A).solve(b))
    print("Jacobi:", Jacobi(A, b, tol=1e-12).solve())
    print("Gauss-Seidel:", GaussSeidel(A, b, tol=1e-12).solve())
    print("SOR (omega=1.1):", SOR(A, b, omega=1.1, tol=1e-12).solve())


def demo_roots():
    f = lambda x: x**2 - 2
    df = lambda x: 2 * x

    # Newton
    steps = NewtonRoot(f, df, x0=1.0).trace()
    print("Newton Method Trace (x^2 - 2):")
    print_trace(steps)

    # Secant
    steps = Secant(f, 0, 2).trace()
    print("\nSecant Method Trace (x^2 - 2):")
    print_trace(steps)

    # Bisection
    steps = Bisection(f, 0, 2).trace()
    print("\nBisection Method Trace (x^2 - 2):")
    print_trace(steps)

    # Fixed-point: solve
    g = lambda x: 0.5 * (x + 2 / x)
    steps = FixedPoint(g, 1.0).trace()
    print("\nFixed-Point Iteration Trace (x^2 - 2):")
    print_trace(steps)

    # Bracketing methods with faster convergence
    print("\nRegula falsi (Illinois):", RegulaFalsi(f, 0, 2).solve())
    steps = Brent(f, 0, 2).trace()
    print("\nBrent's Method Trace (x^2 - 2):")
    print_trace(steps)


def demo_interpolation():
    x = [0, 1, 2, 3]
    y = [1, 2, 0, 5]
    newt = NewtonInterpolation(x, y)
    lagr = LagrangeInterpolation(x, y)
    t = 1.5
    print("Newton interpolation at", t, "=", newt.evaluate(t))
    print("Lagrange interpolation at", t, "=", lagr.evaluate(t))
    spline = CubicSpline(x, y)
    print("Natural cubic spline at", t, "=", spline.evaluate(t))


def demo_quadrature():
    f = lambda x: x**2
    I1 = Trapezoidal(f, 0, 1, n=100).integrate()
    I2 = Simpson(f, 0, 1, n=100).integrate()
    I3 = GaussLegendre(f, 0, 1, n=2).integrate()

    print("Trapezoidal integral of x^2 over [0,1]:", I1)
    print("Simpson integral of x^2 over [0,1]:", I2)
    print("Gauss-Legendre integral of x^2 over [0,1]:", I3)

    g = math.exp
    print("Gauss-Legendre (5 points, 4 panels) of e^x over [0,1]:",
          GaussLegendre(g, 0, 1, n=5, panels=4).integrate(), "exact:", math.e - 1)
    print("Adaptive Simpson of sqrt(x) over [0,1]:", AdaptiveSimpson(math.sqrt, 0, 1).integrate())
    print("Romberg of e^x over [0,1]:", Romberg(g, 0, 1).integrate())


def demo_fitting():
    x = [0, 1, 2, 3, 4]
    y = [1, 2.7, 7.4, 20.1, 54.6]

    # Polynomial fit (degree 2)
    poly = PolyFit(x, y, degree=2)

    # Exponential fit
    expfit = ExpFit(x, y)

    # Linear fit with a chosen basis (example: [1, x])
    basis = [lambda t: 1.0, lambda t: t]
    lin = LinearFit(x, y, basis)

    # Nonlinear exponential fit (Gauss–Newton / LM)
    def model(x, params):
        a, b = params
        return a * math.exp(b * x)

    nonlin = NonlinearFit(
        model, x, y, init_params=[1.0, 0.8], lam=1e-3, max_iter=50, verbose=True
    )

    # Plot all fits if optional matplotlib is installed
    try:
        plot_fit(
            x,
            y,
            [poly, lin, expfit, nonlin],
            labels=["Polynomial", "Linear (1,x)", "Exponential", "Nonlinear"],
        )
        plot_residuals(
            x,
            y,
            [poly, lin, expfit, nonlin],
            labels=["Polynomial", "Linear (1,x)", "Exponential", "Nonlinear"],
            mode="line",
        )
    except ImportError:
        print("Skipping matplotlib plots (install with `pip install matplotlib`).")
    poly.summary()
    poly.trace()
    lin.summary()
    lin.trace()
    expfit.summary()
    expfit.trace()
    nonlin.summary()
    nonlin.trace()


def demo_v03_methods():
    from numethods import (
        ConjugateGradient,
        NewtonSystem,
        Broyden,
        LinearBVP,
        ShootingBVP,
        FiniteDifferenceBVP,
        GoldenSection,
        BrentMinimize,
        SteepestDescent,
        BFGS,
        NewtonOptimize,
    )

    print("\n=== Conjugate Gradient (SPD) ===")
    A = Matrix([[4, -1, 0], [-1, 4, -1], [0, -1, 3]])
    b = Vector([15, 10, 10])
    cg = ConjugateGradient(A, b, tol=1e-12)
    print("CG:", cg.solve(), f"in {len(cg.history) - 1} steps")

    print("\n=== Nonlinear Systems (NewtonSystem & Broyden) ===")
    # Circle x^2 + y^2 = 4 intersecting hyperbola x*y = 1
    F = lambda v: [v[0] ** 2 + v[1] ** 2 - 4.0, v[0] * v[1] - 1.0]
    print("NewtonSystem:", NewtonSystem(F, [2.0, 0.5]).solve())
    print("Broyden:     ", Broyden(F, [2.0, 0.5]).solve())

    print("\n=== Boundary Value Problems (BVP) ===")
    # Linear BVP: y'' + y = 0, y(0) = 0, y(pi/2) = 1 -> exact y(x) = sin(x)
    xs, ys = LinearBVP(lambda x: 0.0, lambda x: 1.0, lambda x: 0.0, 0.0, math.pi / 2, 0.0, 1.0, n=40).solve()
    print(f"LinearBVP max err vs sin(x): {max(abs(y - math.sin(x)) for x, y in zip(xs, ys)):.3e}")
    # Nonlinear Bratu BVP: y'' = -exp(y), y(0)=0, y(1)=0
    xs_s, ys_s = ShootingBVP(lambda x, y, yp: -math.exp(y), 0.0, 1.0, 0.0, 0.0, s0=0.0, s1=1.0).solve()
    xs_f, ys_f = FiniteDifferenceBVP(lambda x, y, yp: -math.exp(y), 0.0, 1.0, 0.0, 0.0, n=50).solve()
    print(f"Bratu midpoint y(0.5): Shooting={ys_s[len(ys_s)//2]:.6f}, FD-Newton={ys_f[len(ys_f)//2]:.6f}")

    print("\n=== Optimization (1D & Rosenbrock 2D) ===")
    x_gs, _ = GoldenSection(lambda x: (x - 2.0) ** 2 + math.sin(x), 0.0, 4.0).solve()
    x_br, _ = BrentMinimize(lambda x: (x - 2.0) ** 2 + math.sin(x), 0.0, 4.0).solve()
    print(f"1D min: GoldenSection={x_gs:.8f}, BrentMinimize={x_br:.8f}")
    rosen = lambda v: (1.0 - v[0]) ** 2 + 100.0 * (v[1] - v[0] ** 2) ** 2
    x_sd, _ = SteepestDescent(rosen, [-1.2, 1.0], tol=1e-6, max_iter=5000).solve()
    x_bf, _ = BFGS(rosen, [-1.2, 1.0], tol=1e-8).solve()
    x_nw, _ = NewtonOptimize(rosen, [-1.2, 1.0], tol=1e-10).solve()
    print("Rosenbrock BFGS:", x_bf, "| NewtonOptimize:", x_nw, "| SteepestDescent:", x_sd)


def demo_v04_optimization():
    from numethods import (
        NonlinearCG,
        LBFGS,
        TrustRegion,
        NelderMead,
        soft_threshold,
        ProximalGradient,
        ADMM,
        DifferentialEvolution,
        ProjectedNewton,
        SimplexLP,
        InteriorPointLP,
        QuadraticProgram,
        AugmentedLagrangian,
        SQP,
    )

    print("\n=== Advanced Unconstrained & Nonsmooth Optimization (v0.4.0) ===")
    rosen = lambda v: (1.0 - v[0]) ** 2 + 100.0 * (v[1] - v[0] ** 2) ** 2
    rgrad = lambda v: [
        -2.0 * (1.0 - v[0]) - 400.0 * v[0] * (v[1] - v[0] ** 2),
        200.0 * (v[1] - v[0] ** 2),
    ]
    rhess = lambda v: [
        [2.0 - 400.0 * v[1] + 1200.0 * v[0] ** 2, -400.0 * v[0]],
        [-400.0 * v[0], 200.0],
    ]
    x_cg, _ = NonlinearCG(rosen, [-1.2, 1.0], grad=rgrad, tol=1e-7).solve()
    x_lb, _ = LBFGS(rosen, [-1.2, 1.0], grad=rgrad, tol=1e-8).solve()
    x_tr, _ = TrustRegion(rosen, [-1.2, 1.0], grad=rgrad, hess=rhess, subproblem="steihaug").solve()
    x_nm, _ = NelderMead(rosen, [-1.2, 1.0], tol=1e-7).solve()
    print("Rosenbrock: NonlinearCG=", x_cg, "| LBFGS=", x_lb, "| TrustRegion=", x_tr, "| NelderMead=", x_nm)

    # Sparse LASSO recovery: FISTA vs ADMM
    A = Matrix([[1.0, 0.2, 0.0, -0.1], [0.0, 1.1, 0.1, 0.2], [0.3, 0.0, 1.2, -0.2], [-0.2, 0.1, 0.0, 1.0]])
    b = A @ Vector([2.0, 0.0, -1.5, 0.0])
    lam = 0.25
    f_ls = lambda v: 0.5 * sum(r * r for r in (A @ Vector(v) - b).data)
    g_ls = lambda v: (A.T @ (A @ Vector(v) - b)).data
    x_fista, _ = ProximalGradient(f_ls, g_ls, lambda v, t: soft_threshold(v, lam * t), [0.0] * 4, accelerated=True).solve()
    x_admm, _ = ADMM(A, b, l1_reg=lam, rho=1.5).solve()
    print("LASSO: FISTA=", x_fista, "| ADMM=", x_admm)

    # Multimodal 2D Rastrigin global optimization
    rastrigin = lambda v: 20.0 + sum(x * x - 10.0 * math.cos(2.0 * math.pi * x) for x in v)
    x_de, f_de = DifferentialEvolution(rastrigin, [(-5.12, 5.12), (-5.12, 5.12)], pop_size=30, max_iter=300, seed=7).solve()
    print(f"Rastrigin DE: x={x_de}, f={f_de:.3e}")

    print("\n=== Constrained Optimization: Box, LP, QP, ALM, SQP (v0.4.0) ===")
    x_box, f_box = ProjectedNewton(rosen, [-0.5, 0.5], [(-1.5, 0.8), (-0.5, 0.8)], grad=rgrad).solve()
    print(f"Box Rosenbrock (ProjectedNewton): x={x_box}, f={f_box:.6f}")

    # Linear Program: SimplexLP vs InteriorPointLP
    c_lp = [-3.0, -2.0]
    A_ub = [[1.0, 1.0], [2.0, 1.0]]
    b_ub = [4.0, 5.0]
    x_s, f_s = SimplexLP(c_lp, A_ub=A_ub, b_ub=b_ub).solve()
    x_ip, f_ip = InteriorPointLP(c_lp, A_ub=A_ub, b_ub=b_ub).solve()
    print(f"LP: Simplex={x_s} (f={f_s:.6f}) | InteriorPoint={x_ip} (f={f_ip:.6f})")

    # Quadratic Program (Nocedal & Wright Example 16.4)
    qp = QuadraticProgram(
        [[2.0, 0.0], [0.0, 2.0]], [-2.0, -5.0],
        A_ub=[[-1.0, 2.0], [1.0, 2.0], [1.0, -2.0], [-1.0, 0.0], [0.0, -1.0]],
        b_ub=[2.0, 6.0, 2.0, 0.0, 0.0],
    )
    x_qp, f_qp = qp.solve()
    print(f"Active-Set QP (NW Ex 16.4): x={x_qp}, f={f_qp:.6f}")

    # Disk-constrained Rosenbrock: ALM vs SQP
    c_disk = [lambda v: 1.0 - v[0] ** 2 - v[1] ** 2]
    x_alm, f_alm = AugmentedLagrangian(rosen, [0.0, 0.0], ineq_constraints=c_disk, grad=rgrad, tol=1e-7).solve()
    x_sqp, f_sqp = SQP(rosen, [0.5, 0.5], ineq_constraints=c_disk, grad=rgrad, tol=1e-7).solve()
    print(f"Disk Rosenbrock: ALM={x_alm} (f={f_alm:.6f}) | SQP={x_sqp} (f={f_sqp:.6f})")


if __name__ == "__main__":
    demo_qr()
    demo_eigen()
    demo_linear_solvers()
    demo_roots()
    demo_interpolation()
    demo_quadrature()
    demo_ode()
    demo_differentiation()
    demo_fitting()
    demo_v03_methods()
    demo_v04_optimization()

