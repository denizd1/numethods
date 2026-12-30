import math

import pytest

from numethods import (
    Matrix,
    Vector,
    strong_wolfe_line_search,
    GoldenSection,
    BrentMinimize,
    SteepestDescent,
    NonlinearCG,
    BFGS,
    LBFGS,
    DFP,
    SR1,
    TrustRegion,
    NewtonOptimize,
    NelderMead,
    Powell,
    soft_threshold,
    ProximalGradient,
    ADMM,
    SimulatedAnnealing,
    DifferentialEvolution,
)
from numethods.exceptions import ConvergenceError


def test_1d_minimization_golden_and_brent():
    # f(x) = (x - 1.3)^2 + cos(x) on [0, 3]
    f = lambda x: (x - 1.3) ** 2 + math.cos(x)
    gs = GoldenSection(f, 0.0, 3.0, tol=1e-10)
    br = BrentMinimize(f, 0.0, 3.0, tol=1e-10)
    x_gs, f_gs = gs.solve()
    x_br, f_br = br.solve()
    assert x_gs == pytest.approx(x_br, abs=1e-6)
    assert f_gs == pytest.approx(f_br, abs=1e-10)
    # Stationarity: f'(x*) = 2(x* - 1.3) - sin(x*) == 0
    assert abs(2 * (x_br - 1.3) - math.sin(x_br)) < 1e-6
    assert len(br.trace(print_output=False)) < len(gs.trace(print_output=False))


def rosenbrock(v):
    return (1.0 - v[0]) ** 2 + 100.0 * (v[1] - v[0] ** 2) ** 2


def rosenbrock_grad(v):
    x, y = v[0], v[1]
    return [-2.0 * (1.0 - x) - 400.0 * x * (y - x * x), 200.0 * (y - x * x)]


def rosenbrock_hess(v):
    x, y = v[0], v[1]
    return [
        [2.0 - 400.0 * y + 1200.0 * x * x, -400.0 * x],
        [-400.0 * x, 200.0],
    ]


def test_strong_wolfe_line_search_conditions():
    x0 = [-1.2, 1.0]
    fx0 = rosenbrock(x0)
    g0 = rosenbrock_grad(x0)
    p = [-gi for gi in g0]
    c1, c2 = 1e-4, 0.5
    alpha, x_new, f_new, g_new = strong_wolfe_line_search(
        rosenbrock, rosenbrock_grad, x0, fx0, g0, p, c1=c1, c2=c2
    )
    dphi0 = sum(gi * pi for gi, pi in zip(g0, p))
    dphi1 = sum(gi * pi for gi, pi in zip(g_new.data, p))
    assert alpha > 0.0
    assert f_new <= fx0 + c1 * alpha * dphi0 + 1e-12
    assert abs(dphi1) <= c2 * abs(dphi0) + 1e-10
    # Curvature guarantees s^T y > 0
    s = [xn - xo for xn, xo in zip(x_new.data, x0)]
    y = [gn - go for gn, go in zip(g_new.data, g0)]
    assert sum(si * yi for si, yi in zip(s, y)) > 0.0


@pytest.mark.parametrize("use_grad", [False, True])
def test_bfgs_and_newton_on_rosenbrock(use_grad):
    g = rosenbrock_grad if use_grad else None
    h = rosenbrock_hess if use_grad else None

    bf = BFGS(rosenbrock, [-1.2, 1.0], grad=g, tol=1e-8)
    x_bf, f_bf = bf.solve()
    assert isinstance(x_bf, Vector)
    assert list(x_bf) == pytest.approx([1.0, 1.0], abs=1e-5)
    assert f_bf < 1e-10

    nw = NewtonOptimize(rosenbrock, [-1.2, 1.0], grad=g, hess=h, tol=1e-9)
    x_nw, f_nw = nw.solve()
    assert list(x_nw) == pytest.approx([1.0, 1.0], abs=1e-6)
    assert f_nw < 1e-12
    assert len(nw.trace(print_output=False)) <= len(bf.trace(print_output=False)) + 15


def test_steepest_descent_vs_bfgs_on_ill_conditioned_quadratic():
    # f(x, y) = 0.5 * (x^2 + 50 y^2)
    f = lambda v: 0.5 * (v[0] ** 2 + 50.0 * v[1] ** 2)
    g = lambda v: [v[0], 50.0 * v[1]]
    sd = SteepestDescent(f, [10.0, 1.0], grad=g, tol=1e-8)
    bf = BFGS(f, [10.0, 1.0], grad=g, tol=1e-8)
    x_sd, _ = sd.solve()
    x_bf, _ = bf.solve()
    assert list(x_sd) == pytest.approx([0.0, 0.0], abs=1e-6)
    assert list(x_bf) == pytest.approx([0.0, 0.0], abs=1e-8)
    assert len(bf.history) < len(sd.history)


@pytest.mark.parametrize("beta_method", ["pr+", "fr", "hs"])
def test_nonlinear_cg_variants_on_rosenbrock(beta_method):
    cg = NonlinearCG(rosenbrock, [-1.2, 1.0], grad=rosenbrock_grad, beta_method=beta_method, tol=1e-7)
    x_opt, f_opt = cg.solve()
    assert list(x_opt) == pytest.approx([1.0, 1.0], abs=1e-4)
    assert f_opt < 1e-8
    assert len(cg.trace(print_output=False)) > 0


def test_lbfgs_extended_rosenbrock_and_dfp():
    # 6D extended Rosenbrock for L-BFGS (m=6)
    def ext_rosen(v):
        return sum((1.0 - v[2 * i]) ** 2 + 100.0 * (v[2 * i + 1] - v[2 * i] ** 2) ** 2 for i in range(len(v) // 2))

    def ext_grad(v):
        g = [0.0] * len(v)
        for i in range(len(v) // 2):
            x, y = v[2 * i], v[2 * i + 1]
            g[2 * i] = -2.0 * (1.0 - x) - 400.0 * x * (y - x * x)
            g[2 * i + 1] = 200.0 * (y - x * x)
        return g

    x0 = [-1.2, 1.0, -0.8, 0.9, -1.0, 1.2]
    lb = LBFGS(ext_rosen, x0, grad=ext_grad, m=6, tol=1e-8)
    x_lb, f_lb = lb.solve()
    assert list(x_lb) == pytest.approx([1.0] * 6, abs=1e-5)
    assert f_lb < 1e-10

    dfp = DFP(rosenbrock, [-1.2, 1.0], grad=rosenbrock_grad, tol=1e-8)
    x_dfp, f_dfp = dfp.solve()
    assert list(x_dfp) == pytest.approx([1.0, 1.0], abs=1e-5)
    assert f_dfp < 1e-10


@pytest.mark.parametrize("subproblem", ["steihaug", "dogleg"])
def test_trust_region_subproblems(subproblem):
    tr = TrustRegion(
        rosenbrock, [-1.2, 1.0], grad=rosenbrock_grad, hess=rosenbrock_hess,
        subproblem=subproblem, tol=1e-9, max_iter=200,
    )
    x_tr, f_tr = tr.solve()
    assert list(x_tr) == pytest.approx([1.0, 1.0], abs=1e-6)
    assert f_tr < 1e-12
    assert len(tr.trace(print_output=False)) > 0


def test_trust_region_cauchy_subproblem():
    # First-order Cauchy point converges linearly to high accuracy on convex quadratics
    fq = lambda v: 0.5 * (v[0] ** 2 + 20.0 * v[1] ** 2) - v[0] - 4.0 * v[1]
    gq = lambda v: [v[0] - 1.0, 20.0 * v[1] - 4.0]
    hq = lambda v: [[1.0, 0.0], [0.0, 20.0]]
    tr = TrustRegion(fq, [-5.0, 3.0], grad=gq, hess=hq, subproblem="cauchy", tol=1e-8, max_iter=500)
    x_tr, f_tr = tr.solve()
    assert list(x_tr) == pytest.approx([1.0, 0.2], abs=1e-6)
    assert f_tr == pytest.approx(-0.9, abs=1e-10)
    assert len(tr.trace(print_output=False)) > 0


def test_trust_region_steihaug_and_sr1_on_indefinite_start():
    # Non-convex double well: indefinite Hessian at (0.1, 1.0)
    f = lambda v: (v[0] ** 2 - 1.0) ** 2 + v[1] ** 2
    g = lambda v: [4.0 * v[0] * (v[0] ** 2 - 1.0), 2.0 * v[1]]
    h = lambda v: [[12.0 * v[0] ** 2 - 4.0, 0.0], [0.0, 2.0]]

    tr = TrustRegion(f, [0.1, 1.0], grad=g, hess=h, subproblem="steihaug", tol=1e-10)
    x_tr, f_tr = tr.solve()
    assert abs(x_tr[0]) == pytest.approx(1.0, abs=1e-6)
    assert x_tr[1] == pytest.approx(0.0, abs=1e-6)
    assert f_tr < 1e-12

    sr1 = SR1(rosenbrock, [-1.2, 1.0], grad=rosenbrock_grad, tol=1e-7)
    x_sr1, f_sr1 = sr1.solve()
    assert list(x_sr1) == pytest.approx([1.0, 1.0], abs=1e-4)
    assert f_sr1 < 1e-8
    assert len(sr1.trace(print_output=False)) > 0


def test_nelder_mead_and_powell_derivative_free():
    nm = NelderMead(rosenbrock, [-1.2, 1.0], tol=1e-8, max_iter=2000)
    x_nm, f_nm = nm.solve()
    assert list(x_nm) == pytest.approx([1.0, 1.0], abs=1e-4)
    assert f_nm < 1e-8
    assert "simplex" in nm.trace(print_output=False)[0]

    # Non-smooth L1 bowl: |x - 1| + |y + 2|
    nm_ns = NelderMead(lambda v: abs(v[0] - 1.0) + abs(v[1] + 2.0), [0.0, 0.0], tol=1e-7)
    x_ns, f_ns = nm_ns.solve()
    assert list(x_ns) == pytest.approx([1.0, -2.0], abs=1e-4)
    assert f_ns < 1e-4

    pw = Powell(rosenbrock, [-1.2, 1.0], tol=1e-8)
    x_pw, f_pw = pw.solve()
    assert list(x_pw) == pytest.approx([1.0, 1.0], abs=1e-4)
    assert f_pw < 1e-8
    assert len(pw.trace(print_output=False)) > 0


def test_proximal_gradient_ista_fista_and_admm_lasso():
    # Sparse recovery LASSO: min 0.5 ||Ax - b||_2^2 + lam ||x||_1
    A = Matrix([
        [1.0, 0.2, 0.0, -0.1],
        [0.0, 1.1, 0.1, 0.2],
        [0.3, 0.0, 1.2, -0.2],
        [-0.2, 0.1, 0.0, 1.0],
        [0.5, -0.3, 0.4, 0.1],
    ])
    x_true = Vector([2.0, 0.0, -1.5, 0.0])
    b = A @ x_true
    lam = 0.25

    def f_ls(v):
        r = (A @ Vector(v) - b).data
        return 0.5 * sum(ri * ri for ri in r)

    def g_ls(v):
        r = A @ Vector(v) - b
        return (A.T @ r).data

    g_l1 = lambda v: lam * sum(abs(vi) for vi in v)
    prox = lambda v, t: soft_threshold(v, lam * t)

    ista = ProximalGradient(f_ls, g_ls, prox, [0.0] * 4, accelerated=False, g=g_l1, tol=1e-9)
    fista = ProximalGradient(f_ls, g_ls, prox, [0.0] * 4, accelerated=True, g=g_l1, tol=1e-9)
    x_ista, f_ista = ista.solve()
    x_fista, f_fista = fista.solve()

    assert list(x_fista) == pytest.approx(list(x_ista), abs=1e-6)
    assert f_fista == pytest.approx(f_ista, rel=1e-8)
    assert len(fista.history) < len(ista.history)

    # Verify exact LASSO KKT subdifferential conditions at x_fista
    grad_at_opt = g_ls(x_fista.data)
    for xi, gi in zip(x_fista.data, grad_at_opt):
        if abs(xi) > 1e-6:
            assert gi + lam * math.copysign(1.0, xi) == pytest.approx(0.0, abs=1e-5)
        else:
            assert abs(gi) <= lam + 1e-5

    # ADMM should match FISTA on the same LASSO problem
    admm = ADMM(A, b, l1_reg=lam, rho=1.5, tol_abs=1e-9, tol_rel=1e-7)
    x_admm, f_admm = admm.solve()
    assert list(x_admm) == pytest.approx(list(x_fista), abs=1e-4)
    assert f_admm == pytest.approx(f_fista, rel=1e-5)

    # Non-negative box-constrained ADMM
    admm_nn = ADMM(A, b, l1_reg=lam, rho=1.5, bounds=[(0.0, None)] * 4)
    x_nn, _ = admm_nn.solve()
    assert all(v >= -1e-9 for v in x_nn.data)


def test_global_optimizers_escape_local_minima():
    # 2D Rastrigin: many local minima, unique global min at (0, 0) with f = 0
    def rastrigin(v):
        return 20.0 + sum(x * x - 10.0 * math.cos(2.0 * math.pi * x) for x in v)

    bounds = [(-5.12, 5.12), (-5.12, 5.12)]
    de = DifferentialEvolution(rastrigin, bounds, pop_size=30, max_iter=300, seed=7)
    x_de, f_de = de.solve()
    assert list(x_de) == pytest.approx([0.0, 0.0], abs=1e-3)
    assert f_de < 1e-4
    assert len(de.trace(print_output=False)) > 0

    sa = SimulatedAnnealing(rastrigin, bounds, x0=[3.2, -2.8], temp0=25.0, cooling=0.9985, max_iter=8000, seed=42)
    x_sa, f_sa = sa.solve()
    assert f_sa < 0.05
    assert math.hypot(x_sa[0], x_sa[1]) < 0.05
    assert len(sa.trace(print_output=False)) > 0


def test_newton_optimize_handles_non_convex_indefinite_start():
    # f(x, y) = (x^2 - 1)^2 + y^2 has indefinite Hessian at x0 = (0.1, 1.0)
    f = lambda v: (v[0] ** 2 - 1.0) ** 2 + v[1] ** 2
    nw = NewtonOptimize(f, [0.1, 1.0], tol=1e-10)
    x_min, f_min = nw.solve()
    assert abs(x_min[0]) == pytest.approx(1.0, abs=1e-6)
    assert x_min[1] == pytest.approx(0.0, abs=1e-6)
    assert f_min < 1e-12


def test_optimization_validation_and_convergence_error():
    with pytest.raises(ValueError):
        GoldenSection(lambda x: x * x, 2.0, 1.0)
    with pytest.raises(ValueError):
        BrentMinimize(lambda x: x * x, 0.0, 1.0, tol=-1e-5)
    with pytest.raises(ValueError):
        BFGS(lambda v: v[0] ** 2, [])
    with pytest.raises(ValueError):
        NonlinearCG(rosenbrock, [0.0, 0.0], beta_method="invalid")
    with pytest.raises(ValueError):
        TrustRegion(rosenbrock, [0.0, 0.0], subproblem="unknown")
    with pytest.raises(ConvergenceError):
        SteepestDescent(rosenbrock, [-1.2, 1.0], max_iter=2, tol=1e-12).solve()
