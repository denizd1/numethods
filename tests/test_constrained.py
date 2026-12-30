import math

import pytest

from numethods import (
    Matrix,
    Vector,
    ProjectedGradient,
    ProjectedNewton,
    SimplexLP,
    InteriorPointLP,
    QuadraticProgram,
    PenaltyMethod,
    LogBarrier,
    AugmentedLagrangian,
    SQP,
)
from numethods.exceptions import DomainError, NotSymmetricError


# ---------------------------------------------------------------------------
# 1. Bound-Constrained (l <= x <= u)
# ---------------------------------------------------------------------------


def test_projected_gradient_and_projected_newton_on_box_quadratic():
    # min 0.5 * ((x - (-2))^2 + 20 * (y - 3)^2 + 4 * (z - 1)^2)
    # s.t. x in [0.5, 4], y in [-1, 1.5], z in [0, 5]
    # Exact optimum: x = 0.5 (lower active), y = 1.5 (upper active), z = 1.0 (free)
    f = lambda v: 0.5 * ((v[0] + 2.0) ** 2 + 20.0 * (v[1] - 3.0) ** 2 + 4.0 * (v[2] - 1.0) ** 2)
    g = lambda v: [v[0] + 2.0, 20.0 * (v[1] - 3.0), 4.0 * (v[2] - 1.0)]
    h = lambda v: [[1.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 4.0]]
    bounds = [(0.5, 4.0), (-1.0, 1.5), (0.0, 5.0)]

    pg = ProjectedGradient(f, [3.0, 0.0, 4.0], bounds, grad=g, tol=1e-9)
    pn = ProjectedNewton(f, [3.0, 0.0, 4.0], bounds, grad=g, hess=h, tol=1e-10)
    x_pg, f_pg = pg.solve()
    x_pn, f_pn = pn.solve()

    assert list(x_pg) == pytest.approx([0.5, 1.5, 1.0], abs=1e-6)
    assert list(x_pn) == pytest.approx([0.5, 1.5, 1.0], abs=1e-9)
    assert f_pg == pytest.approx(f_pn, rel=1e-10)
    assert len(pn.trace(print_output=False)) <= len(pg.trace(print_output=False))


def test_projected_newton_geophysical_positivity_rosenbrock():
    # Constrain Rosenbrock to x >= 1.2, y >= 0.5 (physical lower bounds)
    f = lambda v: (1.0 - v[0]) ** 2 + 100.0 * (v[1] - v[0] ** 2) ** 2
    g = lambda v: [-2.0 * (1.0 - v[0]) - 400.0 * v[0] * (v[1] - v[0] ** 2), 200.0 * (v[1] - v[0] ** 2)]
    bounds = [(1.2, 5.0), (0.5, 5.0)]

    pn = ProjectedNewton(f, [2.0, 2.0], bounds, grad=g, tol=1e-9)
    x_opt, f_opt = pn.solve()
    # At x = 1.2, y = x^2 = 1.44 minimizes the valley term -> f = (1 - 1.2)^2 = 0.04
    assert list(x_opt) == pytest.approx([1.2, 1.44], abs=1e-6)
    assert f_opt == pytest.approx(0.04, abs=1e-8)


# ---------------------------------------------------------------------------
# 2. Linear Programming (Two-Phase Simplex & Mehrotra Interior-Point)
# ---------------------------------------------------------------------------


def test_simplex_and_interior_point_lp_agree():
    # min -3 x1 - 2 x2  s.t.  x1 + x2 <= 4,  2 x1 + x2 <= 5,  x >= 0
    # Exact vertex: x = (1, 3), obj = -9
    c = [-3.0, -2.0]
    A_ub = [[1.0, 1.0], [2.0, 1.0]]
    b_ub = [4.0, 5.0]

    sp = SimplexLP(c, A_ub=A_ub, b_ub=b_ub)
    ip = InteriorPointLP(c, A_ub=A_ub, b_ub=b_ub, tol=1e-10)
    x_sp, f_sp = sp.solve()
    x_ip, f_ip = ip.solve()

    assert list(x_sp) == pytest.approx([1.0, 3.0], abs=1e-9)
    assert f_sp == pytest.approx(-9.0, abs=1e-9)
    assert list(x_ip) == pytest.approx([1.0, 3.0], abs=1e-7)
    assert f_ip == pytest.approx(-9.0, abs=1e-7)
    assert ip.history[-1]["mu"] < 1e-9
    assert len(sp.trace(print_output=False)) > 0
    assert len(ip.trace(print_output=False)) > 0


def test_simplex_phase_one_equality_and_custom_bounds():
    # min 2 x1 + 3 x2  s.t.  x1 + x2 >= 4  (i.e. -x1 - x2 <= -4),  x1 + 2 x2 = 6,  x >= 0
    # From x1 = 6 - 2 x2: (6 - 2 x2) + x2 >= 4 => x2 <= 2; obj = 12 - x2 minimized at x2 = 2 -> (2, 2), obj = 10
    sp = SimplexLP([2.0, 3.0], A_ub=[[-1.0, -1.0]], b_ub=[-4.0], A_eq=[[1.0, 2.0]], b_eq=[6.0])
    x_sp, f_sp = sp.solve()
    assert list(x_sp) == pytest.approx([2.0, 2.0], abs=1e-9)
    assert f_sp == pytest.approx(10.0, abs=1e-9)

    # Interior-point on pure equality standard form: min x1 + 2 x2 + 3 x3 s.t. x1 + x2 + x3 = 1, x >= 0
    ip = InteriorPointLP([1.0, 2.0, 3.0], A_eq=[[1.0, 1.0, 1.0]], b_eq=[1.0], tol=1e-10)
    x_ip, f_ip = ip.solve()
    assert list(x_ip) == pytest.approx([1.0, 0.0, 0.0], abs=1e-7)
    assert f_ip == pytest.approx(1.0, abs=1e-7)

    # Negative lower bound: min x1 - x2 s.t. x1 + x2 <= 2, x1 in [-3, 3], x2 in [0, 4]
    # Min at x1 = -3, x2 = 4 => x1 + x2 = 1 <= 2, obj = -7
    sp_b = SimplexLP([1.0, -1.0], A_ub=[[1.0, 1.0]], b_ub=[2.0], bounds=[(-3.0, 3.0), (0.0, 4.0)])
    x_b, f_b = sp_b.solve()
    assert list(x_b) == pytest.approx([-3.0, 4.0], abs=1e-9)
    assert f_b == pytest.approx(-7.0, abs=1e-9)


def test_simplex_infeasible_and_unbounded():
    # Infeasible: x <= 1 and x >= 3
    with pytest.raises(DomainError):
        SimplexLP([1.0], A_ub=[[1.0], [-1.0]], b_ub=[1.0, -3.0]).solve()

    # Unbounded: min -x1 - x2 s.t. x1 - x2 <= 1, x >= 0
    with pytest.raises(DomainError):
        SimplexLP([-1.0, -1.0], A_ub=[[1.0, -1.0]], b_ub=[1.0]).solve()


# ---------------------------------------------------------------------------
# 3. Quadratic Programming (Equality KKT & Primal Active-Set QP)
# ---------------------------------------------------------------------------


def test_qp_equality_kkt():
    # min 0.5 (x^2 + 2 y^2 + z^2) - 2 x - y  s.t.  x + y + z = 1
    Q = Matrix([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]])
    c = [-2.0, -1.0, 0.0]
    A_eq = [[1.0, 1.0, 1.0]]
    b_eq = [1.0]

    qp = QuadraticProgram(Q, c, A_eq=A_eq, b_eq=b_eq)
    x, fval = qp.solve()
    lam = qp.multipliers_eq[0]
    # KKT stationarity: Q x + c + A^T lam = 0
    grad = (Q @ x + Vector(c)).data
    for gi in grad:
        assert gi + lam == pytest.approx(0.0, abs=1e-11)
    assert sum(x.data) == pytest.approx(1.0, abs=1e-12)
    # Analytical: x = 2 - lam, y = (1 - lam)/2, z = -lam => 2.5 - 2.5 lam = 1 => lam = 0.6
    assert list(x) == pytest.approx([1.4, 0.2, -0.6], abs=1e-10)
    assert fval == pytest.approx(0.5 * (1.4**2 + 2 * 0.2**2 + 0.6**2) - 2 * 1.4 - 0.2, abs=1e-12)


def test_qp_active_set_nocedal_wright_example_16_4():
    # Nocedal & Wright Example 16.4:
    # min (x1 - 1)^2 + (x2 - 2.5)^2  <=>  min 0.5 x^T (2I) x + [-2, -5]^T x + 7.25
    # s.t. x1 - 2 x2 >= -2  => -x1 + 2 x2 <= 2
    #     -x1 - 2 x2 >= -6  =>  x1 + 2 x2 <= 6
    #     -x1 + 2 x2 >= -2  =>  x1 - 2 x2 <= 2
    #      x1 >= 0, x2 >= 0 => -x1 <= 0, -x2 <= 0
    # Exact optimum: x* = (1.4, 1.7), constraint 0 active with lambda = 0.8
    Q = [[2.0, 0.0], [0.0, 2.0]]
    c = [-2.0, -5.0]
    A_ub = [
        [-1.0, 2.0],
        [1.0, 2.0],
        [1.0, -2.0],
        [-1.0, 0.0],
        [0.0, -1.0],
    ]
    b_ub = [2.0, 6.0, 2.0, 0.0, 0.0]

    # Without initial x0 (automatic Phase-I feasibility)
    qp = QuadraticProgram(Q, c, A_ub=A_ub, b_ub=b_ub)
    x, _ = qp.solve()
    assert list(x) == pytest.approx([1.4, 1.7], abs=1e-9)
    assert qp.multipliers_ub[0] == pytest.approx(0.8, abs=1e-8)
    assert all(m >= -1e-10 for m in qp.multipliers_ub.data)
    assert len(qp.trace(print_output=False)) > 0

    with pytest.raises(NotSymmetricError):
        QuadraticProgram([[1.0, 2.0], [0.0, 1.0]], [0.0, 0.0])


# ---------------------------------------------------------------------------
# 4. General Nonlinear Constrained (Penalty, Log-Barrier, ALM, SQP)
# ---------------------------------------------------------------------------


def test_penalty_alm_and_sqp_on_circle_equality():
    # min (x - 2)^2 + (y - 2)^2  s.t.  x^2 + y^2 - 1 = 0
    # Exact optimum: x* = y* = sqrt(2)/2, f* = (2 - sqrt(2)/2)^2 * 2 = 9 - 4*sqrt(2)
    # KKT: 2(x - 2) - 2*lam*x = 0 => lam = 1 - 2/x* = 1 - 2*sqrt(2)
    f = lambda v: (v[0] - 2.0) ** 2 + (v[1] - 2.0) ** 2
    g = lambda v: [2.0 * (v[0] - 2.0), 2.0 * (v[1] - 2.0)]
    eq = [lambda v: v[0] ** 2 + v[1] ** 2 - 1.0]
    s2 = math.sqrt(2.0) / 2.0
    exact_x = [s2, s2]
    exact_lam = 1.0 - 2.0 * math.sqrt(2.0)

    pm = PenaltyMethod(f, [2.0, 1.0], eq_constraints=eq, tol=1e-5)
    x_pm, _ = pm.solve()
    assert list(x_pm) == pytest.approx(exact_x, abs=1e-3)
    assert len(pm.trace(print_output=False)) > 1

    alm = AugmentedLagrangian(f, [2.0, 1.0], eq_constraints=eq, grad=g, tol=1e-8)
    x_alm, _ = alm.solve()
    assert list(x_alm) == pytest.approx(exact_x, abs=1e-6)
    assert alm.multipliers_eq[0] == pytest.approx(exact_lam, abs=1e-5)
    assert len(alm.trace(print_output=False)) > 0

    sqp = SQP(f, [2.0, 1.0], eq_constraints=eq, grad=g, tol=1e-9)
    x_sqp, _ = sqp.solve()
    assert list(x_sqp) == pytest.approx(exact_x, abs=1e-7)
    assert sqp.multipliers_eq[0] == pytest.approx(exact_lam, abs=1e-6)
    assert len(sqp.trace(print_output=False)) < 15


def test_log_barrier_alm_and_sqp_on_disk_constrained_rosenbrock():
    # min (1 - x)^2 + 100*(y - x^2)^2  s.t.  1.5 - x^2 - y^2 >= 0
    # Unconstrained min (1, 1) has x^2 + y^2 = 2 > 1.5, so the disk boundary is active.
    f = lambda v: (1.0 - v[0]) ** 2 + 100.0 * (v[1] - v[0] ** 2) ** 2
    g = lambda v: [-2.0 * (1.0 - v[0]) - 400.0 * v[0] * (v[1] - v[0] ** 2), 200.0 * (v[1] - v[0] ** 2)]
    ineq = [lambda v: 1.5 - v[0] ** 2 - v[1] ** 2]

    lb = LogBarrier(f, [0.5, 0.2], ineq_constraints=ineq, grad=g, tol=1e-7)
    x_lb, f_lb = lb.solve()

    alm = AugmentedLagrangian(f, [0.5, 0.2], ineq_constraints=ineq, grad=g, tol=1e-8)
    x_alm, f_alm = alm.solve()

    sqp = SQP(f, [0.5, 0.2], ineq_constraints=ineq, grad=g, tol=1e-8)
    x_sqp, f_sqp = sqp.solve()

    # All three methods agree on the exact boundary optimum
    assert x_sqp[0] ** 2 + x_sqp[1] ** 2 == pytest.approx(1.5, abs=1e-6)
    assert list(x_alm) == pytest.approx(list(x_sqp), abs=1e-4)
    assert list(x_lb) == pytest.approx(list(x_sqp), abs=1e-3)
    assert f_alm == pytest.approx(f_sqp, abs=1e-6)
    assert f_lb == pytest.approx(f_sqp, abs=1e-5)
    assert sqp.multipliers_ineq[0] > 0.0
    assert alm.multipliers_ineq[0] == pytest.approx(sqp.multipliers_ineq[0], rel=1e-3)
    assert lb.multipliers_ineq[0] == pytest.approx(sqp.multipliers_ineq[0], rel=2e-2)

    # LogBarrier must reject non-interior starting point
    with pytest.raises(DomainError):
        LogBarrier(f, [2.0, 2.0], ineq_constraints=ineq)


def test_sqp_and_alm_mixed_equality_and_inequality():
    # Classic nonlinear benchmark:
    # min (x1 - 2)^2 + (x2 - 1)^2
    # s.t. x1 - 2*x2 + 1 = 0
    #      1 - 0.25*x1^2 - x2^2 >= 0
    # Substitute x1 = 2*x2 - 1 into ellipse boundary:
    # 1 - (x2 - 0.5)^2 - x2^2 = 0 => 2*x2^2 - x2 - 0.75 = 0 => x2 = (1 + sqrt(7))/4
    f = lambda v: (v[0] - 2.0) ** 2 + (v[1] - 1.0) ** 2
    g = lambda v: [2.0 * (v[0] - 2.0), 2.0 * (v[1] - 1.0)]
    eq = [lambda v: v[0] - 2.0 * v[1] + 1.0]
    ineq = [lambda v: 1.0 - 0.25 * v[0] ** 2 - v[1] ** 2]

    x2_exact = (1.0 + math.sqrt(7.0)) / 4.0
    x1_exact = 2.0 * x2_exact - 1.0

    sqp = SQP(f, [1.5, 1.0], eq_constraints=eq, ineq_constraints=ineq, grad=g, tol=1e-9)
    x_sqp, _ = sqp.solve()
    assert list(x_sqp) == pytest.approx([x1_exact, x2_exact], abs=1e-6)

    alm = AugmentedLagrangian(f, [1.5, 1.0], eq_constraints=eq, ineq_constraints=ineq, grad=g, tol=1e-8)
    x_alm, _ = alm.solve()
    assert list(x_alm) == pytest.approx([x1_exact, x2_exact], abs=1e-5)


def test_all_four_nlp_solvers_agree_on_unit_disk_rosenbrock():
    # min (1 - x)^2 + 100*(y - x^2)^2 s.t. 1 - x^2 - y^2 >= 0
    f = lambda v: (1.0 - v[0]) ** 2 + 100.0 * (v[1] - v[0] ** 2) ** 2
    g = lambda v: [-2.0 * (1.0 - v[0]) - 400.0 * v[0] * (v[1] - v[0] ** 2), 200.0 * (v[1] - v[0] ** 2)]
    c_disk = [lambda v: 1.0 - v[0] ** 2 - v[1] ** 2]

    x_pen, _ = PenaltyMethod(f, [0.0, 0.0], ineq_constraints=c_disk, grad=g, tol=1e-5).solve()
    x_bar, _ = LogBarrier(f, [0.0, 0.0], ineq_constraints=c_disk, grad=g, tol=1e-6).solve()
    x_alm, _ = AugmentedLagrangian(f, [0.0, 0.0], ineq_constraints=c_disk, grad=g, tol=1e-7).solve()
    x_sqp, _ = SQP(f, [0.5, 0.5], ineq_constraints=c_disk, grad=g, tol=1e-7).solve()

    assert x_sqp[0] ** 2 + x_sqp[1] ** 2 == pytest.approx(1.0, abs=1e-6)
    for xv in (x_pen, x_bar, x_alm):
        assert list(xv) == pytest.approx(list(x_sqp), abs=1e-3)

