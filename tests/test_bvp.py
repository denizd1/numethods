import math

import pytest

from numethods import LinearBVP, ShootingBVP, FiniteDifferenceBVP
from numethods.exceptions import SingularMatrixError


def test_linear_bvp_dirichlet_order_two():
    # y'' + y = 0, y(0) = 0, y(pi/2) = 1 -> exact y(x) = sin(x)
    errs = []
    for n in (20, 40):
        xs, ys = LinearBVP(
            lambda x: 0.0, lambda x: 1.0, lambda x: 0.0, 0.0, math.pi / 2, 0.0, 1.0, n=n
        ).solve()
        errs.append(max(abs(y - math.sin(x)) for x, y in zip(xs, ys)))
    assert errs[1] < 1e-4
    assert math.log2(errs[0] / errs[1]) == pytest.approx(2.0, abs=0.1)


def test_linear_bvp_neumann_ghost_point_order_two():
    # y'' - y = 0 on [0, 1], y'(0) = 0, y(1) = cosh(1) -> exact y(x) = cosh(x)
    errs = []
    for n in (20, 40):
        xs, ys = LinearBVP(
            lambda x: 0.0,
            lambda x: -1.0,
            lambda x: 0.0,
            0.0,
            1.0,
            0.0,
            math.cosh(1.0),
            n=n,
            bc=("neumann", "dirichlet"),
        ).solve()
        errs.append(max(abs(y - math.cosh(x)) for x, y in zip(xs, ys)))
    assert errs[1] < 1e-4
    assert math.log2(errs[0] / errs[1]) == pytest.approx(2.0, abs=0.1)

    # Right Neumann: y'' = 2, y(0) = 0, y'(1) = 2 -> exact y(x) = x^2 (exact to rounding!)
    xs, ys = LinearBVP(
        lambda x: 0.0,
        lambda x: 0.0,
        lambda x: 2.0,
        0.0,
        1.0,
        0.0,
        2.0,
        n=20,
        bc=("dirichlet", "neumann"),
    ).solve()
    assert max(abs(y - x * x) for x, y in zip(xs, ys)) < 1e-12


def test_linear_bvp_convection_dominated_uses_pivoting():
    # y'' + 20 y' = 0, y(0) = 0, y(1) = 1 -> exact (1 - exp(-20x)) / (1 - exp(-20))
    xs, ys = LinearBVP(lambda x: 20.0, lambda x: 0.0, lambda x: 0.0, 0.0, 1.0, 0.0, 1.0, n=100).solve()
    denom = 1.0 - math.exp(-20.0)
    err = max(abs(y - (1.0 - math.exp(-20.0 * x)) / denom) for x, y in zip(xs, ys))
    assert err < 5e-3


def test_linear_bvp_singular_eigenvalue_raises():
    # y'' + pi^2 y = 0, y(0)=0, y(1)=0 is singular at continuous eigenvalue;
    # pure Neumann y'' = 0, y'(0)=0, y'(1)=0 has constant nullspace -> singular.
    with pytest.raises(SingularMatrixError):
        LinearBVP(
            lambda x: 0.0, lambda x: 0.0, lambda x: 0.0, 0.0, 1.0, 0.0, 0.0, n=10, bc=("neumann", "neumann")
        ).solve()


def test_shooting_and_fd_agree_on_nonlinear_bvp():
    # Nonlinear BVP with closed-form solution:
    # y'' = 2 y^3, y(1) = 1/2, y(2) = 1/3 -> exact y(x) = 1 / (x + 1)
    exact = lambda x: 1.0 / (x + 1.0)
    f = lambda x, y, yp: 2.0 * y**3

    sh_rk4 = ShootingBVP(f, 1.0, 2.0, 0.5, 1.0 / 3.0, s0=-0.5, s1=0.0, h=0.02, solver="rk4")
    xs_s, ys_s = sh_rk4.solve()
    assert max(abs(y - exact(x)) for x, y in zip(xs_s, ys_s)) < 1e-7
    assert sh_rk4.slope == pytest.approx(-0.25, abs=1e-6)
    assert len(sh_rk4.trace(print_output=False)) >= 2

    sh_dp = ShootingBVP(f, 1.0, 2.0, 0.5, 1.0 / 3.0, s0=-0.5, s1=0.0, h=0.05, solver="dopri")
    xs_d, ys_d = sh_dp.solve()
    assert max(abs(y - exact(x)) for x, y in zip(xs_d, ys_d)) < 1e-7

    fd = FiniteDifferenceBVP(f, 1.0, 2.0, 0.5, 1.0 / 3.0, n=50)
    xs_f, ys_f = fd.solve()
    assert max(abs(y - exact(x)) for x, y in zip(xs_f, ys_f)) < 1e-4
    assert len(fd.trace(print_output=False)) >= 1


def test_bvp_validation():
    with pytest.raises(ValueError):
        LinearBVP(lambda x: 0, lambda x: 0, lambda x: 0, 1.0, 0.0, 0, 1)
    with pytest.raises(ValueError):
        LinearBVP(lambda x: 0, lambda x: 0, lambda x: 0, 0.0, 1.0, 0, 1, bc=("robin", "dirichlet"))
    with pytest.raises(ValueError):
        ShootingBVP(lambda x, y, yp: 0, 0.0, 1.0, 0, 1, solver="euler")
    with pytest.raises(ValueError):
        FiniteDifferenceBVP(lambda x, y, yp: 0, 0.0, 1.0, 0, 1, n=10, y_init=[0.0, 1.0])
