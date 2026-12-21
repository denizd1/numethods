import math

import pytest

from numethods import (
    Vector,
    GoldenSection,
    BrentMinimize,
    SteepestDescent,
    BFGS,
    NewtonOptimize,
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
    with pytest.raises(ConvergenceError):
        SteepestDescent(rosenbrock, [-1.2, 1.0], max_iter=2, tol=1e-12).solve()
