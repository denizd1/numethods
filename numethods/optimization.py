"""Unconstrained, derivative-free, proximal, and global numerical optimization.

Implements:
- Line search: :func:`strong_wolfe_line_search` (Nocedal & Wright Alg. 3.5/3.6)
- 1D derivative-free minimization: :class:`GoldenSection`, :class:`BrentMinimize`
- Line-search unconstrained minimization: :class:`SteepestDescent`,
  :class:`NonlinearCG` (FR / PR+ / HS), :class:`BFGS`, :class:`LBFGS`,
  :class:`DFP`, :class:`NewtonOptimize`
- Trust-region optimization: :class:`TrustRegion` (Cauchy, Dogleg, Steihaug-CG),
  :class:`SR1`
- Derivative-free multidimensional optimization: :class:`NelderMead`,
  :class:`Powell`
- Nonsmooth / regularized convex optimization: :func:`soft_threshold`,
  :class:`ProximalGradient` (ISTA / FISTA), :class:`ADMM`
- Global optimization: :class:`SimulatedAnnealing`,
  :class:`DifferentialEvolution`
"""

from __future__ import annotations
import math
import random
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from .exceptions import ConvergenceError, DomainError, NotPositiveDefiniteError
from .linalg import Matrix, Vector
from .solvers import Cholesky
from .utils import EPS

_PHI = 0.5 * (math.sqrt(5.0) - 1.0)  # ~0.61803398875
_RESPHI = 1.0 - _PHI                 # ~0.38196601125


# ---------------------------------------------------------------------------
# 1D Minimization
# ---------------------------------------------------------------------------


class GoldenSection:
    """Golden-section search for minimizing a unimodal 1D function on [a, b].

    Reduces the bracket width by a factor of ~0.618 per iteration using only
    one new function evaluation per step.
    """

    def __init__(
        self,
        f: Callable[[float], float],
        a: float,
        b: float,
        tol: float = 1e-10,
        max_iter: int = 500,
    ):
        if a >= b:
            raise ValueError("Require a < b")
        if tol <= 0:
            raise ValueError("tol must be positive")
        if max_iter < 1:
            raise ValueError("max_iter must be at least 1")
        self.f = f
        self.a, self.b = float(a), float(b)
        self.tol = tol
        self.max_iter = max_iter
        self.history: List[Dict[str, Any]] = []

    def solve(self) -> Tuple[float, float]:
        a, b, f = self.a, self.b, self.f
        c = b - _PHI * (b - a)
        d = a + _PHI * (b - a)
        fc, fd = f(c), f(d)
        if not (math.isfinite(fc) and math.isfinite(fd)):
            raise DomainError("f returned a non-finite value")
        self.history.clear()

        for k in range(self.max_iter):
            xm = 0.5 * (a + b)
            fm = fc if fc < fd else fd
            self.history.append({"iter": k, "a": a, "b": b, "x": xm, "f(x)": fm, "interval": b - a})
            if (b - a) <= self.tol * (1.0 + abs(xm)):
                x_best = 0.5 * (a + b)
                return x_best, f(x_best)
            if fc < fd:
                b, d, fd = d, c, fc
                c = b - _PHI * (b - a)
                fc = f(c)
            else:
                a, c, fc = c, d, fd
                d = a + _PHI * (b - a)
                fd = f(d)
            if not (math.isfinite(fc) and math.isfinite(fd)):
                raise DomainError("f returned a non-finite value")

        raise ConvergenceError("GoldenSection did not converge within max_iter")

    def trace(self, print_output: bool = True):
        if print_output:
            if not self.history:
                print("No iterations recorded. Run .solve() first.")
                return self.history
            print("Golden Section Search Trace")
            print(f"{'iter':>6} | {'x':>14} | {'f(x)':>14} | {'interval':>12}")
            print("-" * 55)
            for row in self.history:
                print(
                    f"{row['iter']:6d} | {row['x']:14.8f} | {row['f(x)']:14.6e} | {row['interval']:12.4e}"
                )
        return self.history


class BrentMinimize:
    """Brent's derivative-free 1D minimization on [a, b] (Brent, 1973, Ch. 5).

    Combines successive parabolic interpolation with golden-section fallback
    for superlinear convergence on smooth functions and guaranteed convergence
    on general unimodal functions.
    """

    def __init__(
        self,
        f: Callable[[float], float],
        a: float,
        b: float,
        tol: float = 1e-10,
        max_iter: int = 500,
    ):
        if a >= b:
            raise ValueError("Require a < b")
        if tol <= 0:
            raise ValueError("tol must be positive")
        if max_iter < 1:
            raise ValueError("max_iter must be at least 1")
        self.f = f
        self.a, self.b = float(a), float(b)
        self.tol = tol
        self.max_iter = max_iter
        self.history: List[Dict[str, Any]] = []

    def solve(self) -> Tuple[float, float]:
        a, b, f = self.a, self.b, self.f
        x = w = v = a + _RESPHI * (b - a)
        fx = fw = fv = f(x)
        if not math.isfinite(fx):
            raise DomainError("f returned a non-finite value")
        d = 0.0
        e = 0.0
        sqrt_eps = math.sqrt(EPS)
        self.history.clear()

        for k in range(self.max_iter):
            xm = 0.5 * (a + b)
            tol1 = sqrt_eps * abs(x) + self.tol / 3.0
            tol2 = 2.0 * tol1
            self.history.append({"iter": k, "x": x, "f(x)": fx, "interval": b - a})
            if abs(x - xm) <= tol2 - 0.5 * (b - a):
                return x, fx

            use_golden = True
            if abs(e) > tol1:
                r = (x - w) * (fx - fv)
                q = (x - v) * (fx - fw)
                p = (x - v) * q - (x - w) * r
                q = 2.0 * (q - r)
                if q > 0.0:
                    p = -p
                q = abs(q)
                etemp = e
                e = d
                if (
                    abs(p) < abs(0.5 * q * etemp)
                    and p > q * (a - x)
                    and p < q * (b - x)
                ):
                    d = p / q
                    u = x + d
                    if (u - a) < tol2 or (b - u) < tol2:
                        d = tol1 if xm - x >= 0.0 else -tol1
                    use_golden = False

            if use_golden:
                e = (b - x) if x < xm else (a - x)
                d = _RESPHI * e

            u = (x + d) if abs(d) >= tol1 else (x + (tol1 if d > 0.0 else -tol1))
            fu = f(u)
            if not math.isfinite(fu):
                raise DomainError("f returned a non-finite value")

            if fu <= fx:
                if u < x:
                    b = x
                else:
                    a = x
                v, fv = w, fw
                w, fw = x, fx
                x, fx = u, fu
            else:
                if u < x:
                    a = u
                else:
                    b = u
                if fu <= fw or w == x:
                    v, fv = w, fw
                    w, fw = u, fu
                elif fu <= fv or v == x or v == w:
                    v, fv = u, fu

        raise ConvergenceError("BrentMinimize did not converge within max_iter")

    def trace(self, print_output: bool = True):
        if print_output:
            if not self.history:
                print("No iterations recorded. Run .solve() first.")
                return self.history
            print("Brent 1D Minimization Trace")
            print(f"{'iter':>6} | {'x':>14} | {'f(x)':>14} | {'interval':>12}")
            print("-" * 55)
            for row in self.history:
                print(
                    f"{row['iter']:6d} | {row['x']:14.8f} | {row['f(x)']:14.6e} | {row['interval']:12.4e}"
                )
        return self.history


# ---------------------------------------------------------------------------
# Multidimensional Gradient / Hessian & Line Search Helpers
# ---------------------------------------------------------------------------


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(ai * bi for ai, bi in zip(a, b))


def _norm2(a: Sequence[float]) -> float:
    return math.sqrt(sum(ai * ai for ai in a))


def _matvec(M: List[List[float]], v: Sequence[float]) -> List[float]:
    return [sum(M[i][j] * v[j] for j in range(len(v))) for i in range(len(M))]


def _fd_grad(f: Callable, x: List[float]) -> List[float]:
    """Central finite-difference gradient of scalar f: R^n -> R."""
    n = len(x)
    g = [0.0] * n
    step_scale = EPS ** (1.0 / 3.0)
    for j in range(n):
        h = step_scale * max(1.0, abs(x[j]))
        h = (x[j] + h) - x[j]
        xp = x[:]
        xm = x[:]
        xp[j] += h
        xm[j] -= h
        g[j] = (f(xp) - f(xm)) / (2.0 * h)
    return g


def _fd_hessian(f: Callable, grad: Optional[Callable], x: List[float]) -> Matrix:
    """Symmetric finite-difference Hessian (via central diffs on grad or f)."""
    n = len(x)
    H = [[0.0] * n for _ in range(n)]
    if grad is not None:
        step_scale = EPS ** (1.0 / 3.0)
        for j in range(n):
            h = step_scale * max(1.0, abs(x[j]))
            h = (x[j] + h) - x[j]
            xp = x[:]
            xm = x[:]
            xp[j] += h
            xm[j] -= h
            gp = [float(v) for v in grad(xp)]
            gm = [float(v) for v in grad(xm)]
            for i in range(n):
                H[i][j] = (gp[i] - gm[i]) / (2.0 * h)
    else:
        fx = f(x)
        step_scale = EPS ** 0.25
        hs = []
        for j in range(n):
            h = step_scale * max(1.0, abs(x[j]))
            hs.append((x[j] + h) - x[j])
        for i in range(n):
            hi = hs[i]
            xp = x[:]
            xm = x[:]
            xp[i] += hi
            xm[i] -= hi
            H[i][i] = (f(xp) - 2.0 * fx + f(xm)) / (hi * hi)
            for j in range(i + 1, n):
                hj = hs[j]
                xpp = x[:]
                xpp[i] += hi
                xpp[j] += hj
                xpm = x[:]
                xpm[i] += hi
                xpm[j] -= hj
                xmp = x[:]
                xmp[i] -= hi
                xmp[j] += hj
                xmm = x[:]
                xmm[i] -= hi
                xmm[j] -= hj
                val = (f(xpp) - f(xpm) - f(xmp) + f(xmm)) / (4.0 * hi * hj)
                H[i][j] = H[j][i] = val
    # Enforce exact symmetry
    for i in range(n):
        for j in range(i + 1, n):
            avg = 0.5 * (H[i][j] + H[j][i])
            H[i][j] = H[j][i] = avg
    return Matrix(H)


def _armijo_line_search(
    f: Callable,
    x: List[float],
    fx: float,
    g: List[float],
    p: List[float],
    c1: float = 1e-4,
    alpha0: float = 1.0,
    max_backtracks: int = 40,
) -> Tuple[float, List[float], float]:
    """Backtracking Armijo line search along a descent direction p (g.p < 0)."""
    slope = _dot(g, p)
    alpha = alpha0
    for _ in range(max_backtracks):
        x_new = [xi + alpha * pi for xi, pi in zip(x, p)]
        try:
            f_new = float(f(x_new))
        except (ArithmeticError, ValueError, DomainError):
            alpha *= 0.5
            continue
        if math.isfinite(f_new) and f_new <= fx + c1 * alpha * slope:
            return alpha, x_new, f_new
        alpha *= 0.5
    x_new = [xi + alpha * pi for xi, pi in zip(x, p)]
    return alpha, x_new, float(f(x_new))


def _cubic_interp_step(a_lo: float, f_lo: float, g_lo: float, a_hi: float, f_hi: float, g_hi: float) -> float:
    """Safeguarded cubic Hermite minimizer on the interval between a_lo and a_hi."""
    lo, hi = (a_lo, a_hi) if a_lo < a_hi else (a_hi, a_lo)
    span = hi - lo
    if span <= 1e-15:
        return 0.5 * (a_lo + a_hi)
    try:
        d1 = g_lo + g_hi - 3.0 * (f_lo - f_hi) / (a_lo - a_hi)
        disc = d1 * d1 - g_lo * g_hi
        if disc < 0.0:
            return 0.5 * (a_lo + a_hi)
        d2 = math.copysign(math.sqrt(disc), a_hi - a_lo)
        denom = g_hi - g_lo + 2.0 * d2
        if abs(denom) <= 1e-15:
            return 0.5 * (a_lo + a_hi)
        cand = a_hi - (a_hi - a_lo) * (g_hi + d2 - d1) / denom
    except (ArithmeticError, ValueError):
        return 0.5 * (a_lo + a_hi)
    margin = 0.1 * span
    if not math.isfinite(cand) or cand < lo + margin or cand > hi - margin:
        return 0.5 * (a_lo + a_hi)
    return cand


def strong_wolfe_line_search(
    f: Callable[[Sequence[float]], float],
    grad: Optional[Callable[[Sequence[float]], Sequence[float]]],
    x: Sequence[float],
    fx: float,
    g: Sequence[float],
    p: Sequence[float],
    c1: float = 1e-4,
    c2: float = 0.9,
    alpha_init: float = 1.0,
    alpha_max: float = 50.0,
    max_iter: int = 25,
) -> Tuple[float, Vector, float, Vector]:
    """Strong Wolfe line search (Nocedal & Wright, Algorithms 3.5 and 3.6).

    Finds a step length ``alpha > 0`` satisfying both sufficient decrease
    (Armijo) and strong curvature:

    - ``f(x + alpha * p) <= f(x) + c1 * alpha * (g . p)``
    - ``|grad(x + alpha * p) . p| <= c2 * |g . p|``

    Guarantees ``s^T y > 0`` for quasi-Newton updates (BFGS, L-BFGS, DFP) and
    descent preservation for nonlinear conjugate gradient methods (with ``c2 < 0.5``).

    Returns
    -------
    (alpha, x_new, f_new, g_new) : Tuple[float, Vector, float, Vector]
    """
    if not (0.0 < c1 < c2 < 1.0):
        raise ValueError("Require 0 < c1 < c2 < 1 for Strong Wolfe conditions")
    x_list = [float(v) for v in x]
    g_list = [float(v) for v in g]
    p_list = [float(v) for v in p]
    phi0 = float(fx)
    dphi0 = _dot(g_list, p_list)
    if dphi0 >= 0.0:
        raise ValueError("Search direction p is not a descent direction (g . p >= 0)")

    def eval_pt(alpha: float):
        xt = [xi + alpha * pi for xi, pi in zip(x_list, p_list)]
        try:
            ft = float(f(xt))
            if not math.isfinite(ft):
                return None
            gt = [float(v) for v in (grad(xt) if grad is not None else _fd_grad(f, xt))]
            if any(not math.isfinite(v) for v in gt):
                return None
        except (ArithmeticError, ValueError, DomainError):
            return None
        return xt, ft, gt, _dot(gt, p_list)

    def zoom(a_lo: float, f_lo: float, g_lo: float, x_lo: List[float], gv_lo: List[float],
             a_hi: float, f_hi: float, g_hi: float):
        best = (a_lo, x_lo, f_lo, gv_lo)
        for _ in range(25):
            if abs(a_hi - a_lo) <= EPS * max(1.0, abs(a_lo), abs(a_hi)):
                return best
            aj = _cubic_interp_step(a_lo, f_lo, g_lo, a_hi, f_hi, g_hi)
            ev = eval_pt(aj)
            if ev is None:
                a_hi = aj
                f_hi = math.inf
                continue
            xj, fj, gvj, dphij = ev
            if fj < best[2]:
                best = (aj, xj, fj, gvj)
            if (fj > phi0 + c1 * aj * dphi0) or (fj >= f_lo):
                a_hi, f_hi, g_hi = aj, fj, dphij
            else:
                if abs(dphij) <= -c2 * dphi0:
                    return aj, xj, fj, gvj
                if dphij * (a_hi - a_lo) >= 0.0:
                    a_hi, f_hi, g_hi = a_lo, f_lo, g_lo
                a_lo, f_lo, g_lo, x_lo, gv_lo = aj, fj, dphij, xj, gvj
        return best

    a_prev = 0.0
    f_prev = phi0
    g_prev = dphi0
    x_prev = x_list
    gv_prev = g_list
    alpha = min(max(float(alpha_init), 1e-12), alpha_max)

    for i in range(1, max_iter + 1):
        ev = eval_pt(alpha)
        if ev is None:
            alpha = 0.5 * (a_prev + alpha)
            if alpha <= 1e-15:
                break
            continue
        xi, fi, gvi, dphii = ev
        if (fi > phi0 + c1 * alpha * dphi0) or (i > 1 and fi >= f_prev):
            a_star, x_star, f_star, g_star = zoom(
                a_prev, f_prev, g_prev, x_prev, gv_prev, alpha, fi, dphii
            )
            return a_star, Vector(x_star), f_star, Vector(g_star)
        if abs(dphii) <= -c2 * dphi0:
            return alpha, Vector(xi), fi, Vector(gvi)
        if dphii >= 0.0:
            a_star, x_star, f_star, g_star = zoom(
                alpha, fi, dphii, xi, gvi, a_prev, f_prev, g_prev
            )
            return a_star, Vector(x_star), f_star, Vector(g_star)
        a_prev, f_prev, g_prev, x_prev, gv_prev = alpha, fi, dphii, xi, gvi
        if alpha >= alpha_max:
            return alpha, Vector(xi), fi, Vector(gvi)
        alpha = min(2.0 * alpha, alpha_max)

    # Graceful Armijo fallback when near floating-point floor
    a_fb, x_fb, f_fb = _armijo_line_search(f, x_list, phi0, g_list, p_list, c1=c1, alpha0=min(alpha_init, 1.0))
    g_fb = [float(v) for v in (grad(x_fb) if grad is not None else _fd_grad(f, x_fb))]
    return a_fb, Vector(x_fb), f_fb, Vector(g_fb)


# ---------------------------------------------------------------------------
# Multidimensional Line-Search Optimizers
# ---------------------------------------------------------------------------


class _MultidimOptimizer:
    """Shared base class for unconstrained multidimensional minimizers."""

    name = "Optimizer"

    def __init__(
        self,
        f: Callable[[Sequence[float]], float],
        x0: Sequence[float],
        grad: Optional[Callable[[Sequence[float]], Sequence[float]]] = None,
        tol: float = 1e-8,
        max_iter: int = 1000,
    ):
        init = Vector(x0)
        if len(init) == 0:
            raise ValueError("x0 must not be empty")
        if tol <= 0:
            raise ValueError("tol must be positive")
        if max_iter < 1:
            raise ValueError("max_iter must be at least 1")
        self.f = f
        self.x0 = init
        self.grad = grad
        self.tol = tol
        self.max_iter = max_iter
        self.history: List[Dict[str, Any]] = []

    def _eval_f(self, x: Sequence[float]) -> float:
        val = float(self.f(x))
        if not math.isfinite(val):
            raise DomainError("Objective function returned a non-finite value")
        return val

    def _eval_g(self, x: Sequence[float]) -> List[float]:
        x_list = list(x)
        if self.grad is None:
            g = _fd_grad(self._eval_f, x_list)
        else:
            g = [float(v) for v in self.grad(x_list)]
            if len(g) != len(x_list):
                raise ValueError(f"grad(x) returned {len(g)} entries, expected {len(x_list)}")
        if any(not math.isfinite(v) for v in g):
            raise DomainError("Gradient returned a non-finite value")
        return g

    def trace(self, print_output: bool = True):
        if print_output:
            if not self.history:
                print("No iterations recorded. Run .solve() first.")
                return self.history
            print(f"{self.name} Trace")
            print(f"{'iter':>6} | {'f(x)':>14} | {'||grad||_2':>13} | {'alpha':>10}")
            print("-" * 53)
            for row in self.history:
                print(
                    f"{row['iter']:6d} | {row['f']:14.6e} | {row['grad_norm']:13.6e} | {row['alpha']:10.3e}"
                )
        return self.history


class SteepestDescent(_MultidimOptimizer):
    """Gradient descent with Armijo backtracking line search and BB scaling.

    Useful as a baseline and for illustrating slow zig-zagging on ill-
    conditioned valleys (such as Rosenbrock's function) compared to BFGS and
    Newton's method.
    """

    name = "Steepest Descent"

    def __init__(
        self,
        f: Callable[[Sequence[float]], float],
        x0: Sequence[float],
        grad: Optional[Callable[[Sequence[float]], Sequence[float]]] = None,
        tol: float = 1e-8,
        max_iter: int = 5000,
    ):
        super().__init__(f, x0, grad=grad, tol=tol, max_iter=max_iter)

    def solve(self) -> Tuple[Vector, float]:
        x = self.x0.data[:]
        fx = self._eval_f(x)
        g = self._eval_g(x)
        self.history.clear()
        alpha_guess = 1.0

        for k in range(self.max_iter):
            gnorm = _norm2(g)
            self.history.append({"iter": k, "x": x[:], "f": fx, "grad_norm": gnorm, "alpha": alpha_guess})
            if gnorm <= self.tol * (1.0 + abs(fx)):
                return Vector(x), fx
            p = [-gi for gi in g]
            alpha, x_new, f_new = _armijo_line_search(self._eval_f, x, fx, g, p, alpha0=alpha_guess)
            g_new = self._eval_g(x_new)
            s = [xn - xo for xn, xo in zip(x_new, x)]
            y = [gn - go for gn, go in zip(g_new, g)]
            snorm = _norm2(s)
            xnorm = _norm2(x_new)
            gnorm_new = _norm2(g_new)
            if snorm <= self.tol * (1.0 + xnorm) and gnorm_new <= max(self.tol, 1e-6) * (1.0 + abs(f_new)):
                return Vector(x_new), f_new
            sy = _dot(s, y)
            ss = snorm * snorm
            alpha_guess = min(max(ss / sy, 1e-6), 1e3) if sy > 0.0 else 1.0
            x, fx, g = x_new, f_new, g_new

        raise ConvergenceError("SteepestDescent did not converge within max_iter")


class NonlinearCG(_MultidimOptimizer):
    """Nonlinear Conjugate Gradient method with Strong Wolfe line search.

    Supports three canonical ``beta`` update rules (Nocedal & Wright, Ch. 5):

    - ``"pr+"`` (default): Polak-Ribiere+ with ``max(beta_PR, 0)`` automatic restart.
    - ``"fr"``: Fletcher-Reeves ``(g_{k+1} . g_{k+1}) / (g_k . g_k)``.
    - ``"hs"``: Hestenes-Stiefel ``(g_{k+1} . y_k) / (p_k . y_k)``.

    Uses Strong Wolfe line search (``c2 = 0.1``) and Powell orthogonality
    restarts to maintain global convergence and O(n) memory complexity.
    """

    name = "Nonlinear CG"

    def __init__(
        self,
        f: Callable[[Sequence[float]], float],
        x0: Sequence[float],
        grad: Optional[Callable[[Sequence[float]], Sequence[float]]] = None,
        beta_method: str = "pr+",
        tol: float = 1e-8,
        max_iter: int = 5000,
        c2: float = 0.1,
        restart_every: Optional[int] = None,
    ):
        super().__init__(f, x0, grad=grad, tol=tol, max_iter=max_iter)
        method = beta_method.lower()
        if method not in ("fr", "pr+", "pr", "hs"):
            raise ValueError("beta_method must be one of 'pr+', 'pr', 'fr', 'hs'")
        if not (1e-4 < c2 < 0.5):
            raise ValueError("NonlinearCG requires 1e-4 < c2 < 0.5 for descent guarantee")
        self.beta_method = method
        self.c2 = c2
        self.restart_every = restart_every if restart_every is not None else max(len(self.x0), 20)

    def solve(self) -> Tuple[Vector, float]:
        x = self.x0.data[:]
        fx = self._eval_f(x)
        g = self._eval_g(x)
        p = [-gi for gi in g]
        self.history.clear()
        f_prev = fx

        for k in range(self.max_iter):
            gnorm = _norm2(g)
            if gnorm <= self.tol * (1.0 + abs(fx)):
                self.history.append({"iter": k, "x": x[:], "f": fx, "grad_norm": gnorm, "alpha": 0.0})
                return Vector(x), fx

            gp = _dot(g, p)
            if gp >= 0.0:
                p = [-gi for gi in g]
                gp = -gnorm * gnorm

            if k == 0:
                alpha_init = min(1.0, 1.0 / max(gnorm, 1.0))
            else:
                df = f_prev - fx
                alpha_init = min(max(2.0 * df / (-gp), 1e-4), 10.0) if df > 0.0 else 1.0

            alpha, x_vec, f_new, g_vec = strong_wolfe_line_search(
                self._eval_f, self._eval_g, x, fx, g, p, c1=1e-4, c2=self.c2, alpha_init=alpha_init
            )
            x_new = x_vec.data
            g_new = g_vec.data
            gnorm_new = _norm2(g_new)
            snorm = _norm2([xn - xo for xn, xo in zip(x_new, x)])
            xnorm = _norm2(x_new)
            self.history.append({"iter": k, "x": x_new[:], "f": f_new, "grad_norm": gnorm_new, "alpha": alpha})

            if (
                gnorm_new <= self.tol * (1.0 + abs(f_new))
                or (snorm <= self.tol * (1.0 + xnorm) and gnorm_new <= max(self.tol, 1e-6) * (1.0 + abs(f_new)))
            ):
                return Vector(x_new), f_new

            gg_old = _dot(g, g)
            gg_new = _dot(g_new, g_new)
            y = [gn - go for gn, go in zip(g_new, g)]

            # Periodic or Powell orthogonality restart (Nocedal & Wright eq. 5.52)
            if (k + 1) % self.restart_every == 0 or (gg_new > 0.0 and abs(_dot(g_new, g)) / gg_new >= 0.1):
                beta = 0.0
            elif self.beta_method == "fr":
                beta = gg_new / gg_old if gg_old > 0.0 else 0.0
            elif self.beta_method == "pr+":
                beta = max(0.0, _dot(g_new, y) / gg_old) if gg_old > 0.0 else 0.0
            elif self.beta_method == "pr":
                beta = _dot(g_new, y) / gg_old if gg_old > 0.0 else 0.0
            else:  # "hs"
                py = _dot(p, y)
                beta = max(0.0, _dot(g_new, y) / py) if abs(py) > EPS * _norm2(p) * _norm2(y) else 0.0

            p = [-g_new[i] + beta * p[i] for i in range(len(x))]
            f_prev = fx
            x, fx, g = x_new, f_new, g_new

        raise ConvergenceError("NonlinearCG did not converge within max_iter")


class BFGS(_MultidimOptimizer):
    """BFGS quasi-Newton method with inverse-Hessian updates (Nocedal & Wright).

    Maintains a symmetric positive-definite inverse-Hessian approximation
    ``H_k ≈ (∇²f(x_k))^{-1}``, scaled automatically after the first step, with
    Strong Wolfe line search and curvature safeguarding ``s^T y > 0``.
    Achieves superlinear convergence without forming or factorizing Hessians.
    """

    name = "BFGS"

    def solve(self) -> Tuple[Vector, float]:
        x = self.x0.data[:]
        n = len(x)
        fx = self._eval_f(x)
        g = self._eval_g(x)
        H = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
        self.history.clear()

        for k in range(self.max_iter):
            gnorm = _norm2(g)
            if gnorm <= self.tol * (1.0 + abs(fx)):
                self.history.append({"iter": k, "x": x[:], "f": fx, "grad_norm": gnorm, "alpha": 0.0})
                return Vector(x), fx

            p = [-sum(H[i][j] * g[j] for j in range(n)) for i in range(n)]
            if _dot(g, p) >= 0.0:
                H = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
                p = [-gi for gi in g]

            alpha, x_vec, f_new, g_vec = strong_wolfe_line_search(
                self._eval_f, self._eval_g, x, fx, g, p, c1=1e-4, c2=0.9, alpha_init=1.0
            )
            x_new = x_vec.data
            g_new = g_vec.data
            gnorm_new = _norm2(g_new)
            self.history.append({"iter": k, "x": x_new[:], "f": f_new, "grad_norm": gnorm_new, "alpha": alpha})

            s = [xn - xo for xn, xo in zip(x_new, x)]
            y = [gn - go for gn, go in zip(g_new, g)]
            sy = _dot(s, y)
            snorm = _norm2(s)
            ynorm = _norm2(y)
            xnorm = _norm2(x_new)

            if sy > EPS * snorm * ynorm:
                if k == 0:
                    gamma = sy / (ynorm * ynorm)
                    H = [[gamma if i == j else 0.0 for j in range(n)] for i in range(n)]
                rho = 1.0 / sy
                Hy = _matvec(H, y)
                yHy = _dot(y, Hy)
                factor = rho * (1.0 + rho * yHy)
                for i in range(n):
                    si, Hyi = s[i], Hy[i]
                    row = H[i]
                    for j in range(n):
                        row[j] += factor * si * s[j] - rho * (si * Hy[j] + Hyi * s[j])

            x, fx, g = x_new, f_new, g_new
            if (
                gnorm_new <= self.tol * (1.0 + abs(fx))
                or (snorm <= self.tol * (1.0 + xnorm) and gnorm_new <= max(self.tol, 1e-6) * (1.0 + abs(fx)))
            ):
                return Vector(x), fx

        raise ConvergenceError("BFGS did not converge within max_iter")


class LBFGS(_MultidimOptimizer):
    """Limited-memory BFGS using Nocedal & Wright's two-loop recursion (Alg. 7.4/7.5).

    Stores only the most recent ``m`` curvature pairs ``(s_k, y_k)``, reducing
    memory and per-iteration algebra from ``O(n^2)`` to ``O(m * n)``. Ideal for
    large-scale smooth optimization and geophysical inverse problems.
    """

    name = "L-BFGS"

    def __init__(
        self,
        f: Callable[[Sequence[float]], float],
        x0: Sequence[float],
        grad: Optional[Callable[[Sequence[float]], Sequence[float]]] = None,
        m: int = 10,
        tol: float = 1e-8,
        max_iter: int = 2000,
    ):
        super().__init__(f, x0, grad=grad, tol=tol, max_iter=max_iter)
        if m < 1:
            raise ValueError("History size m must be at least 1")
        self.m = int(m)

    def _two_loop_direction(
        self,
        g: List[float],
        mem: List[Tuple[List[float], List[float], float]],
    ) -> List[float]:
        if not mem:
            return [-gi for gi in g]
        q = g[:]
        k_len = len(mem)
        alphas = [0.0] * k_len
        for idx in range(k_len - 1, -1, -1):
            s_i, y_i, rho_i = mem[idx]
            a_i = rho_i * _dot(s_i, q)
            alphas[idx] = a_i
            for j in range(len(q)):
                q[j] -= a_i * y_i[j]
        s_last, y_last, _ = mem[-1]
        yy = _dot(y_last, y_last)
        gamma = _dot(s_last, y_last) / yy if yy > 0.0 else 1.0
        r = [gamma * qi for qi in q]
        for idx in range(k_len):
            s_i, y_i, rho_i = mem[idx]
            beta = rho_i * _dot(y_i, r)
            coeff = alphas[idx] - beta
            for j in range(len(r)):
                r[j] += s_i[j] * coeff
        return [-ri for ri in r]

    def solve(self) -> Tuple[Vector, float]:
        x = self.x0.data[:]
        fx = self._eval_f(x)
        g = self._eval_g(x)
        mem: List[Tuple[List[float], List[float], float]] = []
        self.history.clear()

        for k in range(self.max_iter):
            gnorm = _norm2(g)
            if gnorm <= self.tol * (1.0 + abs(fx)):
                self.history.append({"iter": k, "x": x[:], "f": fx, "grad_norm": gnorm, "alpha": 0.0})
                return Vector(x), fx

            p = self._two_loop_direction(g, mem)
            if _dot(g, p) >= 0.0:
                mem.clear()
                p = [-gi for gi in g]

            alpha, x_vec, f_new, g_vec = strong_wolfe_line_search(
                self._eval_f, self._eval_g, x, fx, g, p, c1=1e-4, c2=0.9, alpha_init=1.0
            )
            x_new = x_vec.data
            g_new = g_vec.data
            gnorm_new = _norm2(g_new)
            self.history.append({"iter": k, "x": x_new[:], "f": f_new, "grad_norm": gnorm_new, "alpha": alpha})

            s = [xn - xo for xn, xo in zip(x_new, x)]
            y = [gn - go for gn, go in zip(g_new, g)]
            sy = _dot(s, y)
            snorm = _norm2(s)
            ynorm = _norm2(y)
            xnorm = _norm2(x_new)
            if sy > EPS * snorm * ynorm:
                if len(mem) == self.m:
                    mem.pop(0)
                mem.append((s, y, 1.0 / sy))

            x, fx, g = x_new, f_new, g_new
            if (
                gnorm_new <= self.tol * (1.0 + abs(fx))
                or (snorm <= self.tol * (1.0 + xnorm) and gnorm_new <= max(self.tol, 1e-6) * (1.0 + abs(fx)))
            ):
                return Vector(x), fx

        raise ConvergenceError("LBFGS did not converge within max_iter")


class DFP(_MultidimOptimizer):
    """Davidon-Fletcher-Powell (DFP) rank-2 quasi-Newton minimizer.

    Dual to BFGS (Nocedal & Wright eq. 6.15); included for direct comparison
    against BFGS and SR1 on ill-conditioned optimization landscapes.
    """

    name = "DFP"

    def solve(self) -> Tuple[Vector, float]:
        x = self.x0.data[:]
        n = len(x)
        fx = self._eval_f(x)
        g = self._eval_g(x)
        H = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
        self.history.clear()

        for k in range(self.max_iter):
            gnorm = _norm2(g)
            if gnorm <= self.tol * (1.0 + abs(fx)):
                self.history.append({"iter": k, "x": x[:], "f": fx, "grad_norm": gnorm, "alpha": 0.0})
                return Vector(x), fx

            p = [-sum(H[i][j] * g[j] for j in range(n)) for i in range(n)]
            if _dot(g, p) >= 0.0:
                H = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
                p = [-gi for gi in g]

            alpha, x_vec, f_new, g_vec = strong_wolfe_line_search(
                self._eval_f, self._eval_g, x, fx, g, p, c1=1e-4, c2=0.9, alpha_init=1.0
            )
            x_new = x_vec.data
            g_new = g_vec.data
            gnorm_new = _norm2(g_new)
            self.history.append({"iter": k, "x": x_new[:], "f": f_new, "grad_norm": gnorm_new, "alpha": alpha})

            s = [xn - xo for xn, xo in zip(x_new, x)]
            y = [gn - go for gn, go in zip(g_new, g)]
            sy = _dot(s, y)
            snorm = _norm2(s)
            ynorm = _norm2(y)
            xnorm = _norm2(x_new)

            if sy > EPS * snorm * ynorm:
                if k == 0:
                    gamma = sy / (ynorm * ynorm)
                    H = [[gamma if i == j else 0.0 for j in range(n)] for i in range(n)]
                Hy = _matvec(H, y)
                yHy = _dot(y, Hy)
                if yHy > EPS * ynorm * _norm2(Hy):
                    for i in range(n):
                        row = H[i]
                        for j in range(n):
                            row[j] += (s[i] * s[j]) / sy - (Hy[i] * Hy[j]) / yHy

            x, fx, g = x_new, f_new, g_new
            if (
                gnorm_new <= self.tol * (1.0 + abs(fx))
                or (snorm <= self.tol * (1.0 + xnorm) and gnorm_new <= max(self.tol, 1e-6) * (1.0 + abs(fx)))
            ):
                return Vector(x), fx

        raise ConvergenceError("DFP did not converge within max_iter")


class NewtonOptimize(_MultidimOptimizer):
    """Modified Newton's method for unconstrained minimization.

    Solves ``(H(x_k) + tau I) p_k = -g(x_k)`` via :class:`Cholesky`. When
    ``H(x_k)`` is already positive definite, ``tau = 0`` gives pure Newton
    steps with quadratic convergence; when indefinite, ``tau`` is increased
    until ``H + tau I`` is SPD, guaranteeing a descent direction followed by
    Armijo backtracking line search.
    """

    name = "Modified Newton"

    def __init__(
        self,
        f: Callable[[Sequence[float]], float],
        x0: Sequence[float],
        grad: Optional[Callable[[Sequence[float]], Sequence[float]]] = None,
        hess: Optional[Callable[[Sequence[float]], Any]] = None,
        tol: float = 1e-10,
        max_iter: int = 200,
    ):
        super().__init__(f, x0, grad=grad, tol=tol, max_iter=max_iter)
        self.hess = hess

    def _eval_H(self, x: List[float]) -> Matrix:
        if self.hess is None:
            return _fd_hessian(self._eval_f, self.grad, x)
        Hval = self.hess(x)
        return Hval if isinstance(Hval, Matrix) else Matrix(Hval)

    def _descent_direction(self, H: Matrix, g: List[float]) -> List[float]:
        n = H.n
        neg_g = Vector([-v for v in g])
        min_diag = min(H.data[i][i] for i in range(n))
        tau = 0.0 if min_diag > 0.0 else (-min_diag + 1e-3)
        for _ in range(30):
            M = H.copy() if tau == 0.0 else Matrix(
                [[H.data[i][j] + (tau if i == j else 0.0) for j in range(n)] for i in range(n)]
            )
            try:
                p = Cholesky(M).solve(neg_g).data
                if _dot(g, p) < 0.0:
                    return p
            except NotPositiveDefiniteError:
                pass
            tau = max(2.0 * tau, 1e-3)
        return [-v for v in g]

    def solve(self) -> Tuple[Vector, float]:
        x = self.x0.data[:]
        fx = self._eval_f(x)
        g = self._eval_g(x)
        self.history.clear()

        for k in range(self.max_iter):
            gnorm = _norm2(g)
            if gnorm <= self.tol * (1.0 + abs(fx)):
                self.history.append({"iter": k, "x": x[:], "f": fx, "grad_norm": gnorm, "alpha": 0.0})
                return Vector(x), fx

            H = self._eval_H(x)
            p = self._descent_direction(H, g)
            alpha, x_new, f_new = _armijo_line_search(self._eval_f, x, fx, g, p, alpha0=1.0)
            g_new = self._eval_g(x_new)
            gnorm_new = _norm2(g_new)
            snorm = _norm2([xn - xo for xn, xo in zip(x_new, x)])
            xnorm = _norm2(x_new)
            self.history.append({"iter": k, "x": x_new[:], "f": f_new, "grad_norm": gnorm_new, "alpha": alpha})
            x, fx, g = x_new, f_new, g_new
            if (
                gnorm_new <= self.tol * (1.0 + abs(fx))
                or (snorm <= self.tol * (1.0 + xnorm) and gnorm_new <= max(self.tol, 1e-6) * (1.0 + abs(fx)))
            ):
                return Vector(x), fx

        raise ConvergenceError("NewtonOptimize did not converge within max_iter")


# ---------------------------------------------------------------------------
# Trust-Region Optimization (Cauchy, Dogleg, Steihaug-CG, and SR1)
# ---------------------------------------------------------------------------


def _boundary_step(z: List[float], d: List[float], delta: float) -> List[float]:
    """Return z + tau * d on the trust-region boundary ||z + tau * d||_2 = delta (tau >= 0)."""
    dd = _dot(d, d)
    zd = _dot(z, d)
    zz = _dot(z, z)
    disc = max(0.0, zd * zd - dd * (zz - delta * delta))
    tau = (-zd + math.sqrt(disc)) / dd if dd > 0.0 else 0.0
    return [zi + tau * di for zi, di in zip(z, d)]


def _tr_cauchy_point(g: List[float], B: List[List[float]], delta: float) -> List[float]:
    """Cauchy point minimizing the quadratic model along -g inside ||p||_2 <= delta."""
    gnorm = _norm2(g)
    if gnorm == 0.0:
        return [0.0] * len(g)
    gBg = _dot(g, _matvec(B, g))
    tau = 1.0 if gBg <= 0.0 else min(1.0, (gnorm ** 3) / (delta * gBg))
    scale = -tau * delta / gnorm
    return [scale * gi for gi in g]


def _tr_steihaug(g: List[float], B: List[List[float]], delta: float, max_cg: Optional[int] = None) -> List[float]:
    """Steihaug-Toint Truncated Conjugate Gradient subproblem solver (Alg. 7.2)."""
    n = len(g)
    gnorm = _norm2(g)
    if gnorm == 0.0:
        return [0.0] * n
    tol = min(0.5, math.sqrt(gnorm)) * gnorm
    z = [0.0] * n
    r = g[:]
    d = [-ri for ri in r]
    rr = _dot(r, r)
    lim = max_cg if max_cg is not None else max(2 * n, 20)

    for _ in range(lim):
        Bd = _matvec(B, d)
        dBd = _dot(d, Bd)
        if dBd <= 0.0:
            return _boundary_step(z, d, delta)
        alpha = rr / dBd
        z_next = [z[i] + alpha * d[i] for i in range(n)]
        if _norm2(z_next) >= delta:
            return _boundary_step(z, d, delta)
        r_next = [r[i] + alpha * Bd[i] for i in range(n)]
        rr_next = _dot(r_next, r_next)
        if math.sqrt(rr_next) <= tol:
            return z_next
        beta = rr_next / rr
        d = [-r_next[i] + beta * d[i] for i in range(n)]
        z, r, rr = z_next, r_next, rr_next
    return z


def _tr_dogleg(g: List[float], B: List[List[float]], delta: float) -> List[float]:
    """Powell's Dogleg trust-region step (Nocedal & Wright eq. 4.16)."""
    n = len(g)
    try:
        p_b = Cholesky(Matrix(B)).solve(Vector([-gi for gi in g])).data
    except NotPositiveDefiniteError:
        return _tr_steihaug(g, B, delta)

    if _norm2(p_b) <= delta:
        return p_b
    gBg = _dot(g, _matvec(B, g))
    if gBg <= 0.0:
        return _tr_cauchy_point(g, B, delta)
    alpha_u = _dot(g, g) / gBg
    p_u = [-alpha_u * gi for gi in g]
    if _norm2(p_u) >= delta:
        gnorm = _norm2(g)
        return [-(delta / gnorm) * gi for gi in g]
    diff = [p_b[i] - p_u[i] for i in range(n)]
    return _boundary_step(p_u, diff, delta)


class TrustRegion(_MultidimOptimizer):
    """Trust-region Newton optimization (Nocedal & Wright, Algorithm 4.1).

    Approximates ``f`` locally by ``m_k(p) = f_k + g_k^T p + 0.5 p^T H_k p``
    inside ``||p||_2 <= delta_k`` and adjusts ``delta_k`` using the actual-to-
    predicted reduction ratio ``rho_k``.

    Parameters
    ----------
    subproblem : str, optional
        Subproblem solver: ``"steihaug"`` (default, handles indefinite Hessians),
        ``"dogleg"`` (Powell's dogleg), or ``"cauchy"`` (Cauchy point).
    """

    name = "Trust-Region"

    def __init__(
        self,
        f: Callable[[Sequence[float]], float],
        x0: Sequence[float],
        grad: Optional[Callable[[Sequence[float]], Sequence[float]]] = None,
        hess: Optional[Callable[[Sequence[float]], Any]] = None,
        subproblem: str = "steihaug",
        delta0: float = 1.0,
        delta_max: float = 100.0,
        eta: float = 0.1,
        tol: float = 1e-9,
        max_iter: int = 500,
    ):
        super().__init__(f, x0, grad=grad, tol=tol, max_iter=max_iter)
        sp = subproblem.lower()
        if sp not in ("steihaug", "dogleg", "cauchy"):
            raise ValueError("subproblem must be 'steihaug', 'dogleg', or 'cauchy'")
        if delta0 <= 0 or delta_max < delta0:
            raise ValueError("Require 0 < delta0 <= delta_max")
        if not (0.0 <= eta < 0.25):
            raise ValueError("Require 0 <= eta < 0.25")
        self.hess = hess
        self.subproblem = sp
        self.delta0 = float(delta0)
        self.delta_max = float(delta_max)
        self.eta = float(eta)

    def _eval_H(self, x: List[float]) -> List[List[float]]:
        if self.hess is None:
            return _fd_hessian(self._eval_f, self.grad, x).data
        Hval = self.hess(x)
        return Hval.data if isinstance(Hval, Matrix) else Matrix(Hval).data

    def _solve_subproblem(self, g: List[float], B: List[List[float]], delta: float) -> List[float]:
        if self.subproblem == "cauchy":
            return _tr_cauchy_point(g, B, delta)
        if self.subproblem == "dogleg":
            return _tr_dogleg(g, B, delta)
        return _tr_steihaug(g, B, delta)

    def solve(self) -> Tuple[Vector, float]:
        x = self.x0.data[:]
        fx = self._eval_f(x)
        g = self._eval_g(x)
        delta = self.delta0
        self.history.clear()

        for k in range(self.max_iter):
            gnorm = _norm2(g)
            if gnorm <= self.tol * (1.0 + abs(fx)):
                self.history.append({
                    "iter": k, "x": x[:], "f": fx, "grad_norm": gnorm,
                    "delta": delta, "rho": 1.0, "accepted": True,
                })
                return Vector(x), fx

            B = self._eval_H(x)
            p = self._solve_subproblem(g, B, delta)
            pnorm = _norm2(p)
            pred = -(_dot(g, p) + 0.5 * _dot(p, _matvec(B, p)))

            x_trial = [xi + pi for xi, pi in zip(x, p)]
            try:
                f_trial = self._eval_f(x_trial)
            except (DomainError, ArithmeticError, ValueError):
                f_trial = math.inf

            ared = fx - f_trial
            rho = (ared / pred) if (pred > 0.0 and math.isfinite(ared)) else -1.0

            if rho < 0.25:
                delta = 0.25 * delta
            elif rho > 0.75 and abs(pnorm - delta) <= 1e-6 * max(1.0, delta):
                delta = min(2.0 * delta, self.delta_max)

            accepted = rho > self.eta and math.isfinite(f_trial)
            if accepted:
                x, fx = x_trial, f_trial
                g = self._eval_g(x)
                gnorm = _norm2(g)

            self.history.append({
                "iter": k, "x": x[:], "f": fx, "grad_norm": gnorm,
                "delta": delta, "rho": rho, "accepted": accepted,
            })
            if delta < 1e-14 * (1.0 + _norm2(x)):
                if gnorm <= max(self.tol, 1e-6) * (1.0 + abs(fx)):
                    return Vector(x), fx
                raise ConvergenceError("TrustRegion radius shrunk below machine resolution")

        raise ConvergenceError("TrustRegion did not converge within max_iter")

    def trace(self, print_output: bool = True):
        if print_output:
            if not self.history:
                print("No iterations recorded. Run .solve() first.")
                return self.history
            print(f"Trust-Region ({self.subproblem}) Trace")
            print(f"{'iter':>6} | {'f(x)':>14} | {'||grad||_2':>13} | {'delta':>10} | {'rho':>9} | status")
            print("-" * 72)
            for row in self.history:
                st = "accept" if row["accepted"] else "reject"
                print(
                    f"{row['iter']:6d} | {row['f']:14.6e} | {row['grad_norm']:13.6e} | "
                    f"{row['delta']:10.3e} | {row['rho']:9.3f} | {st}"
                )
        return self.history


class SR1(_MultidimOptimizer):
    """Symmetric Rank-1 (SR1) quasi-Newton trust-region solver (Algorithm 6.2).

    Unlike BFGS, SR1 allows indefinite Hessian approximations ``B_k``, which
    accurately capture negative curvature in nonconvex regions when paired
    with a Steihaug-CG trust-region subproblem.
    """

    name = "SR1 Trust-Region"

    def __init__(
        self,
        f: Callable[[Sequence[float]], float],
        x0: Sequence[float],
        grad: Optional[Callable[[Sequence[float]], Sequence[float]]] = None,
        tol: float = 1e-8,
        max_iter: int = 1000,
        delta0: float = 1.0,
        delta_max: float = 100.0,
        eta: float = 1e-3,
        r: float = 1e-8,
    ):
        super().__init__(f, x0, grad=grad, tol=tol, max_iter=max_iter)
        if delta0 <= 0 or delta_max < delta0:
            raise ValueError("Require 0 < delta0 <= delta_max")
        self.delta0 = float(delta0)
        self.delta_max = float(delta_max)
        self.eta = float(eta)
        self.r = float(r)

    def solve(self) -> Tuple[Vector, float]:
        x = self.x0.data[:]
        n = len(x)
        fx = self._eval_f(x)
        g = self._eval_g(x)
        B = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
        delta = self.delta0
        self.history.clear()

        for k in range(self.max_iter):
            gnorm = _norm2(g)
            if gnorm <= self.tol * (1.0 + abs(fx)):
                self.history.append({
                    "iter": k, "x": x[:], "f": fx, "grad_norm": gnorm,
                    "delta": delta, "rho": 1.0, "accepted": True,
                })
                return Vector(x), fx

            s = _tr_steihaug(g, B, delta)
            snorm = _norm2(s)
            Bs = _matvec(B, s)
            pred = -(_dot(g, s) + 0.5 * _dot(s, Bs))
            x_trial = [xi + si for xi, si in zip(x, s)]
            try:
                f_trial = self._eval_f(x_trial)
                g_trial = self._eval_g(x_trial)
            except (DomainError, ArithmeticError, ValueError):
                f_trial = math.inf
                g_trial = None

            ared = fx - f_trial
            rho = (ared / pred) if (pred > 0.0 and math.isfinite(ared)) else -1.0
            accepted = rho > self.eta and g_trial is not None

            # SR1 curvature update (performed even on rejected steps per Alg. 6.2)
            if g_trial is not None:
                y = [g_trial[i] - g[i] for i in range(n)]
                v = [y[i] - Bs[i] for i in range(n)]
                sv = _dot(s, v)
                vnorm = _norm2(v)
                if abs(sv) >= self.r * snorm * vnorm and abs(sv) > 0.0:
                    for i in range(n):
                        row = B[i]
                        vi = v[i]
                        for j in range(n):
                            row[j] += (vi * v[j]) / sv

            if rho > 0.75:
                if snorm >= 0.8 * delta:
                    delta = min(2.0 * delta, self.delta_max)
            elif rho < 0.1:
                delta = 0.5 * delta

            if accepted:
                x, fx, g = x_trial, f_trial, g_trial
                gnorm = _norm2(g)

            self.history.append({
                "iter": k, "x": x[:], "f": fx, "grad_norm": gnorm,
                "delta": delta, "rho": rho, "accepted": accepted,
            })
            if delta < 1e-14 * (1.0 + _norm2(x)):
                if gnorm <= max(self.tol, 1e-6) * (1.0 + abs(fx)):
                    return Vector(x), fx
                raise ConvergenceError("SR1 trust-region radius collapsed before convergence")

        raise ConvergenceError("SR1 did not converge within max_iter")

    def trace(self, print_output: bool = True):
        if print_output:
            if not self.history:
                print("No iterations recorded. Run .solve() first.")
                return self.history
            print("SR1 Trust-Region Trace")
            print(f"{'iter':>6} | {'f(x)':>14} | {'||grad||_2':>13} | {'delta':>10} | {'rho':>9} | status")
            print("-" * 72)
            for row in self.history:
                st = "accept" if row["accepted"] else "reject"
                print(
                    f"{row['iter']:6d} | {row['f']:14.6e} | {row['grad_norm']:13.6e} | "
                    f"{row['delta']:10.3e} | {row['rho']:9.3f} | {st}"
                )
        return self.history


# ---------------------------------------------------------------------------
# Derivative-Free Multidimensional Optimization (Nelder-Mead & Powell)
# ---------------------------------------------------------------------------


class NelderMead:
    """Nelder-Mead simplex derivative-free minimizer (Lagarias et al., 1998).

    Uses reflection (alpha=1), expansion (gamma=2), outside/inside contraction
    (rho=0.5), and shrink (sigma=0.5) operations without requiring gradients.
    """

    def __init__(
        self,
        f: Callable[[Sequence[float]], float],
        x0: Sequence[float],
        step: float = 0.2,
        tol: float = 1e-8,
        max_iter: int = 2000,
    ):
        init = Vector(x0)
        if len(init) == 0:
            raise ValueError("x0 must not be empty")
        if step <= 0 or tol <= 0 or max_iter < 1:
            raise ValueError("Require step > 0, tol > 0, and max_iter >= 1")
        self.f = f
        self.x0 = init
        self.step = float(step)
        self.tol = float(tol)
        self.max_iter = int(max_iter)
        self.history: List[Dict[str, Any]] = []

    def _eval(self, x: List[float]) -> float:
        val = float(self.f(x))
        if not math.isfinite(val):
            raise DomainError("Objective function returned a non-finite value")
        return val

    def solve(self) -> Tuple[Vector, float]:
        x0 = self.x0.data[:]
        n = len(x0)
        alpha, gamma, rho, sigma = 1.0, 2.0, 0.5, 0.5

        simplex = [x0[:]]
        for j in range(n):
            v = x0[:]
            h = self.step * abs(v[j]) if abs(v[j]) > 1e-3 else self.step
            v[j] += h
            simplex.append(v)
        fvals = [self._eval(v) for v in simplex]
        self.history.clear()

        for k in range(self.max_iter):
            order = sorted(range(n + 1), key=lambda idx: fvals[idx])
            simplex = [simplex[i] for i in order]
            fvals = [fvals[i] for i in order]

            x_best = simplex[0]
            f_best = fvals[0]
            f_worst = fvals[-1]
            diam = max(max(abs(v[j] - x_best[j]) for j in range(n)) for v in simplex[1:])
            spread = abs(f_worst - f_best)
            x_scale = max(abs(xi) for xi in x_best)

            entry: Dict[str, Any] = {
                "iter": k, "x": x_best[:], "f": f_best,
                "diameter": diam, "spread": spread, "action": "init",
            }
            if n <= 3:
                entry["simplex"] = [v[:] for v in simplex]
            self.history.append(entry)

            if diam <= self.tol * (1.0 + x_scale) and spread <= self.tol * (1.0 + abs(f_best)):
                return Vector(x_best), f_best

            # Centroid of best n vertices
            centroid = [sum(simplex[i][j] for i in range(n)) / n for j in range(n)]
            x_worst = simplex[-1]

            # Reflection
            x_r = [centroid[j] + alpha * (centroid[j] - x_worst[j]) for j in range(n)]
            f_r = self._eval(x_r)

            if f_best <= f_r < fvals[-2]:
                simplex[-1], fvals[-1] = x_r, f_r
                entry["action"] = "reflect"
            elif f_r < f_best:
                # Expansion
                x_e = [centroid[j] + gamma * (x_r[j] - centroid[j]) for j in range(n)]
                f_e = self._eval(x_e)
                if f_e < f_r:
                    simplex[-1], fvals[-1] = x_e, f_e
                    entry["action"] = "expand"
                else:
                    simplex[-1], fvals[-1] = x_r, f_r
                    entry["action"] = "reflect"
            else:
                # Contraction
                if f_r < f_worst:
                    x_c = [centroid[j] + rho * (x_r[j] - centroid[j]) for j in range(n)]
                    f_c = self._eval(x_c)
                    if f_c <= f_r:
                        simplex[-1], fvals[-1] = x_c, f_c
                        entry["action"] = "contract_out"
                        continue
                else:
                    x_c = [centroid[j] + rho * (x_worst[j] - centroid[j]) for j in range(n)]
                    f_c = self._eval(x_c)
                    if f_c < f_worst:
                        simplex[-1], fvals[-1] = x_c, f_c
                        entry["action"] = "contract_in"
                        continue
                # Shrink toward best vertex
                for i in range(1, n + 1):
                    simplex[i] = [x_best[j] + sigma * (simplex[i][j] - x_best[j]) for j in range(n)]
                    fvals[i] = self._eval(simplex[i])
                entry["action"] = "shrink"

        raise ConvergenceError("NelderMead did not converge within max_iter")

    def trace(self, print_output: bool = True):
        if print_output:
            if not self.history:
                print("No iterations recorded. Run .solve() first.")
                return self.history
            print("Nelder-Mead Simplex Trace")
            print(f"{'iter':>6} | {'f(x_best)':>14} | {'diameter':>12} | {'spread':>12} | action")
            print("-" * 68)
            for row in self.history:
                print(
                    f"{row['iter']:6d} | {row['f']:14.6e} | {row['diameter']:12.4e} | "
                    f"{row['spread']:12.4e} | {row['action']}"
                )
        return self.history


def _bracket_1d(phi: Callable[[float], float], a: float = 0.0, b: float = 0.5, max_steps: int = 40) -> Tuple[float, float]:
    """Bracket a 1D minimum of phi along a search line starting near 0."""
    gold = 1.61803398875
    fa = phi(a)
    fb = phi(b)
    if fb > fa:
        a, b = b, a
        fa, fb = fb, fa
    c = b + gold * (b - a)
    fc = phi(c)
    for _ in range(max_steps):
        if fc >= fb:
            return (min(a, c), max(a, c))
        u = c + gold * (c - b)
        fu = phi(u)
        a, fa = b, fb
        b, fb = c, fc
        c, fc = u, fu
        if abs(c) > 1e6:
            break
    return (min(a, c), max(a, c))


class Powell:
    """Powell's conjugate-direction derivative-free minimizer.

    Performs exact 1D line minimizations (:class:`BrentMinimize`) along a set
    of search directions and replaces the largest-decrease direction using
    Powell's linear-independence safeguard (Press et al., Numerical Recipes).
    """

    def __init__(
        self,
        f: Callable[[Sequence[float]], float],
        x0: Sequence[float],
        tol: float = 1e-8,
        max_iter: int = 500,
    ):
        init = Vector(x0)
        if len(init) == 0:
            raise ValueError("x0 must not be empty")
        if tol <= 0 or max_iter < 1:
            raise ValueError("Require tol > 0 and max_iter >= 1")
        self.f = f
        self.x0 = init
        self.tol = float(tol)
        self.max_iter = int(max_iter)
        self.history: List[Dict[str, Any]] = []

    def _line_minimize(self, x: List[float], d: List[float], line_tol: float) -> Tuple[List[float], float]:
        dnorm = _norm2(d)
        if dnorm <= EPS:
            return x[:], float(self.f(x))
        u = [di / dnorm for di in d]
        phi = lambda a: float(self.f([xi + a * ui for xi, ui in zip(x, u)]))
        lo, hi = _bracket_1d(phi, 0.0, 0.25)
        a_star, f_star = BrentMinimize(phi, lo, hi, tol=line_tol, max_iter=200).solve()
        return [xi + a_star * ui for xi, ui in zip(x, u)], f_star

    def solve(self) -> Tuple[Vector, float]:
        x = self.x0.data[:]
        n = len(x)
        fx = float(self.f(x))
        if not math.isfinite(fx):
            raise DomainError("Objective function returned a non-finite value")
        dirs = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
        line_tol = max(math.sqrt(self.tol), 1e-10)
        self.history.clear()

        for k in range(self.max_iter):
            x_start = x[:]
            f_start = fx
            max_dec = 0.0
            idx_max = 0

            for i in range(n):
                f_prev = fx
                x, fx = self._line_minimize(x, dirs[i], line_tol)
                dec = f_prev - fx
                if dec > max_dec:
                    max_dec = dec
                    idx_max = i

            step_vec = [x[j] - x_start[j] for j in range(n)]
            step_norm = _norm2(step_vec)
            self.history.append({
                "iter": k, "x": x[:], "f": fx, "delta_f": f_start - fx, "step_norm": step_norm,
            })

            if (
                2.0 * abs(f_start - fx) <= self.tol * (abs(f_start) + abs(fx) + 1.0)
                and step_norm <= math.sqrt(self.tol) * (1.0 + _norm2(x))
            ):
                return Vector(x), fx

            # Powell's direction-replacement test to prevent linear dependence
            x_ext = [2.0 * x[j] - x_start[j] for j in range(n)]
            f_ext = float(self.f(x_ext))
            if f_ext < f_start:
                lhs = 2.0 * (f_start - 2.0 * fx + f_ext) * ((f_start - fx - max_dec) ** 2)
                rhs = max_dec * ((f_start - f_ext) ** 2)
                if lhs < rhs and step_norm > EPS:
                    x, fx = self._line_minimize(x, step_vec, line_tol)
                    dirs[idx_max] = dirs[-1]
                    dirs[-1] = step_vec

        raise ConvergenceError("Powell did not converge within max_iter")

    def trace(self, print_output: bool = True):
        if print_output:
            if not self.history:
                print("No iterations recorded. Run .solve() first.")
                return self.history
            print("Powell Conjugate-Direction Trace")
            print(f"{'iter':>6} | {'f(x)':>14} | {'delta_f':>13} | {'||step||_2':>12}")
            print("-" * 55)
            for row in self.history:
                print(
                    f"{row['iter']:6d} | {row['f']:14.6e} | {row['delta_f']:13.4e} | {row['step_norm']:12.4e}"
                )
        return self.history


# ---------------------------------------------------------------------------
# Nonsmooth / Regularized Convex Optimization (ISTA / FISTA & ADMM)
# ---------------------------------------------------------------------------


def soft_threshold(x: Sequence[float], lam: float) -> Vector:
    """Elementwise soft-thresholding operator (proximal operator of ``lam * ||x||_1``)."""
    if lam < 0.0:
        raise ValueError("Threshold lam must be non-negative")
    out = []
    for v in x:
        fv = float(v)
        if fv > lam:
            out.append(fv - lam)
        elif fv < -lam:
            out.append(fv + lam)
        else:
            out.append(0.0)
    return Vector(out)


class ProximalGradient:
    """Proximal gradient solver (ISTA / FISTA) for composite convex objectives.

    Minimizes ``F(x) = f(x) + g(x)`` where ``f`` is differentiable (with
    gradient ``grad``) and ``g`` is handled by its proximal operator
    ``prox(v, step) = argmin_z { g(z) + 1/(2*step) ||z - v||_2^2 }``.

    Parameters
    ----------
    accelerated : bool, optional
        If ``True`` (default), uses Beck & Teboulle's FISTA (2009) with
        O'Donoghue-Candes (2015) adaptive gradient restart (O(1/k^2)).
        If ``False``, runs standard ISTA (O(1/k)).
    step : float or None, optional
        Fixed step size ``t = 1/L``. When ``None`` (default), adapts ``t`` via
        backtracking quadratic majorization (Beck & Teboulle eq. 2.6).
    g : Callable or None, optional
        Optional nonsmooth term value ``g(x)`` so ``.solve()`` and ``.history``
        report the full composite objective ``f(x) + g(x)``.
    """

    def __init__(
        self,
        f: Callable[[Sequence[float]], float],
        grad: Callable[[Sequence[float]], Sequence[float]],
        prox: Callable[[Sequence[float], float], Sequence[float]],
        x0: Sequence[float],
        step: Optional[float] = None,
        accelerated: bool = True,
        g: Optional[Callable[[Sequence[float]], float]] = None,
        tol: float = 1e-8,
        max_iter: int = 2000,
    ):
        init = Vector(x0)
        if len(init) == 0:
            raise ValueError("x0 must not be empty")
        if step is not None and step <= 0:
            raise ValueError("step must be positive")
        if tol <= 0 or max_iter < 1:
            raise ValueError("Require tol > 0 and max_iter >= 1")
        self.f = f
        self.grad = grad
        self.prox = prox
        self.g = g
        self.x0 = init
        self.step = float(step) if step is not None else None
        self.accelerated = bool(accelerated)
        self.tol = float(tol)
        self.max_iter = int(max_iter)
        self.history: List[Dict[str, Any]] = []

    def _obj(self, x: List[float]) -> float:
        val = float(self.f(x))
        if self.g is not None:
            val += float(self.g(x))
        return val

    def solve(self) -> Tuple[Vector, float]:
        x = self.x0.data[:]
        y = x[:]
        t_mom = 1.0
        step = self.step if self.step is not None else 1.0
        self.history.clear()

        for k in range(self.max_iter):
            fy = float(self.f(y))
            gy = [float(v) for v in self.grad(y)]

            if self.step is None:
                # Backtracking Lipschitz majorization (Beck & Teboulle 2009)
                step_try = min(step * 1.25, 1e3)
                for _ in range(40):
                    cand = [float(v) for v in self.prox([yi - step_try * gi for yi, gi in zip(y, gy)], step_try)]
                    diff = [c - yi for c, yi in zip(cand, y)]
                    fc = float(self.f(cand))
                    rhs = fy + _dot(gy, diff) + (0.5 / step_try) * _dot(diff, diff)
                    if math.isfinite(fc) and fc <= rhs + 1e-12 * (1.0 + abs(fy)):
                        step = step_try
                        x_new = cand
                        break
                    step_try *= 0.5
                else:
                    x_new = [float(v) for v in self.prox([yi - step_try * gi for yi, gi in zip(y, gy)], step_try)]
                    step = step_try
            else:
                x_new = [float(v) for v in self.prox([yi - step * gi for yi, gi in zip(y, gy)], step)]

            # Proximal gradient mapping norm: ||(y - x_new) / step||_2
            pg_norm = _norm2([(yi - xn) / step for yi, xn in zip(y, x_new)])
            f_tot = self._obj(x_new)
            self.history.append({
                "iter": k, "x": x_new[:], "f": f_tot, "pg_norm": pg_norm, "step": step,
            })

            if pg_norm <= self.tol * (1.0 + _norm2(x_new)):
                return Vector(x_new), f_tot

            if self.accelerated:
                # O'Donoghue-Candes adaptive restart when momentum opposes descent
                if _dot([y[i] - x_new[i] for i in range(len(x))], [x_new[i] - x[i] for i in range(len(x))]) > 0.0:
                    t_mom = 1.0
                    y = x_new[:]
                else:
                    t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_mom * t_mom))
                    beta = (t_mom - 1.0) / t_next
                    y = [x_new[i] + beta * (x_new[i] - x[i]) for i in range(len(x))]
                    t_mom = t_next
            else:
                y = x_new[:]
            x = x_new

        raise ConvergenceError("ProximalGradient did not converge within max_iter")

    def trace(self, print_output: bool = True):
        if print_output:
            if not self.history:
                print("No iterations recorded. Run .solve() first.")
                return self.history
            label = "FISTA" if self.accelerated else "ISTA"
            print(f"Proximal Gradient ({label}) Trace")
            print(f"{'iter':>6} | {'F(x)':>14} | {'||G_t(x)||_2':>13} | {'step':>10}")
            print("-" * 53)
            for row in self.history:
                print(
                    f"{row['iter']:6d} | {row['f']:14.6e} | {row['pg_norm']:13.6e} | {row['step']:10.3e}"
                )
        return self.history


class ADMM:
    """Alternating Direction Method of Multipliers (Boyd et al., 2011).

    Solves regularized and/or box-constrained least-squares convex problems:

    ``min_{x, z}  0.5 * ||A x - b||_2^2 + l1_reg * ||z||_1  s.t. x = z``
    (optionally with box bounds ``lo_i <= z_i <= hi_i``).

    Caches the Cholesky factorization of ``A^T A + rho I`` once in ``O(n^3)``
    and performs ``O(n^2)`` triangular solves per iteration.
    """

    def __init__(
        self,
        A: Matrix,
        b: Sequence[float],
        l1_reg: float = 0.1,
        rho: float = 1.0,
        bounds: Optional[Sequence[Tuple[Optional[float], Optional[float]]]] = None,
        tol_abs: float = 1e-7,
        tol_rel: float = 1e-5,
        max_iter: int = 2000,
    ):
        if not isinstance(A, Matrix):
            A = Matrix(A)
        b_vec = Vector(b)
        if A.m != len(b_vec):
            raise ValueError(f"Row mismatch: A has {A.m} rows, b has {len(b_vec)} entries")
        if l1_reg < 0.0 or rho <= 0.0:
            raise ValueError("Require l1_reg >= 0 and rho > 0")
        if bounds is not None and len(bounds) != A.n:
            raise ValueError(f"bounds length ({len(bounds)}) must match A.n ({A.n})")
        self.A = A
        self.b = b_vec
        self.l1_reg = float(l1_reg)
        self.rho = float(rho)
        self.bounds = bounds
        self.tol_abs = float(tol_abs)
        self.tol_rel = float(tol_rel)
        self.max_iter = int(max_iter)
        self.history: List[Dict[str, Any]] = []

    def _project_z(self, v: List[float], thresh: float) -> List[float]:
        z = soft_threshold(v, thresh).data if thresh > 0.0 else v[:]
        if self.bounds is not None:
            for i, (lo, hi) in enumerate(self.bounds):
                if lo is not None and z[i] < lo:
                    z[i] = float(lo)
                if hi is not None and z[i] > hi:
                    z[i] = float(hi)
        return z

    def _objective(self, z: List[float]) -> float:
        Az = (self.A @ Vector(z)).data
        r2 = sum((az - bi) ** 2 for az, bi in zip(Az, self.b.data))
        return 0.5 * r2 + self.l1_reg * sum(abs(zi) for zi in z)

    def solve(self) -> Tuple[Vector, float]:
        n = self.A.n
        At = self.A.T
        AtA = (At @ self.A).data
        Atb = (At @ self.b).data
        M_sys = Matrix([
            [AtA[i][j] + (self.rho if i == j else 0.0) for j in range(n)]
            for i in range(n)
        ])
        chol = Cholesky(M_sys)

        x = [0.0] * n
        z = [0.0] * n
        u = [0.0] * n
        thresh = self.l1_reg / self.rho
        sqrt_n = math.sqrt(n)
        self.history.clear()

        for k in range(self.max_iter):
            # x-update: (A^T A + rho I) x = A^T b + rho (z - u)
            rhs = Vector([Atb[i] + self.rho * (z[i] - u[i]) for i in range(n)])
            x = chol.solve(rhs).data

            # z-update: soft-thresholding + optional box projection
            z_old = z
            z = self._project_z([x[i] + u[i] for i in range(n)], thresh)

            # dual variable update
            r_vec = [x[i] - z[i] for i in range(n)]
            u = [u[i] + r_vec[i] for i in range(n)]

            r_norm = _norm2(r_vec)
            s_norm = self.rho * _norm2([z[i] - z_old[i] for i in range(n)])
            eps_pri = sqrt_n * self.tol_abs + self.tol_rel * max(_norm2(x), _norm2(z))
            eps_dual = sqrt_n * self.tol_abs + self.tol_rel * self.rho * _norm2(u)

            f_val = self._objective(z)
            self.history.append({
                "iter": k, "f": f_val, "r_norm": r_norm, "s_norm": s_norm,
                "eps_pri": eps_pri, "eps_dual": eps_dual,
            })
            if r_norm <= eps_pri and s_norm <= eps_dual:
                return Vector(z), f_val

        raise ConvergenceError("ADMM did not converge within max_iter")

    def trace(self, print_output: bool = True):
        if print_output:
            if not self.history:
                print("No iterations recorded. Run .solve() first.")
                return self.history
            print("ADMM Convergence Trace")
            print(f"{'iter':>6} | {'F(z)':>14} | {'||r||_2':>12} | {'||s||_2':>12}")
            print("-" * 54)
            for row in self.history:
                print(
                    f"{row['iter']:6d} | {row['f']:14.6e} | {row['r_norm']:12.4e} | {row['s_norm']:12.4e}"
                )
        return self.history


# ---------------------------------------------------------------------------
# Global / Stochastic Optimization (Simulated Annealing & Differential Evolution)
# ---------------------------------------------------------------------------


def _validate_box_bounds(bounds: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    if not bounds:
        raise ValueError("bounds must not be empty")
    out = []
    for lo, hi in bounds:
        flo, fhi = float(lo), float(hi)
        if not (math.isfinite(flo) and math.isfinite(fhi)) or flo >= fhi:
            raise ValueError(f"Each bound must satisfy finite lo < hi, got ({lo}, {hi})")
        out.append((flo, fhi))
    return out


class SimulatedAnnealing:
    """Metropolis-Hastings Simulated Annealing for multimodal global optimization.

    Uses a reproducible deterministic RNG (``seed``), geometric cooling
    ``T_{k+1} = cooling * T_k``, adaptive step shrinking, and box bounds.
    """

    def __init__(
        self,
        f: Callable[[Sequence[float]], float],
        bounds: Sequence[Tuple[float, float]],
        x0: Optional[Sequence[float]] = None,
        temp0: float = 10.0,
        cooling: float = 0.995,
        step_scale: float = 0.25,
        max_iter: int = 5000,
        seed: int = 42,
    ):
        self.bounds = _validate_box_bounds(bounds)
        if temp0 <= 0 or not (0.0 < cooling < 1.0) or step_scale <= 0 or max_iter < 1:
            raise ValueError("Invalid SimulatedAnnealing hyperparameters")
        if x0 is not None:
            init = Vector(x0)
            if len(init) != len(self.bounds):
                raise ValueError("x0 dimension must match bounds length")
            self.x0: Optional[Vector] = init
        else:
            self.x0 = None
        self.f = f
        self.temp0 = float(temp0)
        self.cooling = float(cooling)
        self.step_scale = float(step_scale)
        self.max_iter = int(max_iter)
        self.seed = int(seed)
        self.history: List[Dict[str, Any]] = []

    def solve(self) -> Tuple[Vector, float]:
        rng = random.Random(self.seed)
        n = len(self.bounds)
        widths = [hi - lo for lo, hi in self.bounds]
        if self.x0 is not None:
            x = [min(max(self.x0.data[i], self.bounds[i][0]), self.bounds[i][1]) for i in range(n)]
        else:
            x = [rng.uniform(lo, hi) for lo, hi in self.bounds]
        fx = float(self.f(x))
        x_best, f_best = x[:], fx
        temp = self.temp0
        self.history.clear()
        record_stride = max(1, self.max_iter // 100)

        for k in range(self.max_iter):
            scale = self.step_scale * math.sqrt(max(temp / self.temp0, 1e-10))
            cand = []
            for i, (lo, hi) in enumerate(self.bounds):
                val = x[i] + rng.gauss(0.0, scale * widths[i])
                if val < lo:
                    val = lo + (lo - val) % widths[i]
                elif val > hi:
                    val = hi - (val - hi) % widths[i]
                cand.append(min(max(val, lo), hi))
            fc = float(self.f(cand))
            df = fc - fx
            if math.isfinite(fc) and (df <= 0.0 or rng.random() < math.exp(-df / max(temp, 1e-30))):
                x, fx = cand, fc
                if fx < f_best:
                    x_best, f_best = x[:], fx
            if k % record_stride == 0 or k == self.max_iter - 1:
                self.history.append({"iter": k, "temp": temp, "f_curr": fx, "f_best": f_best, "x_best": x_best[:]})
            temp *= self.cooling

        return Vector(x_best), f_best

    def trace(self, print_output: bool = True):
        if print_output:
            if not self.history:
                print("No iterations recorded. Run .solve() first.")
                return self.history
            print("Simulated Annealing Trace")
            print(f"{'iter':>6} | {'temp':>11} | {'f_curr':>14} | {'f_best':>14}")
            print("-" * 55)
            for row in self.history:
                print(
                    f"{row['iter']:6d} | {row['temp']:11.4e} | {row['f_curr']:14.6e} | {row['f_best']:14.6e}"
                )
        return self.history


class DifferentialEvolution:
    """Storn & Price (1997) DE/rand/1/bin global evolutionary minimizer.

    Evolves a population inside box ``bounds`` using differential mutation
    ``v = x_r1 + F * (x_r2 - x_r3)`` and binomial crossover ``CR``. Fully
    deterministic for a given ``seed``.
    """

    def __init__(
        self,
        f: Callable[[Sequence[float]], float],
        bounds: Sequence[Tuple[float, float]],
        pop_size: Optional[int] = None,
        F: float = 0.7,
        CR: float = 0.8,
        tol: float = 1e-7,
        max_iter: int = 500,
        seed: int = 42,
    ):
        self.bounds = _validate_box_bounds(bounds)
        n = len(self.bounds)
        self.pop_size = int(pop_size) if pop_size is not None else max(15, 10 * n)
        if self.pop_size < 4:
            raise ValueError("pop_size must be at least 4")
        if not (0.0 < F <= 2.0) or not (0.0 < CR <= 1.0) or tol <= 0 or max_iter < 1:
            raise ValueError("Invalid DifferentialEvolution hyperparameters")
        self.f = f
        self.F = float(F)
        self.CR = float(CR)
        self.tol = float(tol)
        self.max_iter = int(max_iter)
        self.seed = int(seed)
        self.history: List[Dict[str, Any]] = []

    def solve(self) -> Tuple[Vector, float]:
        rng = random.Random(self.seed)
        n = len(self.bounds)
        pop = [[rng.uniform(lo, hi) for lo, hi in self.bounds] for _ in range(self.pop_size)]
        fvals = [float(self.f(ind)) for ind in pop]
        best_idx = min(range(self.pop_size), key=lambda i: fvals[i])
        self.history.clear()

        for gen in range(self.max_iter):
            for i in range(self.pop_size):
                idxs = [j for j in range(self.pop_size) if j != i]
                r1, r2, r3 = rng.sample(idxs, 3)
                j_rand = rng.randrange(n)
                trial = []
                for j, (lo, hi) in enumerate(self.bounds):
                    if rng.random() < self.CR or j == j_rand:
                        val = pop[r1][j] + self.F * (pop[r2][j] - pop[r3][j])
                        if val < lo or val > hi:
                            val = rng.uniform(lo, hi)
                        trial.append(val)
                    else:
                        trial.append(pop[i][j])
                ft = float(self.f(trial))
                if math.isfinite(ft) and ft <= fvals[i]:
                    pop[i] = trial
                    fvals[i] = ft
                    if ft < fvals[best_idx]:
                        best_idx = i

            mean_f = sum(fvals) / self.pop_size
            std_f = math.sqrt(sum((v - mean_f) ** 2 for v in fvals) / self.pop_size)
            self.history.append({
                "gen": gen, "f_best": fvals[best_idx], "std_f": std_f, "x_best": pop[best_idx][:],
            })
            if std_f <= self.tol * (1.0 + abs(fvals[best_idx])):
                return Vector(pop[best_idx]), fvals[best_idx]

        return Vector(pop[best_idx]), fvals[best_idx]

    def trace(self, print_output: bool = True):
        if print_output:
            if not self.history:
                print("No generations recorded. Run .solve() first.")
                return self.history
            print("Differential Evolution Trace")
            print(f"{'gen':>6} | {'f_best':>14} | {'std(f)':>13}")
            print("-" * 40)
            for row in self.history:
                print(f"{row['gen']:6d} | {row['f_best']:14.6e} | {row['std_f']:13.4e}")
        return self.history
