"""Constrained numerical optimization: box constraints, LP, QP, and nonlinear programming.

Implements:
- Bound-constrained minimization (l <= x <= u):
  :class:`ProjectedGradient`, :class:`ProjectedNewton` (Bertsekas active-set)
- Linear Programming (LP):
  :class:`SimplexLP` (Two-Phase Simplex with Bland's anti-cycling rule),
  :class:`InteriorPointLP` (Mehrotra predictor-corrector primal-dual)
- Quadratic Programming (QP):
  :class:`QuadraticProgram` (KKT direct solver for equality constraints and
  Primal Active-Set QP for inequality constraints)
- General Nonlinear Programming (c_eq(x) = 0, c_ineq(x) >= 0):
  :class:`PenaltyMethod` (Quadratic Penalty),
  :class:`LogBarrier` (Logarithmic Barrier Interior-Point),
  :class:`AugmentedLagrangian` (Powell-Hestenes-Rockafellar ALM),
  :class:`SQP` (Sequential Quadratic Programming with Powell-damped BFGS)
"""

from __future__ import annotations
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
from .exceptions import (
    ConvergenceError,
    DomainError,
    NonSquareMatrixError,
    NotPositiveDefiniteError,
    NotSymmetricError,
    SingularMatrixError,
)
from .linalg import Matrix, Vector
from .optimization import BFGS, _dot, _fd_grad, _fd_hessian, _matvec, _norm2
from .solvers import Cholesky, LUDecomposition
from .utils import EPS


# ---------------------------------------------------------------------------
# Internal Helpers: Box Projection & Constraint Normalization
# ---------------------------------------------------------------------------


def _parse_bounds(
    bounds: Sequence[Tuple[Optional[float], Optional[float]]], n: int
) -> List[Tuple[float, float]]:
    if len(bounds) != n:
        raise ValueError(f"bounds length ({len(bounds)}) must match dimension ({n})")
    parsed: List[Tuple[float, float]] = []
    for lo, hi in bounds:
        flo = -math.inf if lo is None else float(lo)
        fhi = math.inf if hi is None else float(hi)
        if flo > fhi:
            raise ValueError(f"Lower bound {lo} exceeds upper bound {hi}")
        parsed.append((flo, fhi))
    return parsed


def _project_box(x: Sequence[float], bounds: List[Tuple[float, float]]) -> List[float]:
    return [min(max(float(xi), lo), hi) for xi, (lo, hi) in zip(x, bounds)]


def _eval_constraint_vec(
    constraints: Optional[Union[Callable, Sequence[Callable]]], x: List[float]
) -> List[float]:
    if constraints is None:
        return []
    if callable(constraints):
        res = constraints(x)
        if isinstance(res, Vector):
            vals = res.data[:]
        elif isinstance(res, (list, tuple)):
            vals = [float(v) for v in res]
        else:
            vals = [float(res)]
    else:
        vals = [float(fn(x)) for fn in constraints]
    if any(not math.isfinite(v) for v in vals):
        raise DomainError("Constraint function returned a non-finite value")
    return vals


def _fd_jacobian_constraints(
    constraints: Optional[Union[Callable, Sequence[Callable]]], x: List[float]
) -> List[List[float]]:
    """Central finite-difference Jacobian J (m x n) of constraint vector c(x)."""
    c0 = _eval_constraint_vec(constraints, x)
    m = len(c0)
    n = len(x)
    if m == 0:
        return []
    J = [[0.0] * n for _ in range(m)]
    step_scale = EPS ** (1.0 / 3.0)
    for j in range(n):
        h = step_scale * max(1.0, abs(x[j]))
        h = (x[j] + h) - x[j]
        xp = x[:]
        xm = x[:]
        xp[j] += h
        xm[j] -= h
        cp = _eval_constraint_vec(constraints, xp)
        cm = _eval_constraint_vec(constraints, xm)
        for i in range(m):
            J[i][j] = (cp[i] - cm[i]) / (2.0 * h)
    return J


def _to_rows(M: Any) -> List[List[float]]:
    if isinstance(M, Matrix):
        return [row[:] for row in M.data]
    return Matrix(M).data


# ---------------------------------------------------------------------------
# 1. Bound-Constrained Optimization (l <= x <= u)
# ---------------------------------------------------------------------------


class ProjectedGradient:
    """Box-constrained projected gradient descent (l <= x <= u).

    Uses spectral Barzilai-Borwein step sizing safeguarded by Armijo
    backtracking along the projected search arc ``P(x - alpha * g)``
    (Bertsekas, 1999). Stops when the projected-gradient KKT residual
    ``||x - P(x - g)||_2`` reaches ``tol``.
    """

    def __init__(
        self,
        f: Callable[[Sequence[float]], float],
        x0: Sequence[float],
        bounds: Sequence[Tuple[Optional[float], Optional[float]]],
        grad: Optional[Callable[[Sequence[float]], Sequence[float]]] = None,
        tol: float = 1e-8,
        max_iter: int = 5000,
    ):
        init = Vector(x0)
        if len(init) == 0:
            raise ValueError("x0 must not be empty")
        if tol <= 0 or max_iter < 1:
            raise ValueError("Require tol > 0 and max_iter >= 1")
        self.bounds = _parse_bounds(bounds, len(init))
        self.f = f
        self.x0 = Vector(_project_box(init.data, self.bounds))
        self.grad = grad
        self.tol = float(tol)
        self.max_iter = int(max_iter)
        self.history: List[Dict[str, Any]] = []

    def _eval_f(self, x: List[float]) -> float:
        val = float(self.f(x))
        if not math.isfinite(val):
            raise DomainError("Objective function returned a non-finite value")
        return val

    def _eval_g(self, x: List[float]) -> List[float]:
        if self.grad is None:
            g = _fd_grad(self._eval_f, x)
        else:
            g = [float(v) for v in self.grad(x)]
        if any(not math.isfinite(v) for v in g):
            raise DomainError("Gradient returned a non-finite value")
        return g

    def solve(self) -> Tuple[Vector, float]:
        x = self.x0.data[:]
        n = len(x)
        fx = self._eval_f(x)
        g = self._eval_g(x)
        alpha_bb = 1.0
        self.history.clear()

        for k in range(self.max_iter):
            x_unit = _project_box([x[i] - g[i] for i in range(n)], self.bounds)
            pg_norm = _norm2([x[i] - x_unit[i] for i in range(n)])
            active = sum(
                1 for i, (lo, hi) in enumerate(self.bounds)
                if (x[i] <= lo + 1e-12 and g[i] > 0.0) or (x[i] >= hi - 1e-12 and g[i] < 0.0)
            )
            self.history.append({
                "iter": k, "x": x[:], "f": fx, "pg_norm": pg_norm,
                "alpha": alpha_bb, "active": active,
            })
            if pg_norm <= self.tol * (1.0 + abs(fx)):
                return Vector(x), fx

            # Armijo backtracking along projected arc x(alpha) = P(x - alpha * g)
            alpha = alpha_bb
            x_new = x[:]
            f_new = fx
            for _ in range(45):
                cand = _project_box([x[i] - alpha * g[i] for i in range(n)], self.bounds)
                step_vec = [cand[i] - x[i] for i in range(n)]
                slope = _dot(g, step_vec)
                try:
                    fc = self._eval_f(cand)
                except (DomainError, ArithmeticError, ValueError):
                    alpha *= 0.5
                    continue
                if fc <= fx + 1e-4 * slope:
                    x_new, f_new = cand, fc
                    break
                alpha *= 0.5
            else:
                x_new = _project_box([x[i] - alpha * g[i] for i in range(n)], self.bounds)
                f_new = self._eval_f(x_new)

            g_new = self._eval_g(x_new)
            s = [x_new[i] - x[i] for i in range(n)]
            y = [g_new[i] - g[i] for i in range(n)]
            snorm = _norm2(s)
            sy = _dot(s, y)
            alpha_bb = min(max((snorm * snorm) / sy, 1e-6), 1e4) if sy > 0.0 else 1.0

            x, fx, g = x_new, f_new, g_new
            if snorm <= self.tol * (1.0 + _norm2(x)):
                x_u2 = _project_box([x[i] - g[i] for i in range(n)], self.bounds)
                if _norm2([x[i] - x_u2[i] for i in range(n)]) <= max(self.tol, 1e-6) * (1.0 + abs(fx)):
                    return Vector(x), fx

        raise ConvergenceError("ProjectedGradient did not converge within max_iter")

    def trace(self, print_output: bool = True):
        if print_output:
            if not self.history:
                print("No iterations recorded. Run .solve() first.")
                return self.history
            print("Projected Gradient Trace")
            print(f"{'iter':>6} | {'f(x)':>14} | {'||x-P(x-g)||':>13} | {'alpha':>10} | active")
            print("-" * 62)
            for row in self.history:
                print(
                    f"{row['iter']:6d} | {row['f']:14.6e} | {row['pg_norm']:13.6e} | "
                    f"{row['alpha']:10.3e} | {row['active']}"
                )
        return self.history


class ProjectedNewton:
    """Bertsekas (1982) two-metric active-set Projected Newton solver (l <= x <= u).

    Partitions coordinates into binding (active bound with outward gradient)
    and free variables, solves a modified-Cholesky reduced Newton system on
    the free subspace, and applies diagonal scaling on binding coordinates
    followed by projected-arc Armijo backtracking. Achieves quadratic
    convergence once the active face is identified.
    """

    def __init__(
        self,
        f: Callable[[Sequence[float]], float],
        x0: Sequence[float],
        bounds: Sequence[Tuple[Optional[float], Optional[float]]],
        grad: Optional[Callable[[Sequence[float]], Sequence[float]]] = None,
        hess: Optional[Callable[[Sequence[float]], Any]] = None,
        tol: float = 1e-9,
        max_iter: int = 500,
    ):
        init = Vector(x0)
        if len(init) == 0:
            raise ValueError("x0 must not be empty")
        if tol <= 0 or max_iter < 1:
            raise ValueError("Require tol > 0 and max_iter >= 1")
        self.bounds = _parse_bounds(bounds, len(init))
        self.f = f
        self.x0 = Vector(_project_box(init.data, self.bounds))
        self.grad = grad
        self.hess = hess
        self.tol = float(tol)
        self.max_iter = int(max_iter)
        self.history: List[Dict[str, Any]] = []

    def _eval_f(self, x: List[float]) -> float:
        val = float(self.f(x))
        if not math.isfinite(val):
            raise DomainError("Objective function returned a non-finite value")
        return val

    def _eval_g(self, x: List[float]) -> List[float]:
        if self.grad is None:
            g = _fd_grad(self._eval_f, x)
        else:
            g = [float(v) for v in self.grad(x)]
        if any(not math.isfinite(v) for v in g):
            raise DomainError("Gradient returned a non-finite value")
        return g

    def _eval_H(self, x: List[float]) -> List[List[float]]:
        if self.hess is None:
            return _fd_hessian(self._eval_f, self.grad, x).data
        return _to_rows(self.hess(x))

    def _solve_modified_sub(self, H_sub: List[List[float]], g_sub: List[float]) -> List[float]:
        m = len(g_sub)
        neg_g = Vector([-v for v in g_sub])
        min_diag = min(H_sub[i][i] for i in range(m))
        tau = 0.0 if min_diag > 0.0 else (-min_diag + 1e-3)
        for _ in range(30):
            M = Matrix([
                [H_sub[i][j] + (tau if i == j else 0.0) for j in range(m)]
                for i in range(m)
            ])
            try:
                p = Cholesky(M).solve(neg_g).data
                if _dot(g_sub, p) < 0.0:
                    return p
            except NotPositiveDefiniteError:
                pass
            tau = max(2.0 * tau, 1e-3)
        return [-v for v in g_sub]

    def solve(self) -> Tuple[Vector, float]:
        x = self.x0.data[:]
        n = len(x)
        fx = self._eval_f(x)
        g = self._eval_g(x)
        self.history.clear()

        for k in range(self.max_iter):
            x_unit = _project_box([x[i] - g[i] for i in range(n)], self.bounds)
            pg_norm = _norm2([x[i] - x_unit[i] for i in range(n)])
            eps_k = min(1e-6, pg_norm)

            binding = []
            free = []
            for i, (lo, hi) in enumerate(self.bounds):
                if (x[i] <= lo + eps_k and g[i] > 0.0) or (x[i] >= hi - eps_k and g[i] < 0.0):
                    binding.append(i)
                else:
                    free.append(i)

            if pg_norm <= self.tol * (1.0 + abs(fx)):
                self.history.append({
                    "iter": k, "x": x[:], "f": fx, "pg_norm": pg_norm,
                    "alpha": 0.0, "active": len(binding),
                })
                return Vector(x), fx

            H = self._eval_H(x)
            p = [0.0] * n
            if free:
                H_ff = [[H[i][j] for j in free] for i in free]
                g_f = [g[i] for i in free]
                p_f = self._solve_modified_sub(H_ff, g_f)
                for idx, coord in enumerate(free):
                    p[coord] = p_f[idx]
            for i in binding:
                diag_i = H[i][i] if H[i][i] > 1e-6 else 1.0
                p[i] = -g[i] / diag_i

            # Projected-arc Armijo backtracking (Bertsekas 1982)
            alpha = 1.0
            x_new = x[:]
            f_new = fx
            for _ in range(45):
                cand = _project_box([x[i] + alpha * p[i] for i in range(n)], self.bounds)
                step_vec = [cand[i] - x[i] for i in range(n)]
                slope = _dot(g, step_vec)
                try:
                    fc = self._eval_f(cand)
                except (DomainError, ArithmeticError, ValueError):
                    alpha *= 0.5
                    continue
                if slope >= 0.0:
                    # Safeguard to projected steepest descent if numerical noise flips slope
                    cand_sd = _project_box([x[i] - alpha * g[i] for i in range(n)], self.bounds)
                    sd_vec = [cand_sd[i] - x[i] for i in range(n)]
                    fc_sd = self._eval_f(cand_sd)
                    if fc_sd <= fx + 1e-4 * _dot(g, sd_vec):
                        x_new, f_new = cand_sd, fc_sd
                        break
                elif fc <= fx + 1e-4 * slope:
                    x_new, f_new = cand, fc
                    break
                alpha *= 0.5
            else:
                x_new = _project_box([x[i] + alpha * p[i] for i in range(n)], self.bounds)
                f_new = self._eval_f(x_new)

            snorm = _norm2([x_new[i] - x[i] for i in range(n)])
            x, fx = x_new, f_new
            g = self._eval_g(x)
            x_u2 = _project_box([x[i] - g[i] for i in range(n)], self.bounds)
            pg_new = _norm2([x[i] - x_u2[i] for i in range(n)])
            self.history.append({
                "iter": k, "x": x[:], "f": fx, "pg_norm": pg_new,
                "alpha": alpha, "active": len(binding),
            })
            if pg_new <= self.tol * (1.0 + abs(fx)) or (
                snorm <= self.tol * (1.0 + _norm2(x)) and pg_new <= max(self.tol, 1e-6) * (1.0 + abs(fx))
            ):
                return Vector(x), fx

        raise ConvergenceError("ProjectedNewton did not converge within max_iter")

    def trace(self, print_output: bool = True):
        if print_output:
            if not self.history:
                print("No iterations recorded. Run .solve() first.")
                return self.history
            print("Projected Newton Trace")
            print(f"{'iter':>6} | {'f(x)':>14} | {'||x-P(x-g)||':>13} | {'alpha':>10} | active")
            print("-" * 62)
            for row in self.history:
                print(
                    f"{row['iter']:6d} | {row['f']:14.6e} | {row['pg_norm']:13.6e} | "
                    f"{row['alpha']:10.3e} | {row['active']}"
                )
        return self.history


# ---------------------------------------------------------------------------
# 2. Linear Programming (Two-Phase Simplex & Mehrotra Interior-Point)
# ---------------------------------------------------------------------------


def _simplex_pivot(tab: List[List[float]], basis: List[int], row_p: int, col_p: int) -> None:
    """In-place Gauss-Jordan pivot on simplex tableau."""
    piv = tab[row_p][col_p]
    ncols = len(tab[0])
    for j in range(ncols):
        tab[row_p][j] /= piv
    for i in range(len(tab)):
        if i == row_p:
            continue
        factor = tab[i][col_p]
        if factor != 0.0:
            row_i = tab[i]
            row_r = tab[row_p]
            for j in range(ncols):
                row_i[j] -= factor * row_r[j]
    basis[row_p] = col_p


class SimplexLP:
    """Two-Phase Simplex solver for Linear Programming with Bland's rule.

    Solves::

        min   c^T x
        s.t.  A_ub x <= b_ub
              A_eq x  = b_eq
              lo_i <= x_i <= hi_i   (defaults to x >= 0)

    Uses Phase I artificial variables to locate an initial basic feasible
    solution (detecting infeasibility) and Bland's anti-cycling pivot rule
    in both phases (detecting unboundedness).
    """

    def __init__(
        self,
        c: Sequence[float],
        A_ub: Optional[Any] = None,
        b_ub: Optional[Sequence[float]] = None,
        A_eq: Optional[Any] = None,
        b_eq: Optional[Sequence[float]] = None,
        bounds: Optional[Sequence[Tuple[Optional[float], Optional[float]]]] = None,
        tol: float = 1e-10,
        max_iter: int = 1000,
    ):
        c_vec = Vector(c)
        n = len(c_vec)
        if n == 0:
            raise ValueError("Objective vector c must not be empty")
        if tol <= 0 or max_iter < 1:
            raise ValueError("Require tol > 0 and max_iter >= 1")

        self.c = c_vec
        self.n = n
        self.A_ub = _to_rows(A_ub) if A_ub is not None else []
        self.b_ub = [float(v) for v in b_ub] if b_ub is not None else []
        self.A_eq = _to_rows(A_eq) if A_eq is not None else []
        self.b_eq = [float(v) for v in b_eq] if b_eq is not None else []

        if len(self.A_ub) != len(self.b_ub):
            raise ValueError("A_ub row count must match b_ub length")
        if len(self.A_eq) != len(self.b_eq):
            raise ValueError("A_eq row count must match b_eq length")
        for row in self.A_ub + self.A_eq:
            if len(row) != n:
                raise ValueError(f"Constraint row length ({len(row)}) does not match len(c) ({n})")

        if bounds is None:
            self.bounds: List[Tuple[float, float]] = [(0.0, math.inf) for _ in range(n)]
        else:
            self.bounds = _parse_bounds(bounds, n)

        self.tol = float(tol)
        self.max_iter = int(max_iter)
        self.history: List[Dict[str, Any]] = []
        self.duals_ub: Optional[Vector] = None
        self.duals_eq: Optional[Vector] = None

    def _run_phase(
        self, tab: List[List[float]], basis: List[int], n_vars: int, phase_name: str
    ) -> None:
        m = len(basis)
        obj_row = m
        pivots = 0
        while pivots < self.max_iter:
            # Bland's rule: smallest index with reduced cost < -tol
            enter = -1
            for j in range(n_vars):
                if tab[obj_row][j] < -self.tol:
                    enter = j
                    break
            if enter == -1:
                return

            # Minimum ratio test with Bland tie-breaking (smallest basic variable index)
            leave = -1
            best_ratio = math.inf
            for i in range(m):
                a_ij = tab[i][enter]
                if a_ij > self.tol:
                    ratio = tab[i][n_vars] / a_ij
                    if ratio < best_ratio - self.tol or (
                        abs(ratio - best_ratio) <= self.tol
                        and (leave == -1 or basis[i] < basis[leave])
                    ):
                        best_ratio = ratio
                        leave = i
            if leave == -1:
                raise DomainError("Linear program is unbounded")

            _simplex_pivot(tab, basis, leave, enter)
            pivots += 1
            self.history.append({
                "phase": phase_name,
                "iter": len(self.history),
                "enter": enter,
                "leave": leave,
                "obj": -tab[obj_row][n_vars],
            })
        raise ConvergenceError(f"SimplexLP did not converge in {phase_name} within max_iter")

    def solve(self) -> Tuple[Vector, float]:
        # Transform variables into non-negative variables y >= 0:
        #   finite lo: x_j = lo + y_j, optional upper bound y_j <= hi - lo
        #   only finite hi: x_j = hi - y_j
        #   free (-inf, +inf): x_j = y_j+ - y_j-
        var_map: List[Tuple[str, float, int, Optional[int]]] = []
        c_std: List[float] = []
        c_shift = 0.0
        extra_ub_rows: List[Tuple[List[float], float]] = []

        col_idx = 0
        for j, (lo, hi) in enumerate(self.bounds):
            cj = self.c.data[j]
            if math.isfinite(lo):
                var_map.append(("shift_lo", lo, col_idx, None))
                c_std.append(cj)
                c_shift += cj * lo
                if math.isfinite(hi):
                    row_u = [0.0] * (col_idx + 1)
                    row_u[col_idx] = 1.0
                    extra_ub_rows.append((row_u, hi - lo))
                col_idx += 1
            elif math.isfinite(hi):
                var_map.append(("shift_hi", hi, col_idx, None))
                c_std.append(-cj)
                c_shift += cj * hi
                col_idx += 1
            else:
                var_map.append(("free", 0.0, col_idx, col_idx + 1))
                c_std.append(cj)
                c_std.append(-cj)
                col_idx += 2

        n_dec = col_idx

        def transform_row(orig_row: List[float], rhs: float) -> Tuple[List[float], float]:
            new_row = [0.0] * n_dec
            new_rhs = rhs
            for j, (kind, shift, idx1, idx2) in enumerate(var_map):
                a = orig_row[j]
                if kind == "shift_lo":
                    new_row[idx1] += a
                    new_rhs -= a * shift
                elif kind == "shift_hi":
                    new_row[idx1] -= a
                    new_rhs -= a * shift
                else:
                    new_row[idx1] += a
                    new_row[idx2] -= a  # type: ignore[index]
            return new_row, new_rhs

        # Assemble canonical constraints (row, rhs, sense in {'<=', '>=', '='}, orig_tag)
        # orig_tag tracks original constraint index for dual recovery
        constraints: List[Tuple[List[float], float, str, Tuple[str, int, float]]] = []
        for idx, (row, rhs) in enumerate(zip(self.A_ub, self.b_ub)):
            tr, tb = transform_row(row, rhs)
            if tb < 0.0:
                constraints.append(([-v for v in tr], -tb, ">=", ("ub", idx, -1.0)))
            else:
                constraints.append((tr, tb, "<=", ("ub", idx, 1.0)))

        for row_u, rhs_u in extra_ub_rows:
            padded = row_u + [0.0] * (n_dec - len(row_u))
            constraints.append((padded, rhs_u, "<=", ("bound", -1, 1.0)))

        for idx, (row, rhs) in enumerate(zip(self.A_eq, self.b_eq)):
            tr, tb = transform_row(row, rhs)
            if tb < 0.0:
                constraints.append(([-v for v in tr], -tb, "=", ("eq", idx, -1.0)))
            else:
                constraints.append((tr, tb, "=", ("eq", idx, 1.0)))

        if not constraints:
            # No constraints at all: check if unbounded
            for j, cj in enumerate(c_std):
                if cj < -self.tol:
                    raise DomainError("Linear program is unbounded")
            y = [0.0] * n_dec
            x = self._recover_x(var_map, y)
            self.duals_ub = Vector([])
            self.duals_eq = Vector([])
            return Vector(x), _dot(self.c.data, x)

        m = len(constraints)
        # Count slack/surplus and artificial columns
        n_slack = sum(1 for _, _, s, _ in constraints if s in ("<=", ">="))
        n_art = sum(1 for _, _, s, _ in constraints if s in (">=", "="))
        n_real = n_dec + n_slack
        n_total = n_real + n_art

        tab = [[0.0] * (n_total + 1) for _ in range(m + 1)]
        basis = [-1] * m
        slack_col = n_dec
        art_col = n_real
        art_cols: List[int] = []
        slack_info: List[Tuple[int, Tuple[str, int, float]]] = []

        for i, (row, rhs, sense, tag) in enumerate(constraints):
            for j in range(n_dec):
                tab[i][j] = row[j]
            tab[i][n_total] = rhs
            if sense == "<=":
                tab[i][slack_col] = 1.0
                basis[i] = slack_col
                slack_info.append((slack_col, tag))
                slack_col += 1
            elif sense == ">=":
                tab[i][slack_col] = -1.0
                slack_info.append((slack_col, tag))
                slack_col += 1
                tab[i][art_col] = 1.0
                basis[i] = art_col
                art_cols.append(art_col)
                art_col += 1
            else:  # '='
                tab[i][art_col] = 1.0
                basis[i] = art_col
                art_cols.append(art_col)
                art_col += 1

        self.history.clear()

        # Phase I: minimize sum of artificial variables if any exist
        if art_cols:
            for j in art_cols:
                tab[m][j] = 1.0
            for i in range(m):
                if basis[i] >= n_real:
                    for j in range(n_total + 1):
                        tab[m][j] -= tab[i][j]

            self._run_phase(tab, basis, n_total, "Phase I")
            rhs_scale = 1.0 + _norm2([rhs for _, rhs, _, _ in constraints])
            if -tab[m][n_total] > self.tol * rhs_scale:
                raise DomainError("Linear program is infeasible")

            # Drive degenerate zero artificial variables out of basis
            keep_rows = [True] * m
            for i in range(m):
                if basis[i] >= n_real:
                    pivoted = False
                    for j in range(n_real):
                        if abs(tab[i][j]) > self.tol:
                            _simplex_pivot(tab, basis, i, j)
                            pivoted = True
                            break
                    if not pivoted:
                        keep_rows[i] = False

            # Drop artificial columns and redundant zero rows
            new_tab: List[List[float]] = []
            new_basis: List[int] = []
            for i in range(m):
                if keep_rows[i]:
                    new_tab.append(tab[i][:n_real] + [tab[i][n_total]])
                    new_basis.append(basis[i])
            new_tab.append([0.0] * (n_real + 1))
            tab = new_tab
            basis = new_basis
            m = len(basis)
        else:
            # No artificials: tableau already has n_total == n_real columns
            pass

        # Phase II: set original objective row and eliminate basic variables
        tab[m] = [0.0] * (n_real + 1)
        for j in range(n_dec):
            tab[m][j] = c_std[j]
        for i in range(m):
            bcol = basis[i]
            cb = tab[m][bcol]
            if cb != 0.0:
                for j in range(n_real + 1):
                    tab[m][j] -= cb * tab[i][j]

        self._run_phase(tab, basis, n_real, "Phase II")

        # Extract primal solution
        y = [0.0] * n_real
        for i, bcol in enumerate(basis):
            if bcol < n_real:
                y[bcol] = max(0.0, tab[i][n_real])

        x = self._recover_x(var_map, y[:n_dec])
        obj = _dot(self.c.data, x)

        # Recover inequality duals from slack reduced costs (for A_ub x <= b_ub)
        duals_ub = [0.0] * len(self.b_ub)
        for scol, (kind, orig_idx, sign) in slack_info:
            if kind == "ub" and orig_idx >= 0:
                duals_ub[orig_idx] = max(0.0, sign * tab[m][scol])
        self.duals_ub = Vector(duals_ub)
        self.duals_eq = Vector([0.0] * len(self.b_eq))
        return Vector(x), obj

    @staticmethod
    def _recover_x(
        var_map: List[Tuple[str, float, int, Optional[int]]], y: List[float]
    ) -> List[float]:
        x: List[float] = []
        for kind, shift, idx1, idx2 in var_map:
            if kind == "shift_lo":
                x.append(shift + y[idx1])
            elif kind == "shift_hi":
                x.append(shift - y[idx1])
            else:
                x.append(y[idx1] - y[idx2])  # type: ignore[index]
        return x

    def trace(self, print_output: bool = True):
        if print_output:
            if not self.history:
                print("No pivots recorded. Run .solve() first.")
                return self.history
            print("Two-Phase Simplex Trace")
            print(f"{'step':>6} | {'phase':>8} | {'enter':>6} | {'leave':>6} | {'objective':>14}")
            print("-" * 52)
            for row in self.history:
                print(
                    f"{row['iter']:6d} | {row['phase']:>8} | {row['enter']:6d} | "
                    f"{row['leave']:6d} | {row['obj']:14.6e}"
                )
        return self.history


class InteriorPointLP:
    """Mehrotra Predictor-Corrector Primal-Dual Interior-Point LP solver.

    Solves standard-form linear programs (Nocedal & Wright, Algorithm 14.3)::

        min   c^T x
        s.t.  A_eq x  = b_eq
              A_ub x <= b_ub
              x >= 0

    Inequalities ``A_ub x <= b_ub`` are automatically converted to equality
    constraints via non-negative slack variables. Tracks primal feasibility,
    dual feasibility, and complementarity gap ``mu = x^T s / n`` in ``.history``.
    """

    def __init__(
        self,
        c: Sequence[float],
        A_eq: Optional[Any] = None,
        b_eq: Optional[Sequence[float]] = None,
        A_ub: Optional[Any] = None,
        b_ub: Optional[Sequence[float]] = None,
        tol: float = 1e-10,
        max_iter: int = 200,
    ):
        c_vec = Vector(c)
        n = len(c_vec)
        if n == 0:
            raise ValueError("Objective vector c must not be empty")
        if tol <= 0 or max_iter < 1:
            raise ValueError("Require tol > 0 and max_iter >= 1")
        Aeq = _to_rows(A_eq) if A_eq is not None else []
        beq = [float(v) for v in b_eq] if b_eq is not None else []
        Aub = _to_rows(A_ub) if A_ub is not None else []
        bub = [float(v) for v in b_ub] if b_ub is not None else []
        if len(Aeq) != len(beq) or len(Aub) != len(bub):
            raise ValueError("Constraint matrix rows must match RHS length")
        if not Aeq and not Aub:
            raise ValueError("Provide at least one equality or inequality constraint")
        for row in Aeq + Aub:
            if len(row) != n:
                raise ValueError("Constraint width does not match len(c)")

        self.n_orig = n
        self.c_orig = c_vec.data[:]
        m_ub = len(Aub)
        n_std = n + m_ub
        c_std = c_vec.data[:] + [0.0] * m_ub
        A_std: List[List[float]] = []
        b_std: List[float] = []
        for row, rhs in zip(Aeq, beq):
            A_std.append(row[:] + [0.0] * m_ub)
            b_std.append(rhs)
        for idx, (row, rhs) in enumerate(zip(Aub, bub)):
            srow = row[:] + [0.0] * m_ub
            srow[n + idx] = 1.0
            A_std.append(srow)
            b_std.append(rhs)

        self.A = Matrix(A_std)
        self.b = Vector(b_std)
        self.c = Vector(c_std)
        self.tol = float(tol)
        self.max_iter = int(max_iter)
        self.history: List[Dict[str, Any]] = []
        self.y: Optional[Vector] = None
        self.s: Optional[Vector] = None

    def _solve_normal_system(
        self, A_rows: List[List[float]], d2: List[float], rhs: List[float]
    ) -> List[float]:
        """Solve (A D^2 A^T) dy = rhs using Cholesky with gentle regularization."""
        m = len(A_rows)
        n = len(d2)
        M = [[0.0] * m for _ in range(m)]
        for i in range(m):
            ri = A_rows[i]
            for j in range(i, m):
                rj = A_rows[j]
                val = sum(ri[k] * d2[k] * rj[k] for k in range(n))
                M[i][j] = M[j][i] = val
        scale = max(max(abs(v) for v in row) for row in M) if m > 0 else 1.0
        reg = 0.0
        rhs_vec = Vector(rhs)
        for _ in range(8):
            M_try = Matrix([
                [M[i][j] + (reg if i == j else 0.0) for j in range(m)]
                for i in range(m)
            ])
            try:
                return Cholesky(M_try).solve(rhs_vec).data
            except NotPositiveDefiniteError:
                reg = 1e-13 * max(scale, 1.0) if reg == 0.0 else reg * 100.0
        return LUDecomposition(Matrix(M)).solve(rhs_vec).data

    @staticmethod
    def _max_step(v: List[float], dv: List[float]) -> float:
        alpha = 1.0
        for vi, dvi in zip(v, dv):
            if dvi < 0.0:
                ratio = -vi / dvi
                if ratio < alpha:
                    alpha = ratio
        return max(0.0, alpha)

    def solve(self) -> Tuple[Vector, float]:
        A_rows = self.A.data
        m, n = self.A.m, self.A.n
        b = self.b.data
        c = self.c.data

        def Atv(v: List[float]) -> List[float]:
            return [sum(A_rows[i][j] * v[i] for i in range(m)) for j in range(n)]

        # Mehrotra (1992) starting point heuristic (Nocedal & Wright eq. 14.40)
        ones = [1.0] * n
        y_tilde = self._solve_normal_system(A_rows, ones, b)
        x = Atv(y_tilde)
        Ab_c = [sum(A_rows[i][j] * c[j] for j in range(n)) for i in range(m)]
        y = self._solve_normal_system(A_rows, ones, Ab_c)
        Aty = Atv(y)
        s = [c[j] - Aty[j] for j in range(n)]

        dx = max(-1.5 * min(x), 0.0)
        ds = max(-1.5 * min(s), 0.0)
        x = [xi + dx for xi in x]
        s = [si + ds for si in s]
        xs = _dot(x, s)
        sum_x = sum(x)
        sum_s = sum(s)
        dx_hat = 0.5 * xs / sum_s if sum_s > 0.0 else 1.0
        ds_hat = 0.5 * xs / sum_x if sum_x > 0.0 else 1.0
        x = [max(xi + dx_hat, 1.0) for xi in x]
        s = [max(si + ds_hat, 1.0) for si in s]

        norm_b = _norm2(b)
        norm_c = _norm2(c)
        self.history.clear()

        for k in range(self.max_iter):
            Ax = [sum(A_rows[i][j] * x[j] for j in range(n)) for i in range(m)]
            Aty = Atv(y)
            rb = [Ax[i] - b[i] for i in range(m)]
            rc = [Aty[j] + s[j] - c[j] for j in range(n)]
            mu = _dot(x, s) / n
            p_res = _norm2(rb) / (1.0 + norm_b)
            d_res = _norm2(rc) / (1.0 + norm_c)
            obj = _dot(c, x)

            self.history.append({
                "iter": k, "obj": obj, "primal_res": p_res, "dual_res": d_res, "mu": mu,
            })
            if p_res <= self.tol and d_res <= self.tol and mu <= self.tol * (1.0 + abs(obj)):
                self.y = Vector(y)
                self.s = Vector(s[: self.n_orig])
                return Vector(x[: self.n_orig]), _dot(self.c_orig, x[: self.n_orig])

            if mu > 1e14 or not math.isfinite(mu):
                raise DomainError("Linear program appears infeasible or unbounded")

            d2 = [x[j] / s[j] for j in range(n)]

            # Affine-scaling predictor direction:
            # A dx = -rb, A^T dy + ds = -rc, S dx + X ds = -X S e
            # => A D^2 A^T dy = -rb + A (x - D^2 rc)
            rhs_aff = [
                -rb[i] + sum(A_rows[i][j] * (x[j] - d2[j] * rc[j]) for j in range(n))
                for i in range(m)
            ]
            dy_aff = self._solve_normal_system(A_rows, d2, rhs_aff)
            At_dy_aff = Atv(dy_aff)
            ds_aff = [-rc[j] - At_dy_aff[j] for j in range(n)]
            dx_aff = [-x[j] - d2[j] * ds_aff[j] for j in range(n)]

            alpha_p_aff = self._max_step(x, dx_aff)
            alpha_d_aff = self._max_step(s, ds_aff)
            mu_aff = sum(
                (x[j] + alpha_p_aff * dx_aff[j]) * (s[j] + alpha_d_aff * ds_aff[j])
                for j in range(n)
            ) / n
            sigma = min(max((mu_aff / mu) ** 3, 0.0), 1.0) if mu > 0.0 else 0.0

            # Mehrotra corrector + centering direction:
            # S dx + X ds = -X S e - dx_aff * ds_aff + sigma * mu * e  =: -r_xs
            # => dx = -S^{-1} r_xs - D^2 ds = -S^{-1} r_xs + D^2 rc + D^2 A^T dy
            # => A D^2 A^T dy = -rb + A (S^{-1} r_xs - D^2 rc)
            r_xs = [x[j] * s[j] + dx_aff[j] * ds_aff[j] - sigma * mu for j in range(n)]
            rhs_cor = [
                -rb[i] + sum(A_rows[i][j] * (r_xs[j] / s[j] - d2[j] * rc[j]) for j in range(n))
                for i in range(m)
            ]
            dy = self._solve_normal_system(A_rows, d2, rhs_cor)
            At_dy = Atv(dy)
            ds = [-rc[j] - At_dy[j] for j in range(n)]
            dx_step = [-r_xs[j] / s[j] - d2[j] * ds[j] for j in range(n)]

            tau = 0.995
            alpha_p = min(1.0, tau * self._max_step(x, dx_step))
            alpha_d = min(1.0, tau * self._max_step(s, ds))

            x = [max(x[j] + alpha_p * dx_step[j], 1e-30) for j in range(n)]
            y = [y[i] + alpha_d * dy[i] for i in range(m)]
            s = [max(s[j] + alpha_d * ds[j], 1e-30) for j in range(n)]

        raise ConvergenceError("InteriorPointLP did not converge within max_iter")

    def trace(self, print_output: bool = True):
        if print_output:
            if not self.history:
                print("No iterations recorded. Run .solve() first.")
                return self.history
            print("Interior-Point LP (Mehrotra) Trace")
            print(f"{'iter':>6} | {'c^T x':>14} | {'primal_res':>11} | {'dual_res':>11} | {'mu (gap)':>11}")
            print("-" * 66)
            for row in self.history:
                print(
                    f"{row['iter']:6d} | {row['obj']:14.6e} | {row['primal_res']:11.3e} | "
                    f"{row['dual_res']:11.3e} | {row['mu']:11.3e}"
                )
        return self.history


# ---------------------------------------------------------------------------
# 3. Quadratic Programming (Equality KKT & Primal Active-Set QP)
# ---------------------------------------------------------------------------


class QuadraticProgram:
    """Convex Quadratic Programming solver (Nocedal & Wright, Ch. 16).

    Solves::

        min   0.5 * x^T Q x + c^T x
        s.t.  A_eq x  = b_eq
              A_ub x <= b_ub

    - For equality-only QPs, directly solves the KKT block system via LU
      factorization with partial pivoting.
    - For inequality-constrained QPs, runs the Primal Active-Set method
      (Algorithm 16.3), automatically locating a feasible starting point
      via Phase-I :class:`SimplexLP` when ``x0`` is omitted or infeasible.
    """

    def __init__(
        self,
        Q: Any,
        c: Sequence[float],
        A_eq: Optional[Any] = None,
        b_eq: Optional[Sequence[float]] = None,
        A_ub: Optional[Any] = None,
        b_ub: Optional[Sequence[float]] = None,
        x0: Optional[Sequence[float]] = None,
        tol: float = 1e-10,
        max_iter: int = 500,
    ):
        Q_mat = Q if isinstance(Q, Matrix) else Matrix(Q)
        if not Q_mat.is_square():
            raise NonSquareMatrixError("Hessian Q must be square")
        n = Q_mat.n
        scale = max((abs(v) for row in Q_mat.data for v in row), default=0.0)
        for i in range(n):
            for j in range(i + 1, n):
                if abs(Q_mat.data[i][j] - Q_mat.data[j][i]) > 1e-10 * max(scale, 1.0):
                    raise NotSymmetricError("Hessian Q must be symmetric")
        c_vec = Vector(c)
        if len(c_vec) != n:
            raise ValueError(f"c length ({len(c_vec)}) must match Q dimension ({n})")

        Aeq = _to_rows(A_eq) if A_eq is not None else []
        beq = [float(v) for v in b_eq] if b_eq is not None else []
        Aub = _to_rows(A_ub) if A_ub is not None else []
        bub = [float(v) for v in b_ub] if b_ub is not None else []
        if len(Aeq) != len(beq) or len(Aub) != len(bub):
            raise ValueError("Constraint matrix rows must match RHS length")
        for row in Aeq + Aub:
            if len(row) != n:
                raise ValueError("Constraint width must match Q dimension")

        self.Q = Q_mat
        self.c = c_vec
        self.n = n
        self.A_eq = Aeq
        self.b_eq = beq
        self.A_ub = Aub
        self.b_ub = bub
        self.x0 = Vector(x0) if x0 is not None else None
        self.tol = float(tol)
        self.max_iter = int(max_iter)
        self.history: List[Dict[str, Any]] = []
        self.multipliers_eq: Optional[Vector] = None
        self.multipliers_ub: Optional[Vector] = None
        self.working_set: List[int] = []

    def _obj(self, x: List[float]) -> float:
        Qx = _matvec(self.Q.data, x)
        return 0.5 * _dot(x, Qx) + _dot(self.c.data, x)

    def _solve_kkt(
        self, g_rhs: List[float], A_act: List[List[float]], b_rhs: List[float]
    ) -> Tuple[List[float], List[float]]:
        """Solve [[Q, A^T], [A, 0]] [p; lam] = [-g_rhs; b_rhs]."""
        n = self.n
        m = len(A_act)
        if m == 0:
            neg_g = Vector([-v for v in g_rhs])
            try:
                p = Cholesky(self.Q).solve(neg_g).data
            except NotPositiveDefiniteError:
                p = LUDecomposition(self.Q).solve(neg_g).data
            return p, []
        dim = n + m
        K = [[0.0] * dim for _ in range(dim)]
        for i in range(n):
            for j in range(n):
                K[i][j] = self.Q.data[i][j]
        for r in range(m):
            ar = A_act[r]
            for j in range(n):
                K[n + r][j] = ar[j]
                K[j][n + r] = ar[j]
        rhs = Vector([-v for v in g_rhs] + b_rhs)
        sol = LUDecomposition(Matrix(K)).solve(rhs).data
        return sol[:n], sol[n:]

    def _is_feasible(self, x: List[float]) -> bool:
        for row, rhs in zip(self.A_eq, self.b_eq):
            if abs(_dot(row, x) - rhs) > 1e-8 * (1.0 + abs(rhs)):
                return False
        for row, rhs in zip(self.A_ub, self.b_ub):
            if _dot(row, x) - rhs > 1e-8 * (1.0 + abs(rhs)):
                return False
        return True

    def _find_feasible_start(self) -> List[float]:
        """Solve Phase-I feasibility LP: min s >= 0 s.t. A_eq x = b_eq, A_ub x - s <= b_ub."""
        n = self.n
        c_lp = [0.0] * n + [1.0]
        A_ub_lp = [row[:] + [-1.0] for row in self.A_ub]
        b_ub_lp = self.b_ub[:]
        A_eq_lp = [row[:] + [0.0] for row in self.A_eq] if self.A_eq else None
        b_eq_lp = self.b_eq[:] if self.A_eq else None
        bounds_lp: List[Tuple[Optional[float], Optional[float]]] = [(None, None)] * n + [(0.0, None)]
        sol, s_min = SimplexLP(
            c_lp, A_ub=A_ub_lp, b_ub=b_ub_lp, A_eq=A_eq_lp, b_eq=b_eq_lp,
            bounds=bounds_lp, tol=self.tol, max_iter=1000,
        ).solve()
        if s_min > 1e-7:
            raise DomainError("Quadratic program constraints are infeasible")
        return sol.data[:n]

    def _row_is_independent(self, rows: List[List[float]], cand: List[float]) -> bool:
        """Check if candidate row is linearly independent of existing active rows via MGS."""
        v = cand[:]
        v0_norm = _norm2(v)
        if v0_norm <= EPS:
            return False
        basis: List[List[float]] = []
        for r in rows:
            u = r[:]
            for q in basis:
                proj = _dot(q, u)
                u = [ui - proj * qi for ui, qi in zip(u, q)]
            un = _norm2(u)
            if un > 1e-12:
                basis.append([ui / un for ui in u])
        for q in basis:
            proj = _dot(q, v)
            v = [vi - proj * qi for vi, qi in zip(v, q)]
        return _norm2(v) > 1e-10 * v0_norm

    def solve(self) -> Tuple[Vector, float]:
        self.history.clear()
        m_eq = len(self.A_eq)
        m_ub = len(self.A_ub)

        # Equality-only or unconstrained QP: single KKT solve
        if m_ub == 0:
            x, lam_eq = self._solve_kkt(self.c.data, self.A_eq, self.b_eq)
            obj = self._obj(x)
            self.multipliers_eq = Vector(lam_eq)
            self.multipliers_ub = Vector([])
            self.working_set = []
            self.history.append({"iter": 0, "f": obj, "step_norm": 0.0, "alpha": 1.0, "active": m_eq})
            return Vector(x), obj

        # Active-Set QP (Algorithm 16.3)
        if self.x0 is not None and self._is_feasible(self.x0.data):
            x = self.x0.data[:]
        else:
            x = self._find_feasible_start()

        # Initialize working set with linearly independent active inequalities at x
        W: List[int] = []
        act_rows = [r[:] for r in self.A_eq]
        for idx, (row, rhs) in enumerate(zip(self.A_ub, self.b_ub)):
            if abs(_dot(row, x) - rhs) <= 1e-9 * (1.0 + abs(rhs)):
                if self._row_is_independent(act_rows, row):
                    W.append(idx)
                    act_rows.append(row[:])

        for k in range(self.max_iter):
            g = [_dot(self.Q.data[i], x) + self.c.data[i] for i in range(self.n)]
            A_W = [r[:] for r in self.A_eq] + [self.A_ub[idx][:] for idx in W]
            try:
                p, lam = self._solve_kkt(g, A_W, [0.0] * len(A_W))
            except SingularMatrixError:
                # Drop last added inequality from working set if degeneracy occurs
                if W:
                    W.pop()
                    continue
                raise

            pnorm = _norm2(p)
            obj = self._obj(x)
            if pnorm <= self.tol * (1.0 + _norm2(x)):
                lam_eq = lam[:m_eq]
                lam_W = lam[m_eq:]
                self.history.append({
                    "iter": k, "f": obj, "step_norm": pnorm, "alpha": 0.0, "active": len(W),
                })
                # For A_ub x <= b_ub, dual feasibility requires lam_i >= 0
                min_lam = 0.0
                drop_pos = -1
                for pos, lv in enumerate(lam_W):
                    if lv < min_lam - self.tol:
                        min_lam = lv
                        drop_pos = pos
                if drop_pos == -1:
                    lam_ub_full = [0.0] * m_ub
                    for pos, idx in enumerate(W):
                        lam_ub_full[idx] = max(0.0, lam_W[pos])
                    self.multipliers_eq = Vector(lam_eq)
                    self.multipliers_ub = Vector(lam_ub_full)
                    self.working_set = W[:]
                    return Vector(x), obj
                W.pop(drop_pos)
            else:
                # Compute blocking step length alpha in [0, 1]
                alpha = 1.0
                blocking = -1
                w_set = set(W)
                for idx in range(m_ub):
                    if idx in w_set:
                        continue
                    ap = _dot(self.A_ub[idx], p)
                    if ap > self.tol:
                        slack = self.b_ub[idx] - _dot(self.A_ub[idx], x)
                        ratio = max(0.0, slack) / ap
                        if ratio < alpha:
                            alpha = ratio
                            blocking = idx
                x = [x[i] + alpha * p[i] for i in range(self.n)]
                self.history.append({
                    "iter": k, "f": self._obj(x), "step_norm": alpha * pnorm,
                    "alpha": alpha, "active": len(W),
                })
                if blocking != -1 and alpha < 1.0:
                    if self._row_is_independent(A_W, self.A_ub[blocking]):
                        W.append(blocking)

        raise ConvergenceError("QuadraticProgram Active-Set did not converge within max_iter")

    def trace(self, print_output: bool = True):
        if print_output:
            if not self.history:
                print("No iterations recorded. Run .solve() first.")
                return self.history
            print("Quadratic Program Trace")
            print(f"{'iter':>6} | {'0.5x^TQx+c^Tx':>14} | {'||step||_2':>11} | {'alpha':>8} | active")
            print("-" * 58)
            for row in self.history:
                print(
                    f"{row['iter']:6d} | {row['f']:14.6e} | {row['step_norm']:11.3e} | "
                    f"{row['alpha']:8.3f} | {row['active']}"
                )
        return self.history


# ---------------------------------------------------------------------------
# 4. General Nonlinear Constrained Optimization (c_eq(x) = 0, c_ineq(x) >= 0)
# ---------------------------------------------------------------------------


def _constraint_violation(c_eq: List[float], c_ineq: List[float]) -> float:
    """Infinity-norm feasibility violation for c_eq(x) = 0 and c_ineq(x) >= 0."""
    v_eq = max((abs(v) for v in c_eq), default=0.0)
    v_in = max((max(0.0, -v) for v in c_ineq), default=0.0)
    return max(v_eq, v_in)


class PenaltyMethod:
    """Quadratic Penalty method for nonlinear constrained optimization (Alg. 17.1).

    Minimizes ``f(x)`` subject to ``c_eq(x) = 0`` and ``c_ineq(x) >= 0`` by
    solving a sequence of unconstrained subproblems via :class:`BFGS`:

    ``Q(x; mu) = f(x) + 0.5 * mu * (sum c_eq^2 + sum min(0, c_ineq)^2)``

    Records outer penalty ``mu``, feasibility violation, and inner BFGS steps
    in ``.history`` to illustrate the classical ill-conditioning as ``mu -> inf``.
    """

    def __init__(
        self,
        f: Callable[[Sequence[float]], float],
        x0: Sequence[float],
        eq_constraints: Optional[Union[Callable, Sequence[Callable]]] = None,
        ineq_constraints: Optional[Union[Callable, Sequence[Callable]]] = None,
        grad: Optional[Callable[[Sequence[float]], Sequence[float]]] = None,
        mu0: float = 1.0,
        mu_factor: float = 10.0,
        mu_max: float = 1e9,
        tol: float = 1e-6,
        max_iter: int = 15,
    ):
        init = Vector(x0)
        if len(init) == 0:
            raise ValueError("x0 must not be empty")
        if mu0 <= 0 or mu_factor <= 1.0 or tol <= 0 or max_iter < 1:
            raise ValueError("Invalid PenaltyMethod parameters")
        self.f = f
        self.x0 = init
        self.eq_constraints = eq_constraints
        self.ineq_constraints = ineq_constraints
        self.grad = grad
        self.mu0 = float(mu0)
        self.mu_factor = float(mu_factor)
        self.mu_max = float(mu_max)
        self.tol = float(tol)
        self.max_iter = int(max_iter)
        self.history: List[Dict[str, Any]] = []

    def solve(self) -> Tuple[Vector, float]:
        x = self.x0.data[:]
        mu = self.mu0
        self.history.clear()

        for k in range(self.max_iter):
            def q_obj(xv: Sequence[float]) -> float:
                xl = list(xv)
                val = float(self.f(xl))
                ceq = _eval_constraint_vec(self.eq_constraints, xl)
                cin = _eval_constraint_vec(self.ineq_constraints, xl)
                pen = sum(v * v for v in ceq) + sum(min(0.0, v) ** 2 for v in cin)
                return val + 0.5 * mu * pen

            inner_tol = max(self.tol * 0.1, min(1e-2, 1.0 / mu))
            sub = BFGS(q_obj, x, tol=inner_tol, max_iter=600)
            try:
                x_vec, _ = sub.solve()
                x = x_vec.data
            except ConvergenceError:
                if sub.history:
                    x = sub.history[-1]["x"][:]

            fx = float(self.f(x))
            ceq = _eval_constraint_vec(self.eq_constraints, x)
            cin = _eval_constraint_vec(self.ineq_constraints, x)
            viol = _constraint_violation(ceq, cin)
            self.history.append({
                "iter": k, "mu": mu, "f": fx, "violation": viol,
                "inner_iters": len(sub.history), "x": x[:],
            })
            if viol <= self.tol and k >= 1:
                return Vector(x), fx
            if mu >= self.mu_max:
                break
            mu = min(mu * self.mu_factor, self.mu_max)

        fx = float(self.f(x))
        viol = _constraint_violation(
            _eval_constraint_vec(self.eq_constraints, x),
            _eval_constraint_vec(self.ineq_constraints, x),
        )
        if viol <= max(self.tol * 10.0, 1e-4):
            return Vector(x), fx
        raise ConvergenceError("PenaltyMethod did not achieve feasibility within max_iter")

    def trace(self, print_output: bool = True):
        if print_output:
            if not self.history:
                print("No iterations recorded. Run .solve() first.")
                return self.history
            print("Quadratic Penalty Method Trace")
            print(f"{'outer':>6} | {'mu':>10} | {'f(x)':>14} | {'violation':>11} | inner_it")
            print("-" * 60)
            for row in self.history:
                print(
                    f"{row['iter']:6d} | {row['mu']:10.2e} | {row['f']:14.6e} | "
                    f"{row['violation']:11.3e} | {row['inner_iters']:>8d}"
                )
        return self.history


class LogBarrier:
    """Logarithmic Barrier interior-point method for inequality constraints.

    Minimizes ``f(x)`` subject to ``c_ineq(x) >= 0`` by following the central
    path of::

        B(x; mu) = f(x) - mu * sum_j ln(c_j(x))

    as ``mu -> 0``. Requires a strictly feasible starting point ``c_j(x0) > 0``
    and recovers dual multiplier estimates ``lambda_j = mu / c_j(x)``.
    """

    def __init__(
        self,
        f: Callable[[Sequence[float]], float],
        x0: Sequence[float],
        ineq_constraints: Union[Callable, Sequence[Callable]],
        grad: Optional[Callable[[Sequence[float]], Sequence[float]]] = None,
        mu0: float = 1.0,
        mu_factor: float = 0.1,
        mu_min: float = 1e-10,
        tol: float = 1e-7,
        max_iter: int = 20,
    ):
        init = Vector(x0)
        if len(init) == 0:
            raise ValueError("x0 must not be empty")
        if mu0 <= 0 or not (0.0 < mu_factor < 1.0) or tol <= 0 or max_iter < 1:
            raise ValueError("Invalid LogBarrier parameters")
        c0 = _eval_constraint_vec(ineq_constraints, init.data)
        if not c0:
            raise ValueError("LogBarrier requires at least one inequality constraint")
        if any(v <= 0.0 for v in c0):
            raise DomainError("LogBarrier requires strictly feasible x0 with all c_ineq(x0) > 0")
        self.f = f
        self.x0 = init
        self.ineq_constraints = ineq_constraints
        self.grad = grad
        self.mu0 = float(mu0)
        self.mu_factor = float(mu_factor)
        self.mu_min = float(mu_min)
        self.tol = float(tol)
        self.max_iter = int(max_iter)
        self.history: List[Dict[str, Any]] = []
        self.multipliers_ineq: Optional[Vector] = None

    def solve(self) -> Tuple[Vector, float]:
        x = self.x0.data[:]
        mu = self.mu0
        m = len(_eval_constraint_vec(self.ineq_constraints, x))
        self.history.clear()

        for k in range(self.max_iter):
            def b_obj(xv: Sequence[float]) -> float:
                xl = list(xv)
                cin = _eval_constraint_vec(self.ineq_constraints, xl)
                if any(v <= 0.0 for v in cin):
                    raise DomainError("Stepped outside strict interior")
                return float(self.f(xl)) - mu * sum(math.log(v) for v in cin)

            def b_grad(xv: Sequence[float]) -> List[float]:
                xl = list(xv)
                cin = _eval_constraint_vec(self.ineq_constraints, xl)
                if any(v <= 0.0 for v in cin):
                    raise DomainError("Stepped outside strict interior")
                gf = [float(v) for v in (self.grad(xl) if self.grad is not None else _fd_grad(self.f, xl))]
                J = _fd_jacobian_constraints(self.ineq_constraints, xl)
                for j, cj in enumerate(cin):
                    w = mu / cj
                    for i in range(len(xl)):
                        gf[i] -= w * J[j][i]
                return gf

            inner_tol = max(self.tol * 0.1, min(1e-3, mu * 0.1))
            sub = BFGS(b_obj, x, grad=b_grad, tol=inner_tol, max_iter=400)
            try:
                x_vec, _ = sub.solve()
                x = x_vec.data
            except ConvergenceError:
                if sub.history:
                    x = sub.history[-1]["x"][:]

            fx = float(self.f(x))
            cin = _eval_constraint_vec(self.ineq_constraints, x)
            duals = [mu / cj for cj in cin]
            gap = m * mu
            self.history.append({
                "iter": k, "mu": mu, "f": fx, "gap": gap,
                "min_slack": min(cin), "inner_iters": len(sub.history), "x": x[:],
            })
            if gap <= self.tol * (1.0 + abs(fx)):
                self.multipliers_ineq = Vector(duals)
                return Vector(x), fx
            if mu <= self.mu_min:
                break
            mu = max(mu * self.mu_factor, self.mu_min)

        cin = _eval_constraint_vec(self.ineq_constraints, x)
        self.multipliers_ineq = Vector([mu / cj for cj in cin])
        return Vector(x), float(self.f(x))

    def trace(self, print_output: bool = True):
        if print_output:
            if not self.history:
                print("No iterations recorded. Run .solve() first.")
                return self.history
            print("Log-Barrier Interior-Point Trace")
            print(f"{'outer':>6} | {'mu':>10} | {'f(x)':>14} | {'m*mu (gap)':>11} | {'min c(x)':>11}")
            print("-" * 64)
            for row in self.history:
                print(
                    f"{row['iter']:6d} | {row['mu']:10.2e} | {row['f']:14.6e} | "
                    f"{row['gap']:11.3e} | {row['min_slack']:11.3e}"
                )
        return self.history


class AugmentedLagrangian:
    """Powell-Hestenes-Rockafellar Augmented Lagrangian Method (Alg. 17.3/17.4).

    Minimizes ``f(x)`` subject to ``c_eq(x) = 0`` and ``c_ineq(x) >= 0`` by
    updating Lagrange multipliers ``lambda_k`` alongside a moderate penalty
    parameter ``mu_k``, avoiding the severe ill-conditioning of pure quadratic
    penalties. Uses Rockafellar's smooth ``C^1`` shifted-max formulation for
    inequality constraints.
    """

    def __init__(
        self,
        f: Callable[[Sequence[float]], float],
        x0: Sequence[float],
        eq_constraints: Optional[Union[Callable, Sequence[Callable]]] = None,
        ineq_constraints: Optional[Union[Callable, Sequence[Callable]]] = None,
        grad: Optional[Callable[[Sequence[float]], Sequence[float]]] = None,
        mu0: float = 1.0,
        mu_factor: float = 5.0,
        mu_max: float = 1e8,
        tol: float = 1e-8,
        max_iter: int = 40,
    ):
        init = Vector(x0)
        if len(init) == 0:
            raise ValueError("x0 must not be empty")
        if mu0 <= 0 or mu_factor <= 1.0 or tol <= 0 or max_iter < 1:
            raise ValueError("Invalid AugmentedLagrangian parameters")
        self.f = f
        self.x0 = init
        self.eq_constraints = eq_constraints
        self.ineq_constraints = ineq_constraints
        self.grad = grad
        self.mu0 = float(mu0)
        self.mu_factor = float(mu_factor)
        self.mu_max = float(mu_max)
        self.tol = float(tol)
        self.max_iter = int(max_iter)
        self.history: List[Dict[str, Any]] = []
        self.multipliers_eq: Optional[Vector] = None
        self.multipliers_ineq: Optional[Vector] = None

    def solve(self) -> Tuple[Vector, float]:
        x = self.x0.data[:]
        m_eq = len(_eval_constraint_vec(self.eq_constraints, x))
        m_in = len(_eval_constraint_vec(self.ineq_constraints, x))
        lam_eq = [0.0] * m_eq
        lam_in = [0.0] * m_in
        mu = self.mu0
        omega = max(self.tol * 0.1, min(1e-2, 1.0 / (1.0 + mu)))
        prev_eff_viol = math.inf
        self.history.clear()

        for k in range(self.max_iter):
            def aug_obj(xv: Sequence[float]) -> float:
                xl = list(xv)
                val = float(self.f(xl))
                ceq = _eval_constraint_vec(self.eq_constraints, xl)
                cin = _eval_constraint_vec(self.ineq_constraints, xl)
                for ci, li in zip(ceq, lam_eq):
                    val += -li * ci + 0.5 * mu * ci * ci
                for cj, lj in zip(cin, lam_in):
                    if cj <= lj / mu:
                        val += -lj * cj + 0.5 * mu * cj * cj
                    else:
                        val += -(lj * lj) / (2.0 * mu)
                return val

            def aug_grad(xv: Sequence[float]) -> List[float]:
                xl = list(xv)
                g = [float(v) for v in (self.grad(xl) if self.grad is not None else _fd_grad(self.f, xl))]
                if m_eq > 0:
                    ceq = _eval_constraint_vec(self.eq_constraints, xl)
                    Jeq = _fd_jacobian_constraints(self.eq_constraints, xl)
                    for i, ci in enumerate(ceq):
                        w = -lam_eq[i] + mu * ci
                        for d in range(len(xl)):
                            g[d] += w * Jeq[i][d]
                if m_in > 0:
                    cin = _eval_constraint_vec(self.ineq_constraints, xl)
                    Jin = _fd_jacobian_constraints(self.ineq_constraints, xl)
                    for j, cj in enumerate(cin):
                        eff = max(0.0, lam_in[j] - mu * cj)
                        if eff > 0.0:
                            for d in range(len(xl)):
                                g[d] -= eff * Jin[j][d]
                return g

            sub = BFGS(aug_obj, x, grad=aug_grad, tol=omega, max_iter=400)
            try:
                x_vec, _ = sub.solve()
                x = x_vec.data
            except ConvergenceError:
                if sub.history:
                    x = sub.history[-1]["x"][:]

            ceq = _eval_constraint_vec(self.eq_constraints, x)
            cin = _eval_constraint_vec(self.ineq_constraints, x)
            viol = _constraint_violation(ceq, cin)
            # Combined primal feasibility + complementarity residual (Conn-Gould-Toint)
            shift_in = [abs(min(cj, lj / mu)) for cj, lj in zip(cin, lam_in)]
            eff_viol = max([0.0] + [abs(ci) for ci in ceq] + shift_in)

            # Multiplier updates
            lam_eq = [li - mu * ci for li, ci in zip(lam_eq, ceq)]
            lam_in = [max(0.0, lj - mu * cj) for lj, cj in zip(lam_in, cin)]

            # Evaluate KKT stationarity residual ||grad_x L||_2
            fx = float(self.f(x))
            g_lag = [float(v) for v in (self.grad(x) if self.grad is not None else _fd_grad(self.f, x))]
            if m_eq > 0:
                Jeq = _fd_jacobian_constraints(self.eq_constraints, x)
                for i in range(m_eq):
                    for d in range(len(x)):
                        g_lag[d] -= lam_eq[i] * Jeq[i][d]
            if m_in > 0:
                Jin = _fd_jacobian_constraints(self.ineq_constraints, x)
                for j in range(m_in):
                    for d in range(len(x)):
                        g_lag[d] -= lam_in[j] * Jin[j][d]
            kkt_res = _norm2(g_lag)
            comp = max((abs(lj * cj) for lj, cj in zip(lam_in, cin)), default=0.0)

            self.history.append({
                "iter": k, "mu": mu, "f": fx, "violation": viol,
                "kkt_res": kkt_res, "inner_iters": len(sub.history), "x": x[:],
            })
            if (
                viol <= self.tol
                and kkt_res <= self.tol * (1.0 + abs(fx) + _norm2(lam_eq + lam_in))
                and comp <= self.tol * (1.0 + abs(fx))
            ):
                self.multipliers_eq = Vector(lam_eq)
                self.multipliers_ineq = Vector(lam_in)
                return Vector(x), fx

            if eff_viol > 0.25 * prev_eff_viol and eff_viol > self.tol:
                mu = min(mu * self.mu_factor, self.mu_max)
            omega = max(self.tol * 0.1, min(omega * 0.25, 1.0 / (1.0 + mu)))
            prev_eff_viol = eff_viol

        raise ConvergenceError("AugmentedLagrangian did not converge within max_iter")

    def trace(self, print_output: bool = True):
        if print_output:
            if not self.history:
                print("No iterations recorded. Run .solve() first.")
                return self.history
            print("Augmented Lagrangian Trace")
            print(f"{'outer':>6} | {'mu':>9} | {'f(x)':>14} | {'violation':>11} | {'||grad L||':>11}")
            print("-" * 62)
            for row in self.history:
                print(
                    f"{row['iter']:6d} | {row['mu']:9.2e} | {row['f']:14.6e} | "
                    f"{row['violation']:11.3e} | {row['kkt_res']:11.3e}"
                )
        return self.history


class SQP:
    """Sequential Quadratic Programming (Nocedal & Wright, Chapter 18).

    Minimizes ``f(x)`` subject to ``c_eq(x) = 0`` and ``c_ineq(x) >= 0`` by
    solving a sequence of strictly convex quadratic programming subproblems
    via :class:`QuadraticProgram`, paired with Powell-damped BFGS updates to
    the Lagrangian Hessian and Armijo backtracking on the exact l1 merit
    function.
    """

    def __init__(
        self,
        f: Callable[[Sequence[float]], float],
        x0: Sequence[float],
        eq_constraints: Optional[Union[Callable, Sequence[Callable]]] = None,
        ineq_constraints: Optional[Union[Callable, Sequence[Callable]]] = None,
        grad: Optional[Callable[[Sequence[float]], Sequence[float]]] = None,
        tol: float = 1e-8,
        max_iter: int = 100,
    ):
        init = Vector(x0)
        if len(init) == 0:
            raise ValueError("x0 must not be empty")
        if tol <= 0 or max_iter < 1:
            raise ValueError("Require tol > 0 and max_iter >= 1")
        self.f = f
        self.x0 = init
        self.eq_constraints = eq_constraints
        self.ineq_constraints = ineq_constraints
        self.grad = grad
        self.tol = float(tol)
        self.max_iter = int(max_iter)
        self.history: List[Dict[str, Any]] = []
        self.multipliers_eq: Optional[Vector] = None
        self.multipliers_ineq: Optional[Vector] = None

    def _eval_g(self, x: List[float]) -> List[float]:
        if self.grad is None:
            return _fd_grad(self.f, x)
        return [float(v) for v in self.grad(x)]

    def _lag_grad(
        self, x: List[float], lam_eq: List[float], lam_in: List[float]
    ) -> List[float]:
        g = self._eval_g(x)
        if lam_eq:
            Jeq = _fd_jacobian_constraints(self.eq_constraints, x)
            for i, li in enumerate(lam_eq):
                for d in range(len(x)):
                    g[d] -= li * Jeq[i][d]
        if lam_in:
            Jin = _fd_jacobian_constraints(self.ineq_constraints, x)
            for j, lj in enumerate(lam_in):
                for d in range(len(x)):
                    g[d] -= lj * Jin[j][d]
        return g

    def solve(self) -> Tuple[Vector, float]:
        x = self.x0.data[:]
        n = len(x)
        B = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
        m_eq = len(_eval_constraint_vec(self.eq_constraints, x))
        m_in = len(_eval_constraint_vec(self.ineq_constraints, x))
        lam_eq = [0.0] * m_eq
        lam_in = [0.0] * m_in
        mu_merit = 1.0
        self.history.clear()

        for k in range(self.max_iter):
            fx = float(self.f(x))
            g = self._eval_g(x)
            ceq = _eval_constraint_vec(self.eq_constraints, x)
            cin = _eval_constraint_vec(self.ineq_constraints, x)
            Jeq = _fd_jacobian_constraints(self.eq_constraints, x) if m_eq > 0 else []
            Jin = _fd_jacobian_constraints(self.ineq_constraints, x) if m_in > 0 else []

            viol = _constraint_violation(ceq, cin)
            g_lag = g[:]
            for i in range(m_eq):
                for d in range(n):
                    g_lag[d] -= lam_eq[i] * Jeq[i][d]
            for j in range(m_in):
                for d in range(n):
                    g_lag[d] -= lam_in[j] * Jin[j][d]
            kkt_res = _norm2(g_lag)
            comp = max((abs(lj * cj) for lj, cj in zip(lam_in, cin)), default=0.0)

            if (
                k > 0
                and viol <= self.tol
                and kkt_res <= self.tol * (1.0 + abs(fx) + _norm2(g))
                and comp <= self.tol * (1.0 + abs(fx))
            ):
                self.multipliers_eq = Vector(lam_eq)
                self.multipliers_ineq = Vector(lam_in)
                return Vector(x), fx

            # Build strictly convex QP subproblem:
            # min 0.5 p^T B p + g^T p  s.t.  Jeq p = -ceq,  -Jin p <= cin
            A_eq_qp = Jeq if m_eq > 0 else None
            b_eq_qp = [-v for v in ceq] if m_eq > 0 else None
            A_ub_qp = [[-v for v in row] for row in Jin] if m_in > 0 else None
            b_ub_qp = cin[:] if m_in > 0 else None

            qp = QuadraticProgram(
                Matrix(B), g, A_eq=A_eq_qp, b_eq=b_eq_qp, A_ub=A_ub_qp, b_ub=b_ub_qp,
                tol=min(self.tol * 0.1, 1e-11), max_iter=300,
            )
            p_vec, _ = qp.solve()
            p = p_vec.data
            # Match NLP sign L = f - lam_eq^T c_eq - lam_in^T c_in
            lam_eq_new = [-v for v in qp.multipliers_eq.data] if qp.multipliers_eq is not None else []
            lam_in_new = qp.multipliers_ub.data[:] if qp.multipliers_ub is not None else []

            # Exact l1 merit function line search (Nocedal & Wright eq. 18.36)
            c_l1 = sum(abs(v) for v in ceq) + sum(max(0.0, -v) for v in cin)
            max_lam = max((abs(v) for v in lam_eq_new + lam_in_new), default=0.0)
            pBp = _dot(p, _matvec(B, p))
            if c_l1 > 0.0:
                req_mu = (_dot(g, p) + 0.5 * pBp) / ((1.0 - 0.1) * c_l1)
                mu_merit = max(mu_merit, max_lam + 0.1, req_mu + 0.1)
            else:
                mu_merit = max(mu_merit, max_lam + 0.1)

            phi0 = fx + mu_merit * c_l1
            dphi0 = _dot(g, p) - mu_merit * c_l1
            if dphi0 >= 0.0:
                dphi0 = -max(pBp, 1e-12)

            alpha = 1.0
            x_new = x[:]
            for _ in range(30):
                cand = [x[i] + alpha * p[i] for i in range(n)]
                try:
                    fc = float(self.f(cand))
                    ceq_c = _eval_constraint_vec(self.eq_constraints, cand)
                    cin_c = _eval_constraint_vec(self.ineq_constraints, cand)
                except (DomainError, ArithmeticError, ValueError):
                    alpha *= 0.5
                    continue
                c_l1_c = sum(abs(v) for v in ceq_c) + sum(max(0.0, -v) for v in cin_c)
                phi_c = fc + mu_merit * c_l1_c
                if math.isfinite(phi_c) and phi_c <= phi0 + 1e-4 * alpha * dphi0:
                    x_new = cand
                    break
                alpha *= 0.5
            else:
                x_new = [x[i] + alpha * p[i] for i in range(n)]

            # Powell-damped BFGS update on Lagrangian Hessian (Nocedal & Wright eq. 18.15-18.16)
            s = [x_new[i] - x[i] for i in range(n)]
            g_lag_old = self._lag_grad(x, lam_eq_new, lam_in_new)
            g_lag_new = self._lag_grad(x_new, lam_eq_new, lam_in_new)
            y = [g_lag_new[i] - g_lag_old[i] for i in range(n)]

            Bs = _matvec(B, s)
            sBs = _dot(s, Bs)
            sy = _dot(s, y)
            if sBs > 1e-15:
                if sy >= 0.2 * sBs:
                    theta = 1.0
                else:
                    theta = (0.8 * sBs) / (sBs - sy)
                r_vec = [theta * y[i] + (1.0 - theta) * Bs[i] for i in range(n)]
                sr = _dot(s, r_vec)
                if sr > 1e-15:
                    for i in range(n):
                        row = B[i]
                        for j in range(n):
                            row[j] += (r_vec[i] * r_vec[j]) / sr - (Bs[i] * Bs[j]) / sBs

            x = x_new
            lam_eq = lam_eq_new
            lam_in = lam_in_new

            fx_new = float(self.f(x))
            ceq_n = _eval_constraint_vec(self.eq_constraints, x)
            cin_n = _eval_constraint_vec(self.ineq_constraints, x)
            viol_n = _constraint_violation(ceq_n, cin_n)
            kkt_n = _norm2(g_lag_new)
            comp_n = max((abs(lj * cj) for lj, cj in zip(lam_in, cin_n)), default=0.0)
            snorm = _norm2(s)

            self.history.append({
                "iter": k, "f": fx_new, "violation": viol_n,
                "kkt_res": kkt_n, "alpha": alpha, "step_norm": snorm, "x": x[:],
            })
            if (
                viol_n <= self.tol
                and (
                    (kkt_n <= self.tol * (1.0 + abs(fx_new) + _norm2(g)) and comp_n <= self.tol * (1.0 + abs(fx_new)))
                    or (snorm <= self.tol * (1.0 + _norm2(x)) and kkt_n <= max(self.tol, 1e-5) * (1.0 + abs(fx_new)))
                )
            ):
                self.multipliers_eq = Vector(lam_eq)
                self.multipliers_ineq = Vector(lam_in)
                return Vector(x), fx_new

        raise ConvergenceError("SQP did not converge within max_iter")

    def trace(self, print_output: bool = True):
        if print_output:
            if not self.history:
                print("No iterations recorded. Run .solve() first.")
                return self.history
            print("Sequential Quadratic Programming (SQP) Trace")
            print(f"{'iter':>6} | {'f(x)':>14} | {'violation':>11} | {'||grad L||':>11} | {'alpha':>8}")
            print("-" * 62)
            for row in self.history:
                print(
                    f"{row['iter']:6d} | {row['f']:14.6e} | {row['violation']:11.3e} | "
                    f"{row['kkt_res']:11.3e} | {row['alpha']:8.3f}"
                )
        return self.history
