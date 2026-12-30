# Tutorial Series

This package comes with a set of Jupyter notebooks designed as a structured tutorial series in **numerical methods**, both mathematically rigorous and hands-on with code.

## Core Tutorials

1. [Tutorial 1: Vectors and Matrices](./tutorial1_vectors_matrices.ipynb)

   - Definitions of vectors and matrices.
   - Vector operations: addition, scalar multiplication, dot product, norms.
   - Matrix operations: addition, multiplication, transpose, inverse.
   - Indexing, negation and scalar division.
   - Matrix and vector norms (1, 2, ∞, Frobenius).
   - Examples with `numethods.linalg`.

2. [Tutorial 2: Linear Systems of Equations](./tutorial2_linear_systems.ipynb)

   - Gaussian elimination and Gauss–Jordan.
   - LU decomposition with partial pivoting (PA = LU), determinant, step trace.
   - Cholesky decomposition.
   - Iterative methods: Jacobi, Gauss-Seidel, SOR, and Conjugate Gradient (with Jacobi preconditioning).
   - Examples with `numethods.solvers`.

3. [Tutorial 3: Orthogonalization and QR Factorization](./tutorial3_orthogonalization.ipynb)

   - Inner products and orthogonality.
   - Gram–Schmidt process (classical and modified).
   - Householder reflections.
   - Loss of orthogonality: CGS vs MGS vs Householder.
   - QR decomposition and applications.
   - Examples with `numethods.orthogonal`.

4. [Tutorial 4: Root-Finding Methods](./tutorial4_root_finding.ipynb)

   - Bisection method.
   - Fixed-point iteration.
   - Newton’s method.
   - Secant method.
   - Regula falsi (Illinois) and Brent's method.
   - Multidimensional nonlinear systems: `NewtonSystem` and `Broyden`.
   - Convergence analysis and error behavior.
   - Trace outputs for iteration history.
   - Examples with `numethods.roots`.

5. [Tutorial 5: Interpolation](./tutorial5_interpolation.ipynb)

   - Interpolation problem.
   - Lagrange interpolation.
   - Newton's divided difference form.
   - The Runge phenomenon and Chebyshev nodes.
   - Cubic splines.
   - Error analysis.
   - Practical examples.

6. [Tutorial 6: Eigenvalues and SVD](./tutorial6_eigenvalues_svd.ipynb)

   - Eigenvalues and Eigenvectors.
   - Power iteration.
   - Inverse power iteration.
   - Rayleigh Quotient iteration.
   - QR Algorithm (Hessenberg reduction, Francis shifts, unshifted iteration for comparison).
   - SVD (one-sided Jacobi).
   - Low rank approximations.

7. [Tutorial 7: ODE Solvers](./tutorial7_ode_solvers.ipynb)

   - Initial Value Problems (IVPs).
   - Euler's method.
   - High order Runge-Kutta methods.
   - Convergence order analysis.
   - Implicit methods: Backward Euler and Trapezoidal
   - Multistep methods.
   - Adaptive step-size control: RK45 and Dormand–Prince
   - Systems of ODEs
   - Application and example

8. [Tutorial 8: Numerical Differentiation and Integration](./tutorial8_quadrature_differentiation.ipynb)

   - Finite difference.
   - Truncation vs rounding error.
   - Richardson extrapolation.
   - Numerical integration.
   - Composite rules.
   - Gauss-Legendre quadrature (n-point and composite).
   - Romberg integration and adaptive Simpson.
   - Application and example.

9. [Tutorial 9: Curve Fitting](./tutorial9_curve_fitting.ipynb)

   - Fitting vs interpolation.
   - Linear least squares: The Normal Equations.
   - Linear fit with custom basis functions.
   - Exponential fit via linearization.
   - Nonlinear least squares: Levenberg-Marquardt.
   - Overfitting and underfitting (AIC / AICc).
   - Application and example.

10. [Tutorial 10: Boundary Value Problems & Numerical Optimization](./tutorial10_bvp_optimization.ipynb)

    - Linear 2nd-order BVPs with Dirichlet and ghost-point Neumann boundary conditions (`LinearBVP`).
    - Nonlinear BVPs: Shooting (`ShootingBVP`) vs. tridiagonal finite-difference Newton (`FiniteDifferenceBVP`) on the Bratu combustion problem.
    - 1D derivative-free minimization: `GoldenSection` vs. `BrentMinimize`.
    - Multidimensional unconstrained optimization: `SteepestDescent`, `BFGS`, and modified-Hessian `NewtonOptimize` on the Rosenbrock valley.

11. [Tutorial 11: Advanced & Constrained Optimization](./tutorial11_constrained_optimization.ipynb)

    - Line-search and trust-region solvers: `strong_wolfe_line_search`, `NonlinearCG`, `LBFGS`, `DFP`, `SR1`, and `TrustRegion` (`steihaug`, `dogleg`, `cauchy`).
    - Derivative-free multidimensional optimization: `NelderMead` and `Powell` on smooth and nonsmooth objectives.
    - Regularized convex and global optimization: `ProximalGradient` (ISTA vs. FISTA), `ADMM` for sparse LASSO recovery, `SimulatedAnnealing`, and `DifferentialEvolution` on the 2D Rastrigin function.
    - Box-constrained optimization: `ProjectedGradient` vs. Bertsekas `ProjectedNewton`.
    - Linear and Quadratic Programming: Two-Phase `SimplexLP` vs. Mehrotra `InteriorPointLP`, and Active-Set `QuadraticProgram` (Nocedal & Wright Example 16.4).
    - General nonlinear constraints and KKT verification: `PenaltyMethod`, `LogBarrier`, `AugmentedLagrangian`, and `SQP` on circle-equality and disk-constrained Rosenbrock benchmarks.
