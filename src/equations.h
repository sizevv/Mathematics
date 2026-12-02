#pragma once

#include <cmath>
#include <functional>
#include <limits>

#include "Eigen/Dense"

namespace siz {

/// @brief Numerically computes Jacob's matrix from given function
/// @tparam TF Function type
/// @tparam Vec Vector type (Eigen only)
/// @param F Function
/// @param X Vector to calculate Jacob's matrix at
/// @param h Vector consisting of step sizes of corresponding component
/// @return Jacob's matrix
template <typename TF, typename Vec>
Eigen::Matrix<typename Vec::RealScalar, Vec::RowsAtCompileTime,
              Vec::RowsAtCompileTime>
jacobs(TF&& F, const Vec& X, const Vec& h) {
  using Real = typename Vec::RealScalar;
  using Mat =
      Eigen::Matrix<Real, Vec::RowsAtCompileTime, Vec::RowsAtCompileTime>;
  Mat result(X.size(), X.size());
  for (Eigen::Index i = 0; i < X.size(); ++i) {
    if (h[i] == Real(0))
      return Mat::Constant(X.size(), X.size(),
                           std::numeric_limits<Real>::quiet_NaN());
  }
  Vec Fx = F(X);
  for (Eigen::Index i = 0; i < X.size(); ++i) {
    Vec X_plus = X;
    X_plus[i] += h[i];
    Vec Fx_plus = F(X_plus);
    for (Eigen::Index j = 0; j < X.size(); ++j) {
      result(j, i) = (Fx_plus[j] - Fx[j]) / h[i];
    }
  }
  return result;
}

/// @brief Information about solution
/// @tparam Vec Vector type
template <typename Vec>
struct SolverResult {
  using Real = typename Vec::RealScalar;
  Vec X;
  bool converged = false;
  std::size_t iterations = 0;
  Real residual = std::numeric_limits<Real>::infinity();
  SolverResult() = default;
  explicit SolverResult(const Vec& x) : X(x) {}
};

template <typename Vec>
struct SolverOptions {
  using Real = typename Vec::RealScalar;
  Real atol = Real(1e-12);    ///< Absolute tolerance
  Real rtol = Real(1e-4);     ///< Tolerance relative to initial discrepancy
  std::size_t max_iter = 50;  ///< Maximum iteration count
  std::function<Real(const Vec&)> norm = [](const Vec& v) {
    return v.norm();
  };  ///< Norm function
  bool line_search = true;  ///< Line search toggle
  int max_backtracks = 20;  ///< Max line search backtracks count
};

/// @brief Solves equation using Newtons' method
/// @tparam TF Residue function type
/// @tparam TJ Analytical Jacob's matrix type
/// @tparam Vec Vector type (Eigen only)
/// @param F Residue function
/// @param J Analytical Jacob's matrix
/// @param X0 Initial guess vector
/// @param opt Solver options
/// @return Result
template <typename TF, typename TJ, typename Vec>
SolverResult<Vec> newton_solve(TF&& F, TJ&& J, const Vec& X0,
                               const SolverOptions<Vec>& opt) {
  using Real = typename Vec::RealScalar;
  using Mat =
      Eigen::Matrix<Real, Vec::RowsAtCompileTime, Vec::RowsAtCompileTime>;
  Vec X = X0;
  Vec Fx = F(X);
  Real Fx_norm = opt.norm(Fx);
  Real F0_norm = Fx_norm;
  SolverResult<Vec> result(X);

  // Newtons' method
  for (size_t iter = 0; iter < opt.max_iter; ++iter) {
    // Check if converged
    if (Fx_norm <= opt.atol + opt.rtol * F0_norm) {
      result.X = X;
      result.converged = true;
      result.iterations = iter;
      result.residual = Fx_norm;
      return result;
    }
    // Compute Jacobs' matrix and perform LU decomposition to solve the
    // equiation to find the direction
    Mat Jacob = J(X);
    Eigen::FullPivLU<Mat> lu(Jacob);
    if (!lu.isInvertible()) {
      result.residual = Fx_norm;
      result.X = X;
      result.iterations = iter;
      return result;
    };
    Vec dX = lu.solve(-Fx);
    if (!dX.allFinite()) {
      result.residual = Fx_norm;
      result.X = X;
      result.iterations = iter;
      return result;
    }

    if (opt.line_search) {
      // If line search enabled perform the search
      Real alpha = Real(1.0);
      Vec X_trial;
      Vec Fx_trial;
      Real Fx_trial_norm;
      bool step_accepted = false;
      for (int i = 0; i < opt.max_backtracks; ++i) {
        X_trial = X + alpha * dX;
        Fx_trial = F(X_trial);
        Fx_trial_norm = opt.norm(Fx_trial);

        Real armijo_bound = (Real(1.0) - Real(1e-4) * alpha) * Fx_norm;
        if (Fx_trial_norm <= armijo_bound || Fx_trial_norm < opt.atol) {
          step_accepted = true;
          break;
        }

        alpha *= 0.5;
      }
      // If line search didnt yield good result, return
      if (!step_accepted) {
        result.residual = Fx_norm;
        result.X = X;
        result.iterations = iter;
        return result;
      }
      // Save line search result
      X = X_trial;
      Fx = Fx_trial;
      Fx_norm = Fx_trial_norm;
    } else {
      // No line search
      X += dX;
      Fx = F(X);
      Fx_norm = opt.norm(Fx);
    }
  }
  // Return final result
  result.residual = Fx_norm;
  result.X = X;
  result.iterations = opt.max_iter;
  return result;
}

/// @brief Overload for numerical Jacob's matrix approach
template <typename TF, typename Vec>
SolverResult<Vec> newton_solve(TF&& F, const Vec& X0,
                               const SolverOptions<Vec>& opt,
                               const Vec& h_dif) {
  using Real = typename Vec::RealScalar;
  using Mat =
      Eigen::Matrix<Real, Vec::RowsAtCompileTime, Vec::RowsAtCompileTime>;
  auto J_func = [&F, &h_dif](const Vec& X) { return jacobs(F, X, h_dif); };
  return newton_solve(F, J_func, X0, opt);
}

template <typename Real>
bool isSameSign(Real a, Real b) {
  return (a > 0 && b > 0) || (a < 0 && b < 0);
}

/// @brief Finds a root of a 1D function using the bisection method
/// @tparam TF Type of the function (takes Real, returns Real)
/// @tparam Real Scalar type (double, float, etc.)
/// @param f The function to find the root of
/// @param a Left bound of the interval
/// @param b Right bound of the interval
/// @param tol Tolerance for the interval width
/// @param max_iter Maximum number of iterations
/// @return The approximate root
template <typename TF, typename Real>
Real bisection_solve(TF&& f, Real a, Real b, Real tol = Real(1e-6),
                     int max_iter = 50) {
  Real fa = f(a);
  Real fb = f(b);
  if (fa == 0) return a;
  if (fb == 0) return b;

  if (isSameSign(fa, fb)) {
    return std::numeric_limits<Real>::quiet_NaN();
  }

  Real x = (a + b) / Real(2.0);
  for (int i = 0; i < max_iter; ++i) {
    if (std::abs(b - a) < tol) {
      return x;
    }
    Real fx = f(x);
    if (isSameSign(fa, fx)) {
      a = x;
      fa = fx;
    } else {
      b = x;
      fb = fx;
    }
    x = (a + b) / Real(2.0);
  }
  return x;
}

}  // namespace siz