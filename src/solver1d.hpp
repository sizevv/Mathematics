#pragma once
#include <cmath>
#include <limits>
#include <cstddef>

namespace siz {

template <typename Real>
struct SolverResult1d {
  Real X;
  bool converged = false;
  std::size_t iterations = 0;
  Real residual = std::numeric_limits<Real>::infinity();
  SolverResult1d() = default;
  explicit SolverResult1d(Real x) : X(x) {}
};

template <typename Real>
struct SolverOptions1d {
  Real atol = Real(1e-12);
  Real rtol = Real(1e-4);
  std::size_t max_iter = 50;
};

template <typename TFunc, typename TDF, typename Real>
SolverResult1d<Real> newton_solve(TFunc&& F, TDF&& dFdx, Real X,
                                  const SolverOptions1d<Real>& opt) {
  Real Fx = F(X);
  Real F0_norm = std::abs(Fx);
  SolverResult1d<Real> result(X);

  for (size_t iter = 0; iter < opt.max_iter; ++iter) {
    if (std::abs(Fx) <= opt.atol + opt.rtol * F0_norm) {
      result.X = X;
      result.converged = true;
      result.iterations = iter;
      result.residual = std::abs(Fx);
      return result;
    }
    Real deriv = dFdx(X);
    Real dX = -Fx/deriv;
    if (!std::isfinite(dX)) {
      result.residual = std::abs(Fx);
      result.X = X;
      result.iterations = iter;
      return result;
    }
    X += dX;
    Fx = F(X);
  }
  result.residual = std::abs(Fx);
  result.X = X;
  result.iterations = opt.max_iter;
  return result;
}

} // namespace siz