#pragma once
#include <Eigen/Dense>
#include <functional>
#include <limits>

namespace siz {

template <typename Vec>
struct OptimizerResult {
  using Real = typename Vec::RealScalar;
  Vec X;
  bool converged = false;
  std::size_t iterations = 0;
  Real f_val = std::numeric_limits<Real>::infinity();
};

template <typename Vec>
struct OptimizerOptions {
  using Real = typename Vec::RealScalar;
  Real atol = Real(1e-8);       ///< Absolue gradient tolerance
  Real rtol = Real(1e-5);       ///< Relative gradient tolerance
  std::size_t max_iter = 1000;  ///< Maximal optimization step count
  int max_backtracks = 20;      ///< Maximal line search backtracks count
};

/// @brief Structure for optimization step result
/// @tparam Vec
template <typename Vec>
struct StepResult {
  Vec x;  ///< Next point
  typename Vec::RealScalar
      fx;  ///< Optimization function evaluated at the next point
  Vec g;   ///< Gradient evaluated at the next point
};


/// @brief Performs line search across given direction
/// @tparam TF Optimization function type
/// @tparam Vec Vector type
/// @param f Optimization function
/// @param x Starting point
/// @param dX Direction vector
/// @param fx f(x) at starting point
/// @param g_dot_dx Dot product g*dX
/// @param alpha_init Initial value of alpha (typically 1.0)
/// @param max_iter Maximal backtracks count
/// @return StepResult structure
template <typename TF, typename Vec>
StepResult<Vec> line_search(TF&& f, const Vec& x, const Vec& dX,
                            typename Vec::RealScalar fx,
                            typename Vec::RealScalar g_dot_dx,
                            typename Vec::RealScalar alpha_init = 1.0,
                            int max_iter = 20) {
  using Real = typename Vec::RealScalar;
  Real alpha = alpha_init;

  for (int i = 0; i < max_iter; ++i) {
    Vec x_trial = x + alpha * dX;
    Real fx_trial = f(x_trial);

    Real armijo = fx + Real(1e-4) * alpha * g_dot_dx;
    if (fx_trial <= armijo) {
      return {x_trial, fx_trial, Vec{}};
    }
    alpha *= 0.5;
  }

  Vec x_trial = x + alpha * dX;
  return {x_trial, f(x_trial), Vec{}};
}

template <typename Vec>
struct GradientDescent {
  using Vector = Vec;
  using Real = typename Vector::RealScalar;

  template <typename TF, typename TGF>
  StepResult<Vector> step(TF&& f, TGF&& grad_f, const Vector& x,
                          const Vector& g,
                          typename Vector::RealScalar fx) const {
    StepResult<Vector> result = line_search(f, x, -g, fx, -g.squaredNorm(), Real(1.0));
    result.g = grad_f(result.x);
    return result;
  }

  void update(const Vector&, const Vector&, const Vector&, const Vector&) {}
};

}  // namespace siz