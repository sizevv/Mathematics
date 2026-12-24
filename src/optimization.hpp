#pragma once

#include <Eigen/Dense>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <functional>
#include <limits>
#include <utility>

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

/// @brief Performs line search with Armijo condiotion across given direction
/// @tparam TF Optimization function type
/// @tparam Vec Vector type
/// @param f Optimization function
/// @param x Starting point
/// @param dX Direction vector
/// @param fx f(x) at starting point
/// @param g_dot_dx Dot product g*dX
/// @param alpha_init Initial value of alpha (typically 1.0)
/// @param max_iter Maximal backtracks count
/// @return StepResult structure with **only** next x and f(x) computed (no
/// gradient at x)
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

/// @brief Zoom phase of the Wolfe line search
/// @tparam TF Optimization function type
/// @tparam TGF Gradient function type
/// @tparam Vec Vector type
/// @param f Optimization function
/// @param grad_f Gradient function
/// @param x Starting point
/// @param dX Direction vector
/// @param fx f(x) at starting point
/// @param g_dot_dx Dot product g*dX at starting point
/// @param alpha_lo Lower bound of the interval (where Armijo holds)
/// @param alpha_hi Upper bound of the interval (where Armijo fails)
/// @param max_iter Maximal iterations count
/// @return StepResult structure
template <typename TF, typename TGF, typename Vec>
StepResult<Vec> zoom(TF&& f, TGF&& grad_f, const Vec& x, const Vec& dX,
                     typename Vec::RealScalar fx,
                     typename Vec::RealScalar g_dot_dx,
                     typename Vec::RealScalar alpha_lo,
                     typename Vec::RealScalar alpha_hi, int max_iter = 20) {
  using Real = typename Vec::RealScalar;
  Real c1 = Real(1e-4);
  Real c2 = Real(0.9);
  Real fx_lo = fx;

  for (int i = 0; i < max_iter; ++i) {
    // Try midpoint
    Real alpha_j = (alpha_lo + alpha_hi) / Real(2.0);

    // Evaluate
    Vec x_j = x + alpha_j * dX;
    Real fx_j = f(x_j);
    Vec g_j = grad_f(x_j);
    Real g_j_dot_dx = g_j.dot(dX);

    // Check Armijo
    Real armijo = fx + c1 * alpha_j * g_dot_dx;

    if (fx_j > armijo || fx_j >= fx_lo) {
      // On Armijo fail zoom to the left
      alpha_hi = alpha_j;
    } else {
      // Check second Wolfe condition
      if (g_j_dot_dx >= c2 * g_dot_dx) {
        return {x_j, fx_j, g_j};
      }
      if (g_j_dot_dx >= 0) {
        alpha_hi = alpha_j;
      } else {
        alpha_lo = alpha_j;
        fx_lo = fx_j;
      }
    }
  }
  Vec x_best = x + alpha_lo * dX;
  return {x_best, f(x_best), grad_f(x_best)};
}

/// @brief Performs line search with Wolfe condition across given direction
/// @tparam TF Optimization function type
/// @tparam Vec Vector type
/// @tparam TGF Gradiend function type
/// @param f Optimization function
/// @param grad_f Gradient function
/// @param x Starting point
/// @param dX Direction vector
/// @param fx f(x) at starting point
/// @param g_dot_dx Dot product g*dX
/// @param alpha_init Initial value of alpha (typically 1.0)
/// @param max_iter Maximal backtracks count
/// @return StepResult structure with all components computed
template <typename TF, typename TGF, typename Vec>
StepResult<Vec> wolfe_line_search(
    TF&& f, TGF&& grad_f, const Vec& x, const Vec& dX,
    typename Vec::RealScalar fx, typename Vec::RealScalar g_dot_dx,
    typename Vec::RealScalar alpha_init = typename Vec::RealScalar(1.0),
    int max_iter = 20) {
  using Real = typename Vec::RealScalar;
  Real c1 = Real(1e-4);
  Real c2 = Real(0.9);
  // Initialization
  Real alpha_lo = Real(0.0);
  Real alpha_hi = alpha_init;
  Vec x_hi = x + alpha_hi * dX;
  Real fx_lo = fx;
  Real fx_hi = f(x_hi);
  // Search loop
  for (int i = 0; i < max_iter; ++i) {
    // Armijo condition check
    Real armijo = fx + c1 * alpha_hi * g_dot_dx;
    if (fx_hi > armijo || (i > 0 && fx_hi > fx_lo)) {
      // On Armijo fail search for point in the current interval [alpha_lo,
      // alpha_hi]
      return zoom(f, grad_f, x, dX, fx, g_dot_dx, alpha_lo, alpha_hi);
    }

    // Second Wolfe condition check
    Vec g_hi = grad_f(x_hi);
    Real g_hi_dot_dx = g_hi.dot(dX);

    if (g_hi_dot_dx >= c2 * g_dot_dx) {
      // All Wolfe conditions are valid
      return {x_hi, fx_hi, g_hi};
    }

    // If began ascending, break
    if (g_hi_dot_dx >= 0) {
      return zoom(f, grad_f, x, dX, fx, g_dot_dx, alpha_lo, alpha_hi);
    }

    // Update
    alpha_lo = alpha_hi;
    alpha_hi *= Real(2.0);
    x_hi = x + alpha_hi * dX;
    fx_lo = fx_hi;
    fx_hi = f(x_hi);
  }

  return {x_hi, fx_hi, grad_f(x_hi)};
}

/// @brief Gradient descend
/// @tparam Vec
template <typename Vec, bool LineSearch = true>
struct GradientDescent {
  using Vector = Vec;
  using Real = typename Vector::RealScalar;

  template <typename TF, typename TGF>
  StepResult<Vector> step(TF&& f, TGF&& grad_f, const Vector& x,
                          const Vector& g,
                          typename Vector::RealScalar fx) const {
    Vector dX = -g;
    StepResult<Vector> result;
    if constexpr (LineSearch) {
      result = line_search(f, x, dX, fx, g.dot(dX), Real(1.0));
    } else {
      result.x = x + dX;
      result.fx = f(result.x);
    }
    result.g = grad_f(result.x);
    return result;
  }

  void update(const Vector&, const Vector&, const Vector&, const Vector&) {}
};

/// @brief BFGS algorithm
/// @tparam Vec Vector type
template <typename Vec>
struct BFGS {
  using Vector = Vec;
  using Real = typename Vector::RealScalar;
  using Mat =
      Eigen::Matrix<Real, Vector::RowsAtCompileTime, Vector::RowsAtCompileTime>;

  Mat H;

  BFGS() : H(Mat::Identity()) {}
  explicit BFGS(const Mat& initial_H) : H(initial_H) {}

  template <typename TF, typename TGF>
  StepResult<Vector> step(TF&& f, TGF&& grad_f, const Vector& x,
                          const Vector& g, typename Vector::RealScalar fx) {
    // Direction vector
    Vector dX = -H * g;

    // If positive scalar product, reset to gradient
    if (g.dot(dX) >= 0) {
      dX = -g;
      H = Mat::Identity();
    }

    // Perform Wolfe line search to find next point
    StepResult<Vector> result;
    result = wolfe_line_search(f, grad_f, x, dX, fx, g.dot(dX), Real(1.0));

    // Computation of H-1 approximation
    Vector sk = result.x - x;
    Vector yk = result.g - g;
    Real sy = sk.dot(yk);

    Real ss = sk.squaredNorm();
    Real yy = yk.squaredNorm();
    if (sy > Real(1e-10) * std::sqrt(ss * yy)) {
      Real pk = Real(1.0) / sy;
      Vector Hy = H * yk;     // O(N^2)
      Real yHy = yk.dot(Hy);  // O(N)
      H.noalias() -= pk * (sk * Hy.transpose() + Hy * sk.transpose());
      H.noalias() += pk * (Real(1.0) + pk * yHy) * (sk * sk.transpose());
    } else {
      H = Mat::Identity();
    }
    return result;
  }

  void update(const Vector&, const Vector&, const Vector&, const Vector&) {}
};

/// @brief Objective direction for optimization
enum class Objective {
  Minimize,  ///< minimize F(x)
  Maximize,  ///< maximize F(x), equivalent to minimize −F(x)
};

/// @brief Plan for optimization: initial guess + per-step callback
/// @tparam Vec Eigen vector type (e.g. Eigen::VectorXd)
template <typename Vec>
struct OptimizationPlan {
  using Real = typename Vec::RealScalar;

  /// @brief Called at each optimization iteration.
  /// @param iter      Iteration number (0-based)
  /// @param x         Current point
  /// @param value     Objective value at x (F(x))
  /// @param gradient  Gradient at x (∇F(x)), same size as x
  using Callback =
      std::function<void(std::size_t, const Vec&, Real, const Vec&)>;

  Callback callback = [](std::size_t, const Vec&, Real, const Vec&) {
  };  ///< Function to be called at each step

  Objective objective;  ///< Optimization direction

  OptimizationPlan(Objective obj = Objective::Minimize) : objective(obj) {}

  /// @brief Construct plan from any callable matching Callback signature.
  /// Accepts lambdas, function pointers, functors, std::function — anything
  /// invocable as (std::size_t, const Vec&, Real, const Vec&).
  template <typename TCallback>
    requires std::invocable<TCallback&, std::size_t, const Vec&, Real,
                            const Vec&>
  OptimizationPlan(TCallback&& cb, Objective obj = Objective::Minimize)
      : callback(std::forward<TCallback>(cb)), objective(obj) {}
};

/// @brief Optimization class
/// @tparam Method Method of optimization (policy class)
template <typename Vector>
class Optimizer {
 public:
  using Real = typename Vector::RealScalar;
  using Options = OptimizerOptions<Vector>;

  explicit Optimizer(Options opt = {}) : m_options(std::move(opt)) {}

  Options& options() { return m_options; }

  /// @brief Optimize with a fresh Method instance (state reset).
  template <typename Method, typename TF, typename TGF>
    requires std::invocable<TF&, const Vector&> &&
             std::invocable<TGF&, const Vector&>
  OptimizerResult<Vector> optimize(
      TF&& f, TGF&& grad_f, const Vector& x0,
      OptimizationPlan<Vector> plan = OptimizationPlan<Vector>()) {
    Method method;
    return optimize_impl(method, std::forward<TF>(f), std::forward<TGF>(grad_f),
                         x0, std::move(plan));
  }

  /// @brief Optimize with a provided Method instance (state preserved).
  template <typename Method, typename TF, typename TGF>
    requires requires(Method& m, TF& f, TGF& g) {
      {
        m.step(f, g, std::declval<const Vector&>(),
               std::declval<const Vector&>(), Real{})
      } -> std::same_as<StepResult<Vector>>;
    }
  OptimizerResult<Vector> optimize(
      Method method, TF&& f, TGF&& grad_f, const Vector& x0,
      OptimizationPlan<Vector> plan = OptimizationPlan<Vector>()) {
    return optimize_impl(method, std::forward<TF>(f), std::forward<TGF>(grad_f),
                         x0, std::move(plan));
  }

 private:
  template <typename Method, typename TF, typename TGF>
  OptimizerResult<Vector> optimize_impl(Method& method, TF&& f, TGF&& grad_f,
                                        const Vector& x0,
                                        OptimizationPlan<Vector> plan) {
    Real sign = (plan.objective == Objective::Minimize) ? Real(1) : Real(-1);
    auto f_eff = [&](const Vector& x) -> Real { return sign * f(x); };
    auto grad_f_eff = [&](const Vector& x) -> Vector {
      return sign * grad_f(x);
    };

    Vector x = x0;
    Real fx = f_eff(x);
    Vector g = grad_f_eff(x);
    Real g_norm = g.norm();
    Real g0_norm = g_norm;

    OptimizerResult<Vector> result(x);
    plan.callback(0, x, sign * fx, sign * g);

    for (std::size_t iter = 0; iter < m_options.max_iter; ++iter) {
      if (g_norm <= m_options.atol + m_options.rtol * g0_norm) {
        result.X = x;
        result.converged = true;
        result.iterations = iter;
        result.f_val = sign * fx;
        return result;
      }

      StepResult<Vector> step_res = method.step(f_eff, grad_f_eff, x, g, fx);

      x = std::move(step_res.x);
      fx = step_res.fx;
      g = std::move(step_res.g);
      g_norm = g.norm();

      plan.callback(iter + 1, x, sign * fx, sign * g);
    }

    result.X = std::move(x);
    result.iterations = m_options.max_iter;
    result.f_val = sign * fx;
    return result;
  }

  Options m_options;
};

}  // namespace siz