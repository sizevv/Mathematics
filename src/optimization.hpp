#pragma once

#include <Eigen/Dense>
#include <cmath>
#include <cstddef>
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
      result = line_search(f, x, dX, fx, dX.squaredNorm(), Real(1.0));
    } else {
      result.x = x + dX;
      result.fx = f(result.x);
    }
    result.g = grad_f(result.x);
    return result;
  }

  void update(const Vector&, const Vector&, const Vector&, const Vector&) {}
};

template <typename Method>
class Optimizer {
 public:
  using Vector = typename Method::Vector;
  using Real = typename Vector::RealScalar;
  using Options = OptimizerOptions<Vector>;

 private:
  Method m_method;
  Options m_options;

 public:
  Optimizer() = default;
  explicit Optimizer(Method method, Options opt = {})
      : m_method(std::move(method)), m_options(opt) {}

  Method& method() { return m_method; }
  Options& options() { return m_options; }

  template <typename TF, typename TGF>
  OptimizerResult<Vector> minimize(TF&& f, TGF&& grad_f, const Vector& x0) {
    Vector x = x0;
    Real fx = f(x);
    Vector g = grad_f(x);
    Real g_norm = g.norm();
    Real g0_norm = g_norm;

    OptimizerResult<Vector> result(x);

    for (std::size_t iter = 0; iter < m_options.max_iter; ++iter) {
      // 1. Проверка сходимости (норма градиента)
      if (g_norm <= m_options.atol + m_options.rtol * g0_norm) {
        result.X = x;
        result.converged = true;
        result.iterations = iter;
        result.f_val = fx;
        return result;
      }

      // 2. Метод делает шаг (внутри него уже есть Line Search)
      StepResult<Vector> step_res = m_method.step(f, grad_f, x, g, fx);

      // 3. Обновляем переменные для следующей итерации
      x = step_res.x;
      fx = step_res.fx;
      g = step_res.g;
      g_norm = g.norm();
    }

    // Если достигли лимита итераций
    result.X = x;
    result.iterations = m_options.max_iter;
    result.f_val = fx;
    return result;
  }
};

}  // namespace siz