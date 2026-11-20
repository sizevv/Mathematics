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
  Real atol = Real(1e-8);  // Допуск по градиенту
  Real rtol = Real(1e-5);  // Относительный допуск
  std::size_t max_iter = 1000;
  int max_backtracks = 20;
};

template <typename Vec>
struct GradientDescent {
  using Vector = Vec;

  template <typename TF, typename TGF>
  Vector compute_direction(TF&&, TGF&&, const Vector&, const Vector& g) {
    return -g;
  }

  void update(const Vector&, const Vector&, const Vector&, const Vector&){}
};

}  // namespace siz