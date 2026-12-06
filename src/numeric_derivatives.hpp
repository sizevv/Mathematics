#pragma once

#include <type_traits>

#include "Eigen/Dense"

namespace siz{

enum class DifferenceMode { Left, Right, Central };

template <typename TF, typename Real,
          DifferenceMode Mode = DifferenceMode::Right>
auto derivative(TF&& f, Real x, Real h) -> std::invoke_result_t<TF, Real> {
  using ReturnType = std::invoke_result_t<TF, Real>;
  if constexpr (Mode == DifferenceMode::Right) {
    ReturnType fx = f(x);
    return (f(x + h) - fx) / h;
  }
  if constexpr (Mode == DifferenceMode::Left) {
    ReturnType fx = f(x);
    return (fx - f(x - h)) / h;
  }
  if constexpr (Mode == DifferenceMode::Central) {
    return (f(x + h) - f(x - h)) / 2 / h;
  }
}

template <typename TF, typename Real,
          DifferenceMode Mode = DifferenceMode::Right>
auto derivative(TF&& f, Real x, Real h, std::invoke_result_t<TF, Real> fx)
    -> std::invoke_result_t<TF, Real> {
  if constexpr (Mode == DifferenceMode::Right) {
    return (f(x + h) - fx) / h;
  }
  if constexpr (Mode == DifferenceMode::Left) {
    return (fx - f(x - h)) / h;
  }
  if constexpr (Mode == DifferenceMode::Central) {
    return (f(x + h) - f(x - h)) / 2 / h;
  }
}

template <typename TF, typename Vec,
          DifferenceMode Mode = DifferenceMode::Right>
auto partial(TF&& F, const Vec& x, typename Vec::RealScalar h, Eigen::Index i)
    -> std::invoke_result_t<TF, Vec> {
  using Real = typename Vec::RealScalar;

  auto fxi = [&F, &x, i](Real xi) {
    Vec x_temp = x;
    x_temp[i] = xi;
    return F(x_temp);
  };

  return derivative<Mode>(fxi, x[i], h);
}

template <typename TF, typename Vec,
          DifferenceMode Mode = DifferenceMode::Right>
auto partial(TF&& F, const Vec& x, typename Vec::RealScalar h, Eigen::Index i,
             std::invoke_result_t<TF, Vec> Fx)
    -> std::invoke_result_t<TF, Vec> {
  using Real = typename Vec::RealScalar;

  auto fxi = [&F, &x, i](Real xi) {
    Vec x_temp = x;
    x_temp[i] = xi;
    return F(x_temp);
  };

  return derivative<Mode>(fxi, x[i], h, Fx);
}

template <DifferenceMode Mode = DifferenceMode::Right, typename TF,
          typename Vec>
Vec numerical_gradient(TF&& F, const Vec& x, typename Vec::RealScalar h) {
  Vec grad(x.size());

  if constexpr (Mode == DifferenceMode::Central) {
    for (Eigen::Index i = 0; i < x.size(); ++i) {
      grad[i] = partial<Mode>(F, x, h, i);
    }
  } else {
    auto fx = F(x);
    for (Eigen::Index i = 0; i < x.size(); ++i) {
      grad[i] = partial<Mode>(F, x, h, i, fx);
    }
  }
  return grad;
}

} //namespace siz