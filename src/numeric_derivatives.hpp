#pragma once

#include <type_traits>

#include "Eigen/Dense"

namespace siz {

enum class DifferenceMode { Left, Right, Central };

/// @brief Computes derivative at x (f(x) at x is not given), where x is scalar
/// @tparam TF Function type (can be scalar or vector)
/// @tparam Real Scalar type
/// @tparam Mode Finite difference mode (central, right, left)
/// @param f The function
/// @param x Scalar x
/// @param h Finite difference step
/// @return Derivative at x
template <typename TF, typename Real,
          DifferenceMode Mode = DifferenceMode::Central>
auto derivative(TF&& f, Real x, Real h) -> std::invoke_result_t<TF, Real> {
  using ReturnType = std::invoke_result_t<TF, Real>;
  // The branching below is required so that fx is not unnecessarily
  // computed for central difference
  if constexpr (Mode == DifferenceMode::Right) {
    ReturnType fx = f(x);
    return (f(x + h) - fx) / h;
  }
  if constexpr (Mode == DifferenceMode::Left) {
    ReturnType fx = f(x);
    return (fx - f(x - h)) / h;
  }
  if constexpr (Mode == DifferenceMode::Central) {
    return (f(x + h) - f(x - h)) / Real(2.0) / h;
  }
}

/// @brief Computes derivative at x, where x is scalar, and f(x) at x is passed
/// to save up computations. Irrelevant for central differences
/// @tparam TF Function type (can be scalar or vector)
/// @tparam Real Scalar type
/// @tparam Mode Finite difference mode (central, right, left)
/// @param f The function
/// @param x Scalar x
/// @param h Finite difference step
/// @param fx f(x) at x value
/// @return Derivative at x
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

/// @brief Computes partial derivative with respect to i-th component, when F(x)
/// at x is not passed
/// @tparam TF Function type
/// @tparam Vec Vector type
/// @tparam Mode Finite difference mode (central, right, left)
/// @param F Function
/// @param x Vector
/// @param h Finite difference step for i-th component
/// @param i Index
/// @return Partial derivative
template <typename TF, typename Vec,
          DifferenceMode Mode = DifferenceMode::Central>
auto partial(TF&& F, const Vec& x, typename Vec::RealScalar h, Eigen::Index i)
    -> std::invoke_result_t<TF, Vec> {
  using Real = typename Vec::RealScalar;

  auto fxi = [&F, &x, i](Real xi) {
    Vec x_temp = x;
    x_temp[i] = xi;
    return F(x_temp);
  };  // Wrap to 1D

  return derivative<Mode>(fxi, x[i], h);
}

/// @brief Computes partial derivative with respect to i-th component, when F(x)
/// at x is passed for optimization (irrelevant for central difference)
/// @tparam TF Function type
/// @tparam Vec Vector type
/// @tparam Mode Finite difference mode (central, right, left)
/// @param F Function
/// @param x Vector
/// @param h Finite difference step for i-th component
/// @param i Index
/// @param Fx F(x) at x
/// @return Partial derivative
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
  };  // Wrap to 1D

  return derivative<Mode>(fxi, x[i], h, Fx);
}

/// @brief Computes gradient (unoptimized)
/// @tparam TF Function type
/// @tparam Vec Vector type
/// @tparam Mode Finite difference mode
/// @param F Function
/// @param x Vector
/// @param h Step vector (i-th component corresponds to step in i-th direction)
/// @return Gradient vector
template <DifferenceMode Mode = DifferenceMode::Central, typename TF,
          typename Vec>
Vec gradient(TF&& F, const Vec& x, const Vec& h) {
  Vec grad(x.size());

  if constexpr (Mode == DifferenceMode::Central) {
    for (Eigen::Index i = 0; i < x.size(); ++i) {
      grad[i] = partial<Mode>(F, x, h[i], i);
    }
  } else {
    auto Fx = F(x);
    for (Eigen::Index i = 0; i < x.size(); ++i) {
      grad[i] = partial<Mode>(F, x, h[i], i, Fx);
    }
  }
  return grad;
}

/// @brief Computes gradient (optimized by passing F(x) computed at x,
/// irrelevant for central differences)
/// @tparam TF Function type
/// @tparam Vec Vector type
/// @tparam Mode Finite difference mode
/// @param F Function
/// @param x Vector
/// @param h Step vector (i-th component corresponds to step in i-th direction)
/// @param Fx F(x) at x
/// @return Gradient vector
template <DifferenceMode Mode = DifferenceMode::Right, typename TF,
          typename Vec>
Vec gradient(TF&& F, const Vec& x, const Vec& h,
             std::invoke_result_t<TF, Vec> Fx) {
  Vec grad(x.size());

  if constexpr (Mode == DifferenceMode::Central) {
    for (Eigen::Index i = 0; i < x.size(); ++i) {
      grad[i] = partial<Mode>(F, x, h[i], i);
    }
  } else {
    for (Eigen::Index i = 0; i < x.size(); ++i) {
      grad[i] = partial<Mode>(F, x, h[i], i, Fx);
    }
  }
  return grad;
}

template <DifferenceMode Mode = DifferenceMode::Right, typename TF,
          typename VecX>
auto jacobi_matrix(TF&& F, const VecX& x, const VecX& h) {
  using Real = typename VecX::RealScalar;
  using VecF = std::invoke_result_t<TF, VecX>;
  using Mat =
      Eigen::Matrix<Real, VecF::RowsAtCompileTime, VecX::RowsAtCompileTime>;

  Mat J;
  if constexpr (VecF::RowsAtCompileTime == Eigen::Dynamic) {
    VecF Fx = F(x);
    J.resize(Fx.size(), x.size());
    if constexpr (Mode == DifferenceMode::Central) {
      for (Eigen::Index i = 0; i < x.size(); ++i) {
        J.col(i) = partial<Mode>(F, x, h[i], i);
      }
    } else {
      for (Eigen::Index i = 0; i < x.size(); ++i) {
        J.col(i) = partial<Mode>(F, x, h[i], i, Fx);
      }
    }
  } else {
    int rows = VecF::RowsAtCompileTime;
    J.resize(rows, x.size());
    if constexpr (Mode == DifferenceMode::Central) {
      for (Eigen::Index i = 0; i < x.size(); ++i) {
        J.col(i) = partial<Mode>(F, x, h[i], i);
      }
    } else {
      VecF Fx = F(x);
      for (Eigen::Index i = 0; i < x.size(); ++i) {
        J.col(i) = partial<Mode>(F, x, h[i], i, Fx);
      }
    }
  }

  return J;
}

}  // namespace siz