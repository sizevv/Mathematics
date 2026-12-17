#pragma once

#include <type_traits>

#include "Eigen/Dense"

// This code heavily breaks DRY. A lot of overloads with code duplication that I couldn't figure out how to fix, but that's the cost of flixibility and optimization.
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
template <DifferenceMode Mode = DifferenceMode::Central, typename TF,
          typename Real>
auto derivative(TF&& f, Real x, Real h) -> std::invoke_result_t<TF&&, Real> {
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
template <
    DifferenceMode Mode = DifferenceMode::Central, typename TF, typename Real>
auto derivative(TF&& f, Real x, Real h, const std::invoke_result_t<TF, Real>& fx)
    -> std::invoke_result_t<TF&&, Real> {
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
/// at x is not passed. Const x overload.
/// @tparam TF Function type
/// @tparam Vec Vector type
/// @tparam Mode Finite difference mode (central, right, left)
/// @param F Function
/// @param x Vector
/// @param h Finite difference step for i-th component
/// @param i Index
/// @return Partial derivative
template <DifferenceMode Mode = DifferenceMode::Central, typename TF,
          typename Vec>
auto partial(TF&& F, const Vec& x, typename Vec::RealScalar h, Eigen::Index i)
    -> std::invoke_result_t<TF&&, Vec&> {
  using Real = typename Vec::RealScalar;

  auto fxi = [&F, &x, i](Real xi) {
    Vec x_temp = x;
    x_temp[i] = xi;
    return F(x_temp);
  };  // Wrap to 1D

  return derivative<Mode>(fxi, x[i], h);
}

/// @brief Computes partial derivative with respect to i-th component, when F(x)
/// at x is passed for optimization (irrelevant for central difference). Const x
/// overload.
/// @tparam TF Function type
/// @tparam Vec Vector type
/// @tparam Mode Finite difference mode (central, right, left)
/// @param F Function
/// @param x Vector
/// @param h Finite difference step for i-th component
/// @param i Index
/// @param Fx F(x) at x
/// @return Partial derivative
template <DifferenceMode Mode = DifferenceMode::Central, typename TF,
          typename Vec>
auto partial(TF&& F, const Vec& x, typename Vec::RealScalar h, Eigen::Index i,
             const std::invoke_result_t<TF&&, Vec&>& Fx)
    -> std::invoke_result_t<TF&&, Vec&> {
  using Real = typename Vec::RealScalar;

  auto fxi = [&F, &x, i](Real xi) {
    Vec x_temp = x;
    x_temp[i] = xi;
    return F(x_temp);
  };  // Wrap to 1D

  return derivative<Mode>(fxi, x[i], h, Fx);
}

/// @brief Computes partial derivative with respect to i-th component, when F(x)
/// at x is not passed. Vector x is modified in place and restored at the end.
/// @tparam TF Function type
/// @tparam Vec Vector type
/// @tparam Mode Finite difference mode (central, right, left)
/// @param F Function
/// @param x Vector
/// @param h Finite difference step for i-th component
/// @param i Index
/// @return Partial derivative
template <DifferenceMode Mode = DifferenceMode::Central, typename TF,
          typename Vec>
auto partial(TF&& F, Vec& x, typename Vec::RealScalar h, Eigen::Index i)
    -> std::invoke_result_t<TF&&, Vec&> {
  using Real = typename Vec::RealScalar;
  const Real xi_original = x[i];

  struct Restore {
    Vec& x;
    Eigen::Index i;
    Real v;
    ~Restore() { x[i] = v; }
  } guard{x, i, xi_original};

  auto fxi = [&F, &x, i](Real xi) {
    x[i] = xi;
    return F(x);
  };  // Wrap to 1D

  auto result = derivative<Mode>(fxi, xi_original, h);
  
  return result; // Guard restores x
}

/// @brief Computes partial derivative with respect to i-th component, when F(x)
/// at x is passed for optimization (irrelevant for central difference). Vector
/// x is modified in place and restored at the end.
/// @tparam TF Function type
/// @tparam Vec Vector type
/// @tparam Mode Finite difference mode (central, right, left)
/// @param F Function
/// @param x Vector
/// @param h Finite difference step for i-th component
/// @param i Index
/// @param Fx F(x) at x
/// @return Partial derivative
template <DifferenceMode Mode = DifferenceMode::Central, typename TF,
          typename Vec>
auto partial(TF&& F, Vec& x, typename Vec::RealScalar h, Eigen::Index i,
             const std::invoke_result_t<TF&&, Vec&>& Fx)
    -> std::invoke_result_t<TF&&, Vec&> {
  using Real = typename Vec::RealScalar;

  const Real xi_original = x[i];

  struct Restore {
    Vec& x;
    Eigen::Index i;
    Real v;
    ~Restore() { x[i] = v; }
  } guard{x, i, xi_original};

  auto fxi = [&F, &x, i](Real xi) {
    x[i] = xi;
    return F(x);
  };  // Wrap to 1D

  auto result = derivative<Mode>(fxi, xi_original, h, Fx);
  
  return result; // Guard restores x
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
             const std::invoke_result_t<TF&&, Vec&>& Fx) {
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
Vec gradient(TF&& F, Vec& x, const Vec& h) {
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
Vec gradient(TF&& F, Vec& x, const Vec& h,
             const std::invoke_result_t<TF&&, Vec&>& Fx) {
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

/// @brief Computes Jacobian matrix of vector-function F at x by finite
/// differences, when F(x) at x is not passed. Vector of output size Fn is
/// required for the case when F(x) returns a dynamically-sized vector
/// (compile-time row count is Eigen::Dynamic), because the Jacobian size
/// cannot be deduced without evaluating F.
///
/// Row i of the result is ∂F/∂x_j evaluated at x, i.e.
/// \f$ J_{ij} = \frac{\partial F_i}{\partial x_j}(x) \f$.
///
/// @tparam Mode Finite difference mode (central, right, left).
///              Default is Right to allow reuse of F(x) across columns.
/// @tparam TF   Function type; must be callable as F(const VecX&) and return
///              an Eigen vector (fixed- or dynamic-sized)
/// @tparam VecX Vector type of the argument (e.g. Eigen::VectorXd)
///
/// @param F  The vector-function to differentiate
/// @param x  Point at which the Jacobian is evaluated
/// @param h  Step vector: h[i] is the finite difference step for the i-th
///           component of x
/// @param Fn Size of F(x). Used only when the return type of F has
///           compile-time row count Eigen::Dynamic; ignored otherwise.
///           Must match F(x).size() exactly, otherwise the result is
///           undefined (Eigen assert or wrong-sized matrix).
///
/// @return Jacobian matrix of size Fn × x.size()
///
/// @note For Mode::Central the function F is evaluated 2·x.size() times.
///       For Mode::Right/Left it is evaluated x.size() + 1 times (one call
///       is reused as F(x) baseline).
template <DifferenceMode Mode = DifferenceMode::Right, typename TF,
          typename VecX>
auto jacobi_matrix(TF&& F, const VecX& x, const VecX& h, [[maybe_unused]] std::size_t Fn) {
  using Real = typename VecX::RealScalar;
  using VecF = std::invoke_result_t<TF&&, const VecX&>;
  using Mat =
      Eigen::Matrix<Real, VecF::RowsAtCompileTime, VecX::RowsAtCompileTime>;

  Mat J;
  if constexpr (VecF::RowsAtCompileTime == Eigen::Dynamic) {
    J.resize(Fn, x.size());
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

/// @brief Computes Jacobian matrix of vector-function F at x by finite
/// differences, when F(x) at x is passed to save up computations. Irrelevant
/// for central differences (Fx is ignored in that case).
///
/// Row i of the result is ∂F/∂x_j evaluated at x, i.e.
/// \f$ J_{ij} = \frac{\partial F_i}{\partial x_j}(x) \f$.
///
/// @tparam Mode Finite difference mode (central, right, left).
///              Default is Right to allow reuse of Fx across columns.
/// @tparam TF   Function type; must be callable as F(const VecX&) and return
///              an Eigen vector (fixed- or dynamic-sized)
/// @tparam VecX Vector type of the argument (e.g. Eigen::VectorXd)
///
/// @param F  The vector-function to differentiate
/// @param x  Point at which the Jacobian is evaluated
/// @param h  Step vector: h[i] is the finite difference step for the i-th
///           component of x
/// @param Fx Precomputed F(x). Used as the baseline value for Mode::Right
///           and Mode::Left, saving one evaluation of F per call. Ignored
///           for Mode::Central (both f(x+h) and f(x-h) are needed anyway).
///
/// @return Jacobian matrix of size Fx.size() × x.size()
///
/// @note For Mode::Central the function F is evaluated 2·x.size() times,
///       and Fx is not used. For Mode::Right/Left it is evaluated
///       x.size() times (one call saved compared to the overload without Fx).
template <DifferenceMode Mode = DifferenceMode::Right, typename TF,
          typename VecX>
auto jacobi_matrix(TF&& F, const VecX& x, const VecX& h, [[maybe_unused]] const std::invoke_result_t<TF&&, const VecX&>& Fx) {
  using Real = typename VecX::RealScalar;
  using VecF = std::invoke_result_t<TF&&, const VecX&>;
  using Mat =
      Eigen::Matrix<Real, VecF::RowsAtCompileTime, VecX::RowsAtCompileTime>;

  Mat J;
  if constexpr (VecF::RowsAtCompileTime == Eigen::Dynamic) {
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
      for (Eigen::Index i = 0; i < x.size(); ++i) {
        J.col(i) = partial<Mode>(F, x, h[i], i, Fx);
      }
    }
  }

  return J;
}

/// @brief Computes Jacobian matrix of vector-function F at x by finite
/// differences, when F(x) at x is not passed. Non-const x overload: x is
/// modified in place per column and restored via RAII, avoiding full copies
/// of x for each partial derivative.
///
/// J(i, j) = ∂F_i/∂x_j evaluated at x.
///
/// @tparam Mode Finite difference mode (central, right, left).
/// @tparam TF   Callable as F(VecX&) or F(const VecX&) → Eigen vector
/// @tparam VecX Eigen vector type of the argument
///
/// @param F  Vector-function to differentiate
/// @param x  Evaluation point; modified in place and restored on return
/// @param h  Per-component step vector; h[i] is the step for x[i]
/// @param Fn Size of F(x). Used only when F's return type has
///           compile-time row count Eigen::Dynamic; ignored otherwise.
///
/// @return Jacobian matrix of size Fn × x.size()
///
/// @note Not thread-safe: modifies x during evaluation (restored on exit,
///       including on exception). For parallel evaluation use the const
///       overload.
/// @note For Mode::Central, F is evaluated 2·x.size() times.
///       For Right/Left — x.size() + 1 times.
template <DifferenceMode Mode = DifferenceMode::Right, typename TF, typename VecX>
auto jacobi_matrix(TF&& F, VecX& x, const VecX& h,
                   [[maybe_unused]] std::size_t Fn) {
  using Real = typename VecX::RealScalar;
  using VecF = std::invoke_result_t<TF&&, VecX&>;
  using Mat  = Eigen::Matrix<Real, VecF::RowsAtCompileTime, VecX::RowsAtCompileTime>;

  Mat J;
  if constexpr (VecF::RowsAtCompileTime == Eigen::Dynamic)
    J.resize(Fn, x.size());
  else
    J.resize(VecF::RowsAtCompileTime, x.size());

  if constexpr (Mode == DifferenceMode::Central) {
    for (Eigen::Index i = 0; i < x.size(); ++i)
      J.col(i) = partial<Mode>(F, x, h[i], i);       // in-place partial
  } else {
    VecF Fx = F(x);
    for (Eigen::Index i = 0; i < x.size(); ++i)
      J.col(i) = partial<Mode>(F, x, h[i], i, Fx);   // in-place partial
  }
  return J;
}

// ─── 4. non-const x, с Fx (in-place) ────────────────────────────────
/// @brief Computes Jacobian matrix of vector-function F at x by finite
/// differences, when F(x) at x is passed. Irrelevant for central differences.
/// Non-const x overload: x modified in place and restored via RAII.
///
/// @tparam Mode Finite difference mode (central, right, left).
/// @tparam TF   Callable as F(VecX&) or F(const VecX&) → Eigen vector
/// @tparam VecX Eigen vector type of the argument
///
/// @param F  Vector-function to differentiate
/// @param x  Evaluation point; modified in place and restored on return
/// @param h  Per-component step vector; h[i] is the step for x[i]
/// @param Fx Precomputed F(x). Used as baseline for Mode::Right / Left,
///           saving one evaluation of F per call. Ignored for Mode::Central.
///
/// @return Jacobian matrix of size Fx.size() × x.size()
///
/// @note Not thread-safe: modifies x during evaluation.
/// @note For Mode::Central, F is evaluated 2·x.size() times, Fx unused.
///       For Right/Left — x.size() times.
template <DifferenceMode Mode = DifferenceMode::Right, typename TF, typename VecX>
auto jacobi_matrix(TF&& F, VecX& x, const VecX& h,
                   [[maybe_unused]] const std::invoke_result_t<TF&&, VecX&>& Fx) {
  using Real = typename VecX::RealScalar;
  using VecF = std::invoke_result_t<TF&&, VecX&>;
  using Mat  = Eigen::Matrix<Real, VecF::RowsAtCompileTime, VecX::RowsAtCompileTime>;

  Mat J;
  if constexpr (VecF::RowsAtCompileTime == Eigen::Dynamic)
    J.resize(Fx.size(), x.size());
  else
    J.resize(VecF::RowsAtCompileTime, x.size());

  if constexpr (Mode == DifferenceMode::Central) {
    for (Eigen::Index i = 0; i < x.size(); ++i)
      J.col(i) = partial<Mode>(F, x, h[i], i);
  } else {
    for (Eigen::Index i = 0; i < x.size(); ++i)
      J.col(i) = partial<Mode>(F, x, h[i], i, Fx);
  }
  return J;
}

template <DifferenceMode Mode = DifferenceMode::Right, typename TF, typename VecX>
auto jacobi_matrix(TF&& F, VecX& x, const VecX& h) {
  return jacobi_matrix<Mode>(F, x, h, F(x));
}

template <DifferenceMode Mode = DifferenceMode::Right, typename TF, typename VecX>
auto jacobi_matrix(TF&& F, const VecX& x, const VecX& h) {
  return jacobi_matrix<Mode>(F, x, h, F(x));
}

}  // namespace siz