#pragma once
#include <algorithm>
#include <utility>

#include "equations.h"

namespace siz {
  
/// @brief Simple Euler method
/// @tparam Vec Vector type
template <typename Vec>
struct Euler {
 public:
  using Vector = Vec;
  using Real = typename Vec::RealScalar;
  static constexpr bool is_adaptive = false;
  static constexpr int order = 1;
  Real h_step = Real(1e-3);

  template <typename F>
  Vector step(F&& f, Real x, const Vector& y, Real h = h_step) const {
    return y + f(x, y) * h;
  }

  Euler() = default;
  Euler(Real h) : h_step(std::move(h)) {}
};

/// @brief Runge-Kutta 2-order method
/// @tparam Vec Vector type
template <typename Vec>
struct RK2 {
 public:
  using Vector = Vec;
  using Real = typename Vec::RealScalar;
  static constexpr bool is_adaptive = false;
  static constexpr int order = 2;
  Real h_step = Real(1e-3);

  template <typename F>
  Vector step(F&& f, Real x, const Vector& y, Real h = h_step) const {
    const Vector K1 = f(x, y);
    const Vector K2 = f(x + h, y + h * K1);
    return y + (K1 + K2) * h / 2;
  }

  RK2() = default;
  RK2(Real h) : h_step(std::move(h)) {}
};

/// @brief RK4 Method
/// @tparam Vec Vector type 
template <typename Vec>
struct RK4 {
 public:
  using Vector = Vec;
  using Real = typename Vec::RealScalar;
  static constexpr bool is_adaptive = false;
  static constexpr int order = 4;
  Real h_step = Real(1e-3);

  template <typename F>
  Vector step(F&& f, Real x, const Vector& y, Real h) const {
    const Vector K1 = f(x, y);
    const Vector K2 = f(x + h / 2, y + h / 2 * K1);
    const Vector K3 = f(x + h / 2, y + h / 2 * K2);
    const Vector K4 = f(x + h, y + h * K3);
    return y + (K1 + 2 * K2 + 2 * K3 + K4) * h / 6;
  }

  RK4() = default;
  RK4(Real h) : h_step(std::move(h)) {}
};

/// @brief Implicit Euler method
/// @tparam Vec Vector type (suitable only for Eigen library vectors)
template <typename Vec>
struct ImplicitEuler {
 public:
  using Vector = Vec;
  using Real = typename Vec::RealScalar;
  static constexpr bool is_adaptive = false;
  static constexpr int order = 1;
  Real h_step = Real(1e-3);

  SolverOptions<Vec> newton_opt{};
  Real fd_eps = Real(1e-6);  // относительный шаг для FD

  template <typename F>
  Vector step(F&& f, Real x, const Vector& y_n, Real h) const {
    const Real x_new = x + h;
    // F(y) = y - y_n - h·f(x_{n+1}, y) = 0
    auto F_res = [&](const Vector& y) -> Vector {
      return y - y_n - h * f(x_new, y);
    };
    // Предиктор: явный Эйлер. 1 f-вызов, сильно сокращает итерации Ньютона.
    Vector y_pred = y_n + h * f(x, y_n);
    // Шаги конечных разностей, относительные к y_pred
    Vector h_dif(y_n.size());
    for (Eigen::Index i = 0; i < y_n.size(); ++i) {
      h_dif[i] = fd_eps * std::max(Real(1), std::abs(y_pred[i]));
    }

    auto res = newton_solve(F_res, y_pred, newton_opt, h_dif);
    if (!res.converged) {
      // Сигнал ошибки: NaN.  Интегратор это увидит через allFinite() (см. ниже)
      return Vector::Constant(y_n.size(),
                              std::numeric_limits<Real>::quiet_NaN());
    }
    return res.X;
  }

  ImplicitEuler() = default;
  ImplicitEuler(Real h) : h_step(std::move(h)) {}
};

/// @brief Implicit Trapezoidal method
/// @tparam Vec Vector type (suitable only for Eigen library vectors)
template <typename Vec>
struct ImplicitTrapezoidal {
 public:
  using Vector = Vec;
  using Real = typename Vec::RealScalar;
  static constexpr bool is_adaptive = false;
  static constexpr int order = 2;
  Real h_step = Real(1e-3);

  SolverOptions<Vec> newton_opt{};
  Real fd_eps = Real(1e-6);  // относительный шаг для FD

  template <typename F>
  Vector step(F&& f, Real x, const Vector& y_n, Real h) const {
    const Real x_new = x + h;
    const Vector fx = f(x, y_n);
    // F(y) = y - y_n - h·f(x_{n+1}, y) = 0
    auto F_res = [&](const Vector& y) -> Vector {
      return y - y_n - 0.5 * h * (f(x_new, y) + fx);
    };
    // Предиктор: явный Эйлер. 1 f-вызов, сильно сокращает итерации Ньютона.
    Vector y_pred = y_n + h * fx;
    // Шаги конечных разностей, относительные к y_pred
    Vector h_dif(y_n.size());
    for (Eigen::Index i = 0; i < y_n.size(); ++i) {
      h_dif[i] = fd_eps * std::max(Real(1), std::abs(y_pred[i]));
    }

    auto res = newton_solve(F_res, y_pred, newton_opt, h_dif);
    if (!res.converged) {
      // Сигнал ошибки: NaN.  Интегратор это увидит через allFinite() (см. ниже)
      return Vector::Constant(y_n.size(),
                              std::numeric_limits<Real>::quiet_NaN());
    }
    return res.X;
  }

  ImplicitTrapezoidal() = default;
  ImplicitTrapezoidal(Real h) : h_step(std::move(h)) {}
};

/// @brief Implicit Midpoint method
/// @tparam Vec Vector type (suitable only for Eigen library vectors)
template <typename Vec>
struct ImplicitMidpoint {
 public:
  using Vector = Vec;
  using Real = typename Vec::RealScalar;
  static constexpr bool is_adaptive = false;
  static constexpr int order = 2;
  Real h_step = Real(1e-3);

  SolverOptions<Vec> newton_opt{};
  Real fd_eps = Real(1e-6);  // относительный шаг для FD

  template <typename F>
  Vector step(F&& f, Real x, const Vector& y_n, Real h) const {
    const Real x_mid = x + h / 2;
    // F(y) = y - y_n - h·f(x_{n+1}, y) = 0
    auto F_res = [&](const Vector& y) -> Vector {
      return y - y_n - h * f(x_mid, (y + y_n) / 2);
    };
    // Предиктор: явный Эйлер. 1 f-вызов, сильно сокращает итерации Ньютона.
    Vector y_pred = y_n + h * f(x, y_n);
    // Шаги конечных разностей, относительные к y_pred
    Vector h_dif(y_n.size());
    for (Eigen::Index i = 0; i < y_n.size(); ++i) {
      h_dif[i] = fd_eps * std::max(Real(1), std::abs(y_pred[i]));
    }

    auto res = newton_solve(F_res, y_pred, newton_opt, h_dif);
    if (!res.converged) {
      // Сигнал ошибки: NaN.  Интегратор это увидит через allFinite() (см. ниже)
      return Vector::Constant(y_n.size(),
                              std::numeric_limits<Real>::quiet_NaN());
    }
    return res.X;
  }

  ImplicitMidpoint() = default;
  ImplicitMidpoint(Real h) : h_step(std::move(h)) {}
};

}  // namespace siz
