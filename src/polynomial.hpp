#pragma once

#include <initializer_list>
#include <iostream>
#include <ostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <sstream>

#include "Eigen/Dense"

namespace siz {

/**
 * @brief Represents a univariate polynomial with real coefficients stored in
 * ascending order of degree.
 *
 * Supports both compile-time fixed-degree polynomials (stack-allocated via
 * fixed-size Eigen vectors) and runtime dynamic-degree polynomials
 * (heap-allocated via `Eigen::VectorXd`).
 *
 * The polynomial is defined as:
 * \f$ P(x) = c_0 + c_1 x + c_2 x^2 + \dots + c_n x^n \f$
 *
 * @tparam Order The degree of the polynomial, or `Eigen::Dynamic` for a
 * runtime-sized polynomial.
 */
template <int Order = Eigen::Dynamic>
class Polynomial {
  static_assert(Order == Eigen::Dynamic || Order >= 0,
                "Polynomial order must be non-negative or Eigen::Dynamic");

 private:
  struct Formatted {
    const Polynomial& p;
    std::string_view var;
  };

 public:
  /// Number of coefficients.
  static constexpr int VecSize =
      (Order == Eigen::Dynamic) ? Eigen::Dynamic : Order + 1;

  /// Underlying Eigen column-vector type storing the coefficients.
  using VectorType = Eigen::Matrix<double, VecSize, 1>;

 private:
  VectorType _c;  ///< Polynomial coefficients ordered from degree 0 to `Order`.

 public:
  /**
   * @brief Default constructor. Initializes a zero polynomial \f$ P(x) = 0 \f$.
   */
  Polynomial() {
    if constexpr (Order == Eigen::Dynamic) {
      _c = VectorType::Zero(1);
    } else {
      _c.setZero();
    }
  }

  /**
   * @brief Constructs a polynomial from an Eigen coefficient vector.
   *
   * If `Order == Eigen::Dynamic` and `coefs` is empty, initializes to a
   * degree-0 zero polynomial.
   *
   * @param coefs Column vector of coefficients ordered from lowest to highest
   * degree.
   */
  explicit Polynomial(VectorType coefs) : _c(std::move(coefs)) {
    if constexpr (Order == Eigen::Dynamic) {
      if (_c.size() == 0) {
        _c = VectorType::Zero(1);
      }
    }
  }

  /**
   * @brief Constructs a fixed-order polynomial from individual scalar
   * coefficients.
   * Example: `Polynomial<1> p(c0, c1);`
   * @tparam Args Arithmetic types convertible to `double`.
   * @param coefs Exactly `Order + 1` coefficients ordered from degree 0 to
   * `Order`.
   */
  template <typename... Args>
    requires(Order != Eigen::Dynamic && sizeof...(Args) == Order + 1 &&
             (std::is_arithmetic_v<Args> && ...))
  Polynomial(Args... coefs) : _c{static_cast<double>(coefs)...} {}

  /**
   * @brief Constructs a polynomial from an initializer list of coefficients.
   * For fixed-order polynomials, omitted trailing coefficients are zero-padded.
   * For dynamic polynomials, an empty list initializes a degree-0 zero
   * polynomial.
   * @param coefs Initializer list of coefficients from lowest to highest
   * degree.
   * @throws std::invalid_argument If `Order != Eigen::Dynamic` and the list
   * contains more than `Order + 1` elements.
   */
  Polynomial(std::initializer_list<double> coefs) {
    if constexpr (Order == Eigen::Dynamic) {
      if (coefs.size() == 0) {
        _c = VectorType::Zero(1);
      } else {
        _c = Eigen::Map<const VectorType>(
            coefs.begin(), static_cast<Eigen::Index>(coefs.size()));
      }
    } else {
      if (static_cast<int>(coefs.size()) > Order + 1) {
        throw std::invalid_argument(
            "Too many coefficients for fixed-order Polynomial");
      }
      _c.setZero();
      int i = 0;
      for (double val : coefs) {
        _c[i++] = val;
      }
    }
  }

  /**
   * @brief Implicitly converts a fixed-order polynomial into a dynamic-order
   * polynomial.
   * @tparam OtherOrder Fixed degree of the source polynomial.
   * @param other The fixed-order polynomial to convert from.
   */
  template <int OtherOrder>
    requires(Order == Eigen::Dynamic && OtherOrder != Eigen::Dynamic)
  Polynomial(const Polynomial<OtherOrder>& other) : _c(other.as_vector()) {}

  /**
   * @brief Returns the polynomial's degree (maximum exponent).
   * @return The degree of the polynomial (`size() - 1`).
   */
  int order() const noexcept { return static_cast<int>(_c.size()) - 1; }

  /**
   * @brief Resizes a dynamic polynomial to a new degree.
   * Preserves existing coefficients up to the new degree and zero-initializes
   * any newly added higher-degree coefficients. Available only when
   * `Order == Eigen::Dynamic`.
   * @param new_order The target polynomial degree.
   * @throws std::invalid_argument If `new_order < 0`.
   */
  void set_order(int new_order)
    requires(Order == Eigen::Dynamic)
  {
    if (new_order < 0) {
      throw std::invalid_argument("Order of polynomial can't be negative");
    }
    const Eigen::Index old_size = _c.size();
    const Eigen::Index new_size = new_order + 1;
    _c.conservativeResize(new_size);
    if (new_size > old_size) {
      _c.tail(new_size - old_size).setZero();
    }
  }

  /**
   * @brief Evaluates the polynomial at @p x using Horner's method.
   * @param x The point at which to evaluate the polynomial.
   * @return The evaluated value \f$ P(x) \f$.
   */
  double operator()(double x) const noexcept {
    double sum = _c[order()];
    for (int i = order() - 1; i >= 0; --i) {
      sum = sum * x + _c[i];
    }
    return sum;
  }

  double shift_at(double x0, double x) { return (*this)(x - x0); }

  /**
   * @brief Accesses the coefficient for term \f$ x^i \f$ (read-only).
   * @param i Degree index (`0 <= i <= order()`).
   * @return The coefficient \f$ c_i \f$.
   */
  double operator[](int i) const noexcept { return _c[i]; }

  /**
   * @brief Accesses the coefficient for term \f$ x^i \f$ (mutable).
   * @param i Degree index (`0 <= i <= order()`).
   * @return Reference to the coefficient \f$ c_i \f$.
   */
  double& operator[](int i) noexcept { return _c[i]; }

  /**
   * @brief Returns a read-only reference to the underlying Eigen coefficient
   * vector.
   * @return Const reference to the coefficient vector.
   */
  const VectorType& as_vector() const noexcept { return _c; }

  Polynomial operator-() const { return Polynomial(-_c); }
  Polynomial& operator+=(const Polynomial& rhs) {
    if constexpr (Order == Eigen::Dynamic) {
      if (rhs._c.size() > _c.size()) {
        Eigen::Index old_size = _c.size();
        _c.conservativeResize(rhs._c.size());
        _c.tail(rhs._c.size() - old_size).setZero();
      }
    }
    _c.head(rhs._c.size()) += rhs._c;
    return *this;
  }
  Polynomial& operator-=(const Polynomial& rhs) {
    if constexpr (Order == Eigen::Dynamic) {
      if (rhs._c.size() > _c.size()) {
        Eigen::Index old_size = _c.size();
        _c.conservativeResize(rhs._c.size());
        _c.tail(rhs._c.size() - old_size).setZero();
      }
    }
    _c.head(rhs._c.size()) -= rhs._c;
    return *this;
  }

  friend Polynomial operator+(Polynomial lhs, const Polynomial& rhs) {
    lhs += rhs;
    return lhs;
  }

  friend Polynomial operator-(Polynomial lhs, const Polynomial& rhs) {
    lhs -= rhs;
    return lhs;
  }

  template <int OtherOrder>
  friend auto operator*(const Polynomial<Order>& lhs,
                        const Polynomial<OtherOrder>& rhs) {
    constexpr int ResOrder =
        (Order == Eigen::Dynamic || OtherOrder == Eigen::Dynamic)
            ? Eigen::Dynamic
            : (Order + OtherOrder);

    using ResPoly = Polynomial<ResOrder>;
    using ResVec = typename ResPoly::VectorType;

    const Eigen::Index n = lhs.as_vector().size();
    const Eigen::Index m = rhs.as_vector().size();
    ResVec res = ResVec::Zero(n + m - 1);

    for (Eigen::Index i = 0; i < n; ++i) {
      res.segment(i, m) += lhs[static_cast<int>(i)] * rhs.as_vector();
    }

    return ResPoly(std::move(res));
  }

  // Compound polynomial multiplication: p1 *= p2
  Polynomial& operator*=(const Polynomial& rhs)
    requires(Order == Eigen::Dynamic || Order == 0)
  {
    *this = *this * rhs;
    return *this;
  }

  // Scalar multiplication: p *= s
  Polynomial& operator*=(double scalar) {
    _c *= scalar;
    return *this;
  }

  // Scalar multiplication: p * s and s * p
  friend Polynomial operator*(Polynomial lhs, double scalar) {
    lhs *= scalar;
    return lhs;
  }

  friend Polynomial operator*(double scalar, Polynomial rhs) {
    rhs *= scalar;
    return rhs;
  }

  auto derivative() const {
    constexpr int NewOrder = (Order == Eigen::Dynamic)
                                 ? Eigen::Dynamic
                                 : (Order == 0 ? 0 : Order - 1);

    const int cur_order = order();
    if (cur_order <= 0) return Polynomial<NewOrder>{};

    Eigen::Matrix<
        double, (NewOrder == Eigen::Dynamic ? Eigen::Dynamic : NewOrder + 1), 1>
        deriv_coeffs(cur_order);

    for (int i = 1; i <= cur_order; ++i) {
      deriv_coeffs[i - 1] = i * _c[i];
    }

    return Polynomial<NewOrder>(std::move(deriv_coeffs));
  }

  [[nodiscard]] auto integral(double c = 0.0) const {
    constexpr int NewOrder =
        (Order == Eigen::Dynamic) ? Eigen::Dynamic : Order + 1;

    const int cur_order = order();
    Eigen::Matrix<
        double, (NewOrder == Eigen::Dynamic ? Eigen::Dynamic : NewOrder + 1), 1>
        int_coeffs(cur_order + 2);

    int_coeffs[0] = c;
    for (int i = 0; i <= cur_order; ++i) {
      int_coeffs[i + 1] = _c[i] / (i + 1);
    }

    return Polynomial<NewOrder>(std::move(int_coeffs));
  }

  [[nodiscard]] double integrate(double a, double b) const {
    const auto anti = integral(0.0);
    return anti(b) - anti(a);
  }

  Formatted with_var(std::string_view var) const { return {*this, var}; }

  friend std::ostream& operator<<(std::ostream& os, const Formatted& f) {
    bool first = true;
    if (!(f.p.order() > 0 && f.p[0] == 0)) {
      os << f.p[0];
      first = false;
    }
    for (int i = 1; i <= f.p.order(); ++i) {
      if (f.p[i] == 0) continue;
      if (first) {
        if (f.p[i] < 0) os << '-';
        first = false;
      } else {
        os << ' ' << (f.p[i] > 0 ? '+' : '-') << ' ';
      }
      double num = std::abs(f.p[i]);
      if (num != 1) os << num;
      os << f.var;
      if (i > 1) {
        os << '^' << i;
      }
    }
    if (first) os << 0;
    return os;
  }

  // Стандартный оператор для вывода с "x" по умолчанию
  friend std::ostream& operator<<(std::ostream& os, const Polynomial& p) {
    return os << p.with_var("x");
  }
};

using LinearPolynomial = Polynomial<1>;

template <int Order = 3>
class ShiftedPolynomial : public Polynomial<Order> {
 private:
  double _x0 = 0.0;

  // Helper to format the shifted variable name: "x", "(x - 2)", or "(x + 2)"
  [[nodiscard]] std::string shifted_var_str(std::string_view var) const {
    if (_x0 == 0.0) {
      return std::string(var);
    }
    std::ostringstream oss;
    oss << '(' << var << (_x0 > 0.0 ? " - " : " + ") << std::abs(_x0) << ')';
    return oss.str();
  }

 public:
  using Polynomial<Order>::Polynomial;

  ShiftedPolynomial(double x0, Polynomial<Order> poly)
      : Polynomial<Order>(std::move(poly)), _x0(x0) {}

  [[nodiscard]] double x0() const noexcept { return _x0; }

  [[nodiscard]] double operator()(double x) const {
    return Polynomial<Order>::operator()(x - _x0);
  }

  // Owned Formatted wrapper so the temporary std::string outlives the expression
  struct ShiftedFormatted {
    const ShiftedPolynomial& p;
    std::string var_expr;

    friend std::ostream& operator<<(std::ostream& os, const ShiftedFormatted& sf) {
      const auto& base = static_cast<const Polynomial<Order>&>(sf.p);
      return os << base.with_var(sf.var_expr);
    }
  };

  [[nodiscard]] ShiftedFormatted with_var(std::string_view var) const {
    return {*this, shifted_var_str(var)};
  }

  friend std::ostream& operator<<(std::ostream& os, const ShiftedPolynomial& p) {
    return os << p.with_var("x");
  }
};

using ShiftedCubic = ShiftedPolynomial<3>;

}  // namespace siz