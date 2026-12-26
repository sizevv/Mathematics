#pragma once

#include <array>
#include <concepts>
#include <stdexcept>
#include <type_traits>
#include <vector>
#include "Eigen/Dense"

namespace siz {

template <typename Vec, std::floating_point Scalar>
constexpr Vec interpolate(const Vec& y0, const Vec& y1, Scalar t) {
  return y0 + t * (y1 - y0);
}

template <typename Vec, typename T0, typename T1, typename Tx>
  requires std::is_arithmetic_v<T0> && std::is_arithmetic_v<T1> &&
           std::is_arithmetic_v<Tx>
constexpr Vec interpolate(T0 x0, const Vec& y0, T1 x1, const Vec& y1, Tx x) {
  using Scalar = std::common_type_t<T0, T1, Tx, double>;
  Scalar t = (static_cast<Scalar>(x) - static_cast<Scalar>(x0)) /
             (static_cast<Scalar>(x1) - static_cast<Scalar>(x0));
  return interpolate(y0, y1, t);
}

/*class LinearPolynomial {
 private:
  std::array<double, 2> _c{};

 public:
  static constexpr int order = 1;
  constexpr LinearPolynomial() = default;
  constexpr LinearPolynomial(double c0, double c1) : _c{c0, c1} {}
  constexpr double operator()(double x) const { return _c[0] + _c[1] * x; }
  constexpr double operator[](int i) const { return _c[i]; }
  constexpr double& operator[](int i) { return _c[i]; }
};*/

/**
 * @brief Represents a univariate polynomial with real coefficients stored in
 * ascending order of degree.
 *
 * Supports both compile-time fixed-degree polynomials (stack-allocated via
 * fixed-size Eigen vectors) and runtime dynamic-degree polynomials (heap-allocated
 * via `Eigen::VectorXd`).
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
   *
   * Example: `Polynomial<1> p(c0, c1);`
   *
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
   *
   * For fixed-order polynomials, omitted trailing coefficients are zero-padded.
   * For dynamic polynomials, an empty list initializes a degree-0 zero
   * polynomial.
   *
   * @param coefs Initializer list of coefficients from lowest to highest
   * degree.
   * @throws std::invalid_argument If `Order != Eigen::Dynamic` and the list
   * contains more than `Order + 1` elements.
   */
  Polynomial(std::initializer_list<double> coefs) {
    if constexpr (Order == Eigen::Dynamic) {
      _c = (coefs.size() == 0) ? VectorType::Zero(1) : VectorType(coefs);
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
   *
   * @tparam OtherOrder Fixed degree of the source polynomial.
   * @param other The fixed-order polynomial to convert from.
   */
  template <int OtherOrder>
    requires(Order == Eigen::Dynamic && OtherOrder != Eigen::Dynamic)
  Polynomial(const Polynomial<OtherOrder>& other) : _c(other.as_vector()) {}

  /**
   * @brief Returns the polynomial's degree (maximum exponent).
   *
   * @return The degree of the polynomial (`size() - 1`).
   */
  int order() const noexcept { return static_cast<int>(_c.size()) - 1; }

  /**
   * @brief Resizes a dynamic polynomial to a new degree.
   *
   * Preserves existing coefficients up to the new degree and zero-initializes
   * any newly added higher-degree coefficients. Available only when
   * `Order == Eigen::Dynamic`.
   *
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
   *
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

  /**
   * @brief Accesses the coefficient for term \f$ x^i \f$ (read-only).
   *
   * @param i Degree index (`0 <= i <= order()`).
   * @return The coefficient \f$ c_i \f$.
   */
  double operator[](int i) const noexcept { return _c[i]; }

  /**
   * @brief Accesses the coefficient for term \f$ x^i \f$ (mutable).
   *
   * @param i Degree index (`0 <= i <= order()`).
   * @return Reference to the coefficient \f$ c_i \f$.
   */
  double& operator[](int i) noexcept { return _c[i]; }

  /**
   * @brief Returns a read-only reference to the underlying Eigen coefficient
   * vector.
   *
   * @return Const reference to the coefficient vector.
   */
  const VectorType& as_vector() const noexcept { return _c; }
};

/// Alias for a first-degree (linear) stack-allocated polynomial.
using LinearPolynomial = Polynomial<1>;

}  // namespace siz