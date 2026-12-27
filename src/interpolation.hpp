#pragma once

#include <algorithm>
#include <array>
#include <concepts>
#include <ranges>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "Eigen/Dense"

namespace siz {

template <typename Vec, std::floating_point Scalar>
constexpr Vec linterpolate(const Vec& y0, const Vec& y1, Scalar t) {
  return y0 + t * (y1 - y0);
}

template <typename Vec, typename T0, typename T1, typename Tx>
  requires std::is_arithmetic_v<T0> && std::is_arithmetic_v<T1> &&
           std::is_arithmetic_v<Tx>
constexpr Vec linterpolate(T0 x0, const Vec& y0, T1 x1, const Vec& y1, Tx x) {
  using Scalar = std::common_type_t<T0, T1, Tx, double>;
  Scalar t = (static_cast<Scalar>(x) - static_cast<Scalar>(x0)) /
             (static_cast<Scalar>(x1) - static_cast<Scalar>(x0));
  return linterpolate(y0, y1, t);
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
};

using LinearPolynomial = Polynomial<1>;

namespace detail {

template <std::ranges::random_access_range Range>
Polynomial<Eigen::Dynamic> interpolate_newton_impl(const Range& points) {
  const Eigen::Index n = static_cast<Eigen::Index>(std::ranges::size(points));
  if (n == 0) {
    throw std::invalid_argument("Cannot interpolate an empty set of points");
  }

  // Fast path for a single point: constant polynomial P(x) = y_0
  if (n == 1) {
    Eigen::VectorXd coeffs(1);
    coeffs[0] = static_cast<double>(points[0].second);
    return Polynomial<Eigen::Dynamic>(std::move(coeffs));
  }

  // 1. Compute divided differences in-place in O(n^2)
  Eigen::VectorXd d(n);
  for (Eigen::Index i = 0; i < n; ++i) {
    d[i] = static_cast<double>(points[i].second);
  }

  for (Eigen::Index k = 1; k < n; ++k) {
    for (Eigen::Index i = n - 1; i >= k; --i) {
      const double dx = static_cast<double>(points[i].first) -
                        static_cast<double>(points[i - k].first);
      if (dx == 0.0) {
        throw std::invalid_argument(
            "Duplicate x-coordinates detected during Newton interpolation");
      }
      d[i] = (d[i] - d[i - 1]) / dx;
    }
  }

  // 2. Convert Newton form to standard monomial basis [c_0, ..., c_{n-1}] in
  // O(n^2)
  Eigen::VectorXd coeffs = Eigen::VectorXd::Zero(n);
  coeffs[n - 1] = d[n - 1];

  for (Eigen::Index k = n - 2; k >= 0; --k) {
    const double x_k = static_cast<double>(points[k].first);
    coeffs[k] = d[k];
    for (Eigen::Index i = k; i < n - 1; ++i) {
      coeffs[i] -= x_k * coeffs[i + 1];
    }
  }

  return Polynomial<Eigen::Dynamic>(std::move(coeffs));
}

}  // namespace detail

/**
 * @brief Constructs an interpolating polynomial from a vector of points.
 */
template <typename Real>
  requires std::is_arithmetic_v<Real>
Polynomial<Eigen::Dynamic> interpolate_newton(
    const std::vector<std::pair<Real, Real>>& points) {
  return detail::interpolate_newton_impl(points);
}

/**
 * @brief Constructs an interpolating polynomial from an initializer list of
 * points.
 *
 * Example: `auto p = interpolate_newton({{0.0, 1.0}, {1.0, 3.0}, {2.0, 7.0}});`
 */
template <typename Real>
  requires std::is_arithmetic_v<Real>
Polynomial<Eigen::Dynamic> interpolate_newton(
    std::initializer_list<std::pair<Real, Real>> points) {
  return detail::interpolate_newton_impl(std::span(points));
}

class BarLagrange {
 private:
  template <typename P>
  static constexpr bool is_Point2D = requires(const P& p) {
    p.x;
    p.y;
  } || requires(const P& p) {
    std::get<0>(p);
    std::get<1>(p);
  } || requires(const P& p) {
    p[0];
    p[1];
  };

  struct Node {
    double x;
    double y;
  };
  std::vector<double> _w;
  std::vector<Node> _points;
  double _c = 1.0;

  // Extracts (x, y) automatically from struct, pair/tuple, or indexable
  // vector/array
  template <typename P>
  static constexpr Node to_node(const P& p) {
    if constexpr (requires {
                    p.x;
                    p.y;
                  }) {
      return {static_cast<double>(p.x), static_cast<double>(p.y)};
    } else if constexpr (requires {
                           std::get<0>(p);
                           std::get<1>(p);
                         }) {
      return {static_cast<double>(std::get<0>(p)),
              static_cast<double>(std::get<1>(p))};
    } else if constexpr (requires {
                           p[0];
                           p[1];
                         }) {
      return {static_cast<double>(p[0]), static_cast<double>(p[1])};
    } else {
      static_assert(sizeof(P) == 0,
                    "Point type must have .x/.y members, support "
                    "std::get<0/1>, or support p[0]/p[1]");
    }
  }

 public:
  BarLagrange() = default;

  template <std::ranges::input_range R>
    requires is_Point2D<std::ranges::range_value_t<R>>
  explicit BarLagrange(R&& points) {
    if constexpr (std::ranges::sized_range<R>) {
      _points.reserve(std::ranges::size(points));
    }
    for (auto&& p : points) {
      _points.push_back(to_node(p));
    }
    build();
  }

  void build() {
    _w.resize(_points.size());
    if (_points.empty()) {
      _c = 1.0;
      return;
    }
    auto [min_it, max_it] = std::ranges::minmax_element(_points, {}, &Node::x);
    double span = max_it->x - min_it->x;
    _c = (span > 0) ? 4.0 / span : 1.0;

    for (int j = 0; j < _w.size(); ++j) {
      double prod = 1.0;
      for (int k = 0; k < _w.size(); ++k) {
        if (k != j) {
          prod = prod * (_points[j].x - _points[k].x) * _c;
        }
      }
      _w[j] = 1.0 / prod;
    }
  }

  double operator()(double x) const {
    if (_points.empty()) {
      throw std::logic_error("Cannot evaluate empty interpolator");
    }
    double num = 0.0;
    double den = 0.0;
    for (int j = 0; j < _points.size(); ++j) {
      double diff = x - _points[j].x;
      if (diff == 0.0) {
        return _points[j].y;
      }
      double coef = _w[j] / diff;
      num += coef * _points[j].y;
      den += coef;
    }
    return num / den;
  }
};

}  // namespace siz