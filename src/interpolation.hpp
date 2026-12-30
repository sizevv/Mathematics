#pragma once

#include <algorithm>
#include <array>
#include <concepts>
#include <ranges>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "Eigen/Dense"
#include "domain_func.hpp"
#include "interval.hpp"
#include "piecewise.hpp"
#include "polynomial.hpp"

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
template <typename Real, int Order = Eigen::Dynamic>
  requires std::is_arithmetic_v<Real>
Polynomial<Order> interpolate_newton(
    const std::vector<std::pair<Real, Real>>& points) {
  return detail::interpolate_newton_impl(points);
}

/**
 * @brief Constructs an interpolating polynomial from an initializer list of
 * points.
 *
 * Example: `auto p = interpolate_newton({{0.0, 1.0}, {1.0, 3.0}, {2.0, 7.0}});`
 */
template <typename Real, int Order = Eigen::Dynamic>
  requires std::is_arithmetic_v<Real>
Polynomial<Order> interpolate_newton(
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
  std::size_t _edits = 0;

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

  std::size_t size() const noexcept { return _w.size(); }
  bool empty() const noexcept { return _points.empty(); }
  void clear() noexcept {
    _w.clear();
    _points.clear();
    _edits = 0;
    _c = 1.0;
  }

  void build() {
    _edits = 0;
    _w.resize(_points.size());
    if (_points.empty()) {
      _c = 1.0;
      return;
    }
    auto [min_it, max_it] = std::ranges::minmax_element(_points, {}, &Node::x);
    double span = max_it->x - min_it->x;
    _c = (span > 0) ? 4.0 / span : 1.0;

    for (std::size_t j = 0; j < _w.size(); ++j) {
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
    for (std::size_t j = 0; j < _points.size(); ++j) {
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

  template <typename P>
    requires is_Point2D<P>
  void add_point(const P& p) {
    Node node = to_node(p);

    for (auto& pt : _points) {
      if (pt.x == node.x) {
        pt.y = node.y;
        return;
      }
    }

    if (_points.size() < 2) {
      _points.push_back(node);
      build();
      return;
    }

    double w_new_inv = 1.0;
    for (std::size_t j = 0; j < _points.size(); ++j) {
      double diff = (_points[j].x - node.x) * _c;
      _w[j] /= diff;
      w_new_inv *= -diff;  // (-diff) == (node.x - _points[j].x) * _c
    }

    _points.push_back(node);
    _w.push_back(1.0 / w_new_inv);
    track_mutation();
  }

  void add_point(double x, double y) { add_point(Node{x, y}); }

  void remove_point(std::size_t idx) {
    if (idx >= _points.size()) {
      throw std::out_of_range("Point index out of range");
    }

    double x_rem = _points[idx].x;
    for (std::size_t j = 0; j < _points.size(); ++j) {
      if (j != idx) {
        _w[j] *= (_points[j].x - x_rem) * _c;
      }
    }

    _points.erase(_points.begin() + static_cast<std::ptrdiff_t>(idx));
    _w.erase(_w.begin() + static_cast<std::ptrdiff_t>(idx));

    if (_points.size() < 2) {
      _c = 1.0;
    }
    track_mutation();
  }

 private:
  void track_mutation() {
    if (++_edits >= 128) {
      _edits = 0;
      build();  // Раз в 128 правок освежаем _c и веса без дрейфа точности
    }
  }
};

enum class Extrapolation { None, Linear, Clamp };

inline LinearPolynomial make_linterpolate(double x0, double y0, double x1,
                                          double y1) {
  if (x1 == x0) {
    throw std::invalid_argument(
        "Duplicate x coordinates in linear interpolation");
  }
  double slope = (y1 - y0) / (x1 - x0);
  double intercept = y0 - slope * x0;
  return LinearPolynomial(intercept, slope);
}

template <std::ranges::input_range R>
auto make_piecewise_linear(R&& raw_points,
                           Extrapolation left_extrap = Extrapolation::None,
                           Extrapolation right_extrap = Extrapolation::None) {
  std::vector<std::pair<double, double>> points;
  if constexpr (std::ranges::sized_range<R>) {
    points.reserve(std::ranges::size(raw_points));
  }
  for (auto&& p : raw_points) {
    points.emplace_back(p.first, p.second);
  }

  if (points.size() < 2) {
    throw std::invalid_argument(
        "Need at least 2 points for linear interpolation");
  }

  std::ranges::sort(points, {}, &std::pair<double, double>::first);

  for (std::size_t i = 0; i + 1 < points.size(); ++i) {
    if (points[i].first == points[i + 1].first) {
      throw std::invalid_argument("Points must have distinct x coordinates");
    }
  }

  Piecewise<double, double, LinearPolynomial> pw;

  for (std::size_t i = 0; i + 1 < points.size(); ++i) {
    const bool is_first = (i == 0);
    const bool is_last = (i + 2 == points.size());

    LinearPolynomial lp =
        make_linterpolate(points[i].first, points[i].second,
                          points[i + 1].first, points[i + 1].second);

    const bool extend_left = is_first && (left_extrap == Extrapolation::Linear);
    const bool extend_right =
        is_last && (right_extrap == Extrapolation::Linear);

    const double left =
        extend_left ? Interval<double>::neg_inf : points[i].first;
    const double right =
        extend_right ? Interval<double>::pos_inf : points[i + 1].first;
    const bool right_closed = is_last && !extend_right;

    pw.add(Interval<double>(left, right, !extend_left, right_closed), lp);
  }

  if (left_extrap == Extrapolation::Clamp) {
    pw.add(Interval<double>(Interval<double>::neg_inf, points.front().first,
                            false, false),
           LinearPolynomial(points.front().second, 0.0));
  }
  if (right_extrap == Extrapolation::Clamp) {
    pw.add(Interval<double>(points.back().first, Interval<double>::pos_inf,
                            false, false),
           LinearPolynomial(points.back().second, 0.0));
  }

  return pw;
}

inline auto make_piecewise_linear(
    std::initializer_list<std::pair<double, double>> raw_points,
    Extrapolation left_extrap = Extrapolation::None,
    Extrapolation right_extrap = Extrapolation::None) {
  return make_piecewise_linear(
      std::span<const std::pair<double, double>>(raw_points), left_extrap,
      right_extrap);
}


}  // namespace siz