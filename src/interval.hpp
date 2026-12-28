#pragma once

#include <cmath>
#include <concepts>
#include <functional>
#include <limits>
#include <ostream>
#include <stdexcept>

namespace siz {

template <std::floating_point TX = double>
class Interval {
 private:
  TX _left;
  TX _right;
  bool _left_closed = true;
  bool _right_closed = false;

 public:
  static constexpr TX neg_inf = -std::numeric_limits<TX>::infinity();
  static constexpr TX pos_inf = std::numeric_limits<TX>::infinity();
  constexpr Interval(TX left, TX right, bool left_closed = true,
                     bool right_closed = false)
      : _left(left),
        _right(right),
        _left_closed(left_closed),
        _right_closed(right_closed) {
    if (std::isnan(_left) || std::isnan(_right)) {
      throw std::invalid_argument("Interval bounds cannot be NaN");
    }
    if (_left > _right ||
        (_left == _right && !(_left_closed && _right_closed))) {
      throw std::invalid_argument("Right must be greater than left");
    }
    if (_left == neg_inf) _left_closed = false;
    if (_right == pos_inf) _right_closed = false;
  }

  [[nodiscard]] constexpr TX left() const noexcept { return _left; }
  [[nodiscard]] constexpr TX right() const noexcept { return _right; }
  [[nodiscard]] constexpr bool left_closed() const noexcept {
    return _left_closed;
  }
  [[nodiscard]] constexpr bool right_closed() const noexcept {
    return _right_closed;
  }
  [[nodiscard]] constexpr bool left_open() const noexcept {
    return !_left_closed;
  }
  [[nodiscard]] constexpr bool right_open() const noexcept {
    return !_right_closed;
  }

  [[nodiscard]] static constexpr Interval closed(TX left, TX right) {
    return Interval(left, right, true, true);
  }
  [[nodiscard]] static constexpr Interval open(TX left, TX right) {
    return Interval(left, right, false, false);
  }
  [[nodiscard]] static constexpr Interval all() {
    return Interval(neg_inf, pos_inf, false, false);
  }

  [[nodiscard]] constexpr bool to_left(TX x) const noexcept {
    if (_left_closed) return x < _left;
    return x <= _left;
  }

  [[nodiscard]] constexpr bool to_right(TX x) const noexcept {
    if (_right_closed) return x > _right;
    return x >= _right;
  }

  [[nodiscard]] constexpr bool contains(TX x) const noexcept {
    if (std::isnan(x)) return false;
    return (!to_left(x) && !to_right(x));
  }

  [[nodiscard]] constexpr bool contains(const Interval& other) const noexcept {
    const bool ok_left =
        (_left < other._left) ||
        (_left == other._left && (!other._left_closed || _left_closed));

    const bool ok_right =
        (_right > other._right) ||
        (_right == other._right && (!other._right_closed || _right_closed));

    return ok_left && ok_right;
  }

  [[nodiscard]] constexpr bool overlaps(const Interval& other) const noexcept {
    const bool this_before =
        (_right < other._left) ||
        (_right == other._left && !(_right_closed && other._left_closed));

    const bool other_before =
        (other._right < _left) ||
        (other._right == _left && !(other._right_closed && _left_closed));

    return !this_before && !other_before;
  }

  constexpr TX length() const noexcept { return _right - _left; }

  constexpr bool operator==(const Interval&) const noexcept = default;
};

template <std::floating_point TX>
std::ostream& operator<<(std::ostream& os, const Interval<TX>& interval) {
  char bracket = interval.left_closed() ? '[' : '(';
  os << bracket;
  if (interval.left() == Interval<TX>::neg_inf) {
    os << "-inf";
  } else {
    os << interval.left();
  }
  os << "; ";
  if (interval.right() == Interval<TX>::pos_inf) {
    os << "inf";
  } else {
    os << interval.right();
  }
  bracket = interval.right_closed() ? ']' : ')';
  os << bracket;
  return os;
}

}  // namespace siz