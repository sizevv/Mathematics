#pragma once

#include <algorithm>
#include <concepts>
#include <functional>
#include <iterator>
#include <limits>

namespace siz {
template <typename TF = double, std::floating_point TX = double,
          typename Func = std::function<TF(TX)>>
  requires std::invocable<const Func&, TX> &&
           std::convertible_to<std::invoke_result_t<const Func&, TX>, TF>
class Piecewise {
 public:
  using ValueType = TF;
  using DomainType = TX;
  using FuncType = Func;
  using PieceType = DomainFunc<TF, TX, Func>;

 private:
  std::vector<PieceType> _pieces;

  [[nodiscard]] auto find_piece(TX x) const noexcept {
    if (_pieces.empty() || std::isnan(x)) {
      return _pieces.end();
    }

    // First piece with left() > x
    auto it = std::ranges::upper_bound(
        _pieces, x, {}, [](const auto& p) { return p.domain().left(); });

    if (it == _pieces.begin()) {
      return _pieces.end();  // x is strictly to the left of the first interval
    }

    --it;
    if (it->contains(x)) {
      return it;
    }

    // Handle adjacent boundary tie-break: e.g., (-inf, 0] followed by (0, +inf)
    // at x = 0
    if (it != _pieces.begin()) {
      auto prev = std::prev(it);
      if (prev->contains(x)) {
        return prev;
      }
    }

    return _pieces.end();  // x is in a gap or to the right of the last interval
  }

 public:
  Piecewise() noexcept = default;

  Piecewise(std::initializer_list<PieceType> pieces) {
    _pieces.reserve(pieces.size());
    for (const auto& p : pieces) {
      add(p);
    }
  }

  template <std::ranges::input_range R>
    requires std::convertible_to<std::ranges::range_reference_t<R>, PieceType>
  explicit Piecewise(R&& pieces) {
    if constexpr (std::ranges::sized_range<R>) {
      _pieces.reserve(std::ranges::size(pieces));
    }
    for (auto&& p : pieces) {
      add(std::forward<decltype(p)>(p));
    }
  }

  [[nodiscard]] std::size_t size() const noexcept { return _pieces.size(); }
  [[nodiscard]] bool empty() const noexcept { return _pieces.empty(); }
  void clear() noexcept { _pieces.clear(); }
  [[nodiscard]] const std::vector<PieceType>& pieces() const noexcept {
    return _pieces;
  }

  void add(PieceType piece) {
    auto it = std::ranges::lower_bound(
        _pieces, piece.domain().left(), {},
        [](const auto& p) { return p.domain().left(); });

    if (it != _pieces.begin() &&
        std::prev(it)->domain().overlaps(piece.domain())) {
      throw std::invalid_argument("Piece overlaps with previous interval");
    }
    if (it != _pieces.end() && it->domain().overlaps(piece.domain())) {
      throw std::invalid_argument("Piece overlaps with next interval");
    }

    _pieces.insert(it, std::move(piece));
  }

  template <typename F>
    requires std::constructible_from<PieceType, Interval<TX>, F>
  void add(Interval<TX> domain, F&& func) {
    add(PieceType(domain, std::forward<F>(func)));
  }

  [[nodiscard]] bool contains(TX x) const noexcept {
    return find_piece(x) != _pieces.end();
  }

  [[nodiscard]] TF operator()(TX x) const {
    if (_pieces.empty()) {
      throw std::logic_error("Cannot evaluate empty piecewise function");
    }
    auto it = find_piece(x);
    if (it == _pieces.end()) {
      return std::numeric_limits<TF>::quiet_NaN();
    }
    return it->eval_unchecked(x);
  }
};

}  // namespace siz