#pragma once

#include <concepts>
#include <functional>

#include "interval.hpp"

namespace siz {

template <typename TF = double, std::floating_point TX = double,
          typename Func = std::function<TF(TX)>>
  requires std::invocable<const Func&, TX> &&
           std::convertible_to<std::invoke_result_t<const Func&, TX>, TF>
class DomainFunc {
 public:
  using ValueType = TF;
  using DomainType = TX;
  using FuncType = Func;

 private:
  Interval<TX> _domain;
  Func _func;

 public:
  DomainFunc(Interval<TX> domain, Func func)
      : _domain(domain), _func(std::move(func)) {}

  template <typename OtherFunc>
    requires(!std::same_as<OtherFunc, Func>) &&
                std::constructible_from<Func, OtherFunc>
  DomainFunc(const DomainFunc<TF, TX, OtherFunc>& other)
      : _domain(other.domain()), _func(other.func()) {}

  [[nodiscard]] constexpr const Interval<TX>& domain() const noexcept {
    return _domain;
  }
  [[nodiscard]] constexpr const Func& func() const noexcept { return _func; }

  [[nodiscard]] constexpr bool contains(TX x) const noexcept {
    return _domain.contains(x);
  }

  [[nodiscard]] TF operator()(TX x) const {
    if (!_domain.contains(x)) {
      throw std::out_of_range("x is outside function domain");
    }
    return _func(x);
  }

  [[nodiscard]] TF eval_unchecked(TX x) const { return _func(x); }
};

template <std::floating_point TX, typename F>
DomainFunc(Interval<TX>, F)
    -> DomainFunc<std::invoke_result_t<const F&, TX>, TX, F>;

template <std::floating_point TX, typename F>
DomainFunc(TX, TX, F)
    -> DomainFunc<std::invoke_result_t<const F&, TX>, TX, F>;
    
}  // namespace siz