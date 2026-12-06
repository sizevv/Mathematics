#pragma once

enum class DifferenceMode { Left, Right, Central };

template <typename TF, typename Real,
          DifferenceMode Mode = DifferenceMode::Right>
Real finite_difference(TF&& f, Real x, Real h) {
  if constexpr (Mode == DifferenceMode::Right) {
    Real fx = f(x);
    return (f(x + h) - fx) / h;
  }
  if constexpr (Mode == DifferenceMode::Left) {
    Real fx = f(x);
    return (fx - f(x - h)) / h;
  }
  if constexpr (Mode == DifferenceMode::Central) {
    return (f(x + h) - f(x - h)) / 2 / h;
  }
}

template <typename TF, typename Real,
          DifferenceMode Mode = DifferenceMode::Right>
Real finite_difference(TF&& f, Real x, Real h, Real fx) {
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


