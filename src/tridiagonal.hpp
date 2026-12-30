#pragma once
#include <stdexcept>
#include <vector>

namespace siz {
template <typename T>
[[nodiscard]] std::vector<T> solve_tridiagonal(const std::vector<T>& l,
                                               std::vector<T> d,
                                               const std::vector<T>& u,
                                               std::vector<T> r) {
  std::size_t n = d.size();
  if (!(l.size() == n && u.size() == n && r.size() == n)) {
    throw std::invalid_argument("Invalid array size");
  }
  if (n == 0) return {};

  for (std::size_t i = 1; i < n; ++i) {
    if (d[i - 1] == T{0}) {
      throw std::invalid_argument("Division by zero in Thomas algorithm");
    }
    T w = l[i] / d[i - 1];
    d[i] -= u[i - 1] * w;
    r[i] -= r[i - 1] * w;
  }
  std::vector<T> result(n, T{0});
  if (d.back() == T{0}) {
    throw std::runtime_error("Zero Pivot in Thomas algorithm");
  }
  result.back() = r.back() / d.back();
  for (std::size_t i = n - 1; i-- > 0;) {
    if (d[i] == T{0}) {
      throw std::runtime_error("Zero Pivot in Thomas algorithm");
    }
    result[i] = (r[i] - u[i] * result[i + 1]) / d[i];
  }
  return result;
}
}  // namespace siz