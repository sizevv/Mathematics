#pragma once

#include <vector>
#include <string>

namespace siz {

namespace callbacks {
/// @brief Returns a callback that forwards to all `cbs`, in order.
template <typename... Callbacks>
auto compose(Callbacks&&... cbs) {
  return [cbs...](auto iter, auto&& x, auto fx, auto&& g) {
    (cbs(iter, x, fx, g), ...);
  };
}
}  // namespace callbacks

namespace callbacks::opt {

/// @brief Returns a callback that prints progress to `os`.
/// @param os Stream to print to (default: std::cerr)
/// @param print_x If true, prints full x vector; otherwise only |x|
template <typename Vec>
auto print(std::ostream& os = std::cout, int prec = 6) {
  using Real = typename Vec::RealScalar;
  constexpr int W_ITER = 8;
  constexpr int W_F = 14;
  constexpr int W_G = 14;
  constexpr int W_X = 12;

  return [&os, prec](std::size_t iter, const Vec& x, Real fx, const Vec& g) {
    os << std::right;

    if (iter == 0) {
      os << std::setw(W_ITER) << "iter" << std::setw(W_F) << "f"
         << std::setw(W_G) << "|g|"
         << "  ";
      for (Eigen::Index i = 0; i < x.size(); ++i) {
        if (i > 0) os << ' ';
        os << std::setw(W_X) << ("x[" + std::to_string(i) + "]");
      }
      os << '\n';
    }

    os << std::setw(W_ITER) << iter << std::setprecision(prec) << std::setw(W_F)
       << fx << std::setw(W_G) << g.norm() << "  ";
    for (Eigen::Index i = 0; i < x.size(); ++i) {
      if (i > 0) os << ' ';
      os << std::setw(W_X) << x[i];
    }
    os << '\n';
  };
}

/// @brief Returns a callback that appends every iteration to `history`.
struct IterRecord {
  std::size_t iter;
  Eigen::VectorXd x;
  double f;
  Eigen::VectorXd g;
};

template <typename Vec>
auto history(std::vector<IterRecord>& out) {
  using Real = typename Vec::RealScalar;
  return [&out](std::size_t iter, const Vec& x, Real fx, const Vec& g) {
    out.push_back({iter, x, fx, g});
  };
}

}  // namespace callbacks::opt

namespace callbacks::integ {

/// @brief Returns a callback that prints progress to `os`.
/// @param os Stream to print to (default: std::cerr)
/// @param print_x If true, prints full x vector; otherwise only |x|
template <typename Vec>
auto print(std::ostream& os = std::cout, int prec = 6) {
  using Real = typename Vec::RealScalar;
  constexpr int W_ITER = 8;
  constexpr int W_X = 14;
  constexpr int W_FX = 14;

  return [&os, prec](std::size_t iter, Real x, const Vec& fx) {
    os << std::right;

    if (iter == 0) {
      os << std::setw(W_ITER) << "iter" << std::setw(W_X) << "x"
         << "  ";
      for (Eigen::Index i = 0; i < fx.size(); ++i) {
        if (i > 0) os << ' ';
        os << std::setw(W_FX) << ("f(x)[" + std::to_string(i) + "]");
      }
      os << '\n';
    }

    std::string iter_string;
    static constexpr std::size_t FINAL_ITER = std::size_t(-1);
    if(iter == FINAL_ITER){
      iter_string = "FINAL";
    }else{
      iter_string = std::to_string(iter);
    }

    os << std::setw(W_ITER) << iter_string << std::setprecision(prec) << std::setw(W_X)
       << x << "  ";
    for (Eigen::Index i = 0; i < fx.size(); ++i) {
      if (i > 0) os << ' ';
      os << std::setw(W_FX) << fx[i];
    }
    os << '\n';
  };
}

/// @brief Returns a callback that appends every iteration to `history`.
struct IterRecord {
  std::size_t iter;
  Eigen::VectorXd::RealScalar x;
  Eigen::VectorXd fx;
};

template <typename Vec>
auto history(std::vector<IterRecord>& out) {
  using Real = typename Vec::RealScalar;
  return [&out](std::size_t iter, Real x, const Vec& fx) {
    out.push_back({iter, x, fx});
  };
}

}  // namespace callbacks::integ

}  // namespace siz