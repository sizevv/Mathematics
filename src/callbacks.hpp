#include <vector>
namespace siz {
namespace callbacks::opt {

/// @brief Returns a callback that prints progress to `os`.
/// @param os Stream to print to (default: std::cerr)
/// @param print_x If true, prints full x vector; otherwise only |x|
template <typename Vec>
auto print(std::ostream& os = std::cerr, int prec = 6) {
  using Real = typename Vec::RealScalar;
  constexpr int W_ITER = 6;
  constexpr int W_F    = 14;
  constexpr int W_G    = 14;
  constexpr int W_X    = 12;

  return [&os, prec](std::size_t iter, const Vec& x, Real fx, const Vec& g) {
    os << std::right;

    if (iter == 0) {
      os << std::setw(W_ITER) << "iter"
         << std::setw(W_F)    << "f"
         << std::setw(W_G)    << "|g|"
         << "  ";
      for (Eigen::Index i = 0; i < x.size(); ++i) {
        if (i > 0) os << ' ';
        os << std::setw(W_X) << ("x[" + std::to_string(i) + "]");
      }
      os << '\n';
    }

    os << std::setw(W_ITER) << iter
       << std::setprecision(prec)
       << std::setw(W_F)    << fx
       << std::setw(W_G)    << g.norm()
       << "  ";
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

/// @brief Returns a callback that forwards to all `cbs`, in order.
template <typename... Callbacks>
auto compose(Callbacks&&... cbs) {
  return [cbs...](auto iter, auto&& x, auto fx, auto&& g) {
    (cbs(iter, x, fx, g), ...);
  };
}

}  // namespace callbacks

}  // namespace siz