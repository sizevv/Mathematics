#pragma once
#include "Eigen/Dense"

namespace siz {

/// @brief Alias for static vector
/// @tparam N Vector size
template <int N>
using State = Eigen::Matrix<double, N, 1>;

/// @brief Alias for dynamic vector
using DynamicState = Eigen::VectorXd;

} // namespace siz