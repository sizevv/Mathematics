#pragma once
#include "Eigen/Dense"

namespace siz {

template <int N>
using State = Eigen::Matrix<double, N, 1>;

using DynamicState = Eigen::VectorXd;

} // namespace siz