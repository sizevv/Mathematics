#include <iostream>
#include <tuple>

#include "Eigen/Dense"
#include "ode_solver.h"
#include "state.hpp"
#include "steppers.hpp"

int main() {
  using V = siz::State<2>;
  siz::OdeSolver<siz::RK4<V>> solver;
  solver.settings().h = 1e-2;

  solver.plan().x0 = 0.0;
  solver.plan().y0 = {10.0, 0.0};
  solver.plan().event_func = [](double x, V) { return -(x - 10.0); };

  int id = 0;
  solver.plan().callback = [&id](double x, V y) {
    std::cout << id++ << ". x = " << x << ", y[0] = " << y[0] << '\n';
  };

  auto f = [](double t, V y) -> V {
    auto [x, Vx] = std::tie(y[0], y[1]);
    return {Vx, -2.0 * x}; 
    };
  V result = solver.solve(f);

  std::cout << "Final result: " << result[0] << std::endl;
}