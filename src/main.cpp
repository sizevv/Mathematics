#include <iostream>
#include "Eigen/Dense"
#include "ode_solver.h"
#include "steppers.hpp"

int main() {
  using V = Eigen::Vector2d;

  // 1. Create the solver
  siz::OdeSolver<siz::RK4<V>> solver;

  // 2. Configure settings & stepper
  solver.settings().h = 1e-2;
  // solver.stepper().newton_opt.rtol = 1e-10; // if needed

  // 3. Configure the plan
  solver.plan().x0 = 0.0;
  solver.plan().y0 = {10.0, 0.0};
  solver.plan().event_func = [](double x, V) { return -(x - 10.0); };
  
  int id = 0;
  solver.plan().callback = [&id](double x, V y) {
    std::cout << id++ << ". x = " << x << ", y[0] = " << y[0] << '\n';
  };

  // 4. Run
  auto f = [](double, V y) -> V { return { y[1], -2.0 * y[0] }; };
  V result = solver.solve(f);

  std::cout << "Final result: " << result[0] << std::endl;
}