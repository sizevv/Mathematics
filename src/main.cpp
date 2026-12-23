#include <iomanip>
#include <iostream>
#include <tuple>

#include "equations.h"
#include "finite_derivatives.hpp"
#include "ode_solver.h"
#include "optimization.hpp"
#include "state.hpp"
#include "steppers.hpp"
#include "callbacks.hpp"

void test() {
  // Use a 1x1 vector to represent a scalar
  using Vec = Eigen::Matrix<double, 1, 1>;

  // Equation: F(x) = atan(x) = 0 (Root: x = 0)
  auto F = [](const Vec& x) -> Vec {
    Vec res;
    res[0] = std::atan(x[0]);
    return res;
  };

  // Jacobian (derivative): J(x) = 1 / (1 + x^2)
  auto J = [](const Vec& x) -> Eigen::Matrix<double, 1, 1> {
    Eigen::Matrix<double, 1, 1> res;
    res(0, 0) = 1.0 / (1.0 + x[0] * x[0]);
    return res;
  };

  // Very bad initial guess
  Vec x0;
  x0[0] = 100.0;

  std::cout << "Initial point x0 = " << x0[0] << "\n\n";

  // ==========================================
  // TEST 1: WITHOUT Line Search
  // ==========================================
  siz::SolverOptions<Vec> opt_no_ls;
  opt_no_ls.line_search = false;
  opt_no_ls.max_iter = 10;  // Limit to 10 iterations so we don't wait forever

  std::cout << "--- TEST 1: WITHOUT Line Search ---\n";
  auto res_no_ls = siz::newton_solve(F, J, x0, opt_no_ls);

  std::cout << "Converged?: " << (res_no_ls.converged ? "Yes" : "NO") << "\n";
  std::cout << "Result    : " << res_no_ls.X[0] << "\n";
  std::cout << "Residual  : " << res_no_ls.residual << "\n";
  std::cout << "Iterations: " << res_no_ls.iterations << "\n\n";

  // ==========================================
  // TEST 2: WITH Line Search
  // ==========================================
  siz::SolverOptions<Vec> opt_ls;
  opt_ls.line_search = true;
  opt_ls.max_iter = 50;

  std::cout << "--- TEST 2: WITH Line Search ---\n";
  auto res_ls = siz::newton_solve(F, J, x0, opt_ls);

  std::cout << "Converged?: " << (res_ls.converged ? "Yes" : "NO") << "\n";
  std::cout << "Result    : " << res_ls.X[0] << "\n";
  std::cout << "Residual  : " << res_ls.residual << "\n";
  std::cout << "Iterations: " << res_ls.iterations << "\n";
}

void test2() {
  test();
  std::cout << "==============================================" << std::endl;
  using V = siz::State<2>;
  siz::OdeSolver<siz::ImplicitEuler<V>> solver;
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

void test_gradient_descent() {
  std::cout << "=== Testing Gradient Descent on Rosenbrock Function ===\n\n";

  // Use 2D vector for x and y
  using Vec = Eigen::Vector2d;

  // 1. Define the Rosenbrock function: f(x, y) = (1 - x)^2 + 100 * (y - x^2)^2
  // Global minimum is at (1, 1) where f(1, 1) = 0
  auto f = [](const Vec& x) -> double {
    double term1 = 1.0 - x[0];
    double term2 = x[1] - x[0] * x[0];
    return term1 * term1 + 100.0 * term2 * term2;
  };

  // 2. Define the gradient of the Rosenbrock function
  auto grad_f = [](const Vec& x) -> Vec {
    Vec g;
    g[0] = -2.0 * (1.0 - x[0]) - 400.0 * x[0] * (x[1] - x[0] * x[0]);
    g[1] = 200.0 * (x[1] - x[0] * x[0]);
    return g;
  };

  // 3. Configure Optimizer
  // We use the GradientDescent method inside the Optimizer wrapper
  siz::Optimizer<siz::GradientDescent<Vec>> opt;

  // Gradient descent is slow, so we need many iterations
  opt.options().max_iter = 5000;
  opt.options().atol = 1e-6;

  // 4. Set initial guess (Standard starting point for Rosenbrock)
  Vec x0;
  x0 << -1.2, 1.0;

  std::cout << "Initial point: x = " << x0[0] << ", y = " << x0[1] << "\n";
  std::cout << "Initial f(x) : " << f(x0) << "\n\n";

  // 5. Run optimization
  auto result = opt.optimize(f, grad_f, x0);

  // 6. Print results
  std::cout << std::fixed << std::setprecision(6);
  std::cout << "Converged? : " << (result.converged ? "YES" : "NO") << "\n";
  std::cout << "Iterations : " << result.iterations << "\n";
  std::cout << "Final point: x = " << result.X[0] << ", y = " << result.X[1]
            << "\n";
  std::cout << "Final f(x) : " << result.f_val << "\n";

  // Check against expected minimum (1, 1)
  double dist_to_min = (result.X - Vec::Ones()).norm();
  std::cout << "Distance to true minimum (1,1): " << dist_to_min << "\n";
  std::cout << "=====================================================\n\n";
}

void test_bfgs() {
  std::cout << "=== Testing BFGS on Rosenbrock Function ===\n\n";

  using Vec = Eigen::Vector2d;

  // Rosenbrock function: f(x, y) = (1 - x)^2 + 100 * (y - x^2)^2
  auto f = [](const Vec& x) -> double {
    double term1 = 1.0 - x[0];
    double term2 = x[1] - x[0] * x[0];
    return term1 * term1 + 100.0 * term2 * term2;
  };

  // Gradient of the Rosenbrock function
  /*auto grad_f = [](const Vec& x) -> Vec {
    Vec g;
    g[0] = -2.0 * (1.0 - x[0]) - 400.0 * x[0] * (x[1] - x[0] * x[0]);
    g[1] = 200.0 * (x[1] - x[0] * x[0]);
    return g;
  };*/

  // 1. Create BFGS Optimizer
  siz::Optimizer<siz::BFGS<Vec>> opt;

  // BFGS is much faster than Gradient Descent, so we need fewer iterations
  opt.options().max_iter = 100;
  opt.options().atol = 1e-6;

  // 2. Standard starting point for Rosenbrock
  Vec x0;
  x0 << -1.2, 1.0;

  std::cout << "Initial point: x = " << x0[0] << ", y = " << x0[1] << "\n";
  std::cout << "Initial f(x) : " << f(x0) << "\n\n";

  // 3. Run optimization
  // (Assuming you haven't uncommented the callback yet, so just 3 arguments)
  auto callback = [&](int i, Vec x, Vec::RealScalar f, Vec g) {
    std::cout << "Iteration " << i << ": x[0] = " << x[0] << ", x[1] = " << x[1]
              << ", f(x) = " << f << std::endl;
  };

  auto grad_f = [&](const Vec& x) -> Vec {
    return siz::gradient(f, x, {0.0001, 0.0001});
  };
  auto result = opt.optimize(f, grad_f, x0, callbacks::opt::print<Vec>());

  // 4. Print results
  std::cout << std::fixed << std::setprecision(6);
  std::cout << "Converged? : " << (result.converged ? "YES" : "NO") << "\n";
  std::cout << "Iterations : " << result.iterations << "\n";
  std::cout << "Final point: x = " << result.X[0] << ", y = " << result.X[1]
            << "\n";
  std::cout << "Final f(x) : " << result.f_val << "\n";

  double dist_to_min = (result.X - Vec::Ones()).norm();
  std::cout << "Distance to true minimum (1,1): " << dist_to_min << "\n";
  std::cout << "=====================================================\n\n";
}

void test_bisection() {
  auto f = [](double x) { return x * x - 4.0; };

  // Ищем корень на отрезке [0, 5]
  double root = siz::bisection_solve(f, 0.0, 5.0, 1e-8);

  std::cout << "Root: " << root << std::endl;  // Должно быть 2.0

  // Проверка на отсутствие корня (f(x) = x^2 + 4 всегда > 0)
  auto no_root_f = [](double x) { return x * x + 4.0; };
  double nan_root = siz::bisection_solve(no_root_f, 0.0, 5.0);
  std::cout << "No root: " << nan_root << std::endl;  // Должно быть nan
}

int main() {
  test_bfgs();

  // test2();
  return 0;
}