#include <iomanip>
#include <iostream>
#include <tuple>

#include "Eigen/Dense"
#include "callbacks.hpp"
#include "equations.h"
#include "finite_derivatives.hpp"
#include "ode_solver.h"
#include "optimization.hpp"
#include "state.hpp"
#include "steppers.hpp"

void test_bfgs() {
  std::cout << "=== Testing BFGS on Rosenbrock Function ===\n\n";
  std::cout << std::defaultfloat;

  using Vec = Eigen::Vector2d;

  // Rosenbrock: f(x, y) = (1 - x)^2 + 100 * (y - x^2)^2
  auto f = [](const Vec& x) -> double {
    double term1 = 1.0 - x[0];
    double term2 = x[1] - x[0] * x[0];
    return term1 * term1 + 100.0 * term2 * term2;
  };

  // Градиент через конечные разности
  auto grad_f = [&](const Vec& x) -> Vec {
    return siz::gradient(f, x, Vec(1e-4, 1e-4));
  };

  // Optimizer теперь templated на Vec, не на Method
  siz::Optimizer<Vec> opt;
  opt.options().max_iter = 100;
  opt.options().atol = 1e-6;

  Vec x0;
  x0 << -1.2, 1.0;

  std::cout << "Initial point: x = " << x0[0] << ", y = " << x0[1] << "\n";
  std::cout << "Initial f(x) : " << f(x0) << "\n\n";

  // Method — template-параметр optimize:
  auto result = opt.optimize<siz::BFGS<Vec>>(f, grad_f, x0,
                                             siz::callbacks::opt::print<Vec>());

  std::cout << std::setprecision(6);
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

void test_integrate() {
  std::cout << std::defaultfloat;
  using Vec = Eigen::Vector2d;
  siz::Integrator<Vec> integrator;

  auto f = [&](double x, const Vec& y) {
    Vec result;
    double pos = y[0];
    double vel = y[1];

    result << vel, -pos;
    return result;
  };

  Vec y0 = {1.0, 0.0};

  siz::IntegrationPlan<Vec> ip(y0);
  ip.callback = siz::callbacks::integ::print<Vec>(std::cout, 11);
  ip.event_func = [](std::size_t iter, double t, const Vec& y) {
    return (t - 1.0);
  };
  integrator.integrate<siz::RK4<Vec>>(f, ip, 0.1);

  return;
}

int main() {
  // test_bfgs();

  test_integrate();

  // test2();
  return 0;
}