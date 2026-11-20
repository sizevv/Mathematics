#include <iostream>
#include <tuple>

#include "ode_solver.h"
#include "state.hpp"
#include "steppers.hpp"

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
    opt_no_ls.max_iter = 10; // Limit to 10 iterations so we don't wait forever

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

int main() {
  test();
  std::cout << "==============================================" << std::endl;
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