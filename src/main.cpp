#include <iomanip>
#include <iostream>
#include <tuple>

#include "Eigen/Dense"
#include "callbacks.hpp"
#include "equations.hpp"
#include "finite_derivatives.hpp"
#include "interpolation.hpp"
#include "ode_solver.hpp"
#include "optimization.hpp"
#include "polynomial.hpp"
#include "state.hpp"
#include "steppers.hpp"

void test_bar_lagrange() {
  struct Point {
    double x;
    double y;
  };

  // Эталонный полином: f(x) = x^2 - 2x + 3
  auto f = [](double x) { return x * x - 2.0 * x + 3.0; };

  std::vector<Point> pts = {{0.0, f(0.0)}, {1.0, f(1.0)}, {3.0, f(3.0)}};
  siz::BarLagrange interp(pts);

  std::cout << std::fixed << std::setprecision(4);
  std::cout << "=== 1. Basic interpolation (3 points) ===\n";
  for (double x : {0.0, 0.5, 2.0, 3.0}) {
    std::cout << "x = " << x << " -> interp = " << interp(x)
              << " (exact = " << f(x) << ")\n";
  }

  std::cout << "\n=== 2. Adding point x = 4.0 ===\n";
  interp.add_point(4.0, f(4.0));
  std::cout << "size = " << interp.size() << ", interp(2.5) = " << interp(2.5)
            << " (exact = " << f(2.5) << ")\n";

  std::cout << "\n=== 3. Removing point id = 1 (x = 1.0) ===\n";
  interp.remove_point(1);
  std::cout << "size = " << interp.size() << ", interp(2.5) = " << interp(2.5)
            << " (exact = " << f(2.5) << ")\n";
}

void demo_polynomial() {
  using siz::LinearPolynomial;
  using siz::Polynomial;
  using siz::print;

  // 1. Фиксированные полиномы (LinearPolynomial = Polynomial<1>)
  LinearPolynomial f1(2.0, 3.0);   // 2 + 3x
  LinearPolynomial f2(1.0, -4.0);  // 1 - 4x

  std::cout << "=== Fixed Order ===\n";
  std::cout << "f1 = ";
  print(f1);
  std::cout << '\n';
  std::cout << "f2 = ";
  print(f2);
  std::cout << '\n';

  std::cout << "f1 + f2 = ";
  print(f1 + f2);
  std::cout << '\n';
  std::cout << "f1 - f2 = ";
  print(f1 - f2);
  std::cout << '\n';
  std::cout << "f1 * f2 = ";
  print(f1 * f2);
  std::cout << '\n';  // Получится Polynomial<2>
  std::cout << "2.5 * f1 = ";
  print(2.5 * f1);
  std::cout << "\n\n";

  // 2. Динамические полиномы разной степени
  Polynomial<> p1{1.0, -1.0};            // 1 - x
  Polynomial<> p2{2.0, 0.0, 3.0, -1.0};  // 2 + 3x^2 - x^3

  std::cout << "=== Dynamic Order ===\n";
  std::cout << "p1 = ";
  print(p1);
  std::cout << '\n';
  std::cout << "p2 = ";
  print(p2);
  std::cout << '\n';

  std::cout << "p1 + p2 = ";
  print(p1 + p2);
  std::cout << '\n';
  std::cout << "p1 * p2 = ";
  print(p1 * p2);
  std::cout << '\n';

  // 3. Смешанное умножение (фиксированный * динамический) и другая переменная
  auto mixed = f1 * p2;
  std::cout << "f1 * p2 (var t) = ";
  print(mixed, std::cout, "t");
  std::cout << "\n";
  std::cout << "Value at t = 2: " << mixed(2.0) << '\n';
}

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
    return (t - 2.0);
  };
  ip.x_events.push({1.0, "Final point"});
  ip.x_events.push({0.1, "Point 0.1"});
  ip.finish_on_empty = false;
  integrator.integrate<siz::RK4<Vec>>(f, ip, 0.15);

  return;
}

void test_mega_ai() {
  using Vec = Eigen::Vector2d;
  using Real = double;

  // ── helpers ──────────────────────────────────────────────────────────────
  struct Entry {
    std::size_t iter;
    Real x;
    Vec y;
  };

  auto approx = [](Real a, Real b, Real tol = 1e-10) {
    return std::abs(a - b) < tol;
  };
  auto approx_vec = [](const Vec& a, const Vec& b, Real tol = 1e-10) {
    return (a - b).norm() < tol;
  };

  auto f = [](Real, const Vec& y) -> Vec {
    Vec r;
    r << y[1], -y[0];  // harmonic oscillator: y = [cos t, -sin t]
    return r;
  };

  auto const_never_trigger = [](std::size_t, Real, const Vec&) {
    return Real(1);
  };

  int passed = 0, failed = 0;
  auto check = [&](bool cond, const std::string& name) {
    std::cout << (cond ? "  [OK]   " : "  [FAIL] ") << name << "\n";
    (cond ? passed : failed)++;
  };

  // ══════════════════════════════════════════════════════════════════════════
  // Test 1: RK4 accuracy
  // ══════════════════════════════════════════════════════════════════════════
  std::cout << "Test 1: RK4 accuracy (h=0.01, t: 0 -> 1)\n";
  {
    std::vector<Entry> trace;
    siz::Integrator<Vec> integ;
    siz::IntegrationPlan<Vec> ip(Vec{1.0, 0.0});
    ip.callback = [&](std::size_t i, Real x, const Vec& y) {
      trace.push_back({i, x, y});
    };
    ip.event_func = const_never_trigger;
    ip.event_func = [](std::size_t, Real t, const Vec&) { return t - 1.0; };
    ip.finish_on_empty = false;

    integ.integrate<siz::RK4<Vec>>(f, ip, 0.01);

    Vec expected{std::cos(1.0), -std::sin(1.0)};
    Real err = (trace.back().y - expected).norm();
    check(err < 1e-7, "error at t=1 < 1e-7 (got " + std::to_string(err) + ")");
    check(approx(trace.back().x, 1.0, 1e-12), "final x == 1.0");
    check(trace.back().iter == std::numeric_limits<std::size_t>::max(),
          "final iter == FINAL_ITER marker");
  }

  // ══════════════════════════════════════════════════════════════════════════
  // Test 2: EventX trigger ordering (descending push → ascending trigger)
  // ══════════════════════════════════════════════════════════════════════════
  std::cout << "Test 2: EventX ordering {0.1, 0.3, 1.0}\n";
  {
    std::vector<Real> triggers;
    siz::Integrator<Vec> integ;
    siz::IntegrationPlan<Vec> ip(Vec{1.0, 0.0});
    ip.callback = [](std::size_t, Real, const Vec&) {};
    ip.event_func = const_never_trigger;
    ip.x_events = siz::create_event_stack<Vec>(
        [&](std::size_t, Real t, const Vec&) { triggers.push_back(t); },
        {0.3, 1.0, 0.1});
    ip.finish_on_empty = true;

    integ.integrate<siz::RK4<Vec>>(f, ip, 0.01);

    check(triggers.size() == 3, "3 events fired");
    check(approx(triggers[0], 0.1, 1e-12), "first at 0.1");
    check(approx(triggers[1], 0.3, 1e-12), "second at 0.3");
    check(approx(triggers[2], 1.0, 1e-12), "third at 1.0");
  }

  // ══════════════════════════════════════════════════════════════════════════
  // Test 3: Snap-to-grid after EventX
  // grid = 0.15, EventX at 0.1 and 1.0 → x = 0, 0.1*, 0.15, 0.30, ...,
  // 0.90, 1.0*
  // ══════════════════════════════════════════════════════════════════════════
  std::cout << "Test 3: snap-to-grid after EventX (h=0.15, events 0.1 & 1.0)\n";
  {
    std::vector<Entry> trace;
    siz::Integrator<Vec> integ;
    siz::IntegrationPlan<Vec> ip(Vec{1.0, 0.0});
    ip.callback = [&](std::size_t i, Real x, const Vec& y) {
      trace.push_back({i, x, y});
    };
    ip.event_func = const_never_trigger;
    ip.x_events = siz::create_event_stack<Vec>(
        [](std::size_t, Real, const Vec&) {}, {0.1, 1.0});
    ip.finish_on_empty = true;

    integ.integrate<siz::RK4<Vec>>(f, ip, 0.15);

    std::vector<Real> xs;
    for (auto& e : trace) xs.push_back(e.x);

    // Ожидаем: 0, 0.1(event), 0.15, 0.30, 0.45, 0.60, 0.75, 0.90, 1.0(event)
    const std::vector<Real> expected_xs = {0.0,  0.1,  0.15, 0.30, 0.45,
                                           0.60, 0.75, 0.90, 1.0};
    check(xs.size() == expected_xs.size(),
          "x count == 9 (got " + std::to_string(xs.size()) + ")");
    if (xs.size() == expected_xs.size()) {
      bool all_match = true;
      for (std::size_t i = 0; i < xs.size(); ++i) {
        if (!approx(xs[i], expected_xs[i], 1e-9)) {
          all_match = false;
          std::cout << "    mismatch at " << i << ": got " << xs[i]
                    << ", expected " << expected_xs[i] << "\n";
        }
      }
      check(all_match, "x sequence matches expected grid+events");
    }
  }

  // ══════════════════════════════════════════════════════════════════════════
  // Test 4: event_func crossing — no snap (halving only)
  // ══════════════════════════════════════════════════════════════════════════
  std::cout << "Test 4: event_func crossing at 0.5, no snap (h=0.15)\n";
  {
    std::vector<Entry> trace;
    siz::Integrator<Vec> integ;
    siz::IntegrationPlan<Vec> ip(Vec{1.0, 0.0});
    ip.callback = [&](std::size_t i, Real x, const Vec& y) {
      trace.push_back({i, x, y});
    };
    ip.event_func = [](std::size_t, Real t, const Vec&) { return t - 0.5; };
    ip.finish_on_empty = false;

    integ.integrate<siz::RK4<Vec>>(f, ip, 0.15);

    check(approx(trace.back().x, 0.5, 1e-9),
          "stopped near t=0.5 (got " + std::to_string(trace.back().x) + ")");
    check(trace.back().iter == std::numeric_limits<std::size_t>::max(),
          "final iter == FINAL_ITER");

    // Проверяем что не было ложных snap к 0.60 (следующая grid-точка после
    // 0.4875)
    bool jumped_to_grid = false;
    for (auto& e : trace) {
      if (e.x > 0.51 && e.x < 0.60)
        jumped_to_grid = true;  // только 0.4875 expected, не 0.60
    }
    check(!jumped_to_grid,
          "no snap jump to grid 0.60 after event_func crossing");
  }

  // ══════════════════════════════════════════════════════════════════════════
  // Test 5: event_func = sin(t) - 0.5, first crossing at π/6 ≈ 0.5236
  // ══════════════════════════════════════════════════════════════════════════
  std::cout << "Test 5: event_func = sin(t) - 0.5, first crossing at pi/6\n";
  {
    std::vector<Entry> trace;
    siz::Integrator<Vec> integ;
    siz::IntegrationPlan<Vec> ip(Vec{1.0, 0.0});
    ip.callback = [&](std::size_t i, Real x, const Vec& y) {
      trace.push_back({i, x, y});
    };
    ip.event_func = [](std::size_t, Real t, const Vec&) {
      return std::sin(t) - 0.5;
    };
    ip.finish_on_empty = false;

    integ.integrate<siz::RK4<Vec>>(f, ip, 0.15);

    Real expected = std::asin(0.5);  // π/6
    check(approx(trace.back().x, expected, 1e-6),
          "stopped at pi/6 (got " + std::to_string(trace.back().x) + ")");
  }

  // ══════════════════════════════════════════════════════════════════════════
  // Test 6: PRECISION_MODE::STATE
  // ══════════════════════════════════════════════════════════════════════════
  std::cout << "Test 6: PRECISION_MODE::STATE, y_precision=1e-6\n";
  {
    std::vector<Entry> trace;
    siz::Integrator<Vec> integ;
    integ.settings().precision_mode = siz::PRECISION_MODE::STATE;
    integ.settings().y_precision = 1e-6;

    siz::IntegrationPlan<Vec> ip(Vec{1.0, 0.0});
    ip.callback = [&](std::size_t i, Real x, const Vec& y) {
      trace.push_back({i, x, y});
    };
    ip.event_func = [](std::size_t, Real t, const Vec&) { return t - 0.5; };
    ip.finish_on_empty = false;

    integ.integrate<siz::RK4<Vec>>(f, ip, 0.15);

    Real err = std::abs(trace.back().x - 0.5);
    check(err < 1e-6, "|x - 0.5| < 1e-6 (got " + std::to_string(err) + ")");
  }

  // ══════════════════════════════════════════════════════════════════════════
  // Test 7: EventX behind x0 → drained at start
  // ══════════════════════════════════════════════════════════════════════════
  std::cout << "Test 7: EventX behind x0=0.5 → {0.2, 0.4} drained at start\n";
  {
    std::vector<Real> triggers;
    siz::Integrator<Vec> integ;
    siz::IntegrationPlan<Vec> ip(Vec{std::cos(0.5), -std::sin(0.5)});
    ip.x0 = 0.5;
    ip.callback = [](std::size_t, Real, const Vec&) {};
    ip.event_func = const_never_trigger;
    ip.x_events = siz::create_event_stack<Vec>(
        [&](std::size_t, Real t, const Vec&) { triggers.push_back(t); },
        {0.2, 0.4, 0.6, 1.0});
    ip.finish_on_empty = true;

    integ.integrate<siz::RK4<Vec>>(f, ip, 0.1);

    check(triggers.size() == 4, "all 4 events fired");
    check(approx(triggers[0], 0.5, 1e-12),
          "drained event reports current x=0.5");
    check(approx(triggers[1], 0.5, 1e-12), "second drained also reports x=0.5");
    check(approx(triggers[2], 0.6, 1e-12), "0.6 fires at its position");
    check(approx(triggers[3], 1.0, 1e-12), "1.0 fires at its position");
  }

  // ══════════════════════════════════════════════════════════════════════════
  // Test 8: h_step honored (0.1, not default 0.15)
  // ══════════════════════════════════════════════════════════════════════════
  std::cout << "Test 8: h_step=0.25 honored, x on 0.25 grid up to event 1.0\n";
  {
    std::vector<Entry> trace;
    siz::Integrator<Vec> integ;
    siz::IntegrationPlan<Vec> ip(Vec{1.0, 0.0});
    ip.callback = [&](std::size_t i, Real x, const Vec& y) {
      trace.push_back({i, x, y});
    };
    ip.event_func = const_never_trigger;
    ip.x_events = siz::create_event_stack<Vec>(
        [](std::size_t, Real, const Vec&) {}, {1.0});
    ip.finish_on_empty = true;

    const Real h = 0.25;
    integ.integrate<siz::RK4<Vec>>(f, ip, h);

    check(trace.size() == 5,
          "5 trace points (got " + std::to_string(trace.size()) + ")");
    check(approx(trace.back().x, 1.0, 1e-12), "final x == 1.0");

    bool all_on_grid = true;
    for (std::size_t i = 1; i < trace.size(); ++i) {
      if (!approx(trace[i].x, i * h, 1e-9)) {  // ← i * h, не i * 0.1
        all_on_grid = false;
        std::cout << "    off-grid at " << i << ": got " << trace[i].x
                  << ", expected " << i * h << "\n";
      }
    }
    check(all_on_grid, "all x on 0.25 grid");
  }

  // ══════════════════════════════════════════════════════════════════════════
  // Test 9: RK4 convergence order (~h^4)
  // ══════════════════════════════════════════════════════════════════════════
  std::cout << "Test 9: RK4 convergence order (err(h=0.1)/err(h=0.05) ~ 16)\n";
  {
    auto run = [&](Real h) -> Real {
      std::vector<Entry> trace;
      siz::Integrator<Vec> integ;
      siz::IntegrationPlan<Vec> ip(Vec{1.0, 0.0});
      ip.callback = [&](std::size_t i, Real x, const Vec& y) {
        trace.push_back({i, x, y});
      };
      ip.event_func = const_never_trigger;
      ip.x_events = siz::create_event_stack<Vec>(
          [](std::size_t, Real, const Vec&) {}, {1.0});
      ip.finish_on_empty = true;
      integ.integrate<siz::RK4<Vec>>(f, ip, h);
      return (trace.back().y - Vec{std::cos(1.0), -std::sin(1.0)}).norm();
    };

    Real e1 = run(0.1);
    Real e2 = run(0.05);
    Real ratio = e1 / e2;
    check(ratio > 12.0 && ratio < 20.0,
          "ratio in [12, 20] (got " + std::to_string(ratio) + ")");
  }

  // ══════════════════════════════════════════════════════════════════════════
  // Test 10: empty EventX + finish_on_empty=true → immediate return
  // ══════════════════════════════════════════════════════════════════════════
  std::cout << "Test 10: empty events + finish_on_empty=true → return at x0\n";
  {
    std::vector<Entry> trace;
    siz::Integrator<Vec> integ;
    siz::IntegrationPlan<Vec> ip(Vec{1.0, 0.0});
    ip.callback = [&](std::size_t i, Real x, const Vec& y) {
      trace.push_back({i, x, y});
    };
    ip.event_func = const_never_trigger;
    ip.finish_on_empty = true;  // EventX stack пуст

    integ.integrate<siz::RK4<Vec>>(f, ip, 0.1);

    check(trace.size() == 1, "exactly 1 callback (init)");
    check(approx(trace.back().x, 0.0, 1e-12), "x == x0");
    check(approx_vec(trace.back().y, Vec{1.0, 0.0}, 1e-12), "y == y0");
  }

  // ══════════════════════════════════════════════════════════════════════════
  // Summary
  // ══════════════════════════════════════════════════════════════════════════
  std::cout
      << "\n═══════════════════════════════════════════════════════════\n";
  std::cout << "PASSED: " << passed << " / " << (passed + failed) << "\n";
  std::cout << "FAILED: " << failed << "\n";
  std::cout << "═══════════════════════════════════════════════════════════\n";
}

void test_all_steppers() {
  using Vec = Eigen::Vector2d;
  using Real = double;

  auto f = [](Real, const Vec& y) -> Vec {
    return Vec{-100.0 * y[0], -y[1]};  // eigenvalue -100
  };

  const Vec y0{1.0, 0.0};
  const Vec expected{std::cos(1.0), -std::sin(1.0)};

  int passed = 0, failed = 0;
  auto check = [&](bool cond, const std::string& name) {
    std::cout << (cond ? "  [OK]   " : "  [FAIL] ") << name << "\n";
    (cond ? passed : failed)++;
  };

  // Helper: run any stepper instance to t=1, return final y
  auto run_one = [&](auto&& stepper_instance) -> Vec {
    siz::Integrator<Vec> integ;
    siz::IntegrationPlan<Vec> ip(y0);
    Vec result = y0;
    ip.callback = [&](std::size_t, Real, const Vec& y) { result = y; };
    ip.event_func = [](std::size_t, Real t, const Vec&) { return t - 1.0; };
    ip.finish_on_empty = false;
    integ.integrate(std::move(stepper_instance), f, ip);
    return result;
  };

  // ═══════════════════════════════════════════════════════════════════
  // Test 1: Basic accuracy (h=0.1)
  // ═══════════════════════════════════════════════════════════════════
  std::cout << "Test 1: Basic accuracy (h=0.1, t: 0 -> 1)\n";

  {
    siz::Euler<Vec> s;
    s.h_step = 0.1;
    Real err = (run_one(s) - expected).norm();
    check(err > 0.005 && err < 0.2,
          "Euler err in (0.005, 0.2): " + std::to_string(err));
  }
  {
    siz::RK2<Vec> s;
    s.h_step = 0.1;
    Real err = (run_one(s) - expected).norm();
    check(err > 1e-4 && err < 0.02,
          "RK2 err in (1e-4, 0.02): " + std::to_string(err));
  }
  {
    siz::RK4<Vec> s;
    s.h_step = 0.1;
    Real err = (run_one(s) - expected).norm();
    check(err < 1e-4, "RK4 err < 1e-4: " + std::to_string(err));
  }
  {
    siz::ImplicitEuler<Vec> s;
    s.h_step = 0.1;
    Vec y = run_one(s);
    Real err = (y - expected).norm();
    check(y.allFinite(), "ImplicitEuler: finite result");
    check(err > 0.005 && err < 0.2,
          "ImplicitEuler err in (0.005, 0.2): " + std::to_string(err));
  }
  {
    siz::ImplicitTrapezoidal<Vec> s;
    s.h_step = 0.1;
    Vec y = run_one(s);
    Real err = (y - expected).norm();
    check(y.allFinite(), "ImplicitTrapezoidal: finite result");
    check(err > 1e-4 && err < 0.02,
          "ImplicitTrapezoidal err in (1e-4, 0.02): " + std::to_string(err));
  }
  {
    siz::ImplicitMidpoint<Vec> s;
    s.h_step = 0.1;
    Vec y = run_one(s);
    Real err = (y - expected).norm();
    check(y.allFinite(), "ImplicitMidpoint: finite result");
    check(err > 1e-4 && err < 0.02,
          "ImplicitMidpoint err in (1e-4, 0.02): " + std::to_string(err));
  }

  // ═══════════════════════════════════════════════════════════════════
  // Test 2: Convergence order — err(h) / err(h/2) ≈ 2^order
  // ═══════════════════════════════════════════════════════════════════
  std::cout << "Test 2: Convergence order (err(0.1) / err(0.05))\n";
  {
    auto ratio_of = [&](auto stepper) -> Real {
      auto s1 = stepper;
      s1.h_step = 0.1;
      auto s2 = stepper;
      s2.h_step = 0.05;
      Real e1 = (run_one(s1) - expected).norm();
      Real e2 = (run_one(s2) - expected).norm();
      return e1 / e2;
    };

    Real r = ratio_of(siz::Euler<Vec>{});
    check(r > 1.8 && r < 2.2, "Euler order ~1: " + std::to_string(r));

    r = ratio_of(siz::RK2<Vec>{});
    check(r > 3.5 && r < 4.5, "RK2 order ~2: " + std::to_string(r));

    r = ratio_of(siz::RK4<Vec>{});
    check(r > 14.0 && r < 18.0, "RK4 order ~4: " + std::to_string(r));

    r = ratio_of(siz::ImplicitEuler<Vec>{});
    check(r > 1.8 && r < 2.2, "ImplicitEuler order ~1: " + std::to_string(r));

    r = ratio_of(siz::ImplicitTrapezoidal<Vec>{});
    check(r > 3.5 && r < 4.5,
          "ImplicitTrapezoidal order ~2: " + std::to_string(r));

    r = ratio_of(siz::ImplicitMidpoint<Vec>{});
    check(r > 3.5 && r < 4.5,
          "ImplicitMidpoint order ~2: " + std::to_string(r));
  }

  // ═══════════════════════════════════════════════════════════════════
  // Test 3: Declared `order` field matches measured
  // ═══════════════════════════════════════════════════════════════════
  std::cout << "Test 3: Declared 'order' matches measured\n";
  {
    auto check_order = [&](auto stepper, int declared,
                           const std::string& name) {
      auto s1 = stepper;
      s1.h_step = 0.1;
      auto s2 = stepper;
      s2.h_step = 0.05;
      Real e1 = (run_one(s1) - expected).norm();
      Real e2 = (run_one(s2) - expected).norm();
      Real measured = std::log2(e1 / e2);
      Real diff = std::abs(measured - declared);
      check(diff < 0.5, name + ": declared=" + std::to_string(declared) +
                            ", measured=" + std::to_string(measured));
    };

    check_order(siz::Euler<Vec>{}, siz::Euler<Vec>::order, "Euler");
    check_order(siz::RK2<Vec>{}, siz::RK2<Vec>::order, "RK2");
    check_order(siz::RK4<Vec>{}, siz::RK4<Vec>::order, "RK4");
    check_order(siz::ImplicitEuler<Vec>{}, siz::ImplicitEuler<Vec>::order,
                "ImplicitEuler");
    check_order(siz::ImplicitTrapezoidal<Vec>{},
                siz::ImplicitTrapezoidal<Vec>::order, "ImplicitTrapezoidal");
    check_order(siz::ImplicitMidpoint<Vec>{}, siz::ImplicitMidpoint<Vec>::order,
                "ImplicitMidpoint");
  }

  // ═══════════════════════════════════════════════════════════════════
  // Test 4: Implicit methods — Newton converges
  // ═══════════════════════════════════════════════════════════════════
  std::cout << "Test 4: Implicit methods — Newton converges\n";
  {
    siz::ImplicitEuler<Vec> s;
    s.h_step = 0.1;
    s.newton_opt.max_iter = 20;
    check(run_one(s).allFinite(), "ImplicitEuler Newton ok");
  }
  {
    siz::ImplicitTrapezoidal<Vec> s;
    s.h_step = 0.1;
    s.newton_opt.max_iter = 20;
    check(run_one(s).allFinite(), "ImplicitTrapezoidal Newton ok");
  }
  {
    siz::ImplicitMidpoint<Vec> s;
    s.h_step = 0.1;
    s.newton_opt.max_iter = 20;
    check(run_one(s).allFinite(), "ImplicitMidpoint Newton ok");
  }

  // ═══════════════════════════════════════════════════════════════════
  // Test 5: Consistency — same-order methods give comparable accuracy
  // ═══════════════════════════════════════════════════════════════════
  std::cout
      << "Test 5: Consistency — 2nd-order methods give comparable error\n";
  {
    siz::RK2<Vec> rk2;
    rk2.h_step = 0.1;
    siz::ImplicitTrapezoidal<Vec> trap;
    trap.h_step = 0.1;
    siz::ImplicitMidpoint<Vec> mid;
    mid.h_step = 0.1;
    Real e_rk2 = (run_one(rk2) - expected).norm();
    Real e_trap = (run_one(trap) - expected).norm();
    Real e_mid = (run_one(mid) - expected).norm();
    std::cout << "    RK2                 err = " << e_rk2 << "\n";
    std::cout << "    ImplicitTrapezoidal err = " << e_trap << "\n";
    std::cout << "    ImplicitMidpoint    err = " << e_mid << "\n";
    check(e_trap < e_rk2 * 5.0 && e_trap > e_rk2 / 5.0, "Trapezoidal ~ RK2");
    check(e_mid < e_rk2 * 5.0 && e_mid > e_rk2 / 5.0, "Midpoint ~ RK2");
  }

  // ═══════════════════════════════════════════════════════════════════
  // Test 6: Large step (h=0.5) — implicit stays finite
  // ═══════════════════════════════════════════════════════════════════
  std::cout << "Test 6: Large step (h=0.5) — implicit stays finite\n";
  {
    siz::Euler<Vec> s;
    s.h_step = 0.5;
    Vec y = run_one(s);
    Real err = (y - expected).norm();
    std::cout << "    Euler(h=0.5) err = " << err << " finite=" << y.allFinite()
              << "\n";
    // informational, не проверяем на error
  }
  {
    siz::ImplicitEuler<Vec> s;
    s.h_step = 0.5;
    s.newton_opt.max_iter = 30;
    Vec y = run_one(s);
    check(y.allFinite(), "ImplicitEuler(h=0.5) finite");
    std::cout << "    ImplicitEuler(h=0.5) err = " << (y - expected).norm()
              << "\n";
  }

  // ═══════════════════════════════════════════════════════════════════
  std::cout
      << "\n═══════════════════════════════════════════════════════════\n";
  std::cout << "PASSED: " << passed << " / " << (passed + failed) << "\n";
  std::cout << "FAILED: " << failed << "\n";
  std::cout << "═══════════════════════════════════════════════════════════\n";
}

void test_piecewise_lerp() {
  auto pw = siz::make_piecewise_linear({{0.0, 1.0}, {1.0, 0.0}, {2.0, 1.0}},
                                       siz::Extrapolation::Linear,
                                       siz::Extrapolation::Clamp);
  for (int i = 0; i < 9; ++i) {
    std::cout << "x = " << -1 + i * 0.5 << ", y = " << pw(-1 + i * 0.5) << '\n';
  }
}

int main() {
  // test_bfgs();

  // test_integrate();

  // test2();

  // test_mega_ai();
  // demo_polynomial();
  // test_bar_lagrange();
  // test_all_steppers();
  //test_piecewise_lerp();

  siz::Polynomial<6> p(1, -3, 1, 5, -2, -4, 4);
  
  std::cout << p << '\n' << p.derivative() << '\n';

  return 0;
}