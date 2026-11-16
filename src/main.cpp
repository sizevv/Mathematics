#include <iostream>

#include "Eigen/Dense"
#include "integrator.h"
#include "steppers.hpp"

int main() {
  siz::FixedStepSettings<double> settings;
  settings.h = 1e-2;
  siz::Integrator<siz::ImplicitMidpoint<Eigen::Vector2d>> ig;
  ig.settings() = settings;
  Eigen::Vector2d y0 = {10.0, 0.0};

  double test = 0.0;
  auto f = [&test](double x, Eigen::Vector2d y) {
    Eigen::Vector2d result;
    result[0] = y[1];
    result[1] = -2 * y[0];
    test = result[0] * result[0];
    return result;
  };
  siz::IntegrationPlan<Eigen::Vector2d> ip;
  ip.x0 = 0;
  ip.y0 = y0;
  ip.event_func = [](double x, Eigen::Vector2d) { return -(x - 10.0); };
  int id = 0;
  ip.callback = [&test, &id](double x, Eigen::Vector2d y) {
    std::cout << id << ". x = " << x << ", y[0] = " << y[0] << ", y[1] = " << y[1]
              << ", test = " << test << '\n';
    ++id;
  };
  Eigen::Vector2d result = ig.integrate(f, ip);
  std::cout << result[0] << std::endl;
}