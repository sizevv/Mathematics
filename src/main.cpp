#include "Eigen/Dense"
#include "integrator.h"
#include "steppers.hpp"
#include <iostream>

int main() {
    siz::FixedStepSettings<double> settings;
    settings.h = 1e-2;
    siz::Integrator<siz::ImplicitMidpoint<Eigen::Vector2d>> ig;
    ig.settings() = settings;
    Eigen::Vector2d y0 = {10.0, 0.0};
    double x0 = 0.0;
    double test;
    auto f = [&test](double x, Eigen::Vector2d y) {
        Eigen::Vector2d result;
        result[0] = y[1];
        result[1] = -2 * y[0];
        test = result[0]*result[0];
        return result;
    };
    auto evf = [](double x, Eigen::Vector2d y){
        return -(x - 10.0);
    };
    auto empty = [&test](double x, Eigen::Vector2d y){
        std::cout << "x = " << x << ", y[0] = " << y[0] << ", y[1] = " << y[1] << ", test = " << test << '\n';
    };
    Eigen::Vector2d result = ig.integrate(f, y0, x0, evf, empty);
    std::cout << result[0] << std::endl;
}