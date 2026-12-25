#pragma once
#include <type_traits>
#include <utility>

#include "integrator.hpp"

namespace siz {

/// @brief Wrapper for convenient integration
/// @tparam Stepper Integration method (e.g. RK4<Vector>, Dopri5<Vector>)
template <typename Stepper>
class OdeSolver {
 public:
  using Vector = typename Stepper::Vector;
  using Real = typename Vector::RealScalar;

 private:
  Integrator<Vector> m_integrator;
  IntegrationPlan<Vector> m_plan;
  Stepper m_stepper;

 public:
  OdeSolver() = default;

  /// @brief Configure integration plan (x0, y0, events, callback)
  IntegrationPlan<Vector>& plan() { return m_plan; }
  const IntegrationPlan<Vector>& plan() const { return m_plan; }

  /// @brief Configure event/stopping settings (h_min, x/y_precision,
  /// precision_mode)
  EventSettings<Real>& settings() { return m_integrator.settings(); }
  const EventSettings<Real>& settings() const {
    return m_integrator.settings();
  }

  /// @brief Configure stepper-specific settings (h, rtol, atol, ...)
  Stepper& stepper() { return m_stepper; }
  const Stepper& stepper() const { return m_stepper; }

  /// @brief Run integration with configured plan and stepper.
  /// Stepper state (adaptive h) is preserved between solve() calls →
  /// warm-start.
  template <typename F>
  Vector solve(F&& f) {
    return m_integrator.integrate(m_stepper, std::forward<F>(f), m_plan);
  }
};

}  // namespace siz