#pragma once
#include <type_traits>
#include <utility>
#include "integrator.h"

namespace siz {

/// @brief Wrapper for convenient integration
/// @tparam Stepper Integration method
template <typename Stepper>
class OdeSolver {
 public:
  using Vector   = typename Stepper::Vector;
  using Real     = typename Stepper::Real;
  using Settings = std::conditional_t<Stepper::is_adaptive, 
                                      AdaptiveStepSettings, 
                                      FixedStepSettings<Real>>;

 private:
  Integrator<Stepper> m_integrator;
  IntegrationPlan<Vector> m_plan;

 public:
  OdeSolver() = default;

  // Expose plan for configuration (mutable and const versions)
  IntegrationPlan<Vector>& plan() { return m_plan; }
  const IntegrationPlan<Vector>& plan() const { return m_plan; }

  // Expose settings for configuration
  Settings& settings() { return m_integrator.settings(); }
  const Settings& settings() const { return m_integrator.settings(); }

  // Access to the stepper itself (e.g., for newton_opt in Implicit methods)
  Stepper& stepper() { return m_integrator.stepper(); }
  const Stepper& stepper() const { return m_integrator.stepper(); }

  /// The main solve method
  template <typename F>
  Vector solve(F&& f) {
    return m_integrator.integrate(std::forward<F>(f), m_plan);
  }
};

} // namespace siz