#pragma once
#include <algorithm>
#include <cmath>
#include <functional>
#include <initializer_list>
#include <stack>
#include <type_traits>
#include <utility>
#include <vector>

namespace siz {

/// Condition for integration stop: STEP = step is small enough, STATE = residue
/// is small enough
enum class PRECISION_MODE { STEP, STATE };

/** Flags determining action at the end of loop

 * Accept = move on
 * Reject = jumped over, reject x_new and decrease step
 * StopSuccess = target reached, finish
 * StopFailure = failure, finish */
enum class StepAction { Accept, Reject, StopSuccess, StopFailure };

/** @brief Event class
 *  @tparam Vec Vector type
 *  @details Contains x (e.g. time when event shouldbe triggered) and
 * event function onEvent*/
template <typename Vec>
class EventX {
  using Real = typename Vec::RealScalar;

 private:
  Real m_x;
  std::function<void(Real, const Vec&)> m_onEvent;

 public:
  EventX(Real x, std::function<void(Real, const Vec&)> onEvent)
      : m_x(x), m_onEvent(std::move(onEvent)) {}

  Real x() const { return m_x; }
  void trigger(Real x, const Vec& y) const { m_onEvent(x, y); }
};

/// @brief Creates event stack
/// @tparam Vec Vector type
/// @param onEvent Function that is triggered upon each event
/// @param Event points
/// @return Stack of events
template <typename Vec>
static std::stack<EventX<Vec>> create_event_stack(
    const std::function<void(typename Vec::RealScalar, const Vec&)>& onEvent,
    std::initializer_list<typename Vec::RealScalar> xs) {
  using Real = typename Vec::RealScalar;
  std::vector<Real> sorted_x(xs);
  std::sort(sorted_x.begin(), sorted_x.end(), std::greater<Real>());
  std::stack<EventX<Vec>> result;
  for (Real x_val : sorted_x) {
    result.push(EventX(x_val, onEvent));
  }
  return result;
}

/// @brief Overload for std::vector<Real>
template <typename Vec>
static std::stack<EventX<Vec>> create_event_stack(
    std::function<void(typename Vec::RealScalar, const Vec&)> onEvent,
    const std::vector<typename Vec::RealScalar>& x_vector) {
  using Real = typename Vec::RealScalar;
  std::vector<Real> sorted_x = x_vector;
  std::sort(sorted_x.begin(), sorted_x.end(), std::greater<Real>());

  std::stack<EventX<Vec>> result;
  for (Real x_val : sorted_x) {
    result.push(EventX(x_val, onEvent));
  }
  return result;
}

/// Parameters of fixed step integrator
template <typename Real>
struct FixedStepSettings {
  Real h = Real(1e-3);             ///< Integration step
  Real x_precision = Real(1e-10);  ///< Precision for x step size
  Real y_precision = Real(1e-10);  ///< Precision for y discrepancy
                                   ///< value depending on Precision mode
  Real h_min = Real(
      1e-15);  ///< Minimal step; if step becomes smaller StopFailure is called
  PRECISION_MODE PRECISION_MODE = PRECISION_MODE::STEP;  ///< Precision mode
};

struct AdaptiveStepSettings;

/// @brief Class for integration limits and events
/// @tparam Vec Vector type (Eigen only)
template <typename Vec>
struct IntegrationPlan {
  using Real = typename Vec::RealScalar;
  using EventFunc = std::function<Real(std::size_t, Real, const Vec&)>;
  using Callback = std::function<void(std::size_t, Real, const Vec&)>;

  Real x0 = Real(0);  ///> Initial x
  Vec y0;             ///> Initial state vector

  EventFunc event_func = [](std::size_t, Real, const Vec&) {
    return Real(0);
  };  ///> When this function changes sign, integration should be halted
  Callback callback = [](std::size_t, Real, const Vec&) {
  };  ///> Function to be called at each step

  std::stack<EventX<Vec>> x_events;  ///> Event stack in x-domain
  bool finish_on_empty = true;  ///> When set to true, integration finishes if
                                ///stack is empty or event_func signalized;
                                /// otherwise only when event_func signalizes

  IntegrationPlan() = default;
  IntegrationPlan(const Vec& Y0) : y0(Y0) {}
};

/// @brief Main integrator class
/// @tparam Stepper Method of integration
template <typename Stepper>
class Integrator {
 public:
  using Vector = typename Stepper::Vector;
  using Real = typename Stepper::Real;
  using Settings =
      std::conditional_t<Stepper::is_adaptive, AdaptiveStepSettings,
                         FixedStepSettings<Real>>;

  Integrator() = default;
  explicit Integrator(Stepper stepper, Settings settings = {})
      : m_stepper{std::move(stepper)}, m_settings{settings} {}

  Stepper& stepper() { return m_stepper; }
  const Stepper& stepper() const { return m_stepper; }
  Settings& settings() { return m_settings; }
  const Settings& settings() const { return m_settings; }

  /// @brief Main integration logic
  /// @tparam F Type of function that computes derivatives vector
  /// @param f Function to integrate
  /// @param ip IntegrationPlan object
  /// @return Final vector
  template <typename F>
  Vector integrate(F&& f, const IntegrationPlan<Vector>& ip) const {
    std::stack<EventX<Vector>> x_events =
        ip.x_events;  // copy event stack to avoid modifying integration plan
    Vector y = ip.y0;
    Real x = ip.x0;
    // trigger all events prior to x0, if present
    while (!x_events.empty() && x_events.top().x() <= x) {
      x_events.top().trigger(x, y);
      x_events.pop();
      if (x_events.empty() && ip.finish_on_empty) {
        ip.callback(0, x, y);
        return y;
      }
    }
    // event function value to compare with
    Real event_base = ip.event_func(0, x, y);

    ip.callback(0, x, y);

    if constexpr (!Stepper::is_adaptive) {
      Real h = m_settings.h;

      for (std::size_t iter = 0;; ++iter) {
        bool hitting_time_event = false;

        // check whether event is coming
        if (!x_events.empty() && (x + h >= x_events.top().x())) {
          h = x_events.top().x() - x;
          hitting_time_event = true;
        }

        Real x_next = x + h;
        Vector y_next = m_stepper.step(std::forward<F>(f), x, y, h);
        Real event_next =
            ip.event_func(iter, x_next, y_next);  // evaluate event function

        StepAction action = StepAction::Accept;  // default

        // if event is comming, it's prioritized; otherwise, check for event
        // from function
        bool event_triggered =
            hitting_time_event ? false : (event_base * event_next <= 0);

        if (event_triggered) {
          if (m_settings.PRECISION_MODE == PRECISION_MODE::STEP) {
            if (h < m_settings.x_precision) {
              action = StepAction::StopSuccess;
            } else {
              action = StepAction::Reject;
            }
          } else if (m_settings.PRECISION_MODE == PRECISION_MODE::STATE) {
            if (std::abs(event_next) < m_settings.y_precision) {
              action = StepAction::StopSuccess;
            } else {
              action = StepAction::Reject;
            }
          }
        }

        if (action == StepAction::Reject) {
          h = Real(h / 2);
          if (h < m_settings.h_min) {
            action = StepAction::StopFailure;
          }
        }

        // action logic
        switch (action) {
          case StepAction::Accept:
            x = x_next;
            y = std::move(y_next);
            if (hitting_time_event) {
              x_events.top().trigger(x, y);
              x_events.pop();
              if (x_events.empty() && ip.finish_on_empty == true) {
                ip.callback(iter, x, y);
                return y;
              }
            }
            h = m_settings.h;
            ip.callback(iter, x, y);
            break;
          case StepAction::Reject:
            break;
          case StepAction::StopSuccess:
            x = x_next;
            y = std::move(y_next);
            ip.callback(iter, x, y);
            return y;
            break;
          case StepAction::StopFailure:
            ip.callback(iter, x, y);
            return y;
        }
      }

    } else {
      // адаптивный шаг
    }
  }

 private:
  Stepper m_stepper;
  Settings m_settings;
};

};  // namespace siz
