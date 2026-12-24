#pragma once
#include <algorithm>
#include <functional>
#include <initializer_list>
#include <stack>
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

template <typename Real>
struct EventSettings {
  Real x_precision = Real(1e-10);
  Real y_precision = Real(1e-10);
  Real h_min       = Real(1e-15);
  PRECISION_MODE precision_mode = PRECISION_MODE::STEP;
};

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
  bool finish_on_empty = false;  ///> When set to true, integration finishes if
                                ///stack is empty or event_func signalized;
                                /// otherwise only when event_func signalizes

  IntegrationPlan() = default;
  explicit IntegrationPlan(const Vec& Y0) : y0(Y0) {}
};

/// @brief Main integrator class
/// @tparam Stepper Method of integration
template <typename Vec>
class Integrator {
 public:
  using Real = typename Vec::RealScalar;
  
  Integrator() = default;
  explicit Integrator(EventSettings<Real> ev)
      : m_event_settings(std::move(ev)) {}

  EventSettings<Real>&       settings()       { return m_event_settings; }
  const EventSettings<Real>& settings() const { return m_event_settings; }


  /// @brief Integrate with a fresh Stepper (default settings).
  template <typename Stepper, typename F>
  Vec integrate(F&& f, const IntegrationPlan<Vec>& ip) const {
    Stepper stepper;
    return integrate_impl(stepper, std::forward<F>(f), ip);
  }

  /// @brief Integrate with a fresh Stepper and step size.
  template <typename Stepper, typename F>
  Vec integrate(F&& f, const IntegrationPlan<Vec>& ip, Real h) const {
    Stepper stepper(h);
    return integrate_impl(stepper, std::forward<F>(f), ip);
  }

  /// @brief Integrate with a provided Stepper (state preserved).
  template <typename Stepper, typename F>
  Vec integrate(Stepper stepper, F&& f,
                   const IntegrationPlan<Vec>& ip) const {
    return integrate_impl(stepper, std::forward<F>(f), ip);
  }

  /// @brief Main integration logic
  /// @tparam F Type of function that computes derivatives vector
  /// @param f Function to integrate
  /// @param ip IntegrationPlan object
  /// @return Final vector
  private:
  template <typename Stepper, typename F>
Vec integrate_impl(Stepper& stepper, F&& f,
                      const IntegrationPlan<Vec>& ip) const {
  std::stack<EventX<Vec>> x_events = ip.x_events;
  Vec y = ip.y0;
  Real x = ip.x0;

  if (x_events.empty() && ip.finish_on_empty) {
      ip.callback(0, x, y);
      return y;
    }
  // trigger events that already happened before x0
  while (!x_events.empty() && x_events.top().x() <= x) {
    x_events.top().trigger(x, y);
    x_events.pop();
    if (x_events.empty() && ip.finish_on_empty) {
      ip.callback(0, x, y);
      return y;
    }
  }

  Real event_base = ip.event_func(0, x, y);
  ip.callback(0, x, y);

  if constexpr (!Stepper::is_adaptive) {
    Real h = stepper.h_step;                       // ← stepper.h, не m_settings.h

    std::size_t accepted = 0;
    for (;;) {     
      bool hitting_time_event = false;

      if (!x_events.empty() && (x + h >= x_events.top().x())) {
        h = x_events.top().x() - x;
        hitting_time_event = true;
      }

      Real x_next = x + h;
      Vec y_next = stepper.step(f, x, y, h);   // ← f без std::forward
      Real event_next = ip.event_func(accepted, x_next, y_next);

      StepAction action = StepAction::Accept;
      bool event_triggered =
          hitting_time_event ? false : (event_base * event_next <= 0);

      if (event_triggered) {
        if (m_event_settings.precision_mode == PRECISION_MODE::STEP) {       // ← m_event_settings.
          action = (h < m_event_settings.x_precision) ? StepAction::StopSuccess
                                             : StepAction::Reject;
        } else if (m_event_settings.precision_mode == PRECISION_MODE::STATE) {
          action = (std::abs(event_next) < m_event_settings.y_precision)
                       ? StepAction::StopSuccess
                       : StepAction::Reject;
        }
      }

      if (action == StepAction::Reject) {
        h = Real(h / 2);
        if (h < m_event_settings.h_min) action = StepAction::StopFailure;    // ← m_event_settings.h_min
      }

      switch (action) {
        case StepAction::Accept:
          x = x_next;
          y = std::move(y_next);
          if (hitting_time_event) {
            x_events.top().trigger(x, y);
            x_events.pop();
            if (x_events.empty() && ip.finish_on_empty) {
              ip.callback(accepted, x, y);
              return y;
            }
          }
          h = stepper.h_step;                       // ← сброс на stepper.h
          ip.callback(++accepted, x, y);
          break;
        case StepAction::Reject:
          break;
        case StepAction::StopSuccess:
          x = x_next;
          y = std::move(y_next);
          ip.callback(FINAL_ITER, x, y);
          return y;
        case StepAction::StopFailure:
          ip.callback(accepted, x, y);
          return y;
      }
    }

  } else {
    // адаптивный шаг
  }
}
  static constexpr std::size_t FINAL_ITER = std::size_t(-1);
  EventSettings<Real> m_event_settings;
};

};  // namespace siz
