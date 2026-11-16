#pragma once
#include <algorithm>
#include <functional>
#include <initializer_list>
#include <stack>
#include <type_traits>
#include <utility>
#include <vector>
#include <cmath>

namespace siz {

/// Condition for integration stop: STEP = step is small enough, STATE = residue is small enough
enum class PRECISION_MODE { STEP, STATE };

/** Flags determining action at the end of loop
 
 * Accept = move on
 * Reject = jumped over, reject x_new and decrease step
 * StopSuccess = target reached, finish
 * StopFailure = failure, finish */ 
enum class StepAction {
  Accept,    
  Reject,       
  StopSuccess,  
  StopFailure  
};

/// Parameters of fixed step integrator
template <typename Real>
struct FixedStepSettings {
  Real h = Real(1e-3); ///< Integration step
  Real Precision = Real(1e-10); ///< Precision: either x step size or residue value depending on Precision mode
  Real h_min = Real(1e-15); ///< Minimal step; if step becomes smaller StopFailure is called
  PRECISION_MODE PRECISION_MODE = PRECISION_MODE::STEP; ///<Precision mode
};

struct AdaptiveStepSettings;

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

  /** @brief Event class
   *  @details Contains x (e.g. time when event shouldbe triggered) and
   * event function onEvent*/
  class EventX {
   private:
    Real m_x;
    std::function<void(Real, const Vector&)> m_onEvent;

   public:
    EventX(Real x, std::function<void(Real, const Vector&)> onEvent)
        : m_x(x), m_onEvent(std::move(onEvent)) {}

    Real x() const { return m_x; }
    void trigger(Real x, const Vector& y) const { m_onEvent(x, y); }
  };

  /// @brief Creates event stack
  /// @param onEvent Function that is triggered upon each event
  /// @param Event points
  /// @return Stack of events
  static std::stack<EventX> create_event_stack(
      const std::function<void(Real, const Vector&)>& onEvent,
      std::initializer_list<Real> xs) {
    std::vector<Real> sorted_x(xs);
    std::sort(sorted_x.begin(), sorted_x.end(), std::greater<Real>());
    std::stack<EventX> result;
    for (Real x_val : sorted_x) {
      result.push(EventX(x_val, onEvent));
    }
    return result;
  }

  /// @brief Overload for std::vector<Real>
  static std::stack<EventX> create_event_stack(
      std::function<void(Real, const Vector&)> onEvent,
      const std::vector<Real>& x_vector) {
    std::vector<Real> sorted_x = x_vector;
    std::sort(sorted_x.begin(), sorted_x.end(), std::greater<Real>());

    std::stack<EventX> result;
    for (Real x_val : sorted_x) {
      result.push(EventX(x_val, onEvent));
    }
    return result;
  }

  /// @brief Main integration logic
  /// @tparam F Type of function that computes derivatives vector
  /// @tparam EventFunc Type of function signalizing integration stop event
  /// @tparam Callback Type of function that is triggered at each step
  /// @param f Function that computes derivatives vector
  /// @param y0 Initial state vector
  /// @param x0 Initial x
  /// @param event_func Function that changes sign when integration should be halted
  /// @param x_events Stack of events
  /// @param callback Function to be called at each step
  /// @return Final vector
  template <typename F, typename EventFunc, typename Callback>
  Vector integrate(F&& f, const Vector& y0, Real x0, EventFunc&& event_func,
                   std::stack<EventX>& x_events, Callback&& callback) const {
    Vector y = y0, y_prev = y0;
    Real x = x0;
    Real event_base = event_func(x, y);

    callback(x, y);

    if constexpr (!Stepper::is_adaptive) {
      Real h = m_settings.h;

      while (true) {
        bool hitting_time_event = false;

        if (!x_events.empty() && (x + h >= x_events.top().x())) {
          h = x_events.top().x() - x;
          hitting_time_event = true;
        }

        Real x_next = x + h;
        Vector y_next = m_stepper.step(std::forward<F>(f), x, y, h);
        Real event_next = event_func(x_next, y_next);

        StepAction action = StepAction::Accept;
        bool event_triggered = (event_base * event_next <= 0);

        if (event_triggered) {
          if (m_settings.PRECISION_MODE == PRECISION_MODE::STEP) {
            if (h < m_settings.Precision) {
              action = StepAction::StopSuccess;
            } else {
              action = StepAction::Reject;
            }
          } else if (m_settings.PRECISION_MODE == PRECISION_MODE::STATE) {
            if (std::abs(event_next) < m_settings.Precision) {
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

        switch (action) {
          case StepAction::Accept:
            x = std::move(x_next);
            y = std::move(y_next);
            if (hitting_time_event) {
              x_events.top().trigger(x, y);
              x_events.pop();
            }
            h = m_settings.h;
            callback(x, y);
            break;
          case StepAction::Reject:
            break;
          case StepAction::StopSuccess:
            x = std::move(x_next);
            y = std::move(y_next);
            callback(x, y);
            return y;
            break;
          case StepAction::StopFailure:
            return y;
        }
      }

    } else {
      // адаптивный шаг
    }
  }

  /// @brief overload for integration without event stack
  template <typename F, typename EventFunc, typename Callback>
  Vector integrate(F&& f, const Vector& y0, Real x0, EventFunc&& event_func,
                   Callback&& callback) const {
    std::stack<EventX> empty;
    return integrate(std::forward<F>(f), y0, x0,
                     std::forward<EventFunc>(event_func), empty,
                     std::forward<Callback>(callback));
  }

 private:
  Stepper m_stepper;
  Settings m_settings;
};

};  // namespace siz

