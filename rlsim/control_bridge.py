"""
Reusable fixed-rate real-time control bridge.

The same control-loop pattern every hardware target (pendulum, SO-100/
SO-101 arm, quadruped) will plug into: read sensors, run the policy, clamp
the action to safety limits, write actuators, repeat at a fixed rate. The
`ControlInterface` abstraction is what makes this swappable between a sim
(for verifying the loop itself, before any hardware exists) and real
GPIO/serial I/O later, without redesigning the loop.

Verify this file's timing claims yourself (`if __name__ == "__main__"` runs
a self-test) before trusting any hardware built on top of it - a control
loop that silently misses its rate under load is exactly the kind of thing
that looks fine in a quick check and then fails on real hardware.
"""

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np


class ControlInterface(ABC):
    """Abstract sensor/actuator I/O boundary. Implement this once per
    hardware target (or use SimControlInterface for sim-in-the-loop
    testing) - the ControlBridge itself never changes.
    """

    @abstractmethod
    def read_sensors(self) -> np.ndarray:
        """Return the current observation."""

    @abstractmethod
    def write_actuators(self, action: np.ndarray) -> None:
        """Apply an already-safety-clamped action."""

    def emergency_stop(self) -> None:
        """Called on any fault (rate miss, out-of-range sensor reading,
        external e-stop signal). Default: zero the actuators. Override for
        hardware-specific safe-stop behavior (e.g. disable motor drivers).
        """
        self.write_actuators(np.zeros_like(self.read_sensors()[: self.action_dim]))

    def close(self) -> None:
        pass


class SimControlInterface(ControlInterface):
    """Wraps a gymnasium env so the control loop can be exercised and
    timing-verified before any real hardware is connected. Also useful
    later as a regression check: the same policy/bridge code should behave
    identically here and on real hardware modulo sim-to-real gap.
    """

    def __init__(self, env, action_dim):
        self.env = env
        self.action_dim = action_dim
        self._obs, _ = env.reset()
        self._last_reward = 0.0
        self._done = False

    def read_sensors(self) -> np.ndarray:
        return self._obs

    def write_actuators(self, action: np.ndarray) -> None:
        if self._done:
            self._obs, _ = self.env.reset()
            self._done = False
            return
        self._obs, self._last_reward, terminated, truncated, _ = self.env.step(action)
        self._done = terminated or truncated

    def close(self) -> None:
        self.env.close()


@dataclass
class SafetyLimits:
    action_low: np.ndarray
    action_high: np.ndarray
    max_action_rate: np.ndarray = None  # max |delta action| per control step, None = unlimited
    obs_bounds: tuple = None  # (low, high) - triggers e-stop if sensor reading exits this range

    def clamp(self, action, prev_action=None):
        action = np.clip(action, self.action_low, self.action_high)
        if self.max_action_rate is not None and prev_action is not None:
            delta = np.clip(action - prev_action, -self.max_action_rate, self.max_action_rate)
            action = prev_action + delta
        return action

    def obs_in_bounds(self, obs):
        if self.obs_bounds is None:
            return True
        low, high = self.obs_bounds
        return bool(np.all(obs >= low) and np.all(obs <= high))


@dataclass
class LoopStats:
    rate_hz: float
    n_ticks: int = 0
    n_overruns: int = 0  # ticks that took longer than the target period
    tick_durations: list = field(default_factory=list)
    e_stopped: bool = False
    e_stop_reason: str = ""

    def summary(self):
        d = np.array(self.tick_durations)
        target = 1.0 / self.rate_hz
        return {
            "n_ticks": self.n_ticks,
            "n_overruns": self.n_overruns,
            "overrun_frac": self.n_overruns / max(self.n_ticks, 1),
            "target_period_ms": target * 1000,
            "mean_period_ms": d.mean() * 1000 if len(d) else None,
            "max_period_ms": d.max() * 1000 if len(d) else None,
            "p99_period_ms": np.percentile(d, 99) * 1000 if len(d) else None,
            "e_stopped": self.e_stopped,
            "e_stop_reason": self.e_stop_reason,
        }


class ControlBridge:
    def __init__(self, interface: ControlInterface, policy, rate_hz: float,
                 safety: SafetyLimits, deterministic=True):
        self.interface = interface
        self.policy = policy
        self.rate_hz = rate_hz
        self.period = 1.0 / rate_hz
        self.safety = safety
        self.deterministic = deterministic
        self.stats = LoopStats(rate_hz=rate_hz)
        self._prev_action = None

    def _tick(self):
        obs = self.interface.read_sensors()

        if not self.safety.obs_in_bounds(obs):
            self.interface.emergency_stop()
            self.stats.e_stopped = True
            self.stats.e_stop_reason = "sensor reading out of bounds"
            return False

        action, _ = self.policy.predict(obs, deterministic=self.deterministic)
        action = self.safety.clamp(action, self._prev_action)
        self._prev_action = action

        self.interface.write_actuators(action)
        return True

    def run(self, duration_s: float, overrun_estop_threshold: int = None):
        """Runs the fixed-rate loop for `duration_s` seconds. If
        `overrun_estop_threshold` consecutive ticks overrun the target
        period, triggers emergency_stop() and returns early - a real
        control loop that can't keep its rate is a safety fault, not
        something to silently tolerate.
        """
        n_target_ticks = int(duration_s * self.rate_hz)
        consecutive_overruns = 0
        next_tick = time.monotonic()

        for _ in range(n_target_ticks):
            t0 = time.monotonic()
            ok = self._tick()
            t1 = time.monotonic()

            dt = t1 - t0
            self.stats.n_ticks += 1
            self.stats.tick_durations.append(dt)

            if not ok:
                break

            if dt > self.period:
                self.stats.n_overruns += 1
                consecutive_overruns += 1
                if overrun_estop_threshold and consecutive_overruns >= overrun_estop_threshold:
                    self.interface.emergency_stop()
                    self.stats.e_stopped = True
                    self.stats.e_stop_reason = (
                        f"{consecutive_overruns} consecutive control-loop overruns"
                    )
                    break
            else:
                consecutive_overruns = 0

            next_tick += self.period
            sleep_for = next_tick - time.monotonic()
            if sleep_for > 0:
                time.sleep(sleep_for)
            else:
                next_tick = time.monotonic()  # fell behind, resync instead of spiraling

        return self.stats.summary()


if __name__ == "__main__":
    # Self-test: verify the loop actually holds its rate under a
    # representative sim workload, before anything hardware-side depends
    # on it. Uses a trivial random "policy" and the pendulum env directly
    # (no trained model needed - this tests the LOOP's timing, not a policy).
    import gymnasium as gym

    class RandomPolicy:
        def __init__(self, action_space):
            self.action_space = action_space

        def predict(self, obs, deterministic=True):
            return self.action_space.sample(), None

    env = gym.make("InvertedPendulum-v5")
    policy = RandomPolicy(env.action_space)
    interface = SimControlInterface(env, action_dim=env.action_space.shape[0])
    safety = SafetyLimits(
        action_low=env.action_space.low,
        action_high=env.action_space.high,
        max_action_rate=np.ones_like(env.action_space.low) * 0.5,
    )
    bridge = ControlBridge(interface, policy, rate_hz=50, safety=safety)
    summary = bridge.run(duration_s=5.0, overrun_estop_threshold=10)
    print("Control loop self-test (50Hz target, 5s, InvertedPendulum-v5 sim):")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    interface.close()
