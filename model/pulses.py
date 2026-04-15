from dataclasses import dataclass

import numpy as np


@dataclass
class FlatTopCosinePulse:
    """
    Flat-top pulse with cosine ramps on the edges.

    The cosine ramp ensures continuous first derivative at the
    boundaries, reducing non-adiabatic transitions.
    """
    omega_idle: float     # Idling coupler frequency (GHz)
    omega_op: float       # Operating point frequency (GHz)
    t_gate: float         # Total gate duration (ns)
    t_ramp: float         # Ramp duration each side (ns)

    def __call__(self, t: float, args: dict = None) -> float:
        if t < 0 or t > self.t_gate:
            return self.omega_idle

        delta = self.omega_op - self.omega_idle

        if t < self.t_ramp:
            envelope = 0.5 * (1.0 - np.cos(np.pi * t / self.t_ramp))
        elif t > self.t_gate - self.t_ramp:
            envelope = 0.5 * (1.0 - np.cos(
                np.pi * (self.t_gate - t) / self.t_ramp
            ))
        else:
            envelope = 1.0

        return self.omega_idle + delta * envelope


@dataclass
class NetZeroPulse:
    """
    Net-Zero flux pulse (bipolar, total integrated flux = 0).

    Two lobes of opposite sign cancel low-frequency flux distortions.
    """
    omega_idle: float
    amplitude: float      # Frequency excursion from idle (GHz, positive)
    t_gate: float
    t_ramp: float

    def __call__(self, t: float, args: dict = None) -> float:
        if t < 0 or t > self.t_gate:
            return self.omega_idle

        t_half = self.t_gate / 2.0
        if t < t_half:
            t_local, sign = t, -1.0
        else:
            t_local, sign = t - t_half, +1.0

        envelope = np.sin(np.pi * t_local / t_half) ** 2
        return self.omega_idle + sign * self.amplitude * envelope


@dataclass
class AdiabaticCZPulse:
    """
    Adiabatic CZ pulse: slow sweep through the |11> <-> |20>
    avoided crossing. The |11> state acquires a geometric phase
    of pi as it traverses the crossing.
    """
    omega_idle: float
    omega_min: float      # Deepest point of sweep (GHz)
    t_gate: float

    def __call__(self, t: float, args: dict = None) -> float:
        if t < 0 or t > self.t_gate:
            return self.omega_idle

        delta = self.omega_min - self.omega_idle
        envelope = 0.5 * (1.0 - np.cos(2.0 * np.pi * t / self.t_gate))
        return self.omega_idle + delta * envelope
