"""Hand-written signal controllers. Each maps an Observation to a desired phase per intersection."""
import numpy as np

from sim.city import DIRECTION_PHASE, TURN_OFFSETS, TURN_PROBABILITIES, Observation

FIXED_GREEN = 30.0  # s per phase for the fixed-time plan
ACTUATED_MAX_GREEN = 45.0  # s


def fixed_time(observation: Observation, time: float) -> np.ndarray:
    """Every intersection alternates phases on the same 30 s clock, like an untuned timer plan."""
    phase = int(time // FIXED_GREEN) % 2
    return np.full(len(observation.phase), phase)


def actuated(observation: Observation, time: float) -> np.ndarray:
    """Hold green while cars keep arriving on it, then serve the waiting side; how most real lights work."""
    green_mask = DIRECTION_PHASE[None, :] == observation.phase[:, None]
    arriving_on_green = (observation.in_approaching * green_mask).sum(axis=1)
    waiting_on_red = (observation.in_queue * ~green_mask).sum(axis=1)

    maxed_out = observation.time_in_phase >= ACTUATED_MAX_GREEN
    switch = (waiting_on_red > 0) & (maxed_out | (arriving_on_green == 0))
    return np.where(switch, 1 - observation.phase, observation.phase)


def phase_pressures(observation: Observation) -> np.ndarray:
    """(I, 2) pressure per phase: cars at or nearing its stop lines minus the expected queue they feed into."""
    downstream = np.zeros_like(observation.in_queue)
    for offset, probability in zip(TURN_OFFSETS, TURN_PROBABILITIES):
        downstream += probability * np.roll(observation.out_queue, -offset, axis=1)
    # Counting approaching cars, not just halted ones, stops a moving platoon from reading as zero demand.
    movement_pressure = observation.in_queue + observation.in_approaching - downstream
    return np.stack([movement_pressure[:, DIRECTION_PHASE == phase].sum(axis=1) for phase in (0, 1)], axis=1)


def max_pressure(observation: Observation, time: float) -> np.ndarray:
    """Varaiya (2013): serve the phase with the largest pressure; provably throughput-optimal under its assumptions."""
    pressure = phase_pressures(observation)
    current = pressure[np.arange(len(pressure)), observation.phase]
    best = pressure.argmax(axis=1)
    # Only switch on a strict improvement so ties don't cause pointless yellow intervals.
    return np.where(pressure.max(axis=1) > current, best, observation.phase)


CONTROLLERS = {
    "fixed_time": fixed_time,
    "actuated": actuated,
    "max_pressure": max_pressure,
}
