import numpy as np
import pytest

from sim.city import (
    CAR_LENGTH,
    DESIRED_SPEED,
    DIRECTION_PHASE,
    EAST,
    NORTH,
    City,
    CityConfig,
    demand_rates,
)
from sim.controllers import fixed_time, max_pressure
from sim.episode import run_episode

SHORT = CityConfig(duration=600.0)
EMPTY = CityConfig(duration=600.0, peak_rate=0.0, base_rate=0.0)


def run(city: City, controller, seconds: float, on_step=None) -> None:
    end = city.time + seconds
    while city.time < end:
        city.set_phases(controller(city.observe(), city.time))
        for _ in range(city.config.steps_per_decision):
            if on_step:
                on_step(city)
            city.step()


def add_car(city: City, source_index: int, straight_only: bool = True) -> None:
    route = np.zeros(city.max_turns, dtype=int) if straight_only else city.rng.choice([0, 1, 3], city.max_turns)
    city.backlog[source_index].append((route, city.time))


def source_entering(city: City, node: int, direction: int) -> int:
    return int(np.flatnonzero(city.sources == node * 4 + direction)[0])


def test_demand_is_identical_across_controllers():
    a = run_episode(fixed_time, seed=7, config=SHORT)
    b = run_episode(max_pressure, seed=7, config=SHORT)
    assert a["arrivals"] == b["arrivals"]
    assert a["arrivals"] > 0


def test_different_seeds_give_different_demand():
    assert run_episode(fixed_time, 1, SHORT)["arrivals"] != run_episode(fixed_time, 2, SHORT)["arrivals"]


def test_cars_are_conserved():
    city = City(SHORT, seed=3)
    run(city, max_pressure, 600.0)
    waiting_outside = sum(len(queue) for queue in city.backlog)
    assert city.arrivals == city.exited + len(city.pos) + waiting_outside


def test_no_car_enters_an_intersection_on_red():
    city = City(SHORT, seed=4)
    violations = []
    while city.time < 300:
        city.set_phases(fixed_time(city.observe(), city.time))
        for _ in range(city.config.steps_per_decision):
            red = ~city.green_links()
            internal = city.link_end_node != -1
            yellow = np.zeros(len(red), dtype=bool)
            yellow[internal] = city.yellow_left[city.link_end_node[internal]] > 0
            hard_red = red & ~yellow
            before = dict(zip(city.car_id.tolist(), city.link.tolist()))
            city.step()
            for car, link in zip(city.car_id.tolist(), city.link.tolist()):
                if car in before and before[car] != link and hard_red[before[car]]:
                    violations.append((city.time, car, before[car]))
    assert city.exited > 0
    assert violations == []


def test_cars_never_overlap_on_a_road():
    city = City(SHORT, seed=5)
    worst = []

    def check(city: City) -> None:
        order = np.lexsort((city.pos, city.link))
        link, pos = city.link[order], city.pos[order]
        same = link[1:] == link[:-1]
        if same.any():
            worst.append((pos[1:][same] - pos[:-1][same]).min())

    run(city, max_pressure, 600.0, on_step=check)
    assert min(worst) >= CAR_LENGTH, f"cars overlapped: closest front-to-front distance {min(worst):.2f} m"


def test_lone_car_reaches_desired_speed():
    city = City(EMPTY, seed=0)
    city.phase[:] = DIRECTION_PHASE[EAST]
    add_car(city, source_entering(city, node=0, direction=EAST))
    speeds = []
    for _ in range(40):
        city.step()
        speeds.extend(city.vel.tolist())
    assert max(speeds) == pytest.approx(DESIRED_SPEED, rel=0.05)


def test_car_stops_at_red_and_goes_on_green():
    city = City(EMPTY, seed=0)
    city.phase[:] = DIRECTION_PHASE[NORTH]  # east-bound traffic faces red everywhere
    add_car(city, source_entering(city, node=0, direction=EAST))
    for _ in range(120):
        city.step()
    stop_line = city.link_length[city.link[0]]
    assert city.vel[0] < 0.1
    assert stop_line - 3.0 < city.pos[0] < stop_line

    entry_link = city.link[0]
    city.time_in_phase[:] = city.config.min_green
    city.set_phases(np.full(city.intersection_count, DIRECTION_PHASE[EAST]))
    for _ in range(40):
        city.step()
    assert city.link[0] != entry_link


def test_phase_change_waits_for_min_green_then_yellow():
    config = EMPTY
    city = City(config, seed=0)
    city.phase[:] = 0
    city.set_phases(np.ones(city.intersection_count, dtype=int))
    assert (city.yellow_left == 0).all(), "switch allowed before minimum green"

    while city.time < config.min_green:
        city.step()
    city.set_phases(np.ones(city.intersection_count, dtype=int))
    assert (city.yellow_left == config.yellow_time).all()
    assert not city.green_links()[city.link_end_node != -1].any(), "yellow should stop every approach"

    for _ in range(round(config.yellow_time / config.dt)):
        city.step()
    assert (city.phase == 1).all()
    assert (city.time_in_phase < config.dt * 1.5).all()


def test_demand_profile_has_two_peaks():
    config = CityConfig()
    morning_ns, morning_ew = demand_rates(0.25, config)
    evening_ns, evening_ew = demand_rates(0.75, config)
    assert morning_ns == config.peak_rate and morning_ew == config.base_rate
    assert evening_ew == config.peak_rate and evening_ns == config.base_rate


def test_frame_places_cars_on_the_right_hand_lane():
    city = City(EMPTY, seed=0)
    city.phase[:] = DIRECTION_PHASE[EAST]
    add_car(city, source_entering(city, node=0, direction=EAST))
    for _ in range(4):
        city.step()
    _, x, y, heading, _ = city.frame()["cars"][0]
    assert y == pytest.approx(-city.layout()["lane_offset"])  # east-bound drives south of the centre line
    assert heading == pytest.approx(0.0)
    assert x < 0  # still on the entry road west of the first intersection
