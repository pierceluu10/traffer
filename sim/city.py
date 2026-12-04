"""Grid city: N x N signalised intersections joined by single-lane links.

Cars follow the Intelligent Driver Model (Treiber et al., 2000). Each car's
arrival time and route are drawn from the seed alone, so every controller
faces exactly the same demand for a given seed.
"""
from dataclasses import dataclass

import numpy as np

EAST, NORTH, WEST, SOUTH = range(4)
DIRECTION_VECTORS = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]], dtype=float)

# Turn offsets are added to the travel direction modulo 4: straight, left, right.
TURN_OFFSETS = np.array([0, 1, 3])
TURN_PROBABILITIES = np.array([0.6, 0.2, 0.2])

NS_PHASE, EW_PHASE = 0, 1
DIRECTION_PHASE = np.array([EW_PHASE, NS_PHASE, EW_PHASE, NS_PHASE])

# Intelligent Driver Model parameters (urban values).
DESIRED_SPEED = 13.9  # m/s, 50 km/h
TIME_HEADWAY = 1.5  # s
MIN_GAP = 2.0  # m
MAX_ACCEL = 1.5  # m/s^2
COMFORT_DECEL = 2.0  # m/s^2
CAR_LENGTH = 4.5  # m
MIN_EFFECTIVE_GAP = 0.1  # m, keeps the IDM interaction term finite
HALT_SPEED = 0.1  # m/s, SUMO's definition of a halting vehicle
DETECTOR_RANGE = 40.0  # m before the stop line, like an inductive loop detector

LANE_OFFSET = 2.0  # m, cars drive on the right of the road centre line
STOP_LINE_SETBACK = 5.0  # m from intersection centre to stop line; crossing the box is instantaneous
NO_LINK = -1


@dataclass(frozen=True)
class CityConfig:
    size: int = 3
    block_length: float = 120.0  # m between neighbouring intersections
    dt: float = 0.5  # s per simulation step
    duration: float = 3600.0  # s per episode
    decision_interval: float = 5.0  # s between controller decisions
    yellow_time: float = 3.0  # s
    min_green: float = 10.0  # s, a safety constraint every controller is held to
    peak_rate: float = 0.2  # vehicles/s per entry road at peak
    base_rate: float = 0.07  # vehicles/s per entry road off-peak

    @property
    def steps_per_decision(self) -> int:
        return round(self.decision_interval / self.dt)


@dataclass(frozen=True)
class Observation:
    """What a controller sees, one row per intersection, one column per approach direction."""

    in_queue: np.ndarray  # (I, 4) halted cars on each incoming road
    in_approaching: np.ndarray  # (I, 4) moving cars within detector range of each stop line
    longest_wait: np.ndarray  # (I, 4) longest accumulated wait among halted cars on each incoming road, s
    out_queue: np.ndarray  # (I, 4) halted cars on each outgoing road
    phase: np.ndarray  # (I,) current phase
    yellow: np.ndarray  # (I,) True while switching
    time_in_phase: np.ndarray  # (I,) seconds since the last switch


def demand_rates(fraction: float, config: CityConfig) -> tuple[float, float]:
    """Entry rate for north-south and east-west roads at a point in the episode.

    A compressed day: a north-south morning peak, a balanced midday, an east-west evening peak.
    """
    keypoints = [0.0, 0.25, 0.5, 0.75, 1.0]
    middle = (config.peak_rate + config.base_rate) / 2
    north_south = np.interp(fraction, keypoints, [middle, config.peak_rate, middle, config.base_rate, config.base_rate])
    east_west = np.interp(fraction, keypoints, [config.base_rate, config.base_rate, middle, config.peak_rate, middle])
    return float(north_south), float(east_west)


class City:
    def __init__(self, config: CityConfig = CityConfig(), seed: int = 0):
        self.config = config
        self.rng = np.random.default_rng(seed)
        self._build_roads()
        self.max_turns = 4 * config.size

        count = config.size**2
        self.phase = self.rng.integers(0, 2, count)
        self.yellow_left = np.zeros(count)
        self.time_in_phase = np.zeros(count)

        self.car_id = np.zeros(0, dtype=int)
        self.link = np.zeros(0, dtype=int)
        self.pos = np.zeros(0)
        self.vel = np.zeros(0)
        self.wait = np.zeros(0)
        self.routes = np.zeros((0, self.max_turns), dtype=int)
        self.turn_index = np.zeros(0, dtype=int)

        # Arrival multiplier per entry road so seeds differ in where traffic comes from.
        self.source_scale = self.rng.uniform(0.7, 1.3, len(self.sources))
        self.backlog: list[list[tuple[np.ndarray, float]]] = [[] for _ in self.sources]

        self.time = 0.0
        self.next_id = 0
        self.arrivals = 0
        self.exited = 0
        self.total_wait = 0.0
        self.max_trip_wait = 0.0

    def _build_roads(self) -> None:
        size, block = self.config.size, self.config.block_length
        count = size * size
        positions = np.array([[i % size, i // size] for i in range(count)], dtype=float) * block

        # Incoming road of intersection i travelling in direction d has id i * 4 + d.
        # Roads run stop line to stop line; entry and exit roads extend one block past the edge.
        starts = [positions[i] - DIRECTION_VECTORS[d] * block for i in range(count) for d in range(4)]
        lengths = [block - STOP_LINE_SETBACK for _ in range(count * 4)]
        directions = [d for _ in range(count) for d in range(4)]
        end_nodes = [i for i in range(count) for _ in range(4)]

        self.out_link = np.zeros((count, 4), dtype=int)
        self.sources = []
        for i in range(count):
            col, row = i % size, i // size
            for d in range(4):
                dx, dy = DIRECTION_VECTORS[d].astype(int)
                neighbour_col, neighbour_row = col + dx, row + dy
                if 0 <= neighbour_col < size and 0 <= neighbour_row < size:
                    self.out_link[i, d] = (neighbour_row * size + neighbour_col) * 4 + d
                else:
                    self.out_link[i, d] = len(starts)
                    starts.append(positions[i] + DIRECTION_VECTORS[d] * STOP_LINE_SETBACK)
                    lengths.append(block - STOP_LINE_SETBACK)
                    directions.append(d)
                    end_nodes.append(NO_LINK)
                # The road entering i from direction d has no upstream intersection.
                upstream_col, upstream_row = col - dx, row - dy
                if not (0 <= upstream_col < size and 0 <= upstream_row < size):
                    self.sources.append(i * 4 + d)
                else:
                    starts[i * 4 + d] = starts[i * 4 + d] + DIRECTION_VECTORS[d] * STOP_LINE_SETBACK
                    lengths[i * 4 + d] -= STOP_LINE_SETBACK

        self.link_start = np.array(starts)
        self.link_direction = np.array(directions)
        self.link_end_node = np.array(end_nodes)
        self.link_length = np.array(lengths)
        self.sources = np.array(self.sources)
        self.node_positions = positions

    @property
    def done(self) -> bool:
        return self.time >= self.config.duration

    @property
    def intersection_count(self) -> int:
        return self.config.size**2

    def set_phases(self, desired: np.ndarray) -> None:
        """Request a phase per intersection. A change waits out the minimum green, then a yellow interval."""
        switching = (desired != self.phase) & (self.yellow_left <= 0) & (self.time_in_phase >= self.config.min_green)
        self.yellow_left[switching] = self.config.yellow_time

    def green_links(self) -> np.ndarray:
        """Boolean per link: may the front car cross the stop line now?"""
        green = np.ones(len(self.link_start), dtype=bool)
        internal = self.link_end_node != NO_LINK
        nodes = self.link_end_node[internal]
        green[internal] = (self.phase[nodes] == DIRECTION_PHASE[self.link_direction[internal]]) & (
            self.yellow_left[nodes] <= 0
        )
        return green

    def _next_links(self, cars: np.ndarray) -> np.ndarray:
        links = self.link[cars]
        nodes = self.link_end_node[links]
        index = np.minimum(self.turn_index[cars], self.max_turns - 1)
        turns = self.routes[cars, index]
        next_direction = (self.link_direction[links] + turns) % 4
        result = np.full(len(cars), NO_LINK)
        internal = nodes != NO_LINK
        result[internal] = self.out_link[nodes[internal], next_direction[internal]]
        return result

    def _accelerations(self) -> np.ndarray:
        count = len(self.pos)
        if count == 0:
            return np.zeros(0)
        order = np.lexsort((self.pos, self.link))
        link, pos, vel = self.link[order], self.pos[order], self.vel[order]

        gap = np.full(count, np.inf)
        leader_vel = np.zeros(count)
        followed = link[1:] == link[:-1]
        gap[:-1][followed] = pos[1:][followed] - CAR_LENGTH - pos[:-1][followed]
        leader_vel[:-1][followed] = vel[1:][followed]

        is_tail = np.ones(count, dtype=bool)
        is_tail[1:] = ~followed
        tail_pos = np.full(len(self.link_start), np.inf)
        tail_vel = np.zeros(len(self.link_start))
        tail_pos[link[is_tail]] = pos[is_tail]
        tail_vel[link[is_tail]] = vel[is_tail]

        front = np.ones(count, dtype=bool)
        front[:-1] = ~followed
        front_cars = order[front]
        to_stop_line = self.link_length[link[front]] - pos[front]
        braking_distance = vel[front] ** 2 / (2 * COMFORT_DECEL)
        nodes = self.link_end_node[link[front]]
        safe_nodes = np.where(nodes == NO_LINK, 0, nodes)
        # Dilemma zone: on yellow, a car that cannot stop comfortably goes through.
        committed = (nodes != NO_LINK) & (self.yellow_left[safe_nodes] > 0) & (braking_distance > to_stop_line)
        may_go = self.green_links()[link[front]] | committed

        next_links = self._next_links(front_cars)
        front_gap = np.where(may_go, np.inf, to_stop_line)
        front_leader_vel = np.zeros(len(front_cars))
        onward = may_go & (next_links != NO_LINK)
        front_gap[onward] = to_stop_line[onward] + tail_pos[next_links[onward]] - CAR_LENGTH
        front_leader_vel[onward] = tail_vel[next_links[onward]]
        gap[front] = front_gap
        leader_vel[front] = front_leader_vel

        closing = vel * (vel - leader_vel) / (2 * np.sqrt(MAX_ACCEL * COMFORT_DECEL))
        desired_gap = MIN_GAP + np.maximum(0.0, vel * TIME_HEADWAY + closing)
        accel = MAX_ACCEL * (
            1 - (vel / DESIRED_SPEED) ** 4 - (desired_gap / np.maximum(gap, MIN_EFFECTIVE_GAP)) ** 2
        )
        result = np.empty(count)
        result[order] = accel
        return result

    def _spawn(self) -> None:
        dt = self.config.dt
        north_south, east_west = demand_rates(self.time / self.config.duration, self.config)
        directions = self.link_direction[self.sources]
        rates = np.where(DIRECTION_PHASE[directions] == NS_PHASE, north_south, east_west) * self.source_scale
        # Draw for every entry road every step, so the random stream never depends on the controller.
        arrived = self.rng.random(len(self.sources)) < rates * dt
        routes = self.rng.choice(TURN_OFFSETS, size=(len(self.sources), self.max_turns), p=TURN_PROBABILITIES)
        for source in np.flatnonzero(arrived):
            self.backlog[source].append((routes[source], self.time))
            self.arrivals += 1

        for source, queue in enumerate(self.backlog):
            if not queue:
                continue
            link = self.sources[source]
            on_link = self.link == link
            tail = self.pos[on_link].min() if on_link.any() else np.inf
            if tail - CAR_LENGTH < MIN_GAP:
                continue
            route, arrival_time = queue.pop(0)
            entry_speed = min(DESIRED_SPEED, self.vel[on_link][self.pos[on_link].argmin()]) if on_link.any() else DESIRED_SPEED
            self.car_id = np.append(self.car_id, self.next_id)
            self.link = np.append(self.link, link)
            self.pos = np.append(self.pos, 0.0)
            self.vel = np.append(self.vel, entry_speed)
            self.wait = np.append(self.wait, self.time - arrival_time)
            self.routes = np.vstack([self.routes, route])
            self.turn_index = np.append(self.turn_index, 0)
            self.next_id += 1

    def _advance_signals(self) -> None:
        dt = self.config.dt
        self.time_in_phase += dt
        was_yellow = self.yellow_left > 0
        self.yellow_left = np.maximum(0.0, self.yellow_left - dt)
        switched = was_yellow & (self.yellow_left <= 0)
        self.phase[switched] = 1 - self.phase[switched]
        self.time_in_phase[switched] = 0.0

    def _move_cars(self) -> None:
        dt = self.config.dt
        accel = self._accelerations()
        self.vel = np.maximum(0.0, self.vel + accel * dt)
        self.pos = self.pos + self.vel * dt

        halted = self.vel < HALT_SPEED
        self.wait[halted] += dt
        self.total_wait += (halted.sum() + sum(len(queue) for queue in self.backlog)) * dt

        crossed = np.flatnonzero(self.pos >= self.link_length[self.link])
        if len(crossed) == 0:
            return
        next_links = self._next_links(crossed)
        leaving = crossed[next_links == NO_LINK]
        self._hand_over(crossed[next_links != NO_LINK], next_links[next_links != NO_LINK])

        if len(leaving):
            self.exited += len(leaving)
            self.max_trip_wait = max(self.max_trip_wait, float(self.wait[leaving].max()))
            keep = np.ones(len(self.pos), dtype=bool)
            keep[leaving] = False
            for name in ("car_id", "link", "pos", "vel", "wait", "routes", "turn_index"):
                setattr(self, name, getattr(self, name)[keep])

    def _hand_over(self, cars: np.ndarray, targets: np.ndarray) -> None:
        """Move cars across an intersection. Two approaches can merge into one road in the same step,
        so a car only enters if there is room behind that road's last car; otherwise it waits at its line."""
        crossing = np.zeros(len(self.pos), dtype=bool)
        crossing[cars] = True
        tail = {}
        for target in np.unique(targets):
            on_target = (self.link == target) & ~crossing
            tail[target] = self.pos[on_target].min() if on_target.any() else np.inf
        for car, target in sorted(zip(cars, targets), key=lambda pair: -self.pos[pair[0]]):
            entry_pos = self.pos[car] - self.link_length[self.link[car]]
            if entry_pos > tail[target] - CAR_LENGTH - MIN_EFFECTIVE_GAP:
                self.pos[car] = self.link_length[self.link[car]] - MIN_EFFECTIVE_GAP
                self.vel[car] = 0.0
                continue
            self.pos[car] = entry_pos
            self.link[car] = target
            self.turn_index[car] += 1
            tail[target] = entry_pos

    def step(self) -> None:
        self._spawn()
        self._move_cars()
        self._advance_signals()
        self.time += self.config.dt

    def observe(self) -> Observation:
        link_count = len(self.link_start)
        halted = self.vel < HALT_SPEED
        queue = np.bincount(self.link[halted], minlength=link_count).astype(float)
        near_line = self.link_length[self.link] - self.pos < DETECTOR_RANGE
        approaching = np.bincount(self.link[~halted & near_line], minlength=link_count).astype(float)
        longest = np.zeros(link_count)
        np.maximum.at(longest, self.link[halted], self.wait[halted])
        incoming = np.arange(self.intersection_count * 4).reshape(-1, 4)
        exits = self.link_end_node[self.out_link] == NO_LINK
        return Observation(
            in_queue=queue[incoming],
            in_approaching=approaching[incoming],
            longest_wait=longest[incoming],
            out_queue=np.where(exits, 0.0, queue[self.out_link]),
            phase=self.phase.copy(),
            yellow=self.yellow_left > 0,
            time_in_phase=self.time_in_phase.copy(),
        )

    def incoming_delay(self) -> np.ndarray:
        """(I,) current delay rate on each intersection's incoming roads: sum of (1 - speed / desired speed)."""
        delay = np.bincount(self.link, weights=1 - self.vel / DESIRED_SPEED, minlength=len(self.link_start))
        return delay[: self.intersection_count * 4].reshape(-1, 4).sum(axis=1)

    def waiting_outside(self) -> np.ndarray:
        """(I, 4) cars queued beyond the city edge for each entry road; zero for internal roads."""
        counts = np.zeros(self.intersection_count * 4)
        counts[self.sources] = [len(queue) for queue in self.backlog]
        return counts.reshape(-1, 4)

    def metrics(self) -> dict:
        still_waiting = [self.time - arrival for queue in self.backlog for _, arrival in queue]
        worst = max([self.max_trip_wait, *self.wait.tolist(), *still_waiting], default=0.0)
        return {
            "time": self.time,
            "arrivals": self.arrivals,
            "exited": self.exited,
            "in_city": len(self.pos),
            "average_wait": float(self.total_wait / max(self.arrivals, 1)),
            "max_wait": worst,
            "throughput_per_hour": self.exited / max(self.time, self.config.dt) * 3600,
        }

    def layout(self) -> dict:
        return {
            "size": self.config.size,
            "block_length": self.config.block_length,
            "lane_offset": LANE_OFFSET,
            "stop_line_setback": STOP_LINE_SETBACK,
            "intersections": self.node_positions.tolist(),
        }

    def frame(self) -> dict:
        direction = DIRECTION_VECTORS[self.link_direction[self.link]]
        right = np.stack([direction[:, 1], -direction[:, 0]], axis=1)
        xy = self.link_start[self.link] + direction * self.pos[:, None] + right * LANE_OFFSET
        heading = np.arctan2(direction[:, 1], direction[:, 0])
        cars = np.column_stack([self.car_id, np.round(xy, 2), np.round(heading, 3), self.vel < HALT_SPEED])
        return {
            "time": round(self.time, 2),
            "cars": cars.tolist(),
            "signals": [[int(p), bool(y > 0)] for p, y in zip(self.phase, self.yellow_left)],
            "metrics": self.metrics(),
        }
