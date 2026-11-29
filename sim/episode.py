from collections.abc import Callable

import numpy as np

from sim.city import City, CityConfig, Observation

Controller = Callable[[Observation, float], np.ndarray]


def run_episode(controller: Controller, seed: int, config: CityConfig = CityConfig()) -> dict:
    city = City(config, seed)
    while not city.done:
        city.set_phases(controller(city.observe(), city.time))
        for _ in range(config.steps_per_decision):
            city.step()
    return city.metrics()
