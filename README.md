# Traffer

Can a small reinforcement-learning model run a city's traffic lights better than the controllers traffic engineers already use?

Traffer is a 3×3 grid of intersections in a simulated city. Four controllers take turns running the same lights on the same traffic, and you can watch any of them live in the browser:

- a fixed timer
- a sensor-based rule
- max pressure, a well-known controller from traffic research
- a neural network trained with RL

![Traffer isometric view](docs/screenshot.jpg)

## Results

These are averages over 10 one-hour traffic patterns that the RL model never saw during training:

| Controller | Avg wait (s) | Worst wait (s) | Cars/hour |
|---|---|---|---|
| **RL** | **17.1 ± 6.4** | **353 ± 254** | **5490 ± 302** |
| Actuated | 34.6 ± 11.8 | 501 ± 314 | 5462 ± 287 |
| Max pressure | 43.8 ± 19.7 | 400 ± 106 | 5381 ± 224 |
| Fixed time | 59.4 ± 15.7 | 512 ± 143 | 5408 ± 257 |

RL halves the average wait of the best baseline and wins on all 10 patterns. These results only hold inside this simulator (see [Limitations](#limitations)).

Max pressure finishing behind actuated is not a bug. It switches often, every switch costs a yellow plus a minimum green, and on short blocks that adds up.

## The four controllers

All four drive the same lights under the same safety rules: a light stays green for at least 10 s and shows yellow for 3 s before turning red. The only difference is how each one decides when to switch.

**Fixed time.** Each direction gets 30 s of green, then the light switches, regardless of traffic. Most older signals still work this way, with timings worked out offline from traffic counts [1].

**Actuated.** Sensors near the stop line tell the light whether cars are still coming. The light stays green while they keep arriving and switches once the gap opens up, with a 45 s cap so the other direction isn't starved. This is how most modern lights at busy intersections work [2].

**Max pressure.** Each light compares the two directions. A direction's "pressure" is the number of cars waiting to go, minus the number already queued on the road they'd drive into. Green goes to the higher pressure: lots of cars waiting, and room for them to move. It comes with a proof that queues stay bounded, and it needs no tuning [3].

**RL.** A neural network looks at each intersection every 5 s and decides whether to keep the light or switch it. It sees:
- the queues and approaching cars on each incoming road
- how long the longest car has waited
- how full the roads beyond are
- how long the current phase has run

It learned its strategy by practising in the simulator, in two steps:
1. It copied the actuated controller.
2. It improved on that with PPO [4], rewarded for lowering the total delay at its own intersection and its neighbours'.

The neighbour term gives it a little coordination, which none of the baselines have. One ~11k-parameter network is shared by all 9 intersections, and training takes about 5 minutes on a laptop CPU.

## The simulator

- **Cars:** each car follows the Intelligent Driver Model [5]. It keeps a safe gap to the car ahead and brakes smoothly for queues and red lights.
- **Roads:** one lane in each direction, no lane changes. At each intersection a car goes straight 60% of the time and turns left or right 20% each.
- **Traffic:** each hour has a north–south morning rush, a quiet midday and an east–west evening rush.
- **Fair comparison:** arrivals are generated from a seed, so every controller faces exactly the same cars.

## What it took to train

Plain PPO from scratch kept learning to "switch whenever allowed". Six changes fixed it:

1. **Reward delay, not stopped cars.** A queue counts as "not stopped" the moment it starts moving, which rewarded switching too often.
2. **Ignore pointless decisions.** During minimum green and yellow a switch request does nothing, so those steps are left out of the policy loss.
3. **Use keep/switch actions** instead of "choose a phase", which makes holding the light the easy default.
4. **Clip the actor's and critic's gradients separately.** Large critic gradients were shrinking the actor's updates to nothing.
5. **Charge each light for its neighbours' delay.** A jammed road spills back onto the previous intersection, outside the culprit's own reward.
6. **Start from imitation.** The cost of one bad switch shows up minutes later, which is too faint a signal to learn from random play. Copying the actuated controller first gave PPO something sensible to improve, and validation wait dropped from 33.7 s to 16.3 s.

## Run it

```bash
pip install -r requirements.txt
uvicorn api.main:app --reload       # http://localhost:8000
```

Or `docker compose up --build`.

Retrain and re-benchmark:

```bash
python -m rl.train --imitation-episodes 20 --episodes 300
python -m rl.evaluate
```

## Code

```
sim/city.py          city, cars, signals, traffic
sim/controllers.py   fixed time, actuated, max pressure
rl/policy.py         network and its inputs
rl/ppo.py            PPO, written from scratch
rl/train.py          imitation + PPO training
rl/evaluate.py       benchmark -> results/benchmark.json
api/main.py          FastAPI + WebSocket that streams the simulation
web/                 Three.js view
```

| Endpoint | |
|---|---|
| `GET /health` | status, and whether the trained model loaded |
| `GET /api/controllers` | available controllers |
| `GET /api/benchmark` | benchmark results |
| `WS /ws/simulation?controller=&seed=&speed=` | live simulation frames |

## Tests

Run `pip install -r requirements-dev.txt && pytest`. The tests check:
- that every controller gets identical traffic
- that cars never run reds or overlap
- the signal timing rules
- PPO and its advantage estimates against hand-computed values
- that imitation learns the actuated rule
- the API

## Limitations

- Cars cross intersections instantly, and turning cars never conflict with oncoming traffic.
- Every road has one lane, so there is no lane changing.
- The traffic is synthetic, not real counts.
- Training and testing used a single 3×3 layout.

## References

1. F. V. Webster, *Traffic Signal Settings*, Road Research Technical Paper No. 39, HMSO, London, 1958.
2. P. Koonce et al., *Traffic Signal Timing Manual*, FHWA-HOP-08-024, Federal Highway Administration, 2008.
3. P. Varaiya, "Max pressure control of a network of signalized intersections," *Transportation Research Part C*, 36:177–195, 2013.
4. J. Schulman et al., "Proximal Policy Optimization Algorithms," arXiv:1707.06347, 2017.
5. M. Treiber, A. Hennecke, D. Helbing, "Congested traffic states in empirical observations and microscopic simulations," *Physical Review E*, 62(2):1805, 2000.
