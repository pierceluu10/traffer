# Traffer

Reinforcement-learning traffic signal control in a simulated city, with a live isometric 3D view.

A 3×3 grid of signalised intersections runs a compressed day of traffic: a north-south morning peak, a balanced midday and an east-west evening peak. One small PyTorch network, shared by all nine intersections, learns when to switch each light. It is benchmarked against three hand-written controllers on traffic it has never seen.

![Traffer isometric view](docs/screenshot.jpg)

## Results

Ten held-out traffic seeds (one simulated hour each), never used for training or model selection:

| Controller | Avg wait (s) | Worst wait (s) | Throughput (veh/h) |
|---|---|---|---|
| **RL policy** | **17.1 ± 6.4** | **353 ± 254** | **5490 ± 302** |
| Actuated | 34.6 ± 11.8 | 501 ± 314 | 5462 ± 287 |
| Max pressure | 43.8 ± 19.7 | 400 ± 106 | 5381 ± 224 |
| Fixed time | 59.4 ± 15.7 | 512 ± 143 | 5408 ± 257 |

The learned policy halves the average wait of the best hand-written controller and wins on every one of the ten seeds. What it learned:
- It runs medium-length greens (median 24.5 s), where actuated holds about 40 s and max-pressure flips every 14.5 s.
- It holds the fewest cars outside the city: at most 15 on the first test seed, against 32 for actuated.

These are gains *inside this simulator*; see Limitations. Max pressure doing worse than actuated here is a real finding, not a bug. With a 3 s yellow and a 10 s minimum green, its frequent switching wastes capacity at this demand level.

## How it works

```
sim/city.py          Grid city, IDM car-following, signals, seeded demand
sim/controllers.py   Fixed-time, actuated and max-pressure controllers
rl/policy.py         Shared actor-critic network and observation features
rl/ppo.py            PPO with GAE, written from scratch
rl/train.py          Rollouts, closed-loop model selection
rl/evaluate.py       Benchmark on held-out seeds -> results/benchmark.json
api/main.py          FastAPI: health, benchmark, WebSocket live simulation
web/                 Three.js isometric view, no build step
```

**Simulator.**
- **Roads:** each road between intersections has one lane per direction.
- **Cars:** follow the Intelligent Driver Model (Treiber et al., 2000). They keep a gap that grows with speed and brake harder the faster they close on an obstacle.
- **Signals:** two phases, north-south and east-west. Every change waits out a 10 s minimum green and then a 3 s yellow; these safety rules apply to all controllers, the learned one included. On yellow, a car that cannot stop comfortably goes through (the dilemma zone).
- **Fair comparison:** arrival times and routes come from the seed alone, so every controller faces identical demand.

**Baselines.**
- **Fixed time:** 30 s per phase at every intersection.
- **Actuated:** holds the green while cars keep arriving near the stop line, up to 45 s, then serves the waiting side. This is how most real lights work.
- **Max pressure** (Varaiya, 2013): serves the phase whose approaches hold the most cars minus the cars already queued downstream. It is provably throughput-optimal under its assumptions.

**Learned controller.**
- **Network:** one actor-critic network (two 64-unit hidden layers) sees each intersection as 20 numbers: per approach, the queue, the cars approaching, the longest wait and the downstream queue, plus the current phase, a yellow flag and the time in phase. It outputs *keep* or *switch*. All nine intersections share its weights, so the nine of them form a batch dimension.
- **Reward:** minus the delay on the incoming roads of the intersection *and its neighbours*, plus the cars held outside the city.
- **Training:**
  1. **Imitation:** the network first copies the actuated controller (behaviour cloning on 20 episodes; the critic is fitted to that controller's returns).
  2. **PPO:** fine-tuning for 300 episodes, about 5 minutes on a laptop CPU.
- **Model selection:** checkpoints are kept by closed-loop performance on validation seeds, not by training loss.

## What made training work

PPO from a random start never beat "switch at every chance", across reward and loss variants. The fixes that ended up in the final version:

1. **Separate gradient clipping for actor and critic.** One joint norm let large critic errors shrink the actor's update to nothing (clip fraction stayed at 0).
2. **Delay, not a count of halted cars, as the reward.** A halted count drops the moment a queue starts moving but rises only once braking cars stop. That rewards switching too often, and the policy collapsed to "always switch".
3. **Masking actions that cannot change anything.** During minimum green and yellow, a switch request is ignored. Those samples carried no information but still received credit, so they are excluded from the policy loss; the critic still learns from them.
4. **Keep/switch actions instead of "choose a phase".** Holding the current phase becomes the easy default rather than something the network has to work out.
5. **Neighbourhood reward.** Near saturation a full road spills its queue onto the upstream road, out of the culprit's own reward. Each intersection is therefore also charged for its neighbours' delay.
6. **Start from imitation.** One switch's cost shows up minutes later, through other intersections, which is too faint a signal to learn from coin flips. After cloning the actuated controller, PPO had a state-dependent policy and a calibrated critic to improve on. Validation wait went from 33.7 s to 16.3 s.

## Run it

```bash
pip install -r requirements.txt
uvicorn api.main:app --reload       # open http://localhost:8000
```

Or with Docker:

```bash
docker compose up --build           # open http://localhost:8000
```

Train and benchmark (CPU, a few minutes):

```bash
python -m rl.train --imitation-episodes 20 --episodes 300
python -m rl.evaluate
```

## API

| Endpoint | Description |
|---|---|
| `GET /health` | Status and whether a trained policy is loaded |
| `GET /api/controllers` | Available controllers and the default |
| `GET /api/benchmark` | Results from `rl.evaluate`, 404 until it has run |
| `WS /ws/simulation?controller=&seed=&speed=` | Streams a `layout` message, then a `frame` per 0.5 s simulation step. Send `{"controller"}`, `{"seed"}` or `{"speed"}` to change the run. |

## Tests

```bash
pytest
```

The tests cover:
- **Simulator invariants:** identical demand across controllers, cars conserved, no car enters on red, no overlapping cars, stopping and starting at a light, minimum green and yellow timing.
- **Training pieces:** imitation recovering the teacher's state-dependent rule (not just its most common decision), the neighbourhood matrix.
- **PPO internals:** GAE against hand-computed values, the clipped objective blocking gradients outside the trust region, masked samples having no effect, and an end-to-end check that PPO solves a contextual bandit.
- **The API:** WebSocket streaming, switching controllers, and input validation.

## Limitations

- Crossing an intersection is instantaneous and conflict-free within a phase; there are no protected or permissive left-turn conflicts.
- The single-lane roads have no lane changing.
- The demand profile is synthetic, not fitted to real counts.
- The policy is trained and tested on a single 3×3 layout and demand pattern; it has not been tested on other grids.
