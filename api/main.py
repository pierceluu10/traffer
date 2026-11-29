import asyncio
import json
from pathlib import Path

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles

from rl.policy import load_policy, policy_controller
from sim.city import City, CityConfig
from sim.controllers import CONTROLLERS

ROOT = Path(__file__).resolve().parent.parent
BENCHMARK_PATH = ROOT / "results" / "benchmark.json"
WEB_DIR = ROOT / "web"

RL_CONTROLLER = "rl"
DEFAULT_SPEED = 8.0  # simulated seconds per real second
MIN_SPEED, MAX_SPEED = 1.0, 64.0
MAX_SEED = 2**31 - 1

app = FastAPI(title="Traffer", description="Reinforcement-learning traffic signal control in a simulated city")

controllers = dict(CONTROLLERS)
try:
    controllers[RL_CONTROLLER] = policy_controller(load_policy())
except FileNotFoundError:
    pass  # The demo still runs the hand-written controllers until a policy is trained.

DEFAULT_CONTROLLER = RL_CONTROLLER if RL_CONTROLLER in controllers else "max_pressure"


@app.get("/health")
def health():
    return {"status": "ok", "policy_loaded": RL_CONTROLLER in controllers}


@app.get("/api/controllers")
def list_controllers():
    return {"controllers": list(controllers), "default": DEFAULT_CONTROLLER}


@app.get("/api/benchmark")
def benchmark():
    if not BENCHMARK_PATH.exists():
        raise HTTPException(status_code=404, detail="No benchmark yet. Run `python -m rl.evaluate`.")
    return json.loads(BENCHMARK_PATH.read_text())


def apply_settings(settings: dict, message: dict) -> str | None:
    """Validate a client message into settings. Returns an error string for invalid input."""
    if not isinstance(message, dict):
        return "Message must be a JSON object."
    if "controller" in message:
        if message["controller"] not in controllers:
            return f"Unknown controller {message['controller']!r}. Choose from {list(controllers)}."
        settings["controller"] = message["controller"]
        settings["restart"] = True
    if "seed" in message:
        seed = message["seed"]
        if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed <= MAX_SEED:
            return f"Seed must be an integer between 0 and {MAX_SEED}."
        settings["seed"] = seed
        settings["restart"] = True
    if "speed" in message:
        speed = message["speed"]
        if not isinstance(speed, (int, float)) or isinstance(speed, bool) or not MIN_SPEED <= speed <= MAX_SPEED:
            return f"Speed must be a number between {MIN_SPEED} and {MAX_SPEED}."
        settings["speed"] = float(speed)
    return None


async def receive_settings(websocket: WebSocket, settings: dict) -> None:
    while True:
        try:
            message = await websocket.receive_json()
        except json.JSONDecodeError:
            message = None
        error = apply_settings(settings, message)
        if error:
            await websocket.send_json({"type": "error", "detail": error})


async def stream_city(websocket: WebSocket, settings: dict, config: CityConfig) -> None:
    while True:
        settings["restart"] = False
        city = City(config, settings["seed"])
        controller = controllers[settings["controller"]]
        await websocket.send_json({"type": "layout", "controller": settings["controller"], "seed": settings["seed"], **city.layout()})
        step = 0
        while not city.done and not settings["restart"]:
            if step % config.steps_per_decision == 0:
                city.set_phases(controller(city.observe(), city.time))
            city.step()
            step += 1
            await websocket.send_json({"type": "frame", **city.frame()})
            await asyncio.sleep(config.dt / settings["speed"])


@app.websocket("/ws/simulation")
async def simulation(websocket: WebSocket):
    await websocket.accept()
    settings = {"controller": DEFAULT_CONTROLLER, "seed": 0, "speed": DEFAULT_SPEED, "restart": False}
    error = apply_settings(settings, dict(websocket.query_params) | _typed_query(websocket))
    if error:
        await websocket.send_json({"type": "error", "detail": error})
        await websocket.close(code=1008)
        return

    receiver = asyncio.create_task(receive_settings(websocket, settings))
    streamer = asyncio.create_task(stream_city(websocket, settings, CityConfig()))
    try:
        done, _ = await asyncio.wait({receiver, streamer}, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    except WebSocketDisconnect:
        pass
    finally:
        receiver.cancel()
        streamer.cancel()


def _typed_query(websocket: WebSocket) -> dict:
    """Query strings arrive as text; convert the numeric ones so validation is shared with messages."""
    typed = {}
    for name, cast in (("seed", int), ("speed", float)):
        value = websocket.query_params.get(name)
        if value is not None:
            try:
                typed[name] = cast(value)
            except ValueError:
                typed[name] = value
    return typed


app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
