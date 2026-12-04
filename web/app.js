import * as THREE from "three";

// Connection and controls
const SPEED_STEPS = [1, 2, 4, 8, 16, 32, 64];
const DEFAULT_SPEED_INDEX = 3;
const MAX_SEED = 2 ** 31 - 1;
const RECONNECT_BASE_MS = 500;
const RECONNECT_MAX_MS = 10_000;
const SECOND_MS = 1000;
const SOCKET_OPEN = 1;
const CONTROLLER_LABELS = {
  fixed_time: "Fixed time",
  actuated: "Actuated",
  max_pressure: "Max pressure",
  rl: "RL policy",
};

// Frame interpolation
const INITIAL_FRAME_INTERVAL_MS = 62.5; // 0.5 s sim step at the default 8x speed
const FRAME_INTERVAL_SMOOTHING = 0.2;
const MIN_FRAME_INTERVAL_MS = 4;
const MAX_FRAME_INTERVAL_MS = 1000;
const INITIAL_CAR_CAPACITY = 256;

// Palette
const COLORS = {
  ground: "#f2f3f5",
  groundDot: "#cdd2d9",
  asphalt: "#646d79",
  laneMark: "#e8ebef",
  slabSouth: "#4a64b0",
  slabEast: "#3b5196",
  building: "#f6f7f9",
  buildingAccent: "#d5dcee",
  tree: "#4a64b0",
  trunk: "#7d8695",
  car: "#4a64b0",
  carHalted: "#24325c",
  carCabin: "#ffffff",
  post: "#7d8695",
  signalRed: "#c8453f",
  signalYellow: "#e0a21f",
  signalGreen: "#2f9461",
};

// Geometry, in metres (sim units)
const ROAD_WIDTH = 7;
const ROAD_HALF = ROAD_WIDTH / 2;
const SURFACE_LIFT = 0.04; // keeps coplanar layers from z-fighting
const ROAD_Y = SURFACE_LIFT;
const MARKING_Y = SURFACE_LIFT * 2;
const SLAB_THICKNESS = 18;
const GROUND_DOT_SPACING = 6;
const GROUND_TEXTURE_SIZE = 32;
const GROUND_DOT_RADIUS = 2;
const DASH_LENGTH = 3;
const DASH_PERIOD = 6;
const DASH_WIDTH = 0.35;
const STOP_BAR_DEPTH = 1.4;
const STOP_BAR_HEIGHT = 0.5;
const SIGNAL_SETBACK = 1.5;
const SIGNAL_POST_HEIGHT = 4.5;
const SIGNAL_POST_WIDTH = 0.4;
const SIGNAL_HEAD_SIZE = 1.6;
const CAR_LENGTH = 4.5; // matches CAR_LENGTH in sim/city.py; sim positions are the front bumper
const CAR_WIDTH = 2.4;
const CAR_BODY_HEIGHT = 1.5;
const CAR_CABIN_LENGTH = 2.4;
const CAR_CABIN_HEIGHT = 1;
const CAR_CABIN_WIDTH = 2;
const CAR_CABIN_SHIFT = -0.3;

// Scenery
const SCENERY_SEED = 20_240_611;
const LOT_GRID = 3;
const CURB_SETBACK = 6;
const SLAB_EDGE_MARGIN = 4;
const BUILDING_CHANCE = 0.3;
const TREE_CHANCE = 0.3;
const ACCENT_BUILDING_CHANCE = 0.25;
const BUILDING_FOOTPRINT_MIN = 0.45;
const BUILDING_FOOTPRINT_MAX = 0.8;
const BUILDING_HEIGHT_MIN = 6;
const BUILDING_HEIGHT_MAX = 26;
const TREES_PER_LOT_MAX = 4;
const TREE_RADIUS = 3;
const TREE_HEIGHT = 9;
const TREE_SEGMENTS = 6;
const TREE_SCALE_MIN = 0.7;
const TREE_SCALE_MAX = 1.25;
const TRUNK_HEIGHT = 1.8;
const TRUNK_WIDTH = 0.7;

// Camera and lights
const ISO_AZIMUTH = Math.PI / 4;
const ISO_ELEVATION = Math.atan(1 / Math.SQRT2);
const CAMERA_DISTANCE = 1500;
const CAMERA_NEAR = 1;
const CAMERA_FAR = 4000;
const FRAME_PADDING = 1.1;
const MAX_PIXEL_RATIO = 2;
const HEMISPHERE_SKY = "#ffffff";
const HEMISPHERE_GROUND = "#aab3c2";
const HEMISPHERE_INTENSITY = 2.2;
const SUN_INTENSITY = 1.4;
const SUN_DIRECTION = new THREE.Vector3(-0.5, 1, 0.8);

// Simulation conventions (sim/city.py)
const DIRECTION_VECTORS = [[1, 0], [0, 1], [-1, 0], [0, -1]]; // east, north, west, south
const NS_PHASE = 0;
const EW_PHASE = 1;
const DIRECTION_PHASE = [EW_PHASE, NS_PHASE, EW_PHASE, NS_PHASE];

const elements = {
  stage: document.getElementById("stage"),
  controllerLabel: document.getElementById("controller-label"),
  connection: document.getElementById("connection"),
  seedLabel: document.getElementById("seed-label"),
  timeLabel: document.getElementById("time-label"),
  error: document.getElementById("error"),
  controllers: document.getElementById("controllers"),
  speed: document.getElementById("speed"),
  speedValue: document.getElementById("speed-value"),
  newTraffic: document.getElementById("new-traffic"),
  averageWait: document.getElementById("average-wait"),
  maxWait: document.getElementById("max-wait"),
  inCity: document.getElementById("in-city"),
  exited: document.getElementById("exited"),
  throughput: document.getElementById("throughput"),
  benchmark: document.getElementById("benchmark"),
  benchmarkRows: document.getElementById("benchmark-rows"),
  benchmarkCaption: document.getElementById("benchmark-caption"),
};

const settings = { controller: null, seed: 0, speed: SPEED_STEPS[DEFAULT_SPEED_INDEX] };
let controllerNames = [];

// Scene setup

const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, MAX_PIXEL_RATIO));
elements.stage.append(renderer.domElement);

const scene = new THREE.Scene();
const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, CAMERA_NEAR, CAMERA_FAR);
scene.add(new THREE.HemisphereLight(HEMISPHERE_SKY, HEMISPHERE_GROUND, HEMISPHERE_INTENSITY));
const sun = new THREE.DirectionalLight(HEMISPHERE_SKY, SUN_INTENSITY);
sun.position.copy(SUN_DIRECTION);
scene.add(sun);

const color = (hex) => new THREE.Color(hex);
const signalColors = {
  red: color(COLORS.signalRed),
  yellow: color(COLORS.signalYellow),
  green: color(COLORS.signalGreen),
};

let city = null; // { key, group, bounds, stopBars, signalHeads, intersectionCount }

/** Sim coordinates are metres with y north; the scene uses y up and -z north. */
function scenePosition(x, y, height = 0) {
  return new THREE.Vector3(x, height, -y);
}

function seededRandom(seed) {
  let state = seed;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function between(random, low, high) {
  return low + random() * (high - low);
}

function groundTexture(side) {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = GROUND_TEXTURE_SIZE;
  const context = canvas.getContext("2d");
  context.fillStyle = COLORS.ground;
  context.fillRect(0, 0, GROUND_TEXTURE_SIZE, GROUND_TEXTURE_SIZE);
  context.fillStyle = COLORS.groundDot;
  context.beginPath();
  context.arc(GROUND_TEXTURE_SIZE / 2, GROUND_TEXTURE_SIZE / 2, GROUND_DOT_RADIUS, 0, Math.PI * 2);
  context.fill();
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
  texture.repeat.set(side / GROUND_DOT_SPACING, side / GROUND_DOT_SPACING);
  texture.anisotropy = renderer.capabilities.getMaxAnisotropy();
  return texture;
}

function instanced(geometry, material, matrices) {
  const mesh = new THREE.InstancedMesh(geometry, material, matrices.length);
  matrices.forEach((matrix, index) => mesh.setMatrixAt(index, matrix));
  mesh.instanceMatrix.needsUpdate = true;
  return mesh;
}

function transform(position, heading = 0, scale = new THREE.Vector3(1, 1, 1)) {
  return new THREE.Matrix4().compose(position, new THREE.Quaternion().setFromAxisAngle(THREE.Object3D.DEFAULT_UP, heading), scale);
}

function buildSlab(group, bounds) {
  const geometry = new THREE.BoxGeometry(bounds.side, SLAB_THICKNESS, bounds.side);
  const east = new THREE.MeshBasicMaterial({ color: COLORS.slabEast });
  const south = new THREE.MeshBasicMaterial({ color: COLORS.slabSouth });
  const top = new THREE.MeshBasicMaterial({ map: groundTexture(bounds.side) });
  // BoxGeometry face order: +x, -x, +y, -y, +z, -z. The camera sees +x (east), +y (top) and +z (south).
  const slab = new THREE.Mesh(geometry, [east, east, top, east, south, east]);
  slab.position.copy(scenePosition(bounds.center, bounds.center, -SLAB_THICKNESS / 2));
  group.add(slab);
}

function buildRoads(group, layout, bounds) {
  const asphalt = new THREE.MeshBasicMaterial({ color: COLORS.asphalt });
  const along = new THREE.BoxGeometry(bounds.side, SURFACE_LIFT, ROAD_WIDTH);
  const lines = layout.intersections.map(([x]) => x).filter((x, index, all) => all.indexOf(x) === index);
  const roadMatrices = [];
  const dashMatrices = [];
  const dashScale = new THREE.Vector3(DASH_LENGTH, 1, DASH_WIDTH);

  for (const line of lines) {
    // A road along x at y = line, and one along y at x = line.
    roadMatrices.push(transform(scenePosition(bounds.center, line, ROAD_Y / 2)));
    roadMatrices.push(transform(scenePosition(line, bounds.center, ROAD_Y / 2), Math.PI / 2));
    for (let start = bounds.min; start + DASH_LENGTH <= bounds.max; start += DASH_PERIOD) {
      const middle = start + DASH_LENGTH / 2;
      if (lines.some((crossing) => Math.abs(middle - crossing) < ROAD_HALF + DASH_LENGTH)) continue;
      dashMatrices.push(transform(scenePosition(middle, line, MARKING_Y), 0, dashScale));
      dashMatrices.push(transform(scenePosition(line, middle, MARKING_Y), Math.PI / 2, dashScale));
    }
  }
  group.add(instanced(along, asphalt, roadMatrices));
  const dash = new THREE.BoxGeometry(1, SURFACE_LIFT, 1);
  group.add(instanced(dash, new THREE.MeshBasicMaterial({ color: COLORS.laneMark }), dashMatrices));
  return lines;
}

function buildSignals(group, layout) {
  const barGeometry = new THREE.BoxGeometry(STOP_BAR_DEPTH, STOP_BAR_HEIGHT, ROAD_HALF);
  barGeometry.translate(0, STOP_BAR_HEIGHT / 2, 0);
  const postGeometry = new THREE.BoxGeometry(SIGNAL_POST_WIDTH, SIGNAL_POST_HEIGHT, SIGNAL_POST_WIDTH);
  postGeometry.translate(0, SIGNAL_POST_HEIGHT / 2, 0);
  const headGeometry = new THREE.BoxGeometry(SIGNAL_HEAD_SIZE, SIGNAL_HEAD_SIZE, SIGNAL_HEAD_SIZE);
  headGeometry.translate(0, SIGNAL_POST_HEIGHT + SIGNAL_HEAD_SIZE / 2, 0);

  const bars = [];
  const posts = [];
  for (const [x, y] of layout.intersections) {
    DIRECTION_VECTORS.forEach(([dx, dy], direction) => {
      const heading = (direction * Math.PI) / 2;
      const [rightX, rightY] = [dy, -dx];
      const back = layout.stop_line_setback - STOP_BAR_DEPTH / 2;
      bars.push(transform(scenePosition(x - dx * back + rightX * layout.lane_offset, y - dy * back + rightY * layout.lane_offset, MARKING_Y), heading));
      const corner = ROAD_HALF + SIGNAL_SETBACK;
      posts.push(transform(scenePosition(x - dx * corner + rightX * corner, y - dy * corner + rightY * corner)));
    });
  }
  const signalMaterial = new THREE.MeshBasicMaterial();
  const stopBars = instanced(barGeometry, signalMaterial, bars);
  const signalHeads = instanced(headGeometry, signalMaterial, posts);
  group.add(stopBars, signalHeads, instanced(postGeometry, new THREE.MeshLambertMaterial({ color: COLORS.post }), posts));
  return { stopBars, signalHeads };
}

function buildScenery(group, bounds, lines) {
  const random = seededRandom(SCENERY_SEED);
  const edges = [bounds.min, ...lines, bounds.max];
  const inset = (edge) => (lines.includes(edge) ? ROAD_HALF + CURB_SETBACK : SLAB_EDGE_MARGIN);
  const buildings = [];
  const buildingTints = [];
  const trees = [];

  for (let i = 0; i + 1 < edges.length; i++) {
    for (let j = 0; j + 1 < edges.length; j++) {
      const x0 = edges[i] + inset(edges[i]);
      const y0 = edges[j] + inset(edges[j]);
      const lot = Math.min(edges[i + 1] - inset(edges[i + 1]) - x0, edges[j + 1] - inset(edges[j + 1]) - y0) / LOT_GRID;
      for (let u = 0; u < LOT_GRID; u++) {
        for (let v = 0; v < LOT_GRID; v++) {
          const centerX = x0 + (u + 0.5) * lot;
          const centerY = y0 + (v + 0.5) * lot;
          const roll = random();
          if (roll < BUILDING_CHANCE) {
            const width = lot * between(random, BUILDING_FOOTPRINT_MIN, BUILDING_FOOTPRINT_MAX);
            const depth = lot * between(random, BUILDING_FOOTPRINT_MIN, BUILDING_FOOTPRINT_MAX);
            const height = between(random, BUILDING_HEIGHT_MIN, BUILDING_HEIGHT_MAX);
            buildings.push(transform(scenePosition(centerX, centerY), 0, new THREE.Vector3(width, height, depth)));
            buildingTints.push(random() < ACCENT_BUILDING_CHANCE ? COLORS.buildingAccent : COLORS.building);
          } else if (roll < BUILDING_CHANCE + TREE_CHANCE) {
            const count = 1 + Math.floor(random() * TREES_PER_LOT_MAX);
            for (let k = 0; k < count; k++) {
              const spread = (lot - TREE_RADIUS * 2) / 2;
              const scale = between(random, TREE_SCALE_MIN, TREE_SCALE_MAX);
              trees.push(transform(
                scenePosition(centerX + between(random, -spread, spread), centerY + between(random, -spread, spread)),
                random() * Math.PI,
                new THREE.Vector3(scale, scale, scale),
              ));
            }
          }
        }
      }
    }
  }

  const box = new THREE.BoxGeometry(1, 1, 1);
  box.translate(0, 0.5, 0);
  const buildingMesh = instanced(box, new THREE.MeshLambertMaterial(), buildings);
  buildingTints.forEach((tint, index) => buildingMesh.setColorAt(index, color(tint)));
  const crown = new THREE.ConeGeometry(TREE_RADIUS, TREE_HEIGHT, TREE_SEGMENTS);
  crown.translate(0, TRUNK_HEIGHT + TREE_HEIGHT / 2, 0);
  const trunk = new THREE.BoxGeometry(TRUNK_WIDTH, TRUNK_HEIGHT, TRUNK_WIDTH);
  trunk.translate(0, TRUNK_HEIGHT / 2, 0);
  group.add(
    buildingMesh,
    instanced(crown, new THREE.MeshLambertMaterial({ color: COLORS.tree, flatShading: true }), trees),
    instanced(trunk, new THREE.MeshLambertMaterial({ color: COLORS.trunk }), trees),
  );
}

function disposeGroup(group) {
  group.traverse((object) => {
    if (object.isInstancedMesh) object.dispose();
    if (!object.geometry) return;
    object.geometry.dispose();
    for (const material of [object.material].flat()) {
      material.map?.dispose();
      material.dispose();
    }
  });
  scene.remove(group);
}

function buildCity(layout) {
  const key = JSON.stringify([layout.size, layout.block_length, layout.lane_offset, layout.intersections]);
  if (city?.key === key) return;
  if (city) disposeGroup(city.group);

  const coordinates = layout.intersections.flat();
  const min = Math.min(...coordinates) - layout.block_length;
  const max = Math.max(...coordinates) + layout.block_length;
  const bounds = { min, max, side: max - min, center: (min + max) / 2 };
  const group = new THREE.Group();
  buildSlab(group, bounds);
  const lines = buildRoads(group, layout, bounds);
  const { stopBars, signalHeads } = buildSignals(group, layout);
  buildScenery(group, bounds, lines);
  scene.add(group);
  city = { key, group, bounds, stopBars, signalHeads };
  fitCamera();
}

function fitCamera() {
  if (!city) return;
  const { bounds } = city;
  const target = scenePosition(bounds.center, bounds.center);
  const offset = new THREE.Vector3(
    Math.sin(ISO_AZIMUTH) * Math.cos(ISO_ELEVATION),
    Math.sin(ISO_ELEVATION),
    Math.cos(ISO_AZIMUTH) * Math.cos(ISO_ELEVATION),
  ).multiplyScalar(CAMERA_DISTANCE);
  camera.position.copy(target).add(offset);
  camera.lookAt(target);
  camera.updateMatrixWorld();

  const box = new THREE.Box3(
    new THREE.Vector3(bounds.min, -SLAB_THICKNESS, -bounds.max),
    new THREE.Vector3(bounds.max, BUILDING_HEIGHT_MAX, -bounds.min),
  );
  const projected = new THREE.Box3();
  for (const x of [box.min.x, box.max.x]) {
    for (const y of [box.min.y, box.max.y]) {
      for (const z of [box.min.z, box.max.z]) {
        projected.expandByPoint(new THREE.Vector3(x, y, z).applyMatrix4(camera.matrixWorldInverse));
      }
    }
  }
  const { clientWidth: width, clientHeight: height } = elements.stage;
  const aspect = width / height;
  const size = projected.getSize(new THREE.Vector3());
  const center = projected.getCenter(new THREE.Vector3());
  const viewHeight = Math.max(size.y, size.x / aspect) * FRAME_PADDING;
  const viewWidth = viewHeight * aspect;
  camera.left = center.x - viewWidth / 2;
  camera.right = center.x + viewWidth / 2;
  camera.top = center.y + viewHeight / 2;
  camera.bottom = center.y - viewHeight / 2;
  camera.updateProjectionMatrix();
}

function resize() {
  renderer.setSize(elements.stage.clientWidth, elements.stage.clientHeight, false);
  fitCamera();
}
new ResizeObserver(resize).observe(elements.stage);

// Cars

const carBodyGeometry = new THREE.BoxGeometry(CAR_LENGTH, CAR_BODY_HEIGHT, CAR_WIDTH);
carBodyGeometry.translate(0, CAR_BODY_HEIGHT / 2, 0);
const carCabinGeometry = new THREE.BoxGeometry(CAR_CABIN_LENGTH, CAR_CABIN_HEIGHT, CAR_CABIN_WIDTH);
carCabinGeometry.translate(CAR_CABIN_SHIFT, CAR_BODY_HEIGHT + CAR_CABIN_HEIGHT / 2, 0);
const carBodyMaterial = new THREE.MeshLambertMaterial();
const carCabinMaterial = new THREE.MeshLambertMaterial({ color: COLORS.carCabin });
const carColors = { moving: color(COLORS.car), halted: color(COLORS.carHalted) };
const fleet = { capacity: 0, bodies: null, cabins: null };

function ensureFleetCapacity(count) {
  if (count <= fleet.capacity) return;
  let capacity = Math.max(fleet.capacity, INITIAL_CAR_CAPACITY);
  while (capacity < count) capacity *= 2;
  for (const mesh of [fleet.bodies, fleet.cabins]) {
    if (!mesh) continue;
    scene.remove(mesh);
    mesh.dispose();
  }
  fleet.bodies = new THREE.InstancedMesh(carBodyGeometry, carBodyMaterial, capacity);
  fleet.cabins = new THREE.InstancedMesh(carCabinGeometry, carCabinMaterial, capacity);
  for (const mesh of [fleet.bodies, fleet.cabins]) {
    mesh.frustumCulled = false; // instances move every frame, so the cached bounds would be stale
    mesh.count = 0;
    scene.add(mesh);
  }
  fleet.capacity = capacity;
}
ensureFleetCapacity(INITIAL_CAR_CAPACITY);

const frames = { previous: null, current: null, interval: INITIAL_FRAME_INTERVAL_MS };

function receiveFrame(message) {
  const receivedAt = performance.now();
  const cars = new Map(message.cars.map(([id, x, y, heading, halted]) => [id, { x, y, heading, halted }]));
  if (frames.current) {
    const measured = receivedAt - frames.current.receivedAt;
    const smoothed = frames.interval + (measured - frames.interval) * FRAME_INTERVAL_SMOOTHING;
    frames.interval = THREE.MathUtils.clamp(smoothed, MIN_FRAME_INTERVAL_MS, MAX_FRAME_INTERVAL_MS);
  }
  frames.previous = frames.current;
  frames.current = { cars, receivedAt };
}

function lerpAngle(from, to, amount) {
  const delta = Math.atan2(Math.sin(to - from), Math.cos(to - from));
  return from + delta * amount;
}

const carMatrix = new THREE.Matrix4();

function drawCars(now) {
  const { previous, current } = frames;
  if (!current) {
    fleet.bodies.count = fleet.cabins.count = 0;
    return;
  }
  ensureFleetCapacity(current.cars.size);
  const amount = THREE.MathUtils.clamp((now - current.receivedAt) / frames.interval, 0, 1);
  let index = 0;
  for (const [id, car] of current.cars) {
    const before = previous?.cars.get(id) ?? car;
    const x = before.x + (car.x - before.x) * amount;
    const y = before.y + (car.y - before.y) * amount;
    const heading = lerpAngle(before.heading, car.heading, amount);
    const centerX = x - Math.cos(heading) * (CAR_LENGTH / 2);
    const centerY = y - Math.sin(heading) * (CAR_LENGTH / 2);
    carMatrix.makeRotationY(heading).setPosition(centerX, MARKING_Y, -centerY);
    fleet.bodies.setMatrixAt(index, carMatrix);
    fleet.cabins.setMatrixAt(index, carMatrix);
    fleet.bodies.setColorAt(index, car.halted ? carColors.halted : carColors.moving);
    index++;
  }
  fleet.bodies.count = fleet.cabins.count = index;
  fleet.bodies.instanceMatrix.needsUpdate = true;
  fleet.cabins.instanceMatrix.needsUpdate = true;
  if (fleet.bodies.instanceColor) fleet.bodies.instanceColor.needsUpdate = true;
}

function paintSignals(signals) {
  if (!city) return;
  signals.forEach(([phase, yellow], intersection) => {
    DIRECTION_PHASE.forEach((directionPhase, direction) => {
      const active = directionPhase === phase;
      const tone = !active ? signalColors.red : yellow ? signalColors.yellow : signalColors.green;
      const index = intersection * DIRECTION_PHASE.length + direction;
      city.stopBars.setColorAt(index, tone);
      city.signalHeads.setColorAt(index, tone);
    });
  });
  city.stopBars.instanceColor.needsUpdate = true;
  city.signalHeads.instanceColor.needsUpdate = true;
}

// HUD

let pendingMetrics = null;

function formatClock(seconds) {
  const whole = Math.floor(seconds);
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, "0")}`;
}

function drawMetrics() {
  if (!pendingMetrics) return;
  const metrics = pendingMetrics;
  pendingMetrics = null;
  elements.averageWait.textContent = metrics.average_wait.toFixed(1);
  elements.maxWait.textContent = `${Math.round(metrics.max_wait)}s`;
  elements.inCity.textContent = metrics.in_city.toLocaleString();
  elements.exited.textContent = metrics.exited.toLocaleString();
  elements.throughput.textContent = `${Math.round(metrics.throughput_per_hour).toLocaleString()}/h`;
  elements.timeLabel.textContent = `t ${formatClock(metrics.time)}`;
}

function controllerDisplayName(name) {
  return CONTROLLER_LABELS[name] ?? name.replaceAll("_", " ");
}

function showError(detail) {
  elements.error.textContent = detail;
  elements.error.hidden = !detail;
}

function setConnection(state, text) {
  elements.connection.dataset.state = state;
  elements.connection.textContent = text;
}

function renderControllerOptions() {
  const options = controllerNames.map((name) => {
    const input = Object.assign(document.createElement("input"), {
      type: "radio",
      name: "controller",
      id: `controller-${name}`,
      value: name,
      checked: name === settings.controller,
    });
    const label = Object.assign(document.createElement("label"), { htmlFor: input.id, textContent: controllerDisplayName(name) });
    return [input, label];
  });
  elements.controllers.replaceChildren(...options.flat());
}

function syncControls() {
  elements.controllerLabel.textContent = `CONTROLLER: ${settings.controller.replaceAll("_", " ").toUpperCase()}`;
  elements.seedLabel.textContent = `seed ${settings.seed}`;
  const selected = document.getElementById(`controller-${settings.controller}`);
  if (selected) selected.checked = true;
}

function renderSpeed() {
  elements.speedValue.textContent = `${settings.speed}× real time`;
}

// Connection

const connection = { socket: null, attempt: 0, retryTimer: 0, countdownTimer: 0 };

async function loadControllers() {
  const response = await fetch("/api/controllers");
  if (!response.ok) throw new Error(`Controller list request failed with ${response.status}`);
  const body = await response.json();
  const changed = body.controllers.join() !== controllerNames.join();
  controllerNames = body.controllers;
  if (!controllerNames.includes(settings.controller)) settings.controller = body.default;
  if (changed) renderControllerOptions();
}

function send(message) {
  if (connection.socket?.readyState === SOCKET_OPEN) connection.socket.send(JSON.stringify(message));
}

function handleMessage(message) {
  if (message.type === "layout") {
    settings.controller = message.controller;
    settings.seed = message.seed;
    frames.previous = frames.current = null;
    buildCity(message);
    syncControls();
    showError("");
  } else if (message.type === "frame") {
    receiveFrame(message);
    paintSignals(message.signals);
    pendingMetrics = message.metrics;
  } else if (message.type === "error") {
    showError(message.detail);
  }
}

function clearReconnectTimers() {
  clearTimeout(connection.retryTimer);
  clearInterval(connection.countdownTimer);
}

function scheduleReconnect() {
  clearReconnectTimers();
  const delay = Math.min(RECONNECT_BASE_MS * 2 ** connection.attempt, RECONNECT_MAX_MS);
  connection.attempt += 1;
  const retryAt = performance.now() + delay;
  const showCountdown = () => {
    const seconds = Math.max(1, Math.ceil((retryAt - performance.now()) / SECOND_MS));
    setConnection("offline", `Reconnecting in ${seconds}s`);
  };
  showCountdown();
  connection.countdownTimer = setInterval(showCountdown, SECOND_MS);
  connection.retryTimer = setTimeout(connect, delay);
}

async function connect() {
  clearReconnectTimers();
  setConnection("connecting", "Connecting");
  try {
    await loadControllers();
  } catch (error) {
    showError(`Cannot reach the simulation server (${error.message}).`);
    scheduleReconnect();
    return;
  }

  const url = new URL("/ws/simulation", window.location.href);
  url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
  url.search = new URLSearchParams({ controller: settings.controller, seed: settings.seed, speed: settings.speed });
  const socket = new WebSocket(url);
  connection.socket = socket;
  socket.addEventListener("open", () => {
    connection.attempt = 0;
    setConnection("live", "Live");
  });
  socket.addEventListener("message", (event) => handleMessage(JSON.parse(event.data)));
  socket.addEventListener("close", () => {
    if (connection.socket !== socket) return;
    connection.socket = null;
    scheduleReconnect();
  });
}

// Benchmark

function formatSpread({ mean, std }, digits) {
  return `${mean.toFixed(digits)} ± ${std.toFixed(digits)}`;
}

async function loadBenchmark() {
  const response = await fetch("/api/benchmark");
  if (!response.ok) return; // 404 until `python -m rl.evaluate` has run; the panel stays hidden
  const { seeds, controllers } = await response.json();
  const rows = Object.entries(controllers).sort(([, a], [, b]) => a.average_wait.mean - b.average_wait.mean);
  elements.benchmarkRows.replaceChildren(...rows.map(([name, result], rank) => {
    const row = document.createElement("tr");
    row.classList.toggle("best", rank === 0);
    const cells = [
      controllerDisplayName(name),
      `${formatSpread(result.average_wait, 1)}s`,
      `${formatSpread(result.max_wait, 0)}s`,
      formatSpread(result.throughput_per_hour, 0),
    ];
    row.append(...cells.map((text) => Object.assign(document.createElement("td"), { textContent: text })));
    return row;
  }));
  elements.benchmarkCaption.textContent = `Mean ± std over ${seeds.length} seeds. Lower wait is better.`;
  elements.benchmark.hidden = false;
}

// Controls

elements.controllers.addEventListener("change", (event) => {
  settings.controller = event.target.value;
  send({ controller: settings.controller });
});

elements.speed.addEventListener("input", () => {
  settings.speed = SPEED_STEPS[Number(elements.speed.value)];
  renderSpeed();
  send({ speed: settings.speed });
});

elements.newTraffic.addEventListener("click", () => {
  settings.seed = Math.floor(Math.random() * (MAX_SEED + 1));
  send({ seed: settings.seed });
});

elements.speed.max = String(SPEED_STEPS.length - 1);
elements.speed.value = String(DEFAULT_SPEED_INDEX);
renderSpeed();
resize();
renderer.setAnimationLoop((now) => {
  drawCars(now);
  drawMetrics();
  renderer.render(scene, camera);
});
connect();
loadBenchmark().catch(() => {}); // the benchmark is optional; a failed request leaves the panel hidden
