// Interactive point-cloud viewer for the project page (three.js, no build step).
//
// A <div class="pcd-viewer"> holds one canvas and any number of layers, each declared as
//   <label class="checkbox"><input type="checkbox" class="pcd-layer" data-src="file.pcd" data-mb="29"
//       data-color="#5b9bd5" data-mode="solid">Layer name<span class="pcd-layer-info"></span></label>
// Every layer gets its own colouring menu (data-mode is its default: solid, rgb, z, change or cam).
// "Load" downloads the ticked layers; any other layer downloads the first time it is ticked.
//
// Reads binary PCD with float32 x/y/z, packed rgb, and optional per-point fields
// `cam` (camera index) and `cdmap` (change probability in [0, 1]; a 0/1 flag also works).
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

// ---------------------------------------------------------------- PCD parsing

const READERS = {
  F4: (dv, o) => dv.getFloat32(o, true),
  F8: (dv, o) => dv.getFloat64(o, true),
  U1: (dv, o) => dv.getUint8(o),
  U2: (dv, o) => dv.getUint16(o, true),
  U4: (dv, o) => dv.getUint32(o, true),
  I1: (dv, o) => dv.getInt8(o),
  I2: (dv, o) => dv.getInt16(o, true),
  I4: (dv, o) => dv.getInt32(o, true),
  B1: (dv, o) => dv.getUint8(o), // not in the PCD spec; some writers use it for bool
};

function parsePCD(buffer) {
  const bytes = new Uint8Array(buffer);
  // latin1 keeps one character per byte, so string indices equal byte offsets
  const head = new TextDecoder("latin1").decode(bytes.subarray(0, Math.min(bytes.length, 8192)));
  const dataLine = head.match(/^DATA[ \t]+(\S+)[^\n]*\n/m);
  if (!dataLine) return { error: "no DATA line in the PCD header" };
  if (dataLine[1] !== "binary") return { error: `PCD "DATA ${dataLine[1]}" is not supported; export DATA binary` };

  const header = {};
  for (const line of head.slice(0, dataLine.index).split("\n")) {
    const parts = line.trim().split(/\s+/);
    if (parts[0] && !parts[0].startsWith("#")) header[parts[0].toUpperCase()] = parts.slice(1);
  }
  if (!header.FIELDS || !header.SIZE || !header.TYPE) return { error: "PCD header lacks FIELDS / SIZE / TYPE" };

  const counts = header.COUNT ? header.COUNT.map(Number) : header.FIELDS.map(() => 1);
  const fields = {};
  let stride = 0;
  for (let i = 0; i < header.FIELDS.length; i++) {
    const key = header.TYPE[i] + header.SIZE[i];
    if (!READERS[key]) return { error: `unsupported PCD type ${key} for field "${header.FIELDS[i]}"` };
    fields[header.FIELDS[i]] = { offset: stride, key };
    stride += Number(header.SIZE[i]) * counts[i];
  }

  const n = header.POINTS ? Number(header.POINTS[0]) : Number(header.WIDTH[0]) * Number(header.HEIGHT[0]);
  const start = dataLine.index + dataLine[0].length;
  if (bytes.length < start + n * stride) return { error: "the PCD file is shorter than its header says" };
  return { n, stride, start, fields, view: new DataView(buffer) };
}

function readXYZ(pcd) {
  const { n, stride, view } = pcd;
  const ox = pcd.start + pcd.fields.x.offset;
  const oy = pcd.start + pcd.fields.y.offset;
  const oz = pcd.start + pcd.fields.z.offset;
  const pos = new Float32Array(n * 3);
  for (let i = 0, b = 0; i < n; i++, b += stride) {
    pos[3 * i] = view.getFloat32(ox + b, true);
    pos[3 * i + 1] = view.getFloat32(oy + b, true);
    pos[3 * i + 2] = view.getFloat32(oz + b, true);
  }
  return pos;
}

// packed 0x(AA)RRGGBB in 4 bytes, whatever TYPE the header declares; grey when absent
function readRGB(pcd) {
  const rgb = new Uint8Array(pcd.n * 3);
  const f = pcd.fields.rgb || pcd.fields.rgba;
  if (!f) return rgb.fill(180);
  const o0 = pcd.start + f.offset;
  for (let i = 0; i < pcd.n; i++) {
    const v = pcd.view.getUint32(o0 + i * pcd.stride, true);
    rgb[3 * i] = (v >>> 16) & 255;
    rgb[3 * i + 1] = (v >>> 8) & 255;
    rgb[3 * i + 2] = v & 255;
  }
  return rgb;
}

function readScalar(pcd, name, ArrayType) {
  const f = pcd.fields[name];
  const read = READERS[f.key];
  const out = new ArrayType(pcd.n);
  for (let i = 0, o = pcd.start + f.offset; i < pcd.n; i++, o += pcd.stride) out[i] = read(pcd.view, o);
  return out;
}

// ---------------------------------------------------------------- per-frame copies -> one point

// One point per distinct position: mean colour over its copies, smallest camera id that sees it,
// highest change probability over its copies. Returns null when there is nothing to merge.
function mergeDuplicates(pos, rgb, cam, cd, n) {
  const bits = new Uint32Array(pos.buffer, pos.byteOffset, n * 3);
  let size = 1;
  while (size < n * 1.5) size *= 2;
  const mask = size - 1;
  const table = new Int32Array(size).fill(-1); // hash slot -> merged id
  const first = new Int32Array(n); // merged id -> first input index
  const sum = new Uint32Array(n * 3);
  const count = new Uint32Array(n);
  const minCam = new Uint16Array(n).fill(65535);
  const maxCd = new Float32Array(n);

  let m = 0;
  for (let i = 0; i < n; i++) {
    const a = bits[3 * i], b = bits[3 * i + 1], c = bits[3 * i + 2];
    let h = Math.imul(a, 0x9e3779b1) ^ Math.imul(b, 0x85ebca77) ^ Math.imul(c, 0xc2b2ae3d);
    h ^= h >>> 15;
    h = Math.imul(h, 0x2c1b3c6d);
    h ^= h >>> 12;
    let s = h & mask;
    let u = table[s];
    while (u !== -1) {
      const j = 3 * first[u];
      if (bits[j] === a && bits[j + 1] === b && bits[j + 2] === c) break;
      s = (s + 1) & mask;
      u = table[s];
    }
    if (u === -1) {
      u = m++;
      table[s] = u;
      first[u] = i;
    }
    sum[3 * u] += rgb[3 * i];
    sum[3 * u + 1] += rgb[3 * i + 1];
    sum[3 * u + 2] += rgb[3 * i + 2];
    count[u]++;
    if (cam[i] < minCam[u]) minCam[u] = cam[i];
    if (cd[i] > maxCd[u]) maxCd[u] = cd[i];
  }
  if (m === n) return null;

  const out = { n: m, pos: new Float32Array(m * 3), rgb: new Uint8Array(m * 3), cam: minCam.slice(0, m), cd: maxCd.slice(0, m) };
  for (let u = 0; u < m; u++) {
    for (let k = 0; k < 3; k++) {
      out.pos[3 * u + k] = pos[3 * first[u] + k];
      out.rgb[3 * u + k] = Math.round(sum[3 * u + k] / count[u]);
    }
  }
  return out;
}

// 1st and 99th percentile of z, from an evenly spaced sample (keeps a few outliers from squashing the colours)
function zRange(pos, n) {
  const m = Math.min(n, 200000);
  const zs = new Float32Array(m);
  for (let i = 0; i < m; i++) zs[i] = pos[3 * Math.floor((i * n) / m) + 2];
  zs.sort();
  return [zs[Math.floor(0.01 * (m - 1))], zs[Math.floor(0.99 * (m - 1))]];
}

function buildLayer(buffer) {
  const pcd = parsePCD(buffer);
  if (pcd.error) return pcd;
  if (!["x", "y", "z"].every((k) => pcd.fields[k] && pcd.fields[k].key === "F4")) {
    return { error: "x, y and z must be float32 (TYPE F, SIZE 4)" };
  }
  const n = pcd.n;
  const pos = readXYZ(pcd);
  const rgb = readRGB(pcd);
  const hasCam = Boolean(pcd.fields.cam);
  const cam = hasCam ? readScalar(pcd, "cam", Uint16Array) : new Uint16Array(n);
  const hasCd = Boolean(pcd.fields.cdmap);
  const cd = hasCd ? readScalar(pcd, "cdmap", Float32Array) : new Float32Array(n);

  let numCams = 1;
  for (let i = 0; i < n; i++) if (cam[i] + 1 > numCams) numCams = cam[i] + 1;
  const camCount = new Uint32Array(numCams);
  for (let i = 0; i < n; i++) camCount[cam[i]]++;
  const camCum = new Uint32Array(numCams);
  camCount.reduce((acc, c, k) => (camCum[k] = acc + c), 0);

  return {
    n, pos, rgb, cam, cd, hasCam, hasCd, numCams, camCount, camCum,
    zRange: zRange(pos, n),
    merged: mergeDuplicates(pos, rgb, cam, cd, n),
  };
}

function makeGeometry(pos, rgb, cam, cd) {
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  g.setAttribute("rgb", new THREE.BufferAttribute(rgb, 3, true));
  g.setAttribute("cam", new THREE.BufferAttribute(cam, 1));
  g.setAttribute("cd", new THREE.BufferAttribute(cd, 1));
  return g;
}

// ---------------------------------------------------------------- rendering

const COLOR_MODES = { rgb: 0, cam: 1, change: 2, solid: 3, z: 4 };
const MODE_OPTIONS = [
  ["solid", "Layer colour"],
  ["rgb", "RGB"],
  ["z", "Height (z)"],
  ["change", "Change probability"],
  ["cam", "Camera index"],
];

// Points keep a fixed size in metres (uSize) and are drawn round; frames outside
// [uCamMin, uCamMax] are pushed outside the clip volume.
const VERT = /* glsl */ `
attribute vec3 rgb;
attribute float cam;
attribute float cd;
uniform float uCamMin;
uniform float uCamMax;
uniform float uColorMode; // 0 rgb, 1 camera index, 2 change probability, 3 layer colour, 4 height
uniform float uNumCams;
uniform float uZMin;
uniform float uZMax;
uniform float uSize;
uniform float uProjScale;
uniform vec3 uLayerColor;
varying vec3 vColor;

// blue, cyan, green, yellow, red (same stops as the .pcd-bar legend in index.html)
vec3 colormap(float t) {
  vec3 c0 = vec3(0.0, 0.0, 1.0);
  vec3 c1 = vec3(0.0, 1.0, 1.0);
  vec3 c2 = vec3(0.0, 1.0, 0.0);
  vec3 c3 = vec3(1.0, 1.0, 0.0);
  vec3 c4 = vec3(1.0, 0.0, 0.0);
  float x = clamp(t, 0.0, 1.0) * 4.0;
  if (x < 1.0) return mix(c0, c1, x);
  if (x < 2.0) return mix(c1, c2, x - 1.0);
  if (x < 3.0) return mix(c2, c3, x - 2.0);
  return mix(c3, c4, x - 3.0);
}

void main() {
  if (cam < uCamMin - 0.5 || cam > uCamMax + 0.5) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    gl_PointSize = 0.0;
    vColor = vec3(0.0);
    return;
  }
  if (uColorMode < 0.5) vColor = rgb;
  else if (uColorMode < 1.5) vColor = colormap(cam / max(uNumCams - 1.0, 1.0));
  else if (uColorMode < 2.5) vColor = mix(rgb * 0.35 + 0.05, vec3(1.0, 0.25, 0.25), clamp(cd, 0.0, 1.0));
  else if (uColorMode < 3.5) vColor = uLayerColor;
  else vColor = colormap((position.z - uZMin) / max(uZMax - uZMin, 1e-6));
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  // change probability: pull likely-changed points (p >= 0.5) 0.3 m toward the camera along their own
  // view ray, so a coincident LiDAR surface cannot hide them; their screen position is unchanged
  if (uColorMode > 1.5 && uColorMode < 2.5 && cd > 0.5) mv.xyz *= max(1.0 - 0.3 / length(mv.xyz), 0.5);
  gl_Position = projectionMatrix * mv;
  gl_PointSize = max(uSize * uProjScale / -mv.z, 1.5);
}`;

const FRAG = /* glsl */ `
varying vec3 vColor;
void main() {
  vec2 d = gl_PointCoord - 0.5;
  if (dot(d, d) > 0.25) discard;
  gl_FragColor = vec4(vColor, 1.0);
}`;

// three.js r170 needs WebGL 2; without it, creating the renderer throws.
function webgl2Available() {
  const gl = window.WebGL2RenderingContext ? document.createElement("canvas").getContext("webgl2") : null;
  if (!gl) return false;
  const lose = gl.getExtension("WEBGL_lose_context");
  if (lose) lose.loseContext(); // free the probe context
  return true;
}

async function download(url, onProgress) {
  const res = await fetch(url);
  if (!res.ok || !res.body) return null;
  const total = Number(res.headers.get("Content-Length")) || 0;
  const reader = res.body.getReader();
  const chunks = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.length;
    onProgress(got, total);
  }
  const bytes = new Uint8Array(got);
  let offset = 0;
  for (const c of chunks) {
    bytes.set(c, offset);
    offset += c.length;
  }
  return bytes.buffer;
}

// "#5b9bd5" -> raw sRGB components (bypasses three.js colour management, like the rgb attribute)
function hexToVec3(hex) {
  const v = parseInt(hex.replace("#", ""), 16);
  return new THREE.Vector3(((v >> 16) & 255) / 255, ((v >> 8) & 255) / 255, (v & 255) / 255);
}

const fmt = (x) => x.toLocaleString("en-US");
const nextPaint = () => new Promise((resolve) => requestAnimationFrame(() => resolve()));

// ---------------------------------------------------------------- viewer

function startViewer(root, layers) {
  const $ = (cls) => root.querySelector("." + cls);
  const status = (msg) => {
    $("pcd-status").textContent = msg;
  };
  $("pcd-load").style.display = "none";
  if (!webgl2Available()) {
    status(
      "This viewer needs WebGL 2, which is switched off or unavailable in this browser. " +
        "In Chrome: Settings → System → “Use graphics acceleration when available”, then relaunch."
    );
    return null;
  }

  // --- three.js scene
  const box = $("pcd-canvas");
  const renderer = new THREE.WebGLRenderer({ antialias: false });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  box.appendChild(renderer.domElement);
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x111111);
  const camera = new THREE.PerspectiveCamera(50, 1, 0.05, 1000);
  camera.up.set(0, 0, 1); // z-up; must be set before OrbitControls is created
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;

  // uniforms every layer shares; each layer adds its own uColorMode and uLayerColor
  const shared = {
    uCamMin: { value: 0 },
    uCamMax: { value: 1e9 },
    uNumCams: { value: 1 },
    uZMin: { value: 0 },
    uZMax: { value: 1 },
    uSize: { value: 0.05 },
    uProjScale: { value: 1 },
  };

  let needsRender = true;
  const requestRender = () => {
    needsRender = true;
  };
  controls.addEventListener("change", requestRender);
  renderer.setAnimationLoop(() => {
    controls.update();
    if (!needsRender) return;
    needsRender = false;
    renderer.render(scene, camera);
  });

  function resize() {
    const w = box.clientWidth;
    const h = box.clientHeight;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    const bufferHeight = renderer.getDrawingBufferSize(new THREE.Vector2()).y;
    shared.uProjScale.value = bufferHeight / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2));
    requestRender();
  }
  new ResizeObserver(resize).observe(box);

  // starting view: angled view over the first layer that loads (all layers share one origin)
  let home = null;
  function setHome(geometry) {
    const bbox = new THREE.Box3().setFromBufferAttribute(geometry.attributes.position);
    const center = bbox.getCenter(new THREE.Vector3());
    const extent = bbox.getSize(new THREE.Vector3());
    const radius = Math.max(extent.x, extent.y, extent.z);
    camera.far = Math.max(1000, 20 * radius);
    camera.updateProjectionMatrix();
    home = {
      position: center.clone().add(new THREE.Vector3(-0.25 * radius, -0.55 * radius, 0.35 * radius)),
      target: center,
    };
  }
  function resetView() {
    if (!home) return;
    camera.position.copy(home.position);
    controls.target.copy(home.target);
    controls.update();
    requestRender();
  }

  // --- controls
  const show = $("pcd-show");
  const frame = $("pcd-frame");
  const size = $("pcd-size");
  const play = $("pcd-play");
  const legends = { change: $("pcd-legend-change"), z: $("pcd-legend-z"), cam: $("pcd-legend-cam") };

  function apply() {
    const ready = layers.filter((l) => l.state === "ready");
    const shown = ready.filter((l) => l.input.checked);
    const numCams = Math.max(1, ...ready.map((l) => l.data.numCams));
    shared.uNumCams.value = numCams;
    frame.max = String(numCams - 1);
    $("pcd-legend-max").textContent = String(numCams - 1);
    if (ready.length) {
      shared.uZMin.value = Math.min(...ready.map((l) => l.data.zRange[0]));
      shared.uZMax.value = Math.max(...ready.map((l) => l.data.zRange[1]));
      $("pcd-z-min").textContent = `${shared.uZMin.value.toFixed(1)} m`;
      $("pcd-z-max").textContent = `${shared.uZMax.value.toFixed(1)} m`;
    }
    const anyCam = ready.some((l) => l.data.hasCam);
    root.querySelectorAll(".pcd-needs-cam").forEach((el) => {
      el.style.display = ready.length && !anyCam ? "none" : "";
    });

    const mode = anyCam ? show.value : "all";
    const k = Math.min(Number(frame.value), numCams - 1);
    const all = mode === "all";
    for (const l of ready) l.points.geometry = all ? l.merged : l.raw;
    shared.uCamMin.value = all ? 0 : mode === "one" ? k : 0;
    shared.uCamMax.value = all ? 1e9 : k;
    shared.uSize.value = Number(size.value) / 100; // slider is in cm

    $("pcd-frame-label").textContent = all ? "all frames" : mode === "one" ? `frame ${k}` : `frames 0–${k}`;
    const used = new Set(shown.map((l) => l.mode.value));
    for (const [key, el] of Object.entries(legends)) el.style.display = used.has(key) ? "flex" : "none";
    $("pcd-legend-note").textContent = all ? "(merged view: colour = first camera that sees the point)" : "";

    const count = (d) => (all ? (d.merged ? d.merged.n : d.n) : mode === "one" ? d.camCount[k] || 0 : d.camCum[Math.min(k, d.numCams - 1)]);
    const suffix = all ? "" : mode === "one" ? ` (camera ${k})` : ` (cameras 0–${k})`;
    $("pcd-stats").textContent = shown.length
      ? shown.map((l) => `${l.name}: ${fmt(count(l.data))} points`).join(" · ") + suffix
      : "No layer shown.";
    requestRender();
  }

  let timer = null;
  function stopPlaying() {
    if (timer === null) return;
    clearInterval(timer);
    timer = null;
    play.textContent = "▶";
  }
  show.addEventListener("change", () => {
    if (show.value === "all") stopPlaying();
    apply();
  });
  frame.addEventListener("input", () => {
    if (show.value === "all") show.value = "one";
    apply();
  });
  play.addEventListener("click", () => {
    if (timer !== null) return stopPlaying();
    if (show.value === "all") show.value = "one";
    play.textContent = "❚❚";
    timer = setInterval(() => {
      frame.value = String((Number(frame.value) + 1) % (Number(frame.max) + 1));
      apply();
    }, 400);
  });
  size.addEventListener("input", apply);
  $("pcd-reset").addEventListener("click", resetView);

  // --- layers
  async function loadLayer(layer) {
    layer.state = "loading";
    layer.input.disabled = true;
    const progress = (msg) => {
      layer.info.textContent = msg;
      if (!home) status(`${layer.name}: ${msg}`);
    };
    const buffer = await download(layer.input.dataset.src, (got, total) =>
      progress(`${(got / 1e6).toFixed(1)}${total ? ` / ${(total / 1e6).toFixed(1)}` : ""} MB`)
    );
    layer.input.disabled = false;
    if (!buffer) {
      layer.state = "idle"; // ticking it again retries
      progress("download failed");
      return;
    }
    progress("reading …");
    await nextPaint();
    const data = buildLayer(buffer);
    if (data.error) {
      layer.state = "error";
      progress(data.error);
      return;
    }

    layer.data = data;
    layer.raw = makeGeometry(data.pos, data.rgb, data.cam, data.cd);
    layer.merged = data.merged ? makeGeometry(data.merged.pos, data.merged.rgb, data.merged.cam, data.merged.cd) : layer.raw;
    const material = new THREE.ShaderMaterial({
      vertexShader: VERT,
      fragmentShader: FRAG,
      uniforms: {
        ...shared,
        uColorMode: { value: COLOR_MODES[layer.mode.value] },
        uLayerColor: { value: hexToVec3(layer.hex) },
      },
    });
    layer.points = new THREE.Points(layer.merged, material);
    layer.points.frustumCulled = false;
    // earlier layers draw last, so they win where two layers have identical points
    // (outdated LiDAR over updated LiDAR: only what the update added keeps the updated layer's colour)
    layer.points.renderOrder = layers.length - layers.indexOf(layer);
    layer.points.visible = layer.input.checked;
    scene.add(layer.points);
    layer.state = "ready";
    layer.info.textContent = "";

    if (!home) {
      setHome(layer.merged);
      resetView();
      $("pcd-overlay").style.display = "none";
      root.classList.add("pcd-ready");
    }
    apply();
  }

  function onLayerToggle(layer) {
    if (layer.state === "idle" && layer.input.checked) loadLayer(layer);
    if (layer.state === "ready") {
      layer.points.visible = layer.input.checked;
      apply();
    }
  }

  function onModeChange(layer) {
    if (layer.state !== "ready") return; // the menu value is read when the layer finishes loading
    layer.points.material.uniforms.uColorMode.value = COLOR_MODES[layer.mode.value];
    apply();
  }

  (async () => {
    for (const l of layers) if (l.input.checked) await loadLayer(l);
  })();
  return { onLayerToggle, onModeChange };
}

function initViewer(root) {
  const $ = (cls) => root.querySelector("." + cls);
  const layers = [...root.querySelectorAll(".pcd-layer")].map((input) => {
    const label = input.parentElement;
    const info = label.querySelector(".pcd-layer-info");
    const name = label.textContent.replace(info ? info.textContent : "", "").trim();
    const hex = input.dataset.color || "#cccccc";

    // colour dot next to the name, and a per-layer colouring menu after the label
    const swatch = document.createElement("span");
    swatch.className = "pcd-swatch";
    swatch.style.background = hex;
    input.after(swatch);
    const mode = document.createElement("select");
    mode.className = "pcd-layer-mode";
    mode.setAttribute("aria-label", `Colouring of ${name}`);
    for (const [value, text] of MODE_OPTIONS) mode.add(new Option(text, value));
    mode.value = input.dataset.mode in COLOR_MODES ? input.dataset.mode : "rgb";
    const modeBox = document.createElement("div");
    modeBox.className = "select is-small";
    modeBox.append(mode);
    const item = document.createElement("div");
    item.className = "pcd-layer-item";
    label.replaceWith(item);
    item.append(label, modeBox);

    return { input, info, name, hex, mode, state: "idle" };
  });
  for (const l of layers) l.info.textContent = l.input.dataset.mb ? `${l.input.dataset.mb} MB` : "";

  // before starting, ticking layers only changes what "Load" will download
  const updateLoadButton = () => {
    const mb = layers.filter((l) => l.input.checked).reduce((s, l) => s + Number(l.input.dataset.mb || 0), 0);
    const any = layers.some((l) => l.input.checked);
    $("pcd-load-text").textContent = any ? `Load point clouds${mb ? ` (${mb} MB)` : ""}` : "Tick a layer to load";
    $("pcd-load").disabled = !any;
  };
  updateLoadButton();

  let viewer = null;
  for (const l of layers) {
    l.input.addEventListener("change", () => (viewer ? viewer.onLayerToggle(l) : updateLoadButton()));
    l.mode.addEventListener("change", () => {
      if (viewer) viewer.onModeChange(l);
    });
  }
  $("pcd-load").addEventListener("click", () => {
    viewer = startViewer(root, layers);
  });
}

document.querySelectorAll(".pcd-viewer").forEach(initViewer);
