// Sandevistan live demo: a WebGL2 port of the effect in our Python package.
//
// Every new camera frame:
//   segment (MediaPipe)  ->  refine mask (temporal blend, blur, smoothstep, dilate)
//   ->  advance the toggle and the world clock
//   ->  stamp the afterimage trail (ribbon buffer or spaced "anime" copies)
//   ->  time bend: store the frame, redraw the world as it was at t - lag
//   ->  glow  ->  composite (green world, trail, live person on top).
// The camera is assumed static (a webcam), so the homography step of the
// Python version is left out.

import { FilesetResolver, ImageSegmenter } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.4.0/vision_bundle.mjs";

const WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.4.0/wasm";
const MODELS = {
  quality: {
    url: "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite",
    backgroundFirst: true, // person = 1 - background confidence
  },
  fast: {
    url: "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite",
    backgroundFirst: false,
  },
};

// ------------------------------------------------------------------ settings
// Defaults follow EffectConfig in src/sandevistan/config.py.
const DEFAULTS = {
  // effect
  transition: 0.45,   // s to fade in/out
  hueSpeed: 0.9,      // palette cycles per second
  // time bend
  timeBend: true,
  timeScale: 0.25,
  maxLag: 3.0,
  timeInterp: "blend", // "blend" | "nearest"
  ghostFill: true,
  // trail
  style: "ribbon",
  halfLife: 0.30,
  drift: 0,            // frame widths per second
  stampOpacity: 0.75,
  echoBright: 0.75,
  rim: 0.35,
  tint: 0.9,
  glow: 0.30,
  palette: "edgerunners",
  interpolate: true,
  maxInbetweens: 6,
  inbetweenSpacing: 7, // px
  echoEvery: 0.07,
  echoCount: 10,
  echoFade: false,     // anime copies fade with age (halfLife)
  // world
  grade: "green",
  green: 1.0,
  bgBright: 0.7,
  vignette: 0.28,
  // mask
  stability: 0.45,
  maskEdge: 0,
  maskDilate: 2,
  showMask: false,
  // camera / display
  model: "quality",
  resolution: "540",
  mirror: true,
  showHud: true,
};
const STORE_KEY = "sandevistan-demo-settings-v1";
const cfg = { ...DEFAULTS, ...loadSettings() };
function loadSettings() {
  try {
    const saved = JSON.parse(localStorage.getItem(STORE_KEY) || "{}");
    return Object.fromEntries(Object.entries(saved).filter(([k, v]) => k in DEFAULTS && typeof v === typeof DEFAULTS[k]));
  } catch { return {}; }
}
let saveTimer = 0;
function saveSettings() {
  clearTimeout(saveTimer);
  saveTimer = setTimeout(() => { try { localStorage.setItem(STORE_KEY, JSON.stringify(cfg)); } catch {} }, 300);
}
const WORLD_FPS = 30;    // frames stored per second for time bend
const WORLD_MAX_W = 640; // stored world frames are at most this wide

// Background grades: color = A*l + Q*l^2 + B, in RGB. "green" is grade_green in effect.py.
const GRADES = {
  green:   { A: [0.00, 0.90, 0.16], Q: [0.36, 0.00, 0.00], B: [0.010, 0.030, 0.012] },
  cyan:    { A: [0.00, 0.70, 0.95], Q: [0.30, 0.15, 0.00], B: [0.005, 0.020, 0.030] },
  red:     { A: [0.95, 0.10, 0.18], Q: [0.00, 0.40, 0.30], B: [0.030, 0.004, 0.006] },
  violet:  { A: [0.55, 0.12, 0.95], Q: [0.30, 0.25, 0.00], B: [0.015, 0.005, 0.030] },
  amber:   { A: [0.95, 0.55, 0.05], Q: [0.00, 0.25, 0.10], B: [0.030, 0.015, 0.004] },
  mono:    { A: [0.85, 0.85, 0.85], Q: [0.00, 0.00, 0.00], B: [0.010, 0.010, 0.010] },
};

// ------------------------------------------------------------------- palette
const PALETTES = {
  edgerunners: [[255, 40, 170], [255, 70, 60], [255, 190, 40], [190, 255, 60], [40, 255, 170], [40, 200, 255], [120, 90, 255]],
  cyber: [[255, 0, 200], [0, 240, 255], [255, 240, 0]],
  synthwave: [[255, 60, 180], [120, 60, 255], [40, 220, 255]],
  fire: [[255, 30, 0], [255, 140, 0], [255, 235, 110]],
  ice: [[180, 240, 255], [60, 160, 255], [140, 100, 255]],
};
function paletteColor(name, phase) {
  const p = ((phase % 1) + 1) % 1;
  if (name === "rainbow") return hsv(p, 0.85, 1);
  const stops = PALETTES[name] || PALETTES.edgerunners;
  const n = stops.length;
  const x = p * n;
  const i = Math.floor(x) % n;
  let f = x - Math.floor(x);
  f = f * f * (3 - 2 * f);
  const a = stops[i], b = stops[(i + 1) % n];
  return [0, 1, 2].map((c) => (a[c] * (1 - f) + b[c] * f) / 255);
}
function hsv(h, s, v) {
  const i = Math.floor(h * 6), f = h * 6 - i;
  const p = v * (1 - s), q = v * (1 - f * s), t = v * (1 - (1 - f) * s);
  return [[v, t, p], [q, v, p], [p, v, t], [p, q, v], [t, p, v], [v, p, q]][i % 6];
}
const smoothstep = (x) => { x = Math.min(Math.max(x, 0), 1); return x * x * (3 - 2 * x); };

// --------------------------------------------------------- toggle and clock
class SmoothToggle {
  constructor(duration) { this.duration = duration; this.target = 0; this.value = 0; }
  get active() { return this.target > 0.5; }
  set(on) { this.target = on ? 1 : 0; }
  toggle() { this.set(!this.active); }
  update(dt) {
    const step = Math.max(dt, 0) / this.duration;
    this.value = this.value < this.target ? Math.min(this.target, this.value + step) : Math.max(this.target, this.value - step);
    return this.eased;
  }
  get eased() { return smoothstep(this.value); }
  get idle() { return this.value <= 0 && this.target <= 0; }
}

// How far the world lags behind real time (WorldClock in timewarp.py).
class WorldClock {
  constructor() { this.reset(); }
  reset() { this.lag = 0; this.k = 0; this.release = null; }
  update(dt, k, active, scale, maxLag) {
    if (active) {
      this.release = null;
      const slow = 1 - Math.min(Math.max(scale, 0), 1);
      this.lag = Math.min(this.lag + k * slow * Math.max(dt, 0), maxLag);
    } else if (this.lag > 0) {
      if (!this.release) this.release = [this.lag, this.k];
      const [lag0, k0] = this.release;
      this.lag = k0 > 1e-6 ? lag0 * Math.min(k / k0, 1) : 0;
      if (this.lag <= 0) { this.lag = 0; this.release = null; }
    }
    this.k = k;
    return this.lag;
  }
}

// ---------------------------------------------------------------------- DOM
const $ = (id) => document.getElementById(id);
const canvas = $("out");
const video = $("cam");
const ui = {
  intro: $("intro"), start: $("start"), error: $("error"), hud: $("hud"), state: $("state"),
  heat: $("heat"), heatWrap: $("heatWrap"), speed: $("speedLabel"), fps: $("fps"),
  engage: $("engage"), rec: $("rec"), recBadge: $("recBadge"), shot: $("shot"),
};

// ----------------------------------------------------------------- WebGL2
const gl = canvas.getContext("webgl2", { alpha: false, antialias: false, premultipliedAlpha: false });
if (!gl) fail("This browser doesn't support WebGL2, which the demo needs.");
const halfFloat = gl && !!gl.getExtension("EXT_color_buffer_float");

const VS = `#version 300 es
in vec2 aPos; out vec2 vUV;
void main() { vUV = aPos * 0.5 + 0.5; gl_Position = vec4(aPos, 0.0, 1.0); }`;

const HEAD = `#version 300 es
precision highp float;
in vec2 vUV; out vec4 o;
`;

const FS = {
  // Camera -> GL-oriented frame, mirrored if asked.
  frame: HEAD + `uniform sampler2D uCam; uniform float uMirror;
void main() {
  vec2 uv = vec2(uMirror > 0.5 ? 1.0 - vUV.x : vUV.x, 1.0 - vUV.y);
  o = vec4(texture(uCam, uv).rgb, 1.0);
}`,

  // Temporal stabilization (MaskRefiner): follow the new mask where it disagrees.
  maskTemporal: HEAD + `uniform sampler2D uRaw, uPrev; uniform float uHasPrev, uBase;
void main() {
  float m = texture(uRaw, vUV).r;
  if (uHasPrev > 0.5) {
    float p = texture(uPrev, vUV).r;
    float w = clamp(uBase + 4.0 * abs(m - p), 0.0, 1.0);
    m = p + w * (m - p);
  }
  o = vec4(m, 0.0, 0.0, 1.0);
}`,

  // Small blur, then a smoothstep that firms up the edge.
  maskSoft: HEAD + `uniform sampler2D uTex; uniform vec2 uTexel; uniform float uLo, uHi;
void main() {
  vec2 d = uTexel * 1.5;
  float s = texture(uTex, vUV).r * 4.0;
  s += (texture(uTex, vUV + vec2(d.x, 0)).r + texture(uTex, vUV - vec2(d.x, 0)).r
      + texture(uTex, vUV + vec2(0, d.y)).r + texture(uTex, vUV - vec2(0, d.y)).r) * 2.0;
  s += texture(uTex, vUV + d).r + texture(uTex, vUV - d).r
     + texture(uTex, vUV + vec2(d.x, -d.y)).r + texture(uTex, vUV + vec2(-d.x, d.y)).r;
  s /= 16.0;
  o = vec4(smoothstep(uLo, uHi, s), 0.0, 0.0, 1.0);
}`,

  // Grow the mask a few px so no green fringe touches the person.
  maskDilate: HEAD + `uniform sampler2D uTex; uniform vec2 uTexel; uniform float uR;
void main() {
  vec2 d = uTexel * uR;
  float m = texture(uTex, vUV).r;
  for (int i = 0; i < 8; i++) {
    float a = float(i) * 0.785398;
    m = max(m, texture(uTex, vUV + vec2(cos(a), sin(a)) * d).r);
  }
  o = vec4(m, 0.0, 0.0, 1.0);
}`,

  // Ribbon trail: fade the buffer, then lay down one tinted stamp of the person.
  // Premultiplied RGBA:  B = S*a + B*(1-a).
  trail: HEAD + `uniform sampler2D uPrev, uFrame, uMask;
uniform vec2 uTexel, uShift, uStampOff;
uniform float uDecay, uFade, uK, uOpacity, uBright, uRim, uTint; uniform vec3 uColor;
bool inside(vec2 p) { return all(greaterThanEqual(p, vec2(0.0))) && all(lessThanEqual(p, vec2(1.0))); }
void main() {
  vec2 pp = vUV - uShift;
  vec4 prev = inside(pp) ? texture(uPrev, pp) * uDecay : vec4(0.0);
  vec2 sp = vUV + uStampOff;
  if (!inside(sp)) { o = prev; return; }
  float m = texture(uMask, sp).r;
  float er = m;
  vec2 d = uTexel * 2.0;
  for (int i = 0; i < 8; i++) {
    float a = float(i) * 0.785398;
    er = min(er, texture(uMask, sp + vec2(cos(a), sin(a)) * d).r);
  }
  float rim = clamp(m - er, 0.0, 1.0);
  float luma = dot(texture(uFrame, sp).rgb, vec3(0.299, 0.587, 0.114));
  vec3 tinted = (0.22 + 0.95 * luma) * uBright * uColor;
  tinted = vec3(luma) + (tinted - vec3(luma)) * uTint; // 0 = grayscale echoes
  tinted += rim * uRim * uColor;
  float a = clamp(m * uOpacity * uK, 0.0, 1.0);
  o = vec4(tinted * (a * uFade) + prev.rgb * (1.0 - a), a * uFade + prev.a * (1.0 - a));
}`,

  // One spaced ("anime") afterimage, premultiplied, on its own texture.
  stamp: HEAD + `uniform sampler2D uFrame, uMask; uniform vec2 uTexel;
uniform float uK, uOpacity, uBright, uRim, uTint; uniform vec3 uColor;
void main() {
  float m = texture(uMask, vUV).r;
  float er = m;
  vec2 d = uTexel * 2.0;
  for (int i = 0; i < 8; i++) {
    float a = float(i) * 0.785398;
    er = min(er, texture(uMask, vUV + vec2(cos(a), sin(a)) * d).r);
  }
  float rim = clamp(m - er, 0.0, 1.0);
  float luma = dot(texture(uFrame, vUV).rgb, vec3(0.299, 0.587, 0.114));
  vec3 tinted = (0.22 + 0.95 * luma) * uBright * uColor;
  tinted = vec3(luma) + (tinted - vec3(luma)) * uTint; // 0 = grayscale echoes
  tinted += rim * uRim * uColor;
  float a = clamp(m * uOpacity * uK, 0.0, 1.0);
  o = vec4(tinted * a, a);
}`,

  // Draw a texture shifted by uOff (used with premultiplied "over" blending).
  blit: HEAD + `uniform sampler2D uTex; uniform vec2 uOff; uniform float uAlpha;
void main() {
  vec2 p = vUV - uOff;
  o = (all(greaterThanEqual(p, vec2(0.0))) && all(lessThanEqual(p, vec2(1.0)))) ? texture(uTex, p) * uAlpha : vec4(0.0);
}`,

  // Time bend storage: the frame plus its person mask in alpha.
  worldStore: HEAD + `uniform sampler2D uFrame, uMask;
void main() { o = vec4(texture(uFrame, vUV).rgb, texture(uMask, vUV).r); }`,

  // The world at time tau: cross-fade the two stored frames around it, and
  // fill where a person stood in them ("our ghost") from the live frame.
  worldRender: HEAD + `uniform sampler2D uA, uB, uLive; uniform float uF, uGhost; uniform vec2 uTexel;
void main() {
  vec4 a = texture(uA, vUV), b = texture(uB, vUV);
  vec3 col = mix(a.rgb, b.rgb, uF);
  if (uGhost < 0.5) { o = vec4(col, 1.0); return; }
  float g = max(a.a, b.a);
  for (int r = 1; r <= 2; r++) {
    vec2 d = uTexel * (r == 1 ? 3.0 : 7.0);
    for (int i = 0; i < 8; i++) {
      float ang = float(i) * 0.785398;
      vec2 p = vUV + vec2(cos(ang), sin(ang)) * d;
      g = max(g, max(texture(uA, p).a, texture(uB, p).a));
    }
  }
  g = smoothstep(0.08, 0.5, g);
  o = vec4(mix(col, texture(uLive, vUV).rgb, g), 1.0);
}`,

  // Glow source: the visible trail (not the stamp hidden under the person), at 1/4 size.
  glowDown: HEAD + `uniform sampler2D uTrail, uMask; uniform vec2 uTexel;
void main() {
  vec3 s = vec3(0.0);
  for (int y = 0; y < 2; y++) for (int x = 0; x < 2; x++) {
    vec2 p = vUV + (vec2(float(x), float(y)) - 0.5) * uTexel * 2.0;
    s += texture(uTrail, p).rgb * (1.0 - texture(uMask, p).r);
  }
  o = vec4(s * 0.25, 1.0);
}`,

  blur: HEAD + `uniform sampler2D uTex; uniform vec2 uStep;
void main() {
  vec3 s = texture(uTex, vUV).rgb * 0.227027;
  s += (texture(uTex, vUV + uStep * 1.3846).rgb + texture(uTex, vUV - uStep * 1.3846).rgb) * 0.316216;
  s += (texture(uTex, vUV + uStep * 3.2308).rgb + texture(uTex, vUV - uStep * 3.2308).rgb) * 0.070270;
  o = vec4(s, 1.0);
}`,

  // Color grade (grade_green in effect.py, generalized to other tints:
  // color = A*l + Q*l^2 + B), trail, glow (screen), live person on top.
  composite: HEAD + `uniform sampler2D uLive, uBg, uMask, uTrail, uGlow;
uniform float uK, uBright, uGlowS, uGrade, uVignette, uDebug;
uniform vec3 uGA, uGQ, uGB;
void main() {
  vec3 live = texture(uLive, vUV).rgb;
  float m = texture(uMask, vUV).r;
  if (uK <= 1e-4) {
    o = vec4(uDebug > 0.5 ? mix(live, vec3(1.0, 0.0, 1.0), m * 0.45) : live, 1.0);
    return;
  }
  vec3 src = texture(uBg, vUV).rgb;
  float l = clamp((dot(src, vec3(0.299, 0.587, 0.114)) - 0.03) * 1.25, 0.0, 1.0);
  l = l * (1.2 - 0.2 * l);
  vec2 d = (vUV - 0.5) * 2.0;
  l *= clamp(1.0 - uVignette * dot(d, d), 0.45, 1.0) * uBright;
  vec3 graded = uGA * l + uGQ * l * l + uGB;
  vec3 bg = mix(src, graded, uK * uGrade);
  vec4 tr = texture(uTrail, vUV);
  bg = bg * (1.0 - tr.a * uK) + tr.rgb * uK;
  vec3 glow = clamp(texture(uGlow, vUV).rgb * uGlowS * uK, 0.0, 1.0);
  bg += glow * (1.0 - bg);
  vec3 outc = mix(bg, live, m);
  if (uDebug > 0.5) outc = mix(outc, vec3(1.0, 0.0, 1.0), m * 0.45);
  o = vec4(outc, 1.0);
}`,
};

let progs = {};
let quad = null;

function compile(type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s) + "\n" + src);
  return s;
}

function makeProgram(fs) {
  const p = gl.createProgram();
  gl.attachShader(p, compile(gl.VERTEX_SHADER, VS));
  gl.attachShader(p, compile(gl.FRAGMENT_SHADER, fs));
  gl.bindAttribLocation(p, 0, "aPos");
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  const uniforms = {};
  const n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
  for (let i = 0; i < n; i++) {
    const info = gl.getActiveUniform(p, i);
    uniforms[info.name] = { loc: gl.getUniformLocation(p, info.name), type: info.type };
  }
  return { p, uniforms };
}

function initGL() {
  for (const [name, src] of Object.entries(FS)) progs[name] = makeProgram(src);
  quad = gl.createVertexArray();
  gl.bindVertexArray(quad);
  const buf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
}

const FORMATS = () => ({
  r8: [gl.R8, gl.RED, gl.UNSIGNED_BYTE],
  rgba8: [gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE],
  rgba16f: halfFloat ? [gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT] : [gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE],
});

function makeTexture(w, h, kind) {
  const [internal, format, type] = FORMATS()[kind];
  const t = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, t);
  gl.texImage2D(gl.TEXTURE_2D, 0, internal, w, h, 0, format, type, null);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  return t;
}

function makeTarget(w, h, kind) {
  const tex = makeTexture(w, h, kind);
  const fbo = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  return { tex, fbo, w, h };
}

function freeTarget(t) {
  if (!t) return;
  gl.deleteFramebuffer(t.fbo);
  gl.deleteTexture(t.tex);
}

function clearTarget(t) {
  gl.bindFramebuffer(gl.FRAMEBUFFER, t.fbo);
  gl.viewport(0, 0, t.w, t.h);
  gl.clearColor(0, 0, 0, 0);
  gl.clear(gl.COLOR_BUFFER_BIT);
}

// Run a fragment shader into `target` (null = the canvas).
function pass(name, target, uniforms = {}) {
  const prog = progs[name];
  gl.useProgram(prog.p);
  let unit = 0;
  for (const [key, val] of Object.entries(uniforms)) {
    const u = prog.uniforms[key];
    if (!u) continue;
    if (u.type === gl.SAMPLER_2D) {
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_2D, val.tex || val);
      gl.uniform1i(u.loc, unit++);
    } else if (typeof val === "number") gl.uniform1f(u.loc, val);
    else if (val.length === 2) gl.uniform2fv(u.loc, val);
    else if (val.length === 3) gl.uniform3fv(u.loc, val);
  }
  if (target) {
    gl.bindFramebuffer(gl.FRAMEBUFFER, target.fbo);
    gl.viewport(0, 0, target.w, target.h);
  } else {
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, canvas.width, canvas.height);
  }
  gl.bindVertexArray(quad);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
}

// ------------------------------------------------------------ frame state
let W = 0, H = 0;
let T = null; // render targets
let camTex = null, rawMaskTex = null;
let maskBytes = null, maskW = 0, maskH = 0;
let hasMaskPrev = false;

function allocate(w, h) {
  if (T) Object.values(T).forEach((t) => (Array.isArray(t) ? t.forEach(freeTarget) : freeTarget(t)));
  resetWorld(true);
  resetEchoes();
  echoPool.forEach(freeTarget); // pooled textures have the old size
  echoPool = [];
  W = w; H = h;
  canvas.width = w; canvas.height = h;
  const gw = Math.max(1, Math.round(w / 4)), gh = Math.max(1, Math.round(h / 4));
  T = {
    frame: makeTarget(w, h, "rgba8"),
    maskA: makeTarget(w, h, "r8"),
    maskB: makeTarget(w, h, "r8"),
    maskSoft: makeTarget(w, h, "r8"),
    mask: makeTarget(w, h, "r8"),
    trailA: makeTarget(w, h, "rgba16f"),
    trailB: makeTarget(w, h, "rgba16f"),
    world: makeTarget(w, h, "rgba8"),
    glowA: makeTarget(gw, gh, "rgba16f"),
    glowB: makeTarget(gw, gh, "rgba16f"),
  };
  clearTarget(T.trailA); clearTarget(T.trailB);
  clearTarget(T.glowA); clearTarget(T.glowB);
  if (!camTex) camTex = makeTexture(1, 1, "rgba8");
  hasMaskPrev = false;
}

// -------------------------------------------------------------- the trail
const trailState = { prevCentroid: null, prevPhase: 0, driftCarry: 0, empty: true };

function resetTrail() {
  if (T && !trailState.empty) { clearTarget(T.trailA); clearTarget(T.trailB); }
  trailState.prevCentroid = null;
  trailState.driftCarry = 0;
  trailState.empty = true;
  resetEchoes();
}

function swapTrail() { const t = T.trailA; T.trailA = T.trailB; T.trailB = t; }

function stampRibbon(k, dt, phase, centroid) {
  // In-betweens: when the person jumped more than a few pixels since the last
  // frame, lay extra copies of the silhouette along the way, so fast motion
  // still draws one continuous ribbon (the centroid fallback in trail.py).
  let n = 0, d = [0, 0];
  const prev = trailState.prevCentroid;
  if (prev && centroid) {
    d = [centroid[0] - prev[0], centroid[1] - prev[1]];
    const px = Math.hypot(d[0] * W, d[1] * H);
    if (cfg.interpolate && px < 0.25 * W) n = Math.min(cfg.maxInbetweens, Math.max(0, Math.ceil(px / cfg.inbetweenSpacing) - 1));
  }
  // Drift: whole pixels only, the remainder carried over, so the trail stays sharp.
  trailState.driftCarry += cfg.drift * W * dt;
  const shiftPx = Math.trunc(trailState.driftCarry);
  trailState.driftCarry -= shiftPx;

  const decay = Math.pow(0.5, Math.max(dt, 0) / Math.max(cfg.halfLife, 1e-3));
  const total = n + 1;
  const dSub = Math.pow(decay, 1 / total);
  const texel = [1 / W, 1 / H];
  for (let j = 0; j < total; j++) {
    const t = (j + 1) / total; // 1 = the current frame
    const ph = trailState.prevPhase + (phase - trailState.prevPhase) * t;
    pass("trail", T.trailB, {
      uPrev: T.trailA, uFrame: T.frame, uMask: T.mask, uTexel: texel,
      uShift: [j === 0 ? shiftPx / W : 0, 0],
      uStampOff: [(1 - t) * d[0], (1 - t) * d[1]],
      uDecay: j === 0 ? decay : 1, uFade: Math.pow(dSub, total - 1 - j),
      uK: k, uOpacity: cfg.stampOpacity, uBright: cfg.echoBright, uRim: cfg.rim, uTint: cfg.tint,
      uColor: paletteColor(cfg.palette, ph),
    });
    swapTrail();
  }
  trailState.empty = false;
}

// Spaced afterimages: a copy every echoEvery seconds, kept at full strength,
// only the newest echoCount kept; the buffer is rebuilt from them every frame.
let echoes = [];
let echoPool = [];
let sinceEcho = null;

function resetEchoes() {
  echoPool.push(...echoes.map((e) => e.target));
  echoes = [];
  sinceEcho = null;
}

function stampSpaced(k, dt, phase) {
  let due = sinceEcho === null;
  if (due) sinceEcho = 0;
  else {
    sinceEcho += Math.max(dt, 0);
    if (sinceEcho + 1e-6 >= cfg.echoEvery) { sinceEcho = Math.min(sinceEcho - cfg.echoEvery, cfg.echoEvery); due = true; }
  }
  const driftUV = cfg.drift * dt;
  for (const e of echoes) { e.off += driftUV; e.age += Math.max(dt, 0); }
  if (due) {
    const target = echoPool.pop() || makeTarget(W, H, "rgba8");
    pass("stamp", target, {
      uFrame: T.frame, uMask: T.mask, uTexel: [1 / W, 1 / H], uK: k,
      uOpacity: cfg.stampOpacity, uBright: cfg.echoBright, uRim: cfg.rim, uTint: cfg.tint,
      uColor: paletteColor(cfg.palette, phase),
    });
    echoes.push({ target, off: 0, age: 0 });
    while (echoes.length > cfg.echoCount) echoPool.push(echoes.shift().target);
  }
  clearTarget(T.trailA);
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  for (const e of echoes) {
    // Optional: older copies fade out with the same half-life as the ribbon.
    const a = cfg.echoFade ? Math.pow(0.5, e.age / Math.max(cfg.halfLife, 1e-3)) : 1;
    pass("blit", T.trailA, { uTex: e.target, uOff: [e.off, 0], uAlpha: a });
  }
  gl.disable(gl.BLEND);
  trailState.empty = false;
}

// -------------------------------------------------------------- time bend
let worldFrames = []; // { target, t }, oldest first
let worldPool = [];
let lastWorldPush = -1;

function worldSize() {
  const s = Math.min(1, WORLD_MAX_W / W);
  return [Math.max(1, Math.round(W * s)), Math.max(1, Math.round(H * s))];
}

function resetWorld(freeAll = false) {
  worldPool.push(...worldFrames.map((f) => f.target));
  worldFrames = [];
  lastWorldPush = -1;
  if (freeAll) { worldPool.forEach(freeTarget); worldPool = []; }
}

function pushWorld(now) {
  if (lastWorldPush >= 0 && now - lastWorldPush < 1 / WORLD_FPS - 0.004) return;
  lastWorldPush = now;
  const [ww, wh] = worldSize();
  const target = worldPool.pop() || makeTarget(ww, wh, "rgba8");
  pass("worldStore", target, { uFrame: T.frame, uMask: T.mask });
  worldFrames.push({ target, t: now });
}

function renderWorld(tau) {
  // World time never runs backwards: drop frames the world has moved past.
  while (worldFrames.length > 1 && worldFrames[1].t <= tau) worldPool.push(worldFrames.shift().target);
  if (!worldFrames.length) return false;
  const a = worldFrames[0];
  const b = worldFrames[1] || a;
  let f = b === a || b.t <= a.t ? 0 : Math.min(Math.max((tau - a.t) / (b.t - a.t), 0), 1);
  if (cfg.timeInterp === "nearest") f = f < 0.5 ? 0 : 1; // stepped, like stop-motion
  pass("worldRender", T.world, { uA: a.target, uB: b.target, uLive: T.frame, uF: f, uGhost: cfg.ghostFill ? 1 : 0, uTexel: [1 / a.target.w, 1 / a.target.h] });
  return true;
}

// ------------------------------------------------------------ segmentation
let segmenter = null;
let segModel = null;
let lastTs = 0;

async function loadSegmenter(name) {
  const fileset = await FilesetResolver.forVisionTasks(WASM);
  const opts = (delegate) => ({
    baseOptions: { modelAssetPath: MODELS[name].url, delegate },
    runningMode: "VIDEO",
    outputConfidenceMasks: true,
    outputCategoryMask: false,
  });
  let seg;
  try { seg = await ImageSegmenter.createFromOptions(fileset, opts("GPU")); }
  catch (e) { console.warn("GPU delegate failed, using CPU", e); seg = await ImageSegmenter.createFromOptions(fileset, opts("CPU")); }
  if (segmenter) segmenter.close();
  segmenter = seg;
  segModel = name;
  hasMaskPrev = false;
}

// Segment the current video frame into rawMaskTex (GL-oriented, mirrored like
// the frame) and return the person's centroid in uv, or null.
function segment(nowMs) {
  const ts = Math.max(Math.round(nowMs), lastTs + 1);
  lastTs = ts;
  let centroid = null;
  segmenter.segmentForVideo(video, ts, (result) => {
    const masks = result.confidenceMasks;
    if (!masks || !masks.length) return;
    const m = masks[0];
    const w = m.width, h = m.height;
    const data = m.getAsFloat32Array();
    if (!maskBytes || maskW !== w || maskH !== h) {
      maskW = w; maskH = h;
      maskBytes = new Uint8Array(w * h);
      if (rawMaskTex) gl.deleteTexture(rawMaskTex);
      rawMaskTex = makeTexture(w, h, "r8");
    }
    const invert = MODELS[segModel].backgroundFirst;
    const mirror = cfg.mirror;
    let sx = 0, sy = 0, sw = 0;
    for (let y = 0; y < h; y++) {
      const src = y * w;
      const gy = h - 1 - y; // GL rows run bottom-up
      const dst = gy * w;
      for (let x = 0; x < w; x++) {
        let v = data[src + x];
        if (invert) v = 1 - v;
        const gx = mirror ? w - 1 - x : x;
        const b = v <= 0 ? 0 : v >= 1 ? 255 : (v * 255) | 0;
        maskBytes[dst + gx] = b;
        if (b > 128) { sx += gx; sy += gy; sw++; }
      }
    }
    if (sw > 0.002 * w * h) centroid = [(sx / sw + 0.5) / w, (sy / sw + 0.5) / h];
    gl.bindTexture(gl.TEXTURE_2D, rawMaskTex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, w, h, gl.RED, gl.UNSIGNED_BYTE, maskBytes);
  });
  return centroid;
}

// ------------------------------------------------------------- main loop
const toggle = new SmoothToggle(cfg.transition);
const clock = new WorldClock();
let overheated = false;
let phase = 0;
let lastFrameT = null;
let lastVideoTime = -1;
let fpsEMA = 0;
let busy = false;
let snapshotWanted = false;

function processFrame() {
  if (!segmenter || busy) return;
  const vw = video.videoWidth, vh = video.videoHeight;
  if (!vw || !vh) return;
  if (vw !== W || vh !== H) allocate(vw, vh);

  const nowMs = performance.now();
  const now = nowMs / 1000;
  const dt = lastFrameT === null ? 1 / 30 : Math.min(now - lastFrameT, 0.1);
  lastFrameT = now;
  if (dt > 0) fpsEMA = fpsEMA ? fpsEMA * 0.9 + (1 / dt) * 0.1 : 1 / dt;

  const centroid = segment(nowMs);
  if (!rawMaskTex) return;

  gl.bindTexture(gl.TEXTURE_2D, camTex);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, video);
  pass("frame", T.frame, { uCam: camTex, uMirror: cfg.mirror ? 1 : 0 });

  // Mask: temporal blend (ping-pong), soften, dilate.
  pass("maskTemporal", T.maskB, { uRaw: rawMaskTex, uPrev: T.maskA, uHasPrev: hasMaskPrev ? 1 : 0, uBase: 1 - cfg.stability });
  [T.maskA, T.maskB] = [T.maskB, T.maskA];
  hasMaskPrev = true;
  const texel = [1 / W, 1 / H];
  pass("maskSoft", T.maskSoft, { uTex: T.maskA, uTexel: texel, uLo: 0.2 + cfg.maskEdge, uHi: 0.7 + cfg.maskEdge });
  pass("maskDilate", T.mask, { uTex: T.maskSoft, uTexel: texel, uR: cfg.maskDilate });

  // Toggle, world clock and overheat.
  toggle.duration = Math.max(cfg.transition, 0.01);
  const k = toggle.update(dt);
  const engaged = !toggle.idle;
  const bend = cfg.timeBend;
  if (bend || clock.lag > 0) {
    clock.update(dt, k, toggle.active, bend ? cfg.timeScale : 1, cfg.maxLag);
    if (toggle.active && clock.lag >= cfg.maxLag - 1e-6) { toggle.set(false); overheated = true; }
  }
  if (overheated && clock.lag <= 0) overheated = false;

  // Trail.
  if (engaged) {
    phase += dt * cfg.hueSpeed;
    if (cfg.style === "spaced") stampSpaced(k, dt, phase);
    else stampRibbon(k, dt, phase, centroid);
    trailState.prevCentroid = centroid;
    trailState.prevPhase = phase;
  } else {
    resetTrail();
  }

  // Time bend: the background comes from the past.
  let bg = T.frame;
  if (engaged || clock.lag > 0) {
    if (bend || clock.lag > 0) {
      pushWorld(now);
      if (clock.lag > 1e-3 && renderWorld(now - clock.lag)) bg = T.world;
    }
  } else if (worldFrames.length) {
    resetWorld(true);
  }

  // Glow.
  const glowOn = engaged && cfg.glow > 0;
  if (glowOn) {
    const g = T.glowA;
    pass("glowDown", T.glowA, { uTrail: T.trailA, uMask: T.mask, uTexel: texel });
    const sigma = Math.max(1.5, g.w / 90);
    pass("blur", T.glowB, { uTex: T.glowA, uStep: [sigma / g.w, 0] });
    pass("blur", T.glowA, { uTex: T.glowB, uStep: [0, sigma / g.h] });
  }

  pass("composite", null, {
    uLive: T.frame, uBg: bg, uMask: T.mask, uTrail: T.trailA, uGlow: T.glowA,
    uK: k, uBright: cfg.bgBright, uGlowS: glowOn ? cfg.glow : 0,
    uGrade: cfg.green, uVignette: cfg.vignette, uDebug: cfg.showMask ? 1 : 0,
    uGA: (GRADES[cfg.grade] || GRADES.green).A, uGQ: (GRADES[cfg.grade] || GRADES.green).Q, uGB: (GRADES[cfg.grade] || GRADES.green).B,
  });

  if (snapshotWanted) {
    snapshotWanted = false;
    canvas.toBlob((b) => b && download(b, `sandevistan-${stamp()}.png`), "image/png");
  }
  updateHUD(k);
}

function updateHUD(k) {
  ui.fps.textContent = `${fpsEMA.toFixed(0)} fps · ${W}×${H}${halfFloat ? "" : " · 8-bit trail"}`;
  const active = toggle.active;
  ui.state.textContent = overheated ? "OVERHEATED" : active ? "ENGAGED" : k > 0 ? "RELEASING" : "STANDBY";
  ui.state.className = "state" + (overheated ? " hot" : active ? " on" : "");
  ui.heat.style.width = `${Math.min(1, clock.lag / cfg.maxLag) * 100}%`;
  ui.heatWrap.style.visibility = cfg.timeBend ? "visible" : "hidden";
  ui.speed.textContent = cfg.timeBend ? `WORLD ${speedName(cfg.timeScale)}${clock.lag > 0 ? ` · ${clock.lag.toFixed(1)}s behind` : ""}` : "TIME BEND OFF";
  ui.engage.classList.toggle("on", active);
  ui.engage.disabled = overheated;
  ui.engage.firstChild.textContent = overheated ? "COOLING " : active ? "RELEASE " : "ENGAGE ";
}

function speedName(s) { return s === 0 ? "FROZEN" : s === 0.25 ? "¼×" : s === 0.1 ? "⅒×" : `${s.toFixed(2)}×`; }

// Process each new camera frame once. The <video> is hidden, so rely on
// currentTime changing rather than requestVideoFrameCallback; if a browser
// doesn't advance it for a live stream, fall back to ~30 fps.
let lastProcessed = 0;
function loop() {
  const tick = () => {
    const now = performance.now();
    if (video.currentTime !== lastVideoTime || now - lastProcessed > 33) {
      lastVideoTime = video.currentTime;
      lastProcessed = now;
      safeProcess();
    }
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

let reported = false;
function safeProcess() {
  try { processFrame(); }
  catch (e) {
    if (!reported) { reported = true; console.error(e); fail("Something went wrong while rendering: " + e.message); }
  }
}

// ----------------------------------------------------------------- camera
const RESOLUTIONS = { 360: [640, 360], 540: [960, 540], 720: [1280, 720] };
let stream = null;
let deviceId = "";

// ?src=clip.mp4 plays a (same-origin) video file instead of the camera, for testing.
const testSrc = new URLSearchParams(location.search).get("src");

async function startCamera() {
  if (testSrc) {
    cfg.mirror = false;
    video.src = testSrc;
    video.loop = true;
    await video.play();
    return;
  }
  if (stream) stream.getTracks().forEach((t) => t.stop());
  const [w, h] = RESOLUTIONS[cfg.resolution] || RESOLUTIONS[540];
  const video_ = { width: { ideal: w }, height: { ideal: h }, frameRate: { ideal: 30 } };
  if (deviceId) video_.deviceId = { exact: deviceId };
  else video_.facingMode = "user";
  stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: video_ });
  video.srcObject = stream;
  await video.play();
  await listCameras();
}

async function listCameras() {
  const sel = $("camSelect");
  const cams = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
  const current = stream?.getVideoTracks()[0]?.getSettings().deviceId || deviceId;
  sel.replaceChildren(...cams.map((c, i) => {
    const o = document.createElement("option");
    o.value = c.deviceId;
    o.textContent = c.label || `Camera ${i + 1}`;
    o.selected = c.deviceId === current;
    return o;
  }));
  sel.closest("label").hidden = cams.length < 2;
}

async function restartCamera() {
  if (testSrc || !stream) return;
  busy = true;
  try { await startCamera(); hasMaskPrev = false; if (T) { resetTrail(); resetWorld(); } }
  catch (e) { console.error(e); }
  finally { busy = false; }
}

async function start() {
  ui.start.disabled = true;
  ui.error.hidden = true;
  try {
    if (!testSrc && !navigator.mediaDevices?.getUserMedia) throw new Error("This browser can't access a camera here (it needs HTTPS).");
    ui.start.textContent = "Starting camera…";
    await startCamera();
    ui.start.textContent = "Loading model…";
    initGL();
    await loadSegmenter(cfg.model);
    ui.intro.hidden = true;
    ui.hud.hidden = !cfg.showHud;
    ui.engage.hidden = false;
    refreshPanel();
    loop();
  } catch (e) {
    console.error(e);
    const msg = e.name === "NotAllowedError" ? "Camera access was blocked. Allow it in the address bar and try again."
      : e.name === "NotFoundError" ? "No camera was found." : e.message || String(e);
    fail(msg);
    ui.start.disabled = false;
    ui.start.textContent = "Try again";
  }
}

function fail(msg) {
  ui.intro.hidden = false;
  ui.error.hidden = false;
  ui.error.textContent = msg;
}

// --------------------------------------------------------------- settings panel
const sec = (d) => (v) => `${v.toFixed(d)} s`;
const num = (d) => (v) => v.toFixed(d);
const signed = (v) => (v > 0 ? "+" : "") + v.toFixed(2);
const bendOn = (c) => c.timeBend;
const ribbon = (c) => c.style === "ribbon";
const spaced = (c) => c.style === "spaced";
const freshMask = () => { hasMaskPrev = false; if (T) { resetTrail(); resetWorld(); } };

const SCHEMA = [
  { title: "Effect", open: true, items: [
    { key: "palette", label: "Afterimage palette", type: "select", options: [
      ["edgerunners", "Edgerunners"], ["rainbow", "Rainbow"], ["cyber", "Cyber"],
      ["synthwave", "Synthwave"], ["fire", "Fire"], ["ice", "Ice"]] },
    { key: "hueSpeed", label: "Color cycle speed", type: "range", min: 0, max: 3, step: 0.05, fmt: (v) => `${v.toFixed(2)} /s` },
    { key: "transition", label: "Fade in / out", type: "range", min: 0, max: 1.5, step: 0.05, fmt: sec(2) },
  ] },
  { title: "Time bend", open: true, hint: "<kbd>T</kbd> cycles the speed. Hold the effect too long and it overheats.", items: [
    { key: "timeBend", label: "Slow the world", type: "toggle" },
    { key: "timeScale", label: "World speed", type: "seg", options: [[0.25, "¼×"], [0.1, "⅒×"], [0, "Freeze"]], showIf: bendOn },
    { key: "timeScale", label: "Custom speed", type: "range", min: 0, max: 1, step: 0.05, fmt: (v) => `${v.toFixed(2)}×`, showIf: bendOn },
    { key: "maxLag", label: "Max lag (overheat)", type: "range", min: 1, max: 6, step: 0.5, fmt: sec(1), showIf: bendOn },
    { key: "timeInterp", label: "Between real frames", type: "seg", options: [["blend", "Blend"], ["nearest", "Step"]], showIf: bendOn },
    { key: "ghostFill", label: "Erase your own ghost", type: "toggle", showIf: bendOn },
  ] },
  { title: "Trail", open: true, hint: "<kbd>S</kbd> style &middot; <kbd>C</kbd> clear trail", items: [
    { key: "style", label: "Style", type: "seg", options: [["ribbon", "Ribbon"], ["spaced", "Anime"]], onChange: () => T && resetTrail() },
    { key: "halfLife", label: "Length (half-life)", type: "range", min: 0.05, max: 1.5, step: 0.05, fmt: sec(2),
      showIf: (c) => ribbon(c) || c.echoFade },
    { key: "interpolate", label: "Fill gaps on fast moves", type: "toggle", showIf: ribbon },
    { key: "echoCount", label: "Copies", type: "range", min: 2, max: 24, step: 1, fmt: (v) => String(v), showIf: spaced },
    { key: "echoEvery", label: "Spacing", type: "range", min: 0.02, max: 0.3, step: 0.01, fmt: sec(2), showIf: spaced },
    { key: "echoFade", label: "Older copies fade out", type: "toggle", showIf: spaced },
    { key: "drift", label: "Drift", type: "range", min: -0.6, max: 0.6, step: 0.05,
      fmt: (v) => (v === 0 ? "0" : `${v > 0 ? "→" : "←"} ${Math.abs(v).toFixed(2)}`) },
    { key: "stampOpacity", label: "Opacity", type: "range", min: 0.1, max: 1, step: 0.05, fmt: num(2) },
    { key: "echoBright", label: "Brightness", type: "range", min: 0.2, max: 1.4, step: 0.05, fmt: num(2) },
    { key: "tint", label: "Tint (0 = gray)", type: "range", min: 0, max: 1, step: 0.05, fmt: num(2) },
    { key: "rim", label: "Outline", type: "range", min: 0, max: 1, step: 0.05, fmt: num(2) },
    { key: "glow", label: "Glow", type: "range", min: 0, max: 1.5, step: 0.05, fmt: num(2) },
  ] },
  { title: "World", items: [
    { key: "grade", label: "Color grade", type: "select", options: [
      ["green", "Green (Edgerunners)"], ["cyan", "Cyan"], ["red", "Red"], ["violet", "Violet"], ["amber", "Amber"], ["mono", "Monochrome"]] },
    { key: "green", label: "Grade amount", type: "range", min: 0, max: 1, step: 0.05, fmt: num(2) },
    { key: "bgBright", label: "Brightness", type: "range", min: 0.2, max: 1.2, step: 0.05, fmt: num(2) },
    { key: "vignette", label: "Vignette", type: "range", min: 0, max: 0.6, step: 0.02, fmt: num(2) },
  ] },
  { title: "Mask", hint: "How you're cut out from the background.", items: [
    { key: "stability", label: "Stability (less flicker)", type: "range", min: 0, max: 0.9, step: 0.05, fmt: num(2) },
    { key: "maskEdge", label: "Edge threshold", type: "range", min: -0.15, max: 0.25, step: 0.01, fmt: signed },
    { key: "maskDilate", label: "Grow edge", type: "range", min: 0, max: 6, step: 0.5, fmt: (v) => `${v.toFixed(1)} px` },
    { key: "showMask", label: "Show mask overlay", type: "toggle" },
  ] },
  { title: "Camera", items: [
    { key: "model", label: "Segmentation", type: "select", options: [["quality", "Quality (multiclass)"], ["fast", "Fast (selfie)"]], onChange: changeModel },
    { key: "resolution", label: "Resolution", type: "seg", options: [["360", "360p"], ["540", "540p"], ["720", "720p"]], onChange: restartCamera },
    { key: "mirror", label: "Mirror", type: "toggle", onChange: freshMask },
    { key: "showHud", label: "Show HUD", type: "toggle", onChange: () => { if (ui.intro.hidden) ui.hud.hidden = !cfg.showHud; } },
  ] },
];

// Looks you can jump to. Camera settings are never touched by a preset.
const CAMERA_KEYS = ["model", "resolution", "mirror", "showHud"];
const PRESETS = {
  "Edgerunners": {},
  "Anime": { style: "spaced", echoCount: 10, echoEvery: 0.08, rim: 0.6, glow: 0.2 },
  "Bullet time": { timeScale: 0.1, maxLag: 5, halfLife: 0.6 },
  "Frozen world": { timeScale: 0, maxLag: 4, halfLife: 0.8 },
  "Moving train": { drift: 0.35, halfLife: 0.9, timeBend: false },
  "Overdrive": { glow: 0.9, echoBright: 1.1, rim: 0.7, hueSpeed: 2.2, bgBright: 0.55, vignette: 0.45, palette: "synthwave" },
  "Ghost": { tint: 0.15, stampOpacity: 0.5, glow: 0, rim: 0.15, grade: "mono", green: 0.8 },
};

const controls = []; // { item, row, set(v) }

function setSetting(key, value, item) {
  cfg[key] = value;
  saveSettings();
  item?.onChange?.(value);
  refreshPanel();
}

function buildPanel() {
  const root = $("controls");
  // Presets
  const pre = document.createElement("section");
  pre.innerHTML = `<h2>Presets</h2><div class="chips" id="presetChips"></div>`;
  const chips = pre.querySelector("#presetChips");
  for (const name of Object.keys(PRESETS)) {
    const b = document.createElement("button");
    b.textContent = name;
    b.addEventListener("click", () => applyPreset(name));
    chips.append(b);
  }
  const reset = document.createElement("button");
  reset.className = "reset";
  reset.textContent = "Reset all";
  reset.title = "Back to the default look";
  reset.addEventListener("click", () => applyPreset("Edgerunners"));
  chips.append(reset);
  root.append(pre);

  for (const group of SCHEMA) {
    const d = document.createElement("details");
    d.open = !!group.open;
    d.innerHTML = `<summary><h2>${group.title}</h2></summary>`;
    for (const item of group.items) {
      const c = makeControl(item);
      controls.push(c);
      d.append(c.row);
    }
    if (group.hint) {
      const p = document.createElement("p");
      p.className = "hint";
      p.innerHTML = group.hint;
      d.append(p);
    }
    root.append(d);
  }
  refreshPanel();
}

function makeControl(item) {
  const row = document.createElement("div");
  row.className = "ctl";
  let set;
  if (item.type === "range") {
    row.innerHTML = `<label class="range"><span>${item.label}</span> <output></output>
      <input type="range" min="${item.min}" max="${item.max}" step="${item.step}"></label>`;
    const input = row.querySelector("input"), out = row.querySelector("output");
    input.addEventListener("input", () => setSetting(item.key, Number(input.value), item));
    set = (v) => { input.value = v; out.textContent = item.fmt(Number(v)); };
  } else if (item.type === "toggle") {
    row.innerHTML = `<label class="switch"><input type="checkbox"><span>${item.label}</span></label>`;
    const input = row.querySelector("input");
    input.addEventListener("change", () => setSetting(item.key, input.checked, item));
    set = (v) => { input.checked = !!v; };
  } else if (item.type === "seg") {
    row.innerHTML = `<div class="ctl-label">${item.label}</div><div class="seg" role="radiogroup" aria-label="${item.label}"></div>`;
    const seg = row.querySelector(".seg");
    const buttons = item.options.map(([val, text]) => {
      const b = document.createElement("button");
      b.textContent = text;
      b.addEventListener("click", () => setSetting(item.key, val, item));
      seg.append(b);
      return [val, b];
    });
    set = (v) => buttons.forEach(([val, b]) => b.classList.toggle("on", val === v));
  } else if (item.type === "select") {
    row.innerHTML = `<label class="select">${item.label}<select></select></label>`;
    const sel = row.querySelector("select");
    for (const [val, text] of item.options) sel.add(new Option(text, val));
    sel.addEventListener("change", () => setSetting(item.key, sel.value, item));
    set = (v) => { sel.value = v; };
  }
  return { item, row, set };
}

function refreshPanel() {
  for (const { item, row, set } of controls) {
    set(cfg[item.key]);
    row.hidden = item.showIf ? !item.showIf(cfg) : false;
  }
}

function applyPreset(name) {
  for (const k of Object.keys(DEFAULTS)) if (!CAMERA_KEYS.includes(k)) cfg[k] = DEFAULTS[k];
  Object.assign(cfg, PRESETS[name]);
  saveSettings();
  if (T) resetTrail();
  refreshPanel();
}

async function changeModel(name) {
  const sel = controls.find((c) => c.item.key === "model").row.querySelector("select");
  sel.disabled = true;
  if (!segmenter) { sel.disabled = false; return; } // not started yet: start() loads cfg.model
  busy = true;
  try { await loadSegmenter(name); }
  catch (err) { console.error(err); cfg.model = segModel; saveSettings(); refreshPanel(); }
  finally { busy = false; sel.disabled = false; }
}

// --------------------------------------------------------------- actions
function engageToggle() {
  if (overheated) return;
  toggle.toggle();
}

function cycleSpeed() {
  // Like the T key in live.py: 1/4 -> 1/10 -> frozen -> time bend off -> 1/4.
  const speeds = [0.25, 0.1, 0];
  if (!cfg.timeBend) { cfg.timeBend = true; cfg.timeScale = speeds[0]; }
  else {
    const i = speeds.indexOf(cfg.timeScale);
    if (i === speeds.length - 1) cfg.timeBend = false;
    else cfg.timeScale = speeds[i + 1]; // a custom speed goes to 1/10
  }
  saveSettings();
  refreshPanel();
}

// Recording the canvas.
let recorder = null, chunks = [];
function toggleRecord() {
  if (recorder) { recorder.stop(); return; }
  if (!window.MediaRecorder || !canvas.captureStream) { alert("Recording isn't supported in this browser."); return; }
  const types = ["video/mp4;codecs=avc1", "video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm"];
  const mimeType = types.find((t) => MediaRecorder.isTypeSupported(t)) || "";
  recorder = new MediaRecorder(canvas.captureStream(30), mimeType ? { mimeType, videoBitsPerSecond: 8e6 } : undefined);
  chunks = [];
  recorder.ondataavailable = (e) => e.data.size && chunks.push(e.data);
  recorder.onstop = () => {
    const type = recorder.mimeType || "video/webm";
    download(new Blob(chunks, { type }), `sandevistan-${stamp()}.${type.includes("mp4") ? "mp4" : "webm"}`);
    recorder = null;
    ui.rec.classList.remove("active");
    ui.rec.textContent = "● Record";
    ui.recBadge.hidden = true;
  };
  recorder.start(250);
  ui.rec.classList.add("active");
  ui.rec.textContent = "■ Stop";
  ui.recBadge.hidden = false;
}

function toggleFullscreen() {
  const stage = $("stage");
  if (document.fullscreenElement) document.exitFullscreen();
  else stage.requestFullscreen?.().catch(() => {});
}

function download(blob, name) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 4000);
}
function stamp() { return new Date().toISOString().replace(/[-:]/g, "").replace("T", "-").slice(0, 15); }

// --------------------------------------------------------------- wiring
buildPanel();
ui.start.addEventListener("click", start);
ui.engage.addEventListener("click", engageToggle);
ui.rec.addEventListener("click", toggleRecord);
ui.shot.addEventListener("click", () => { snapshotWanted = true; });
$("fullscreen").addEventListener("click", toggleFullscreen);
$("camSelect").addEventListener("change", (e) => { deviceId = e.target.value; restartCamera(); });

window.addEventListener("keydown", (e) => {
  if (e.target.closest?.("input[type=range], select, textarea") || e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.target.closest?.("button, summary") && e.key === " ") e.preventDefault(); // Space engages, it doesn't click the focused button
  if (ui.intro.hidden === false) return;
  const key = e.key.toLowerCase();
  if (key === " ") { e.preventDefault(); engageToggle(); }
  else if (key === "t") cycleSpeed();
  else if (key === "s") setSetting("style", cfg.style === "ribbon" ? "spaced" : "ribbon", { onChange: () => T && resetTrail() });
  else if (key === "c") { if (T) resetTrail(); }
  else if (key === "m") setSetting("mirror", !cfg.mirror, { onChange: freshMask });
  else if (key === "h") setSetting("showHud", !cfg.showHud, { onChange: () => { ui.hud.hidden = !cfg.showHud; } });
  else if (key === "f") toggleFullscreen();
  else if (key === "r") toggleRecord();
});

