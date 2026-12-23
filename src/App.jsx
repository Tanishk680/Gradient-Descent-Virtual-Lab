import { useEffect, useMemo, useRef, useState } from "react";
import { DATASETS, DATASET_MAP } from "./data/datasets.js";
import { LOSSES, diagnoseRun, fitMetrics, makeDatasetObjective, simulate } from "./lib/optimize.js";

const FNS = {
  bowl: {
    short: "Smooth bowl",
    formula: "f = x² + y²",
    blurb: "One low point. Any downhill step helps.",
    f: (x, y) => x * x + y * y,
    g: (x, y) => [2 * x, 2 * y],
    opt: [0, 0],
  },
  narrow: {
    short: "Narrow valley",
    formula: "f = x² + 10y²",
    blurb: "Steep across, shallow along. Plain descent zig-zags.",
    f: (x, y) => x * x + 10 * y * y,
    g: (x, y) => [2 * x, 20 * y],
    opt: [0, 0],
  },
  rosen: {
    short: "Curved valley",
    formula: "f = (1 − x)² + 5(y − x²)²",
    blurb: "A bent valley that pulls the path around.",
    f: (x, y) => (1 - x) ** 2 + 5 * (y - x * x) ** 2,
    g: (x, y) => [-2 * (1 - x) - 20 * x * (y - x * x), 10 * (y - x * x)],
    opt: [1, 1],
  },
  bumpy: {
    short: "Bumpy hill",
    formula: "f = 0.25(x² + y²) + 0.6 sin(3x) sin(3y)",
    blurb: "Several dips. Your start point picks the ending.",
    f: (x, y) => 0.25 * (x * x + y * y) + 0.6 * Math.sin(3 * x) * Math.sin(3 * y),
    g: (x, y) => [0.5 * x + 1.8 * Math.cos(3 * x) * Math.sin(3 * y), 0.5 * y + 1.8 * Math.sin(3 * x) * Math.cos(3 * y)],
    opt: null,
  },
};

const OPTS = {
  gd: { name: "Gradient Descent", blurb: "The plain rule: step against the gradient." },
  mom: { name: "Momentum", blurb: "Keeps some speed from the last step." },
  adam: { name: "Adam", blurb: "Gives each direction its own step size." },
};

const LAB_PRESETS = {
  bowl: { mode: "synthetic", fn: "bowl", opt: "gd", lr: 0.1, steps: 100 },
  slow: { mode: "synthetic", fn: "narrow", opt: "gd", lr: 0.01, steps: 100 },
  safe: { mode: "synthetic", fn: "narrow", opt: "gd", lr: 0.09, steps: 100 },
  reckless: { mode: "synthetic", fn: "narrow", opt: "gd", lr: 0.2, steps: 100 },
  momentum: { mode: "synthetic", fn: "narrow", opt: "mom", lr: 0.015, steps: 150 },
  adam: { mode: "synthetic", fn: "narrow", opt: "adam", lr: 0.1, steps: 100 },
};

const C = {
  paper: "#FFFDF8",
  ink: "#162923",
  muted: "#68776F",
  line: "#DED6C6",
  grid: "#ECE5D8",
  teal: "#0D6B5A",
  coral: "#F06D3D",
  amber: "#F1C75B",
};

function niceTicks(min, max, count = 5) {
  const span = max - min;
  if (!isFinite(span) || span <= 0) return [min];
  const raw = span / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const norm = raw / mag;
  const step = (norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 5 ? 5 : 10) * mag;
  const start = Math.ceil(min / step) * step;
  const ticks = [];
  for (let v = start; v <= max + step * 1e-9; v += step) ticks.push(v);
  return ticks;
}

function fmtTick(v) {
  const a = Math.abs(v);
  if (!isFinite(v)) return "—";
  if (v === 0) return "0";
  if (a >= 1000) return Math.round(v).toLocaleString();
  if (a >= 100) return v.toFixed(0);
  if (a >= 10) return v.toFixed(1);
  if (a >= 1) return v.toFixed(2);
  if (a >= 0.01) return v.toFixed(3);
  return v.toExponential(1);
}

function fmtValue(v) {
  if (!isFinite(v)) return "—";
  const a = Math.abs(v);
  if (a >= 1000 || (a > 0 && a < 0.01)) return v.toExponential(2);
  return Number(v.toFixed(3)).toString();
}

function nextSettingText(next) {
  if (!next) return "";
  if (next.opt) {
    return `Switch to ${OPTS[next.opt].name} and set learning rate η = ${next.lr}, then press Run simulation.`;
  }
  if (next.steps !== undefined) {
    return `Set the number of steps to ${next.steps}, then press Run simulation.`;
  }
  return `Set learning rate η = ${next.lr}, then press Run simulation.`;
}

function ReplayPair({ firstLabel, secondLabel, first, second }) {
  return (
    <span className="replay-pair">
      <span><span className="rv-var">{firstLabel}</span> = {fmtValue(first)}</span>
      <span><span className="rv-var">{secondLabel}</span> = {fmtValue(second)}</span>
    </span>
  );
}

function prepareCanvas(cv, width, height) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(1, Math.round(width));
  const h = Math.max(1, Math.round(height));
  cv.width = Math.round(w * dpr);
  cv.height = Math.round(h * dpr);
  const c = cv.getContext("2d");
  c.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { c, W: w, H: h };
}

function clampNumber(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

function roundedRectPath(c, x, y, w, h, r) {
  const rr = Math.min(r, w / 2, h / 2);
  c.beginPath();
  c.moveTo(x + rr, y);
  c.arcTo(x + w, y, x + w, y + h, rr);
  c.arcTo(x + w, y + h, x, y + h, rr);
  c.arcTo(x, y + h, x, y, rr);
  c.arcTo(x, y, x + w, y, rr);
  c.closePath();
}

function insideLength(x, y, ux, uy, W, pad) {
  let t = Infinity;
  if (ux > 1e-6) t = Math.min(t, (W - pad - x) / ux);
  else if (ux < -1e-6) t = Math.min(t, (pad - x) / ux);
  if (uy > 1e-6) t = Math.min(t, (W - pad - y) / uy);
  else if (uy < -1e-6) t = Math.min(t, (pad - y) / uy);
  return t;
}

function drawVectorArrow(c, x, y, ux, uy, desired, color, W) {
  if (!isFinite(x) || !isFinite(y) || x < 0 || x > W || y < 0 || y > W) return null;
  const pad = Math.max(10, W * 0.018);
  const maxT = insideLength(x, y, ux, uy, W, pad);
  const len = Math.min(desired, maxT - 1);
  if (!isFinite(len) || len < 9) return null;

  const x1 = x + ux * len, y1 = y + uy * len;
  const head = Math.max(7, Math.min(11, len * 0.38));
  const half = head * 0.5;
  const sx = x1 - ux * head, sy = y1 - uy * head;
  const wingX = -uy, wingY = ux;

  c.lineCap = "round";
  c.lineJoin = "round";

  c.strokeStyle = "#FFFDF8";
  c.lineWidth = 7;
  c.beginPath(); c.moveTo(x, y); c.lineTo(sx, sy); c.stroke();

  c.fillStyle = "#FFFDF8";
  c.strokeStyle = "#FFFDF8";
  c.lineWidth = 5;
  c.beginPath();
  c.moveTo(x1, y1);
  c.lineTo(sx + wingX * half, sy + wingY * half);
  c.lineTo(sx - wingX * half, sy - wingY * half);
  c.closePath();
  c.stroke(); c.fill();

  c.strokeStyle = color;
  c.lineWidth = 3.2;
  c.beginPath(); c.moveTo(x, y); c.lineTo(sx, sy); c.stroke();

  c.fillStyle = color;
  c.beginPath();
  c.moveTo(x1, y1);
  c.lineTo(sx + wingX * half, sy + wingY * half);
  c.lineTo(sx - wingX * half, sy - wingY * half);
  c.closePath();
  c.fill();

  return { x0: x, y0: y, x1, y1, ux, uy, len };
}

function rectsOverlap(a, b, pad = 4) {
  return a.x < b.x + b.w + pad && a.x + a.w + pad > b.x && a.y < b.y + b.h + pad && a.y + a.h + pad > b.y;
}

function pointInRect(px, py, rect, pad = 0) {
  return px >= rect.x - pad && px <= rect.x + rect.w + pad && py >= rect.y - pad && py <= rect.y + rect.h + pad;
}

function drawMapLabel(c, text, color, tip, W, placed) {
  const narrow = W < 470;
  const fontSize = narrow ? 10 : 11;
  c.font = `800 ${fontSize}px "Plus Jakarta Sans", sans-serif`;
  const padX = narrow ? 7 : 8;
  const h = fontSize + 11;
  const w = Math.ceil(c.measureText(text).width + padX * 2);
  const pad = Math.max(8, W * 0.012);
  const minX = Math.min(pad + w / 2, W / 2), maxX = Math.max(W - pad - w / 2, W / 2);
  const minY = Math.min(pad + h / 2, W / 2), maxY = Math.max(W - pad - h / 2, W / 2);

  const tipClear = 10 + Math.abs(tip.ux) * (w / 2) + Math.abs(tip.uy) * (h / 2);
  const perpX = -tip.uy, perpY = tip.ux;
  const sideClear = 9 + Math.abs(perpX) * (w / 2) + Math.abs(perpY) * (h / 2);
  const midX = tip.x0 + tip.ux * tip.len * 0.65;
  const midY = tip.y0 + tip.uy * tip.len * 0.65;
  const candidates = [
    { cx: tip.x1 + tip.ux * tipClear, cy: tip.y1 + tip.uy * tipClear, bias: 0 },
    { cx: midX + perpX * sideClear, cy: midY + perpY * sideClear, bias: 12 },
    { cx: midX - perpX * sideClear, cy: midY - perpY * sideClear, bias: 12 },
  ];

  let best = null;
  candidates.forEach((candidate) => {
    const cx = clampNumber(candidate.cx, minX, maxX);
    const cy = clampNumber(candidate.cy, minY, maxY);
    const rect = { x: cx - w / 2, y: cy - h / 2, w, h };
    let score = candidate.bias + Math.hypot(cx - candidate.cx, cy - candidate.cy) * 2;
    if (placed.some((box) => rectsOverlap(rect, box))) score += 1200;
    if (pointInRect(tip.x1, tip.y1, rect, 6)) score += 1500;
    let hitsShaft = false;
    for (let t = 0.15; t < 1; t += 0.2) {
      const px = tip.x0 + tip.ux * tip.len * t;
      const py = tip.y0 + tip.uy * tip.len * t;
      if (pointInRect(px, py, rect, 3)) { hitsShaft = true; break; }
    }
    if (hitsShaft) score += 900;
    if (!best || score < best.score) best = { rect, score };
  });

  const rect = best.rect;
  placed.push(rect);

  roundedRectPath(c, rect.x, rect.y, rect.w, rect.h, 7);
  c.fillStyle = "rgba(255,253,248,0.94)";
  c.fill();
  c.strokeStyle = color;
  c.lineWidth = 1.2;
  c.stroke();

  c.fillStyle = color;
  c.textAlign = "center";
  c.textBaseline = "middle";
  c.fillText(text, rect.x + rect.w / 2, rect.y + rect.h / 2 + 0.5);
}

const TASK_GROUPS = [
  { id: "Synthetic surfaces", label: "Synthetic hills", hint: "Learn the moves on surfaces you can see completely." },
  { id: "Real datasets", label: "Real data", hint: "Apply the same rule to a line of best fit." },
];

const TASKS = [
  {
    g: "Synthetic surfaces",
    title: "Reach the bottom",
    t: "On the simple bowl with gradient descent, run until the gradient is almost zero.",
    ok: (r) => r.mode === "synthetic" && r.fn === "bowl" && r.opt === "gd" && r.converged !== null,
  },
  {
    g: "Synthetic surfaces",
    title: "Break the valley",
    t: "On the narrow valley with plain gradient descent, find a learning rate that makes the loss blow up.",
    ok: (r) => r.mode === "synthetic" && r.fn === "narrow" && r.opt === "gd" && r.diverged,
  },
  {
    g: "Synthetic surfaces",
    title: "Fix the valley",
    t: "On the narrow valley, use Momentum or Adam to converge where plain gradient descent failed.",
    ok: (r) => r.mode === "synthetic" && r.fn === "narrow" && r.opt !== "gd" && r.converged !== null,
  },
  {
    g: "Synthetic surfaces",
    title: "Get trapped",
    t: "On the bumpy surface with gradient descent, run from two different start points. Do they end at different losses?",
    ok: (_, h) => {
      const b = h.filter((r) => r.mode === "synthetic" && r.fn === "bumpy" && r.opt === "gd" && !r.diverged);
      return b.some((p) => b.some((q) => Math.abs(p.finalLoss - q.finalLoss) > 0.1));
    },
  },
  {
    g: "Real datasets",
    title: "Fit real data",
    t: "Pick any real dataset and use gradient descent until it converges.",
    ok: (r) => r.mode === "dataset" && r.opt === "gd" && r.converged !== null,
  },
  {
    g: "Real datasets",
    title: "Compare optimizers",
    t: "On the same real dataset and loss, converge with two different optimizers.",
    ok: (_, h) => {
      const runs = h.filter((r) => r.mode === "dataset" && r.converged !== null);
      return runs.some((a) => runs.some((b) => a.datasetId === b.datasetId && a.lossId === b.lossId && a.opt !== b.opt));
    },
  },
  {
    g: "Real datasets",
    title: "Compare datasets",
    t: "Fit two different datasets with gradient descent and the same loss. Find final standardized slopes that differ by more than 0.2.",
    ok: (_, h) => {
      const runs = h.filter((r) => r.mode === "dataset" && r.opt === "gd" && r.converged !== null);
      return runs.some((a) => runs.some((b) => a.datasetId !== b.datasetId && a.lossId === b.lossId && Math.abs(a.finalW - b.finalW) > 0.2));
    },
  },
  {
    g: "Real datasets",
    title: "Compare losses",
    t: "On the same real dataset, converge with MSE and with a robust loss (Huber or MAE), then compare the fitted slopes.",
    ok: (_, h) => {
      const runs = h.filter((r) => r.mode === "dataset" && r.converged !== null);
      const mse = runs.filter((r) => r.lossId === "mse");
      const robust = runs.filter((r) => r.lossId === "huber" || r.lossId === "mae");
      return mse.some((a) => robust.some((b) => a.datasetId === b.datasetId));
    },
  },
];

const QUIZ = [
  { q: "In which direction does gradient descent move the parameters?", o: ["Along the gradient", "Opposite to the gradient", "Perpendicular to the gradient", "In a random direction"], a: 1, why: "The gradient points uphill, so we subtract it to go downhill." },
  { q: "What usually happens if the learning rate is too large?", o: ["Convergence is faster and safe", "The loss oscillates or diverges", "The gradient becomes zero", "Nothing changes"], a: 1, why: "Steps overshoot the minimum, and if they overshoot by more than they started, the loss grows." },
  { q: "What is the main drawback of a very small learning rate?", o: ["It may diverge", "It skips the minimum", "Convergence is very slow", "It needs a convex loss"], a: 2, why: "Each step is tiny, so many iterations are needed." },
  { q: "On f = x² + 10y², why does plain gradient descent zig-zag?", o: ["The surface is steep in y and shallow in x, so one rate does not suit both", "The function is not differentiable", "The gradient is zero in x", "Momentum is switched on"], a: 0, why: "A rate safe for the steep direction is slow for the shallow one." },
  { q: "How does momentum help?", o: ["It removes the learning rate", "It accumulates past gradients, damping oscillations and speeding up consistent directions", "It guarantees the global minimum", "It uses second derivatives"], a: 1, why: "The velocity term averages recent gradients, so side-to-side components cancel while the common direction builds up." },
  { q: "On a non-convex surface, the point gradient descent reaches depends mainly on:", o: ["The number of CPU cores", "The starting point (and learning rate)", "Only the loss value", "The plotting resolution"], a: 1, why: "Different starts fall into different basins, so they can reach different local minima." },
  { q: "What does Adam adapt for each parameter?", o: ["The loss function", "The step size, using running averages of gradients and squared gradients", "The number of epochs", "The dataset order"], a: 1, why: "Adam scales each update by the running average of the gradient divided by the root of its running squared average." },
];

const OUTCOMES = [
  { icon: "book", title: "Explain the update rule", text: "Write θ ← θ − η∇f(θ) and say what each symbol does in plain words." },
  { icon: "gauge", title: "Predict the step size", text: "Tell when a learning rate will crawl, settle, or blow up." },
  { icon: "wave", title: "Tame a tough valley", text: "Explain zig-zags, and how Momentum and Adam smooth the way." },
  { icon: "pin", title: "Choose a starting point", text: "See why two starts on a bumpy hill can end in different dips." },
  { icon: "chart", title: "Fit real data", text: "Train a line of best fit and read its slope, R², and RMSE." },
];

const THEORY_TOC = [
  ["big-picture", "The 30-second version"],
  ["update-rule", "The update rule"],
  ["step-size", "The learning rate"],
  ["valleys", "Narrow valleys"],
  ["momentum-adam", "Momentum and Adam"],
  ["real-data", "Fitting real data"],
  ["losses", "Choosing a loss"],
  ["bumpy", "Bumpy surfaces"],
  ["mix-ups", "Common mix-ups"],
];

const PHASES = [
  {
    title: "Set up your experiment",
    summary: "Pick what you want to explore.",
    steps: [
      "Open the Lab tab and choose Synthetic hill or Real dataset.",
      "Pick a landscape. For real data, choose a dataset and a loss function.",
    ],
  },
  {
    title: "Place, tune, and run",
    summary: "You are in charge of the starting point and the step size.",
    steps: [
      "Click the landscape to set the start point. For real data, the axes are standardized slope w and intercept b.",
      "Choose an optimizer. Set the learning rate η and the number of steps. Press Run simulation.",
      "Watch three things: the path, the loss curve, and the status banner. For real data, the fit line and stats update too.",
    ],
  },
  {
    title: "Complete the challenges",
    summary: "Turn experiments into understanding.",
    steps: [
      "Work down the Challenges panel. A task marks itself done when a run meets its goal.",
      "Change one setting at a time so you can tell what caused the change.",
      "Finish with the Quiz. Read the explanation for any answer you miss.",
    ],
  },
];

const ICONS = {
  compass: (
    <>
      <circle cx="12" cy="12" r="9" />
      <path d="m15.2 8.8-2 4.4-4.4 2 2-4.4z" />
    </>
  ),
  book: (
    <>
      <path d="M4 5.5A2.5 2.5 0 0 1 6.5 3H12v16H6.5A2.5 2.5 0 0 0 4 21.5z" />
      <path d="M20 5.5A2.5 2.5 0 0 0 17.5 3H12v16h5.5a2.5 2.5 0 0 1 2.5 2.5z" />
    </>
  ),
  steps: (
    <>
      <path d="M9 6h11M9 12h11M9 18h11" />
      <circle cx="4.5" cy="6" r="1.2" fill="currentColor" stroke="none" />
      <circle cx="4.5" cy="12" r="1.2" fill="currentColor" stroke="none" />
      <circle cx="4.5" cy="18" r="1.2" fill="currentColor" stroke="none" />
    </>
  ),
  lab: (
    <>
      <path d="M4 7h8M18 7h2M4 17h2M12 17h8" />
      <circle cx="15" cy="7" r="2.4" />
      <circle cx="9" cy="17" r="2.4" />
    </>
  ),
  quiz: (
    <>
      <circle cx="12" cy="12" r="9" />
      <path d="m8 12.3 2.6 2.6 5.4-6" />
    </>
  ),
  arrowRight: <path d="M5 12h14M13 6l6 6-6 6" />,
  arrowUpRight: <path d="M7 17 17 7M8 7h9v9" />,
  play: <path d="M8 5.2v13.6L18.5 12z" fill="currentColor" stroke="none" />,
  pause: <path d="M9 5.5v13M15 5.5v13" />,
  reset: (
    <>
      <path d="M4 4v6h6" />
      <path d="M5.3 15a7.5 7.5 0 1 0 1.4-8.8L4 10" />
    </>
  ),
  check: <path d="m5 12.5 4.2 4.2L19 7" />,
  close: <path d="M6 6l12 12M18 6 6 18" />,
  trend: (
    <>
      <path d="M4 17 10 11l4 4 6-8" />
      <path d="M15 7h5v5" />
    </>
  ),
  target: (
    <>
      <circle cx="12" cy="12" r="8.5" />
      <circle cx="12" cy="12" r="3.2" />
    </>
  ),
  pin: (
    <>
      <path d="M12 21s7-5.2 7-11a7 7 0 1 0-14 0c0 5.8 7 11 7 11z" />
      <circle cx="12" cy="10" r="2.4" />
    </>
  ),
  gauge: (
    <>
      <path d="M4.5 17a8 8 0 1 1 15 0" />
      <path d="m12 14 4-4" />
      <circle cx="12" cy="14" r="1.4" fill="currentColor" stroke="none" />
    </>
  ),
  wave: <path d="M3 12c2.5-6 5.5 6 8 0s5.5 6 9 0" />,
  chart: (
    <>
      <path d="M4 4v16h16" />
      <path d="m7 15 4-4 3 3 5-7" />
    </>
  ),
  clock: (
    <>
      <circle cx="12" cy="12" r="9" />
      <path d="M12 7v5l3 2" />
    </>
  ),
  alert: (
    <>
      <path d="M12 4 3 20h18z" />
      <path d="M12 10v4" />
      <circle cx="12" cy="17" r="1" fill="currentColor" stroke="none" />
    </>
  ),
  info: (
    <>
      <circle cx="12" cy="12" r="9" />
      <path d="M12 11v5" />
      <circle cx="12" cy="8" r="1" fill="currentColor" stroke="none" />
    </>
  ),
  plus: <path d="M12 5v14M5 12h14" />,
  chevronDown: <path d="m6 9 6 6 6-6" />,
};

function Icon({ name, size = 18, className = "" }) {
  return (
    <svg
      className={`icon ${className}`}
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      {ICONS[name] || ICONS.info}
    </svg>
  );
}

function BrandMark() {
  return (
    <svg className="brand-mark" viewBox="0 0 44 44" aria-hidden="true">
      <rect width="44" height="44" rx="14" fill="#0D6B5A" />
      <path d="M7 30c6-9 9-14 15-14s9 5 15 14" fill="none" stroke="#F7F2E7" strokeWidth="2.4" strokeLinecap="round" opacity=".95" />
      <path d="M12 34c4-5 6-8 10-8s6 3 10 8" fill="none" stroke="#F7F2E7" strokeWidth="2" strokeLinecap="round" opacity=".55" />
      <path d="M10 11c6-1 10 4 12 10s4 9 9 11" fill="none" stroke="#F1C75B" strokeWidth="2.4" strokeLinecap="round" />
      <circle cx="10" cy="11" r="3.2" fill="#F7F2E7" />
      <circle cx="31" cy="32" r="3" fill="#F06D3D" stroke="#F7F2E7" strokeWidth="1.6" />
    </svg>
  );
}

function HeroArt() {
  return (
    <div className="hero-art" aria-hidden="true">
      <svg className="hero-svg" viewBox="0 0 540 390">
        <defs>
          <radialGradient id="hero-glow" cx="50%" cy="50%" r="50%">
            <stop offset="0%" stopColor="#F1C75B" stopOpacity="0.85" />
            <stop offset="100%" stopColor="#F1C75B" stopOpacity="0" />
          </radialGradient>
        </defs>
        <circle cx="430" cy="76" r="88" fill="url(#hero-glow)" />
        <circle cx="430" cy="76" r="27" fill="#F1C75B" opacity=".85" />
        <ellipse cx="355" cy="306" rx="205" ry="62" fill="#D9EAE1" />
        <ellipse cx="355" cy="306" rx="158" ry="46" fill="#C4DDD1" />
        <ellipse cx="355" cy="306" rx="108" ry="31" fill="#A9CEBF" />
        <ellipse cx="355" cy="306" rx="62" ry="17" fill="#8BBDA9" />
        <ellipse cx="355" cy="304" rx="24" ry="7" fill="#F1C75B" opacity=".85" />
        <path d="M86 94 C 116 78, 148 92, 174 111 C 202 132, 208 160, 231 176 C 258 195, 278 210, 303 232 C 326 252, 340 264, 355 282" fill="none" stroke="#FFFDF8" strokeWidth="13" strokeLinecap="round" />
        <path d="M86 94 C 116 78, 148 92, 174 111 C 202 132, 208 160, 231 176 C 258 195, 278 210, 303 232 C 326 252, 340 264, 355 282" fill="none" stroke="#F06D3D" strokeWidth="4.5" strokeLinecap="round" />
        {[[126, 86], [174, 111], [206, 143], [231, 176], [268, 202], [303, 232], [334, 258]].map(([x, y]) => (
          <circle key={`${x}-${y}`} cx={x} cy={y} r="4.6" fill="#FFFDF8" stroke="#F06D3D" strokeWidth="2.6" />
        ))}
        <circle cx="86" cy="94" r="10" fill="#FFFDF8" stroke="#162923" strokeWidth="2.6" />
        <circle cx="86" cy="94" r="4" fill="#162923" />
        <circle cx="355" cy="282" r="9" fill="#F06D3D" stroke="#FFFDF8" strokeWidth="3.2" />
      </svg>
      <div className="hero-chip chip-start">
        <span className="chip-dot" />
        Start
        <small>loss is high</small>
      </div>
      <div className="hero-chip chip-end">
        <span className="chip-dot is-teal" />
        Minimum
        <small>loss is low</small>
      </div>
      <div className="hero-note">
        <Icon name="trend" size={16} />
        Each step goes against the gradient
      </div>
    </div>
  );
}

function RateSketch({ kind }) {
  return (
    <svg className={`rate-sketch is-${kind}`} viewBox="0 0 180 88" aria-hidden="true">
      <path className="sketch-valley" d="M10 18 Q 90 100 170 18" />
      {kind === "slow" && (
        <>
          <polyline className="sketch-path" points="26,34 35,39 44,44 52,47 60,50" />
          {[[26, 34], [35, 39], [44, 44], [52, 47], [60, 50]].map(([x, y]) => (
            <circle key={x} className="sketch-dot" cx={x} cy={y} r="3" />
          ))}
        </>
      )}
      {kind === "right" && (
        <>
          <path className="sketch-path" d="M26 34 C 42 45, 62 57, 86 59" />
          <circle className="sketch-dot" cx="26" cy="34" r="3.6" />
          <circle className="sketch-min" cx="90" cy="59" r="4.8" />
        </>
      )}
      {kind === "big" && (
        <>
          <polyline className="sketch-path" points="26,34 152,36 38,14 166,7" />
          {[[26, 34], [152, 36], [38, 14], [166, 7]].map(([x, y]) => (
            <circle key={x} className="sketch-dot" cx={x} cy={y} r="3.2" />
          ))}
        </>
      )}
    </svg>
  );
}

function ValleySketch({ variant }) {
  return (
    <svg className="valley-svg" viewBox="0 0 240 160" aria-hidden="true">
      <ellipse cx="120" cy="82" rx="96" ry="54" className="contour" />
      <ellipse cx="120" cy="82" rx="64" ry="34" className="contour" />
      <ellipse cx="120" cy="82" rx="34" ry="16" className="contour" />
      {variant === "gd" ? (
        <path className="valley-walk is-zigzag" d="M34 42 194 118 54 48 174 112 72 54 156 104 88 60 140 96" />
      ) : (
        <path className="valley-walk is-smooth" d="M34 42 C 64 92, 66 82, 114 82" />
      )}
      <circle className="valley-min" cx="120" cy="82" r="4.5" />
      <circle className="valley-start" cx="34" cy="42" r="5.5" />
      {variant === "momentum" && <circle className="valley-end" cx="114" cy="82" r="5.5" />}
    </svg>
  );
}

function PageIntro({ eyebrow, title, lede }) {
  return (
    <header className="page-intro">
      <span className="eyebrow">{eyebrow}</span>
      <h1 className="display-title">{title}</h1>
      {lede && <p className="lede">{lede}</p>}
    </header>
  );
}

function Overview({ onNavigate, onOpenLab }) {
  return (
    <div className="page overview-page">
      <section className="hero">
        <div className="hero-copy">
          <span className="eyebrow">Interactive virtual lab · CO1, CO2</span>
          <h1 className="hero-title">
            See how a model <em>learns to go downhill.</em>
          </h1>
          <p className="hero-lede">
            Gradient descent is a simple idea with a big job: help a model make better guesses, one small step at a time.
            Explore the hills, tune the step size, and watch the loss fall.
          </p>
          <div className="hero-actions">
            <button type="button" className="btn btn-primary btn-lg" onClick={() => onNavigate("theory")}>
              Learn the idea
              <Icon name="arrowRight" size={17} />
            </button>
            <button type="button" className="btn btn-secondary btn-lg" onClick={() => onOpenLab()}>
              Open the Lab
              <Icon name="lab" size={17} />
            </button>
          </div>
          <ul className="hero-facts" aria-label="What is in the lab">
            <li><strong>{Object.keys(FNS).length}</strong><span>surfaces</span></li>
            <li><strong>{DATASETS.length}</strong><span>real datasets</span></li>
            <li><strong>{TASKS.length}</strong><span>challenges</span></li>
            <li><strong>{QUIZ.length}</strong><span>quiz questions</span></li>
          </ul>
        </div>
        <HeroArt />
      </section>

      <section className="overview-section" aria-labelledby="outcomes-title">
        <div className="section-heading">
          <div>
            <span className="section-kicker">Learning outcomes</span>
            <h2 id="outcomes-title">By the end, you can...</h2>
          </div>
          <p>Five practical skills you will use in the Lab and show in the Quiz.</p>
        </div>
        <ol className="outcome-grid">
          {OUTCOMES.map((item, i) => (
            <li className="outcome-card" key={item.title}>
              <div className="outcome-top">
                <span className="outcome-icon"><Icon name={item.icon} size={20} /></span>
                <span className="outcome-num">{String(i + 1).padStart(2, "0")}</span>
              </div>
              <h3>{item.title}</h3>
              <p>{item.text}</p>
            </li>
          ))}
        </ol>
      </section>

      <section className="how-band" aria-labelledby="how-title">
        <div className="how-head">
          <span className="eyebrow eyebrow-light">How the lab works</span>
          <h2 id="how-title">Three moves. That is the whole lab.</h2>
        </div>
        <ol className="how-list">
          <li>
            <span className="how-num">01</span>
            <h3>Choose a hill</h3>
            <p>Pick a smooth bowl, a tricky valley, a bumpy surface, or a real dataset.</p>
          </li>
          <li>
            <span className="how-num">02</span>
            <h3>Tune the step</h3>
            <p>Choose an optimizer, a learning rate, and a starting point.</p>
          </li>
          <li>
            <span className="how-num">03</span>
            <h3>Watch it learn</h3>
            <p>Press Run and follow the path, the loss curve, and the line of best fit.</p>
          </li>
        </ol>
      </section>
    </div>
  );
}

function Theory({ onOpenLab }) {
  return (
    <div className="page theory-page">
      <PageIntro
        eyebrow="Theory · 8 min read"
        title={<>Gradient descent, <em>without the fog.</em></>}
        lede="One rule, one loop, and a simple picture: a model takes small steps downhill. Here is how each piece fits together."
      />

      <div className="theory-layout">
        <aside className="toc" aria-label="On this page">
          <span className="toc-title">On this page</span>
          <nav className="toc-links">
            {THEORY_TOC.map(([id, label], i) => (
              <a key={id} href={`#${id}`}>
                <span>{String(i + 1).padStart(2, "0")}</span>
                {label}
              </a>
            ))}
          </nav>
          <div className="toc-cta">
            <p>Want to see it move?</p>
            <button type="button" className="btn btn-primary btn-block" onClick={() => onOpenLab()}>
              Open the Lab
              <Icon name="arrowRight" size={16} />
            </button>
          </div>
        </aside>

        <div className="theory-body">
          <section id="big-picture" className="theory-section">
            <span className="section-kicker">Start here</span>
            <h2>The 30-second version</h2>
            <p>
              Imagine you are standing on a foggy hill and want to reach the lowest point. You cannot see the whole landscape,
              but you can feel which way is uphill. So you take a small step the other way. Then you feel again.
            </p>
            <p>
              Gradient descent does exactly this. The <strong>hill</strong> is the loss: a score for how wrong the model is.
              Your <strong>position</strong> is the set of model parameters. The <strong>gradient</strong> tells you which way is
              steepest uphill. Each step makes the loss a little smaller.
            </p>
            <div className="steps-3">
              <article className="mini-step">
                <span className="step-badge">1</span>
                <div>
                  <h3>Guess</h3>
                  <p>Start with any values for the parameters θ.</p>
                </div>
              </article>
              <article className="mini-step">
                <span className="step-badge">2</span>
                <div>
                  <h3>Measure the error</h3>
                  <p>Use the loss f(θ) to see how wrong the guess is.</p>
                </div>
              </article>
              <article className="mini-step">
                <span className="step-badge">3</span>
                <div>
                  <h3>Step downhill</h3>
                  <p>Move against the gradient. Feel again. Repeat.</p>
                </div>
              </article>
            </div>
          </section>

          <section id="update-rule" className="theory-section">
            <span className="section-kicker">The rule</span>
            <h2>One line does all the work</h2>
            <div className="rule-card">
              <div className="rule-main" aria-label="theta new equals theta old minus eta times the gradient of f at theta old">
                <span>θ<sub>new</sub></span>
                <span className="rule-op">=</span>
                <span>θ<sub>old</sub></span>
                <span className="rule-op">−</span>
                <span className="rule-term">η</span>
                <span className="rule-op">·</span>
                <span className="rule-term">∇f(θ<sub>old</sub>)</span>
              </div>
              <div className="rule-parts">
                <div>
                  <span className="rule-symbol">θ</span>
                  <strong>Your position</strong>
                  <p>The parameters we want to learn.</p>
                </div>
                <div>
                  <span className="rule-symbol">η</span>
                  <strong>Learning rate</strong>
                  <p>How big each step is.</p>
                </div>
                <div>
                  <span className="rule-symbol">∇f(θ)</span>
                  <strong>Gradient</strong>
                  <p>The uphill direction and steepness.</p>
                </div>
                <div>
                  <span className="rule-symbol">−</span>
                  <strong>The minus sign</strong>
                  <p>It flips uphill into downhill. That is the trick.</p>
                </div>
              </div>
            </div>
            <p>
              Read it as: <em>new position = old position − (step size × uphill slope)</em>. If the gradient is zero, the step is
              zero and the model has reached a flat point.
            </p>
          </section>

          <section id="step-size" className="theory-section">
            <span className="section-kicker">The dial</span>
            <h2>The learning rate is a Goldilocks dial</h2>
            <p>
              The learning rate η decides how far you move each time. There is no single best value for every hill, so we test.
              On the narrow valley in the Lab, plain gradient descent stays stable only when η &lt; 0.1. Try the three settings
              below and watch what happens.
            </p>
            <div className="rate-grid">
              <article className="rate-card is-slow">
                <div className="rate-sketch-wrap"><RateSketch kind="slow" /></div>
                <span className="rate-tag">Too small</span>
                <h3>Crawls toward the bottom</h3>
                <p>Each step barely moves. The loss goes down, but 100 steps may not be enough to get there.</p>
                <button type="button" className="text-link" onClick={() => onOpenLab(LAB_PRESETS.slow)}>
                  Try η = 0.01 in the Lab
                  <Icon name="arrowRight" size={15} />
                </button>
              </article>
              <article className="rate-card is-right">
                <div className="rate-sketch-wrap"><RateSketch kind="right" /></div>
                <span className="rate-tag">Just right</span>
                <h3>Settles in smoothly</h3>
                <p>Big enough to make progress, small enough to stay in the valley. On this surface, η near 0.1 works well.</p>
                <button type="button" className="text-link" onClick={() => onOpenLab(LAB_PRESETS.safe)}>
                  Try η = 0.09 in the Lab
                  <Icon name="arrowRight" size={15} />
                </button>
              </article>
              <article className="rate-card is-big">
                <div className="rate-sketch-wrap"><RateSketch kind="big" /></div>
                <span className="rate-tag">Too large</span>
                <h3>Bounces out of the valley</h3>
                <p>Each step overshoots the bottom and lands higher than before. The loss grows instead of shrinking.</p>
                <button type="button" className="text-link" onClick={() => onOpenLab(LAB_PRESETS.reckless)}>
                  Try η = 0.2 in the Lab
                  <Icon name="arrowRight" size={15} />
                </button>
              </article>
            </div>
            <div className="callout callout-amber">
              <span className="callout-icon"><Icon name="info" size={19} /></span>
              <p>
                <strong>Quick check:</strong> on the smooth bowl f = x² + y², each step multiplies x and y by (1 − 2η).
                The run settles only when 0 &lt; η &lt; 1. Safe ranges depend on the shape of the hill, not on one universal number.
              </p>
            </div>
          </section>

          <section id="valleys" className="theory-section">
            <span className="section-kicker">Why some hills are hard</span>
            <h2>A narrow valley makes plain descent zig-zag</h2>
            <p>
              Some surfaces are steep in one direction and shallow in another. For f = x² + 10y², the y direction is ten times
              steeper than x. A learning rate that is safe for y is tiny for x, so progress along the valley floor is slow while
              the path bounces side to side.
            </p>
            <div className="valley-compare">
              <article className="valley-card">
                <div className="sketch-frame"><ValleySketch variant="gd" /></div>
                <div>
                  <span className="compare-tag">Plain gradient descent</span>
                  <h3>Fast across, slow along</h3>
                  <p>The path zig-zags between the steep walls. Each bounce uses a step that could have moved along the valley.</p>
                </div>
              </article>
              <article className="valley-card">
                <div className="sketch-frame"><ValleySketch variant="momentum" /></div>
                <div>
                  <span className="compare-tag">With momentum</span>
                  <h3>Wobble cancels, progress adds up</h3>
                  <p>Side-to-side gradients flip sign and cancel. Steps along the valley agree and build up.</p>
                </div>
              </article>
            </div>
          </section>

          <section id="momentum-adam" className="theory-section">
            <span className="section-kicker">Smarter steps</span>
            <h2>Momentum and Adam</h2>
            <p>
              Momentum and Adam change how the step is chosen. Neither changes the shape of the hill, but both can reach a low
              point faster.
            </p>
            <div className="method-grid">
              <article className="method-card">
                <div className="method-head">
                  <span className="method-icon"><Icon name="wave" size={21} /></span>
                  <div>
                    <span className="compare-tag">Momentum · β = 0.9 in this lab</span>
                    <h3>Keep some speed</h3>
                  </div>
                </div>
                <p>
                  Picture a ball rolling downhill. It does not stop and restart at every step. It keeps part of its previous
                  velocity, so a steady downhill direction builds speed while side-to-side wobbles cancel.
                </p>
                <div className="formula-box">
                  <span>v ← βv + η∇f(θ)</span>
                  <span>θ ← θ − v</span>
                </div>
                <button type="button" className="text-link" onClick={() => onOpenLab(LAB_PRESETS.momentum)}>
                  Try Momentum on the narrow valley
                  <Icon name="arrowRight" size={15} />
                </button>
              </article>
              <article className="method-card">
                <div className="method-head">
                  <span className="method-icon"><Icon name="gauge" size={21} /></span>
                  <div>
                    <span className="compare-tag">Adam · adaptive steps</span>
                    <h3>A step size for each direction</h3>
                  </div>
                </div>
                <p>
                  Adam gives every parameter its own effective step size. It tracks a running average of the gradient (m) and of
                  the squared gradient (s), corrects their zero start, then scales the step: larger where gradients are steady,
                  smaller where they are noisy.
                </p>
                <div className="formula-box">
                  <span>θ ← θ − η · m̂ / (√ŝ + ε)</span>
                  <small>m̂ and ŝ are bias-corrected averages of the gradient and its square.</small>
                </div>
                <button type="button" className="text-link" onClick={() => onOpenLab(LAB_PRESETS.adam)}>
                  Try Adam on the narrow valley
                  <Icon name="arrowRight" size={15} />
                </button>
              </article>
            </div>
          </section>

          <section id="real-data" className="theory-section">
            <span className="section-kicker">Real datasets</span>
            <h2>From a hill to a line of best fit</h2>
            <p>
              For one feature, a linear model predicts ŷ = wx + b. Here w is the slope and b is the intercept. For a fixed
              dataset, each pair (w, b) has a loss, so the loss itself becomes a surface. Gradient descent walks on that surface
              until it finds a good line.
            </p>
            <div className="line-steps">
              <div>
                <span className="step-badge">1</span>
                <h3>Standardize</h3>
                <p>Centre and scale x and y so one unit does not dominate the step size.</p>
              </div>
              <div>
                <span className="step-badge">2</span>
                <h3>Fit on the surface</h3>
                <p>Search over standardized slope w and intercept b using gradient descent.</p>
              </div>
              <div>
                <span className="step-badge">3</span>
                <h3>Translate back</h3>
                <p>Convert the line to original units. R² and RMSE are reported on the raw data.</p>
              </div>
            </div>
            <div className="formula-box formula-box-wide">
              <span>ŷ = wx + b</span>
              <span>L(w, b) = (1/N) Σ (w·xᵢ + b − yᵢ)²</span>
              <small>For MSE in standardized coordinates, the best slope is the correlation r and the best intercept is 0.</small>
            </div>
            <p>
              In the Lab, click the surface to choose a starting line. As the path moves, the scatter plot shows the current line
              in the original units.
            </p>
          </section>

          <section id="losses" className="theory-section">
            <span className="section-kicker">Measuring wrong</span>
            <h2>Choose how the model counts its mistakes</h2>
            <p>
              The loss decides what “wrong” means. A different loss creates a different surface, so the same optimizer can end
              with a different line.
            </p>
            <div className="loss-grid">
              <article className="loss-card">
                <div className="loss-head">
                  <span className="loss-pill">MSE</span>
                  <span className="loss-tag">Default</span>
                </div>
                <h3>Squares every miss</h3>
                <p>Simple and smooth. One very large error can dominate the total, so MSE is sensitive to outliers.</p>
                <p className="loss-use"><strong>Use when</strong> errors are fairly even.</p>
              </article>
              <article className="loss-card">
                <div className="loss-head">
                  <span className="loss-pill">Huber</span>
                  <span className="loss-tag">Balanced</span>
                </div>
                <h3>Gentle with big misses</h3>
                <p>Quadratic for small errors, linear for large ones. It is smooth and less easily pulled by an outlier.</p>
                <p className="loss-use"><strong>Use when</strong> most points fit the pattern, but a few may not.</p>
              </article>
              <article className="loss-card">
                <div className="loss-head">
                  <span className="loss-pill">MAE</span>
                  <span className="loss-tag">Robust</span>
                </div>
                <h3>Counts every miss equally</h3>
                <p>Uses absolute errors, so large misses do not get squared. The kink at zero can make the path chatter near the minimum.</p>
                <p className="loss-use"><strong>Use when</strong> you want outliers to have less pull.</p>
              </article>
            </div>
          </section>

          <section id="bumpy" className="theory-section">
            <div className="callout callout-teal callout-large">
              <span className="callout-icon"><Icon name="pin" size={21} /></span>
              <div>
                <span className="section-kicker">Bumpy surfaces</span>
                <h2>Your starting point matters</h2>
                <p>
                  When a surface has more than one dip, gradient descent can only feel the slope under its feet. It rolls into
                  the basin that contains its start. Run the bumpy hill from two different points in the Lab and compare the
                  final losses.
                </p>
              </div>
            </div>
          </section>

          <section id="mix-ups" className="theory-section">
            <span className="section-kicker">Common mix-ups</span>
            <h2>Four things students often ask</h2>
            <div className="faq-list">
              <details className="faq-item">
                <summary>
                  Does the gradient point downhill?
                  <span className="faq-icon"><Icon name="plus" size={16} /></span>
                </summary>
                <p>No. The gradient points uphill, toward the steepest increase. The minus sign in the update rule is what sends us downhill.</p>
              </details>
              <details className="faq-item">
                <summary>
                  Is a smaller learning rate always safer?
                  <span className="faq-icon"><Icon name="plus" size={16} /></span>
                </summary>
                <p>Safer, not always better. Very small rates crawl and can run out of steps before reaching the bottom. The skill is finding a rate that makes progress without overshooting.</p>
              </details>
              <details className="faq-item">
                <summary>
                  Does Adam always find the global minimum?
                  <span className="faq-icon"><Icon name="plus" size={16} /></span>
                </summary>
                <p>No. On bumpy surfaces, optimizers can still settle in different dips. Adam changes the steps, not the shape of the hill.</p>
              </details>
              <details className="faq-item">
                <summary>
                  Why does the Lab standardize real data?
                  <span className="faq-icon"><Icon name="plus" size={16} /></span>
                </summary>
                <p>So x and y are on comparable scales and one unit does not dominate the learning rate. R², RMSE, and the line preview are still shown in the original units.</p>
              </details>
            </div>
          </section>

          <section className="theory-cta">
            <div>
              <span className="section-kicker">Your turn</span>
              <h2>Now watch the rule work.</h2>
              <p>Open the Lab on the smooth bowl, set a start point, and press Run. Then change one setting and run again.</p>
            </div>
            <button type="button" className="btn btn-accent btn-lg" onClick={() => onOpenLab(LAB_PRESETS.bowl)}>
              Open the smooth bowl in the Lab
              <Icon name="arrowRight" size={17} />
            </button>
          </section>
        </div>
      </div>
    </div>
  );
}

function Procedure({ onOpenLab }) {
  return (
    <div className="page procedure-page">
      <PageIntro
        eyebrow="Procedure · 3 phases"
        title={<>From first click to <em>finished lab.</em></>}
        lede="You do not need any setup. Follow these phases in order, or jump straight into the Lab if you prefer to explore first."
      />
      <div className="procedure-layout">
        <div className="phases">
          {PHASES.map((phase, i) => (
            <section className="phase-card" key={phase.title}>
              <div className="phase-head">
                <div className="phase-label">
                  <span className="phase-num">{String(i + 1).padStart(2, "0")}</span>
                  <span className="section-kicker">Phase {i + 1}</span>
                </div>
                <h2>{phase.title}</h2>
                <p>{phase.summary}</p>
              </div>
              <ol className="phase-steps">
                {phase.steps.map((step, j) => (
                  <li key={step}>
                    <span className="phase-step-num">{j + 1}</span>
                    <p>{step}</p>
                  </li>
                ))}
              </ol>
            </section>
          ))}
        </div>
        <aside className="procedure-side">
          <div className="panel tip-card">
            <span className="section-kicker">Pro tip</span>
            <h3>Change one thing at a time.</h3>
            <p>If you change the learning rate and the optimizer together, you cannot tell which one helped. Run, compare, then change the next setting.</p>
          </div>
          <div className="panel checklist-card">
            <span className="section-kicker">What you need</span>
            <ul className="check-list">
              <li><span><Icon name="check" size={14} /></span>No account or install</li>
              <li><span><Icon name="check" size={14} /></span>All datasets included</li>
              <li><span><Icon name="check" size={14} /></span>Works offline after loading</li>
              <li><span><Icon name="check" size={14} /></span>About 30–45 minutes</li>
            </ul>
          </div>
          <button type="button" className="btn btn-primary btn-lg btn-block" onClick={() => onOpenLab()}>
            Open the Lab
            <Icon name="arrowRight" size={17} />
          </button>
        </aside>
      </div>
    </div>
  );
}

function Simulation({ request }) {
  const [mode, setMode] = useState("synthetic");
  const [fn, setFn] = useState("bowl");
  const [datasetId, setDatasetId] = useState("iris");
  const [lossId, setLossId] = useState("mse");
  const [opt, setOpt] = useState("gd");
  const [lr, setLr] = useState(0.1);
  const [steps, setSteps] = useState(100);
  const [start, setStart] = useState([-1.5, 1.5]);
  const [run, setRun] = useState(null);
  const [history, setHistory] = useState([]);
  const [k, setK] = useState(0);
  const [play, setPlay] = useState(false);
  const [stageW, setStageW] = useState(0);
  const surf = useRef(null), curve = useRef(null), data = useRef(null);

  const dataset = DATASET_MAP[datasetId];
  const objective = useMemo(() => {
    if (mode === "dataset") return makeDatasetObjective(dataset, lossId);
    const f = FNS[fn];
    return { ...f, kind: "synthetic", labels: { x: "x", y: "y" } };
  }, [mode, fn, dataset, lossId]);

  const heat = useMemo(() => {
    const N = 200, c = document.createElement("canvas");
    c.width = c.height = N;
    const x = c.getContext("2d"), im = x.createImageData(N, N), { f } = objective;
    const v = [];
    let lo = Infinity, hi = -Infinity;
    for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
      const val = f(-2 + (4 * i) / (N - 1), 2 - (4 * j) / (N - 1));
      v.push(val); lo = Math.min(lo, val); hi = Math.max(hi, val);
    }
    v.forEach((val, n) => {
      const t = Math.sqrt(Math.max(0, (val - lo) / ((hi - lo) || 1)));
      const line = (t * 12) % 1 < 0.06;
      let r = 247 - 220 * t, g = 239 - 147 * t, b = 217 - 137 * t;
      if (line) {
        if (t > 0.55) {
          r += (255 - r) * 0.22; g += (253 - g) * 0.22; b += (247 - b) * 0.22;
        } else {
          r *= 0.88; g *= 0.88; b *= 0.88;
        }
      }
      const o = n * 4;
      im.data[o] = r; im.data[o + 1] = g; im.data[o + 2] = b; im.data[o + 3] = 255;
    });
    x.putImageData(im, 0, 0);
    return c;
  }, [objective]);

  useEffect(() => {
    if (!play || !run) return;
    const id = setInterval(() => setK((p) => {
      if (p >= run.path.length - 1) { setPlay(false); return p; }
      return p + 1;
    }), 50);
    return () => clearInterval(id);
  }, [play, run]);

  useEffect(() => {
    const cv = surf.current;
    if (!cv) return;
    const measure = () => {
      const w = Math.round(cv.clientWidth);
      setStageW((prev) => (prev === w ? prev : w));
    };
    measure();
    if (typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(measure);
    observer.observe(cv);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    const cv = surf.current;
    if (!cv || stageW === 0) return;
    const { c, W } = prepareCanvas(cv, stageW, stageW);
    const px = (x, y) => [((x + 2) / 4) * W, ((2 - y) / 4) * W];
    c.drawImage(heat, 0, 0, W, W);
    const o = objective.opt;
    if (o) {
      const [a, b] = px(...o);
      if (a >= 0 && a <= W && b >= 0 && b <= W) {
        c.fillStyle = "#FFFDF8";
        c.beginPath(); c.arc(a, b, 9, 0, Math.PI * 2); c.fill();
        c.strokeStyle = "#0D6B5A"; c.lineWidth = 3; c.stroke();
        c.fillStyle = "#0D6B5A";
        c.beginPath(); c.arc(a, b, 3.2, 0, Math.PI * 2); c.fill();
      }
    }
    if (run) {
      const idx = Math.min(Math.max(k, 0), run.path.length - 1);
      const pts = run.path.slice(0, idx + 1).map((p) => px(p.x, p.y));
      c.lineJoin = "round"; c.lineCap = "round";
      [
        ["#FFFDF8", 8],
        ["#F06D3D", 3.8],
      ].forEach(([col, w]) => {
        c.strokeStyle = col; c.lineWidth = w; c.beginPath();
        pts.forEach(([a, b], i) => (i ? c.lineTo(a, b) : c.moveTo(a, b)));
        c.stroke();
      });
      const [a, b] = pts[pts.length - 1];
      c.fillStyle = "#FFFDF8";
      c.beginPath(); c.arc(a, b, 10, 0, Math.PI * 2); c.fill();
      c.fillStyle = "#F06D3D";
      c.beginPath(); c.arc(a, b, 7, 0, Math.PI * 2); c.fill();
      c.strokeStyle = "#162923"; c.lineWidth = 2; c.stroke();
    }
    const [sa, sb] = px(...start);
    c.fillStyle = "rgba(255,253,248,0.24)";
    c.beginPath(); c.arc(sa, sb, 12, 0, Math.PI * 2); c.fill();
    c.strokeStyle = "#FFFDF8"; c.lineWidth = 4.5;
    c.beginPath(); c.arc(sa, sb, 10, 0, Math.PI * 2); c.stroke();
    c.strokeStyle = "#162923"; c.lineWidth = 1.8;
    c.beginPath(); c.arc(sa, sb, 12.5, 0, Math.PI * 2); c.stroke();

    if (run) {
      const idx = Math.min(Math.max(k, 0), run.path.length - 1);
      const curPt = run.path[idx];
      const prevPt = idx > 0 ? run.path[idx - 1] : null;
      const base = prevPt || curPt;
      const [bx, by] = px(base.x, base.y);
      const scale = W / 4;
      const baseVisible = bx >= 0 && bx <= W && by >= 0 && by <= W;
      const gradX = curPt.gx ?? 0, gradY = curPt.gy ?? 0;
      const tips = [];
      const placed = [];

      const gpx = gradX * scale, gpy = -gradY * scale;
      const gmag = Math.hypot(gpx, gpy);
      if (baseVisible && isFinite(gmag) && gmag > 1e-6) {
        const ux = gpx / gmag, uy = gpy / gmag;
        const minLen = Math.min(44, Math.max(30, W * 0.065));
        const maxLen = Math.min(96, W * 0.14);
        const tip = drawVectorArrow(c, bx, by, ux, uy, clampNumber(gmag, minLen, maxLen), C.ink, W);
        if (tip) tips.push({ ...tip, text: "Gradient · uphill", color: C.ink });
      }

      if (prevPt && baseVisible) {
        const mx = curPt.dx !== undefined ? curPt.dx : curPt.x - prevPt.x;
        const my = curPt.dy !== undefined ? curPt.dy : curPt.y - prevPt.y;
        const upx = mx * scale, upy = -my * scale;
        const umag = Math.hypot(upx, upy);
        if (isFinite(umag) && umag > 1e-6) {
          const ux = upx / umag, uy = upy / umag;
          const minLen = Math.min(28, Math.max(18, W * 0.04));
          const maxLen = Math.min(82, W * 0.12);
          const tip = drawVectorArrow(c, bx, by, ux, uy, clampNumber(umag, minLen, maxLen), C.teal, W);
          if (tip) {
            const dot = mx * gradX + my * gradY;
            const gradSize = Math.hypot(gradX, gradY);
            const direction = gradSize > 1e-9 && Math.abs(dot) > 1e-12
              ? (dot < 0 ? "Update · downhill" : "Update · uphill")
              : "Update · actual move";
            tips.push({ ...tip, text: direction, color: C.teal });
          }
        }
      }

      if (prevPt && baseVisible) {
        c.fillStyle = "#FFFDF8";
        c.strokeStyle = C.ink;
        c.lineWidth = 1.8;
        c.beginPath(); c.arc(bx, by, 4.2, 0, Math.PI * 2); c.fill(); c.stroke();
      }

      tips.forEach((tip) => drawMapLabel(c, tip.text, tip.color, tip, W, placed));
    }
  }, [heat, run, k, start, objective, stageW]);

  useEffect(() => {
    const dcv = data.current;
    if (mode !== "dataset" || !dcv || stageW === 0) return;
    const scatterW = Math.round(dcv.clientWidth);
    if (!scatterW) return;
    const scatterH = scatterW < 560 ? 260 : Math.round((scatterW * 340) / 720);
    const { c, W, H } = prepareCanvas(dcv, scatterW, scatterH);
    const ml = 66, mr = 22, mt = 26, mb = 52;
    const pw = W - ml - mr, ph = H - mt - mb;
    c.clearRect(0, 0, W, H);
    c.fillStyle = C.paper; c.fillRect(0, 0, W, H);
    c.fillStyle = "#FFFCF7"; c.fillRect(ml, mt, pw, ph);
    const pts = dataset.points;
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (const [x, y] of pts) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
    const padX = (x1 - x0) * 0.04 || 1, padY = (y1 - y0) * 0.08 || 1;
    x0 -= padX; x1 += padX; y0 -= padY; y1 += padY;
    const X = (x) => ml + ((x - x0) / (x1 - x0)) * pw;
    const Y = (y) => H - mb - ((y - y0) / (y1 - y0)) * ph;
    const xt = niceTicks(x0, x1, 5), yt = niceTicks(y0, y1, 5);

    c.strokeStyle = C.grid; c.lineWidth = 1; c.beginPath();
    xt.forEach((v) => { const x = X(v); c.moveTo(x, mt); c.lineTo(x, mt + ph); });
    yt.forEach((v) => { const y = Y(v); c.moveTo(ml, y); c.lineTo(ml + pw, y); });
    c.stroke();

    c.strokeStyle = "#D8CFBE"; c.lineWidth = 1; c.strokeRect(ml, mt, pw, ph);
    c.fillStyle = C.muted; c.font = '600 12px "Plus Jakarta Sans", sans-serif';
    c.textAlign = "center"; c.textBaseline = "top";
    xt.forEach((v) => c.fillText(fmtTick(v), X(v), H - mb + 9));
    c.textAlign = "right"; c.textBaseline = "middle";
    yt.forEach((v) => c.fillText(fmtTick(v), ml - 9, Y(v)));

    c.fillStyle = "#56665E"; c.font = '600 12.5px "Plus Jakarta Sans", sans-serif'; c.textAlign = "center"; c.textBaseline = "alphabetic";
    c.fillText(dataset.xLabel, ml + pw / 2, H - 10);
    c.save(); c.translate(17, mt + ph / 2); c.rotate(-Math.PI / 2); c.fillText(dataset.yLabel, 0, 0); c.restore();

    c.save(); c.beginPath(); c.rect(ml, mt, pw, ph); c.clip();
    const p = run ? run.path[Math.min(k, run.path.length - 1)] : { x: start[0], y: start[1] };
    const line = objective.rawLine(p.x, p.y);
    const pred = (x) => line.slope * x + line.intercept;

    c.strokeStyle = pts.length > 300 ? "rgba(240,109,61,0.13)" : "rgba(240,109,61,0.28)";
    c.lineWidth = 1.1; c.beginPath();
    for (const [x, y] of pts) { const px = X(x); c.moveTo(px, Y(y)); c.lineTo(px, Y(pred(x))); }
    c.stroke();

    const pr = pts.length > 300 ? 2.8 : 3.4;
    c.fillStyle = "rgba(13,107,90,0.58)"; c.strokeStyle = "rgba(255,253,248,0.9)"; c.lineWidth = 0.9;
    for (const [x, y] of pts) {
      const a = X(x), b = Y(y);
      c.beginPath(); c.arc(a, b, pr, 0, Math.PI * 2); c.fill(); c.stroke();
    }

    c.lineJoin = "round"; c.lineCap = "round";
    c.save();
    c.shadowColor = "rgba(22,41,35,0.22)"; c.shadowBlur = 7; c.shadowOffsetY = 2;
    [
      ["#162923", 7],
      ["#F06D3D", 3.4],
    ].forEach(([col, w]) => {
      c.strokeStyle = col; c.lineWidth = w; c.beginPath();
      c.moveTo(X(x0), Y(pred(x0))); c.lineTo(X(x1), Y(pred(x1))); c.stroke();
    });
    c.restore();
    c.restore();
  }, [mode, dataset, objective, run, k, start, stageW]);

  useEffect(() => {
    const cv = curve.current;
    if (!cv || stageW === 0) return;
    const curveW = Math.round(cv.clientWidth);
    if (!curveW) return;
    const desktopFit = window.matchMedia("(min-width: 1280px) and (min-height: 768px)").matches;
    const curveH = desktopFit
      ? Math.max(120, Math.min(150, Math.round((curveW * 250) / 720)))
      : (curveW < 420 ? 210 : Math.round((curveW * 250) / 720));
    const { c, W, H } = prepareCanvas(cv, curveW, curveH);
    const ml = 68, mr = 22, mt = 20, mb = 40;
    const pw = W - ml - mr, ph = H - mt - mb;
    c.clearRect(0, 0, W, H);
    c.fillStyle = C.paper; c.fillRect(0, 0, W, H);

    c.strokeStyle = C.grid; c.lineWidth = 1;
    for (let i = 0; i <= 3; i++) {
      const y = mt + ph * (i / 3);
      c.beginPath(); c.moveTo(ml, y); c.lineTo(ml + pw, y); c.stroke();
    }
    c.strokeStyle = "#D8CFBE"; c.lineWidth = 1;
    c.beginPath(); c.moveTo(ml, mt); c.lineTo(ml, mt + ph); c.lineTo(ml + pw, mt + ph); c.stroke();

    c.fillStyle = C.muted; c.font = '600 12px "Plus Jakarta Sans", sans-serif';
    c.textAlign = "center"; c.textBaseline = "top";
    c.fillText("step", ml + pw / 2, H - 14);
    c.save(); c.translate(14, mt + ph / 2); c.rotate(-Math.PI / 2); c.textAlign = "center"; c.textBaseline = "middle"; c.fillText("loss", 0, 0); c.restore();

    if (!run) {
      c.fillStyle = "#85928B"; c.font = '500 13px "Plus Jakarta Sans", sans-serif'; c.textAlign = "center"; c.textBaseline = "middle";
      c.fillText("Run the lab to watch the loss fall.", ml + pw / 2, mt + ph / 2);
      return;
    }

    const ls = run.path.map((p) => p.l);
    const top = Math.max(ls[0], 1e-6) * 1.1;
    const shown = ls.slice(0, k + 1);
    const bot = Math.min(0, ...shown);
    const range = (top - bot) || 1;
    const totalSteps = Math.max(run.path.length - 1, 1);
    const X = (i) => ml + (i / totalSteps) * pw;
    const Y = (l) => mt + (1 - (Math.min(Math.max(l, bot), top) - bot) / range) * ph;

    c.fillStyle = C.muted; c.font = '600 11px "Plus Jakarta Sans", sans-serif'; c.textAlign = "center"; c.textBaseline = "top";
    [0, Math.round(totalSteps / 2), totalSteps].forEach((s) => c.fillText(s, X(s), mt + ph + 9));
    c.textAlign = "right"; c.textBaseline = "middle"; c.font = '500 11px "Plus Jakarta Sans", sans-serif';
    [top, (top + bot) / 2, bot].forEach((v) => c.fillText(fmtValue(v), ml - 8, Y(v)));

    if (shown.length > 1) {
      const grad = c.createLinearGradient(0, mt, 0, mt + ph);
      grad.addColorStop(0, "rgba(240,109,61,0.26)");
      grad.addColorStop(1, "rgba(240,109,61,0.02)");
      c.beginPath();
      shown.forEach((l, i) => (i ? c.lineTo(X(i), Y(l)) : c.moveTo(X(i), Y(l))));
      c.lineTo(X(shown.length - 1), mt + ph);
      c.lineTo(X(0), mt + ph);
      c.closePath(); c.fillStyle = grad; c.fill();
    }

    c.beginPath();
    shown.forEach((l, i) => (i ? c.lineTo(X(i), Y(l)) : c.moveTo(X(i), Y(l))));
    c.strokeStyle = C.coral; c.lineWidth = 3.2; c.lineJoin = "round"; c.lineCap = "round"; c.stroke();

    const lx = X(shown.length - 1), ly = Y(shown[shown.length - 1]);
    c.fillStyle = "#FFFDF8"; c.beginPath(); c.arc(lx, ly, 7.5, 0, Math.PI * 2); c.fill();
    c.fillStyle = C.coral; c.beginPath(); c.arc(lx, ly, 4.8, 0, Math.PI * 2); c.fill();
  }, [run, k, stageW]);

  const clearRun = () => { setRun(null); setPlay(false); setK(0); };
  const changeMode = (next) => {
    if (next === mode) return;
    setMode(next);
    setStart(next === "dataset" ? dataset.start : [-1.5, 1.5]);
    clearRun();
  };
  const changeDataset = (id) => {
    setDatasetId(id);
    setStart(DATASET_MAP[id].start);
    clearRun();
  };
  const pick = (e) => {
    const r = e.target.getBoundingClientRect();
    setStart([-2 + (4 * (e.clientX - r.left)) / r.width, 2 - (4 * (e.clientY - r.top)) / r.height]);
    clearRun();
  };
  const reset = () => {
    setOpt("gd");
    setLr(0.1);
    setSteps(100);
    if (mode === "dataset") {
      setDatasetId("iris");
      setLossId("mse");
      setStart(DATASET_MAP.iris.start);
    } else {
      setFn("bowl");
      setStart([-1.5, 1.5]);
    }
    clearRun();
  };
  const go = () => {
    const r = simulate(objective, opt, lr, steps, start, {
      mode,
      fn: mode === "synthetic" ? fn : null,
      datasetId: mode === "dataset" ? datasetId : null,
      lossId: mode === "dataset" ? lossId : null,
      surface: mode === "synthetic" ? fn : datasetId,
    });
    const h = [...history, r];
    setHistory(h); setRun(r); setK(0); setPlay(true);
  };

  useEffect(() => {
    if (!request) return;
    const nextMode = request.mode || mode;
    if (nextMode === "dataset") {
      const nextDataset = request.datasetId || datasetId;
      setDatasetId(nextDataset);
      setStart(DATASET_MAP[nextDataset].start);
    } else {
      const nextFn = request.fn || fn;
      setFn(nextFn);
      setStart([-1.5, 1.5]);
    }
    setMode(nextMode);
    if (request.lossId) setLossId(request.lossId);
    if (request.opt) setOpt(request.opt);
    if (request.lr !== undefined) setLr(request.lr);
    if (request.steps !== undefined) setSteps(request.steps);
    setRun(null); setPlay(false); setK(0);
    // The nonce changes on every new request, so this only runs for a new Lab shortcut.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [request]);

  const doneTask = (t) => history.some((r) => t.ok(r, history));
  const doneCount = TASKS.filter(doneTask).length;
  const cur = run ? run.path[Math.min(k, run.path.length - 1)] : null;
  const atEnd = run && k >= run.path.length - 1;
  const lastStep = run ? run.path.length - 1 : 0;
  const previewParams = cur || { x: start[0], y: start[1] };
  const previewLine = mode === "dataset" ? objective.rawLine(previewParams.x, previewParams.y) : null;
  const previewMetrics = mode === "dataset" ? fitMetrics(dataset.points, previewLine) : null;
  const previewLoss = mode === "dataset" ? objective.f(previewParams.x, previewParams.y) : null;
  const fitEquation = previewLine
    ? `y = ${fmtValue(previewLine.slope)}x ${previewLine.intercept >= 0 ? "+" : "−"} ${fmtValue(Math.abs(previewLine.intercept))}`
    : "";

  const diagnosis = useMemo(
    () => (run && atEnd ? diagnoseRun(run, objective) : null),
    [run, objective, atEnd],
  );

  const axisX = objective.labels?.x || "x";
  const axisY = objective.labels?.y || "y";

  let status = {
    tone: "ready",
    icon: "target",
    title: "Ready when you are",
    text: "Click the landscape to choose a start point, then press Run simulation.",
  };
  if (run) {
    if (atEnd && diagnosis) {
      status = { tone: diagnosis.tone, icon: diagnosis.icon, title: diagnosis.title, text: diagnosis.text };
    } else if (atEnd) {
      if (run.diverged) {
        status = { tone: "danger", icon: "alert", title: "Diverged", text: "The loss blew up. Try a smaller learning rate or a steadier optimizer." };
      } else if (run.converged !== null) {
        status = { tone: "success", icon: "check", title: "Converged", text: `The gradient is small enough at step ${run.converged}. The optimizer found a low point.` };
      } else {
        status = { tone: "warn", icon: "clock", title: "Still descending", text: "The run ended before the gradient got small. Try more steps or a different learning rate." };
      }
    } else if (play) {
      status = { tone: "active", icon: "trend", title: "Descending", text: `Step ${k} of ${lastStep}. The optimizer is still moving.` };
    } else {
      status = { tone: "paused", icon: "pause", title: "Paused", text: `At step ${k} of ${lastStep}. Press Resume to continue.` };
    }
  }

  return (
    <div className={`page lab-page${mode === "dataset" ? " lab-dataset" : ""}`}>
      <PageIntro
        eyebrow="Lab · Interactive"
        title={<>The Gradient <em>Lab</em></>}
        lede="Pick a hill or a real dataset. Place your start point, tune the step size, and press Run. Every run is an experiment."
      />

      <div className="lab-shell">
        <div className="lab-stage">
          <section className="view-card landscape-card" aria-labelledby="landscape-title">
            <div className="view-head">
              <div>
                <span className="card-kicker">{mode === "dataset" ? "Loss surface · standardized axes" : "Loss landscape"}</span>
                <h2 className="view-title" id="landscape-title">{mode === "dataset" ? "Where the fit could go" : objective.short}</h2>
              </div>
              <span className="view-hint"><Icon name="pin" size={15} />Click the map to move the start point</span>
            </div>
            <div className="canvas-frame">
              <canvas
                ref={surf}
                width={720}
                height={720}
                onClick={pick}
                className="surface-canvas"
                aria-label={run && cur
                  ? `Loss surface at step ${k} of ${lastStep}. The gradient arrow points uphill.${k > 0 ? " The update arrow shows the move from the old point." : " Move the slider to see the update."}`
                  : "Loss surface. Click to set the start point."}
              />
            </div>
            <div className="view-foot">
              <div className="legend">
                <span><i className="legend-start" />Start</span>
                <span><i className="legend-path" />Optimizer path</span>
                <span><i className="legend-best" />Best point</span>
                {run && <span><i className="legend-gradient" />Gradient · uphill</span>}
                {run && k > 0 && <span><i className="legend-update" />Update · actual move</span>}
              </div>
              <p className="view-note">
                {mode === "dataset"
                  ? "Axes are standardized slope w and intercept b. Lighter areas have lower loss."
                  : `${objective.formula} · ${objective.blurb}`}
              </p>
            </div>
          </section>

          <div className={`status-banner lab-status is-${status.tone}${diagnosis ? " has-diagnosis" : ""}`}>
            <span className="status-icon"><Icon name={status.icon} size={19} /></span>
            <div className="status-copy">
              {diagnosis && <span className="diagnosis-kicker">Run diagnosis</span>}
              <strong aria-live="polite">{status.title}</strong>
              <p>{status.text}</p>
              {diagnosis && (
                <div className="diagnosis-next">
                  <span>Try next</span>
                  <strong>{nextSettingText(diagnosis.next)}</strong>
                </div>
              )}
            </div>
            {run && cur && (
              <div className="status-data">
                <div><span>Step</span><strong>{k} / {lastStep}</strong></div>
                <div><span>Loss</span><strong>{fmtValue(cur.l)}</strong></div>
                {mode === "dataset" && (
                  <>
                    <div><span>w</span><strong>{cur.x.toFixed(2)}</strong></div>
                    <div><span>b</span><strong>{cur.y.toFixed(2)}</strong></div>
                  </>
                )}
              </div>
            )}
          </div>

          {run && cur && (
            <section className="view-card replay-card" aria-labelledby="replay-title">
              <div className="view-head">
                <div>
                  <span className="card-kicker">Step-by-step replay</span>
                  <h2 className="view-title" id="replay-title">Inside one update</h2>
                </div>
                <span className="view-hint">Drag the slider to pause and inspect any step</span>
              </div>

              <div className="replay-grid">
                <div className="replay-rule">
                  <div className="replay-rule-head">
                    <span className="replay-rule-label">{OPTS[opt].name} rule</span>
                    <span className="replay-eta">η = {lr}</span>
                  </div>
                  <div className="replay-formula">
                    {opt === "gd" && <>θ<sub>new</sub> = θ<sub>old</sub> − η ∇f(θ<sub>old</sub>)</>}
                    {opt === "mom" && <>θ<sub>new</sub> = θ<sub>old</sub> − v<sub>new</sub></>}
                    {opt === "adam" && <>θ<sub>new</sub> = θ<sub>old</sub> − η · m̂ / (√ŝ + ε)</>}
                  </div>
                  {opt === "gd" && (
                    <p className="replay-rule-note">Move against the gradient. The minus sign turns uphill into downhill.</p>
                  )}
                  {opt === "mom" && (
                    <p className="replay-rule-note">
                      v<sub>new</sub> = 0.9 v<sub>old</sub> + η ∇f(θ<sub>old</sub>). Momentum keeps some speed from the last step.
                    </p>
                  )}
                  {opt === "adam" && (
                    <p className="replay-rule-note">m̂ and ŝ estimate the mean and size of past gradients.</p>
                  )}
                </div>

                <div className="replay-values">
                  <div className="replay-value">
                    <span>Current weight</span>
                    <strong><ReplayPair firstLabel={axisX} secondLabel={axisY} first={cur.x} second={cur.y} /></strong>
                  </div>
                  <div className="replay-value">
                    <span>Gradient</span>
                    <strong>
                      {cur.gx !== undefined
                        ? <ReplayPair firstLabel={`∇${axisX}`} secondLabel={`∇${axisY}`} first={cur.gx} second={cur.gy} />
                        : "—"}
                    </strong>
                  </div>
                  <div className="replay-value">
                    <span>Update</span>
                    <strong>
                      {k > 0 && cur.dx !== undefined
                        ? <ReplayPair firstLabel={`Δ${axisX}`} secondLabel={`Δ${axisY}`} first={cur.dx} second={cur.dy} />
                        : <span className="replay-none">{k > 0 ? "—" : "No step yet"}</span>}
                    </strong>
                  </div>
                  <div className="replay-value is-loss">
                    <span>Loss</span>
                    <strong><span className="rv-var">f(θ)</span> = {fmtValue(cur.l)}</strong>
                  </div>
                </div>
              </div>

              <div className="replay-scrubber">
                <div className="range-head">
                  <label className="field-label" htmlFor="replay-range">Replay step</label>
                  <output className="value-pill" htmlFor="replay-range">Step {k} of {lastStep}</output>
                </div>
                <input
                  id="replay-range"
                  className="range replay-range"
                  type="range"
                  min="0"
                  max={lastStep}
                  step="1"
                  value={k}
                  aria-valuetext={`Step ${k} of ${lastStep}`}
                  onChange={(e) => { setK(+e.target.value); setPlay(false); }}
                />
                <div className="range-scale"><span>Start</span><span>Last step</span></div>
              </div>

              <p className="replay-caption">
                {k === 0
                  ? "Step 0 is the start point. The arrow shows the uphill gradient. Move the slider to see the update."
                  : "Arrows start at the old weight. Gradient points uphill. Update is the actual move, new − old. Arrow lengths are scaled to stay readable."}
              </p>
            </section>
          )}

          {mode === "dataset" && (
            <section className="view-card fit-card" aria-labelledby="fit-title">
              <div className="view-head">
                <div>
                  <span className="card-kicker">Model fit · original units</span>
                  <h2 className="view-title" id="fit-title">{dataset.xLabel} vs {dataset.yLabel}</h2>
                </div>
                <span className="view-hint">The line moves as the optimizer steps</span>
              </div>
              <div className="canvas-frame">
                <canvas ref={data} width={720} height={340} className="scatter-canvas" aria-label="Scatter plot and current regression line" />
              </div>
              <div className="fit-grid">
                <div className="fit-tile fit-eq-tile">
                  <span>Current line</span>
                  <strong>{fitEquation}</strong>
                </div>
                <div className="fit-tile">
                  <span>{LOSSES[lossId].short} (std.)</span>
                  <strong>{fmtValue(previewLoss)}</strong>
                </div>
                <div className="fit-tile">
                  <span>R²</span>
                  <strong>{previewMetrics.r2.toFixed(3)}</strong>
                </div>
                <div className="fit-tile">
                  <span>RMSE</span>
                  <strong>{fmtValue(previewMetrics.rmse)}</strong>
                </div>
                <div className="fit-tile">
                  <span>Points</span>
                  <strong>{previewMetrics.n}</strong>
                </div>
              </div>
              <div className="view-foot">
                <div className="legend">
                  <span><i className="legend-dot-teal" />Data</span>
                  <span><i className="legend-line-coral" />Current fit</span>
                  <span><i className="legend-line-faint" />Residuals</span>
                </div>
                <p className="view-note">A residual is the gap between a point and the line. Coral lines show those gaps.</p>
              </div>
            </section>
          )}

          <section className="view-card curve-card" aria-labelledby="curve-title">
            <div className="view-head">
              <div>
                <span className="card-kicker">Progress</span>
                <h2 className="view-title" id="curve-title">Loss over time</h2>
              </div>
              <span className="view-hint">Down is good. Flat means settled.</span>
            </div>
            <div className="canvas-frame">
              <canvas ref={curve} width={720} height={250} className="curve-canvas" aria-label="Loss versus step" />
            </div>
          </section>
        </div>

        <aside className="lab-side">
          <section className="panel controls-panel" aria-labelledby="setup-title">
            <div className="panel-head">
              <div>
                <span className="card-kicker">Experiment setup</span>
                <h2 className="panel-title" id="setup-title">Choose your run</h2>
              </div>
            </div>

            <div className="field">
              <span className="field-label">Data source</span>
              <div className="segmented" role="group" aria-label="Data source">
                <button type="button" aria-pressed={mode === "synthetic"} onClick={() => changeMode("synthetic")}>Synthetic hill</button>
                <button type="button" aria-pressed={mode === "dataset"} onClick={() => changeMode("dataset")}>Real dataset</button>
              </div>
            </div>

            {mode === "synthetic" ? (
              <div className="field">
                <label className="field-label" htmlFor="surface-select">Loss surface</label>
                <div className="select-wrap">
                  <select id="surface-select" value={fn} onChange={(e) => { setFn(e.target.value); clearRun(); }}>
                    {Object.entries(FNS).map(([key, v]) => <option key={key} value={key}>{v.short}</option>)}
                  </select>
                  <Icon name="chevronDown" size={16} className="select-chevron" />
                </div>
                <p className="field-help"><span className="formula-chip">{objective.formula}</span>{objective.blurb}</p>
              </div>
            ) : (
              <>
                <div className="field">
                  <label className="field-label" htmlFor="dataset-select">Dataset</label>
                  <div className="select-wrap">
                    <select id="dataset-select" value={datasetId} onChange={(e) => changeDataset(e.target.value)}>
                      {DATASETS.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}
                    </select>
                    <Icon name="chevronDown" size={16} className="select-chevron" />
                  </div>
                  <p className="field-help">{dataset.xLabel} vs {dataset.yLabel}</p>
                </div>
                <div className="field">
                  <span className="field-label">Loss function</span>
                  <div className="loss-chips" role="group" aria-label="Loss function">
                    {Object.entries(LOSSES).map(([key, v]) => (
                      <button
                        type="button"
                        key={key}
                        aria-pressed={lossId === key}
                        onClick={() => { if (lossId !== key) { setLossId(key); clearRun(); } }}
                      >
                        {v.short}
                      </button>
                    ))}
                  </div>
                  <p className="field-help">{LOSSES[lossId].description}</p>
                </div>
              </>
            )}

            <div className="field">
              <span className="field-label">Optimizer</span>
              <div className="opt-grid" role="group" aria-label="Optimizer">
                {Object.entries(OPTS).map(([key, v]) => (
                  <button
                    type="button"
                    key={key}
                    className="opt-card"
                    aria-pressed={opt === key}
                    onClick={() => { setOpt(key); clearRun(); }}
                  >
                    <span className="opt-top">
                      <span className="opt-radio" aria-hidden="true" />
                      <span className="opt-name">{v.name}</span>
                    </span>
                    <span className="opt-blurb">{v.blurb}</span>
                  </button>
                ))}
              </div>
            </div>

            <div className="sliders-row">
              <div className="field">
                <div className="range-head">
                  <label className="field-label" htmlFor="lr-range">Learning rate</label>
                  <output className="value-pill" htmlFor="lr-range">η = {lr}</output>
                </div>
                <input id="lr-range" className="range" type="range" min="0.001" max="0.5" step="0.001" value={lr} onChange={(e) => { setLr(+e.target.value); clearRun(); }} />
                <div className="range-scale"><span>Smaller steps</span><span>Bigger steps</span></div>
              </div>

              <div className="field">
                <div className="range-head">
                  <label className="field-label" htmlFor="steps-range">Number of steps</label>
                  <output className="value-pill" htmlFor="steps-range">{steps}</output>
                </div>
                <input id="steps-range" className="range" type="range" min="10" max="500" step="10" value={steps} onChange={(e) => { setSteps(+e.target.value); clearRun(); }} />
              </div>
            </div>

            <div className="run-row">
              <button type="button" className="btn btn-accent btn-run" onClick={go}>
                <Icon name="play" size={16} />
                Run simulation
              </button>
              <button type="button" className="btn btn-ghost" onClick={reset}>
                <Icon name="reset" size={16} />
                Reset
              </button>
              {run && !atEnd && (
                <button type="button" className="btn btn-ghost" onClick={() => setPlay(!play)}>
                  <Icon name={play ? "pause" : "play"} size={15} />
                  {play ? "Pause" : "Resume"}
                </button>
              )}
            </div>

            <p className="start-note">
              Start point: <strong>{mode === "dataset" ? `(w, b) = (${start[0].toFixed(2)}, ${start[1].toFixed(2)})` : `(x, y) = (${start[0].toFixed(2)}, ${start[1].toFixed(2)})`}</strong>.
              {" "}
              {mode === "dataset" ? "For real data, Adam often needs η ≥ 0.02 or more steps." : "Adam usually works best with η between 0.01 and 0.1."}
            </p>
          </section>

          {mode === "dataset" && (
            <section className="panel dataset-panel">
              <span className="card-kicker">Dataset notes</span>
              <h3>{dataset.name}</h3>
              <p>{dataset.description}</p>
              <p className="dataset-meta">{dataset.note}. Source: {dataset.source}.</p>
              <p className="dataset-tip">The surface uses standardized x and y. R², RMSE, and the line preview use original units.</p>
            </section>
          )}

          <section className="panel tasks-panel" aria-labelledby="tasks-title">
            <div className="tasks-head">
              <div>
                <span className="card-kicker">Challenges</span>
                <h2 className="panel-title" id="tasks-title">Your mission map</h2>
              </div>
              <span className="task-count" aria-label={`${doneCount} of ${TASKS.length} tasks done`}>{doneCount}/{TASKS.length}</span>
            </div>
            <div className="progress-track" role="progressbar" aria-valuemin={0} aria-valuemax={TASKS.length} aria-valuenow={doneCount} aria-label="Guided tasks complete">
              <span style={{ width: `${(doneCount / TASKS.length) * 100}%` }} />
            </div>
            <p className="tasks-intro">Run experiments in the Lab. A card ticks itself when your run meets the goal.</p>
            {TASK_GROUPS.map((group) => (
              <div className="task-group" key={group.id}>
                <h3>{group.label}</h3>
                <p className="task-hint">{group.hint}</p>
                <ul className="tasks">
                  {TASKS.filter((t) => t.g === group.id).map((t) => {
                    const done = doneTask(t);
                    const num = TASKS.indexOf(t) + 1;
                    return (
                      <li className={`task-item${done ? " is-done" : ""}`} key={t.title}>
                        <span className="task-check" aria-hidden="true">{done ? <Icon name="check" size={13} /> : num}</span>
                        <div className="task-copy">
                          <strong>{t.title}</strong>
                          <p>{t.t}</p>
                          <span className="sr-only">{done ? "Done" : "Not done yet"}</span>
                        </div>
                      </li>
                    );
                  })}
                </ul>
              </div>
            ))}
          </section>
        </aside>
      </div>
    </div>
  );
}

function Assessment() {
  const [ans, setAns] = useState({});
  const [sub, setSub] = useState(false);
  const score = QUIZ.filter((q, i) => ans[i] === q.a).length;
  const answered = Object.keys(ans).length;
  const resetQuiz = () => { setAns({}); setSub(false); window.scrollTo({ top: 0, left: 0, behavior: "auto" }); };
  const feedback = score === QUIZ.length
    ? "Perfect score. You can explain the whole loop."
    : score >= 5
      ? "Strong work. Read the notes you missed and try again."
      : "Good start. Review the explanations, then give it another go.";

  return (
    <div className="page quiz-page">
      <PageIntro
        eyebrow="Quiz · 7 questions"
        title={<>Check what <em>stuck.</em></>}
        lede="Answer at your own pace, then check all seven at once. Every answer comes with a short explanation."
      />
      <div className="quiz-layout">
        <div className="quiz-main">
          {QUIZ.map((q, i) => {
            const correct = ans[i] === q.a;
            return (
              <section className={`quiz-card${sub ? (correct ? " is-correct" : " is-wrong") : ""}`} key={q.q}>
                <div className="quiz-top">
                  <span className="q-num">Question {i + 1} of {QUIZ.length}</span>
                  {sub && <span className={`result-pill ${correct ? "is-ok" : "is-bad"}`}><Icon name={correct ? "check" : "close"} size={13} />{correct ? "Correct" : "Review"}</span>}
                </div>
                <h2 className="q-title">{q.q}</h2>
                <div className="options">
                  {q.o.map((o, j) => {
                    const selected = ans[i] === j;
                    const showCorrect = sub && j === q.a;
                    const showWrong = sub && selected && j !== q.a;
                    return (
                      <label
                        key={o}
                        className={`option${selected ? " is-selected" : ""}${showCorrect ? " is-answer" : ""}${showWrong ? " is-miss" : ""}`}
                      >
                        <input type="radio" name={`q${i}`} disabled={sub} checked={selected} onChange={() => setAns({ ...ans, [i]: j })} />
                        <span className="option-mark" aria-hidden="true" />
                        <span className="option-text">{o}</span>
                        {showCorrect && <Icon name="check" size={17} className="option-icon" />}
                        {showWrong && <Icon name="close" size={17} className="option-icon" />}
                      </label>
                    );
                  })}
                </div>
                {sub && (
                  <div className={`explain ${correct ? "is-ok" : "is-bad"}`}>
                    <Icon name={correct ? "check" : "info"} size={17} />
                    <p><strong>{correct ? "Nice." : "Not quite."} Answer: {q.o[q.a]}.</strong> {q.why}</p>
                  </div>
                )}
              </section>
            );
          })}
        </div>

        <aside className="quiz-side">
          <div className="panel quiz-progress">
            <span className="card-kicker">Your progress</span>
            {!sub ? (
              <>
                <strong className="quiz-count">{answered} of {QUIZ.length} answered</strong>
                <div className="progress-track" role="progressbar" aria-valuemin={0} aria-valuemax={QUIZ.length} aria-valuenow={answered} aria-label="Questions answered">
                  <span style={{ width: `${(answered / QUIZ.length) * 100}%` }} />
                </div>
                <button type="button" className="btn btn-primary btn-block" disabled={answered < QUIZ.length} onClick={() => setSub(true)}>
                  {answered < QUIZ.length ? `Answer ${QUIZ.length - answered} more to finish` : "Check my answers"}
                  <Icon name="arrowRight" size={16} />
                </button>
                <p className="side-note">Answer all questions, then check them at once. You can retry as often as you like.</p>
              </>
            ) : (
              <>
                <div className="score-box" aria-live="polite">
                  <div className="score-ring" style={{ "--p": `${(score / QUIZ.length) * 360}deg` }}>
                    <div>
                      <strong>{score}</strong>
                      <span>of {QUIZ.length}</span>
                    </div>
                  </div>
                  <p>{feedback}</p>
                </div>
                <button type="button" className="btn btn-secondary btn-block" onClick={resetQuiz}>
                  <Icon name="reset" size={16} />
                  Try again
                </button>
                <p className="side-note">Read the note under each question before you retry.</p>
              </>
            )}
          </div>
        </aside>
      </div>
    </div>
  );
}

const TABS = [
  { id: "overview", label: "Overview", icon: "compass", Page: Overview },
  { id: "theory", label: "Theory", icon: "book", Page: Theory },
  { id: "procedure", label: "Procedure", icon: "steps", Page: Procedure },
  { id: "lab", label: "Lab", icon: "lab", Page: Simulation },
  { id: "quiz", label: "Quiz", icon: "quiz", Page: Assessment },
];

export default function App() {
  const [tab, setTab] = useState("overview");
  const [labRequest, setLabRequest] = useState(null);

  const goTo = (id) => {
    setTab(id);
    window.scrollTo({ top: 0, left: 0, behavior: "auto" });
  };

  const openLab = (preset) => {
    if (preset) setLabRequest({ ...preset, nonce: Date.now() + Math.random() });
    goTo("lab");
  };

  const active = TABS.find((t) => t.id === tab) || TABS[0];
  const ActivePage = active.Page;

  return (
    <div className={`app${tab === "lab" ? " is-lab" : ""}`}>
      <header className="site-header">
        <div className="header-inner">
          <button type="button" className="brand" onClick={() => goTo("overview")} aria-label="Go to the Overview">
            <BrandMark />
            <span className="brand-text">
              <span className="brand-title">Gradient Descent</span>
              <span className="brand-sub">Virtual Lab</span>
            </span>
          </button>
          <nav className="tabs" aria-label="Lab sections">
            {TABS.map(({ id, label, icon }) => (
              <button key={id} type="button" aria-current={tab === id ? "page" : undefined} onClick={() => goTo(id)}>
                <Icon name={icon} size={16} />
                <span>{label}</span>
              </button>
            ))}
          </nav>
        </div>
      </header>
      <main>
        <div hidden={tab !== "lab"}>
          <Simulation request={labRequest} />
        </div>
        {tab !== "lab" && <ActivePage onNavigate={goTo} onOpenLab={openLab} />}
      </main>
    </div>
  );
}
