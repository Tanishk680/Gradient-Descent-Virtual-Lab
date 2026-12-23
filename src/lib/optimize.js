export const LOSSES = {
  mse: {
    name: "Mean squared error (MSE)",
    short: "MSE",
    tol: 0.01,
    description: "Squares every residual, so large errors dominate. Sensitive to outliers.",
    loss: (e) => e * e,
    d: (e) => 2 * e,
  },
  huber: {
    name: "Huber loss (δ = 1)",
    short: "Huber",
    tol: 0.01,
    description: "Quadratic for small residuals and linear for large ones. Smooth and robust to outliers.",
    loss: (e) => { const a = Math.abs(e); return a <= 1 ? 0.5 * e * e : a - 0.5; },
    d: (e) => { const a = Math.abs(e); return a <= 1 ? e : Math.sign(e); },
  },
  mae: {
    name: "Mean absolute error (MAE)",
    short: "MAE",
    tol: 0.07,
    description: "Uses absolute residuals, making it robust to outliers but non-smooth at zero.",
    loss: (e) => Math.abs(e),
    d: (e) => Math.sign(e),
  },
};

function approximateOptimum(z, loss) {
  const starts = [[0, 0], [0.5, 0], [-0.5, 0]];
  let best = [0, 0], bestVal = Infinity;
  for (const [w0, b0] of starts) {
    let w = w0, b = b0, mw = 0, mb = 0, vw = 0, vb = 0;
    for (let t = 1; t <= 300; t++) {
      let gw = 0, gb = 0;
      for (const [x, y] of z) { const d = loss.d(w * x + b - y); gw += d * x; gb += d; }
      gw /= z.length; gb /= z.length;
      mw = 0.9 * mw + 0.1 * gw; mb = 0.9 * mb + 0.1 * gb;
      vw = 0.999 * vw + 0.001 * gw * gw; vb = 0.999 * vb + 0.001 * gb * gb;
      const b1 = 1 - 0.9 ** t, b2 = 1 - 0.999 ** t;
      w -= 0.05 * (mw / b1) / (Math.sqrt(vw / b2) + 1e-8);
      b -= 0.05 * (mb / b1) / (Math.sqrt(vb / b2) + 1e-8);
    }
    let val = 0;
    for (const [x, y] of z) val += loss.loss(w * x + b - y);
    val /= z.length;
    if (val < bestVal) { bestVal = val; best = [w, b]; }
  }
  return best;
}

export function makeDatasetObjective(dataset, lossId = "mse") {
  const loss = LOSSES[lossId] || LOSSES.mse;
  const pts = dataset.points;
  const n = pts.length;
  let sx = 0, sy = 0;
  for (const [x, y] of pts) { sx += x; sy += y; }
  const mx = sx / n, my = sy / n;
  let vx = 0, vy = 0, cxy = 0;
  for (const [x, y] of pts) {
    const dx = x - mx, dy = y - my;
    vx += dx * dx; vy += dy * dy; cxy += dx * dy;
  }
  const sdx = Math.sqrt(vx / n) || 1;
  const sdy = Math.sqrt(vy / n) || 1;
  const z = pts.map(([x, y]) => [(x - mx) / sdx, (y - my) / sdy]);
  const r = cxy / (Math.sqrt(vx * vy) || 1);

  const f = (w, b) => {
    let s = 0;
    for (const [x, y] of z) s += loss.loss(w * x + b - y);
    return s / n;
  };
  const g = (w, b) => {
    let gw = 0, gb = 0;
    for (const [x, y] of z) {
      const d = loss.d(w * x + b - y);
      gw += d * x;
      gb += d;
    }
    return [gw / n, gb / n];
  };
  const rawLine = (w, b) => {
    const slope = (w * sdy) / sdx;
    return { slope, intercept: my + sdy * b - slope * mx };
  };

  return {
    kind: "dataset",
    dataset,
    lossId,
    tol: loss.tol,
    f,
    g,
    opt: lossId === "mse" ? [r, 0] : approximateOptimum(z, loss),
    labels: { x: "w", y: "b" },
    rawLine,
    stats: { n, r, mx, my, sdx, sdy },
  };
}

export function fitMetrics(points, line) {
  const n = points.length;
  let sy = 0;
  for (const [, y] of points) sy += y;
  const meanY = sy / n;
  let sse = 0, sst = 0;
  for (const [x, y] of points) {
    const e = y - (line.slope * x + line.intercept);
    sse += e * e;
    sst += (y - meanY) ** 2;
  }
  return {
    n,
    rmse: Math.sqrt(sse / n),
    r2: sst ? 1 - sse / sst : 1,
  };
}

export function simulate(objective, opt, lr, steps, start, meta = {}) {
  const { f, g } = objective;
  const tol = objective.tol ?? 0.01;
  let [x, y] = start, vx = 0, vy = 0, mx = 0, my = 0, sx = 0, sy = 0;
  const [gx0, gy0] = g(x, y);
  const path = [{ x, y, l: f(x, y), gx: gx0, gy: gy0, dx: 0, dy: 0 }];
  let converged = null, diverged = false;
  for (let t = 1; t <= steps; t++) {
    const [gx, gy] = g(x, y);
    if (Math.hypot(gx, gy) < tol && converged === null) converged = t - 1;
    let ux, uy;
    if (opt === "gd") { ux = lr * gx; uy = lr * gy; }
    else if (opt === "mom") { vx = 0.9 * vx + lr * gx; vy = 0.9 * vy + lr * gy; ux = vx; uy = vy; }
    else {
      mx = 0.9 * mx + 0.1 * gx; my = 0.9 * my + 0.1 * gy;
      sx = 0.999 * sx + 0.001 * gx * gx; sy = 0.999 * sy + 0.001 * gy * gy;
      const b1 = 1 - 0.9 ** t, b2 = 1 - 0.999 ** t;
      ux = (lr * (mx / b1)) / (Math.sqrt(sx / b2) + 1e-8);
      uy = (lr * (my / b1)) / (Math.sqrt(sy / b2) + 1e-8);
    }
    const prevX = x, prevY = y;
    x -= ux; y -= uy;
    const l = f(x, y);
    path.push({ x, y, l, gx, gy, dx: x - prevX, dy: y - prevY });
    if (!isFinite(l) || Math.abs(x) > 1e3 || Math.abs(y) > 1e3) { diverged = true; break; }
  }
  const last = path[path.length - 1];
  return {
    path,
    converged,
    diverged,
    finalLoss: last.l,
    finalW: last.x,
    finalB: last.y,
    ...meta,
    opt,
    lr,
    steps,
  };
}

const LR_CHOICES = [
  0.001, 0.002, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07,
  0.08, 0.09, 0.1, 0.12, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5,
];

function roundLr(value) {
  return Math.min(0.5, Math.max(0.001, Math.round(value * 1000) / 1000));
}

function formatLoss(value) {
  if (!isFinite(value)) return "a huge value";
  const abs = Math.abs(value);
  if (abs >= 1000 || (abs > 0 && abs < 0.001)) return value.toExponential(1);
  return Number(value.toFixed(3)).toString();
}

function countDirectionTurns(path) {
  let turns = 0;
  let prev = null;
  for (let i = 1; i < path.length; i++) {
    const sx = Math.sign(path[i].x - path[i - 1].x);
    const sy = Math.sign(path[i].y - path[i - 1].y);
    if (!sx && !sy) continue;
    if (prev) {
      const xTurn = sx !== 0 && prev.sx !== 0 && sx !== prev.sx;
      const yTurn = sy !== 0 && prev.sy !== 0 && sy !== prev.sy;
      if (xTurn || yTurn) turns++;
    }
    prev = {
      sx: sx !== 0 ? sx : (prev ? prev.sx : 0),
      sy: sy !== 0 ? sy : (prev ? prev.sy : 0),
    };
  }
  return turns;
}

export function diagnoseRun(run, objective) {
  if (!run || !run.path || !run.path.length) return null;
  const { lr, steps, opt } = run;
  const start = [run.path[0].x, run.path[0].y];
  const startLoss = run.path[0].l;
  const last = run.path[run.path.length - 1];
  const trial = (nextLr, nextSteps = steps, nextOpt = opt) =>
    simulate(objective, nextOpt, nextLr, nextSteps, start);

  const findLower = () => {
    const tested = LR_CHOICES
      .filter((value) => value < lr - 0.0005)
      .map((value) => ({ value, result: trial(value) }));
    const good = tested.filter((t) => t.result.converged !== null);
    if (good.length) {
      let pick = good[good.length - 1];
      const nextHigher = LR_CHOICES[LR_CHOICES.indexOf(pick.value) + 1];
      const above = tested.find((t) => t.value === nextHigher);
      const currentIsNext = nextHigher !== undefined && Math.abs(nextHigher - lr) <= 0.0005;
      if ((above && above.result.converged === null) || currentIsNext) {
        pick = good[good.length - 2] || pick;
      }
      return { lr: pick.value, converged: true };
    }

    let value = lr;
    for (let i = 0; i < 10; i++) {
      value = roundLr(value / 2);
      if (value >= lr - 0.0005) break;
      const result = trial(value);
      if (!result.diverged && isFinite(result.finalLoss) && result.finalLoss <= startLoss) {
        return { lr: value, converged: result.converged !== null };
      }
      if (value <= 0.001) break;
    }
    return null;
  };

  const findRaise = () => {
    const tested = LR_CHOICES
      .filter((value) => value > lr + 0.0005)
      .map((value) => ({ value, result: trial(value) }))
      .filter((t) => t.result.converged !== null);
    if (!tested.length) return null;
    const comfortable = tested.find((t) => t.result.converged <= steps * 0.85);
    return { lr: (comfortable || tested[0]).value, converged: true };
  };

  const findMoreSteps = () => {
    const options = [...new Set([
      steps + 10,
      Math.ceil((steps * 1.5) / 10) * 10,
      Math.ceil((steps * 2) / 10) * 10,
      Math.ceil((steps * 3) / 10) * 10,
      500,
    ])].filter((value) => value > steps && value <= 500).sort((a, b) => a - b);
    for (const value of options) {
      if (trial(lr, value).converged !== null) return value;
    }
    return null;
  };

  const findAltOptimizer = () => {
    const altLrs = [];
    [lr, 0.05, 0.1, 0.07, 0.03, 0.02, 0.01, 0.2, 0.001].forEach((value) => {
      const rounded = roundLr(value);
      if (!altLrs.includes(rounded)) altLrs.push(rounded);
    });
    const trials = [];
    for (const nextOpt of ["adam", "mom", "gd"]) {
      if (nextOpt === opt) continue;
      for (const nextLr of altLrs) {
        trials.push({ opt: nextOpt, lr: nextLr, result: trial(nextLr, steps, nextOpt) });
      }
    }
    const good = trials.find((t) => t.result.converged !== null);
    if (good) return { opt: good.opt, lr: good.lr };
    const safe = trials.find((t) =>
      !t.result.diverged && isFinite(t.result.finalLoss) && t.result.finalLoss < startLoss);
    return safe ? { opt: safe.opt, lr: safe.lr } : null;
  };

  const findCompare = () => {
    const natural = [2, 0.5, 1.5, 0.75, 3, 0.25, 0.1, 10].map((factor) => roundLr(lr * factor));
    const nearest = [...LR_CHOICES].sort((a, b) => Math.abs(a - lr) - Math.abs(b - lr));
    const seen = new Set();
    let fallback = null;
    for (const value of [...natural, ...nearest]) {
      if (Math.abs(value - lr) <= 0.0005 || seen.has(value)) continue;
      seen.add(value);
      const result = trial(value);
      if (result.converged !== null) return value;
      if (!fallback && !result.diverged && isFinite(result.finalLoss) && result.finalLoss <= startLoss) {
        fallback = value;
      }
    }
    return fallback || roundLr(lr > 0.001 ? lr / 2 : 0.002);
  };

  if (run.diverged) {
    const lower = findLower();
    const alt = lower ? null : findAltOptimizer();
    return {
      tone: "danger",
      icon: "alert",
      title: "Step size is too large",
      text: `The loss grew from ${formatLoss(startLoss)} to ${formatLoss(last.l)}. Each step overshot the bottom.`,
      next: lower ? { lr: lower.lr } : alt || { lr: roundLr(lr / 2) },
    };
  }

  if (run.converged !== null) {
    const text = run.converged === 0
      ? "The start point already had a small gradient, so the run settled."
      : `The gradient became small at step ${run.converged}. The run settled at a loss of ${formatLoss(last.l)}.`;
    return {
      tone: "success",
      icon: "check",
      title: "Good step size",
      text,
      next: { lr: findCompare() },
    };
  }

  const turns = countDirectionTurns(run.path);
  const moved = run.path.length - 1;
  const bouncing = moved >= 6 && turns >= Math.max(6, Math.floor(moved * 0.5));
  const growing = last.l > startLoss * 1.02;

  if (bouncing || growing) {
    const lower = findLower();
    const alt = lower ? null : findAltOptimizer();
    return {
      tone: "warn",
      icon: "alert",
      title: "Step size is too large",
      text: bouncing
        ? "The path bounces back and forth instead of settling. Each step overshoots the steep side."
        : "The loss is growing instead of falling. Each step overshoots the bottom.",
      next: lower ? { lr: lower.lr } : alt || { lr: roundLr(lr / 2) },
    };
  }

  const drop = (startLoss - last.l) / Math.max(Math.abs(startLoss), 1e-9);
  const raise = findRaise();
  if (raise) {
    if (drop < 0.35) {
      return {
        tone: "warn",
        icon: "gauge",
        title: "Step size is too small",
        text: `The loss fell only ${Math.max(0, Math.round(drop * 100))}% in ${steps} steps. Each step moves too little.`,
        next: { lr: raise.lr },
      };
    }
    return {
      tone: "warn",
      icon: "gauge",
      title: "Not settled yet",
      text: `The loss is still falling after ${steps} steps. A larger step settles within this run.`,
      next: { lr: raise.lr },
    };
  }

  const more = findMoreSteps();
  if (more !== null) {
    return {
      tone: "info",
      icon: "clock",
      title: "More steps needed",
      text: drop < 0.35
        ? `The loss fell only ${Math.max(0, Math.round(drop * 100))}% in ${steps} steps. The step size is safe, but the run needs more steps.`
        : `The run is still moving after ${steps} steps. The step size is safe, but the run needs more steps.`,
      next: { steps: more },
    };
  }

  const alt = findAltOptimizer();
  if (alt) {
    return {
      tone: "info",
      icon: "info",
      title: "Try a different optimizer",
      text: `This optimizer is still moving after ${steps} steps. A different optimizer can take a steadier path here.`,
      next: alt,
    };
  }

  return {
    tone: "warn",
    icon: "clock",
    title: "Not settled yet",
    text: "The run stopped before the gradient got small. Try a different step size or optimizer.",
    next: { lr: roundLr(lr / 2) },
  };
}
