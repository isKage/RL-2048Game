/**
 * Ambient background + merge particle effects.
 *
 * AmbientScene: lightweight canvas (max 30fps, DPR capped) drawing slow soft
 * light orbs and drifting dust motes over the CSS aurora.  Completely paused in
 * reduced-motion and performance modes (CSS also hides the canvas).
 *
 * FxLayer: short-lived merge sparks + a soft halo, drawn only while particles
 * are alive (rAF stops itself when the burst finishes).
 */
const TAU = Math.PI * 2;
const rand = (min, max) => min + Math.random() * (max - min);

export class AmbientScene {
  constructor(canvas, { enabled = true, reducedMotion = false } = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.theme = document.documentElement.dataset.theme === "dark" ? "dark" : "light";
    this.enabled = Boolean(enabled);
    this.reducedMotion = Boolean(reducedMotion);
    this.width = 0;
    this.height = 0;
    this.dpr = 1;
    this.time = 0;
    this._raf = null;
    this._lastDraw = 0;
    this._frameInterval = 1000 / 30;
    this._initScene();
    this._onResize = () => this.resize();
    window.addEventListener("resize", this._onResize, { passive: true });
    this.resize();
    if (this.enabled && !this.reducedMotion) this.start();
  }

  _initScene() {
    this.orbs = [
      { x: 0.18, y: 0.24, r: 0.46, colorIndex: 0, speed: 0.000060, phase: 0.0, ampX: 0.08, ampY: 0.07 },
      { x: 0.83, y: 0.18, r: 0.4, colorIndex: 1, speed: 0.000048, phase: 1.7, ampX: 0.07, ampY: 0.09 },
      { x: 0.76, y: 0.84, r: 0.44, colorIndex: 2, speed: 0.000055, phase: 3.1, ampX: 0.09, ampY: 0.06 },
      { x: 0.2, y: 0.84, r: 0.4, colorIndex: 3, speed: 0.000042, phase: 4.4, ampX: 0.07, ampY: 0.08 },
    ];
    const count = window.innerWidth < 700 ? 12 : 24;
    this.motes = Array.from({ length: count }, () => ({
      x: Math.random(),
      y: Math.random(),
      r: rand(0.8, 2.1),
      speed: rand(0.000010, 0.000026),
      sway: rand(0.00004, 0.00009),
      phase: rand(0, TAU),
      alpha: rand(0.16, 0.42),
    }));
    this.time = 0;
  }

  _palette() {
    if (this.theme === "dark") {
      return {
        orbs: ["rgba(122,116,255,", "rgba(240,118,190,", "rgba(58,206,226,", "rgba(255,186,118,"],
        alphas: [0.34, 0.2, 0.19, 0.12],
        motes: "212,222,255",
        blend: "screen",
      };
    }
    return {
      orbs: ["rgba(150,146,248,", "rgba(255,170,204,", "rgba(112,216,228,", "rgba(255,206,166,"],
      alphas: [0.34, 0.28, 0.25, 0.22],
      motes: "255,255,255",
      blend: "source-over",
    };
  }

  resize() {
    const w = Math.max(1, window.innerWidth);
    const h = Math.max(1, window.innerHeight);
    const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
    this.width = w;
    this.height = h;
    this.dpr = dpr;
    this.canvas.width = Math.max(1, Math.round(w * dpr));
    this.canvas.height = Math.max(1, Math.round(h * dpr));
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    if (this.enabled && !this.reducedMotion) this.draw();
  }

  setTheme(theme) {
    this.theme = theme === "dark" ? "dark" : "light";
    if (this.enabled && !this.reducedMotion) this.draw();
  }

  setReducedMotion(reduced) {
    this.reducedMotion = Boolean(reduced);
    if (this.reducedMotion) this.stop();
    else if (this.enabled) this.start();
  }

  setEnabled(enabled) {
    this.enabled = Boolean(enabled);
    if (!this.enabled) this.stop();
    else if (!this.reducedMotion) this.start();
  }

  start() {
    if (this._raf !== null || !this.enabled || this.reducedMotion) return;
    this._lastDraw = 0;
    const tick = (now) => {
      this._raf = requestAnimationFrame(tick);
      if (!this.enabled || this.reducedMotion) return;
      if (document.hidden) return;
      if (now - this._lastDraw < this._frameInterval) return;
      const step = this._lastDraw === 0 ? 16 : Math.min(now - this._lastDraw, 120);
      this._lastDraw = now;
      this.time += step;
      this.draw();
    };
    this._raf = requestAnimationFrame(tick);
  }

  stop() {
    if (this._raf !== null) {
      cancelAnimationFrame(this._raf);
      this._raf = null;
    }
  }

  draw() {
    const ctx = this.ctx;
    const w = this.width;
    const h = this.height;
    if (!ctx || !w || !h) return;
    ctx.clearRect(0, 0, w, h);
    const pal = this._palette();
    const t = this.time;
    ctx.save();
    ctx.globalCompositeOperation = pal.blend;
    const base = Math.max(w, h);
    for (let i = 0; i < this.orbs.length; i += 1) {
      const orb = this.orbs[i];
      const x = (orb.x + Math.sin(t * orb.speed + orb.phase) * orb.ampX) * w;
      const y = (orb.y + Math.cos(t * orb.speed * 0.83 + orb.phase * 1.3) * orb.ampY) * h;
      const radius = orb.r * base;
      const alpha = pal.alphas[i];
      const grad = ctx.createRadialGradient(x, y, 0, x, y, radius);
      grad.addColorStop(0, `${pal.orbs[i]}${alpha})`);
      grad.addColorStop(0.55, `${pal.orbs[i]}${(alpha * 0.42).toFixed(3)})`);
      grad.addColorStop(1, `${pal.orbs[i]}0)`);
      ctx.fillStyle = grad;
      ctx.fillRect(x - radius, y - radius, radius * 2, radius * 2);
    }
    ctx.globalCompositeOperation = "source-over";
    for (const mote of this.motes) {
      const x = ((mote.x + Math.sin(t * mote.sway + mote.phase) * 0.018) % 1 + 1) % 1 * w;
      const y = (((mote.y - t * mote.speed) % 1) + 1) % 1 * h;
      const twinkle = 0.55 + 0.45 * Math.sin(t * 0.0012 + mote.phase);
      const alpha = Math.max(0, mote.alpha * twinkle);
      ctx.beginPath();
      ctx.fillStyle = `rgba(${pal.motes},${alpha.toFixed(3)})`;
      ctx.arc(x, y, mote.r, 0, TAU);
      ctx.fill();
    }
    ctx.restore();
  }
}

export class FxLayer {
  constructor(canvas, { enabled = true } = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.enabled = Boolean(enabled);
    this.particles = [];
    this.width = 0;
    this.height = 0;
    this.dpr = 1;
    this._raf = null;
    this._last = 0;
    this._onResize = () => this.resize();
    window.addEventListener("resize", this._onResize, { passive: true });
    this.resize();
  }

  resize() {
    const w = Math.max(1, window.innerWidth);
    const h = Math.max(1, window.innerHeight);
    const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
    this.width = w;
    this.height = h;
    this.dpr = dpr;
    this.canvas.width = Math.max(1, Math.round(w * dpr));
    this.canvas.height = Math.max(1, Math.round(h * dpr));
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  setEnabled(enabled) {
    this.enabled = Boolean(enabled);
    if (!this.enabled) this.clear();
  }

  /** Emit a restrained spark burst + soft halo at viewport coordinates. */
  burst(x, y, { color = "rgba(255,255,255,0.92)", count = 8, power = 1, special = false } = {}) {
    if (!this.enabled) return;
    const total = special ? count + 8 : count;
    for (let i = 0; i < total; i += 1) {
      const angle = rand(0, TAU);
      const speed = rand(26, 92) * power * (special ? 1.45 : 1);
      this.particles.push({
        x,
        y,
        vx: Math.cos(angle) * speed,
        vy: Math.sin(angle) * speed - rand(8, 26),
        life: 0,
        ttl: rand(360, 620),
        size: rand(1.5, special ? 4.2 : 3.1),
        color,
        kind: Math.random() < 0.32 ? "ring" : "dot",
      });
    }
    this.particles.push({
      x,
      y,
      vx: 0,
      vy: 0,
      life: 0,
      ttl: 420,
      size: special ? 38 : 24,
      color,
      kind: "halo",
    });
    if (this._raf === null) {
      this._last = performance.now();
      this._raf = requestAnimationFrame((now) => this._tick(now));
    }
  }

  _tick(now) {
    const dt = Math.min(0.04, Math.max(0.001, (now - this._last) / 1000));
    this._last = now;
    const ctx = this.ctx;
    ctx.clearRect(0, 0, this.width, this.height);
    const alive = [];
    for (const p of this.particles) {
      p.life += dt * 1000;
      if (p.life >= p.ttl) continue;
      alive.push(p);
      const k = p.life / p.ttl;
      if (p.kind === "halo") {
        const r = p.size * (0.7 + k * 1.6);
        const grad = ctx.createRadialGradient(p.x, p.y, 0, p.x, p.y, r);
        grad.addColorStop(0, p.color);
        grad.addColorStop(0.55, p.color);
        grad.addColorStop(1, "rgba(0,0,0,0)");
        ctx.globalAlpha = Math.max(0, 1 - k) * 0.5;
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(p.x, p.y, r, 0, TAU);
        ctx.fill();
        ctx.globalAlpha = 1;
        continue;
      }
      p.vy += 26 * dt;
      p.vx *= 1 - 1.8 * dt;
      p.vy *= 1 - 1.2 * dt;
      p.x += p.vx * dt;
      p.y += p.vy * dt;
      const alpha = Math.max(0, 1 - k * k);
      ctx.globalAlpha = alpha;
      ctx.fillStyle = p.color;
      if (p.kind === "ring") {
        ctx.strokeStyle = p.color;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.arc(p.x, p.y, p.size * (0.8 + k * 0.9), 0, TAU);
        ctx.stroke();
      } else {
        ctx.beginPath();
        ctx.arc(p.x, p.y, p.size * (1 - k * 0.5), 0, TAU);
        ctx.fill();
      }
      ctx.globalAlpha = 1;
    }
    this.particles = alive;
    if (alive.length) {
      this._raf = requestAnimationFrame((t) => this._tick(t));
    } else {
      this._raf = null;
      ctx.clearRect(0, 0, this.width, this.height);
    }
  }

  clear() {
    this.particles = [];
    if (this._raf !== null) {
      cancelAnimationFrame(this._raf);
      this._raf = null;
    }
    if (this.ctx) this.ctx.clearRect(0, 0, this.width || 0, this.height || 0);
  }
}
