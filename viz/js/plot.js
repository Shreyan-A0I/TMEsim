// Live plot: live cells per class relative to t = 0, simulation (solid) vs M1 exact solution (dashed).
// x = h since TILs (0..T_MAX), y = n(t) / n(0). Hover shows values at that time.
import { expectedCount } from "./model.js";
import { CLASS_COLOR } from "./palette.js";

export const T_MAX = 72; // h, the span of Fig. 1b
const PAD = { l: 38, r: 10, t: 10, b: 26 };

export class Plot {
  constructor(canvas, tooltip) {
    this.canvas = canvas;
    this.tooltip = tooltip;
    this.hoverT = null;
    canvas.addEventListener("pointermove", (e) => {
      const rect = canvas.getBoundingClientRect();
      const t = ((e.clientX - rect.left - PAD.l) / (rect.width - PAD.l - PAD.r)) * T_MAX;
      this.hoverT = t >= 0 && t <= T_MAX ? t : null;
      this.hoverX = e.clientX - rect.left;
    });
    canvas.addEventListener("pointerleave", () => (this.hoverT = null));
  }

  draw(sim, visible) {
    // visible: class ids present in this run
    const cv = this.canvas, dpr = Math.min(devicePixelRatio, 2);
    const W = cv.clientWidth, H = cv.clientHeight;
    if (cv.width !== W * dpr) [cv.width, cv.height] = [W * dpr, H * dpr];
    const g = cv.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, W, H);

    const { r, kappa } = sim.data.params, rho = sim.config.rho;
    const yMax = Math.max(1.6, Math.exp(r * T_MAX) * 0.85);
    const X = (t) => PAD.l + (t / T_MAX) * (W - PAD.l - PAD.r);
    const Y = (v) => H - PAD.b - (v / yMax) * (H - PAD.t - PAD.b);
    const css = getComputedStyle(document.documentElement);
    const ink = css.getPropertyValue("--muted"), grid = css.getPropertyValue("--grid");

    g.font = "11px ui-sans-serif, system-ui";
    g.fillStyle = ink;
    g.strokeStyle = grid;
    g.lineWidth = 1;
    for (let v = 0; v <= yMax; v += 0.5) {
      g.beginPath(); g.moveTo(PAD.l, Y(v)); g.lineTo(W - PAD.r, Y(v)); g.stroke();
      g.textAlign = "right"; g.fillText(v.toFixed(1), PAD.l - 6, Y(v) + 4);
    }
    g.textAlign = "center";
    for (let t = 0; t <= T_MAX; t += 12) g.fillText(`${t}`, X(t), H - 8);
    g.textAlign = "right";
    g.fillText("h since TILs", W - PAD.r, PAD.t + 10);

    // No-TIL reference e^{rt}
    g.setLineDash([2, 4]);
    g.strokeStyle = ink;
    this.curve(g, X, Y, (t) => Math.exp(r * t));

    for (const c of sim.classes.filter((c) => visible.includes(c.id))) {
      const n0 = sim.initial[c.id];
      g.strokeStyle = CLASS_COLOR[c.id];
      g.lineWidth = 2;
      g.setLineDash([6, 4]);
      this.curve(g, X, Y, (t) => expectedCount(1, t, { r, kappa, rho, p: c.p }));
      g.setLineDash([]);
      if (sim.released) {
        g.beginPath();
        sim.history.forEach((h, i) => (i ? g.lineTo : g.moveTo).call(g, X(h.t), Y(h.counts[c.id] / n0)));
        g.stroke();
      }
    }
    g.setLineDash([]);

    if (this.hoverT === null) return (this.tooltip.hidden = true);
    g.strokeStyle = ink;
    g.beginPath(); g.moveTo(X(this.hoverT), PAD.t); g.lineTo(X(this.hoverT), H - PAD.b); g.stroke();
    const h = sim.history.reduce((a, b) => (Math.abs(b.t - this.hoverT) < Math.abs(a.t - this.hoverT) ? b : a));
    const rows = sim.classes.filter((c) => visible.includes(c.id)).map((c) => {
      const ode = expectedCount(1, this.hoverT, { r, kappa, rho, p: c.p });
      const obs = sim.released && h.t >= this.hoverT - 0.5 ? (h.counts[c.id] / sim.initial[c.id]).toFixed(2) : "–";
      return `<div><i style="background:${CLASS_COLOR[c.id]}"></i>${c.label}<b>${obs}</b><span>${ode.toFixed(2)}</span></div>`;
    });
    this.tooltip.innerHTML = `<div class="tt-head">${this.hoverT.toFixed(0)} h<b>sim</b><span>M1</span></div>${rows.join("")}`;
    this.tooltip.hidden = false;
    this.tooltip.style.left = `${Math.min(this.hoverX + 12, W - this.tooltip.offsetWidth - 4)}px`;
  }

  curve(g, X, Y, f) {
    g.beginPath();
    for (let t = 0; t <= T_MAX; t += 0.5) (t ? g.lineTo : g.moveTo).call(g, X(t), Y(f(t)));
    g.stroke();
  }
}
