// Stochastic agent version of M1 on the floor of a well (2D, periodic square). No DOM: runs in the browser or Node.
// Units: µm, h. Tumor cells are adherent (fixed); T cells crawl as persistent random walkers.
//
// One T cell meeting one tumor cell:
//   contact  T cell centre comes within tumorRadius + tcellRadius of a live tumor cell (new cell only)
//   bind     with probability pBind * (1 + p), p = module's fitted value (0 for non-targeting): recognition/adhesion
//   conjugate T cell holds on for conjugateTime h
//   kill     with probability killGivenBound when the conjugate ends
// Only the product pBind * killGivenBound is set by data: it is calibrated so that the mean killing hazard per
// tumor cell equals M0/M1's kappa * rho * (1 + p) (model.js). killGivenBound itself is a free display choice.
import { killHazard } from "./model.js";

export const PHYS = {
  tumorRadius: 8, // µm, melanoma cell ~16 µm across
  tcellRadius: 4, // µm
  confluence: 0.08, // area fraction covered by tumor cells at t = 0; sparse, so T cells search (mass action)
  tcellSpeed: 300, // µm/h (5 µm/min, crawling CD8 T cells)
  persistence: 0.1, // h, time for a T cell to forget its heading
  conjugateTime: 0.5, // h
  dyingTime: 1, // h a killed cell takes to disappear (display only; it counts as dead at the kill)
  dt: 1 / 60, // h
};

// Small seeded RNG (mulberry32) so a run can be replayed from its seed.
export function makeRng(seed) {
  let a = seed >>> 0;
  const uniform = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const normal = () => Math.sqrt(-2 * Math.log(1 - uniform())) * Math.cos(2 * Math.PI * uniform());
  return { uniform, normal };
}

export class Simulation {
  // data: viz/data/tmesim.json. config: { nTumor, rho, resistantFraction, modules: [class id], killGivenBound, seed }
  constructor(data, config, { growth = true } = {}) {
    this.data = data;
    this.config = config;
    this.growth = growth;
    this.rng = makeRng(config.seed);
    this.classes = data.classes;
    this.classIndex = Object.fromEntries(this.classes.map((c, i) => [c.id, i]));
    this.pool = this.classes.map((c) => data.cells.class.flatMap((id, i) => (id === c.id ? [i] : [])));

    // Well side chosen so the initial tumor cells cover `confluence` of the floor
    const R = PHYS.tumorRadius;
    this.L = Math.sqrt((config.nTumor * Math.PI * R * R) / PHYS.confluence);
    this.contact = R + PHYS.tcellRadius;
    this.gridN = Math.floor(this.L / this.contact);

    this.t = 0; // h since TILs were added
    this.released = false;
    this.nextId = 0;
    this.tumors = [];
    this.tcells = [];
    this.events = []; // {type: "bind" | "kill" | "divide", tumor, tcell?}; drained by the viewer
    this.pBind = 0;
    this.contacts = 0; // contacts counted since the start (or since calibrate() reset it)
    this.contactRate = NaN; // contacts per live tumor cell per h, measured by calibrate()
    this.seedTumors();
    this.initial = this.counts();
    this.history = [{ t: 0, counts: this.initial }];
  }

  seedTumors() {
    // Class sizes: resistantFraction split evenly over the chosen modules, the rest non-targeting
    const { nTumor, resistantFraction, modules } = this.config;
    const nRes = modules.length ? Math.round(nTumor * resistantFraction) : 0;
    const sizes = new Array(this.classes.length).fill(0);
    modules.forEach((id, k) => (sizes[this.classIndex[id]] = Math.floor(nRes / modules.length) + (k < nRes % modules.length)));
    sizes[this.classIndex.S] = nTumor - nRes;

    const minGap = 2 * PHYS.tumorRadius;
    sizes.forEach((n, cls) => {
      for (let k = 0; k < n; k++) {
        let x, y;
        do {
          x = this.rng.uniform() * this.L;
          y = this.rng.uniform() * this.L;
        } while (this.tumors.some((o) => this.dist2(x, y, o.x, o.y) < minGap * minGap));
        this.addTumor(x, y, cls, this.pool[cls][Math.floor(this.rng.uniform() * this.pool[cls].length)]);
      }
    });
  }

  addTumor(x, y, cls, cell) {
    // cell: index into data.cells (the real Perturb-CITE-seq cell this agent was drawn from)
    const tumor = { id: this.nextId++, x, y, cls, cell, alive: true, diedAt: null, bornAt: this.t };
    this.tumors.push(tumor);
    return tumor;
  }

  addTcells() {
    const n = Math.round(this.config.rho * this.config.nTumor);
    for (let k = 0; k < n; k++) {
      this.tcells.push({
        id: k,
        x: this.rng.uniform() * this.L,
        y: this.rng.uniform() * this.L,
        heading: this.rng.uniform() * 2 * Math.PI,
        target: null, // tumor held in a conjugate
        until: 0, // h, end of the conjugate
        last: null, // tumor touched on the previous step (a contact is counted once)
      });
    }
  }

  release() {
    // Add TILs at E = rho * T0 and set pBind so the mean hazard matches kappa * rho (sensitive cells)
    this.calibrate();
    this.addTcells();
    this.released = true;
  }

  calibrate(hours = 4) {
    // Contact rate c (per live tumor cell per h) from a probe run of the same set-up with binding and growth off.
    // Hazard of a sensitive cell = c * pBind * killGivenBound = kappa * rho  ->  pBind.
    const probe = new Simulation(this.data, { ...this.config, seed: this.config.seed + 1 }, { growth: false });
    probe.addTcells();
    probe.released = true;
    probe.run(0.25); // let T cells forget their uniform start
    probe.contacts = 0;
    probe.run(hours);
    this.contactRate = probe.contacts / (probe.liveTumors().length * hours);
    const { kappa } = this.data.params;
    this.pBind = killHazard({ kappa, rho: this.config.rho, p: 0 }) / (this.contactRate * this.config.killGivenBound);
    if (this.pBind > 1) throw new Error(`pBind = ${this.pBind.toFixed(2)} > 1: too few contacts for the fitted kappa`);
  }

  run(hours) {
    const steps = Math.round(hours / PHYS.dt);
    for (let k = 0; k < steps; k++) this.step();
  }

  step() {
    const dt = PHYS.dt;
    this.t += dt;
    if (this.growth) this.divide(dt);
    this.tumors = this.tumors.filter((o) => o.alive || this.t - o.diedAt < PHYS.dyingTime);
    const grid = this.buildGrid();
    const sigma = Math.sqrt((2 / PHYS.persistence) * dt); // rotational diffusion of the heading
    const { killGivenBound } = this.config;

    for (const c of this.tcells) {
      if (c.target) {
        if (this.t < c.until) continue;
        if (c.target.alive && this.rng.uniform() < killGivenBound) this.kill(c.target, c);
        c.last = c.target; // do not re-bind the cell just let go
        c.target = null;
        c.heading = this.rng.uniform() * 2 * Math.PI;
        continue;
      }
      c.heading += sigma * this.rng.normal();
      c.x = this.wrap(c.x + PHYS.tcellSpeed * dt * Math.cos(c.heading));
      c.y = this.wrap(c.y + PHYS.tcellSpeed * dt * Math.sin(c.heading));

      const touched = this.nearestTumor(grid, c.x, c.y);
      if (touched !== c.last && touched) {
        this.contacts++;
        const p = this.classes[touched.cls].p;
        if (this.rng.uniform() < this.pBind * (1 + p)) this.bind(c, touched);
      }
      c.last = touched;
    }
    this.record();
  }

  divide(dt) {
    // Net growth r as division with probability r*dt per step; the daughter sits next to its mother
    const { r } = this.data.params;
    for (const o of this.liveTumors()) {
      if (this.rng.uniform() >= r * dt) continue;
      const a = this.rng.uniform() * 2 * Math.PI;
      const d = 2 * PHYS.tumorRadius;
      const kid = this.addTumor(this.wrap(o.x + d * Math.cos(a)), this.wrap(o.y + d * Math.sin(a)), o.cls, o.cell);
      this.events.push({ type: "divide", tumor: kid, parent: o });
    }
  }

  bind(c, tumor) {
    c.target = tumor;
    c.until = this.t + PHYS.conjugateTime;
    // Park the T cell on the tumor cell's rim, on the side it came from
    const dx = this.delta(c.x, tumor.x), dy = this.delta(c.y, tumor.y);
    const n = Math.hypot(dx, dy) || 1;
    c.x = this.wrap(tumor.x + (dx / n) * this.contact);
    c.y = this.wrap(tumor.y + (dy / n) * this.contact);
    this.events.push({ type: "bind", tumor, tcell: c });
  }

  kill(tumor, c) {
    tumor.alive = false;
    tumor.diedAt = this.t;
    this.events.push({ type: "kill", tumor, tcell: c });
  }

  record() {
    // Counts every 0.25 h for the plot
    if (this.t - this.history[this.history.length - 1].t >= 0.25 - 1e-9) this.history.push({ t: this.t, counts: this.counts() });
  }

  counts() {
    // Live tumor cells per class id
    const n = Object.fromEntries(this.classes.map((c) => [c.id, 0]));
    for (const o of this.tumors) if (o.alive) n[this.classes[o.cls].id]++;
    return n;
  }

  liveTumors() {
    return this.tumors.filter((o) => o.alive);
  }

  buildGrid() {
    // Live tumor cells binned into contact-sized squares, so each T cell checks only its 3x3 neighbourhood
    const grid = new Map();
    const s = this.L / this.gridN;
    for (const o of this.liveTumors()) {
      const key = (Math.floor(o.x / s) % this.gridN) + this.gridN * (Math.floor(o.y / s) % this.gridN);
      if (!grid.has(key)) grid.set(key, []);
      grid.get(key).push(o);
    }
    return grid;
  }

  nearestTumor(grid, x, y) {
    // Closest live tumor cell within contact distance of (x, y), or null
    const n = this.gridN, s = this.L / n;
    const ix = Math.floor(x / s), iy = Math.floor(y / s);
    let best = null, bestD2 = this.contact * this.contact;
    for (let dx = -1; dx <= 1; dx++) {
      for (let dy = -1; dy <= 1; dy++) {
        const cell = grid.get(((ix + dx + n) % n) + n * ((iy + dy + n) % n));
        if (!cell) continue;
        for (const o of cell) {
          const d2 = this.dist2(x, y, o.x, o.y);
          if (d2 < bestD2) [best, bestD2] = [o, d2];
        }
      }
    }
    return best;
  }

  // Periodic well: positions wrap, distances use the nearest image
  wrap(v) {
    return ((v % this.L) + this.L) % this.L;
  }
  delta(a, b) {
    const d = a - b;
    return d - this.L * Math.round(d / this.L);
  }
  dist2(x1, y1, x2, y2) {
    const dx = this.delta(x1, x2), dy = this.delta(y1, y2);
    return dx * dx + dy * dy;
  }
}
