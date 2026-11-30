// Stochastic agent version of M1 in a cube of gel (3D, reflecting walls). No DOM: runs in the browser or Node.
// Units: µm, h. Tumor cells are fixed; T cells migrate as persistent random walkers.
// The geometry is a display choice (the paper's cells grew in wells); only the killing rates are fit to data.
//
// One T cell meeting one tumor cell:
//   contact  T cell centre comes within tumorRadius + tcellRadius of a live tumor cell; every touched cell counts
//            (nearest-only would shield cells with close neighbours and make the hazard uneven)
//   bind     with probability pBind * (1 + p), p = module's fitted value (0 for non-targeting): recognition/adhesion
//   conjugate T cell holds on for conjugateTime h
//   kill     with probability killGivenBound when the conjugate ends
// Only the product pBind * killGivenBound is set by data: it is calibrated so that the mean killing hazard per
// tumor cell equals M0/M1's kappa * rho * (1 + p) (model.js). killGivenBound itself is a free display choice.
import { killHazard } from "./model.js";

export const PHYS = {
  tumorRadius: 8, // µm, melanoma cell ~16 µm across
  tcellRadius: 4, // µm
  volumeFraction: 0.03, // of the cube filled by tumor cells at t = 0; sparse, so T cells search (mass action)
  tcellSpeed: 120, // µm/h (2 µm/min, T cells in 3D matrix)
  persistence: 0.5, // h, time for a T cell to forget its direction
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

const normalize = (v) => {
  const n = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / n, v[1] / n, v[2] / n];
};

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

    // Cube side chosen so the initial tumor cells fill `volumeFraction` of it
    const R = PHYS.tumorRadius;
    this.L = Math.cbrt((config.nTumor * (4 / 3) * Math.PI * R ** 3) / PHYS.volumeFraction);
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

    const R = PHYS.tumorRadius, minGap2 = (2 * R) ** 2;
    const inside = () => R + this.rng.uniform() * (this.L - 2 * R);
    sizes.forEach((n, cls) => {
      for (let k = 0; k < n; k++) {
        let pos;
        do pos = [inside(), inside(), inside()];
        while (this.tumors.some((o) => this.dist2(pos, o.pos) < minGap2));
        this.addTumor(pos, cls, this.pool[cls][Math.floor(this.rng.uniform() * this.pool[cls].length)]);
      }
    });
  }

  addTumor(pos, cls, cell) {
    // pos: [x, y, z] µm; cell: index into data.cells (the real Perturb-CITE-seq cell this agent was drawn from)
    const tumor = { id: this.nextId++, pos, cls, cell, alive: true, diedAt: null, bornAt: this.t };
    this.tumors.push(tumor);
    return tumor;
  }

  addTcells() {
    const n = Math.round(this.config.rho * this.config.nTumor);
    for (let k = 0; k < n; k++) {
      this.tcells.push({
        id: k,
        pos: [0, 0, 0].map(() => this.rng.uniform() * this.L),
        dir: this.randomDirection(),
        target: null, // tumor held in a conjugate
        until: 0, // h, end of the conjugate
        last: new Set(), // tumors touched on the previous step (a contact is counted once)
      });
    }
  }

  randomDirection() {
    return normalize([this.rng.normal(), this.rng.normal(), this.rng.normal()]);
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
    const sigma = Math.sqrt(dt / PHYS.persistence); // direction noise per step; correlation decays over ~persistence
    const { killGivenBound } = this.config;

    for (const c of this.tcells) {
      if (c.target) {
        if (this.t < c.until) continue;
        if (c.target.alive && this.rng.uniform() < killGivenBound) this.kill(c.target, c);
        c.last = new Set([c.target]); // do not re-bind the cell just let go
        c.target = null;
        c.dir = this.randomDirection();
        continue;
      }
      c.dir = normalize(c.dir.map((d) => d + sigma * this.rng.normal()));
      for (let k = 0; k < 3; k++) {
        c.pos[k] += PHYS.tcellSpeed * dt * c.dir[k];
        // Reflect off the cube walls
        if (c.pos[k] < 0) [c.pos[k], c.dir[k]] = [-c.pos[k], -c.dir[k]];
        if (c.pos[k] > this.L) [c.pos[k], c.dir[k]] = [2 * this.L - c.pos[k], -c.dir[k]];
      }

      const touched = this.touching(grid, c.pos);
      for (const o of touched) {
        if (c.last.has(o)) continue;
        this.contacts++;
        if (!c.target && this.rng.uniform() < this.pBind * (1 + this.classes[o.cls].p)) this.bind(c, o);
      }
      c.last = new Set(touched);
    }
    this.record();
  }

  divide(dt) {
    // Net growth r as division with probability r*dt per step; the daughter sits next to its mother, inside the cube
    const { r } = this.data.params;
    const R = PHYS.tumorRadius;
    for (const o of this.liveTumors()) {
      if (this.rng.uniform() >= r * dt) continue;
      const dir = this.randomDirection();
      const pos = o.pos.map((v, k) => Math.min(this.L - R, Math.max(R, v + 2 * R * dir[k])));
      const kid = this.addTumor(pos, o.cls, o.cell);
      this.events.push({ type: "divide", tumor: kid, parent: o });
    }
  }

  bind(c, tumor) {
    c.target = tumor;
    c.until = this.t + PHYS.conjugateTime;
    // Park the T cell on the tumor cell's surface, on the side it came from
    const u = normalize(c.pos.map((v, k) => v - tumor.pos[k]));
    c.pos = tumor.pos.map((v, k) => v + u[k] * this.contact);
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

  cellOf(pos) {
    // Grid index (ix, iy, iz) of a position; the grid has contact-sized boxes
    const s = this.L / this.gridN;
    return pos.map((v) => Math.min(this.gridN - 1, Math.max(0, Math.floor(v / s))));
  }

  buildGrid() {
    // Live tumor cells binned by box, so each T cell checks only its 3x3x3 neighbourhood
    const grid = new Map(), n = this.gridN;
    for (const o of this.liveTumors()) {
      const [i, j, k] = this.cellOf(o.pos);
      const key = i + n * (j + n * k);
      if (!grid.has(key)) grid.set(key, []);
      grid.get(key).push(o);
    }
    return grid;
  }

  touching(grid, pos) {
    // Live tumor cells within contact distance of pos
    const n = this.gridN;
    const [i, j, k] = this.cellOf(pos);
    const out = [], reach2 = this.contact * this.contact;
    for (let a = Math.max(0, i - 1); a <= Math.min(n - 1, i + 1); a++)
      for (let b = Math.max(0, j - 1); b <= Math.min(n - 1, j + 1); b++)
        for (let c = Math.max(0, k - 1); c <= Math.min(n - 1, k + 1); c++)
          for (const o of grid.get(a + n * (b + n * c)) || []) {
            if (this.dist2(pos, o.pos) < reach2) out.push(o);
          }
    return out;
  }

  dist2(p, q) {
    return (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2;
  }
}
