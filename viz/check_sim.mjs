// Does the agent simulation reproduce M0/M1 on average? Run from the repo root: node viz/check_sim.mjs
// For each TIL:tumor ratio, several seeds of 48 h in the 3D cube; compares live cells per class at 48 h with the exact solution.
import { readFileSync } from "node:fs";
import { Simulation } from "./js/sim.js";
import { expectedCount } from "./js/model.js";

const data = JSON.parse(readFileSync(new URL("./data/tmesim.json", import.meta.url)));
const { r, kappa } = data.params;
const SEEDS = [1, 2, 3, 4], HOURS = 48;

for (const rho of [1, 2, 4]) {
  const sim0 = [], ode = {}, obs = {};
  for (const seed of SEEDS) {
    const sim = new Simulation(data, { nTumor: 1000, rho, resistantFraction: 0.5, modules: ["JAKSTAT", "M2", "M3", "M6"], killGivenBound: 0.5, seed });
    sim.release();
    sim.run(HOURS);
    sim0.push(`c/rho=${(sim.contactRate / rho).toFixed(2)} pBind=${sim.pBind.toFixed(4)}`);
    for (const c of data.classes) {
      ode[c.id] = (ode[c.id] || 0) + expectedCount(sim.initial[c.id], HOURS, { r, kappa, rho, p: c.p });
      obs[c.id] = (obs[c.id] || 0) + sim.counts()[c.id];
    }
  }
  console.log(`rho=${rho}  ${sim0[0]}`);
  for (const c of data.classes) console.log(`  ${c.id.padEnd(8)} p=${c.p.toFixed(2)}  sim ${obs[c.id]}  M1 ${ode[c.id].toFixed(0)}  sim/M1 ${(obs[c.id] / ode[c.id]).toFixed(3)}`);
}
