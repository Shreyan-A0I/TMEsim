// Wires the page: set-up controls -> Simulation (sim.js) -> well view, live plot, cell inspector and close-up.
import { Simulation, PHYS } from "./sim.js";
import { killHazard } from "./model.js";
import { WellView } from "./well.js";
import { Plot, T_MAX } from "./plot.js";
import { SynapseView } from "./synapse.js";
import { CLASS_COLOR } from "./palette.js";

const $ = (id) => document.getElementById(id);
const data = await (await fetch("data/tmesim.json")).json();
const classById = Object.fromEntries(data.classes.map((c) => [c.id, c]));
const fold = (v) => `${v.toFixed(2)}×`;
const classLabel = (c) => (c.id === "S" ? c.label : `${c.label} · ${c.knockouts.join(", ")}`);

// What the close-up shows per class, with the measured averages (relative to non-targeting cells, IFNγ arm)
const CAPTIONS = {
  S: () => "Non-targeting guide. IFNγ signals through JAK/STAT and raises MHC-I; the TCR recognises peptide–HLA-A, CD2–CD58 holds the contact, and the T cell kills.",
  JAKSTAT: (l) => `JAK/STAT knockout: IFNγ binds IFNGR1 but the signal stops at the receptor. Measured: IFNγ-response genes ${fold(l.ifn)}, surface PD-L1 ${fold(l.pdl1)}, surface MHC-I ${fold(l.mhc)}.`,
  M2: (l) => `CD58 knockout: CD2 on the T cell has no partner, so the contact does not hold. Measured surface CD58 ${fold(l.cd58)}.`,
  M3: (l) => `HLA-A knockout: no HLA-A under the TCR; the remaining MHC-I (grey) are other alleles that this HLA-A*02-restricted TCR (1AO7) does not see. Measured HLA-A RNA ${fold(l.hlaa)}, surface MHC-I ${fold(l.mhc)}.`,
  M6: (l) => `B2M knockout: MHC-I heavy chains need B2M to reach the surface. Measured B2M RNA ${fold(l.b2m)}, surface MHC-I ${fold(l.mhc)}.`,
};
const STAGES = ["IFNγ signal", "T cell approaches", "Engagement", "Outcome"];

// ---- set-up controls ----
const modulesBox = $("modules");
modulesBox.innerHTML = data.classes
  .filter((c) => c.id !== "S")
  .map((c) => `<label class="chip"><input type="checkbox" value="${c.id}" checked><i style="background:${CLASS_COLOR[c.id]}"></i>${classLabel(c)}</label>`)
  .join("");
const bindOutput = (id, fmt) => {
  const update = () => ($(`${id}-out`).textContent = fmt(+$(id).value));
  $(id).addEventListener("input", update);
  update();
};
bindOutput("n-tumor", (v) => v);
bindOutput("res-frac", (v) => `${Math.round(v * 100)}%`);
bindOutput("kill-bound", (v) => v.toFixed(2));
bindOutput("speed", (v) => `${v} h/s`);

function readConfig() {
  return {
    nTumor: +$("n-tumor").value,
    rho: +$("rho").querySelector(".on").dataset.rho,
    resistantFraction: +$("res-frac").value,
    modules: [...modulesBox.querySelectorAll("input:checked")].map((i) => i.value),
    killGivenBound: +$("kill-bound").value,
    seed: Math.floor(Math.random() * 1e9),
  };
}

// ---- views ----
const well = new WellView($("well"), (tumor) => selectCell(tumor));
const plot = new Plot($("plot"), $("plot-tip"));
const synapse = new SynapseView($("synapse"), $("synapse-legend"));
let sim, running = false, acc = 0, selected = null, shownClass = null;

function reset() {
  sim = new Simulation(data, readConfig());
  well.setSimulation(sim);
  running = false;
  acc = 0;
  selectCell(null);
  $("release").disabled = false;
  $("release").textContent = "Release TILs";
  $("pause").disabled = true;
  $("hint").hidden = false;
  drawLegend();
  $("calib").textContent = `Seed ${sim.config.seed}. Cube ${Math.round(sim.L)} µm wide, ${sim.tumors.length} tumor cells; ${Math.round(sim.config.rho * sim.config.nTumor)} TILs at ${sim.config.rho}:1. Press Release TILs.`;
}

function release() {
  sim.release();
  well.markRelease();
  running = true;
  $("release").disabled = true;
  $("pause").disabled = false;
  $("hint").hidden = true;
  const { kappa } = data.params;
  $("calib").innerHTML =
    `${sim.tcells.length} TILs (${sim.config.rho}:1). Contacts: <b>${sim.contactRate.toFixed(2)}</b> per tumor cell per h ` +
    `(${(sim.contactRate / sim.config.rho).toFixed(2)} per unit ρ). Calibrated P(bind) = <b>${sim.pBind.toFixed(4)}</b> × (1 + p), ` +
    `P(kill | bound) = ${sim.config.killGivenBound}, so a non-targeting cell is killed at κρ = ${killHazard({ kappa, rho: sim.config.rho, p: 0 }).toFixed(4)} h⁻¹ (M0).`;
}

function drawLegend() {
  const present = data.classes.filter((c) => sim.initial[c.id] > 0);
  $("legend").innerHTML =
    present
      .map((c) => `<button class="leg" data-id="${c.id}"><i style="background:${CLASS_COLOR[c.id]}"></i>${classLabel(c)}<span>p = ${c.p.toFixed(2)} · n₀ = ${sim.initial[c.id]}</span></button>`)
      .join("") + `<span class="leg ref"><i class="dots"></i>no TILs, e<sup>rt</sup></span>`;
  $("legend").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => showClass(classById[b.dataset.id])));
}

function selectCell(tumor) {
  selected = tumor;
  well.select(tumor);
  $("cell").hidden = !tumor;
  if (!tumor) return;
  const c = sim.classes[tumor.cls];
  const levels = data.cells.levels[tumor.cell];
  $("cell-title").innerHTML = `<i style="background:${CLASS_COLOR[c.id]}"></i>${classLabel(c)}`;
  $("cell-guide").textContent = `guide ${data.cells.guide[tumor.cell]} · ${data.cells.name[tumor.cell]} (IFNγ arm)` + (tumor.bornAt > 0 ? ` · daughter born at ${tumor.bornAt.toFixed(1)} h` : "");
  $("cell-levels").innerHTML = data.features
    .map((f, k) => {
      const v = levels[k], mean = c.mean_level[f.key];
      return `<div class="lvl"><span>${f.label}</span><div class="bar"><b style="width:${Math.min(100, (v / 2.5) * 100)}%;background:${CLASS_COLOR[c.id]}"></b><u style="left:${Math.min(100, (mean / 2.5) * 100)}%"></u><em style="left:40%"></em></div><span>${fold(v)}</span></div>`;
    })
    .join("");
  showClass(c);
}

async function showClass(c) {
  if (shownClass === c) return;
  shownClass = c;
  $("closeup-title").innerHTML = `<i style="background:${CLASS_COLOR[c.id]}"></i>${classLabel(c)}`;
  $("closeup-caption").textContent = `${CAPTIONS[c.id](c.mean_level)} M1: killed at ${(1 + c.p).toFixed(2)}× the non-targeting rate (p = ${c.p.toFixed(2)}).`;
  $("closeup-status").textContent = "Loading structures from RCSB…";
  try {
    await synapse.show(c, c.mean_level);
    $("closeup-status").textContent = "";
  } catch (err) {
    $("closeup-status").textContent = `Could not load PDB structures (${err.message}).`;
  }
}

function updateStatus() {
  const live = sim.tumors.filter((o) => o.alive).length;
  const bound = sim.tcells.filter((t) => t.target).length;
  $("hud").innerHTML = `<b>${sim.t.toFixed(1)} h</b><span>${live} tumor cells</span><span>${sim.tcells.length} TILs · ${bound} in contact</span>`;
  if (selected) {
    const held = sim.tcells.some((t) => t.target === selected);
    $("cell-status").textContent = !selected.alive ? `killed at ${selected.diedAt.toFixed(1)} h` : held ? "held by a T cell" : "alive";
    $("cell-status").className = !selected.alive ? "status dead" : held ? "status held" : "status";
  }
}

// ---- loop: advance the simulation by speed (h/s) x real time, in fixed steps of PHYS.dt ----
let last = performance.now();
function frame(now) {
  const dtReal = Math.min(0.1, (now - last) / 1000);
  last = now;
  if (running) {
    acc += +$("speed").value * dtReal;
    while (acc >= PHYS.dt && sim.t < T_MAX) {
      well.remember();
      sim.step();
      acc -= PHYS.dt;
    }
    if (sim.t >= T_MAX - 1e-9) {
      running = false;
      $("pause").disabled = true;
      $("release").textContent = `Done (${T_MAX} h)`;
    }
  }
  well.frame(running ? Math.min(1, acc / PHYS.dt) : 1);
  plot.draw(sim, data.classes.filter((c) => sim.initial[c.id] > 0).map((c) => c.id));
  updateStatus();
  const stage = synapse.frame();
  if (stage !== null) $("closeup-stages").innerHTML = STAGES.map((s, i) => `<span class="${i === stage ? "on" : ""}">${s}</span>`).join("");
  requestAnimationFrame(frame);
}

$("reset").addEventListener("click", reset);
// Changing the TIL pressure starts a new well at that ratio (E is fixed for a run, as in M0/M1)
$("rho").querySelectorAll("button").forEach((b) =>
  b.addEventListener("click", () => {
    $("rho").querySelectorAll("button").forEach((o) => o.classList.toggle("on", o === b));
    reset();
  })
);
$("release").addEventListener("click", release);
$("pause").addEventListener("click", () => {
  running = !running;
  $("pause").textContent = running ? "Pause" : "Resume";
});
$("params").textContent = `r = ${data.params.r.toFixed(4)} h⁻¹ · κ = ${data.params.kappa.toFixed(4)} h⁻¹ (from TMEsim_baseline.ipynb)`;
reset();
showClass(classById.S);
requestAnimationFrame(frame);
