// Close-up of one T cell–tumor cell contact for the selected cell's class, drawn from real crystal structures
// (RCSB files saved in viz/data/pdb/; one sphere per heavy atom). Units: Å. Tumor membrane at y = 0, T cell above.
// The loop is a schematic of the mechanism each knockout removes; the numbers in the caption are data/M1.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { CLASS_COLOR, TCELL, KILL } from "./palette.js";

// role: which side it sits on and its colour. Roles are read from each file's COMPND names (see roleOf).
const ROLES = {
  tcr: { side: "T", color: "#5fd3c6", label: "TCR α/β (T cell)" },
  hla: { side: "tumor", color: "#f29b55", label: "HLA-A*02 heavy chain" },
  b2m: { side: "tumor", color: "#f6d06f", label: "β2-microglobulin (B2M)" },
  peptide: { side: "tumor", color: "#ff5a5a", label: "peptide antigen" },
  cd2: { side: "T", color: "#b79cf2", label: "CD2 (T cell)" },
  cd58: { side: "tumor", color: "#66d17a", label: "CD58" },
  ifng: { side: "T", color: "#7cc4ff", label: "IFNγ (from T cell)" },
  ifngr: { side: "tumor", color: "#9a7cf0", label: "IFNGR1" },
};
// One complex per file; perMolecule = chains kept per molecule (IFNγ is a dimer bound by two receptors)
const STRUCTURES = {
  tcr: { pdb: "1AO7", note: "A6 TCR + HLA-A*02:01/Tax + β2m", perMolecule: 1 },
  adhesion: { pdb: "1QA9", note: "CD2–CD58 adhesion domains", perMolecule: 1 },
  ifn: { pdb: "1FG9", note: "IFNγ dimer + IFNGR1", perMolecule: 2 },
};

function roleOf(name) {
  const n = name.toUpperCase();
  if (/T[- ]CELL RECEPTOR|TCR/.test(n)) return "tcr";
  if (/MICROGLOBULIN/.test(n)) return "b2m";
  if (/HLA|HISTOCOMPATIBILITY|MHC/.test(n)) return "hla";
  if (/RECEPTOR/.test(n) && /INTERFERON/.test(n)) return "ifngr";
  if (/INTERFERON/.test(n)) return "ifng";
  if (/CD58|LFA-?3|FUNCTION[- ]ASSOCIATED ANTIGEN 3/.test(n)) return "cd58";
  if (/CD2\b|T11/.test(n)) return "cd2";
  if (/PEPTIDE|TAX/.test(n)) return "peptide";
  return null;
}

function parsePdb(text) {
  // Returns { chains: {id: [[x,y,z], ...]}, molecules: [{name, chains: [id]}] }; heavy atoms of the first model,
  // altLoc blank or A; HETATM (water, sugars, ions) skipped.
  const chains = {}, molecules = [];
  let compnd = "";
  for (const line of text.split("\n")) {
    const rec = line.slice(0, 6);
    if (rec === "COMPND") compnd += line.slice(10, 80).trim() + " ";
    if (rec === "ENDMDL") break;
    if (rec !== "ATOM  ") continue;
    const alt = line[16], el = line.slice(76, 78).trim();
    if ((alt !== " " && alt !== "A") || el === "H") continue;
    (chains[line[21]] ||= []).push([+line.slice(30, 38), +line.slice(38, 46), +line.slice(46, 54)]);
  }
  let mol = null;
  for (const field of compnd.split(";")) {
    const [key, ...rest] = field.split(":");
    const value = rest.join(":").trim();
    if (key.trim() === "MOL_ID") molecules.push((mol = { name: "", chains: [] }));
    if (key.trim() === "MOLECULE" && mol) mol.name = value;
    if (key.trim() === "CHAIN" && mol) mol.chains = value.split(",").map((s) => s.trim()).filter((c) => chains[c]);
  }
  return { chains, molecules };
}

const centroid = (pts) => pts.reduce((a, p) => [a[0] + p[0], a[1] + p[1], a[2] + p[2]], [0, 0, 0]).map((v) => v / pts.length);
const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

function oneComplex(parsed, perMolecule) {
  // Crystal files can hold several copies; keep, per molecule, the chain(s) nearest the complex built so far.
  // Returns [{role, atoms}] in the file's coordinates.
  const kept = [];
  for (const m of parsed.molecules) {
    const role = roleOf(m.name);
    if (!role) {
      console.warn(`synapse: skipping "${m.name}"`);
      continue;
    }
    const anchor = kept.length ? centroid(kept.flatMap((k) => k.atoms)) : null;
    const ranked = m.chains.map((c) => parsed.chains[c]).sort((a, b) => (anchor ? dist(centroid(a), anchor) - dist(centroid(b), anchor) : 0));
    for (const atoms of ranked.slice(0, perMolecule)) kept.push({ role, atoms });
  }
  return kept;
}

function align(parts) {
  // Rotate so the T-cell side points up (+y) from the tumor side, then put the tumor side's lowest atom on y = 0
  // and its centre on x = z = 0. Returns parts with aligned atoms.
  const side = (s) => parts.filter((p) => ROLES[p.role].side === s).flatMap((p) => p.atoms);
  const [t, u] = [centroid(side("tumor")), centroid(side("T"))];
  const up = new THREE.Vector3(u[0] - t[0], u[1] - t[1], u[2] - t[2]).normalize();
  const q = new THREE.Quaternion().setFromUnitVectors(up, new THREE.Vector3(0, 1, 0));
  const v = new THREE.Vector3();
  const rotated = parts.map((p) => ({ role: p.role, atoms: p.atoms.map((a) => v.set(a[0] - t[0], a[1] - t[1], a[2] - t[2]).applyQuaternion(q).toArray()) }));
  const tumorAtoms = rotated.filter((p) => ROLES[p.role].side === "tumor").flatMap((p) => p.atoms);
  const yMin = Math.min(...tumorAtoms.map((a) => a[1]));
  const c = centroid(tumorAtoms);
  rotated.forEach((p) => p.atoms.forEach((a) => ((a[0] -= c[0]), (a[1] -= yMin), (a[2] -= c[2]))));
  return rotated;
}

const ATOM = new THREE.IcosahedronGeometry(1.8, 1);
const ATOM_MATERIAL = new THREE.MeshStandardMaterial({ roughness: 0.6 });

function atomsMesh(parts, tint = null) {
  // parts: [{role, atoms}] -> one InstancedMesh, coloured by role (or all `tint`)
  const atoms = parts.flatMap((p) => p.atoms.map((a) => [a, tint || ROLES[p.role].color]));
  const mesh = new THREE.InstancedMesh(ATOM, ATOM_MATERIAL, atoms.length);
  const m = new THREE.Matrix4(), c = new THREE.Color();
  atoms.forEach(([a, hex], i) => {
    mesh.setMatrixAt(i, m.makeTranslation(a[0], a[1], a[2]));
    mesh.setColorAt(i, c.set(hex));
  });
  return mesh;
}

const top = (parts) => Math.max(...parts.flatMap((p) => p.atoms.map((a) => a[1])));
const bottom = (parts) => Math.min(...parts.flatMap((p) => p.atoms.map((a) => a[1])));

// What each class removes (schematic). signal: IFNγ–JAK/STAT reaches the nucleus; site: an MHC-I the TCR
// recognises sits under it; otherHla: remaining MHC-I copies are other alleles (grey); cd58: CD2 has a partner.
const SCENARIO = {
  S: { signal: true, site: true, cd58: true },
  JAKSTAT: { signal: false, site: true, cd58: true },
  M2: { signal: true, site: true, cd58: false },
  M3: { signal: true, site: false, cd58: true, otherHla: true },
  M6: { signal: true, site: false, cd58: true },
};
const MHC_SPOTS = [[0, 0], [-30, 120], [100, -110], [-130, -105], [160, 115], [-200, 120]]; // Å; spot 0 is under the TCR
const MHC_PER_LEVEL = 4; // copies drawn for a cell at the non-targeting mean
const PERIOD = 12; // s per loop
const clamp01 = (x) => Math.min(1, Math.max(0, x));
const ease = (x) => (x = clamp01(x)) * x * (3 - 2 * x);

export class SynapseView {
  constructor(container, legend) {
    this.container = container;
    this.legend = legend;
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    container.appendChild(this.renderer.domElement);
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(38, 1, 1, 5000);
    this.camera.position.set(290, 250, 470);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.target.set(0, 70, 0);
    this.controls.enableDamping = true;
    this.scene.add(new THREE.HemisphereLight("#eef3ff", "#20181a", 1.2));
    const sun = new THREE.DirectionalLight("#ffffff", 1.4);
    sun.position.set(1, 2, 1.5);
    this.scene.add(sun);
    this.clock = new THREE.Clock();
    this.root = new THREE.Group();
    this.scene.add(this.root);
    new ResizeObserver(() => this.resize()).observe(container);
    this.loading = null;
    this.legend.innerHTML = Object.values(ROLES).map((r) => `<span><i style="background:${r.color}"></i>${r.label}</span>`).join("");
  }

  load() {
    // Load and align the three structures once (local copies of files.rcsb.org/download/<ID>.pdb)
    this.loading ||= Promise.all(
      Object.entries(STRUCTURES).map(async ([key, s]) => {
        const res = await fetch(`data/pdb/${s.pdb}.pdb`);
        if (!res.ok) throw new Error(`${s.pdb}: HTTP ${res.status}`);
        return [key, align(oneComplex(parsePdb(await res.text()), s.perMolecule))];
      })
    ).then((entries) => (this.parts = Object.fromEntries(entries)));
    return this.loading;
  }

  async show(cls, meanLevel) {
    // cls: class object from tmesim.json; meanLevel: its mean RNA/protein levels relative to non-targeting
    this.cls = cls;
    await this.load();
    this.build(cls, meanLevel);
  }

  build(cls, level) {
    this.root.clear();
    const sc = SCENARIO[cls.id], P = this.parts;
    const pick = (parts, roles) => parts.filter((p) => roles.includes(p.role));

    // Docked membrane gap = top of the TCR in the crystal pose of TCR–pMHC
    const tcr = pick(P.tcr, ["tcr"]), pmhc = pick(P.tcr, ["hla", "b2m", "peptide"]);
    this.gap = top(tcr) + 4;

    const membrane = (color, opacity) =>
      new THREE.Mesh(new THREE.BoxGeometry(480, 30, 340), new THREE.MeshStandardMaterial({ color, transparent: true, opacity, roughness: 0.9, depthWrite: false }));
    this.tumorMembrane = membrane(CLASS_COLOR[cls.id], 0.35);
    this.tumorMembrane.position.y = -15;
    this.tMembrane = membrane(TCELL, 0.22);
    this.tSide = new THREE.Group(); // everything attached to the T cell; moved as one by the timeline
    this.tSide.add(this.tMembrane);
    this.tMembrane.position.y = this.gap + 15;
    this.root.add(this.tumorMembrane, this.tSide);

    // MHC-I copies: count from the class's measured surface MHC-I; spot 0 (under the TCR) only if the TCR has a partner
    const copies = Math.round(MHC_PER_LEVEL * level.mhc);
    const first = sc.site ? 0 : 1;
    this.mhc = MHC_SPOTS.slice(first, first + copies).map(([x, z], k) => {
      const mesh = atomsMesh(pmhc, sc.otherHla ? "#7d8592" : null);
      mesh.position.set(x, 0, z);
      mesh.userData.atSite = first + k === 0;
      if (!mesh.userData.atSite) mesh.rotation.y = (first + k) * 1.7;
      this.root.add(mesh);
      return mesh;
    });

    const tcrMesh = atomsMesh(tcr);
    this.tSide.add(tcrMesh); // crystal pose relative to spot 0 when the gap is docked

    // CD2–CD58 (only the adhesion domains are in 1QA9): centred in the gap, stalks stand in for the rest
    const cd2 = pick(P.adhesion, ["cd2"]), cd58 = pick(P.adhesion, ["cd58"]);
    const lift = (this.gap - top(P.adhesion)) / 2;
    const at = new THREE.Vector3(140, 0, -20);
    const stalk = (y0, y1, color) => {
      const m = new THREE.Mesh(new THREE.CylinderGeometry(3, 3, Math.max(1, y1 - y0)), new THREE.MeshStandardMaterial({ color }));
      m.position.set(0, (y0 + y1) / 2, 0);
      return m;
    };
    if (sc.cd58) {
      const g = new THREE.Group().add(atomsMesh(cd58), stalk(0, bottom(cd58) + lift, ROLES.cd58.color));
      g.children[0].position.y = lift;
      g.position.copy(at);
      this.root.add(g);
    }
    const cd2Group = new THREE.Group().add(atomsMesh(cd2), stalk(top(cd2) + lift, this.gap, ROLES.cd2.color));
    cd2Group.children[0].position.y = lift;
    cd2Group.position.copy(at);
    this.tSide.add(cd2Group);

    // IFNγ–IFNGR1: receptors on the tumor membrane; the dimer falls from the T cell onto them
    const ifngr = atomsMesh(pick(P.ifn, ["ifngr"]));
    this.ifng = atomsMesh(pick(P.ifn, ["ifng"]));
    this.ifnAt = new THREE.Vector3(-170, 0, 10);
    ifngr.position.copy(this.ifnAt);
    this.ifng.position.copy(this.ifnAt);
    this.root.add(ifngr, this.ifng);

    // Signal pulse into the cell, and granules (perforin/granzyme) for the kill
    this.pulse = new THREE.Mesh(new THREE.SphereGeometry(7, 16, 12), new THREE.MeshBasicMaterial({ color: "#9fe3ff" }));
    this.granules = Array.from({ length: 8 }, (_, i) => {
      const g = new THREE.Mesh(new THREE.SphereGeometry(4, 10, 8), new THREE.MeshBasicMaterial({ color: KILL }));
      g.userData.offset = [Math.cos(i * 2.4) * 18, Math.sin(i * 2.4) * 18];
      this.tSide.add(g);
      return g;
    });
    this.root.add(this.pulse);
    this.scenario = sc;
    this.strength = 1 + cls.p; // M1: killing rate relative to non-targeting
    this.clock.start();
  }

  timeline(u) {
    // u in [0, 1): 0–0.3 IFNγ signal, 0.3–0.55 T cell approaches, 0.55–0.75 engagement, 0.75–1 outcome
    const sc = this.scenario;
    // IFNγ: falls 0–0.15, pulse runs 0.15–0.3 (stops at the receptor if JAK/STAT is lost)
    this.ifng.position.y = this.gap * (1 - ease(u / 0.15));
    const pu = clamp01((u - 0.15) / 0.15);
    const pulseDepth = sc.signal ? -140 * pu : -18 * Math.min(1, pu * 3);
    this.pulse.position.set(this.ifnAt.x, pulseDepth, this.ifnAt.z);
    this.pulse.visible = u > 0.15 && u < 0.32;
    this.pulse.material.color.set(sc.signal ? "#9fe3ff" : KILL);
    // MHC-I copies other than the TCR's site come up once the signal arrives (IFNγ raises MHC-I)
    for (const m of this.mhc) if (!m.userData.atSite) m.scale.setScalar(sc.signal ? Math.max(1e-3, ease((u - 0.25) / 0.08)) : 1);

    // T cell height: approach, then hold at the docked gap if CD2 finds CD58, else hover; leave unless recognised
    const engaged = sc.site && sc.cd58;
    let y = 160 * (1 - ease((u - 0.3) / 0.25));
    if (!sc.cd58) y = Math.max(y, 22 + 6 * Math.sin(u * 40));
    if (!engaged) y += 170 * ease((u - 0.8) / 0.2);
    this.tSide.position.y = y;

    // Outcome: granules cross the synapse; amount scales with M1's relative killing rate (1 + p)
    const gu = clamp01((u - 0.72) / 0.12);
    this.granules.forEach((g, i) => {
      g.visible = engaged && i < Math.round(8 * this.strength) && gu > 0 && gu < 1;
      g.position.set(g.userData.offset[0] + 25, this.gap - gu * (this.gap - 10), g.userData.offset[1] + 25);
    });
    const hit = engaged ? clamp01(1 - Math.abs(u - 0.88) / 0.08) * this.strength : 0;
    this.tumorMembrane.material.color.set(CLASS_COLOR[this.cls.id]).lerp(new THREE.Color(KILL), hit);
    return u < 0.3 ? 0 : u < 0.55 ? 1 : u < 0.75 ? 2 : 3;
  }

  frame() {
    if (!this.scenario) return null;
    const stage = this.timeline((this.clock.getElapsedTime() % PERIOD) / PERIOD);
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
    return stage;
  }

  resize() {
    const { clientWidth: w, clientHeight: h } = this.container;
    this.renderer.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }
}

export { STRUCTURES, ROLES };
