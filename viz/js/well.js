// 3D view of the simulation cube (three.js). Reads a Simulation each frame; never changes it.
// World units = µm, cube centred on the origin, y up. Tumor cells = spheres coloured by class, T cells = small spheres.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { PHYS } from "./sim.js";
import { CLASS_COLOR, TCELL, TCELL_BOUND, KILL } from "./palette.js";

const DROP_SECONDS = 1.6; // TILs rain into the cube after release (display only)
const BURST_SECONDS = 0.9; // kill marker

export class WellView {
  constructor(container, onPick) {
    this.container = container;
    this.onPick = onPick; // called with the clicked tumor agent (or null)
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    container.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color("#0a0e13");
    this.camera = new THREE.PerspectiveCamera(35, 1, 1, 20000);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.autoRotate = true; // slow turn until the user grabs the view
    this.controls.autoRotateSpeed = 0.35;
    this.controls.addEventListener("start", () => (this.controls.autoRotate = false));

    this.scene.add(new THREE.HemisphereLight("#dfe9ff", "#1a1410", 1.0));
    const key = new THREE.DirectionalLight("#ffffff", 1.8);
    key.position.set(0.5, 1, 0.4);
    const rim = new THREE.DirectionalLight("#7fa8ff", 0.6);
    rim.position.set(-0.6, -0.2, -1);
    this.scene.add(key, rim);

    this.classColors = Object.fromEntries(Object.entries(CLASS_COLOR).map(([id, hex]) => [id, new THREE.Color(hex)]));
    this.killColor = new THREE.Color(KILL);
    this.tmp = { m: new THREE.Matrix4(), q: new THREE.Quaternion(), p: new THREE.Vector3(), s: new THREE.Vector3(), c: new THREE.Color() };
    this.burstGeometry = new THREE.SphereGeometry(PHYS.tumorRadius * 1.1, 16, 12);
    this.bursts = []; // expanding spheres marking kills
    this.clock = new THREE.Clock();

    this.raycaster = new THREE.Raycaster();
    let down = null;
    const el = this.renderer.domElement;
    el.addEventListener("pointerdown", (e) => (down = [e.clientX, e.clientY]));
    el.addEventListener("pointerup", (e) => {
      if (down && Math.hypot(e.clientX - down[0], e.clientY - down[1]) < 5) this.pick(e);
    });
    new ResizeObserver(() => this.resize()).observe(container);
  }

  setSimulation(sim) {
    // Rebuild meshes for a new run (new cube size and agent counts)
    this.sim = sim;
    for (const obj of [this.box, this.tumorMesh, this.tcellMesh, this.marker]) if (obj) this.scene.remove(obj);
    this.bursts.forEach((b) => this.scene.remove(b.mesh));
    this.bursts = [];
    const L = sim.L, R = PHYS.tumorRadius;

    // The cube: faint edges and a barely-there volume so it reads as gel
    const edges = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(L, L, L)), new THREE.LineBasicMaterial({ color: "#3a4a5c" }));
    const gel = new THREE.Mesh(
      new THREE.BoxGeometry(L, L, L),
      new THREE.MeshBasicMaterial({ color: "#5b7a99", transparent: true, opacity: 0.04, side: THREE.BackSide, depthWrite: false })
    );
    this.box = new THREE.Group().add(edges, gel);
    this.scene.add(this.box);
    this.scene.fog = new THREE.Fog("#0a0e13", L * 1.6, L * 3.4); // far side of the cube dims, for depth

    const cap = 4 * sim.config.nTumor; // room for growth
    this.tumorMesh = new THREE.InstancedMesh(new THREE.SphereGeometry(R, 22, 16), new THREE.MeshStandardMaterial({ roughness: 0.5 }), cap);
    this.tumorMesh.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(cap * 3), 3);
    this.tumorMesh.count = 0;
    const nT = Math.max(1, Math.round(sim.config.rho * sim.config.nTumor));
    this.tcellMesh = new THREE.InstancedMesh(
      new THREE.SphereGeometry(PHYS.tcellRadius, 12, 10),
      new THREE.MeshStandardMaterial({ roughness: 0.35, emissive: "#ffffff", emissiveIntensity: 0.12 }),
      nT
    );
    this.tcellMesh.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(nT * 3), 3);
    this.tcellMesh.count = 0;
    this.scene.add(this.tumorMesh, this.tcellMesh);

    this.marker = new THREE.Mesh(
      new THREE.SphereGeometry(R * 1.9, 20, 14),
      new THREE.MeshBasicMaterial({ color: "#ffffff", wireframe: true, transparent: true, opacity: 0.55 })
    );
    this.marker.visible = false;
    this.scene.add(this.marker);
    this.selected = null;

    this.camera.position.set(L * 1.65, L * 1.1, L * 2.0);
    this.controls.target.set(0, 0, 0);
    this.controls.autoRotate = true;
    this.controls.update();
    this.releasedAt = null;
  }

  markRelease() {
    this.releasedAt = this.clock.getElapsedTime();
  }

  select(tumor) {
    this.selected = tumor;
    this.marker.visible = !!tumor;
  }

  toWorld(pos, out) {
    // Simulation coordinates (0..L) -> centred world coordinates
    const h = this.sim.L / 2;
    return out.set(pos[0] - h, pos[1] - h, pos[2] - h);
  }

  frame() {
    const dt = this.clock.getDelta();
    const now = this.clock.getElapsedTime();
    const { m, q, p, s, c } = this.tmp;
    const sim = this.sim;

    for (const e of sim.events.splice(0)) if (e.type === "kill") this.addBurst(e.tumor);

    // Tumor cells: class colour; killed cells turn red and shrink over PHYS.dyingTime; daughters swell in over 0.5 h
    sim.tumors.forEach((o, i) => {
      let scale = Math.min(1, 0.4 + (sim.t - o.bornAt) / 0.5);
      c.copy(this.classColors[sim.classes[o.cls].id]);
      if (!o.alive) {
        const age = (sim.t - o.diedAt) / PHYS.dyingTime;
        scale *= Math.max(0.05, 1 - age);
        c.lerp(this.killColor, Math.min(1, 0.6 + age));
      }
      this.tumorMesh.setMatrixAt(i, m.compose(this.toWorld(o.pos, p), q, s.setScalar(scale)));
      this.tumorMesh.setColorAt(i, c);
    });
    this.tumorMesh.count = sim.tumors.length;
    this.tumorMesh.instanceMatrix.needsUpdate = true;
    this.tumorMesh.instanceColor.needsUpdate = true;

    // T cells: rain in from above after release; cells in a conjugate glow yellow and swell slightly
    const drop = this.releasedAt === null ? 1 : Math.min(1, (now - this.releasedAt) / DROP_SECONDS);
    const fall = (1 - drop) ** 2 * sim.L * 1.2;
    sim.tcells.forEach((t, i) => {
      this.toWorld(t.pos, p);
      p.y += fall * (1 + (t.id % 5) * 0.15);
      this.tcellMesh.setMatrixAt(i, m.compose(p, q, s.setScalar(t.target ? 1.35 : 1)));
      this.tcellMesh.setColorAt(i, c.set(t.target ? TCELL_BOUND : TCELL));
    });
    this.tcellMesh.count = sim.tcells.length;
    this.tcellMesh.instanceMatrix.needsUpdate = true;
    this.tcellMesh.instanceColor.needsUpdate = true;

    for (const b of this.bursts) {
      b.left -= dt;
      const u = 1 - b.left / BURST_SECONDS;
      b.mesh.scale.setScalar(1 + 2.5 * u);
      b.mesh.material.opacity = 0.55 * (1 - u);
    }
    this.bursts = this.bursts.filter((b) => (b.left > 0 ? true : (this.scene.remove(b.mesh), false)));

    if (this.selected) {
      this.toWorld(this.selected.pos, this.marker.position);
      this.marker.rotation.y += dt * 0.8;
      this.marker.visible = sim.tumors.includes(this.selected);
    }

    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }

  addBurst(tumor) {
    const mesh = new THREE.Mesh(this.burstGeometry, new THREE.MeshBasicMaterial({ color: KILL, transparent: true, depthWrite: false }));
    this.toWorld(tumor.pos, mesh.position);
    this.scene.add(mesh);
    this.bursts.push({ mesh, left: BURST_SECONDS });
  }

  pick(e) {
    const rect = this.renderer.domElement.getBoundingClientRect();
    const ndc = new THREE.Vector2(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1);
    this.raycaster.setFromCamera(ndc, this.camera);
    this.tumorMesh.computeBoundingSphere(); // instances change between frames
    const hit = this.raycaster.intersectObject(this.tumorMesh)[0];
    const tumor = hit ? this.sim.tumors[hit.instanceId] : null;
    this.select(tumor);
    this.onPick(tumor);
  }

  resize() {
    const { clientWidth: w, clientHeight: h } = this.container;
    this.renderer.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }
}
