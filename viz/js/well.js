// 3D view of the well floor (three.js). Reads a Simulation each frame; never changes it.
// World units = µm; floor is the x-z plane, y is up. Tumor cells = flattened domes, T cells = small spheres.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { PHYS } from "./sim.js";
import { CLASS_COLOR, TCELL, TCELL_BOUND, KILL } from "./palette.js";

const DOME = 0.55; // tumor cell height / width (adherent cells are flat)
const DROP_SECONDS = 1.2; // TILs fall onto the floor after release (display only)
const FLASH_SECONDS = 0.8;

export class WellView {
  constructor(container, onPick) {
    this.container = container;
    this.onPick = onPick; // called with the clicked tumor agent (or null)
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    container.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color("#0a0e13");
    this.scene.fog = new THREE.Fog("#0a0e13", 1500, 5000);
    this.camera = new THREE.PerspectiveCamera(40, 1, 1, 20000);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.maxPolarAngle = Math.PI * 0.48;

    this.scene.add(new THREE.HemisphereLight("#dfe9ff", "#1a1410", 1.1));
    const sun = new THREE.DirectionalLight("#ffffff", 1.6);
    sun.position.set(0.4, 1, 0.3);
    this.scene.add(sun);

    this.classColors = {};
    for (const [id, hex] of Object.entries(CLASS_COLOR)) this.classColors[id] = new THREE.Color(hex);
    this.tmp = { m: new THREE.Matrix4(), q: new THREE.Quaternion(), p: new THREE.Vector3(), s: new THREE.Vector3(), c: new THREE.Color() };
    this.killColor = new THREE.Color(KILL);
    this.white = new THREE.Color("#ffffff");
    this.flashes = new Map(); // tumor id -> seconds left of the kill flash
    this.rings = []; // expanding rings marking kills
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
    // Rebuild meshes for a new run (new well size and agent counts)
    this.sim = sim;
    for (const obj of [this.floor, this.tumorMesh, this.tcellMesh, this.marker]) if (obj) this.scene.remove(obj);
    this.flashes.clear();
    this.rings.forEach((r) => this.scene.remove(r.mesh));
    this.rings = [];
    const L = sim.L, R = PHYS.tumorRadius;

    // Floor with a faint 100 µm grid; centred on the origin
    const grid = new THREE.GridHelper(L, Math.round(L / 100), "#26323f", "#18212b");
    const plate = new THREE.Mesh(new THREE.PlaneGeometry(L, L), new THREE.MeshStandardMaterial({ color: "#10161d", roughness: 1 }));
    plate.rotation.x = -Math.PI / 2;
    this.floor = new THREE.Group().add(plate, grid);
    grid.position.y = 0.2;
    this.scene.add(this.floor);

    const cap = 4 * sim.config.nTumor; // room for growth
    this.tumorMesh = new THREE.InstancedMesh(new THREE.SphereGeometry(1, 20, 12), new THREE.MeshStandardMaterial({ roughness: 0.55 }), cap);
    this.tumorMesh.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(cap * 3), 3);
    this.tumorMesh.count = 0;
    const nT = Math.round(sim.config.rho * sim.config.nTumor);
    this.tcellMesh = new THREE.InstancedMesh(
      new THREE.SphereGeometry(PHYS.tcellRadius, 10, 8),
      new THREE.MeshStandardMaterial({ roughness: 0.3, emissive: "#3a2f10", emissiveIntensity: 0.6 }),
      Math.max(nT, 1)
    );
    this.tcellMesh.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(Math.max(nT, 1) * 3), 3);
    this.tcellMesh.count = 0;
    this.scene.add(this.tumorMesh, this.tcellMesh);

    this.marker = new THREE.Mesh(new THREE.TorusGeometry(R * 1.6, 1.2, 8, 40), new THREE.MeshBasicMaterial({ color: "#ffffff" }));
    this.marker.rotation.x = -Math.PI / 2;
    this.marker.visible = false;
    this.scene.add(this.marker);
    this.selected = null;

    this.camera.position.set(0, L * 1.3, L * 1.05); // whole well in view at 40° fov
    this.controls.target.set(0, 0, 0);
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

  toWorld(x, y) {
    // Simulation coordinates (0..L) -> centred world x, z
    return [x - this.sim.L / 2, y - this.sim.L / 2];
  }

  frame() {
    const dt = this.clock.getDelta();
    const now = this.clock.getElapsedTime();
    const { m, q, p, s, c } = this.tmp;
    const sim = this.sim, R = PHYS.tumorRadius;

    for (const e of sim.events.splice(0)) {
      if (e.type === "kill") {
        this.flashes.set(e.tumor.id, FLASH_SECONDS);
        this.addRing(e.tumor);
      }
    }

    // Tumor cells: class colour; killed cells flash, turn red and shrink over PHYS.dyingTime
    sim.tumors.forEach((o, i) => {
      const [x, z] = this.toWorld(o.x, o.y);
      let scale = 1;
      c.copy(this.classColors[sim.classes[o.cls].id]);
      if (!o.alive) {
        const age = (sim.t - o.diedAt) / PHYS.dyingTime;
        scale = Math.max(0.05, 1 - age);
        c.lerp(this.killColor, Math.min(1, 0.5 + age));
      }
      const flash = this.flashes.get(o.id);
      if (flash) c.lerp(this.white, flash / FLASH_SECONDS);
      const grow = Math.min(1, 0.4 + (sim.t - o.bornAt) / 0.5); // daughters swell in over 0.5 h
      s.set(R * scale * grow, R * DOME * scale * grow, R * scale * grow);
      p.set(x, R * DOME * 0.35 * scale, z);
      this.tumorMesh.setMatrixAt(i, m.compose(p, q.identity(), s));
      this.tumorMesh.setColorAt(i, c);
    });
    this.tumorMesh.count = sim.tumors.length;
    this.tumorMesh.instanceMatrix.needsUpdate = true;
    this.tumorMesh.instanceColor.needsUpdate = true;
    for (const [id, left] of this.flashes) left - dt <= 0 ? this.flashes.delete(id) : this.flashes.set(id, left - dt);

    // T cells: drop in after release; bound ones glow yellow
    const drop = this.releasedAt === null ? 1 : Math.min(1, (now - this.releasedAt) / DROP_SECONDS);
    const fall = (1 - drop) ** 2 * 600;
    sim.tcells.forEach((t, i) => {
      const [x, z] = this.toWorld(t.x, t.y);
      p.set(x, PHYS.tcellRadius + fall + (t.id % 7) * fall * 0.15, z);
      this.tcellMesh.setMatrixAt(i, m.compose(p, q.identity(), s.set(1, 1, 1)));
      this.tcellMesh.setColorAt(i, c.set(t.target ? TCELL_BOUND : TCELL));
    });
    this.tcellMesh.count = sim.tcells.length;
    this.tcellMesh.instanceMatrix.needsUpdate = true;
    this.tcellMesh.instanceColor.needsUpdate = true;

    for (const r of this.rings) {
      r.left -= dt;
      const u = 1 - r.left / FLASH_SECONDS;
      r.mesh.scale.setScalar(1 + 3 * u);
      r.mesh.material.opacity = Math.max(0, 1 - u);
    }
    this.rings = this.rings.filter((r) => (r.left > 0 ? true : (this.scene.remove(r.mesh), false)));

    if (this.selected) {
      const [x, z] = this.toWorld(this.selected.x, this.selected.y);
      this.marker.position.set(x, 1.5, z);
      this.marker.visible = sim.tumors.includes(this.selected);
    }

    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }

  addRing(tumor) {
    const [x, z] = this.toWorld(tumor.x, tumor.y);
    const mesh = new THREE.Mesh(
      new THREE.RingGeometry(PHYS.tumorRadius * 1.1, PHYS.tumorRadius * 1.5, 32),
      new THREE.MeshBasicMaterial({ color: KILL, transparent: true, side: THREE.DoubleSide, depthWrite: false })
    );
    mesh.rotation.x = -Math.PI / 2;
    mesh.position.set(x, 1, z);
    this.scene.add(mesh);
    this.rings.push({ mesh, left: FLASH_SECONDS });
  }

  pick(e) {
    const rect = this.renderer.domElement.getBoundingClientRect();
    const ndc = new THREE.Vector2(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1);
    this.raycaster.setFromCamera(ndc, this.camera);
    this.tumorMesh.computeBoundingSphere(); // instances move between frames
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
