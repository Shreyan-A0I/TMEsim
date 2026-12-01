// Procedural cell surfaces for the cube view (display only, no data). Two layers per cell type:
//   shape  low-frequency displacement of a sphere (melanoma: lumpy with blebs; T cell: ruffled front, uropod at back)
//   skin   bump map sampled from 3D noise on the sphere itself, so the texture has no seam or pole pinch
// Noise is seeded and deterministic, so every run draws the same cells.
import * as THREE from "three";

// ---- 3D value noise (hashed lattice, smoothstep interpolation) and fractal sum ----
function hash(i, j, k) {
  let h = (i * 374761393 + j * 668265263 + k * 1274126177) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

function noise(x, y, z) {
  // Smooth noise in [0, 1], lattice spacing 1
  const i = Math.floor(x), j = Math.floor(y), k = Math.floor(z);
  const s = (t) => t * t * (3 - 2 * t);
  const u = s(x - i), v = s(y - j), w = s(z - k);
  const lerp = (a, b, t) => a + (b - a) * t;
  const c = (a, b, d) => hash(i + a, j + b, k + d);
  return lerp(
    lerp(lerp(c(0, 0, 0), c(1, 0, 0), u), lerp(c(0, 1, 0), c(1, 1, 0), u), v),
    lerp(lerp(c(0, 0, 1), c(1, 0, 1), u), lerp(c(0, 1, 1), c(1, 1, 1), u), v),
    w
  );
}

function fbm(x, y, z, octaves = 4) {
  // Fractal sum of noise, each octave twice the frequency and half the amplitude; result in about [0, 1]
  let sum = 0, amp = 0.5, norm = 0;
  for (let o = 0; o < octaves; o++) {
    sum += amp * noise(x, y, z);
    norm += amp;
    x *= 2.03; y *= 2.03; z *= 2.03;
    amp *= 0.5;
  }
  return sum / norm;
}

// ---- geometry ----
function displacedSphere(radius, widthSeg, heightSeg, offset) {
  // offset(x, y, z) -> relative radius change at unit-sphere point (x, y, z); z is the cell's long axis
  const g = new THREE.SphereGeometry(1, widthSeg, heightSeg);
  g.rotateX(Math.PI / 2); // put the sphere's poles on z, so the UV pole pinch sits at the cell's front and back
  const pos = g.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
    const r = radius * (1 + offset(x, y, z));
    pos.setXYZ(i, x * r, y * r, z * r);
  }
  g.computeVertexNormals();
  weldNormals(g);
  return g;
}

function weldNormals(g) {
  // SphereGeometry duplicates vertices along its seam and at the poles; average their normals so no seam shows
  const pos = g.attributes.position, nrm = g.attributes.normal, groups = new Map();
  for (let i = 0; i < pos.count; i++) {
    const key = [pos.getX(i), pos.getY(i), pos.getZ(i)].map((v) => v.toFixed(4)).join(",");
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(i);
  }
  const n = new THREE.Vector3(), m = new THREE.Vector3();
  for (const idx of groups.values()) {
    if (idx.length < 2) continue;
    n.set(0, 0, 0);
    for (const i of idx) n.add(m.fromBufferAttribute(nrm, i));
    n.normalize();
    for (const i of idx) nrm.setXYZ(i, n.x, n.y, n.z);
  }
}

// ---- bump textures: height = f(point on the unit sphere), laid out in the sphere's own UVs ----
function sphereTexture(height, width = 512, heightPx = 256) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = heightPx;
  const ctx = canvas.getContext("2d"), img = ctx.createImageData(width, heightPx);
  for (let py = 0; py < heightPx; py++) {
    const phi = ((py + 0.5) / heightPx) * Math.PI; // SphereGeometry: v runs pole to pole
    for (let px = 0; px < width; px++) {
      const theta = ((px + 0.5) / width) * 2 * Math.PI;
      // Same point the vertex at this UV sits on (before rotateX, which only relabels axes for the noise)
      const x = -Math.cos(theta) * Math.sin(phi), y = Math.cos(phi), z = Math.sin(theta) * Math.sin(phi);
      const h = Math.max(0, Math.min(255, Math.round(255 * height(x, y, z))));
      const o = 4 * (py * width + px);
      img.data[o] = img.data[o + 1] = img.data[o + 2] = h;
      img.data[o + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.anisotropy = 4;
  return tex;
}

// ---- cell types ----
export function tumorCell(radius) {
  // Melanoma cell: lumpy outline (about +-8% radius) with a few membrane blebs; skin of fine folds and pits
  const geometry = displacedSphere(radius, 36, 24, (x, y, z) => {
    const lumps = 0.16 * (fbm(1.3 * x + 7, 1.3 * y, 1.3 * z, 3) - 0.5);
    const bleb = Math.max(0, noise(3.1 * x, 3.1 * y + 11, 3.1 * z) - 0.68) * 0.55;
    return lumps + bleb;
  });
  const bump = sphereTexture((x, y, z) => {
    const folds = fbm(9 * x, 9 * y, 9 * z + 3, 4);
    const pits = noise(26 * x + 5, 26 * y, 26 * z);
    return 0.8 * folds + 0.2 * Math.min(1, pits / 0.3); // soft-edged pits, so the membrane reads as soft, not rock
  });
  const material = new THREE.MeshPhysicalMaterial({
    roughness: 0.55,
    bumpMap: bump,
    bumpScale: 1.1,
    sheen: 0.7,
    sheenRoughness: 0.45,
    sheenColor: new THREE.Color("#ffffff"),
  });
  return { geometry, material };
}

export function tCell(radius) {
  // Migrating T cell, long axis z: leading edge (z > 0) ruffled into lamellipodia, uropod knob at the back;
  // skin densely covered in microvilli (spots of high-frequency noise)
  const geometry = displacedSphere(radius, 18, 12, (x, y, z) => {
    const front = Math.max(0, z);
    const ruffles = 0.22 * front * (fbm(4 * x, 4 * y + 2, 4 * z, 3) - 0.45);
    const uropod = 0.35 * Math.max(0, -z - 0.82) / 0.18;
    return 0.18 * z + ruffles + uropod; // 0.18 z: slight teardrop, wider at the front
  });
  const bump = sphereTexture((x, y, z) => {
    const v = noise(30 * x, 30 * y, 30 * z + 1);
    return Math.pow(v, 3) * 1.6; // sparse bright spots = microvilli
  });
  const material = new THREE.MeshPhysicalMaterial({
    roughness: 0.4,
    bumpMap: bump,
    bumpScale: 1.0,
    sheen: 0.8,
    sheenRoughness: 0.35,
    sheenColor: new THREE.Color("#ffffff"),
    emissive: "#ffffff",
    emissiveIntensity: 0.08,
  });
  return { geometry, material };
}
