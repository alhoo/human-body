import { rng, clamp, smoothstep } from './geometry.js';

// Periodic hash in [0, 1) for strictly seamless Voronoi cell jittering on an integer torus.
function cellHash(ix, iy, n, salt) {
  const x = ((ix % n) + n) % n;
  const y = ((iy % n) + n) % n;
  let h = (Math.imul(x + 1, 374761393) + Math.imul(y + 1, 668265263) + Math.imul(salt, 1442695041)) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  h ^= h >>> 16;
  return (h >>> 0) / 4294967296;
}

/**
 * Evaluate two overlapping, Langer-skewed periodic Voronoi glyphic networks (sulci furrows
 * bounding gently convex cristae plateaus) on normalized tile coordinates (u, v) in [0, 1).
 * Uses strictly periodic trigonometric domain warping so RepeatWrapping has zero seams.
 */
function evalPeriodicVoronoi(gx, gy, nx, ny, salt) {
  const ix = Math.floor(gx);
  const iy = Math.floor(gy);
  const fx = gx - ix;
  const fy = gy - iy;
  let d1 = 9;
  let d2 = 9;
  let d3 = 9;
  for (let oy = -1; oy <= 1; oy++) {
    for (let ox = -1; ox <= 1; ox++) {
      const cx = ix + ox;
      const cy = iy + oy;
      const jx = 0.14 + 0.72 * cellHash(cx, cy, nx, salt);
      const jy = 0.14 + 0.72 * cellHash(cx, cy, ny, salt + 17);
      const dx = ox + jx - fx;
      const dy = oy + jy - fy;
      const dist2 = dx * dx + dy * dy;
      if (dist2 < d1) {
        d3 = d2;
        d2 = d1;
        d1 = dist2;
      } else if (dist2 < d2) {
        d3 = d2;
        d2 = dist2;
      } else if (dist2 < d3) {
        d3 = dist2;
      }
    }
  }
  const r1 = Math.sqrt(d1);
  const r2 = Math.sqrt(d2);
  const r3 = Math.sqrt(d3);
  return { r1, r2, r3, edge: r2 - r1 };
}

// Periodic dermal relief. A tile spans about 7 cm (0.137 mm/px at 512² = sub-mm LOD <0).
// Two overlapping domain-warped Voronoi networks create authentic glyphic sulci & cristae
// plateaus, with elliptical raised-lip pores clustered along primary furrow valleys.
export function skinPixels(seed, age = 35, size = 512) {
  const r = rng(seed);
  const height = new Float32Array(size * size);
  const edgeField = new Float32Array(size * size);
  const phase = r() * Math.PI * 2;
  const phase2 = r() * Math.PI * 2;
  const salt1 = ((seed | 0) * 31 + 17) | 0;
  const salt2 = ((seed | 0) * 97 + 53) | 0;
  const scale = size / 256;

  // Primary Langer-skewed Voronoi (~1.25 mm cristae along primary axis, ~0.96 mm across).
  // Use integer period pairs so tiling across [0, 1) is strictly continuous in both directions.
  const n1x = 48;
  const n1y = 62;
  // Secondary rotated/finer cross-hatch network (~0.67 mm intersecting cross-sulci).
  const n2x = 84;
  const n2y = 104;
  const furrowAmp1 = 14 + 0.26 * age;
  const furrowAmp2 = 7 + 0.13 * age;
  const invSize = 1 / size;
  const tau = Math.PI * 2;

  for (let y = 0; y < size; y++) {
    const v = y * invSize;
    const tv = v * tau;
    for (let x = 0; x < size; x++) {
      const u = x * invSize;
      const tu = u * tau;

      // Low-amplitude 2-octave periodic trigonometric domain warp breaks Voronoi regularity.
      const wu =
        0.0085 * Math.sin(3 * tv + phase) +
        0.0042 * Math.cos(5 * tu - 4 * tv + phase2) +
        0.0024 * Math.sin(7 * tu + 6 * tv + phase * 1.7);
      const wv =
        0.0085 * Math.cos(3 * tu + phase2) +
        0.0042 * Math.sin(4 * tu + 5 * tv + phase) +
        0.0024 * Math.cos(6 * tu - 7 * tv + phase2 * 1.3);

      const p1 = evalPeriodicVoronoi((u + wu) * n1x, (v + wv) * n1y, n1x, n1y, salt1);
      // Primary furrow (inverted smoothstep of r2 - r1) + gently domed cristae plateau.
      const sulcus1 = 1 - smoothstep(0.015, 0.19, p1.edge);
      const plateau1 = smoothstep(0.08, 0.36, p1.edge) * (1 - 0.35 * p1.r1 * p1.r1);

      // Integer-periodic sheared cross-coordinates (~32 deg visual rotation on torus).
      const u2 = u + v + wu * 1.15;
      const v2 = -u + 2 * v + wv * 1.15;
      const p2 = evalPeriodicVoronoi(u2 * (n2x * 0.5), v2 * (n2y * 0.5), n2x, n2y, salt2);
      const sulcus2 = 1 - smoothstep(0.02, 0.21, p2.edge);

      const idx = y * size + x;
      edgeField[idx] = p1.edge;
      height[idx] =
        162 +
        7 * plateau1 -
        furrowAmp1 * sulcus1 -
        furrowAmp2 * sulcus2 * (0.65 + 0.35 * plateau1) +
        4.5 * (r() - 0.5);
    }
  }

  // Elliptical furrow-seated pores with raised ostium lips, modulated by a periodic cluster mask.
  const poreTarget = Math.round(3200 * Math.min(2.5, scale * 1.15));
  let placed = 0;
  const maxAttempts = poreTarget * 6;
  for (let a = 0; a < maxAttempts && placed < poreTarget; a++) {
    const cx = r() * size;
    const cy = r() * size;
    const u = cx * invSize;
    const v = cy * invSize;

    // Smooth periodic low-frequency sebum/pore-cluster mask (larger & denser in clustered zones).
    const cluster = clamp(
      0.55 +
        0.27 * Math.cos(u * tau * 2 + phase) +
        0.23 * Math.sin(v * tau * 2 + phase2) +
        0.15 * Math.cos((u - v) * tau * 3 + phase),
      0.15,
      1.0,
    );
    if (r() > cluster) continue;

    // Prefer pore ostia nestled inside primary Voronoi furrow valleys (edge1 < 0.24).
    const px0 = ((Math.floor(cx) % size) + size) % size;
    const py0 = ((Math.floor(cy) % size) + size) % size;
    const edgeVal = edgeField[py0 * size + px0];
    if (edgeVal > 0.24 && r() > 0.14) continue;

    placed++;
    const baseR = (0.50 + 0.72 * cluster + 0.45 * r()) * scale;
    const aniso = 1 + 0.26 * (r() - 0.5);
    const rx = baseR * aniso;
    const ry = baseR / aniso;
    const ang = r() * Math.PI;
    const ca = Math.cos(ang);
    const sa = Math.sin(ang);
    const invRx2 = 1 / (rx * rx);
    const invRy2 = 1 / (ry * ry);
    const depth = (42 + 64 * r()) * (0.72 + 0.42 * cluster);
    const maxR = Math.max(rx, ry);
    const y0 = Math.floor(cy - 2.3 * maxR);
    const y1 = Math.ceil(cy + 2.3 * maxR);
    const x0 = Math.floor(cx - 2.3 * maxR);
    const x1 = Math.ceil(cx + 2.3 * maxR);

    for (let y = y0; y <= y1; y++) {
      const dy = y - cy;
      const wy = (((y % size) + size) % size) * size;
      for (let x = x0; x <= x1; x++) {
        const dx = x - cx;
        const ex = dx * ca + dy * sa;
        const ey = -dx * sa + dy * ca;
        const dEll = ex * ex * invRx2 + ey * ey * invRy2;
        if (dEll > 5.0) continue;
        // Raised follicular ostium lip (+0.26) surrounding a crisp central depression (-1.0).
        height[wy + (((x % size) + size) % size)] +=
          depth * (0.26 * Math.exp(-dEll * 0.72) - Math.exp(-dEll * 2.15));
      }
    }
  }
  return Uint8Array.from(height, (h) => clamp(h, 0, 255));
}
