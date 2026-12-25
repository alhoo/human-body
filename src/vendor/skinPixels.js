import { rng, clamp } from './geometry.js';

// Periodic dermal relief. A tile spans about 7 cm (0.137 mm/px at 512² = sub-mm LOD <0).
// Wrap the pore stamps themselves so pores crossing an edge have continuous gradients after mip filtering.
export function skinPixels(seed, age = 35, size = 512) {
  const r = rng(seed);
  const height = new Float32Array(size * size);
  const phase = r() * Math.PI * 2;
  const phase2 = r() * Math.PI * 2;
  const scale = size / 256;
  for (let y = 0; y < size; y++)
    for (let x = 0; x < size; x++) {
      const u = (x * 2 * Math.PI) / size,
        v = (y * 2 * Math.PI) / size;
      // Primary epidermal ridges + finer Langer tension cross-hatch micro-grooves.
      const ridges = Math.sin(31 * u + 17 * v + 3 * Math.sin(4 * v + phase));
      const furrows = Math.sin(13 * u - 41 * v + 4 * Math.cos(2 * u + phase));
      const microA = Math.sin(67 * u + 53 * v + 2.2 * Math.sin(7 * v + phase2));
      const microB = Math.sin(47 * u - 79 * v + 2.0 * Math.cos(5 * u + phase2));
      height[y * size + x] =
        158 +
        18 * r() -
        (10 + 0.24 * age) * (ridges ** 12 + 0.7 * furrows ** 10) -
        (5 + 0.12 * age) * (microA ** 8 + 0.65 * microB ** 8);
    }
  const poreCount = Math.round(3600 * Math.min(2.5, scale * 1.15));
  for (let i = 0; i < poreCount; i++) {
    const cx = r() * size,
      cy = r() * size,
      radius = (0.55 + 0.95 * r()) * scale;
    const depth = 46 + 68 * r();
    const y0 = Math.floor(cy - 2.2 * radius),
      y1 = Math.ceil(cy + 2.2 * radius);
    const x0 = Math.floor(cx - 2.2 * radius),
      x1 = Math.ceil(cx + 2.2 * radius);
    const invR2 = 1 / (radius * radius);
    for (let y = y0; y <= y1; y++) {
      const dy2 = (y - cy) * (y - cy);
      const wy = (((y % size) + size) % size) * size;
      for (let x = x0; x <= x1; x++) {
        const d = ((x - cx) * (x - cx) + dy2) * invR2;
        if (d > 4.8) continue;
        height[wy + (((x % size) + size) % size)] +=
          depth * (0.24 * Math.exp(-d * 0.75) - Math.exp(-d * 2.1));
      }
    }
  }
  return Uint8Array.from(height, (h) => clamp(h, 0, 255));
}
