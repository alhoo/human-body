// The edge of the hair on the head, shared by the scalp painter and the hair builder.
// Heights are above the eyes and lengths in units of head size (k = 1 for a 23.5 cm head).

import { clamp, smoothstep } from './geometry.js';

// Azimuth from the face (0) past the temple (~45), sideburn (~66), ear (~97) to the nape (180).
const KNOTS = [0, 12, 27, 41, 52, 61, 67, 76, 88, 101, 113, 126, 150, 180];

function heights(s) {
  const h = s.hairline ?? 0.067, t = s.temples ?? 0.006, side = s.sideburn ?? 0.03, nape = s.nape ?? 0.085;
  return [h - 0.0015, h, h + t, h - 0.004 + t * 1.15, h - 0.026 + t * 0.6, 0.012, -side, -side, 0.012, 0.014, -0.012, -0.05, -nape + 0.008, -nape];
}

/** Hex dyes are far redder than hair is: pull a linear colour toward its own grey. */
export function calmHair(c) {
  const l = 0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2];
  return c.map((v) => l + (v - l) * 0.72);
}

// Signed distance to the hairline over azimuth (1 degree) and height (1 mm), one map per style.
const cache = new WeakMap(), Y0 = -0.16, NY = 321, NA = 181, ARC = (0.078 * Math.PI) / 180;
function lineMap(style) {
  const H = heights(style), at = new Float32Array(NA), map = new Float32Array(NA * NY);
  for (let a = 0, i = 0; a < NA; a++) {
    while (i < KNOTS.length - 2 && a > KNOTS[i + 1]) i++;
    const u = clamp((a - KNOTS[i]) / (KNOTS[i + 1] - KNOTS[i]), 0, 1);
    at[a] = H[i] + (H[i + 1] - H[i]) * u * u * (3 - 2 * u);
  }
  for (let a = 0; a < NA; a++) for (let j = 0; j < NY; j++) {
    const y = Y0 + j * 0.001, up = y - at[a];
    let d2 = up * up;
    // Nearest point of the line; past a gap of 3 cm the exact distance no longer matters.
    for (let b = Math.max(0, a - 22); b < Math.min(NA - 1, a + 22); b++) {
      const x0 = (b - a) * ARC, y0 = at[b] - y, dy = at[b + 1] - at[b];
      const t = clamp(-(x0 * ARC + y0 * dy) / (ARC * ARC + dy * dy), 0, 1);
      d2 = Math.min(d2, (x0 + ARC * t) ** 2 + (y0 + dy * t) ** 2);
    }
    map[a * NY + j] = Math.sign(up) * Math.sqrt(d2) * 100;
  }
  return map;
}

/** Signed distance inside the hair in centimetres: > 0 is hair. */
export function hairlineField(style, x, y, z, L, k) {
  if (!style || style.bald) return -9;
  let map = cache.get(style);
  if (!map) cache.set(style, (map = lineMap(style)));
  const phi = (Math.atan2(Math.abs(x), z - L.earL[2] - 0.013 * k) * 180) / Math.PI;
  const v = clamp(((y - L.eyeY) / k - Y0) * 1000, 0, NY - 1.001), i = Math.min(NA - 2, phi | 0), j = v | 0, p = phi - i, q = v - j, o = i * NY + j;
  let f = (map[o] * (1 - q) + map[o + 1] * q) * (1 - p) + (map[o + NY] * (1 - q) + map[o + NY + 1] * q) * p;
  if (style.crownBald) {
    const d = Math.hypot(x, (z - (L.center[2] - 0.01 * k)) * 0.9, (y - L.top) * 0.6);
    f = Math.min(f, (d - style.crownBald * k) / (0.01 * k));
  }
  return f;
}

/** Distance inside a beard of this kind, 0 at its edge and 1 where it is fully grown. */
export function beardField(kind, x, y, z, L, k) {
  const ax = Math.abs(x);
  // Up the jaw to the sideburns, under the nose, clear of the lips.
  const cheek = L.nose[1] - 0.0125 * k + 0.03 * k * smoothstep(0.044 * k, 0.066 * k, ax) - 0.008 * k * Math.exp(-(((ax - 0.034 * k) / (0.012 * k)) ** 2));
  let f = Math.min((cheek - y) / ((0.004 + 0.017 * smoothstep(0.02 * k, 0.045 * k, ax)) * k), (z - (L.earL[2] + 0.014 * k)) / (0.008 * k), (y - (L.chinY - 0.022 * k)) / (0.008 * k));
  f = Math.min(f, (Math.hypot(x / (0.0285 * k), (y - L.mouthY) / ((y > L.mouthY ? 0.0082 : 0.0108) * k)) - 1) / 0.22);
  if (kind === 'goatee') f = Math.min(f, Math.max((0.021 * k - ax) / (0.005 * k), Math.min((0.031 * k - ax) / (0.005 * k), (y - L.mouthY + 0.01 * k) / (0.004 * k))));
  if (kind === 'moustache') f = Math.min(f, (y - L.mouthY - 0.001 * k) / (0.004 * k), (0.032 * k - ax) / (0.005 * k));
  return f;
}
