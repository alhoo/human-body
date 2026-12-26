// sRGB/linear conversion and skin albedo helper (extracted from character-generator/headPaint.js).
import { clamp, smoothstep } from './geometry.js';

const toLin = (c) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
const toSrgb = (c) => (c <= 0.0031308 ? c * 12.92 : 1.055 * c ** (1 / 2.4) - 0.055);
const LUT = new Float32Array(256).map((_, i) => toLin(i / 255));
const ENC = new Uint8Array(4097).map((_, i) => Math.round(toSrgb(i / 4096) * 255));
const LOWENC = new Uint8Array(1025).map((_, i) => Math.round(toSrgb(i / 65536) * 255));
const encode = (c) => (c < 1 / 64 ? LOWENC[Math.max(0, (c * 65536) | 0)] : ENC[c >= 1 ? 4096 : (c * 4096 + 0.5) | 0]);

export function hexToLinear(hex) {
  const v = parseInt(hex.slice(1), 16);
  return [LUT[(v >> 16) & 255], LUT[(v >> 8) & 255], LUT[v & 255]];
}
export function linearToHex([r, g, b]) {
  const h = (c) => Math.round(clamp(toSrgb(c), 0, 1) * 255).toString(16).padStart(2, '0');
  return `#${h(r)}${h(g)}${h(b)}`;
}

/** Skin tones are picked and measured as seen: the pigment under the light is a little darker and greyer. */
export function skinAlbedo(hex) {
  const c = hexToLinear(hex), l = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
  const sat = 0.7 + 0.17 * smoothstep(0.08, 0.5, l);
  return c.map((v, i) => (l + (v - l) * (i === 2 ? sat - 0.05 : sat)) * 0.93);
}

/**
 * Derive epidermal melanin and dermal chromophore visibility multipliers from a linear RGB skin
 * albedo so hemoglobin redness, veins, and freckles scale optically across Fitzpatrick I–VI tones.
 */
export function skinChromophoreProfile(colorLinear) {
  const r = colorLinear[0] ?? 0.4;
  const g = colorLinear[1] ?? 0.25;
  const b = colorLinear[2] ?? 0.18;
  const luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
  const melanin = clamp(1 - smoothstep(0.025, 0.48, luma), 0, 1);
  const melaninShield = 0.34 + 0.66 * smoothstep(0.03, 0.34, luma);
  const freckleBase = 0.18 + 0.82 * smoothstep(0.04, 0.42, luma);
  return { luma, melanin, melaninShield, freckleBase };
}
