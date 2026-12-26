// The words on the picture: names of the features, in the brand's type, on the beat and out of the way.
import * as THREE from 'three';

const SANS = '"Host Grotesk", "Avenir Next", "Helvetica Neue", sans-serif', MONO = '"JetBrains Mono", Menlo, monospace', P = new THREE.Vector3();
const clamp = (x) => Math.min(1, Math.max(0, x)), out = (x) => 1 - (1 - clamp(x)) ** 4;
/** [from, to, title, module]; the module is what one imports to get it. */
export const NAMES = [];
export const name = (from, to, title, sub, where = 'left') => NAMES.push({ from, to, title, sub, where });

/** Where a point of the world is in the picture, in units of a 1920 x 1080 page. */
export const project = (camera, v) => { P.copy(v).project(camera); return [(P.x * 0.5 + 0.5) * 1920, (0.5 - P.y * 0.5) * 1080]; };

export function pill(g, x, y, text, { a = 1, bg = '#161c1a', ink = '#f4efe4', size = 30, font = MONO, weight = 500, align = 'center' } = {}) {
  if (a <= 0) return; g.save(); g.globalAlpha = clamp(a); g.font = `${weight} ${size}px ${font}`; const w = g.measureText(text).width + size * 1.1, h = size * 1.72, x0 = align === 'center' ? x - w / 2 : align === 'right' ? x - w : x; g.fillStyle = bg; g.beginPath(); g.roundRect(x0, y - h / 2, w, h, h / 2); g.fill(); g.fillStyle = ink; g.textBaseline = 'middle'; g.textAlign = 'left'; g.fillText(text, x0 + size * 0.55, y + size * 0.06); g.restore();
}

export function drawTitles(g, t, W, H, { camera, A, shot }) {
  g.save(); g.scale(W / 1920, H / 1080);
  for (const n of NAMES) {
    if (t < n.from || t >= n.to) continue; const inn = out((t - n.from) / 0.32), off = clamp((n.to - t) / 0.16), y = 962, right = n.where === 'right', x = right ? 1920 - 96 : 96;
    g.save(); g.globalAlpha = off; g.textAlign = right ? 'right' : 'left'; g.textBaseline = 'alphabetic'; g.shadowColor = 'rgb(10 16 14 / .38)'; g.shadowBlur = 26; g.beginPath(); g.rect(0, y - 74, 1920, 94); g.save(); g.clip(); g.font = `800 66px ${SANS}`; g.letterSpacing = '-1.3px'; g.fillStyle = '#fffaf0'; g.fillText(n.title, x, y + (1 - inn) * 90); g.restore();
    if (n.sub) { g.globalAlpha = off * out((t - n.from - 0.1) / 0.3); g.letterSpacing = '0px'; g.font = `500 27px ${MONO}`; g.fillStyle = '#fffaf0'; g.fillText(n.sub, x, y + 47); } g.restore();
  }
  A.draw?.(g, t, { camera, shot, project: (v) => project(camera, v), pill, SANS, MONO, out, clamp }); g.restore();
}
