// The sound of the showcase film: every effect is made here, from noise and sine waves, on the frame it belongs to, and laid under
// the song.   node tools/film-sound.mjs [out.wav]   (needs ffmpeg)
import { spawnSync } from 'node:child_process';
import { writeFileSync, mkdirSync, rmSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..'), out = resolve(process.argv[2] ?? join(root, 'out/film/mix.wav'));
const SR = 48000, LENGTH = 73, N = SR * LENGTH, L = new Float32Array(N), R = new Float32Array(N), TAU = Math.PI * 2;
let seed = 7; const rnd = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; }, noise = () => rnd() * 2 - 1, clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x)), lerp = (a, b, u) => a + (b - a) * u, db = (x) => 10 ** (x / 20);

/** A sound of `len` seconds starting at `t`: `make()` returns its sample at time s (and u = s / len). `pan` -1..1, or a function of u. */
function play(t, len, gain, make, pan = 0) {
  const a = Math.round(t * SR), n = Math.round(len * SR), f = make();
  for (let i = 0; i < n; i++) { const k = a + i; if (k < 0 || k >= N) continue; const u = i / n, edge = Math.min(1, i / 40, (n - i) / 200), v = f(i / SR, u) * gain * edge, p = ((typeof pan === 'function' ? pan(u) : pan) + 1) * Math.PI / 4; L[k] += v * Math.cos(p); R[k] += v * Math.sin(p); }
}
/** Two-pole filter of variable frequency: returns [low, band, high]. */
const filter = () => { let lo = 0, ba = 0; return (x, hz, q = 0.7) => { const f = 2 * Math.sin(Math.PI * Math.min(hz, SR / 6.2) / SR), hi = x - lo - (1 / q) * ba; ba += f * hi; lo += f * ba; return [lo, ba, hi]; }; };
const tone = () => { let p = 0; return (hz) => { p += hz / SR; return Math.sin(TAU * p); }; };

const whoosh = (t, len = 0.3, g = 0.3, from = 500, to = 2400, pan = (u) => lerp(-0.6, 0.6, u)) => play(t - len * 0.55, len, g, () => { const f = filter(); return (s, u) => { const e = Math.sin(Math.PI * u) ** 1.6; return f(noise(), lerp(from, to, Math.sin(Math.PI * u * 0.8)), 1.6)[1] * e * 1.5; }; }, pan);
const pop = (t, hz = 520, g = 0.25, pan = 0) => play(t, 0.11, g, () => { const o = tone(); return (s) => o(hz * (1 + 0.9 * Math.exp(-s * 70))) * Math.exp(-s * 42); }, pan);
const thud = (t, g = 0.8, hz = 52, len = 0.5) => { play(t, len, g, () => { const o = tone(), f = filter(); return (s) => o(hz * (1 + 1.6 * Math.exp(-s * 38))) * Math.exp(-s * 9) + 0.5 * f(noise(), 340)[0] * Math.exp(-s * 26); }); play(t, 0.09, g * 0.35, () => { const f = filter(); return (s) => f(noise(), 1700, 0.9)[1] * Math.exp(-s * 60); }); };
const tick = (t, g = 0.18, hz = 3400, pan = 0) => play(t, 0.035, g, () => { const f = filter(); return (s) => f(noise(), hz, 5)[1] * Math.exp(-s * 190) * 1.6; }, pan);
const ping = (t, hz = 1800, g = 0.12, len = 0.9, pan = 0) => play(t, len, g, () => { const a = tone(), b = tone(), c = tone(); return (s) => (a(hz) * Math.exp(-s * 6) + 0.5 * b(hz * 2.756) * Math.exp(-s * 11) + 0.28 * c(hz * 5.404) * Math.exp(-s * 20)) * 0.6; }, pan);
const bell = (t, g = 0.3) => play(t, 1.1, g, () => { const o = [1, 1.51, 2.02, 2.74, 3.76, 4.07].map((r, i) => [tone(), r, 1 / (1 + i * 0.7), 3.4 + i * 1.6]); return (s) => o.reduce((v, [f, r, a, d]) => v + a * f(830 * r) * Math.exp(-s * d), 0) * 0.42; });
const whistle = (t, len, a, b, g = 0.16) => play(t, len, g, () => { const o = tone(), f = filter(); return (s, u) => { const e = Math.min(1, s / 0.03, (len - s) / 0.05), hz = lerp(a, b, u ** 1.25) * (1 + 0.012 * Math.sin(TAU * 7 * s)); return (o(hz) + 0.12 * f(noise(), hz, 8)[1]) * e; }; });
const bonk = (t, g = 0.4, hz = 300) => play(t, 0.3, g, () => { const a = tone(), b = tone(), f = filter(); return (s) => a(hz * (1 + 0.12 * Math.exp(-s * 30))) * Math.exp(-s * 20) + 0.6 * b(hz * 2.42) * Math.exp(-s * 32) + 0.3 * f(noise(), 1300)[1] * Math.exp(-s * 90); });
const snip = (t, g = 0.3) => { play(t - 0.075, 0.09, g * 0.7, () => { const f = filter(); return (s, u) => f(noise(), lerp(3800, 7200, u), 3)[1] * u * 1.2; }); play(t, 0.07, g, () => { const f = filter(), o = tone(); return (s) => (f(noise(), 6200, 4)[1] * 1.4 + 0.4 * o(4300)) * Math.exp(-s * 75); }); };
const clap = (t, g = 0.9) => { play(t, 0.22, g, () => { const f = filter(), h = filter(), o = tone(); return (s) => (f(noise(), 1450, 1.8)[1] * 1.8 + 0.7 * h(noise(), 3600, 1)[1]) * Math.exp(-s * 46) + 0.5 * o(420) * Math.exp(-s * 60); }); play(t + 0.012, 0.5, g * 0.1, () => { const f = filter(); return (s) => f(noise(), 1100)[1] * Math.exp(-s * 9); }); };
const step = (t, g = 0.16, pan = 0) => play(t, 0.12, g, () => { const f = filter(), o = tone(); return (s) => f(noise(), 620, 0.8)[0] * Math.exp(-s * 48) * 1.6 + 0.5 * o(88) * Math.exp(-s * 40); }, pan);
const sweep = (t, len, a, b, g = 0.14) => play(t, len, g, () => { const o = tone(), f = filter(); return (s, u) => { const hz = a * (b / a) ** u, e = Math.sin(Math.PI * Math.min(1, u * 1.08)) ** 0.7; return (0.35 * o(hz) + f(noise(), hz * 3, 3)[1]) * e; }; });
const slow = (t, down = true) => play(t, 0.62, 0.34, () => { const o = tone(), f = filter(); return (s, u) => { const v = down ? u : 1 - u; return (o(lerp(150, 38, v)) * 0.9 + 0.5 * f(noise(), lerp(1500, 200, v))[0]) * Math.sin(Math.PI * u) ** 0.8; }; });
const applause = (t, len, g) => { const n = Math.round(len * 210); for (let i = 0; i < n; i++) { const u = i / n, at = t + u * len + 0.02 * rnd(), e = Math.min(1, u / 0.09) * (u > 0.62 ? 1 - (u - 0.62) / 0.38 : 1); play(at, 0.03, g * e * (0.35 + 0.65 * rnd()), () => { const f = filter(), hz = 900 + 1500 * rnd(); return (s) => f(noise(), hz, 1.6)[1] * Math.exp(-s * 160) * 1.5; }, noise() * 0.95); } };

// ---- act 1: the casting call
[2.06, 2.46, 2.86, 3.26].forEach((t, i) => whoosh(t, 0.2, 0.2, 700, 2600, (u) => (i % 2 ? 1 : -1) * lerp(-0.5, 0.5, u)));
[3.72, 4.4, 5.02].forEach((t, i) => { pop(t, 210 + 60 * i, 0.32); tick(t, 0.12); }); whoosh(5.92, 0.34, 0.26, 260, 1200, 0.3); clap(6.94); whoosh(7.8, 0.3, 0.2, 1200, 300, 0.3);
[9.3, 9.72, 10.14, 10.52, 10.9, 11.24, 11.56, 11.86].forEach((t, i) => { pop(t, 380 * 2 ** (i / 7), 0.22); whoosh(t, 0.14, 0.13, 900, 3000, 0); }); whoosh(12.99, 0.3, 0.32, 500, 2600, -0.2); [12.66, 13.06, 13.94].forEach((t) => pop(t, 640, 0.18)); pop(14.62, 300, 0.26, -0.4); pop(14.86, 420, 0.26, 0.4);
// ---- act 2: the run, the cable, the consequences (steps: where the soles of the two gaits come down)
const STEPS = { fast: [16.63, 16.98, 17.33, 17.68, 18.02], slow: [18.86, 20.14], last: [20.5, 20.86, 21.22, 21.57, 21.92] }; STEPS.fast.forEach((t, i) => step(t, 0.3, i % 2 ? 0.12 : -0.12)); slow(18.2); STEPS.slow.forEach((t) => { step(t, 0.42); thud(t, 0.12, 44, 0.4); }); slow(19.85, false); STEPS.last.forEach((t, i) => step(t, 0.3, i % 2 ? 0.12 : -0.12));
tick(22.28, 0.5, 900); bonk(22.3, 0.34, 190); slow(22.36); whoosh(23.2, 0.9, 0.24, 180, 700); thud(23.78, 0.9); play(23.78, 0.1, 0.5, () => { const f = filter(); return (s) => f(noise(), 1100, 0.8)[1] * Math.exp(-s * 40); }); thud(24.05, 0.3, 60, 0.3); whistle(23.86, 0.5, 620, 1500, 0.13); whistle(26.5, 0.46, 1500, 560, 0.13); bonk(26.985, 0.62, 270); bonk(27.1, 0.14, 340);
[28.62, 28.87, 29.12, 29.37, 29.62, 29.87].forEach((t, i) => { tick(t, 0.2, 2600); pop(t, 700 + 50 * i, 0.15); }); for (let d = 1; d <= 14; d++) { const u = d / 14.5, x = 0.5 - Math.sin(Math.asin(1 - 2 * u) / 3); tick(30.16 + 1.69 * x, 0.32, 2400 + 60 * d); } ping(31.86, 1568, 0.12, 0.7);
// ---- act 3: the snip and the walk into the eye
snip(32.9, 0.32); snip(33.15, 0.32); snip(33.87, 0.7); pop(33.9, 900, 0.3); ping(34.5, 2093, 0.07, 0.8, -0.2); ping(34.72, 2637, 0.07, 0.8, 0.2); whoosh(35.14, 0.5, 0.15, 250, 900); whoosh(36.14, 0.5, 0.15, 300, 1000); sweep(37.1, 1.0, 160, 900, 0.1);
// ---- act 4: spins, a doubt, a bell, a punch
[38.51, 39.0, 39.52, 40.68, 41.34].forEach((t) => { whoosh(t, 0.36, 0.34, 420, 2100); play(t + 0.06, 0.16, 0.1, () => { const f = filter(); return (s) => f(noise(), 2600, 0.7)[1] * Math.exp(-s * 26); }); }); whistle(42.04, 0.3, 700, 380, 0.07); pop(42.8, 240, 0.35); bell(42.84); bell(43.02, 0.24);
[43.16, 43.42].forEach((t, i) => { whoosh(t - 0.02, 0.14, 0.28, 400, 1500, i ? -0.3 : 0.3); thud(t, 0.3, 90, 0.2); }); whoosh(43.74, 0.2, 0.4, 300, 1900, 0); thud(43.82, 0.85, 46, 0.7); clap(43.82, 0.32);
// ---- act 5: metal, a watch, pearls
[[44.12, 2349], [44.4, 2960], [44.7, 3520], [45.05, 2794]].forEach(([t, hz], i) => ping(t, hz, 0.12, 1, i % 2 ? 0.35 : -0.35)); for (let t = 0.2 + 0.4975 * 91; t < 46.5; t += 0.4975) { if (t < 45.4) continue; tick(t, 0.42, 4200); tick(t + 0.249, 0.24, 3300); } for (let i = 0; i < 6; i++) ping(47.95 + i * 0.14, 1760 * 2 ** (i / 5), 0.07, 0.5, lerp(0.5, -0.5, i / 5));
whoosh(49.55, 0.35, 0.28, 400, 1700, 0); thud(49.85, 0.42, 70, 0.3); slow(49.98); for (let i = 0; i < 46; i++) { const u = rnd(); tick(50.35 + 1.2 * u, 0.05 + 0.12 * rnd() * (1 - 0.6 * u), 5200 + 1800 * rnd(), noise() * 0.6); }
// ---- act 6: the lattice comes up, the knife goes through, time slows
sweep(51.9, 1.4, 110, 1500, 0.09); for (let i = 0; i < 40; i++) tick(51.95 + 1.35 * (i / 40), 0.07, 1500 + 90 * i, noise() * 0.6); whoosh(54.5, 0.36, 0.24, 350, 1500); play(56.1, 0.9, 0.09, () => { const o = [3150, 4470, 6230].map((h) => [tone(), h]); return (s, u) => o.reduce((v, [f, h]) => v + f(h * (1 + 0.02 * u)), 0) * 0.34 * Math.min(1, s / 0.05) * Math.exp(-s * 4.5); }); whoosh(56.5, 0.8, 0.2, 300, 1100); whoosh(57.35, 0.5, 0.24, 300, 1300); slow(58.0); whoosh(59.0, 1.5, 0.2, 140, 460);
// ---- act 7: the count, the lights, the crowd, the wink
sweep(60.0, 1.35, 140, 1200, 0.1); for (let i = 0; i < 30; i++) tick(60.05 + 1.3 * (i / 30) ** 0.8, 0.09, 1800 + 70 * i, lerp(-0.7, 0.7, i / 30)); ping(61.38, 1568, 0.1, 0.7); sweep(61.5, 0.85, 900, 160, 0.08); [62.42, 64.34, 65.38].forEach((t) => whoosh(t, 0.26, 0.2)); for (let i = 0; i < 13; i++) tick(66.45 + 0.9 * rnd(), 0.13, 1100 + 1500 * rnd(), noise() * 0.7);
thud(67.4, 0.55, 58, 0.5); ping(67.4, 1046, 0.12, 1.4); clap(67.95, 0.42); whoosh(68.02, 0.5, 0.34, 900, 3800, 0); applause(67.95, 3.4, 0.11); pop(69.78, 520, 0.2); ping(72.44, 2637, 0.06, 0.6, 0.15); bonk(72.93, 0.34, 260);

// ---- a little room around all of it
for (const X of [L, R]) { const d = [1423, 1867, 2341, 2917].map((n) => ({ b: new Float32Array(n + (X === R ? 97 : 0)), i: 0 })); for (let i = 0; i < N; i++) { const x = X[i]; let y = 0; for (const k of d) { const o = k.b[k.i]; k.b[k.i] = x * 0.25 + o * 0.62; k.i = (k.i + 1) % k.b.length; y += o; } X[i] = x + 0.16 * y; } }
const pcm = Buffer.alloc(44 + N * 8); pcm.write('RIFF', 0); pcm.writeUInt32LE(36 + N * 8, 4); pcm.write('WAVEfmt ', 8); pcm.writeUInt32LE(16, 16); pcm.writeUInt16LE(3, 20); pcm.writeUInt16LE(2, 22); pcm.writeUInt32LE(SR, 24); pcm.writeUInt32LE(SR * 8, 28); pcm.writeUInt16LE(8, 32); pcm.writeUInt16LE(32, 34); pcm.write('data', 36); pcm.writeUInt32LE(N * 8, 40);
for (let i = 0; i < N; i++) { pcm.writeFloatLE(L[i], 44 + i * 8); pcm.writeFloatLE(R[i], 48 + i * 8); }
mkdirSync(dirname(out), { recursive: true }); const dry = out.replace(/\.wav$/, '.effects.wav'); writeFileSync(dry, pcm);
// the effects step back while the song is loud, and the sum is brought to -14 LUFS with peaks below -1 dB
const mix = '[0:a]aresample=48000,atrim=0:73,apad=whole_dur=73[s];[1:a]volume=0.8[e];[s][e]amix=inputs=2:duration=first:normalize=0,afade=t=out:st=72.8:d=0.2', run = (args) => spawnSync('ffmpeg', ['-hide_banner', '-nostats', '-y', '-i', join(root, 'site/media/soundtrack.mp3'), '-i', dry, ...args], { encoding: 'utf8' });
const seen = JSON.parse(run(['-filter_complex', `${mix},loudnorm=I=-14:TP=-1.2:LRA=9:print_format=json`, '-f', 'null', '-']).stderr.match(/\{[\s\S]*\}/)[0]);
const done = run(['-filter_complex', `${mix},volume=${(-14 - Number(seen.input_i)).toFixed(2)}dB,alimiter=limit=${db(-1.4).toFixed(4)}:attack=2:release=60:level=false`, '-ar', '48000', '-c:a', 'pcm_s16le', out]); if (done.status) throw new Error(done.stderr.slice(-800)); rmSync(dry);
console.log(`${out}: song and effects were ${seen.input_i} LUFS, now about -14`);
