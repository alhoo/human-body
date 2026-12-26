// Renders BOTH 1080p zoomed showcase videos in one 3-tab Metal-GPU session:
//   1. out/dance-slowmo.mp4   (22.2 s, 0.25x-0.35x slow-motion macro close-ups)
//   2. out/dance-realtime.mp4 (15.0 s, 1.0x real-time continuous dance across the same zoomed & spin views, also copied to out/dance.mp4)
import fs from 'node:fs';
import { spawn } from 'node:child_process';
import { chromium } from 'playwright';

const fps = +(process.argv[2] || 30);
const PAGES = +(process.env.PAGES || 3);

// 0.25x - 0.35x slow-motion zoomed shots
const SLOWMO_SHOTS = [
  {
    name: 'SlowMo 1 (0.30x): 3/4 Front Bust (+460cc), Cleavage, Toned Tummy & Hair Shimmy-Bounce (White Bikini)',
    from: 1.10,
    to: 2.48,
    speed: 0.30,
    opts: { dress: 'bikini', only: 'body', cut: 'cor', cam: [-0.62, 1.32, 1.58], target: [0.0, 1.26, 0.03], fov: 28, trackHip: 0.45 },
  },
  {
    name: 'SlowMo 2 (0.30x): 3/4 Rear Gluteus Maximus (+285cc) Shake & Bare Thighs (+240cc) in White Bikini',
    from: 4.30,
    to: 5.80,
    speed: 0.30,
    opts: { dress: 'bikini', only: 'body', cut: 'cor', cam: [-0.46, 0.90, -1.24], target: [0.0, 0.88, -0.04], fov: 26, trackHip: 0.50 },
  },
  {
    name: 'SlowMo 3 (0.25x): Split Zoom — Sheer Body + Parasagittal Breast/Tummy/Glute Slice Freeze-Rebound',
    from: 6.42,
    to: 7.62,
    speed: 0.25,
    opts: { dress: 'sheer', only: null, cut: 'sag', apart: 0.48, cam: [1.74, 1.06, 0.94], target: [0.04, 1.01, -0.02], fov: 29, trackHip: 0 },
  },
  {
    name: 'SlowMo 4 (0.35x): Lower-Body Bare Thighs, Glutes & Shaking Sheer Mini-Dress Impact Waves',
    from: 8.35,
    to: 9.75,
    speed: 0.35,
    opts: { dress: 'sheer', only: 'body', cut: 'cor', cam: [0.58, 0.81, 1.40], target: [0.0, 0.81, 0.0], fov: 27, trackHip: 0.40 },
  },
  {
    name: 'SlowMo 5 (0.30x): Medium Zoom — Final Double-Pop into Poised Stance Freeze Ringdown',
    from: 13.32,
    to: 14.46,
    speed: 0.30,
    opts: { dress: 'sheer', only: 'body', cut: 'cor', cam: [-0.70, 1.23, 1.86], target: [0.0, 1.17, 0.02], fov: 29, trackHip: 0.35 },
  },
];

// Continuous 0.0 -> 15.0 s at 1.0x real-time speed across the zoomed & full-spin camera cuts
const REALTIME_SHOTS = [
  {
    name: '1x Realtime 1 (0.00-3.85s): 3/4 Front Bust (+460cc), Toned Tummy & Hair Shimmy-Bounce (White Bikini)',
    from: 0.00,
    to: 3.85,
    speed: 1.0,
    opts: { dress: 'bikini', only: 'body', cut: 'cor', cam: [-0.62, 1.32, 1.58], target: [0.0, 1.26, 0.03], fov: 28, trackHip: 0.45 },
  },
  {
    name: '1x Realtime 2 (3.85-6.55s): 3/4 Rear Gluteus Maximus Shake & Bare Thighs in White Bikini',
    from: 3.85,
    to: 6.55,
    speed: 1.0,
    opts: { dress: 'bikini', only: 'body', cut: 'cor', cam: [-0.46, 0.90, -1.24], target: [0.0, 0.88, -0.04], fov: 26, trackHip: 0.50 },
  },
  {
    name: '1x Realtime 3 (6.55-7.85s): Split Zoom — Sheer Body + Parasagittal Slice Freeze-Rebound',
    from: 6.55,
    to: 7.85,
    speed: 1.0,
    opts: { dress: 'sheer', only: null, cut: 'sag', apart: 0.48, cam: [1.74, 1.06, 0.94], target: [0.04, 1.01, -0.02], fov: 29, trackHip: 0 },
  },
  {
    name: '1x Realtime 4 (7.85-10.55s): Lower-Body Thighs, Glutes & Shaking Sheer Mini-Dress',
    from: 7.85,
    to: 10.55,
    speed: 1.0,
    opts: { dress: 'sheer', only: 'body', cut: 'cor', cam: [0.58, 0.81, 1.40], target: [0.0, 0.81, 0.0], fov: 27, trackHip: 0.40 },
  },
  {
    name: '1x Realtime 5 (10.55-15.00s): Medium-Full Sheer Double-Spin Flare & Final Freeze Ringdown',
    from: 10.55,
    to: 15.00,
    speed: 1.0,
    opts: { dress: 'sheer', only: 'body', cut: 'cor', cam: [-0.78, 1.12, 2.38], target: [0.0, 1.02, 0.0], fov: 30, trackHip: 0.30 },
  },
];

const browser = await chromium.launch({
  channel: 'chrome',
  args: ['--headless=new', '--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist'],
});
console.log(`Launching ${PAGES} Metal-GPU Chrome tabs and loading 100fps scene/tissue/cloth...`);
const openTab = async (idx) => {
  const p = await browser.newPage({ viewport: { width: 1920, height: 1080 } });
  p.on('pageerror', (e) => console.error(`[tab ${idx}] pageerror:`, e.message));
  await p.goto(`${process.env.BASE_URL ?? 'http://127.0.0.1:8833'}/demo/dance/index.html?ratio=1&t=0`);
  await p.waitForFunction(() => document.title === 'ready', null, { timeout: 240000 });
  console.log(`  Tab ${idx + 1}/${PAGES} ready`);
  return p;
};
const tabs = await Promise.all(Array.from({ length: PAGES }, (_, i) => openTab(i)));

async function renderSequence(shots, outFile) {
  fs.mkdirSync('out', { recursive: true });
  const t0 = Date.now();
  const shotFrames = shots.map((shot) => {
    const count = Math.round(((shot.to - shot.from) / shot.speed) * fps);
    const times = Array.from({ length: count }, (_, k) => shot.from + (k / count) * (shot.to - shot.from));
    return { ...shot, times };
  });
  const totalFrames = shotFrames.reduce((s, sh) => s + sh.times.length, 0);
  const results = new Array(shotFrames.length);
  let nextIdx = 0, doneFrames = 0;

  const worker = async (page, wId) => {
    while (nextIdx < shotFrames.length) {
      const idx = nextIdx++;
      const sh = shotFrames[idx];
      console.log(`[worker ${wId}] Starting ${sh.name} (${sh.times.length} frames)`);
      await page.evaluate((opts) => window.dance.setShot(opts), sh.opts);
      const bufs = [];
      for (let k = 0; k < sh.times.length; k++) {
        const b64 = await page.evaluate((t) => {
          window.dance.show(t);
          return document.getElementById('view').toDataURL('image/jpeg', 0.95).slice(23);
        }, sh.times[k]);
        bufs.push(Buffer.from(b64, 'base64'));
        doneFrames++;
        if (doneFrames % 25 === 0) {
          process.stderr.write(`\r  ${outFile}: ${doneFrames}/${totalFrames} frames (${((Date.now() - t0) / doneFrames).toFixed(0)} ms/frame eff)   `);
        }
      }
      results[idx] = bufs;
    }
  };

  await Promise.all(tabs.map((p, i) => worker(p, i + 1)));

  const ff = spawn('ffmpeg', [
    '-y', '-loglevel', 'error',
    '-f', 'image2pipe', '-framerate', String(fps), '-c:v', 'mjpeg', '-i', '-',
    '-c:v', 'libx264', '-preset', 'medium', '-crf', '16', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
    outFile,
  ], { stdio: ['pipe', 'inherit', 'inherit'] });

  for (const bufs of results) {
    for (const b of bufs) {
      if (!ff.stdin.write(b)) await new Promise((r) => ff.stdin.once('drain', r));
    }
  }
  ff.stdin.end();
  await new Promise((r) => ff.on('close', r));
  console.log(`\nSaved ${outFile}: ${totalFrames} frames (${(totalFrames / fps).toFixed(1)} s) in ${((Date.now() - t0) / 1000).toFixed(0)} s`);
}

await renderSequence(SLOWMO_SHOTS, 'out/dance-slowmo.mp4');
await renderSequence(REALTIME_SHOTS, 'out/dance-realtime.mp4');
fs.copyFileSync('out/dance-realtime.mp4', 'out/dance.mp4');
await browser.close();
