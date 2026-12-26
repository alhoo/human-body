// Bakes the soft-tissue dance (demo/dance/) on this computer:   npm run bake [-- --force]
// Builds the solver, then runs its three steps into demo/dance/out/ (about 750 MB, git-ignored). Finished steps are kept; --force starts over.
import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const dance = fileURLToPath(new URL('../demo/dance/', import.meta.url)), out = path.join(dance, 'out'), force = process.argv.includes('--force');
const mac = process.platform === 'darwin', portable = !mac || process.env.NEDO_PORTABLE === '1', cc = process.env.CC || 'clang';
const at = (name) => path.join(out, name), fail = (why) => { console.error(`\nbake: ${why}`); process.exit(1); };

function run(command, args) {
  const r = spawnSync(command, args, { cwd: dance, stdio: 'inherit' });
  if (r.error?.code === 'ENOENT') fail(command === cc ? `${cc} was not found. ${mac ? 'Install it with: xcode-select --install' : 'Install clang and the blocks runtime, on Debian or Ubuntu: sudo apt install clang libblocksruntime-dev'}` : `${command} was not found`);
  return !r.error && r.status === 0;
}
/** Run one step unless its result is there. It writes to a side file first, so that a stopped bake never looks finished. */
function step(label, name, args) {
  if (fs.existsSync(at(name)) && !force) { console.log(`- ${label}: kept demo/dance/out/${name}`); return; }
  const began = Date.now(), side = `${name}.partial`; console.log(`\n- ${label}`);
  const ok = run(path.join(dance, 'nedo'), args(at(side)));
  for (const f of fs.readdirSync(path.dirname(at(side)))) if (f.startsWith(`${path.basename(side)}.`)) fs.rmSync(path.join(path.dirname(at(side)), f)); // the solver's own restart points
  if (!ok) { fs.rmSync(at(side), { force: true }); fail(`${label} failed`); }
  fs.renameSync(at(side), at(name)); console.log(`  ${((Date.now() - began) / 1000).toFixed(0)} s, ${(fs.statSync(at(name)).size / 1e6).toFixed(0)} MB`);
}

if (process.platform === 'win32') fail('Windows is not supported; use WSL.');
fs.mkdirSync(out, { recursive: true });
console.log('- Building the solver');
const native = process.arch === 'arm64' ? '-mcpu=native' : '-march=native';
if (!run(cc, ['-O3', '-ffast-math', '-fno-finite-math-only', native, '-fblocks', ...(portable ? ['-DNEDO_PORTABLE'] : []), 'nedo.c', '-o', 'nedo', ...(portable ? ['-lm', '-lpthread', ...(mac ? [] : ['-lBlocksRuntime'])] : ['-framework', 'Accelerate'])])) fail('the solver did not compile');

// the long dance, then the short one of the film's satin shot (demo/dance/swing.js)
for (const [dance, dir, minutes] of [[null, '', '10 minutes or more'], ['swing', 'swing/', 'some 5 minutes']]) {
  const scene = `${dir}scene.bin`, tissues = `${dir}tissues.json`; if (dance) console.log(`\n- The short dance, ${dance}`);
  if (fs.existsSync(at(scene)) && fs.existsSync(at(tissues)) && !force) console.log(`- Body, dress and motion: kept demo/dance/out/${scene}`);
  else {
    console.log('\n- Body, dress and motion (about 20 s)');
    if (!run(process.execPath, ['--no-warnings', 'bake.mjs', 'scene', ...(dance ? [dance] : [])])) { for (const f of [scene, tissues]) fs.rmSync(at(f), { force: true }); fail('the scene was not written. Run `npm install` first if three is missing.'); }
  }
  step('Soft tissue (about a minute)', `${dir}tissue.bin`, (to) => ['tissue', at(scene), to]);
  step(`Dress (the long one, ${minutes})`, `${dir}cloth.bin`, (to) => ['cloth', at(scene), at(`${dir}tissue.bin`), to]);
}
console.log('\nDone. Start `npm run serve` and open http://127.0.0.1:8833/demo/dance/');
