// Bakes the soft-tissue dance (demo/dance/) on this computer:   npm run bake [-- --force]
// Builds the solver, then runs its three steps into demo/dance/out/ (about 600 MB, git-ignored). Finished steps are kept; --force starts over.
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
  for (const f of fs.readdirSync(out)) if (f.startsWith(`${side}.`)) fs.rmSync(at(f)); // the solver's own restart points
  if (!ok) { fs.rmSync(at(side), { force: true }); fail(`${label} failed`); }
  fs.renameSync(at(side), at(name)); console.log(`  ${((Date.now() - began) / 1000).toFixed(0)} s, ${(fs.statSync(at(name)).size / 1e6).toFixed(0)} MB`);
}

if (process.platform === 'win32') fail('Windows is not supported; use WSL.');
fs.mkdirSync(out, { recursive: true });
console.log('- Building the solver');
const native = process.arch === 'arm64' ? '-mcpu=native' : '-march=native';
if (!run(cc, ['-O3', '-ffast-math', '-fno-finite-math-only', native, '-fblocks', ...(portable ? ['-DNEDO_PORTABLE'] : []), 'nedo.c', '-o', 'nedo', ...(portable ? ['-lm', '-lpthread', ...(mac ? [] : ['-lBlocksRuntime'])] : ['-framework', 'Accelerate'])])) fail('the solver did not compile');

if (fs.existsSync(at('scene.bin')) && fs.existsSync(at('tissues.json')) && !force) console.log('- Body, dress and motion: kept demo/dance/out/scene.bin');
else {
  console.log('\n- Body, dress and motion (about 20 s)');
  if (!run(process.execPath, ['--no-warnings', 'bake.mjs', 'scene'])) { for (const f of ['scene.bin', 'tissues.json']) fs.rmSync(at(f), { force: true }); fail('the scene was not written. Run `npm install` first if three is missing.'); }
}
step('Soft tissue (about a minute)', 'tissue.bin', (to) => ['tissue', at('scene.bin'), to]);
step('Dress (the long one, 10 minutes or more)', 'cloth.bin', (to) => ['cloth', at('scene.bin'), at('tissue.bin'), to]);
console.log('\nDone. Start `npm run serve` and open http://127.0.0.1:8833/demo/dance/');
