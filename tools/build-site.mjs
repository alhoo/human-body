// Builds the public website into out/www/:   npm run site
// The page of site/ becomes the front page; the demos keep their folders. three.js comes along, so that nothing is loaded from node_modules.
// It takes only what git would take, so baked files, scratch files and tools stay behind. Any static host will do; every path is relative.
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('../', import.meta.url)), www = path.join(root, 'out/www'), three = path.join(root, 'node_modules/three');
const WEB = new Set(['.html', '.css', '.js', '.json', '.bin', '.wasm', '.svg', '.png', '.jpg', '.webp', '.mp3', '.mp4', '.vtt', '.woff2']);
if (!fs.existsSync(three)) { console.error('Run `npm install` first.'); process.exit(1); }

const put = (from, to, change) => {
  const target = path.join(www, to); fs.mkdirSync(path.dirname(target), { recursive: true });
  if (change) fs.writeFileSync(target, change(fs.readFileSync(from, 'utf8'))); else fs.copyFileSync(from, target);
};
/** Replace, and stop if there is nothing to replace: a renamed path must not break the site in silence. */
const swap = (text, from, to, where) => { if (!text.includes(from)) throw new Error(`${where}: "${from}" was not found`); return text.replaceAll(from, to); };

fs.rmSync(www, { recursive: true, force: true });
const files = execFileSync('git', ['ls-files', '-co', '--exclude-standard', '-z', '--', 'site', 'demo', 'src', 'model'], { cwd: root, maxBuffer: 1 << 26 }).toString().split('\0').filter((f) => f && WEB.has(path.extname(f)) && fs.existsSync(path.join(root, f)));
for (const f of files) {
  const from = path.join(root, f), up = '../'.repeat(f.split('/').length - 1);
  if (f === 'site/index.html') put(from, 'index.html', (s) => swap(swap(swap(s, '"../LICENSE"', '"LICENSE.txt"', f), '"../THIRD_PARTY_NOTICES.md"', '"THIRD_PARTY_NOTICES.txt"', f), '"../demo/', '"demo/', f));
  else if (f.startsWith('site/')) put(from, f.slice(5));
  else if (f === 'demo/showcase.js') put(from, f, (s) => swap(s, '../site/media/', '../media/', f));
  else if (f.startsWith('demo/') && f.endsWith('.html')) put(from, f, (s) => swap(swap(s, '/node_modules/three/build/', `${up}three/build/`, f), '/node_modules/three/examples/jsm/', `${up}three/addons/`, f));
  else put(from, f);
}
for (const f of ['three.module.js', 'three.core.js']) put(path.join(three, 'build', f), `three/build/${f}`);
put(path.join(three, 'LICENSE'), 'three/LICENSE.txt');
const wanted = new Set(files.filter((f) => /\.(js|html)$/.test(f)).flatMap((f) => [...fs.readFileSync(path.join(root, f), 'utf8').matchAll(/three\/addons\/([\w/.-]+\.js)/g)].map((m) => m[1])));
for (const f of wanted) { // and what those import in turn
  put(path.join(three, 'examples/jsm', f), `three/addons/${f}`);
  for (const m of fs.readFileSync(path.join(three, 'examples/jsm', f), 'utf8').matchAll(/from\s+['"](\.[^'"]+)['"]/g)) wanted.add(path.posix.join(path.posix.dirname(f), m[1]));
}
put(path.join(root, 'LICENSE'), 'LICENSE.txt'); put(path.join(root, 'THIRD_PARTY_NOTICES.md'), 'THIRD_PARTY_NOTICES.txt');

let count = 0, bytes = 0; (function walk(d) { for (const e of fs.readdirSync(d, { withFileTypes: true })) { const p = path.join(d, e.name); if (e.isDirectory()) walk(p); else { count++; bytes += fs.statSync(p).size; } } })(www);
console.log(`out/www: ${count} files, ${(bytes / 1e6).toFixed(0)} MB`);
