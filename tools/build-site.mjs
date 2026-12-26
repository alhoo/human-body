// Builds the public website into out/www/:   npm run site
// The page of site/ becomes the front page; the demos keep their folders. three.js comes along, so that nothing is loaded from node_modules.
// It follows links and imports from there and takes only the files that a visitor can come to. Any static host will do; every path is relative.
// `node tools/upload-site.mjs s3://bucket/folder` uploads the result compressed.
//
// The result also runs under a content security policy of 'self' alone, as on www.anomalia.io: inline styles and scripts move into files, and
// imports of three.js become paths, because an import map can only be inline. Such a policy forbids WebAssembly too, so the demos that need it
// (axilla, wind, showcase, controller) stay out, and so does the dance, which has to be baked. `STRICT=1 npm run serve` serves with that policy: open http://127.0.0.1:8833/out/www/ and look for errors in the console.
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('../', import.meta.url)), www = path.join(root, 'out/www'), three = path.join(root, 'node_modules/three');
if (!fs.existsSync(three)) { console.error('Run `npm install` first.'); process.exit(1); }

const DEMOS = ['index', 'anatomy', 'damage', 'collision', 'lipsync', 'shy'].map((n) => `demo/${n}.html`), WASM_ONLY = /^model\/(correctives\.|hair_rods\.)/;

const put = (from, to, change) => {
  const target = path.join(www, to); fs.mkdirSync(path.dirname(target), { recursive: true });
  if (change) fs.writeFileSync(target, change(fs.readFileSync(from, 'utf8'))); else fs.copyFileSync(from, target);
};
/** Replace, and stop if there is nothing to replace: a renamed path must not break the site in silence. */
const swap = (text, from, to, where) => { if (!text.includes(from)) throw new Error(`${where}: "${from}" was not found`); return text.replaceAll(from, to); };

/** Point imports of three.js at the copy in three/. `up` leads from the file to the root of the site. */
const direct = (up) => (js) => js.replace(/(\bfrom\s*|\bimport\s*\(?\s*)(['"])three(\/addons\/[^'"]+)?\2/g, (_, lead, q, addon) => `${lead}${q}${up}three${addon ?? '/build/three.module.js'}${q}`);
/** Move everything inline in a page into files beside it. */
function strict(html, to) {
  const name = path.basename(to, '.html'), dir = path.posix.dirname(to), css = [], attributes = new Map(); let scripts = 0;
  const save = (file, text) => { const target = path.join(www, dir, file); fs.mkdirSync(path.dirname(target), { recursive: true }); fs.writeFileSync(target, text); };
  html = html.replace(/^.*https:\/\/fonts\.(googleapis|gstatic)\.com.*\n/gm, ''); // other hosts are not allowed either: the system's font takes over
  html = html.replace(/<script type="importmap">[\s\S]*?<\/script>\s*/g, '');
  html = html.replace(/<script(?![^>]*\bsrc=)(?![^>]*json)([^>]*)>([\s\S]*?)<\/script>/g, (_, how, js) => { const file = `${name}.inline${++scripts}.js`; save(file, direct('../'.repeat(to.split('/').length - 1) || './')(js)); return `<script${how} src="${file}"></script>`; });
  html = html.replace(/<style[^>]*>([\s\S]*?)<\/style>/g, (_, text) => { css.push(text); return `<link rel="stylesheet" href="${name}.inline${css.length}.css">`; });
  html = html.replace(/ style="([^"]*)"/g, (_, text) => { if (!attributes.has(text)) attributes.set(text, attributes.size + 1); return ` data-css="${attributes.get(text)}"`; });
  css.forEach((text, i) => save(`${name}.inline${i + 1}.css`, text));
  if (attributes.size) { // `:not(#_)` gives a rule the weight of an attribute, and scripts can still override it
    save(`${name}.attributes.css`, [...attributes].map(([text, i]) => `[data-css="${i}"]:not(#_):not(#_) { ${text.replaceAll('&quot;', '"').replaceAll('&amp;', '&')} }\n`).join(''));
    html = swap(html, '</head>', `<link rel="stylesheet" href="${name}.attributes.css">\n</head>`, to);
  }
  return html;
}

fs.rmSync(www, { recursive: true, force: true });
const has = (f) => fs.existsSync(path.join(root, f)) && fs.statSync(path.join(root, f)).isFile(), text = (f) => fs.readFileSync(path.join(root, f), 'utf8'), near = (f, to) => path.posix.join(path.posix.dirname(f), to);
/** The files that a file names: links and media of a page, urls of a stylesheet, imports of a script. */
function named(f) {
  if (f.endsWith('.html')) return [...text(f).matchAll(/\b(?:src|href|poster)="([^"#:]+)"/g)].map((m) => near(f, m[1])).filter((t) => !/^(LICENSE|THIRD_PARTY_NOTICES\.md)$/.test(t));
  if (f.endsWith('.css')) return [...text(f).matchAll(/url\(['"]?([^'")#:]+)['"]?\)/g)].map((m) => near(f, m[1]));
  if (f.endsWith('.js')) return [...text(f).matchAll(/\b(?:from|import)\s*\(?\s*['"](\.[^'"]+\.js)['"]/g)].map((m) => near(f, m[1]));
  return [];
}
const files = new Set(['site/index.html', 'site/share.jpg', ...DEMOS, ...execFileSync('git', ['ls-files', '-co', '--exclude-standard', '-z', '--', 'model'], { cwd: root }).toString().split('\0').filter((f) => f && !WASM_ONLY.test(f) && has(f))]);
for (const f of files) {
  for (const to of named(f)) { if (!has(to)) throw new Error(`${f} names ${to}, which does not exist`); if (to.endsWith('.html') && !files.has(to)) throw new Error(`${f} links to ${to}, which is not part of the website`); files.add(to); }
  const from = path.join(root, f), up = '../'.repeat(f.split('/').length - 1);
  if (f === 'site/index.html') put(from, 'index.html', (s) => strict(swap(swap(swap(s, '"../LICENSE"', '"LICENSE.txt"', f), '"../THIRD_PARTY_NOTICES.md"', '"THIRD_PARTY_NOTICES.txt"', f), '"../demo/', '"demo/', f), 'index.html'));
  else if (f.startsWith('site/')) put(from, f.slice(5));
  else if (f.endsWith('.html')) put(from, f, (s) => strict(s, f));
  else if (f.endsWith('.js')) put(from, f, direct(up));
  else put(from, f);
}
for (const f of ['three.module.js', 'three.core.js']) put(path.join(three, 'build', f), `three/build/${f}`);
put(path.join(three, 'LICENSE'), 'three/LICENSE.txt');
const wanted = new Set([...files].filter((f) => /\.(js|html)$/.test(f)).flatMap((f) => [...text(f).matchAll(/three\/addons\/([\w/.-]+\.js)/g)].map((m) => m[1])));
for (const f of wanted) { // and what those import in turn
  put(path.join(three, 'examples/jsm', f), `three/addons/${f}`, direct('../'.repeat(f.split('/').length + 1)));
  for (const m of fs.readFileSync(path.join(three, 'examples/jsm', f), 'utf8').matchAll(/from\s+['"](\.[^'"]+)['"]/g)) wanted.add(path.posix.join(path.posix.dirname(f), m[1]));
}
put(path.join(root, 'LICENSE'), 'LICENSE.txt'); put(path.join(root, 'THIRD_PARTY_NOTICES.md'), 'THIRD_PARTY_NOTICES.txt');

let count = 0, bytes = 0; (function walk(d) { for (const e of fs.readdirSync(d, { withFileTypes: true })) { const p = path.join(d, e.name); if (e.isDirectory()) walk(p); else { count++; bytes += fs.statSync(p).size; } } })(www);
console.log(`out/www: ${count} files, ${(bytes / 1e6).toFixed(0)} MB`);
