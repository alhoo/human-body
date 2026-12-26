// Uploads out/www/ (npm run site) to a folder of an S3 website, with brotli where it helps:
//
//   node tools/upload-site.mjs s3://www.anomalia.io/human-body [--dry]
//
// S3 does not compress, and CloudFront leaves .bin files as they are, so files are compressed here and stored with `content-encoding: br`.
// Compressed files are kept in out/www-br/ by content, because the shapes take a minute each. Files in that folder of the bucket that are
// not part of the website any more are deleted. Needs the AWS command line, signed in.
import { execFileSync } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
import zlib from 'node:zlib';

const root = fileURLToPath(new URL('../', import.meta.url)), www = path.join(root, 'out/www'), kept = path.join(root, 'out/www-br'), stage = path.join(root, 'out/www-upload');
const [to, ...rest] = process.argv.slice(2).filter((a) => a !== '--dry'), dry = process.argv.includes('--dry');
if (rest.length || !/^s3:\/\/[^/]+\/[^/].*[^/]$/.test(to ?? '')) { console.error('Usage: node tools/upload-site.mjs s3://bucket/folder [--dry]   (a folder is needed: files outside the website are deleted there)'); process.exit(1); }
if (!fs.existsSync(path.join(www, 'index.html'))) { console.error('Run `npm run site` first.'); process.exit(1); }

const TYPES = { '.html': 'text/html; charset=utf-8', '.css': 'text/css; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.json': 'application/json', '.svg': 'image/svg+xml', '.vtt': 'text/vtt; charset=utf-8', '.bin': 'application/octet-stream', '.txt': 'text/plain; charset=utf-8', '.mp4': 'video/mp4', '.webp': 'image/webp', '.jpg': 'image/jpeg' };
const SMALL = new Set(['.html', '.css', '.js', '.json', '.svg', '.bin']), brotli = promisify(zlib.brotliCompress), P = zlib.constants;
const files = fs.readdirSync(www, { recursive: true, withFileTypes: true }).filter((e) => e.isFile()).map((e) => path.relative(www, path.join(e.parentPath, e.name)));
fs.rmSync(stage, { recursive: true, force: true }); fs.mkdirSync(kept, { recursive: true });

let raw = 0, sent = 0; const groups = new Map(), queue = [...files];
await Promise.all(Array.from({ length: 3 }, async () => {
  for (let f; (f = queue.pop()); ) {
    const type = path.extname(f), from = path.join(www, f), bytes = fs.readFileSync(from); if (!TYPES[type]) throw new Error(`${f}: what kind of file is this?`);
    let source = from; const small = SMALL.has(type);
    if (small) {
      source = path.join(kept, `${crypto.createHash('sha256').update(bytes).digest('hex')}.br`);
      if (!fs.existsSync(source)) { fs.writeFileSync(`${source}.part`, await brotli(bytes, { params: { [P.BROTLI_PARAM_QUALITY]: 11, [P.BROTLI_PARAM_LGWIN]: 24, [P.BROTLI_PARAM_SIZE_HINT]: bytes.length } })); fs.renameSync(`${source}.part`, source); }
    }
    const group = `${type}`, target = path.join(stage, group.slice(1), f); fs.mkdirSync(path.dirname(target), { recursive: true }); fs.copyFileSync(source, target);
    raw += bytes.length; sent += fs.statSync(source).size; groups.set(group, { type, small });
  }
}));
console.log(`${files.length} files, ${(raw / 1e6).toFixed(1)} MB, compressed ${(sent / 1e6).toFixed(1)} MB`);

const aws = (...a) => execFileSync('aws', [...a, ...(dry ? ['--dryrun'] : [])], { stdio: 'inherit' });
for (const [group, { type, small }] of [...groups].sort(([a], [b]) => (a === '.html') - (b === '.html'))) { // pages last, when what they need is there
  const media = ['.mp4', '.webp', '.jpg'].includes(type);
  aws('s3', 'cp', path.join(stage, group.slice(1)), to, '--recursive', '--only-show-errors', '--content-type', TYPES[type], '--cache-control', media ? 'public, max-age=86400' : 'no-cache', ...(small ? ['--content-encoding', 'br'] : []));
}
const [, bucket, folder] = /^s3:\/\/([^/]+)\/(.+)$/.exec(to), there = JSON.parse(execFileSync('aws', ['s3api', 'list-objects-v2', '--bucket', bucket, '--prefix', `${folder}/`, '--query', 'Contents[].Key', '--output', 'json'], { maxBuffer: 1 << 26 }).toString()) ?? [], mine = new Set(files.map((f) => `${folder}/${f}`));
for (const key of there.filter((k) => !mine.has(k))) { console.log(`${dry ? 'would delete' : 'delete'} ${key}`); aws('s3', 'rm', `s3://${bucket}/${key}`, '--only-show-errors'); }
fs.rmSync(stage, { recursive: true, force: true });
