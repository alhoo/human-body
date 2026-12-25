// Minimal browser-API stand-ins so Three.js procedural canvas textures run in Node tests.
import fs from 'node:fs';
import { fileURLToPath } from 'node:url';

export function installNodeShims() {
  if (globalThis.__humanBodyNodeShims) return;
  globalThis.__humanBodyNodeShims = true;
  const origFetch = globalThis.fetch;
  globalThis.fetch = async (url, init) => {
    const u = typeof url === 'string' ? url : (url.url ?? url.href);
    if (u.startsWith('blob:')) {
      return {
        ok: true, status: 200, url: u, headers: new Headers(), body: undefined,
        blob: async () => new Blob([new Uint8Array(16)]),
        arrayBuffer: async () => new ArrayBuffer(16),
      };
    }
    if (u.startsWith('file://')) {
      const p = fileURLToPath(u);
      const buf = fs.readFileSync(p);
      return {
        ok: true, status: 200, url: u,
        headers: new Headers({ 'content-length': String(buf.byteLength) }),
        body: undefined,
        text: async () => buf.toString('utf8'),
        arrayBuffer: async () => buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength),
        json: async () => JSON.parse(buf.toString('utf8')),
      };
    }
    return origFetch(url, init);
  };
  globalThis.createImageBitmap ??= async () => ({ width: 8, height: 8, close() {} });
  globalThis.self ??= globalThis;
  globalThis.document ??= {
    createElement(tag) {
      if (tag !== 'canvas') return {};
      return {
        width: 8, height: 8,
        getContext() {
          return {
            drawImage() {}, fillRect() {}, clearRect() {}, beginPath() {}, fill() {}, arc() {},
            getImageData: (_x, _y, w, h) => ({ width: w, height: h, data: new Uint8ClampedArray(Math.max(1, w) * Math.max(1, h) * 4).fill(180) }),
            createImageData: (w, h) => ({ width: w, height: h, data: new Uint8ClampedArray(Math.max(1, w) * Math.max(1, h) * 4) }),
            putImageData() {}, save() {}, restore() {}, translate() {}, rotate() {}, scale() {},
            createLinearGradient: () => ({ addColorStop() {} }),
            createRadialGradient: () => ({ addColorStop() {} }),
            measureText: () => ({ width: 10 }), fillText() {}, stroke() {}, moveTo() {}, lineTo() {},
          };
        },
      };
    },
  };
}

installNodeShims();
