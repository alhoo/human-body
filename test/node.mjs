// Load the bodies in Node, for tests.
import fs from 'node:fs';
import './nodeCanvasShim.mjs';
const { loadHumans } = await import('../src/character.js');
export const people = await loadHumans(async (f) => {
  const b = fs.readFileSync(new URL(`../model/${f}`, import.meta.url));
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
});
