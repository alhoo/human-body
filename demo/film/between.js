// Motion blur for an act that works out every vertex on the processor: it is asked for the start and the end of the
// shutter only, and everything in the picture slides from the one to the other.

/** `update(end)` puts all below `root` where it is when the shutter opens (`end` = 0) and closes (1). Gives back `at(u)`, for any moment between, and `done()`. */
export function between(root, update) {
  const attributes = () => { const all = new Set(); root.traverse((o) => { if (o.geometry) for (const a of Object.values(o.geometry.attributes)) all.add(a); if (o.instanceMatrix) all.add(o.instanceMatrix); }); return all; };
  const before = new Map(); for (const a of attributes()) before.set(a, a.version);
  update(0);
  const first = new Map(), places = []; for (const a of attributes()) if (a.version !== before.get(a) && a.array instanceof Float32Array) first.set(a, a.array.slice());
  root.traverse((o) => places.push({ o, p: o.position.clone(), q: o.quaternion.clone(), s: o.scale.clone(), m: o.matrixWorldAutoUpdate ? null : o.matrixWorld.clone() }));
  update(1);
  const moving = [...first].map(([a, A]) => ({ a, A, B: a.array.slice() })).filter(({ A, B }) => A.length === B.length && A.some((x, i) => x !== B[i]));
  for (const e of places) { const { o } = e; e.p1 = o.position.clone(); e.q1 = o.quaternion.clone(); e.s1 = o.scale.clone(); e.m1 = e.m && o.matrixWorld.clone(); }
  function at(u) {
    for (const { a, A, B } of moving) { const to = a.array; for (let i = 0; i < to.length; i++) to[i] = A[i] + (B[i] - A[i]) * u; a.needsUpdate = true; }
    for (const { o, p, q, s, m, p1, q1, s1, m1 } of places) { o.position.lerpVectors(p, p1, u); o.quaternion.slerpQuaternions(q, q1, u); o.scale.lerpVectors(s, s1, u); if (m) { const e = o.matrixWorld.elements; for (let i = 0; i < 16; i++) e[i] = m.elements[i] + (m1.elements[i] - m.elements[i]) * u; } }
  }
  return { at, done() { for (const { a, B } of moving) { a.array.set(B); a.needsUpdate = true; } for (const { o, p1, q1, s1, m1 } of places) { o.position.copy(p1); o.quaternion.copy(q1); o.scale.copy(s1); if (m1) o.matrixWorld.copy(m1); } } };
}
