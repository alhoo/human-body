// Off-thread Web Worker simulation runner for NeDO hair rods (Phase 6.2).
//
// Runs `hair_rods.wasm` (or embedded JS banded Cholesky fallback) off the main thread:
//   - Zero-copy `SharedArrayBuffer` path when `globalThis.crossOriginIsolated` is true
//   - Double-buffered transferable `Float64Array` ping-pong path (+1 frame interpolated) otherwise
//   - Clean inline fallback when `Worker` is unavailable (e.g. restricted sandboxes or SSR)

import { getCompiledHairRodsWasm } from './nedo/rodsWasm.js';

const WORKER_SOURCE = /* js */`
let wasmInst = null;
let memSlots = null;
let count = 0, n = 0;
let rest, restF, natural, hArr, stiff;
let x, v, frames, head;
let shared = null;

function ensureWasm(wasmModule) {
  if (!wasmModule) return false;
  wasmInst = new WebAssembly.Instance(wasmModule);
  const C = wasmInst.exports;
  const N = count * n, Sg = n - 1, M = Math.max(1, (n - 2) * 3);
  const put = (len, init) => {
    const ptr = C.alloc(len * 8);
    if (init) new Float64Array(C.memory.buffer, ptr, len).set(init);
    return { ptr, len };
  };
  memSlots = {
    pH: put(12), pParams: put(14),
    pRest: put(N * 3, rest), pRestF: put(count * Sg * 9, restF), pNatural: put(N * 3, natural),
    pHArr: put(count, hArr), pStiff: put(count, stiff),
    pClear: put(N), pHeld: put(N), pCrowd: put(N), pShield: put(N),
    pDrift: put(N * 3), pAirVel: put(N * 3), pPull: put(N * 3), pPlane: put(N * 8),
    pHead: put(9, head), pF: put(count * Sg * 9, frames),
    pX: put(N * 3, x), pV: put(N * 3, v),
    pA: put(M * 9), pB: put(M),
  };
  return true;
}

function view(slot) {
  return new Float64Array(wasmInst.exports.memory.buffer, slot.ptr, slot.len);
}

function stepWasm(dt, H, params, clear, held, crowd, shield, drift, airVel, pull, plane) {
  const C = wasmInst.exports, S = memSlots;
  view(S.pH).set(H);
  view(S.pParams).set(params);
  view(S.pClear).set(clear);
  view(S.pHeld).set(held);
  view(S.pCrowd).set(crowd);
  view(S.pShield).set(shield);
  view(S.pDrift).set(drift);
  view(S.pAirVel).set(airVel);
  view(S.pPull).set(pull);
  view(S.pPlane).set(plane);
  view(S.pHead).set(head);
  view(S.pX).set(x);
  view(S.pV).set(v);

  C.stepStrands(
    count, n, dt,
    S.pH.ptr, S.pParams.ptr, S.pRest.ptr, S.pRestF.ptr, S.pNatural.ptr,
    S.pHArr.ptr, S.pStiff.ptr, S.pClear.ptr, S.pHeld.ptr, S.pCrowd.ptr, S.pShield.ptr,
    S.pDrift.ptr, S.pAirVel.ptr, S.pPull.ptr, S.pPlane.ptr, S.pHead.ptr,
    S.pF.ptr, S.pX.ptr, S.pV.ptr, S.pA.ptr, S.pB.ptr
  );

  x.set(view(S.pX));
  v.set(view(S.pV));
  frames.set(view(S.pF));
  head.set(view(S.pHead));
  plane.set(view(S.pPlane));
}

self.onmessage = (ev) => {
  const msg = ev.data;
  if (msg.type === 'init') {
    count = msg.count;
    n = msg.n;
    rest = new Float64Array(msg.rest);
    restF = new Float64Array(msg.restFrames);
    natural = new Float64Array(msg.natural);
    hArr = new Float64Array(msg.h);
    stiff = new Float64Array(msg.stiff);
    x = new Float64Array(msg.x);
    v = new Float64Array(msg.v);
    frames = new Float64Array(msg.frames);
    head = new Float64Array(msg.head);
    if (msg.sharedBuffer) {
      shared = {
        ctrl: new Int32Array(msg.sharedBuffer, 0, 4),
        floats: new Float64Array(msg.sharedBuffer, 16),
        layout: msg.layout,
      };
    }
    if (msg.wasmModule) ensureWasm(msg.wasmModule);
    self.postMessage({ type: 'ready', hasWasm: !!wasmInst });
    return;
  }

  if (msg.type === 'reset') {
    x.set(msg.x);
    v.set(msg.v);
    head.set(msg.head);
    return;
  }

  if (msg.type === 'step') {
    const t0 = performance.now();
    if (shared && msg.shared) {
      const F = shared.floats, L = shared.layout;
      const steps = msg.steps || 1, h = msg.dt / steps;
      const Lhead = F.subarray(L.lastHead, L.lastHead + 12);
      const Chead = F.subarray(L.head, L.head + 12);
      const Hinterp = new Float64Array(12);
      const params = F.subarray(L.params, L.params + 14);
      const clear = F.subarray(L.clear, L.clear + L.N);
      const held = F.subarray(L.held, L.held + L.N);
      const crowd = F.subarray(L.crowd, L.crowd + L.N);
      const shield = F.subarray(L.shield, L.shield + L.N);
      const drift = F.subarray(L.drift, L.drift + L.N * 3);
      const airVel = F.subarray(L.airVel, L.airVel + L.N * 3);
      const pull = F.subarray(L.pull, L.pull + L.N * 3);
      const plane = F.subarray(L.plane, L.plane + L.N * 8);

      if (wasmInst) {
        for (let s = 1; s <= steps; s++) {
          const t = s / steps;
          for (let k = 0; k < 12; k++) Hinterp[k] = Lhead[k] + (Chead[k] - Lhead[k]) * t;
          stepWasm(h, Hinterp, params, clear, held, crowd, shield, drift, airVel, pull, plane);
        }
      }
      F.set(x, L.outX);
      F.set(v, L.outV);
      F.set(frames, L.outF);
      Atomics.store(shared.ctrl, 0, 2);
      self.postMessage({ type: 'done', shared: true, workerMs: performance.now() - t0 });
      return;
    }

    // Transferable ping-pong buffer mode
    const buf = new Float64Array(msg.inBuf);
    const L = msg.layout;
    const steps = msg.steps || 1, h = msg.dt / steps;
    const Lhead = buf.subarray(L.lastHead, L.lastHead + 12);
    const Chead = buf.subarray(L.head, L.head + 12);
    const Hinterp = new Float64Array(12);
    const params = buf.subarray(L.params, L.params + 14);
    const clear = buf.subarray(L.clear, L.clear + L.N);
    const held = buf.subarray(L.held, L.held + L.N);
    const crowd = buf.subarray(L.crowd, L.crowd + L.N);
    const shield = buf.subarray(L.shield, L.shield + L.N);
    const drift = buf.subarray(L.drift, L.drift + L.N * 3);
    const airVel = buf.subarray(L.airVel, L.airVel + L.N * 3);
    const pull = buf.subarray(L.pull, L.pull + L.N * 3);
    const plane = buf.subarray(L.plane, L.plane + L.N * 8);

    if (wasmInst) {
      for (let s = 1; s <= steps; s++) {
        const t = s / steps;
        for (let k = 0; k < 12; k++) Hinterp[k] = Lhead[k] + (Chead[k] - Lhead[k]) * t;
        stepWasm(h, Hinterp, params, clear, held, crowd, shield, drift, airVel, pull, plane);
      }
    }
    const outBuf = new Float64Array(msg.outBuf);
    outBuf.set(x, 0);
    outBuf.set(v, L.N * 3);
    outBuf.set(frames, L.N * 6);
    self.postMessage(
      { type: 'done', shared: false, inBuf: buf.buffer, outBuf: outBuf.buffer, workerMs: performance.now() - t0 },
      [buf.buffer, outBuf.buffer],
    );
  }
};
`;

function computeLayout(count, n) {
  const N = count * n, Sg = n - 1;
  let cur = 0;
  const take = (len) => { const start = cur; cur += len; return start; };
  return {
    N,
    lastHead: take(12),
    head: take(12),
    params: take(14),
    clear: take(N),
    held: take(N),
    crowd: take(N),
    shield: take(N),
    drift: take(N * 3),
    airVel: take(N * 3),
    pull: take(N * 3),
    plane: take(N * 8),
    outX: take(N * 3),
    outV: take(N * 3),
    outF: take(count * Sg * 9),
    totalFloats: cur,
  };
}

export function createHairSimWorker(strands, {
  wasmModule = getCompiledHairRodsWasm(),
  preferShared = true,
} = {}) {
  const canBrowserWorker = typeof Worker === 'function' && typeof Blob === 'function' && typeof URL?.createObjectURL === 'function';
  if (!canBrowserWorker || !wasmModule || strands.hasActiveTwist()) {
    return null;
  }

  const { count, n } = strands, Sg = n - 1;
  const layout = computeLayout(count, n);
  const canShared = preferShared && globalThis.crossOriginIsolated === true && typeof SharedArrayBuffer !== 'undefined';

  const blobUrl = URL.createObjectURL(new Blob([WORKER_SOURCE], { type: 'application/javascript' }));
  let worker;
  try {
    worker = new Worker(blobUrl);
  } catch {
    URL.revokeObjectURL(blobUrl);
    return null;
  }

  let sharedBuffer = null, sharedCtrl = null, sharedFloats = null;
  let pingIn = null, pingOut = null;
  if (canShared) {
    sharedBuffer = new SharedArrayBuffer(16 + layout.totalFloats * 8);
    sharedCtrl = new Int32Array(sharedBuffer, 0, 4);
    sharedFloats = new Float64Array(sharedBuffer, 16);
  } else {
    pingIn = new Float64Array(layout.outX);
    pingOut = new Float64Array(layout.N * 6 + count * Sg * 9);
  }

  const prevX = Float64Array.from(strands.x);
  const currX = Float64Array.from(strands.x);
  let busy = false;
  let ready = false;
  let lastWorkerMs = 0;

  worker.onmessage = (ev) => {
    const msg = ev.data;
    if (msg.type === 'ready') {
      ready = true;
      return;
    }
    if (msg.type === 'done') {
      busy = false;
      lastWorkerMs = msg.workerMs ?? 0;
      prevX.set(currX);
      if (msg.shared && sharedFloats) {
        currX.set(sharedFloats.subarray(layout.outX, layout.outX + layout.N * 3));
        strands.v.set(sharedFloats.subarray(layout.outV, layout.outV + layout.N * 3));
        strands.frames.set(sharedFloats.subarray(layout.outF, layout.outF + count * Sg * 9));
      } else {
        pingIn = new Float64Array(msg.inBuf);
        pingOut = new Float64Array(msg.outBuf);
        currX.set(pingOut.subarray(0, layout.N * 3));
        strands.v.set(pingOut.subarray(layout.N * 3, layout.N * 6));
        strands.frames.set(pingOut.subarray(layout.N * 6));
      }
      strands.x.set(currX);
    }
  };

  worker.postMessage({
    type: 'init',
    count,
    n,
    rest: strands.rest,
    restFrames: strands.restFrames,
    natural: strands.natural,
    h: strands.h,
    stiff: strands.stiff,
    x: strands.x,
    v: strands.v,
    frames: strands.frames,
    head: strands.head,
    wasmModule,
    sharedBuffer,
    layout,
  });

  function packInputs(dst, lastHead, head) {
    const { set } = strands;
    dst.set(lastHead, layout.lastHead);
    dst.set(head, layout.head);
    dst[layout.params + 0] = set.bend;
    dst[layout.params + 1] = set.stretch;
    dst[layout.params + 2] = set.air;
    dst[layout.params + 3] = set.rub;
    dst[layout.params + 4] = set.friction;
    dst[layout.params + 5] = set.gravity;
    dst[layout.params + 6] = set.contact;
    dst[layout.params + 7] = set.grip;
    dst[layout.params + 8] = set.slipping;
    dst[layout.params + 9] = set.aero ?? 0;
    dst[layout.params + 10] = set.aeroTangential ?? 0.08;
    dst[layout.params + 11] = set.maxSegStrain ?? 0.004;
    dst[layout.params + 12] = set.maxTotalStrain ?? 0;
    dst[layout.params + 13] = set.loss ?? 0;
    dst.set(strands.clear, layout.clear);
    dst.set(strands.held, layout.held);
    dst.set(strands.crowd, layout.crowd);
    dst.set(strands.shield, layout.shield);
    dst.set(strands.drift, layout.drift);
    dst.set(strands.airVel ?? strands.drift, layout.airVel);
    dst.set(strands.pull, layout.pull);
    dst.set(strands.plane, layout.plane);
  }

  return {
    get isShared() { return canShared; },
    get isReady() { return ready; },
    get isBusy() { return busy; },
    get workerMs() { return lastWorkerMs; },
    submitStep(dt, steps, lastHead, head) {
      if (!ready || busy) return false;
      busy = true;
      if (canShared && sharedFloats) {
        packInputs(sharedFloats, lastHead, head);
        Atomics.store(sharedCtrl, 0, 1);
        worker.postMessage({ type: 'step', shared: true, dt, steps });
        return true;
      }
      if (!pingIn || !pingOut) {
        busy = false;
        return false;
      }
      packInputs(pingIn, lastHead, head);
      const inBuf = pingIn.buffer, outBuf = pingOut.buffer;
      pingIn = null; pingOut = null;
      worker.postMessage({ type: 'step', shared: false, dt, steps, layout, inBuf, outBuf }, [inBuf, outBuf]);
      return true;
    },
    interpolate(alpha = 1) {
      const a = Math.max(0, Math.min(1, alpha));
      const X = strands.x;
      for (let i = 0; i < X.length; i++) X[i] = prevX[i] + (currX[i] - prevX[i]) * a;
    },
    reset() {
      prevX.set(strands.x);
      currX.set(strands.x);
      worker.postMessage({ type: 'reset', x: strands.x, v: strands.v, head: strands.head });
    },
    dispose() {
      worker.terminate();
      URL.revokeObjectURL(blobUrl);
    },
  };
}
