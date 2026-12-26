// WebAssembly SIMD128 (f64) accelerator for `Strands.step` (`model/hair_rods.wasm`).
// Matches `RodStep.newton(1)` in JavaScript to IEEE-754 double precision (~1e-13 m) while running
// ~6-8x faster in both main-thread and Web Worker contexts.

let _compiledModule = null;
let _autoLoadTried = false;

export async function loadHairRodsWasm(read = null) {
  if (_compiledModule) return _compiledModule;
  let bytes;
  if (read) {
    bytes = await read('hair_rods.wasm');
  } else if (typeof process !== 'undefined' && process.versions?.node) {
    const fs = await import('node:fs');
    const b = fs.readFileSync(new URL('../../model/hair_rods.wasm', import.meta.url));
    bytes = b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
  } else {
    const res = await fetch(new URL('../../model/hair_rods.wasm', import.meta.url));
    bytes = await res.arrayBuffer();
  }
  _compiledModule = await WebAssembly.compile(bytes);
  return _compiledModule;
}

export function compileHairRodsWasmSync(bytes) {
  _compiledModule = new WebAssembly.Module(bytes);
  return _compiledModule;
}

export function getCompiledHairRodsWasm() {
  if (!_compiledModule && !_autoLoadTried) {
    _autoLoadTried = true;
    if (typeof process !== 'undefined' && process.versions?.node) {
      try {
        const fs = process.getBuiltinModule?.('node:fs');
        if (fs) {
          const b = fs.readFileSync(new URL('../../model/hair_rods.wasm', import.meta.url));
          _compiledModule = new WebAssembly.Module(b);
        }
      } catch {
        // Fallback to JS solver if synchronous Wasm compilation is unavailable
      }
    }
  }
  return _compiledModule;
}

export class WasmRodRunner {
  constructor(S, wasmModule = _compiledModule) {
    if (!wasmModule) throw new Error('hair_rods.wasm module not loaded; call loadHairRodsWasm() first');
    this.S = S;
    const inst = new WebAssembly.Instance(wasmModule);
    this.C = inst.exports;
    const { count, n } = S, N = count * n, Sg = n - 1, M = Math.max(1, (n - 2) * 3);
    const slots = [];
    const put = (countF64, initFrom = null) => {
      const ptr = this.C.alloc(countF64 * 8);
      const slot = { ptr, len: countF64, view: null };
      slots.push(slot);
      if (initFrom) new Float64Array(this.C.memory.buffer, ptr, countF64).set(initFrom);
      return slot;
    };
    this._slots = slots;
    this._buf = null;

    this.pH = put(12);
    this.pParams = put(14);
    this.pRest = put(N * 3, S.rest);
    this.pRestF = put(count * Sg * 9, S.restFrames);
    this.pNatural = put(N * 3, S.natural);
    this.pHArr = put(count, S.h);
    this.pStiff = put(count, S.stiff);
    this.pClear = put(N, S.clear);
    this.pHeld = put(N, S.held);
    this.pCrowd = put(N, S.crowd);
    this.pShield = put(N);
    this.pDrift = put(N * 3);
    this.pAirVel = put(N * 3);
    this.pPull = put(N * 3);
    this.pPlane = put(N * 8);
    this.pHead = put(9, S.head);
    this.pF = put(count * Sg * 9, S.frames);
    this.pX = put(N * 3, S.x);
    this.pV = put(N * 3, S.v);
    this.pA = put(M * 9);
    this.pB = put(M);
    this._refreshViews();
  }

  _refreshViews() {
    if (this._buf === this.C.memory.buffer) return;
    this._buf = this.C.memory.buffer;
    for (const s of this._slots) s.view = new Float64Array(this._buf, s.ptr, s.len);
  }

  syncStatic() {
    this._refreshViews();
    const { S } = this;
    this.pRest.view.set(S.rest);
    this.pRestF.view.set(S.restFrames);
    this.pNatural.view.set(S.natural);
    this.pHArr.view.set(S.h);
    this.pStiff.view.set(S.stiff);
    this.pClear.view.set(S.clear);
    this.pHeld.view.set(S.held);
    this.pCrowd.view.set(S.crowd);
  }

  step(dt, H) {
    this._refreshViews();
    const { S, C } = this, { set } = S;
    this.pH.view.set(H);
    const P = this.pParams.view;
    P[0] = set.bend;
    P[1] = set.stretch;
    P[2] = set.air;
    P[3] = set.rub;
    P[4] = set.friction;
    P[5] = set.gravity;
    P[6] = set.contact;
    P[7] = set.grip;
    P[8] = set.slipping;
    P[9] = set.aero ?? 0;
    P[10] = set.aeroTangential ?? 0.08;
    P[11] = set.maxSegStrain ?? 0.004;
    P[12] = set.maxTotalStrain ?? 0;
    P[13] = set.loss ?? 0;

    // Sync per-step inputs
    this.pClear.view.set(S.clear);
    this.pHeld.view.set(S.held);
    this.pCrowd.view.set(S.crowd);
    if (S.shield) this.pShield.view.set(S.shield); else this.pShield.view.fill(1);
    this.pDrift.view.set(S.drift);
    this.pAirVel.view.set(S.airVel ?? S.drift);
    this.pPull.view.set(S.pull);
    this.pPlane.view.set(S.plane);
    this.pHead.view.set(S.head);
    this.pX.view.set(S.x);
    this.pV.view.set(S.v);

    C.stepStrands(
      S.count,
      S.n,
      dt,
      this.pH.ptr,
      this.pParams.ptr,
      this.pRest.ptr,
      this.pRestF.ptr,
      this.pNatural.ptr,
      this.pHArr.ptr,
      this.pStiff.ptr,
      this.pClear.ptr,
      this.pHeld.ptr,
      this.pCrowd.ptr,
      this.pShield.ptr,
      this.pDrift.ptr,
      this.pAirVel.ptr,
      this.pPull.ptr,
      this.pPlane.ptr,
      this.pHead.ptr,
      this.pF.ptr,
      this.pX.ptr,
      this.pV.ptr,
      this.pA.ptr,
      this.pB.ptr,
    );

    this._refreshViews();
    S.x.set(this.pX.view);
    S.v.set(this.pV.view);
    S.frames.set(this.pF.view);
    S.head.set(this.pHead.view);
    S.plane.set(this.pPlane.view);
  }
}
