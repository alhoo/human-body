// WebGPU Compute Shader tier for NeDO hair rods (Phase 6.3).
//
// Dispatches one WGSL thread per guide strand (`@workgroup_size(32)`), executing parallel Bishop frame
// transport, exact NeDO incremental-potential linearization (inertia, gravity, linear & quadratic aero
// drag, root grip, contact & smoothed Coulomb slip, stretch, curvature), and an exact O(n) `BAND = 9`
// banded Cholesky solve per strand on the GPU, writing directly to the guide state storage buffer
// (`width = n * 4` vec4f texels per strand row, matching `GuideStateTexture` layout 1-for-1!).

export const HAIR_RODS_WGSL = /* wgsl */`
struct SimUniforms {
  count : u32,
  n : u32,
  dt : f32,
  bend : f32,
  stretch : f32,
  air : f32,
  rub : f32,
  friction : f32,
  gravity : f32,
  contact : f32,
  grip : f32,
  slipping : f32,
  aero : f32,
  aeroTan : f32,
  maxSegStrain : f32,
  maxTotalStrain : f32,
  H0 : vec4<f32>,
  H1 : vec4<f32>,
  H2 : vec4<f32>,
  head0 : vec4<f32>,
  head1 : vec4<f32>,
  head2 : vec4<f32>,
  loss : vec4<f32>, // x: seconds; shorter steps damp stretch and bending as much as one of this length (0: off)
};

@group(0) @binding(0) var<uniform> U : SimUniforms;
@group(0) @binding(1) var<storage, read> restPos : array<f32>;
@group(0) @binding(2) var<storage, read> restFrames : array<f32>;
@group(0) @binding(3) var<storage, read> naturalDir : array<f32>;
@group(0) @binding(4) var<storage, read> hStiff : array<vec2<f32>>; // (h, stiff)
@group(0) @binding(5) var<storage, read> pointMeta : array<vec4<f32>>; // (clear, held, crowd, shield)
@group(0) @binding(6) var<storage, read> driftAirPull : array<f32>; // 9 floats per point: drift(3), airVel(3), pull(3)
@group(0) @binding(7) var<storage, read_write> planes : array<f32>; // 8 floats per point
@group(0) @binding(8) var<storage, read_write> statePosVel : array<f32>; // 6 floats per point: x(3), v(3)
@group(0) @binding(9) var<storage, read_write> guideTexBuf : array<vec4<f32>>; // count * n * 4 vec4f

const BAND : u32 = 9u;
const MAX_N : u32 = 22u;
const MAX_M : u32 = 60u; // (22 - 2) * 3

@compute @workgroup_size(32)
fn stepStrandMain(@builtin(global_invocation_id) gid : vec3<u32>) {
  let s = gid.x;
  if (s >= U.count) { return; }

  let n = min(U.n, MAX_N);
  let Sg = n - 1u;
  let M = (n - 2u) * 3u;
  let dt = U.dt;
  let invDt = 1.0 / max(1e-6, dt);
  let invDt2 = invDt * invDt;

  let hs = hStiff[s];
  let h = hs.x;
  let cb = (U.bend * hs.y) / (h * h);
  let kb = cb / h;
  let ks = U.stretch / h;
  let more = 1.0 + max(0.0, U.loss.x - dt) * invDt;

  var X : array<vec3<f32>, MAX_N>;
  var V : array<vec3<f32>, MAX_N>;
  for (var i = 0u; i < n; i = i + 1u) {
    let p6 = (s * n + i) * 6u;
    X[i] = vec3<f32>(statePosVel[p6], statePosVel[p6 + 1u], statePosVel[p6 + 2u]);
    V[i] = vec3<f32>(statePosVel[p6 + 3u], statePosVel[p6 + 4u], statePosVel[p6 + 5u]);
  }

  // 1. Parallel-transport Bishop frames along current X
  var FT : array<vec3<f32>, MAX_N>;
  var FU : array<vec3<f32>, MAX_N>;
  var FB : array<vec3<f32>, MAX_N>;
  var prevT = vec3<f32>(0.0);
  var curU = vec3<f32>(0.0);

  for (var j = 0u; j < Sg; j = j + 1u) {
    let e = X[j + 1u] - X[j];
    let t = normalize(e + vec3<f32>(1e-12, 0.0, 0.0));
    if (j == 0u) {
      let rf = (s * Sg) * 9u;
      let rU = vec3<f32>(restFrames[rf + 3u], restFrames[rf + 4u], restFrames[rf + 5u]);
      curU = vec3<f32>(dot(U.head0.xyz, rU), dot(U.head1.xyz, rU), dot(U.head2.xyz, rU));
    } else {
      let c = dot(curU, t);
      let k = c / max(0.05, 1.0 + dot(prevT, t));
      curU = curU - k * (prevT + t);
    }
    curU = normalize(curU - dot(curU, t) * t + vec3<f32>(0.0, 1e-12, 0.0));
    FT[j] = t;
    FU[j] = curU;
    FB[j] = cross(t, curU);
    prevT = t;
  }

  // Prescribed root displacements Dl[0..1]
  var Dl : array<vec3<f32>, 2>;
  for (var i = 0u; i < 2u; i = i + 1u) {
    let ro = (s * n + i) * 3u;
    let rp = vec4<f32>(restPos[ro], restPos[ro + 1u], restPos[ro + 2u], 1.0);
    let goal = vec3<f32>(dot(U.H0, rp), dot(U.H1, rp), dot(U.H2, rp));
    Dl[i] = goal - X[i];
  }

  var A : array<f32, 540>; // MAX_M * BAND
  var b : array<f32, MAX_M>;
  for (var idx = 0u; idx < M * BAND; idx = idx + 1u) { A[idx] = 0.0; }
  for (var idx = 0u; idx < M; idx = idx + 1u) { b[idx] = 0.0; }

  // 2. Point terms
  for (var i = 2u; i < n; i = i + 1u) {
    let q = s * n + i;
    let about = pointMeta[q];
    let clear = about.x;
    let held = about.y;
    let crowd = about.z;
    let shield = about.w;
    let mass = select(h, 0.5 * h, i == n - 1u);
    let w = mass * invDt2;
    let rub = U.rub * crowd;
    let ca = mass * (U.air + rub) * invDt;
    let cl = mass * (0.5 * U.air + rub) * invDt - ca;
    let t = FT[i - 1u];

    let dap = q * 9u;
    let drift = vec3<f32>(driftAirPull[dap], driftAirPull[dap + 1u], driftAirPull[dap + 2u]);
    let airV = vec3<f32>(driftAirPull[dap + 3u], driftAirPull[dap + 4u], driftAirPull[dap + 5u]);
    let pull = vec3<f32>(driftAirPull[dap + 6u], driftAirPull[dap + 7u], driftAirPull[dap + 8u]);

    let rx = -drift * dt;
    let tdu = dot(t, rx);
    var g = w * (-dt * V[i]) - mass * pull + ca * rx + cl * tdu * t + vec3<f32>(0.0, mass * U.gravity, 0.0);

    let k0 = w + ca;
    var h00 = k0 + cl * t.x * t.x;
    var h11 = k0 + cl * t.y * t.y;
    var h22 = k0 + cl * t.z * t.z;
    var h01 = cl * t.x * t.y;
    var h02 = cl * t.x * t.z;
    var h12 = cl * t.y * t.z;

    if (U.aero > 0.0) {
      let qp = mass * U.aero * shield * invDt2;
      let ql = qp * U.aeroTan;
      let arx = -airV * dt;
      let atdu = dot(t, arx);
      let p = arx - atdu * t;
      let lPerp = length(p);
      let absPar = abs(atdu);
      g = g + qp * lPerp * p + ql * absPar * atdu * t;
      let invL = select(0.0, 1.0 / lPerp, lPerp > 1e-12);
      let cIso = qp * lPerp;
      let cTan = 2.0 * ql * absPar - cIso;
      h00 = h00 + cIso + cTan * t.x * t.x + qp * p.x * p.x * invL;
      h11 = h11 + cIso + cTan * t.y * t.y + qp * p.y * p.y * invL;
      h22 = h22 + cIso + cTan * t.z * t.z + qp * p.z * p.z * invL;
      h01 = h01 + cTan * t.x * t.y + qp * p.x * p.y * invL;
      h02 = h02 + cTan * t.x * t.z + qp * p.x * p.z * invL;
      h12 = h12 + cTan * t.y * t.z + qp * p.y * p.z * invL;
    }

    if (held > 0.0) {
      let ro = q * 3u;
      let rp = vec4<f32>(restPos[ro], restPos[ro + 1u], restPos[ro + 2u], 1.0);
      let e = vec3<f32>(dot(U.H0, rp), dot(U.H1, rp), dot(U.H2, rp)) - X[i];
      let kg = mass * held * min(U.grip, U.slipping / max(length(e), 1e-6));
      g = g - kg * e;
      h00 = h00 + kg; h11 = h11 + kg; h22 = h22 + kg;
    }

    let pc = q * 8u;
    if (planes[pc + 7u] > 0.5) {
      let nrm = vec3<f32>(planes[pc], planes[pc + 1u], planes[pc + 2u]);
      let sVel = vec3<f32>(planes[pc + 4u], planes[pc + 5u], planes[pc + 6u]) * dt;
      let gap = dot(nrm, X[i]) - planes[pc + 3u];
      let sn = dot(nrm, sVel);
      let vn = dot(nrm, V[i]) * dt;
      if (gap + min(0.0, vn - sn) < clear) {
        let kc = mass * U.contact;
        let deep = min(clear - gap, 0.6 * dt) + sn;
        let ex = V[i] * dt - sVel;
        let slide = length(ex - dot(ex, nrm) * nrm);
        let kf = (U.friction * kc * clamp(deep, 0.0, 0.004)) / max(slide, 2e-4);
        let kn = kc - kf;
        let wSlip = -sVel + sn * nrm;
        g = g - kc * deep * nrm + kf * wSlip;
        h00 = h00 + kf + kn * nrm.x * nrm.x;
        h11 = h11 + kf + kn * nrm.y * nrm.y;
        h22 = h22 + kf + kn * nrm.z * nrm.z;
        h01 = h01 + kn * nrm.x * nrm.y;
        h02 = h02 + kn * nrm.x * nrm.z;
        h12 = h12 + kn * nrm.y * nrm.z;
      }
    }

    let r = (i - 2u) * 3u;
    b[r] = b[r] - g.x; b[r + 1u] = b[r + 1u] - g.y; b[r + 2u] = b[r + 2u] - g.z;
    let p = r * BAND;
    A[p] = A[p] + h00;
    A[p + BAND + 1u] = A[p + BAND + 1u] + h01;
    A[p + BAND] = A[p + BAND] + h11;
    A[p + 2u * BAND + 2u] = A[p + 2u * BAND + 2u] + h02;
    A[p + 2u * BAND + 1u] = A[p + 2u * BAND + 1u] + h12;
    A[p + 2u * BAND] = A[p + 2u * BAND] + h22;
  }

  // 3. Stretch terms
  for (var j = 1u; j < Sg; j = j + 1u) {
    let e = X[j + 1u] - X[j];
    let l = max(1e-9, length(e));
    let t = e / l;
    let T = ks * (l - h);
    let g0 = max(0.0, T / l);
    let gg = more * g0;
    let aa = more * (ks - g0);
    let xx = gg + aa * t.x * t.x;
    let yy = gg + aa * t.y * t.y;
    let zz = gg + aa * t.z * t.z;
    let xy = aa * t.x * t.y;
    let xz = aa * t.x * t.z;
    let yz = aa * t.y * t.z;

    if (j + 1u >= 2u) {
      let r1 = (j - 1u) * 3u;
      b[r1] = b[r1] - T * t.x; b[r1 + 1u] = b[r1 + 1u] - T * t.y; b[r1 + 2u] = b[r1 + 2u] - T * t.z;
      let p1 = r1 * BAND;
      A[p1] = A[p1] + xx; A[p1 + BAND + 1u] = A[p1 + BAND + 1u] + xy; A[p1 + BAND] = A[p1 + BAND] + yy;
      A[p1 + 2u * BAND + 2u] = A[p1 + 2u * BAND + 2u] + xz; A[p1 + 2u * BAND + 1u] = A[p1 + 2u * BAND + 1u] + yz; A[p1 + 2u * BAND] = A[p1 + 2u * BAND] + zz;
      if (j < 2u) {
        let dl = Dl[j];
        b[r1] = b[r1] + (xx * dl.x + xy * dl.y + xz * dl.z);
        b[r1 + 1u] = b[r1 + 1u] + (xy * dl.x + yy * dl.y + yz * dl.z);
        b[r1 + 2u] = b[r1 + 2u] + (xz * dl.x + yz * dl.y + zz * dl.z);
      } else {
        A[p1 + 3u] = A[p1 + 3u] - xx; A[p1 + 2u] = A[p1 + 2u] - xy; A[p1 + 1u] = A[p1 + 1u] - xz;
        A[p1 + BAND + 4u] = A[p1 + BAND + 4u] - xy; A[p1 + BAND + 3u] = A[p1 + BAND + 3u] - yy; A[p1 + BAND + 2u] = A[p1 + BAND + 2u] - yz;
        A[p1 + 2u * BAND + 5u] = A[p1 + 2u * BAND + 5u] - xz; A[p1 + 2u * BAND + 4u] = A[p1 + 2u * BAND + 4u] - yz; A[p1 + 2u * BAND + 3u] = A[p1 + 2u * BAND + 3u] - zz;
      }
    }
    if (j >= 2u) {
      let r0 = (j - 2u) * 3u;
      b[r0] = b[r0] + T * t.x; b[r0 + 1u] = b[r0 + 1u] + T * t.y; b[r0 + 2u] = b[r0 + 2u] + T * t.z;
      let p0 = r0 * BAND;
      A[p0] = A[p0] + xx; A[p0 + BAND + 1u] = A[p0 + BAND + 1u] + xy; A[p0 + BAND] = A[p0 + BAND] + yy;
      A[p0 + 2u * BAND + 2u] = A[p0 + 2u * BAND + 2u] + xz; A[p0 + 2u * BAND + 1u] = A[p0 + 2u * BAND + 1u] + yz; A[p0 + 2u * BAND] = A[p0 + 2u * BAND] + zz;
    }
  }

  let km = more * kb;
  // 4. Bending terms
  for (var k = 1u; k < Sg; k = k + 1u) {
    let no = (s * n + k) * 3u;
    let nd = vec3<f32>(naturalDir[no], naturalDir[no + 1u], naturalDir[no + 2u]);
    let a = FT[k - 1u];
    let bv = nd.x * a + nd.y * FU[k - 1u] + nd.z * FB[k - 1u];
    let c = cross(a, bv);
    let cc = dot(a, bv);
    let kk = 1.0 / max(0.05, 1.0 + cc);
    let q00 = cc + kk * c.x * c.x; let q01 = kk * c.x * c.y - c.z; let q02 = kk * c.x * c.z + c.y;
    let q10 = kk * c.x * c.y + c.z; let q11 = cc + kk * c.y * c.y; let q12 = kk * c.y * c.z - c.x;
    let q20 = kk * c.x * c.z - c.y; let q21 = kk * c.y * c.z + c.x; let q22 = cc + kk * c.z * c.z;

    let e0 = X[k] - X[k - 1u];
    let e1 = X[k + 1u] - X[k];
    let Qe0 = vec3<f32>(q00 * e0.x + q01 * e0.y + q02 * e0.z, q10 * e0.x + q11 * e0.y + q12 * e0.z, q20 * e0.x + q21 * e0.y + q22 * e0.z);
    let rv = kb * (e1 - Qe0);
    let qv = vec3<f32>(q00 * rv.x + q10 * rv.y + q20 * rv.z, q01 * rv.x + q11 * rv.y + q21 * rv.z, q02 * rv.x + q12 * rv.y + q22 * rv.z);

    if (k + 1u >= 2u) {
      let r2 = (k - 1u) * 3u;
      b[r2] = b[r2] - rv.x; b[r2 + 1u] = b[r2 + 1u] - rv.y; b[r2 + 2u] = b[r2 + 2u] - rv.z;
      let p2 = r2 * BAND;
      A[p2] = A[p2] + km; A[p2 + BAND] = A[p2 + BAND] + km; A[p2 + 2u * BAND] = A[p2 + 2u * BAND] + km;
      if (k < 2u) {
        let dlk = Dl[k];
        b[r2] = b[r2] + km * ((1.0 + q00) * dlk.x + q01 * dlk.y + q02 * dlk.z);
        b[r2 + 1u] = b[r2 + 1u] + km * (q10 * dlk.x + (1.0 + q11) * dlk.y + q12 * dlk.z);
        b[r2 + 2u] = b[r2 + 2u] + km * (q20 * dlk.x + q21 * dlk.y + (1.0 + q22) * dlk.z);
      } else {
        A[p2 + 3u] = A[p2 + 3u] - km * (1.0 + q00); A[p2 + 2u] = A[p2 + 2u] - km * q01; A[p2 + 1u] = A[p2 + 1u] - km * q02;
        A[p2 + BAND + 4u] = A[p2 + BAND + 4u] - km * q10; A[p2 + BAND + 3u] = A[p2 + BAND + 3u] - km * (1.0 + q11); A[p2 + BAND + 2u] = A[p2 + BAND + 2u] - km * q12;
        A[p2 + 2u * BAND + 5u] = A[p2 + 2u * BAND + 5u] - km * q20; A[p2 + 2u * BAND + 4u] = A[p2 + 2u * BAND + 4u] - km * q21; A[p2 + 2u * BAND + 3u] = A[p2 + 2u * BAND + 3u] - km * (1.0 + q22);
      }
      if (k - 1u < 2u) {
        let dlm = Dl[k - 1u];
        b[r2] = b[r2] - km * (q00 * dlm.x + q01 * dlm.y + q02 * dlm.z);
        b[r2 + 1u] = b[r2 + 1u] - km * (q10 * dlm.x + q11 * dlm.y + q12 * dlm.z);
        b[r2 + 2u] = b[r2 + 2u] - km * (q20 * dlm.x + q21 * dlm.y + q22 * dlm.z);
      } else {
        A[p2 + 6u] = A[p2 + 6u] + km * q00; A[p2 + 5u] = A[p2 + 5u] + km * q01; A[p2 + 4u] = A[p2 + 4u] + km * q02;
        A[p2 + BAND + 7u] = A[p2 + BAND + 7u] + km * q10; A[p2 + BAND + 6u] = A[p2 + BAND + 6u] + km * q11; A[p2 + BAND + 5u] = A[p2 + BAND + 5u] + km * q12;
        A[p2 + 2u * BAND + 8u] = A[p2 + 2u * BAND + 8u] + km * q20; A[p2 + 2u * BAND + 7u] = A[p2 + 2u * BAND + 7u] + km * q21; A[p2 + 2u * BAND + 6u] = A[p2 + 2u * BAND + 6u] + km * q22;
      }
    }
    if (k >= 2u) {
      let r1 = (k - 2u) * 3u;
      b[r1] = b[r1] + rv.x + qv.x; b[r1 + 1u] = b[r1 + 1u] + rv.y + qv.y; b[r1 + 2u] = b[r1 + 2u] + rv.z + qv.z;
      let p1 = r1 * BAND;
      A[p1] = A[p1] + km * (2.0 + 2.0 * q00);
      A[p1 + BAND + 1u] = A[p1 + BAND + 1u] + km * (q01 + q10);
      A[p1 + BAND] = A[p1 + BAND] + km * (2.0 + 2.0 * q11);
      A[p1 + 2u * BAND + 2u] = A[p1 + 2u * BAND + 2u] + km * (q02 + q20);
      A[p1 + 2u * BAND + 1u] = A[p1 + 2u * BAND + 1u] + km * (q12 + q21);
      A[p1 + 2u * BAND] = A[p1 + 2u * BAND] + km * (2.0 + 2.0 * q22);
      if (k - 1u < 2u) {
        let dlm = Dl[k - 1u];
        b[r1] = b[r1] + km * ((1.0 + q00) * dlm.x + q01 * dlm.y + q02 * dlm.z);
        b[r1 + 1u] = b[r1 + 1u] + km * (q10 * dlm.x + (1.0 + q11) * dlm.y + q12 * dlm.z);
        b[r1 + 2u] = b[r1 + 2u] + km * (q20 * dlm.x + q21 * dlm.y + (1.0 + q22) * dlm.z);
      } else {
        A[p1 + 3u] = A[p1 + 3u] - km * (1.0 + q00); A[p1 + 2u] = A[p1 + 2u] - km * q01; A[p1 + 1u] = A[p1 + 1u] - km * q02;
        A[p1 + BAND + 4u] = A[p1 + BAND + 4u] - km * q10; A[p1 + BAND + 3u] = A[p1 + BAND + 3u] - km * (1.0 + q11); A[p1 + BAND + 2u] = A[p1 + BAND + 2u] - km * q12;
        A[p1 + 2u * BAND + 5u] = A[p1 + 2u * BAND + 5u] - km * q20; A[p1 + 2u * BAND + 4u] = A[p1 + 2u * BAND + 4u] - km * q21; A[p1 + 2u * BAND + 3u] = A[p1 + 2u * BAND + 3u] - km * (1.0 + q22);
      }
    }
    if (k - 1u >= 2u) {
      let r0 = (k - 3u) * 3u;
      b[r0] = b[r0] - qv.x; b[r0 + 1u] = b[r0 + 1u] - qv.y; b[r0 + 2u] = b[r0 + 2u] - qv.z;
      let p0 = r0 * BAND;
      A[p0] = A[p0] + km; A[p0 + BAND] = A[p0 + BAND] + km; A[p0 + 2u * BAND] = A[p0 + 2u * BAND] + km;
    }
  }

  // 5. Banded Cholesky factorization & back-substitution (half-bandwidth 8)
  for (var r = 0u; r < M; r = r + 1u) {
    let p = r * BAND;
    let first = select(0u, r - 8u, r > 8u);
    for (var c = first; c <= r; c = c + 1u) {
      var t = A[p + r - c];
      let q = c * BAND;
      let k0 = max(first, select(0u, c - 8u, c > 8u));
      for (var kk = k0; kk < c; kk = kk + 1u) {
        t = t - A[p + r - kk] * A[q + c - kk];
      }
      A[p + r - c] = select(t / A[q], sqrt(max(t, 1e-8)), c == r);
    }
    var tb = b[r];
    for (var kk = first; kk < r; kk = kk + 1u) {
      tb = tb - A[p + r - kk] * b[kk];
    }
    b[r] = tb / A[p];
  }
  for (var ri = i32(M) - 1; ri >= 0; ri = ri - 1) {
    let r = u32(ri);
    var tb = b[r];
    let kEnd = min(M - 1u, r + 8u);
    for (var kk = r + 1u; kk <= kEnd; kk = kk + 1u) {
      tb = tb - A[kk * BAND + kk - r] * b[kk];
    }
    b[r] = tb / A[r * BAND];
  }

  for (var i = 0u; i < 2u; i = i + 1u) {
    X[i] = X[i] + Dl[i];
    V[i] = Dl[i] * invDt;
  }
  for (var i = 2u; i < n; i = i + 1u) {
    let r = (i - 2u) * 3u;
    let dv = vec3<f32>(b[r], b[r + 1u], b[r + 2u]);
    X[i] = X[i] + dv;
    V[i] = dv * invDt;
  }

  // 6. Post-solve segment & contact plane guards + final frame transport into guideTexBuf
  let maxSeg = (1.0 + max(0.001, U.maxSegStrain)) * h;
  for (var i = 2u; i < n; i = i + 1u) {
    let e = X[i] - X[i - 1u];
    let l = length(e);
    if (l > maxSeg) {
      let de = (maxSeg / l - 1.0) * e;
      for (var j = i; j < n; j = j + 1u) {
        X[j] = X[j] + de;
        V[j] = V[j] + de * invDt;
      }
    }
    let pc = (s * n + i) * 8u;
    if (planes[pc + 7u] > 0.5) {
      let nrm = vec3<f32>(planes[pc], planes[pc + 1u], planes[pc + 2u]);
      let pVel = vec3<f32>(planes[pc + 4u], planes[pc + 5u], planes[pc + 6u]);
      let gap = dot(nrm, X[i]) - planes[pc + 3u] - dt * dot(nrm, pVel);
      let least = min(pointMeta[s * n + i].x, 0.0) - 0.0005;
      if (gap < least) {
        let push = min(least - gap, min(1.5 * dt, 0.5 * h));
        for (var j = i; j < n; j = j + 1u) { X[j] = X[j] + push * nrm; }
        let vn = dot(nrm, V[i] - pVel);
        if (vn < 0.0) { V[i] = V[i] - vn * nrm; }
      }
      planes[pc + 3u] = planes[pc + 3u] + dt * dot(nrm, pVel);
    }
  }

  // Re-carry updated frames along new X and write directly to guideTexBuf + statePosVel
  prevT = vec3<f32>(0.0);
  curU = vec3<f32>(0.0);
  for (var j = 0u; j < Sg; j = j + 1u) {
    let t = normalize((X[j + 1u] - X[j]) + vec3<f32>(1e-12, 0.0, 0.0));
    if (j == 0u) {
      let rf = (s * Sg) * 9u;
      let rU = vec3<f32>(restFrames[rf + 3u], restFrames[rf + 4u], restFrames[rf + 5u]);
      curU = vec3<f32>(dot(U.H0.xyz, rU), dot(U.H1.xyz, rU), dot(U.H2.xyz, rU));
    } else {
      let c = dot(curU, t);
      curU = curU - (c / max(0.05, 1.0 + dot(prevT, t))) * (prevT + t);
    }
    curU = normalize(curU - dot(curU, t) * t + vec3<f32>(0.0, 1e-12, 0.0));
    FT[j] = t;
    FU[j] = curU;
    FB[j] = cross(t, curU);
    prevT = t;
  }

  for (var i = 0u; i < n; i = i + 1u) {
    let p6 = (s * n + i) * 6u;
    statePosVel[p6] = X[i].x; statePosVel[p6 + 1u] = X[i].y; statePosVel[p6 + 2u] = X[i].z;
    statePosVel[p6 + 3u] = V[i].x; statePosVel[p6 + 4u] = V[i].y; statePosVel[p6 + 5u] = V[i].z;

    let jf = min(i, Sg - 1u);
    let texIdx = (s * n + i) * 4u;
    guideTexBuf[texIdx] = vec4<f32>(X[i], h);
    guideTexBuf[texIdx + 1u] = vec4<f32>(FT[jf], 0.0);
    guideTexBuf[texIdx + 2u] = vec4<f32>(FU[jf], 0.0);
    guideTexBuf[texIdx + 3u] = vec4<f32>(FB[jf], 0.0);
  }
}
`;

export function isWebGpuAvailable() {
  return typeof globalThis !== 'undefined' && !!globalThis.navigator?.gpu;
}

export class WebGpuRodRunner {
  constructor(device, strands) {
    if (!device) throw new Error('WebGpuRodRunner requires a WebGPU GPUDevice');
    this.device = device;
    this.S = strands;
    const { count, n } = strands, N = count * n, Sg = n - 1;
    const GPUBufferUsage = globalThis.GPUBufferUsage;

    const makeBuf = (float32Data, usage) => {
      const byteLen = Math.max(16, Math.ceil(float32Data.byteLength / 4) * 4);
      const buf = device.createBuffer({ size: byteLen, usage, mappedAtCreation: true });
      new Float32Array(buf.getMappedRange(), 0, float32Data.length).set(float32Data);
      buf.unmap();
      return buf;
    };

    this.uniformData = new ArrayBuffer(176);
    this.uniformU32 = new Uint32Array(this.uniformData, 0, 2);
    this.uniformF32 = new Float32Array(this.uniformData);
    this.uniformBuf = device.createBuffer({
      size: 176,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    const hs = new Float32Array(count * 2);
    for (let s = 0; s < count; s++) { hs[s * 2] = strands.h[s]; hs[s * 2 + 1] = strands.stiff[s]; }

    const posVel = new Float32Array(N * 6);
    for (let q = 0; q < N; q++) {
      posVel[q * 6] = strands.x[q * 3]; posVel[q * 6 + 1] = strands.x[q * 3 + 1]; posVel[q * 6 + 2] = strands.x[q * 3 + 2];
      posVel[q * 6 + 3] = strands.v[q * 3]; posVel[q * 6 + 4] = strands.v[q * 3 + 1]; posVel[q * 6 + 5] = strands.v[q * 3 + 2];
    }

    this.bRest = makeBuf(Float32Array.from(strands.rest), GPUBufferUsage.STORAGE);
    this.bRestF = makeBuf(Float32Array.from(strands.restFrames), GPUBufferUsage.STORAGE);
    this.bNat = makeBuf(Float32Array.from(strands.natural), GPUBufferUsage.STORAGE);
    this.bHS = makeBuf(hs, GPUBufferUsage.STORAGE);
    this.metaStaging = new Float32Array(N * 4);
    this.dapStaging = new Float32Array(N * 9);
    this.planeStaging = new Float32Array(N * 8);
    this.bMeta = makeBuf(this.metaStaging, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    this.bDAP = makeBuf(this.dapStaging, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    this.bPlanes = makeBuf(this.planeStaging, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    this.bPosVel = makeBuf(posVel, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC);
    this.bGuideTex = makeBuf(new Float32Array(count * n * 16), GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
    this.bReadback = device.createBuffer({
      size: count * n * 16 * 4,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });

    const shaderModule = device.createShaderModule({ code: HAIR_RODS_WGSL });
    this.pipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module: shaderModule, entryPoint: 'stepStrandMain' },
    });
    this.bindGroup = device.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuf } },
        { binding: 1, resource: { buffer: this.bRest } },
        { binding: 2, resource: { buffer: this.bRestF } },
        { binding: 3, resource: { buffer: this.bNat } },
        { binding: 4, resource: { buffer: this.bHS } },
        { binding: 5, resource: { buffer: this.bMeta } },
        { binding: 6, resource: { buffer: this.bDAP } },
        { binding: 7, resource: { buffer: this.bPlanes } },
        { binding: 8, resource: { buffer: this.bPosVel } },
        { binding: 9, resource: { buffer: this.bGuideTex } },
      ],
    });
    void Sg;
  }

  dispatchStep(dt, H) {
    const { device, S } = this, { count, n, set } = S, N = count * n;
    this.uniformU32[0] = count;
    this.uniformU32[1] = n;
    const F = this.uniformF32;
    F[2] = dt;
    F[3] = set.bend; F[4] = set.stretch; F[5] = set.air; F[6] = set.rub;
    F[7] = set.friction; F[8] = set.gravity; F[9] = set.contact; F[10] = set.grip;
    F[11] = set.slipping; F[12] = set.aero ?? 0; F[13] = set.aeroTangential ?? 0.08;
    F[14] = set.maxSegStrain ?? 0.004; F[15] = set.maxTotalStrain ?? 0;
    // H0..H2 (offset 16, 20, 24)
    F.set(H.subarray(0, 4), 16);
    F.set(H.subarray(4, 8), 20);
    F.set(H.subarray(8, 12), 24);
    // head0..head2 (offset 28, 32, 36)
    F[28] = S.head[0]; F[29] = S.head[1]; F[30] = S.head[2]; F[31] = 0;
    F[32] = S.head[3]; F[33] = S.head[4]; F[34] = S.head[5]; F[35] = 0;
    F[36] = S.head[6]; F[37] = S.head[7]; F[38] = S.head[8]; F[39] = 0;
    F[40] = set.loss ?? 0;
    device.queue.writeBuffer(this.uniformBuf, 0, this.uniformData);

    const airSrc = S.airVel ?? S.drift;
    for (let q = 0; q < N; q++) {
      const m4 = q * 4, d9 = q * 9, o3 = q * 3;
      this.metaStaging[m4] = S.clear[q];
      this.metaStaging[m4 + 1] = S.held[q];
      this.metaStaging[m4 + 2] = S.crowd[q];
      this.metaStaging[m4 + 3] = S.shield ? S.shield[q] : 1;
      this.dapStaging[d9] = S.drift[o3]; this.dapStaging[d9 + 1] = S.drift[o3 + 1]; this.dapStaging[d9 + 2] = S.drift[o3 + 2];
      this.dapStaging[d9 + 3] = airSrc[o3]; this.dapStaging[d9 + 4] = airSrc[o3 + 1]; this.dapStaging[d9 + 5] = airSrc[o3 + 2];
      this.dapStaging[d9 + 6] = S.pull[o3]; this.dapStaging[d9 + 7] = S.pull[o3 + 1]; this.dapStaging[d9 + 8] = S.pull[o3 + 2];
    }
    this.planeStaging.set(S.plane);
    device.queue.writeBuffer(this.bMeta, 0, this.metaStaging);
    device.queue.writeBuffer(this.bDAP, 0, this.dapStaging);
    device.queue.writeBuffer(this.bPlanes, 0, this.planeStaging);

    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.bindGroup);
    pass.dispatchWorkgroups(Math.ceil(count / 32));
    pass.end();
    device.queue.submit([encoder.finish()]);
    S.head.set([H[0], H[1], H[2], H[4], H[5], H[6], H[8], H[9], H[10]]);
  }

  dispose() {
    for (const b of [this.uniformBuf, this.bRest, this.bRestF, this.bNat, this.bHS, this.bMeta, this.bDAP, this.bPlanes, this.bPosVel, this.bGuideTex, this.bReadback]) {
      b?.destroy?.();
    }
  }
}
