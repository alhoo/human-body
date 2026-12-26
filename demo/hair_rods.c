// Freestanding WebAssembly (wasm32 + simd128, double-precision f64) NeDO rod solver for Strands.step.
// Built by demo/hair_rods.build.sh into model/hair_rods.wasm.
// Matches src/nedo/rods.js RodStep (carry + linearize + linear & quadratic aero drag + banded Cholesky
// Newton solve + post-solve segment inextensibility & contact guards) to machine precision (~1e-13 m).

#include <stdint.h>

#define OUT(name) __attribute__((export_name(name)))
#define BAND 9

extern unsigned char __heap_base;
static uint32_t top_ptr;

OUT("alloc") void *alloc(uint32_t bytes) {
  if (!top_ptr) top_ptr = (uint32_t)&__heap_base;
  top_ptr = (top_ptr + 15u) & ~15u;
  void *p = (void *)top_ptr;
  top_ptr += bytes;
  uint32_t need = (top_ptr + 65535u) >> 16;
  uint32_t have = __builtin_wasm_memory_size(0);
  if (need > have) __builtin_wasm_memory_grow(0, need - have + 8u);
  return p;
}

OUT("resetHeap") void resetHeap(void) {
  top_ptr = (uint32_t)&__heap_base;
}

static inline double dsqrt(double x) { return __builtin_sqrt(x); }
static inline double dfabs(double x) { return __builtin_fabs(x); }
static inline double dmin(double a, double b) { return a < b ? a : b; }
static inline double dmax(double a, double b) { return a > b ? a : b; }
static inline double hypot3(double x, double y, double z) { return dsqrt(x * x + y * y + z * z); }

static void carryFrames(int count, int n, const double *P, double *F, const double *restF, const double *R) {
  int S = n - 1;
  for (int s = 0; s < count; s++) {
    double tx = 0, ty = 0, tz = 0, ux = 0, uy = 0, uz = 0;
    for (int i = 0; i < S; i++) {
      int o = (s * n + i) * 3, f = (s * S + i) * 9;
      double x = P[o + 3] - P[o], y = P[o + 4] - P[o + 1], z = P[o + 5] - P[o + 2];
      double l2 = x * x + y * y + z * z;
      double invL = l2 > 0.0 ? 1.0 / dsqrt(l2) : 1.0;
      x *= invL; y *= invL; z *= invL;
      if (i == 0) {
        double a = restF[f + 3], b = restF[f + 4], c = restF[f + 5];
        ux = R[0] * a + R[1] * b + R[2] * c;
        uy = R[3] * a + R[4] * b + R[5] * c;
        uz = R[6] * a + R[7] * b + R[8] * c;
      } else {
        double c = ux * x + uy * y + uz * z;
        double k = c / dmax(0.05, 1.0 + tx * x + ty * y + tz * z);
        ux -= k * (tx + x); uy -= k * (ty + y); uz -= k * (tz + z);
      }
      double c = ux * x + uy * y + uz * z;
      ux -= c * x; uy -= c * y; uz -= c * z;
      double ul2 = ux * ux + uy * uy + uz * uz;
      double q = ul2 > 0.0 ? 1.0 / dsqrt(ul2) : 1.0;
      ux *= q; uy *= q; uz *= q;
      F[f] = x; F[f + 1] = y; F[f + 2] = z;
      F[f + 3] = ux; F[f + 4] = uy; F[f + 5] = uz;
      F[f + 6] = y * uz - z * uy;
      F[f + 7] = z * ux - x * uz;
      F[f + 8] = x * uy - y * ux;
      tx = x; ty = y; tz = z;
    }
  }
}

static void bandCholesky(double *A, double *b, int M) {
  for (int r = 0; r < M; r++) {
    int p = r * BAND, from = r > 8 ? r - 8 : 0;
    for (int c = from; c <= r; c++) {
      double t = A[p + r - c];
      int q = c * BAND;
      int k0 = from > (c - 8) ? from : (c - 8);
      for (int k = k0; k < c; k++) t -= A[p + r - k] * A[q + c - k];
      A[p + r - c] = (c == r) ? dsqrt(dmax(t, 1e-9)) : (t / A[q]);
    }
    double t = b[r];
    for (int k = from; k < r; k++) t -= A[p + r - k] * b[k];
    b[r] = t / A[p];
  }
  for (int r = M - 1; r >= 0; r--) {
    double t = b[r];
    int k1 = (M - 1) < (r + 8) ? (M - 1) : (r + 8);
    for (int k = r + 1; k <= k1; k++) t -= A[k * BAND + k - r] * b[k];
    b[r] = t / A[r * BAND];
  }
}

/**
 * params[0..13]:
 *   0: bend, 1: stretch, 2: air, 3: rub, 4: friction, 5: gravity,
 *   6: contact, 7: grip, 8: slipping, 9: aero, 10: aeroTangential,
 *   11: maxSegStrain (default 0.004), 12: maxTotalStrain (0 = off),
 *   13: loss, seconds: steps shorter than this damp stretch and bending as much as one of this length (0 = off)
 */
OUT("stepStrands") void stepStrands(
  int count,
  int n,
  double dt,
  const double *H,
  const double *params,
  const double *rest,
  const double *restF,
  const double *natural,
  const double *hArr,
  const double *stiff,
  const double *clear,
  const double *held,
  const double *crowd,
  const double *shield,
  const double *drift,
  const double *airVel,
  const double *pull,
  double *plane,
  double *head,
  double *F,
  double *x,
  double *v,
  double *A,
  double *b
) {
  double pBend = params[0], pStretch = params[1], pAir = params[2], pRub = params[3];
  double pFric = params[4], pGrav = params[5], pContact = params[6], pGrip = params[7];
  double pSlip = params[8], pAero = params[9], pAeroTan = params[10];
  double maxSegFactor = 1.0 + (params[11] > 0.0 ? params[11] : 0.004);
  double maxTotStrain = params[12];
  double more = 1.0 + dmax(0.0, params[13] - dt) / dt;

  carryFrames(count, n, x, F, restF, head);

  int Sg = n - 1, m = n - 2, M = m * 3;
  double invDt = 1.0 / dt, invDt2 = invDt * invDt;
  double Dl[6], Q[9];

  for (int s = 0; s < count; s++) {
    int base = s * n * 3;
    double h = hArr[s];
    double cb = (pBend * stiff[s]) / (h * h);
    double kb = cb / h;
    double ks = pStretch / h;

    for (int i = 0; i < 2; i++) {
      int o = base + i * 3;
      double a0 = rest[o], a1 = rest[o + 1], a2 = rest[o + 2];
      for (int k = 0; k < 3; k++) {
        Dl[i * 3 + k] = H[k * 4] * a0 + H[k * 4 + 1] * a1 + H[k * 4 + 2] * a2 + H[k * 4 + 3] - x[o + k];
      }
    }

    __builtin_memset(A, 0, (uint32_t)(M * BAND * sizeof(double)));
    __builtin_memset(b, 0, (uint32_t)(M * sizeof(double)));

    #define ADD_BLOCK(ii, jj, kk, a00, a01, a02, a10, a11, a12, a20, a21, a22) do { \
      int _i = (ii), _j = (jj); \
      if (_i >= 2) { \
        int _r = (_i - 2) * 3; \
        double _k = (kk); \
        if (_j < 2) { \
          int _c = _j * 3; \
          b[_r]     -= _k * ((a00) * Dl[_c] + (a01) * Dl[_c + 1] + (a02) * Dl[_c + 2]); \
          b[_r + 1] -= _k * ((a10) * Dl[_c] + (a11) * Dl[_c + 1] + (a12) * Dl[_c + 2]); \
          b[_r + 2] -= _k * ((a20) * Dl[_c] + (a21) * Dl[_c + 1] + (a22) * Dl[_c + 2]); \
        } else { \
          int _off = (_i - _j) * 3, _p = _r * BAND; \
          A[_p + _off]                 += _k * (a00); \
          A[_p + BAND + _off + 1]      += _k * (a10); \
          A[_p + BAND + _off]          += _k * (a11); \
          A[_p + 2 * BAND + _off + 2]  += _k * (a20); \
          A[_p + 2 * BAND + _off + 1]  += _k * (a21); \
          A[_p + 2 * BAND + _off]      += _k * (a22); \
          if (_off) { \
            A[_p + _off - 1]           += _k * (a01); \
            A[_p + _off - 2]           += _k * (a02); \
            A[_p + BAND + _off - 1]    += _k * (a12); \
          } \
        } \
      } \
    } while (0)

    // 1. Point terms (at d = 0)
    for (int i = 2; i < n; i++) {
      int q = s * n + i, o = q * 3, r = (i - 2) * 3, f = (s * Sg + i - 1) * 9;
      double mass = (i == n - 1) ? 0.5 * h : h;
      double w = mass * invDt2;
      double rub = pRub * crowd[q];
      double ca = (mass * (pAir + rub)) * invDt;
      double cl = (mass * (0.5 * pAir + rub)) * invDt - ca;
      double tx = F[f], ty = F[f + 1], tz = F[f + 2];
      double ux = drift[o] * dt, uy = drift[o + 1] * dt, uz = drift[o + 2] * dt;
      // At d = 0, r_vec = -u
      double rx = -ux, ry = -uy, rz = -uz;
      double tdu = tx * rx + ty * ry + tz * rz;

      double gx = w * (-dt * v[o]) - mass * pull[o] + ca * rx + cl * tdu * tx;
      double gy = w * (-dt * v[o + 1]) - mass * pull[o + 1] + ca * ry + cl * tdu * ty + mass * pGrav;
      double gz = w * (-dt * v[o + 2]) - mass * pull[o + 2] + ca * rz + cl * tdu * tz;

      double k0 = w + ca;
      double h00 = k0 + cl * tx * tx, h01 = cl * tx * ty, h02 = cl * tx * tz;
      double h11 = k0 + cl * ty * ty, h12 = cl * ty * tz, h22 = k0 + cl * tz * tz;

      if (pAero > 0.0) {
        double sh = shield ? shield[q] : 1.0;
        double qp = mass * pAero * sh * invDt2;
        double ql = qp * pAeroTan;
        const double *aSrc = airVel ? airVel : drift;
        double arx = -aSrc[o] * dt, ary = -aSrc[o + 1] * dt, arz = -aSrc[o + 2] * dt;
        double atdu = tx * arx + ty * ary + tz * arz;
        double px = arx - atdu * tx, py = ary - atdu * ty, pz = arz - atdu * tz;
        double lPerp = hypot3(px, py, pz);
        double absPar = dfabs(atdu);
        gx += qp * lPerp * px + ql * absPar * atdu * tx;
        gy += qp * lPerp * py + ql * absPar * atdu * ty;
        gz += qp * lPerp * pz + ql * absPar * atdu * tz;
        double invL = lPerp > 1e-15 ? 1.0 / lPerp : 0.0;
        double cIso = qp * lPerp, cTan = 2.0 * ql * absPar - cIso;
        h00 += cIso + cTan * tx * tx + qp * px * px * invL;
        h11 += cIso + cTan * ty * ty + qp * py * py * invL;
        h22 += cIso + cTan * tz * tz + qp * pz * pz * invL;
        h01 += cTan * tx * ty + qp * px * py * invL;
        h02 += cTan * tx * tz + qp * px * pz * invL;
        h12 += cTan * ty * tz + qp * py * pz * invL;
      }

      if (held[q] > 0.0) {
        double a0 = rest[o], a1 = rest[o + 1], a2 = rest[o + 2];
        double ex = H[0] * a0 + H[1] * a1 + H[2] * a2 + H[3] - x[o];
        double ey = H[4] * a0 + H[5] * a1 + H[6] * a2 + H[7] - x[o + 1];
        double ez = H[8] * a0 + H[9] * a1 + H[10] * a2 + H[11] - x[o + 2];
        double l = hypot3(ex, ey, ez);
        double kg = mass * held[q] * dmin(pGrip, pSlip / dmax(l, 1e-6));
        gx -= kg * ex; gy -= kg * ey; gz -= kg * ez;
        h00 += kg; h11 += kg; h22 += kg;
      }

      int c = q * 8;
      if (plane[c + 7]) {
        double nx = plane[c], ny = plane[c + 1], nz = plane[c + 2];
        double sx = plane[c + 4] * dt, sy = plane[c + 5] * dt, sz = plane[c + 6] * dt;
        double gap = nx * x[o] + ny * x[o + 1] + nz * x[o + 2] - plane[c + 3];
        double sn = nx * sx + ny * sy + nz * sz;
        double vn = (nx * v[o] + ny * v[o + 1] + nz * v[o + 2]) * dt;
        double need = clear[q];
        if (gap + dmin(0.0, vn - sn) < need) {
          double kc = mass * pContact;
          double deep = dmin(need - gap, 0.6 * dt) + sn;
          double ex = v[o] * dt - sx, ey = v[o + 1] * dt - sy, ez = v[o + 2] * dt - sz;
          double en = ex * nx + ey * ny + ez * nz;
          double slide = hypot3(ex - en * nx, ey - en * ny, ez - en * nz);
          double kf = (pFric * kc * dmax(0.0, dmin(deep, 0.004))) / dmax(slide, 2e-4);
          double kn = kc - kf;
          double wx = -sx + sn * nx, wy = -sy + sn * ny, wz = -sz + sn * nz;
          gx += -kc * deep * nx + kf * wx;
          gy += -kc * deep * ny + kf * wy;
          gz += -kc * deep * nz + kf * wz;
          h00 += kf + kn * nx * nx;
          h11 += kf + kn * ny * ny;
          h22 += kf + kn * nz * nz;
          h01 += kn * nx * ny;
          h02 += kn * nx * nz;
          h12 += kn * ny * nz;
        }
      }

      b[r] -= gx; b[r + 1] -= gy; b[r + 2] -= gz;
      ADD_BLOCK(i, i, 1.0, h00, h01, h02, h01, h11, h12, h02, h12, h22);
    }

    // 2. Stretch terms
    for (int j = 1; j < Sg; j++) {
      int o = base + j * 3;
      double ex = x[o + 3] - x[o], ey = x[o + 4] - x[o + 1], ez = x[o + 5] - x[o + 2];
      double l = hypot3(ex, ey, ez);
      if (l < 1e-9) l = 1e-9;
      double tx = ex / l, ty = ey / l, tz = ez / l;
      double T = ks * (l - h);
      double gg = dmax(0.0, T / l), aa = ks - gg;
      double xx = gg + aa * tx * tx, yy = gg + aa * ty * ty, zz = gg + aa * tz * tz;
      double xy = aa * tx * ty, xz = aa * tx * tz, yz = aa * ty * tz;
      if (j + 1 >= 2) { int r1 = (j - 1) * 3; b[r1] -= T * tx; b[r1 + 1] -= T * ty; b[r1 + 2] -= T * tz; }
      if (j >= 2)     { int r0 = (j - 2) * 3; b[r0] += T * tx; b[r0 + 1] += T * ty; b[r0 + 2] += T * tz; }
      ADD_BLOCK(j, j, more, xx, xy, xz, xy, yy, yz, xz, yz, zz);
      ADD_BLOCK(j + 1, j + 1, more, xx, xy, xz, xy, yy, yz, xz, yz, zz);
      ADD_BLOCK(j + 1, j, -more, xx, xy, xz, xy, yy, yz, xz, yz, zz);
    }

    // 3. Bending terms
    for (int k = 1; k < Sg; k++) {
      int o = base + k * 3, f = (s * Sg + k - 1) * 9;
      double d0 = natural[o], d1 = natural[o + 1], d2 = natural[o + 2];
      double ax = F[f], ay = F[f + 1], az = F[f + 2];
      double bx = d0 * ax + d1 * F[f + 3] + d2 * F[f + 6];
      double by = d0 * ay + d1 * F[f + 4] + d2 * F[f + 7];
      double bz = d0 * az + d1 * F[f + 5] + d2 * F[f + 8];
      double cx = ay * bz - az * by, cy = az * bx - ax * bz, cz = ax * by - ay * bx;
      double cc = ax * bx + ay * by + az * bz, kk = 1.0 / dmax(0.05, 1.0 + cc);
      Q[0] = cc + kk * cx * cx; Q[1] = kk * cx * cy - cz; Q[2] = kk * cx * cz + cy;
      Q[3] = kk * cx * cy + cz; Q[4] = cc + kk * cy * cy; Q[5] = kk * cy * cz - cx;
      Q[6] = kk * cx * cz - cy; Q[7] = kk * cy * cz + cx; Q[8] = cc + kk * cz * cz;

      double e0x = x[o] - x[o - 3], e0y = x[o + 1] - x[o - 2], e0z = x[o + 2] - x[o - 1];
      double rx = kb * ((x[o + 3] - x[o]) - (Q[0] * e0x + Q[1] * e0y + Q[2] * e0z));
      double ry = kb * ((x[o + 4] - x[o + 1]) - (Q[3] * e0x + Q[4] * e0y + Q[5] * e0z));
      double rz = kb * ((x[o + 5] - x[o + 2]) - (Q[6] * e0x + Q[7] * e0y + Q[8] * e0z));
      double qx = Q[0] * rx + Q[3] * ry + Q[6] * rz;
      double qy = Q[1] * rx + Q[4] * ry + Q[7] * rz;
      double qz = Q[2] * rx + Q[5] * ry + Q[8] * rz;

      if (k + 1 >= 2) { int r2 = (k - 1) * 3; b[r2] -= rx; b[r2 + 1] -= ry; b[r2 + 2] -= rz; }
      if (k >= 2)     { int r1 = (k - 2) * 3; b[r1] += rx + qx; b[r1 + 1] += ry + qy; b[r1 + 2] += rz + qz; }
      if (k - 1 >= 2) { int r0 = (k - 3) * 3; b[r0] -= qx; b[r0 + 1] -= qy; b[r0 + 2] -= qz; }

      ADD_BLOCK(k - 1, k - 1, kb * more, 1, 0, 0, 0, 1, 0, 0, 0, 1);
      ADD_BLOCK(k + 1, k + 1, kb * more, 1, 0, 0, 0, 1, 0, 0, 0, 1);
      ADD_BLOCK(k, k, kb * more, 2 + 2 * Q[0], Q[1] + Q[3], Q[2] + Q[6], Q[1] + Q[3], 2 + 2 * Q[4], Q[5] + Q[7], Q[2] + Q[6], Q[5] + Q[7], 2 + 2 * Q[8]);
      ADD_BLOCK(k, k - 1, -kb * more, 1 + Q[0], Q[1], Q[2], Q[3], 1 + Q[4], Q[5], Q[6], Q[7], 1 + Q[8]);
      ADD_BLOCK(k + 1, k, -kb * more, 1 + Q[0], Q[1], Q[2], Q[3], 1 + Q[4], Q[5], Q[6], Q[7], 1 + Q[8]);
      ADD_BLOCK(k + 1, k - 1, kb * more, Q[0], Q[1], Q[2], Q[3], Q[4], Q[5], Q[6], Q[7], Q[8]);
    }
    #undef ADD_BLOCK

    bandCholesky(A, b, M);

    for (int i = 0; i < 6; i++) {
      x[base + i] += Dl[i];
      v[base + i] = Dl[i] * invDt;
    }
    for (int r = 0; r < M; r++) {
      x[base + 6 + r] += b[r];
      v[base + 6 + r] = b[r] * invDt;
    }

    // 4. Post-solve segment strain guard + contact plane half-space guard
    for (int i = 2; i < n; i++) {
      int o = base + i * 3;
      double ex = x[o] - x[o - 3], ey = x[o + 1] - x[o - 2], ez = x[o + 2] - x[o - 1];
      double l = hypot3(ex, ey, ez);
      if (l > maxSegFactor * h) {
        double k = (maxSegFactor * h) / l - 1.0;
        for (int j = i; j < n; j++) {
          int q = base + j * 3;
          x[q] += k * ex; x[q + 1] += k * ey; x[q + 2] += k * ez;
          v[q] += k * ex * invDt; v[q + 1] += k * ey * invDt; v[q + 2] += k * ez * invDt;
        }
      }
      int c = (s * n + i) * 8;
      if (plane[c + 7]) {
        double nx = plane[c], ny = plane[c + 1], nz = plane[c + 2];
        double gap = nx * x[o] + ny * x[o + 1] + nz * x[o + 2] - plane[c + 3]
          - dt * (nx * plane[c + 4] + ny * plane[c + 5] + nz * plane[c + 6]);
        double least = dmin(clear[s * n + i], 0.0) - 0.0005;
        if (gap < least) {
          double e = dmin(least - gap, dmin(1.5 * dt, 0.5 * h));
          for (int q = o; q < base + n * 3; q += 3) {
            x[q] += e * nx; x[q + 1] += e * ny; x[q + 2] += e * nz;
          }
          double vn = nx * (v[o] - plane[c + 4]) + ny * (v[o + 1] - plane[c + 5]) + nz * (v[o + 2] - plane[c + 6]);
          if (vn < 0.0) {
            v[o] -= vn * nx; v[o + 1] -= vn * ny; v[o + 2] -= vn * nz;
          }
        }
      }
    }

    // 5. Optional whole-strand strain limit (prevents both over-stretch & contact-buckling compression on short/tie styles)
    if (maxTotStrain > 0.0 && n > 2) {
      double tot = 0.0, restTot = h * (double)(n - 2);
      for (int i = 2; i < n; i++) {
        int o = base + i * 3;
        tot += hypot3(x[o] - x[o - 3], x[o + 1] - x[o - 2], x[o + 2] - x[o - 1]);
      }
      double hiTot = restTot * (1.0 + maxTotStrain);
      double loTot = restTot * dmax(0.2, 1.0 - maxTotStrain);
      if ((tot > hiTot || tot < loTot) && tot > 1e-12) {
        double target = tot > hiTot ? hiTot : loTot;
        double scale = target / tot;
        for (int i = 2; i < n; i++) {
          int o = base + i * 3;
          double ex = (x[o] - x[o - 3]) * (scale - 1.0);
          double ey = (x[o + 1] - x[o - 2]) * (scale - 1.0);
          double ez = (x[o + 2] - x[o - 1]) * (scale - 1.0);
          for (int j = i; j < n; j++) {
            int q = base + j * 3;
            x[q] += ex; x[q + 1] += ey; x[q + 2] += ez;
            v[q] += ex * invDt; v[q + 1] += ey * invDt; v[q + 2] += ez * invDt;
          }
        }
      }
    }
  }

  head[0] = H[0]; head[1] = H[1]; head[2] = H[2];
  head[3] = H[4]; head[4] = H[5]; head[5] = H[6];
  head[6] = H[8]; head[7] = H[9]; head[8] = H[10];
  int totalPts = count * n;
  for (int q = 0; q < totalPts * 8; q += 8) {
    if (plane[q + 7]) {
      plane[q + 3] += dt * (plane[q] * plane[q + 4] + plane[q + 1] * plane[q + 5] + plane[q + 2] * plane[q + 6]);
    }
  }
}
