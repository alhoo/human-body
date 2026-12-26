// Soft tissue and cloth with the energies of the Neural Deformable Optimizer (reference_projects/nedo, Apache-2.0).
//
//   clang -O3 -ffast-math -fno-finite-math-only -mcpu=native -fblocks nedo.c -framework Accelerate -o nedo
//   nedo tissue scene.bin tissue.bin          // offsets of the lattice nodes, one set per picture
//   nedo cloth  scene.bin tissue.bin cloth.bin
//
// Tissue: stable Neo-Hookean tetrahedra (nedo/energy/tet.py), each with its own stiffness; nodes at bones are carried by the skeleton.
//         Every step is solved with Newton's method and conjugate gradients until the forces balance to a set tolerance.
// Cloth:  stretching, bending, body contact, cloth contact and friction as in nedo/energy/kernels.py and contact.py, time stepping as in
//         nedo/solver/solver.py, and the trained network of the checkpoint as the optimiser (nedo/nn/network.py).
// Not taken over: the exact guard against passing through (Divide and Truncate). Contact is held by the contact energy alone.
#if defined(__APPLE__) && !defined(NEDO_PORTABLE)
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <mach/mach_time.h>
#else
#include "portable.h"
#endif
#include <math.h>
#include <stdint.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { char name[24]; int32_t type; int64_t n; void *data; } Block;
static Block *blocks; static int blockCount;
static void load(const char *path) {
  FILE *f = fopen(path, "rb"); if (!f) { perror(path); exit(1); }
  for (;;) { Block b; if (fread(b.name, 1, 24, f) != 24) break; fread(&b.type, 4, 1, f); fread(&b.n, 8, 1, f); b.data = malloc(b.n * 4 + 64); if (fread(b.data, 4, b.n, f) != (size_t)b.n) { fprintf(stderr, "short block %s\n", b.name); exit(1); } blocks = realloc(blocks, sizeof(Block) * (blockCount + 1)); blocks[blockCount++] = b; }
  fclose(f);
}
static void *tryGet(const char *name, int *n) { for (int i = 0; i < blockCount; i++) if (!strncmp(blocks[i].name, name, 24)) { if (n) *n = (int)blocks[i].n; return blocks[i].data; } if (n) *n = 0; return NULL; }
static void *get(const char *name, int *n) { void *p = tryGet(name, n); if (p) return p; fprintf(stderr, "missing block %s\n", name); exit(1); }
static float optParam(const char *name, float fallback) { char s[40]; snprintf(s, 40, "nedo_%s", name); const char *e = getenv(s); if (e) return atof(e); float *p = tryGet(name, NULL); return p ? p[0] : fallback; }
static float param(const char *name) { char s[40]; snprintf(s, 40, "nedo_%s", name); const char *e = getenv(s); return e ? atof(e) : ((float *)get(name, NULL))[0]; } // nedo_end=2 ./nedo ... overrides a value
#if defined(__APPLE__) && !defined(NEDO_PORTABLE)
static double now(void) { static mach_timebase_info_data_t t; if (!t.denom) mach_timebase_info(&t); return mach_absolute_time() * 1e-9 * t.numer / t.denom; }
static void parallel(int n, int chunk, void (^body)(int from, int to)) { int k = (n + chunk - 1) / chunk; dispatch_apply(k, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) { int a = (int)i * chunk, b = a + chunk; body(a, b < n ? b : n); }); }
#endif

typedef struct { float x, y, z; } V;
static inline V v3(float x, float y, float z) { return (V){x, y, z}; }
static inline V add(V a, V b) { return v3(a.x + b.x, a.y + b.y, a.z + b.z); }
static inline V sub(V a, V b) { return v3(a.x - b.x, a.y - b.y, a.z - b.z); }
static inline V mul(V a, float s) { return v3(a.x * s, a.y * s, a.z * s); }
static inline V madd(V a, V b, float s) { return v3(a.x + b.x * s, a.y + b.y * s, a.z + b.z * s); }
static inline float dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline V cross(V a, V b) { return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
static inline float len(V a) { return sqrtf(dot(a, a)); }

// ---------------------------------------------------------------------------- skeleton: matrices (3 x 4) at `keyRate`, cubic in between
static float *keys; static int bonesN, keyN; static float keyRate, keyStart;
static void matricesAt(float t, float *out) {
  float u = (t - keyStart) * keyRate; int k = (int)floorf(u); u -= k; float w[4] = {-0.5f * u + u * u - 0.5f * u * u * u, 1 - 2.5f * u * u + 1.5f * u * u * u, 0.5f * u + 2 * u * u - 1.5f * u * u * u, -0.5f * u * u + 0.5f * u * u * u}; int n = bonesN * 12;
  memset(out, 0, n * 4); for (int j = 0; j < 4; j++) { int i = k - 1 + j; i = i < 0 ? 0 : i >= keyN ? keyN - 1 : i; cblas_saxpy(n, w[j], keys + (int64_t)i * n, 1, out, 1); }
}
static inline V moved(const float *m, V p) { return v3(m[0] * p.x + m[1] * p.y + m[2] * p.z + m[3], m[4] * p.x + m[5] * p.y + m[6] * p.z + m[7], m[8] * p.x + m[9] * p.y + m[10] * p.z + m[11]); }
static void carry(int n, const V *rest, const int *idx, const float *w, int per, const float *M, V *out) {
  parallel(n, 1024, ^(int a, int b) { for (int i = a; i < b; i++) { V s = {0, 0, 0}; for (int k = i * per; k < (i + 1) * per; k++) if (w[k] > 0) s = madd(s, moved(M + idx[k] * 12, rest[i]), w[k]); out[i] = s; } });
}

// ---------------------------------------------------------------------------- tissue
static void tissue(const char *outPath) {
  int n3, T4; V *rest = get("nodeRest", &n3); int N = n3 / 3, *tets = get("tets", &T4), T = T4 / 4, per = (int)param("nodePer"); float *mass = get("nodeMass", NULL), *tie = get("nodeHold", NULL), *E = get("tetE", NULL), *vol = get("tetVol", NULL); int *pin = get("nodePin", NULL), *ni = get("nodeBone", NULL); float *nw = get("nodeWeight", NULL);
  float dt = param("tissueDt"), start = param("start"), end = param("end"), fps = param("fps"), nu = param("poisson"), damp = expf(-param("tissueDamping") * dt), tol = param("tissueTolerance"); int steps = (int)lroundf((end - start) / dt), every = (int)lroundf(1 / (fps * dt));
  float a_ = 1 / (2 * (1 + nu)), l_ = nu / ((1 + nu) * (1 - 2 * nu)) + a_; // mu and lambda (shifted by mu, as in the reference) for E = 1
  float *Dm = malloc(T * 36), *W = malloc(T * 4), *diag = calloc(N, 4); for (int t = 0; t < T; t++) {
    int *q = tets + t * 4; V a = sub(rest[q[1]], rest[q[0]]), b = sub(rest[q[2]], rest[q[0]]), c = sub(rest[q[3]], rest[q[0]]); float d = dot(a, cross(b, c)); V r0 = mul(cross(b, c), 1 / d), r1 = mul(cross(c, a), 1 / d), r2 = mul(cross(a, b), 1 / d); float *m = Dm + t * 9; // rows of the inverse
    m[0] = r0.x; m[1] = r0.y; m[2] = r0.z; m[3] = r1.x; m[4] = r1.y; m[5] = r1.z; m[6] = r2.x; m[7] = r2.y; m[8] = r2.z; W[t] = E[t] * vol[t]; if (d <= 0) { fprintf(stderr, "tet %d is inside out\n", t); exit(1); }
    V g[4] = {mul(add(r0, add(r1, r2)), -1), r0, r1, r2}; for (int k = 0; k < 4; k++) diag[q[k]] += W[t] * (a_ + l_ / 3) * dot(g[k], g[k]); }
  for (int i = 0; i < N; i++) diag[i] = 1 / (diag[i] + mass[i] / (dt * dt));
  int *first = calloc(N + 1, 4), *where = malloc(T * 16); for (int i = 0; i < T * 4; i++) first[tets[i] + 1]++; for (int i = 0; i < N; i++) first[i + 1] += first[i]; { int *c = malloc(N * 4); memcpy(c, first, N * 4); for (int i = 0; i < T * 4; i++) where[c[tets[i]]++] = i; free(c); }
  float *blk = malloc((size_t)T * 4 * 24), *Pi = malloc((size_t)N * 24); V *F = malloc(T * 36), *C = malloc(T * 36), *H = malloc(T * 48), *x = malloc(n3 * 4), *x0 = malloc(n3 * 4), *v = calloc(N, 12), *xk = malloc(n3 * 4); __block V *xn = malloc(n3 * 4); V *inert = malloc(n3 * 4), *g = malloc(n3 * 4), *r = malloc(n3 * 4), *p = malloc(n3 * 4), *z = malloc(n3 * 4), *Ap = malloc(n3 * 4), *dx = malloc(n3 * 4), *ext = malloc(n3 * 4); float *P = malloc(T * 4), *Ph = malloc(T * 4), *M = malloc(bonesN * 48);
  void (^gather)(V *) = ^(V *out) { parallel(N, 512, ^(int a, int b) { for (int i = a; i < b; i++) { V s = {0, 0, 0}; if (!pin[i]) for (int k = first[i]; k < first[i + 1]; k++) s = add(s, H[where[k]]); out[i] = s; } }); };
  // forces of all tets at x; keeps F, its cofactors and the pressure for the products with the second derivative
  void (^elastic)(V *) = ^(V *out) {
    parallel(T, 2048, ^(int from, int to) { for (int t = from; t < to; t++) {
      int *q = tets + t * 4; const float *m = Dm + t * 9; V a = sub(x[q[1]], x[q[0]]), b = sub(x[q[2]], x[q[0]]), c = sub(x[q[3]], x[q[0]]), *f = F + t * 3, *e = C + t * 3;
      for (int k = 0; k < 3; k++) f[k] = add(add(mul(a, m[k]), mul(b, m[3 + k])), mul(c, m[6 + k])); e[0] = cross(f[1], f[2]); e[1] = cross(f[2], f[0]); e[2] = cross(f[0], f[1]);
      float J = dot(f[0], e[0]), w = W[t]; P[t] = l_ * (J - 1) - a_; V s0 = madd(mul(f[0], a_), e[0], P[t]), s1 = madd(mul(f[1], a_), e[1], P[t]), s2 = madd(mul(f[2], a_), e[2], P[t]), h[3];
      { float p00 = dot(f[0], f[0]), p11 = dot(f[1], f[1]), p22 = dot(f[2], f[2]), p01 = fabsf(dot(f[0], f[1])), p02 = fabsf(dot(f[0], f[2])), p12 = fabsf(dot(f[1], f[2])), top = a_ / sqrtf(fmaxf(p00 + p01 + p02, fmaxf(p01 + p11 + p12, p02 + p12 + p22))); Ph[t] = P[t] < -top ? -top : P[t] > top ? top : P[t]; } // the second derivative is kept convex: its pressure stays where no element can buckle
      for (int k = 0; k < 3; k++) h[k] = mul(add(add(mul(s0, m[k * 3]), mul(s1, m[k * 3 + 1])), mul(s2, m[k * 3 + 2])), w); H[t * 4] = mul(add(h[0], add(h[1], h[2])), -1); H[t * 4 + 1] = h[0]; H[t * 4 + 2] = h[1]; H[t * 4 + 3] = h[2]; } }); gather(out); };
  void (^product)(const V *, V *) = ^(const V *d, V *out) {
    parallel(T, 2048, ^(int from, int to) { for (int t = from; t < to; t++) {
      int *q = tets + t * 4; const float *m = Dm + t * 9; V a = sub(d[q[1]], d[q[0]]), b = sub(d[q[2]], d[q[0]]), c = sub(d[q[3]], d[q[0]]), *f = F + t * 3, *e = C + t * 3, D[3], s[3], h[3];
      for (int k = 0; k < 3; k++) D[k] = add(add(mul(a, m[k]), mul(b, m[3 + k])), mul(c, m[6 + k])); float dJ = l_ * (dot(e[0], D[0]) + dot(e[1], D[1]) + dot(e[2], D[2])), w = W[t], pr = Ph[t];
      V c0 = add(cross(D[1], f[2]), cross(f[1], D[2])), c1 = add(cross(D[2], f[0]), cross(f[2], D[0])), c2 = add(cross(D[0], f[1]), cross(f[0], D[1])); s[0] = madd(madd(mul(D[0], a_), e[0], dJ), c0, pr); s[1] = madd(madd(mul(D[1], a_), e[1], dJ), c1, pr); s[2] = madd(madd(mul(D[2], a_), e[2], dJ), c2, pr);
      for (int k = 0; k < 3; k++) h[k] = mul(add(add(mul(s[0], m[k * 3]), mul(s[1], m[k * 3 + 1])), mul(s[2], m[k * 3 + 2])), w); H[t * 4] = mul(add(h[0], add(h[1], h[2])), -1); H[t * 4 + 1] = h[0]; H[t * 4 + 2] = h[1]; H[t * 4 + 3] = h[2]; } }); gather(out);
    float k = 1 / (dt * dt); for (int i = 0; i < N; i++) if (!pin[i]) out[i] = madd(out[i], d[i], mass[i] * k + tie[i]); };
  // energy at x: a step of Newton's method that would raise it is halved until it does not
  double *part = malloc(sizeof(double) * (T / 2048 + 1)); double (^energy)(void) = ^double(void) {
    parallel(T, 2048, ^(int from, int to) { double s = 0; for (int t = from; t < to; t++) { int *q = tets + t * 4; const float *m = Dm + t * 9; V a = sub(x[q[1]], x[q[0]]), b = sub(x[q[2]], x[q[0]]), c = sub(x[q[3]], x[q[0]]), f[3]; for (int k = 0; k < 3; k++) f[k] = add(add(mul(a, m[k]), mul(b, m[3 + k])), mul(c, m[6 + k])); float J = dot(f[0], cross(f[1], f[2])), h = J - 1 - a_ / l_; s += W[t] * (0.5f * a_ * (dot(f[0], f[0]) + dot(f[1], f[1]) + dot(f[2], f[2]) - 3) + 0.5f * l_ * h * h); } part[from / 2048] = s; });
    double e = 0, k = 1 / (dt * dt); for (int i = 0; i * 2048 < T; i++) e += part[i]; for (int i = 0; i < N; i++) if (!pin[i]) { V o = sub(x[i], inert[i]); V h = sub(x[i], xn[i]); e += mass[i] * (0.5 * k * dot(o, o) - dot(ext[i], x[i])) + 0.5 * tie[i] * dot(h, h); } return e; };
  // 3 x 3 block of every node, inverted: what steers the conjugate gradients
  void (^blocksOf)(void) = ^{
    parallel(T, 2048, ^(int from, int to) { for (int t = from; t < to; t++) { const float *m = Dm + t * 9; V *e = C + t * 3; float w = W[t]; for (int k = 0; k < 4; k++) { V r = k ? v3(m[k * 3 - 3], m[k * 3 - 2], m[k * 3 - 1]) : v3(-m[0] - m[3] - m[6], -m[1] - m[4] - m[7], -m[2] - m[5] - m[8]), c = add(add(mul(e[0], r.x), mul(e[1], r.y)), mul(e[2], r.z)); float d = w * a_ * dot(r, r), l = w * l_, *o = blk + (t * 4 + k) * 6; o[0] = d + l * c.x * c.x; o[1] = l * c.x * c.y; o[2] = l * c.x * c.z; o[3] = d + l * c.y * c.y; o[4] = l * c.y * c.z; o[5] = d + l * c.z * c.z; } } });
    parallel(N, 1024, ^(int from, int to) { for (int i = from; i < to; i++) { float s[6] = {0}; for (int k = first[i]; k < first[i + 1]; k++) for (int j = 0; j < 6; j++) s[j] += blk[where[k] * 6 + j]; float q = mass[i] / (dt * dt) + tie[i]; s[0] += q; s[3] += q; s[5] += q; float A = s[3] * s[5] - s[4] * s[4], B = s[2] * s[4] - s[1] * s[5], D = s[1] * s[4] - s[2] * s[3], d = 1 / (s[0] * A + s[1] * B + s[2] * D), *o = Pi + i * 6; o[0] = A * d; o[1] = B * d; o[2] = D * d; o[3] = (s[0] * s[5] - s[2] * s[2]) * d; o[4] = (s[1] * s[2] - s[0] * s[4]) * d; o[5] = (s[0] * s[3] - s[1] * s[1]) * d; } }); };
  V (^steer)(int, V) = ^V(int i, V q) { const float *o = Pi + i * 6; return v3(o[0] * q.x + o[1] * q.y + o[2] * q.z, o[1] * q.x + o[3] * q.y + o[4] * q.z, o[2] * q.x + o[4] * q.y + o[5] * q.z); };
  FILE *out = fopen(outPath, "wb"); matricesAt(start, M); carry(N, rest, ni, nw, per, M, xk); memcpy(x, xk, n3 * 4); fwrite(&N, 4, 1, out);
  double began = now(), worst = 0, sumRes = 0; long its = 0, frames = 0, halved = 0, newtons = 0, turned = 0; float minJ = 1; V G = {0, -9.81f, 0}; V *off = malloc(n3 * 4);
  for (int s = 0; s <= steps; s++) {
    if (s % every == 0) { for (int i = 0; i < N; i++) off[i] = sub(x[i], xk[i]); fwrite(off, 12, N, out); frames++; } if (s == steps) break;
    matricesAt(start + (s + 1) * dt, M); carry(N, rest, ni, nw, per, M, xn); float *M_ = M; V *xn_ = xn;
    // the body was measured standing in gravity, so its rest shape already carries it: only the change of gravity against the bones acts
    parallel(N, 1024, ^(int a, int b) { for (int i = a; i < b; i++) { V h = {0, 0, 0}; for (int k = i * per; k < (i + 1) * per; k++) if (nw[k] > 0) { const float *m = M_ + ni[k] * 12; h = madd(h, v3(m[1], m[5], m[9]), nw[k] * G.y); } ext[i] = sub(G, h);
      V vk = mul(sub(xn[i], xk[i]), 1 / dt); x0[i] = x[i]; inert[i] = pin[i] ? xn[i] : madd(x[i], add(vk, mul(sub(v[i], vk), damp)), dt); x[i] = pin[i] ? xn[i] : madd(inert[i], ext[i], dt * dt); } });
    float k = 1 / (dt * dt); double g0 = 0, gn = 0;
    for (int newton = 0; newton < 5; newton++) {
      elastic(g); gn = 0; for (int i = 0; i < N; i++) if (!pin[i]) { g[i] = madd(madd(madd(g[i], sub(x[i], inert[i]), mass[i] * k), ext[i], -mass[i]), sub(x[i], xn_[i]), tie[i]); gn += dot(g[i], g[i]); } gn = sqrt(gn); if (!newton) { g0 = 0; for (int i = 0; i < N; i++) if (!pin[i]) g0 += pow(mass[i] * 9.81, 2); g0 = sqrt(g0); } // measured against the weight of the tissue
      if (gn < tol * g0) break;
      blocksOf(); newtons++; double rz = 0, first_ = 0; for (int i = 0; i < N; i++) { r[i] = pin[i] ? v3(0, 0, 0) : mul(g[i], -1); dx[i] = v3(0, 0, 0); p[i] = z[i] = steer(i, r[i]); rz += dot(r[i], z[i]); } first_ = rz;
      for (int cg = 0; cg < 60; cg++) { product(p, Ap); double pq = 0; for (int i = 0; i < N; i++) pq += dot(p[i], Ap[i]); its++; if (pq <= 0) { if (!cg) memcpy(dx, z, n3 * 4); break; } float al = rz / pq; double rn = 0; for (int i = 0; i < N; i++) { dx[i] = madd(dx[i], p[i], al); r[i] = madd(r[i], Ap[i], -al); z[i] = steer(i, r[i]); rn += dot(r[i], z[i]); } if (rn < 1e-3 * first_) break; float be = rn / rz; rz = rn; for (int i = 0; i < N; i++) p[i] = madd(z[i], p[i], be); }
      double e0 = energy(), e1 = 0, part_ = 1, slope = 0; for (int i = 0; i < N; i++) if (!pin[i]) slope += dot(g[i], dx[i]); for (int i = 0; i < N; i++) x[i] = add(x[i], dx[i]);
      for (int cut = 0; cut < 12 && (e1 = energy()) > e0 + 1e-4 * part_ * slope + 1e-6 * fabs(e0); cut++) { part_ /= 2; halved++; for (int i = 0; i < N; i++) x[i] = madd(x[i], dx[i], -part_); }
    }
    if (!isfinite(gn)) { fprintf(stderr, "tissue broke at step %d\n", s); exit(2); }
    sumRes += gn / g0; if (gn / g0 > worst) worst = gn / g0; for (int i = 0; i < N; i++) v[i] = mul(sub(x[i], x0[i]), 1 / dt); V *swap = xk; xk = xn; xn = swap;
    if (s % 60 == 0) { for (int t = 0; t < T; t++) { int *q = tets + t * 4; if (pin[q[0]] + pin[q[1]] + pin[q[2]] + pin[q[3]] > 1) continue; float J = dot(F[t * 3], C[t * 3]); if (J < minJ) minJ = J; if (J < 0) turned++; } fprintf(stderr, "\rtissue %.2f s, %.0f ms a step, %.1f products, %.1f solves, %ld halved, least volume %.2f   ", start + s * dt, 1000 * (now() - began) / (s + 1), (double)its / (s + 1), (double)newtons / (s + 1), halved, minJ); }
  }
  fclose(out); printf("{\"nodes\":%d,\"tets\":%d,\"steps\":%d,\"frames\":%ld,\"seconds\":%.1f,\"productsPerStep\":%.2f,\"meanResidual\":%.2e,\"worstResidual\":%.2e,\"leastVolume\":%.3f,\"halved\":%ld,\"insideOut\":%.2e}\n", N, T, steps, frames, now() - began, (double)its / steps, sumRes / steps, worst, minJ, halved, (double)turned / T / (steps / 60 + 1));
}

// ---------------------------------------------------------------------------- network of the checkpoint
#define WIDTH 96
static float *weightsOf(const char *n) { return get(n, NULL); }
typedef struct { float *w, *b; int in, out; } Linear;
static Linear linear(const char *name, int in, int out) { char s[64]; Linear l = {0, 0, in, out}; snprintf(s, 64, "%s.w", name); l.w = weightsOf(s); snprintf(s, 64, "%s.b", name); l.b = weightsOf(s); return l; }
static Linear in0, in2, proj, mlp0, mlp2, dir0, dir2, sc0, sc2; static float *n1w, *n1b, *n2w, *n2b, *now_, *nob;
static void apply(Linear l, const float *x, float *y, int n) { cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, l.out, l.in, 1, x, l.in, l.w, l.in, 0, y, l.out); for (int i = 0; i < n; i++) for (int k = 0; k < l.out; k++) y[i * l.out + k] += l.b[k]; }
static void silu(float *x, int n) { float t[4096]; for (int a = 0; a < n; a += 4096) { int m = n - a < 4096 ? n - a : 4096; for (int i = 0; i < m; i++) t[i] = -x[a + i]; vvexpf(t, t, &m); for (int i = 0; i < m; i++) x[a + i] /= 1 + t[i]; } }
static void gelu(float *x, int n) { float t[4096]; for (int a = 0; a < n; a += 4096) { int m = n - a < 4096 ? n - a : 4096; float *y = x + a; for (int i = 0; i < m; i++) t[i] = -0.5f * y[i] * y[i]; vvexpf(t, t, &m);
  for (int i = 0; i < m; i++) { float z = fabsf(y[i]) * 0.70710678f, k = 1 / (1 + 0.3275911f * z), q = ((((1.061405429f * k - 1.453152027f) * k + 1.421413741f) * k - 0.284496736f) * k + 0.254829592f) * k * t[i]; y[i] *= y[i] < 0 ? 0.5f * q : 1 - 0.5f * q; } } }
static void norm(float *x, int n, const float *w, const float *b) { for (int i = 0; i < n; i++) { float *q = x + i * WIDTH, m = 0, s = 0; for (int k = 0; k < WIDTH; k++) m += q[k]; m /= WIDTH; for (int k = 0; k < WIDTH; k++) { q[k] -= m; s += q[k] * q[k]; } s = 1 / sqrtf(s / WIDTH + 1e-5f); for (int k = 0; k < WIDTH; k++) q[k] = q[k] * s * w[k] + b[k]; } }
static void buildNetwork(void) { in0 = linear("in0", 9, 96); in2 = linear("in2", 96, 96); proj = linear("proj", 96, 96); mlp0 = linear("mlp0", 96, 384); mlp2 = linear("mlp2", 384, 96); dir0 = linear("dir0", 96, 96); dir2 = linear("dir2", 96, 3); sc0 = linear("sc0", 96, 96); sc2 = linear("sc2", 96, 3); n1w = weightsOf("norm1.w"); n1b = weightsOf("norm1.b"); n2w = weightsOf("norm2.w"); n2b = weightsOf("norm2.b"); now_ = weightsOf("normo.w"); nob = weightsOf("normo.b"); }
/** One update for every vertex from the gradient and what was done last. */
static void network(int N, const V *grad, V *lastGrad, const V *lastStep, float *logScale, const int *start, const int *nb, V *out) {
  static float *H, *Q; if (!H) { H = malloc(N * WIDTH * 4); Q = malloc(N * WIDTH * 4); }
  double s = 0; for (int i = 0; i < N; i++) s += dot(grad[i], grad[i]); float rms = fmax(sqrt(s / (3.0 * N)), 1.17549435e-38), sc[3]; for (int k = 0; k < 3; k++) sc[k] = fmaxf(expf(logScale[k]), 1.17549435e-38f); float *sc_ = sc, *H_ = H, *Q_ = Q;
  parallel(N, 512, ^(int a, int b) { int n = b - a, m = n * 9; float f[512 * 9], h[512 * WIDTH]; for (int i = 0; i < n; i++) { const float *g = (const float *)&grad[a + i], *lg = (const float *)&lastGrad[a + i], *lu = (const float *)&lastStep[a + i]; for (int k = 0; k < 3; k++) { f[i * 9 + k] = g[k] / rms * 0.1f; f[i * 9 + 3 + k] = lg[k] / rms * 0.1f; f[i * 9 + 6 + k] = lu[k] / sc_[k] * 0.1f; } }
    vvtanhf(f, f, &m); for (int i = 0; i < m; i++) f[i] *= 10; apply(in0, f, h, n); silu(h, n * WIDTH); apply(in2, h, H_ + a * WIDTH, n); memcpy(Q_ + a * WIDTH, H_ + a * WIDTH, n * WIDTH * 4); norm(Q_ + a * WIDTH, n, n1w, n1b); });
  double *mean = calloc(WIDTH * 64, 8); int chunks = (N + 511) / 512; (void)chunks;
  parallel(N, 512, ^(int a, int b) { int n = b - a, m3 = n * 3; float *q = malloc(n * WIDTH * 4 * 7), *h = q + n * WIDTH, *y = h + n * WIDTH, *big = y + n * WIDTH; // big: 4 x WIDTH
    memset(q, 0, n * WIDTH * 4); for (int i = 0; i < n; i++) { float *t = q + i * WIDTH; int c = start[a + i + 1] - start[a + i]; for (int k = start[a + i]; k < start[a + i + 1]; k++) { const float *u = Q_ + nb[k] * WIDTH; for (int j = 0; j < WIDTH; j++) t[j] += u[j]; } float d = 1.0f / c; for (int j = 0; j < WIDTH; j++) t[j] *= d; }
    apply(proj, q, h, n); float *x = H_ + a * WIDTH; for (int i = 0; i < n * WIDTH; i++) { x[i] += h[i]; y[i] = x[i]; } norm(y, n, n2w, n2b); apply(mlp0, y, big, n); gelu(big, n * 4 * WIDTH); apply(mlp2, big, h, n); for (int i = 0; i < n * WIDTH; i++) x[i] += h[i];
    norm(x, n, now_, nob); double *mm = mean + (a / 512) * WIDTH; for (int i = 0; i < n; i++) for (int k = 0; k < WIDTH; k++) mm[k] += x[i * WIDTH + k]; apply(dir0, x, h, n); silu(h, n * WIDTH); float *o = (float *)(out + a); apply(dir2, h, o, n); vvtanhf(o, o, &m3); free(q); });
  float avg[WIDTH] = {0}, h[WIDTH], c[3]; for (int k = 0; k < WIDTH; k++) { double t = 0; for (int j = 0; j < 64; j++) t += mean[j * WIDTH + k]; avg[k] = t / N; } free(mean); apply(sc0, avg, h, 1); silu(h, WIDTH); apply(sc2, h, c, 1);
  for (int k = 0; k < 3; k++) { logScale[k] = fmaxf(logScale[k] + 2 * tanhf(c[k] / 2) - 1, -20); sc[k] = expf(logScale[k]); } for (int i = 0; i < N; i++) out[i] = v3(out[i].x * sc[0], out[i].y * sc[1], out[i].z * sc[2]); memcpy(lastGrad, grad, N * 12);
}

// ---------------------------------------------------------------------------- closest points and a grid for finding them
static V closestOnTriangle(V p, V a, V b, V c, float *w) {
  V ab = sub(b, a), ac = sub(c, a), n = cross(ab, ac); float A = dot(n, n); if (A > 0) { float v = dot(cross(sub(p, a), ac), n) / A, u = dot(cross(ab, sub(p, a)), n) / A, t = 1 - v - u; if (v >= 0 && u >= 0 && t >= 0) { w[0] = t; w[1] = v; w[2] = u; return add(a, add(mul(ab, v), mul(ac, u))); } }
  V q[3] = {a, b, c}, best = a; float d = dot(sub(p, a), sub(p, a)); w[0] = 1; w[1] = w[2] = 0; for (int i = 0; i < 3; i++) { int j = (i + 1) % 3; V e = sub(q[j], q[i]); float l = dot(e, e), t = l > 0 ? dot(sub(p, q[i]), e) / l : 0; t = t < 0 ? 0 : t > 1 ? 1 : t; V o = madd(q[i], e, t); float f = dot(sub(p, o), sub(p, o)); if (f < d) { d = f; best = o; w[0] = w[1] = w[2] = 0; w[i] = 1 - t; w[j] = t; } } return best;
}
static V closestOnEdges(V a, V b, V c, V d, float *s, float *t) { // a..b against c..d; returns the difference
  V u = sub(b, a), v = sub(d, c), r = sub(a, c); float A = dot(u, u), e = dot(v, v), f = dot(v, r), k = dot(u, r), g = dot(u, v), q = A * e - g * g; float x = q > 1e-5f * A * e ? (g * f - k * e) / q : 0; x = x < 0 ? 0 : x > 1 ? 1 : x; float y = (g * x + f) / e; if (y < 0) { y = 0; x = -k / A; } else if (y > 1) { y = 1; x = (g - k) / A; } x = x < 0 ? 0 : x > 1 ? 1 : x; *s = x; *t = y; return sub(madd(a, u, x), madd(c, v, y));
}
typedef struct { float cell; int size, *start, *item, cap; } Grid;
static inline uint32_t hashOf(int x, int y, int z, int size) { return (((uint32_t)x * 73856093u) ^ ((uint32_t)y * 19349663u) ^ ((uint32_t)z * 83492791u)) & (size - 1); }
/** Boxes (lo, hi) into cells. */
static void fill(Grid *g, int n, const V *lo, const V *hi) {
  if (!g->start) g->start = malloc((g->size + 1) * 4); memset(g->start, 0, (g->size + 1) * 4); float k = 1 / g->cell; int total = 0;
  for (int pass = 0; pass < 2; pass++) { for (int i = 0; i < n; i++) for (int x = floorf(lo[i].x * k); x <= floorf(hi[i].x * k); x++) for (int y = floorf(lo[i].y * k); y <= floorf(hi[i].y * k); y++) for (int z = floorf(lo[i].z * k); z <= floorf(hi[i].z * k); z++) { uint32_t h = hashOf(x, y, z, g->size); if (!pass) { g->start[h]++; total++; } else g->item[--g->start[h]] = i; }
    if (!pass) { if (total > g->cap) { g->cap = total * 3 / 2; free(g->item); g->item = malloc(g->cap * 4); } int s = 0; for (int h = 0; h <= g->size; h++) { s += g->start[h]; g->start[h] = s; } } }
}

// ---------------------------------------------------------------------------- cloth
static inline float contactLoad(float gap, float r, float k) { float p = r - gap; return p > 0 ? k * (p / r) * p : 0; }
static inline V slip(V rel, V n, float load, float eps) { V t = madd(rel, n, -dot(rel, n)); float d = len(t); if (d <= 0) return v3(0, 0, 0); float q = d / eps, f = d < eps ? load * q * (2 - q) : load; V g = mul(t, f / d); return madd(g, n, -dot(g, n)); }
typedef struct { int kind, a, b, c, d; } Pair; // 0: vertex a, triangle b c d; 1: edges a b and c d
typedef struct { Pair *p; int n, cap; } List;
// The guard of the reference ("Divide and Truncate", collision/dat.py and separators.py): two pieces of cloth that are apart get a plane between
// them, and no point may move across it. A dress that starts without crossings then never gets any.
#define APART 5e-6f // closest that two pieces may come, metres
typedef struct { V n, at; float gap; } Plane;
/** Tries the direction `axis` as a separation of the points a from the points b. */
static inline void separate(V axis, const V *a, int na, const V *b, int nb, Plane *best) {
  float l = len(axis); if (l <= 1e-9f) return; V n = mul(axis, 1 / l), o = b[0], sa, sb; float amin = 9, amax = -9, bmin = 9, bmax = -9; V low = o, high = o; (void)sa; (void)sb;
  for (int i = 0; i < na; i++) { float d = dot(n, sub(a[i], o)); if (d < amin) amin = d; if (d > amax) amax = d; } for (int i = 0; i < nb; i++) { float d = dot(n, sub(b[i], o)); if (d < bmin) { bmin = d; low = b[i]; } if (d > bmax) { bmax = d; high = b[i]; } }
  if (amin - bmax > best->gap) *best = (Plane){n, high, amin - bmax}; if (bmin - amax > best->gap) *best = (Plane){mul(n, -1), low, bmin - amax};
}
static inline V crossOf(V u, V v) { V c = cross(u, v); float c2 = dot(c, c); return c2 <= 1e-8f * dot(u, u) * dot(v, v) ? v3(0, 0, 0) : mul(c, 1 / sqrtf(c2)); }
/** How much of its way d a point at p may go on its side of the plane. */
static inline float allowed(V p, V d, V n, V at, float keep) { float s0 = dot(n, sub(p, at)) - APART, s1 = s0 + dot(n, d); if (s0 < 0) return s1 >= s0 ? 1 : 0; if (s1 >= 0) return 1; float t = s0 / (s0 - s1) * keep; return t < 0 ? 0 : t > 1 ? 1 : t; }
static inline void atMost(_Atomic float *f, float t) { float o = *f; while (t < o && !atomic_compare_exchange_weak(f, &o, t)); }
#define QUERY 0.010f // pieces of cloth closer than this are looked after
#define KEEP 0.85f // part of the free way that a point may use
#define REACH (KEEP * QUERY / 2) // farthest a point may go before the search is repeated
#define CHUNKS 32
static List found[CHUNKS];
static int cmpInt(const void *a, const void *b) { return *(int *)a - *(int *)b; }

static void cloth(const char *tissuePath, const char *outPath) {
  int n3, F3, E2, h4; V *rest = get("clothRest", &n3); int N = n3 / 3, *faces = get("clothFaces", &F3), nF = F3 / 3, *edges = get("clothEdges", &E2), nE = E2 / 2, *hinge = get("clothHinges", &h4), nH = h4 / 4, *gs = get("graphStart", NULL), *gn = get("graphNext", NULL);
  float dt = param("dt"), start = param("start"), end = param("end"), fps = param("fps"), rho = param("density"), mu = param("tri_ke"), ka = param("tri_ka"), ke = param("edge_ke"), fr = param("friction"), cfr = param("cloth_friction"), br = param("body_contact_radius"), bk = param("body_contact_stiffness"), cr = param("cloth_contact_radius"), ck = param("cloth_contact_stiffness"), eps = 0.01f * dt, G = 9.81f; int iterations = (int)param("iterations"), steps = (int)lroundf((end - start) / dt), every = (int)lroundf(1 / (fps * dt));
  float bulk = ka + mu; float *dm = malloc(nF * 16), *area = malloc(nF * 4), *m = calloc(N, 4), *hw = malloc(nH * 4); V *flat = get("clothFlat", NULL); // rest lengths come from the pattern
  for (int f = 0; f < nF; f++) { V a = flat[faces[f * 3]], b = sub(flat[faces[f * 3 + 1]], a), c = sub(flat[faces[f * 3 + 2]], a), n = cross(b, c); float l = len(n), bl = len(b); area[f] = l / 2; float cx = dot(c, b) / bl, cy = l / bl; dm[f * 4] = 1 / bl; dm[f * 4 + 1] = -cx / (bl * cy); dm[f * 4 + 2] = 0; dm[f * 4 + 3] = 1 / cy; for (int k = 0; k < 3; k++) m[faces[f * 3 + k]] += rho * area[f] / 3; } // dm = [00 01; 10 11]
  for (int h = 0; h < nH; h++) hw[h] = ke * len(sub(flat[hinge[h * 4 + 3]], flat[hinge[h * 4 + 2]]));
  buildNetwork();
  // body: skin carried by the skeleton plus the offsets of the lattice
  int s3, bf3; V *skin = get("skinRest", &s3); int S = s3 / 3, *si = get("skinBone", NULL), *cell = get("skinCell", NULL), *bf = get("bodyFaces", &bf3), nB = bf3 / 3; float *sw = get("skinWeight", NULL), *cw = get("skinShare", NULL);
  FILE *tf = fopen(tissuePath, "rb"); int nodes; fread(&nodes, 4, 1, tf); int frames = (int)lroundf((end - start) * fps) + 1; V *off = malloc((size_t)frames * nodes * 12); if (fread(off, 12, (size_t)frames * nodes, tf) != (size_t)frames * nodes) { fprintf(stderr, "tissue file is short\n"); exit(1); } fclose(tf);
  float *M = malloc(bonesN * 48); V *body = malloc(s3 * 4), *next = malloc(s3 * 4), *bn = malloc(s3 * 4), *d = malloc(nodes * 12);
  int *bvs = calloc(S + 1, 4), *bv = malloc(bf3 * 4); for (int i = 0; i < bf3; i++) bvs[bf[i] + 1]++; for (int i = 0; i < S; i++) bvs[i + 1] += bvs[i]; { int *c = malloc(S * 4); memcpy(c, bvs, S * 4); for (int i = 0; i < bf3; i++) bv[c[bf[i]]++] = i / 3; free(c); }
  void (^pose)(float, V *) = ^(float t, V *out) {
    matricesAt(t, M); carry(S, skin, si, sw, 4, M, out); float u = (t - start) * fps; int k = (int)floorf(u); u -= k; float w[4] = {-0.5f * u + u * u - 0.5f * u * u * u, 1 - 2.5f * u * u + 1.5f * u * u * u, 0.5f * u + 2 * u * u - 1.5f * u * u * u, -0.5f * u * u + 0.5f * u * u * u}; memset(d, 0, nodes * 12); for (int j = 0; j < 4; j++) { int i = k - 1 + j; i = i < 0 ? 0 : i >= frames ? frames - 1 : i; cblas_saxpy(nodes * 3, w[j], (float *)(off + (size_t)i * nodes), 1, (float *)d, 1); }
    parallel(S, 2048, ^(int a, int b) { for (int i = a; i < b; i++) if (cell[i * 8] >= 0) { V s = {0, 0, 0}; for (int q = i * 8; q < i * 8 + 8; q++) s = madd(s, d[cell[q]], cw[q]); out[i] = add(out[i], s); } }); };
  void (^normals)(void) = ^{ memset(bn, 0, s3 * 4); for (int f = 0; f < nB; f++) { int *q = bf + f * 3; V n = cross(sub(next[q[1]], next[q[0]]), sub(next[q[2]], next[q[0]])); for (int k = 0; k < 3; k++) bn[q[k]] = add(bn[q[k]], n); } };
  int *arm = get("skinArm", NULL); V *x = malloc(n3 * 4), *x1 = malloc(n3 * 4), *v = calloc(N, 12), *pv = calloc(N, 12), *inert = malloc(n3 * 4), *g = malloc(n3 * 4), *lg = calloc(N, 12), *lu = calloc(N, 12), *up = malloc(n3 * 4), *cp = malloc(n3 * 4), *cd = malloc(n3 * 4), *cn = malloc(n3 * 4); float ls[3] = {logf(1e-4f), logf(1e-4f), logf(1e-4f)}, *ls_ = ls, *gap = malloc(N * 4); int *has = malloc(N * 4);
  // elastic forces are gathered per vertex, so that they can be computed in parallel
  V *ef = malloc((size_t)(nF * 3 + nH * 4) * 12); int *is = calloc(N + 1, 4), *iw = malloc((nF * 3 + nH * 4) * 4); for (int i = 0; i < F3; i++) is[faces[i] + 1]++; for (int i = 0; i < h4; i++) is[hinge[i] + 1]++; for (int i = 0; i < N; i++) is[i + 1] += is[i]; { int *c = malloc(N * 4); memcpy(c, is, N * 4); for (int i = 0; i < F3; i++) iw[c[faces[i]]++] = i; for (int i = 0; i < h4; i++) iw[c[hinge[i]]++] = F3 + i; free(c); }
  // two rings of neighbours, which contact leaves out
  int *rs = calloc(N + 1, 4), *rn = NULL, rcap = 0, rc = 0; for (int i = 0; i < N; i++) { int tmp[512], c = 0; for (int k = gs[i]; k < gs[i + 1]; k++) { int j = gn[k]; if (c < 512) tmp[c++] = j; } qsort(tmp, c, 4, cmpInt); int o = 0; for (int k = 0; k < c; k++) if (!k || tmp[k] != tmp[k - 1]) tmp[o++] = tmp[k]; if (rc + o > rcap) { rcap = (rc + o) * 2; rn = realloc(rn, rcap * 4); } memcpy(rn + rc, tmp, o * 4); rc += o; rs[i + 1] = rc; }
  int (^near)(int, int) = ^(int a, int b) { for (int k = rs[a]; k < rs[a + 1]; k++) if (rn[k] == b) return 1; return 0; };
  __block Pair *pairs = NULL; __block int pc = 0, pcap = 0; V *lo = malloc((nE + nF + S) * 12), *hi = malloc((nE + nF + S) * 12); Grid gf = {0.016f, 1 << 16}, ge = {0.016f, 1 << 16}, gb = {0.03f, 1 << 15}, *gf_ = &gf, *ge_ = &ge, *gb_ = &gb;
  int guard = getenv("nedo_guard") ? atoi(getenv("nedo_guard")) : 1; float *half = malloc((nE + nF) * 4), *halfE = half + nF; V *mid = malloc((nE + nF) * 12), *midE = mid + nF, *ref = malloc(n3 * 4), *move = malloc(n3 * 4); _Atomic float *part = malloc(N * 4); __block long searches = 0;
  void (^detect)(const V *) = ^(const V *y) {
    float rq = guard ? QUERY : cr + 0.0035f, wide = 0, widest = 0; memcpy(ref, y, n3 * 4); searches++;
    for (int f = 0; f < nF; f++) { V a = y[faces[f * 3]], b = y[faces[f * 3 + 1]], c = y[faces[f * 3 + 2]], o = mul(add(add(a, b), c), 1.0f / 3); mid[f] = o; float r = sqrtf(fmaxf(dot(sub(a, o), sub(a, o)), fmaxf(dot(sub(b, o), sub(b, o)), dot(sub(c, o), sub(c, o))))); half[f] = r; if (r > wide) wide = r; } if (wide > 0.05f) { fprintf(stderr, "\ncloth torn: a triangle of %.0f mm\n", wide * 1000); exit(3); } gf_->cell = rq + wide; fill(gf_, nF, mid, mid);
    for (int e = 0; e < nE; e++) { V a = y[edges[e * 2]], b = y[edges[e * 2 + 1]]; midE[e] = mul(add(a, b), 0.5f); float r = len(sub(a, b)) / 2; halfE[e] = r; if (r > widest) widest = r; } ge_->cell = rq + 2 * widest; fill(ge_, nE, midE, midE);
    for (int i = 0; i < CHUNKS; i++) found[i].n = 0; void (^keep)(List *, Pair) = ^(List *l, Pair p) { if (l->n == l->cap) { l->cap = l->cap ? l->cap * 2 : 4096; l->p = realloc(l->p, l->cap * sizeof(Pair)); } l->p[l->n++] = p; };
    parallel(N, (N + CHUNKS / 2 - 1) / (CHUNKS / 2), ^(int from, int to) { List *l = found + from / ((N + CHUNKS / 2 - 1) / (CHUNKS / 2)); float k = 1 / gf_->cell; for (int i = from; i < to; i++) { V p = y[i]; int cx = floorf(p.x * k), cy = floorf(p.y * k), cz = floorf(p.z * k); for (int X = cx - 1; X <= cx + 1; X++) for (int Y = cy - 1; Y <= cy + 1; Y++) for (int Z = cz - 1; Z <= cz + 1; Z++) { uint32_t h = hashOf(X, Y, Z, gf_->size); for (int q = gf_->start[h]; q < gf_->start[h + 1]; q++) { int f = gf_->item[q], *t = faces + f * 3; V c = mid[f], z = sub(p, c); float r = rq + half[f];
      if (dot(z, z) > r * r || (int)floorf(c.x * k) != X || (int)floorf(c.y * k) != Y || (int)floorf(c.z * k) != Z) continue; float w[3]; V o = sub(p, closestOnTriangle(p, y[t[0]], y[t[1]], y[t[2]], w)); if (dot(o, o) >= rq * rq || near(i, t[0]) || near(i, t[1]) || near(i, t[2])) continue; keep(l, (Pair){0, i, t[0], t[1], t[2]}); } } } });
    parallel(nE, (nE + CHUNKS / 2 - 1) / (CHUNKS / 2), ^(int from, int to) { List *l = found + CHUNKS / 2 + from / ((nE + CHUNKS / 2 - 1) / (CHUNKS / 2)); float k = 1 / ge_->cell; for (int e = from; e < to; e++) { int a = edges[e * 2], b = edges[e * 2 + 1]; V p = midE[e]; int cx = floorf(p.x * k), cy = floorf(p.y * k), cz = floorf(p.z * k); for (int X = cx - 1; X <= cx + 1; X++) for (int Y = cy - 1; Y <= cy + 1; Y++) for (int Z = cz - 1; Z <= cz + 1; Z++) { uint32_t h = hashOf(X, Y, Z, ge_->size); for (int q = ge_->start[h]; q < ge_->start[h + 1]; q++) { int f = ge_->item[q]; if (f <= e) continue; V m2 = midE[f], z = sub(p, m2); float r = rq + halfE[e] + halfE[f];
      if (dot(z, z) > r * r || (int)floorf(m2.x * k) != X || (int)floorf(m2.y * k) != Y || (int)floorf(m2.z * k) != Z) continue; int c = edges[f * 2], j = edges[f * 2 + 1]; float s, t; V o = closestOnEdges(y[a], y[b], y[c], y[j], &s, &t); if (dot(o, o) >= rq * rq || near(a, c) || near(a, j) || near(b, c) || near(b, j)) continue; keep(l, (Pair){1, a, b, c, j}); } } } });
    pc = 0; for (int i = 0; i < CHUNKS; i++) { if (pc + found[i].n > pcap) { pcap = (pc + found[i].n) * 2; pairs = realloc(pairs, pcap * sizeof(Pair)); } if (found[i].n) memcpy(pairs + pc, found[i].p, found[i].n * sizeof(Pair)); pc += found[i].n; } };
  // moves the points y towards `aim` as far as the planes between the pairs allow; says whether the pairs have to be searched again
  int (^advance)(V *, const V *) = ^(V *y, const V *aim) {
    for (int i = 0; i < N; i++) { move[i] = sub(aim[i], y[i]); part[i] = 1; }
    parallel(pc, 2048, ^(int from, int to) { for (int k = from; k < to; k++) { Pair p = pairs[k]; Plane q = {{0, 0, 0}, {0, 0, 0}, 0}; int id[4] = {p.a, p.b, p.c, p.d}, na = p.kind ? 2 : 1; V z[4], d[4]; float da = 0, db = 0; for (int j = 0; j < 4; j++) { z[j] = y[id[j]]; d[j] = move[id[j]]; float l = dot(d[j], d[j]); if (j < na) da = fmaxf(da, l); else db = fmaxf(db, l); } if (da + db == 0) continue; V o; float w[3]; if (p.kind) o = closestOnEdges(z[0], z[1], z[2], z[3], w, w + 1); else o = sub(z[0], closestOnTriangle(z[0], z[1], z[2], z[3], w)); if (len(o) > sqrtf(da) + sqrtf(db) + 1e-4f) continue; // too far apart to meet
      separate(o, z, na, z + na, 4 - na, &q); if (q.gap < 2 * APART) { if (p.kind) { V u = sub(z[1], z[0]), v = sub(z[3], z[2]); separate(crossOf(v, u), z, 2, z + 2, 2, &q); separate(madd(o, u, -dot(o, u) / dot(u, u)), z, 2, z + 2, 2, &q); separate(madd(o, v, -dot(o, v) / dot(v, v)), z, 2, z + 2, 2, &q); } else { V n = crossOf(sub(z[2], z[1]), sub(z[3], z[1])); separate(n, z, 1, z + 1, 3, &q); for (int j = 1; j < 4; j++) separate(cross(n, sub(z[j % 3 + 1], z[j])), z, 1, z + 1, 3, &q); } }
      if (q.gap <= 0) continue; float ta = 0, tb_ = 0; for (int j = 0; j < 4; j++) { float t = dot(q.n, d[j]); if (j < na) ta = fmaxf(ta, -t); else tb_ = fmaxf(tb_, t); } float r = 0.5f; if (q.gap >= 2 * APART) { if (ta + tb_ > 0) r = tb_ / (ta + tb_); float l = fmaxf(0.05f, APART / q.gap); r = r < l ? l : r > 1 - l ? 1 - l : r; } V at = madd(q.at, q.n, r * q.gap), n = mul(q.n, -1);
      for (int j = 0; j < 4; j++) { float t = allowed(z[j], d[j], j < na ? q.n : n, at, KEEP); if (t < 1) atMost(part + id[j], t); } } });
    int again = 0; for (int i = 0; i < N; i++) { V d = mul(move[i], part[i]), o = sub(y[i], ref[i]); V z = add(o, d); float t = 1, A = dot(d, d); if (dot(z, z) > REACH * REACH && A > 0) { float B = 2 * dot(o, d), C = dot(o, o) - REACH * REACH, D = sqrtf(fmaxf(B * B - 4 * A * C, 0)); t = B >= 0 ? -2 * C / fmaxf(B + D, 1e-30f) : (D - B) / (2 * A); t = t < 0 ? 0 : t > 1 ? 1 : t; again = 1; } y[i] = madd(y[i], d, t); } return again; };
  // the top edge and the straps are held where they lie on the skin, by stiff springs: under a lowered arm there is not always room for them
  int heldN, *held = get("held", &heldN), *hc = get("heldCorner", NULL); float *hp = get("heldPlace", NULL); char *fixed = calloc(N, 1); for (int i = 0; i < heldN; i++) fixed[held[i]] = 1; void (^hold)(const V *, V *) = ^(const V *b, V *out_) { for (int i = 0; i < heldN; i++) { V p = b[hc[i * 3]], q = b[hc[i * 3 + 1]], r = b[hc[i * 3 + 2]], X = sub(q, p), Z = cross(X, sub(r, p)), Y; float *w = hp + i * 6; X = mul(X, 1 / len(X)); Z = mul(Z, 1 / len(Z)); Y = cross(Z, X); out_[held[i]] = add(add(add(mul(p, w[0]), mul(q, w[1])), mul(r, w[2])), add(add(mul(X, w[3]), mul(Y, w[4])), mul(Z, w[5]))); } };
  V *pin = malloc(heldN * 12); // where the held points have to be
  float hk = getenv("nedo_hold") ? atof(getenv("nedo_hold")) : 1000;
  __block int sprung = 1;
  // an arm does not push the first 8 cm below the top edge: the armpit lies above it, so there the arm only presses the cloth on the chest
  char *top = calloc(N, 1); for (int i = 0; i < N; i++) for (int k = 0; k < heldN && !top[i]; k++) { V o = sub(rest[i], rest[held[k]]); if (dot(o, o) < 0.0064f) top[i] = 1; }
  void (^gradient)(const V *) = ^(const V *y) {
    parallel(nF, 1024, ^(int from, int to) { for (int f = from; f < to; f++) { int *q = faces + f * 3; V a = sub(y[q[1]], y[q[0]]), b = sub(y[q[2]], y[q[0]]); float *D = dm + f * 4; V f0 = mul(a, D[0]), f1 = add(mul(a, D[1]), mul(b, D[3])), c = cross(f0, f1); float det = dot(c, c), J = sqrtf(fmaxf(det, 1e-20f)), k = det < 1e-20f ? (bulk * (1e-10f - 1) - mu) / 2e-10f : (bulk * (J - 1) - mu) / (2 * J);
      V p0 = mul(madd(mul(f0, mu), cross(f1, c), 2 * k), area[f]), p1 = mul(madd(mul(f1, mu), cross(c, f0), 2 * k), area[f]), g1 = add(mul(p0, D[0]), mul(p1, D[1])), g2 = mul(p1, D[3]); ef[f * 3] = mul(add(g1, g2), -1); ef[f * 3 + 1] = g1; ef[f * 3 + 2] = g2; } });
    parallel(nH, 1024, ^(int from, int to) { for (int h = from; h < to; h++) { int *q = hinge + h * 4; V *o = ef + F3 + h * 4; o[0] = o[1] = o[2] = o[3] = v3(0, 0, 0); V a = sub(y[q[2]], y[q[0]]), b = sub(y[q[3]], y[q[0]]), c = sub(y[q[3]], y[q[1]]), e = sub(y[q[2]], y[q[1]]), n1 = cross(a, b), n2 = cross(c, e), t = sub(y[q[3]], y[q[2]]); float al = len(n1), bl = len(n2), el = len(t); if (al < 1e-6f || bl < 1e-6f || el < 1e-6f) continue;
      n1 = mul(n1, 1 / al); n2 = mul(n2, 1 / bl); t = mul(t, 1 / el); V cr_ = cross(n1, n2); float co = dot(n1, n2), si_ = dot(t, cr_), an = atan2f(si_, co), sc = hw[h] * an / (co * co + si_ * si_), dc = -si_ * sc, ds = co * sc;
      V g1 = madd(mul(n2, dc), cross(n2, t), ds), g2 = madd(mul(n1, dc), cross(t, n1), ds), gt = mul(cr_, ds); g1 = mul(madd(g1, n1, -dot(n1, g1)), 1 / al); g2 = mul(madd(g2, n2, -dot(n2, g2)), 1 / bl); gt = mul(madd(gt, t, -dot(t, gt)), 1 / el); V ga = cross(b, g1), gb_2 = cross(g1, a), gc = cross(e, g2), gd = cross(g2, c);
      o[0] = mul(add(ga, gb_2), -1); o[1] = mul(add(gc, gd), -1); o[2] = sub(add(ga, gd), gt); o[3] = add(add(gb_2, gc), gt); } });
    parallel(N, 1024, ^(int from, int to) { for (int i = from; i < to; i++) { V s = mul(sub(y[i], inert[i]), m[i] / (dt * dt)); s.y += G * m[i]; for (int k = is[i]; k < is[i + 1]; k++) s = add(s, ef[iw[k]]); if (has[i] && !fixed[i]) { float load = contactLoad(dot(sub(y[i], cp[i]), cn[i]), br, bk); if (load > 0) { s = madd(s, cn[i], -load); s = add(s, slip(sub(sub(y[i], x[i]), cd[i]), cn[i], fr * load, eps)); } } g[i] = s; } });
    static struct { int k; float w[4]; V f; } *push; static int room; if (room < pc) { room = pc * 2; push = realloc(push, room * sizeof(*push)); } int size = pc / CHUNKS + 1; int counts[CHUNKS] = {0}, *count = counts;
    parallel(pc, size, ^(int from, int to) { int c = 0; for (int k = from; k < to; k++) { Pair p = pairs[k]; int id[4] = {p.a, p.b, p.c, p.d}; float w[4]; V o; if (p.kind) { float s, t; o = closestOnEdges(y[p.a], y[p.b], y[p.c], y[p.d], &s, &t); w[0] = 1 - s; w[1] = s; w[2] = t - 1; w[3] = -t; } else { float q[3]; o = sub(y[p.a], closestOnTriangle(y[p.a], y[p.b], y[p.c], y[p.d], q)); w[0] = 1; w[1] = -q[0]; w[2] = -q[1]; w[3] = -q[2]; }
      float l = len(o); if (l >= cr || l <= 0) continue; V n = mul(o, 1 / l), rel = {0, 0, 0}; float load = contactLoad(l, cr, ck); for (int j = 0; j < 4; j++) rel = madd(rel, sub(y[id[j]], x[id[j]]), w[j]); push[from + c].k = k; memcpy(push[from + c].w, w, 16); push[from + c].f = madd(slip(rel, n, cfr * load, eps), n, -load); c++; } count[from / size] = c; });
    for (int i = 0; i < CHUNKS; i++) for (int e = i * size; e < i * size + counts[i]; e++) { Pair p = pairs[push[e].k]; int id[4] = {p.a, p.b, p.c, p.d}; for (int j = 0; j < 4; j++) g[id[j]] = madd(g[id[j]], push[e].f, push[e].w[j]); }
    if (sprung) for (int i = 0; i < heldN; i++) g[held[i]] = madd(g[held[i]], sub(y[held[i]], pin[i]), hk); };
  memcpy(x, rest, n3 * 4); FILE *out = fopen(outPath, getenv("nedo_from") ? "rb" : "wb"); if (!getenv("nedo_from")) fwrite(&N, 4, 1, out); pose(start, body); double began = now(), tn = 0, tg = 0, td = 0, tb = 0, res = 0; __block float deepest = 0; long touch = 0, contacts = 0, cutShort = 0; float worstRes = 0;
  // the whole state is saved every second; nedo_from=3.2 goes on from the last save before that time
  int s0 = 0, each = (int)lroundf(1 / dt); char name[512]; V *state[] = {x, v, pv, lg, lu}; if (getenv("nedo_from")) { s0 = (int)floorf((atof(getenv("nedo_from")) - start) / dt / each) * each; snprintf(name, 512, "%s.%d", outPath, s0); FILE *f = fopen(name, "rb"); if (!f) { perror(name); exit(1); } for (int i = 0; i < 5; i++) fread(state[i], 12, N, f); fread(ls, 4, 3, f); fclose(f); fclose(out); out = fopen(outPath, "r+b"); fseeko(out, 4 + (off_t)(s0 / every) * N * 12, SEEK_SET); pose(start + s0 * dt, body); }
  for (int s = s0; s <= steps; s++) {
    if (s % each == 0) { snprintf(name, 512, "%s.%d", outPath, s); FILE *f = fopen(name, "wb"); for (int i = 0; i < 5; i++) fwrite(state[i], 12, N, f); fwrite(ls, 4, 3, f); fclose(f); }
    if (s % every == 0) fwrite(x, 12, N, out); if (s == steps) break; double t0 = now();
    pose(start + (s + 1) * dt, next); normals(); for (int i = 0; i < S; i++) { lo[i] = hi[i] = next[i]; } fill(gb_, S, lo, hi); // the body at the end of the step, and the closest point of its skin to every vertex
    // trunk and legs come first; an arm only counts where it does not press the cloth against them or lie deep in it, since cloth caught
    // between two skins has nowhere to go
    parallel(N, 256, ^(int a, int b) { for (int i = a; i < b; i++) { V p = x[i]; float k = 1 / gb_->cell, best[2][3]; int id[2][3], cx = floorf(p.x * k), cy = floorf(p.y * k), cz = floorf(p.z * k); for (int j = 0; j < 6; j++) { best[j / 3][j % 3] = 1.6e-3f; id[j / 3][j % 3] = -1; }
      for (int X = cx - 1; X <= cx + 1; X++) for (int Y = cy - 1; Y <= cy + 1; Y++) for (int Z = cz - 1; Z <= cz + 1; Z++) { uint32_t h = hashOf(X, Y, Z, gb_->size); for (int q = gb_->start[h]; q < gb_->start[h + 1]; q++) { int j = gb_->item[q], u = arm[j]; float *bs = best[u]; int *is_ = id[u]; V o = sub(next[j], p); float e = dot(o, o); if (e >= bs[2] || is_[0] == j || is_[1] == j || is_[2] == j) continue; int r = e < bs[0] ? 0 : e < bs[1] ? 1 : 2; for (int z = 2; z > r; z--) { bs[z] = bs[z - 1]; is_[z] = is_[z - 1]; } bs[r] = e; is_[r] = j; } }
      has[i] = 0; gap[i] = 1; for (int u = 0; u < 2; u++) { if (u && (top[i] || (has[i] && gap[i] < 0.020f))) break; float close = 1, g_ = 1; V P = {0, 0, 0}, Q = P, D = P; for (int r = 0; r < 3; r++) if (id[u][r] >= 0) for (int q = bvs[id[u][r]]; q < bvs[id[u][r] + 1]; q++) { int *t = bf + bv[q] * 3; float w[3]; V o = closestOnTriangle(p, next[t[0]], next[t[1]], next[t[2]], w), e = sub(p, o); float l = dot(e, e); if (l >= close) continue; close = l; l = sqrtf(l); V n = add(add(mul(bn[t[0]], w[0]), mul(bn[t[1]], w[1])), mul(bn[t[2]], w[2])); float sg = dot(n, e) >= 0 ? 1 : -1; g_ = sg * l; P = o; Q = l > 1e-7f ? mul(e, sg / l) : mul(n, 1 / len(n)); D = add(add(mul(sub(next[t[0]], body[t[0]]), w[0]), mul(sub(next[t[1]], body[t[1]]), w[1])), mul(sub(next[t[2]], body[t[2]]), w[2])); }
        if (close >= 1 || (u && (g_ < -0.004f || (has[i] && g_ > gap[i])))) continue; has[i] = 1; gap[i] = g_; cp[i] = P; cn[i] = Q; cd[i] = D; }
      // between two thighs, or two folds of skin, that all but touch: no contact, so that the pull of the cloth can draw it out
      if (has[i] && gap[i] < 0.010f) { int held_ = 0; for (int X = cx - 1; X <= cx + 1 && !held_; X++) for (int Y = cy - 1; Y <= cy + 1 && !held_; Y++) for (int Z = cz - 1; Z <= cz + 1 && !held_; Z++) { uint32_t h = hashOf(X, Y, Z, gb_->size); for (int q = gb_->start[h]; q < gb_->start[h + 1]; q++) { int j = gb_->item[q]; V o = sub(next[j], p); if (dot(o, o) > 1.44e-4f) continue; float d = dot(bn[j], cn[i]); if (d < -0.5f * len(bn[j])) { held_ = 1; break; } } } if (held_) { has[i] = 0; gap[i] = 1; } } } }); double t1 = now(); tb += t1 - t0;
    V drift = {0, 0, 0}; for (int i = 0; i < N; i++) { inert[i] = madd(x[i], v[i], dt); float dy = (pv[i].y - v[i].y) * dt, gd = G * dt * dt; dy = dy < 0 ? 0 : dy > gd ? gd : dy; x1[i] = inert[i]; x1[i].y -= dy; drift = add(drift, mul(sub(x1[i], x[i]), 1.0f / N)); if (gap[i] < 0 && !fixed[i]) { touch++; if (gap[i] < deepest) deepest = gap[i]; } } hold(next, x1); for (int i = 0; i < heldN; i++) pin[i] = x1[held[i]];
    if (guard && !getenv("nedo_probe")) { memcpy(up, x1, n3 * 4); for (int i = 0; i < N; i++) x1[i] = add(x[i], drift); detect(x1); for (int k = 0; k < 8 && advance(x1, up); k++) detect(x1); } else detect(x1); // the dress as a whole goes along first, then every point as far as it may double t2 = now(); td += t2 - t1; contacts += pc;
    if (getenv("nedo_probe")) { // the first forces and updates of a bent and stretched dress, for check.mjs
      FILE *f = fopen(getenv("nedo_probe"), "wb"); memset(has, 0, N * 4); pc = 0; sprung = 0; for (int i = 0; i < N; i++) x1[i] = add(x[i], v3(0.002f * sinf(i * 1.7f), 0.002f * sinf(i * 2.3f), 0.002f * cosf(i * 3.1f)));
      fwrite(x1, 12, N, f); fwrite(inert, 12, N, f); for (int it = 0; it < 3; it++) { gradient(x1); network(N, g, lg, lu, ls_, gs, gn, up); memcpy(lu, up, n3 * 4); fwrite(g, 12, N, f); fwrite(up, 12, N, f); fwrite(ls, 4, 3, f); for (int i = 0; i < N; i++) x1[i] = add(x1[i], up[i]); } fclose(f); exit(0); }
    for (int it = 0; it < iterations; it++) { double a = now(); gradient(x1); double b = now(); network(N, g, lg, lu, ls_, gs, gn, up); double c = now(); tn += c - b; tg += b - a;
      if (guard) { for (int i = 0; i < N; i++) { lu[i] = x1[i]; up[i] = add(x1[i], up[i]); } int again = advance(x1, up); for (int i = 0; i < N; i++) { V o = sub(x1[i], lu[i]); if (part[i] < 1) cutShort++; lu[i] = o; } if (again) detect(x1); }
      else { for (int i = 0; i < N; i++) { float l = len(up[i]); if (l > REACH) { up[i] = mul(up[i], REACH / l); cutShort++; } x1[i] = add(x1[i], up[i]); lu[i] = up[i]; } } td += now() - c; }
    if (getenv("nedo_watch") && s % 5 == 0) for (char *w = getenv("nedo_watch"); *w; w += strcspn(w, ","), w += *w == ',') { int i = atoi(w); V q = {0, 0, 0}; for (int k = 0; k < heldN; k++) if (held[k] == i) q = sub(x1[i], pin[k]); float near_ = 1; for (int j = 0; j < S; j++) { V o = sub(next[j], x1[i]); float d = dot(o, o); if (d < near_) near_ = d; } fprintf(stderr, "\n%.3f %d/%d at %.0f %.0f %.0f, off its hold %.1f, has %d gap %.1f normal %.2f %.2f %.2f, skin %.1f, free %.2f, force %.4f", start + s * dt, i / 160, i % 160, x1[i].x * 1000, x1[i].y * 1000, x1[i].z * 1000, len(q) * 1000, has[i], gap[i] * 1000, cn[i].x, cn[i].y, cn[i].z, sqrtf(near_) * 1000, (float)part[i], len(g[i])); }
    float fast = 0; for (int i = 0; i < N; i++) { V o = mul(sub(x1[i], x[i]), 1 / dt); float l = dot(o, o); if (!(l < 1e4f)) { fprintf(stderr, "\ncloth broke at step %d (%.2f s), point %d, gap %.4f, pinned %d\n", s, start + s * dt, i, gap[i], fixed[i]); fflush(out); exit(2); } if (l > fast) fast = l; }
    if (s % 30 == 0) { gradient(x1); double q = 0, w = 0; for (int i = 0; i < N; i++) { q += dot(g[i], g[i]); w += m[i] * m[i] * G * G; } float e = sqrt(q / w); res += e; if (e > worstRes) worstRes = e; if (!isfinite(e)) { fprintf(stderr, "cloth broke at step %d\n", s); exit(2); } fprintf(stderr, "\rcloth %.2f s, %.0f ms a step (body %.1f, find %.1f, forces %.1f, network %.1f), left %.2f of its weight, %d pairs, %ld updates cut, %.1f searches a step, fastest %.1f m/s, deepest %.1f mm   ", start + s * dt, 1000 * (now() - began) / (s + 1), 1000 * tb / (s + 1), 1000 * td / (s + 1), 1000 * tg / (s + 1), 1000 * tn / (s + 1), e, pc, cutShort, (double)searches / (s - s0 + 1), sqrtf(fast), deepest * 1000); }
    memcpy(pv, v, n3 * 4); for (int i = 0; i < N; i++) { v[i] = mul(sub(x1[i], x[i]), 1 / dt); x[i] = x1[i]; } memcpy(body, next, s3 * 4);
  }
  fclose(out); printf("{\"vertices\":%d,\"triangles\":%d,\"steps\":%d,\"seconds\":%.1f,\"meanResidual\":%.3f,\"worstResidual\":%.3f,\"meanPairs\":%.0f,\"verticesInsideSkin\":%.5f,\"deepestMm\":%.2f}\n", N, nF, steps, now() - began, res / (steps / 30 + 1), worstRes, (double)contacts / steps, (double)touch / steps / N, -deepest * 1000);
}

/** How often an edge of the cloth passes through a triangle of it, frame by frame: 0 in a real dress. */
static void crossings(const char *path) {
  int F3, E2, *faces = get("clothFaces", &F3), nF = F3 / 3, *edges = get("clothEdges", &E2), nE = E2 / 2, N; FILE *f = fopen(path, "rb"); fread(&N, 4, 1, f); V *y = malloc(N * 12), *lo = malloc(nF * 12), *hi = malloc(nF * 12); Grid g = {0.016f, 1 << 16}, *g_ = &g; float start = param("start"), fps = param("fps"); int every = getenv("every") ? atoi(getenv("every")) : 6;
  for (int k = 0; fread(y, 12, N, f) == (size_t)N; k++) { if (k % every) continue; for (int i = 0; i < nF; i++) { V a = y[faces[i * 3]], b = y[faces[i * 3 + 1]], c = y[faces[i * 3 + 2]]; lo[i] = v3(fminf(a.x, fminf(b.x, c.x)), fminf(a.y, fminf(b.y, c.y)), fminf(a.z, fminf(b.z, c.z))); hi[i] = v3(fmaxf(a.x, fmaxf(b.x, c.x)), fmaxf(a.y, fmaxf(b.y, c.y)), fmaxf(a.z, fmaxf(b.z, c.z))); } fill(g_, nF, lo, hi);
    _Atomic int count = 0, *n = &count; parallel(nE, 1024, ^(int from, int to) { int own = 0; for (int e = from; e < to; e++) { int a = edges[e * 2], b = edges[e * 2 + 1], seen[256], sn = 0; V p = y[a], d = sub(y[b], p); float q = 1 / g_->cell; for (int X = floorf(fminf(p.x, y[b].x) * q); X <= floorf(fmaxf(p.x, y[b].x) * q); X++) for (int Y = floorf(fminf(p.y, y[b].y) * q); Y <= floorf(fmaxf(p.y, y[b].y) * q); Y++) for (int Z = floorf(fminf(p.z, y[b].z) * q); Z <= floorf(fmaxf(p.z, y[b].z) * q); Z++) { uint32_t h = hashOf(X, Y, Z, g_->size); for (int j = g_->start[h]; j < g_->start[h + 1]; j++) { int t = g_->item[j], *v = faces + t * 3; if (v[0] == a || v[1] == a || v[2] == a || v[0] == b || v[1] == b || v[2] == b) continue;
      V u = sub(y[v[1]], y[v[0]]), w = sub(y[v[2]], y[v[0]]), hh = cross(d, w); float det = dot(u, hh); if (fabsf(det) < 1e-14f) continue; V o = sub(p, y[v[0]]); float r = dot(o, hh) / det; if (r < 0 || r > 1) continue; V c = cross(o, u); float s = dot(d, c) / det, l = dot(w, c) / det; if (s < 0 || r + s > 1 || l < 0 || l > 1) continue; int again = 0; for (int z = 0; z < sn; z++) again |= seen[z] == t; if (again) continue; if (sn < 256) seen[sn++] = t; own++; if (getenv("where") && k == atoi(getenv("where"))) printf("%d %d | %d %d %d\n", a, b, v[0], v[1], v[2]); } } } *n += own; });
    printf("%.1f:%d ", start + k / fps, (int)count); } printf("\n"); fclose(f);
}

// ---------------------------------------------------------------------------- hair: NeDO elastic-rod incremental potential (Phase 8 parity with src/nedo/rods.js)
#define HBAND 9
static void hairCarryFrames(int count, int n, const double *P, double *F, const double *restF, const double *R) {
  int S = n - 1;
  for (int s = 0; s < count; s++) {
    double tx = 0, ty = 0, tz = 0, ux = 0, uy = 0, uz = 0;
    for (int i = 0; i < S; i++) {
      int o = (s * n + i) * 3, f = (s * S + i) * 9;
      double x = P[o + 3] - P[o], y = P[o + 4] - P[o + 1], z = P[o + 5] - P[o + 2];
      double l2 = x * x + y * y + z * z, invL = l2 > 0 ? 1.0 / sqrt(l2) : 1.0;
      x *= invL; y *= invL; z *= invL;
      if (i == 0) {
        double a = restF[f + 3], b = restF[f + 4], c = restF[f + 5];
        ux = R[0] * a + R[1] * b + R[2] * c;
        uy = R[3] * a + R[4] * b + R[5] * c;
        uz = R[6] * a + R[7] * b + R[8] * c;
      } else {
        double c = ux * x + uy * y + uz * z, k = c / fmax(0.05, 1.0 + tx * x + ty * y + tz * z);
        ux -= k * (tx + x); uy -= k * (ty + y); uz -= k * (tz + z);
      }
      double c = ux * x + uy * y + uz * z; ux -= c * x; uy -= c * y; uz -= c * z;
      double ul2 = ux * ux + uy * uy + uz * uz, q = ul2 > 0 ? 1.0 / sqrt(ul2) : 1.0;
      ux *= q; uy *= q; uz *= q;
      F[f] = x; F[f + 1] = y; F[f + 2] = z;
      F[f + 3] = ux; F[f + 4] = uy; F[f + 5] = uz;
      F[f + 6] = y * uz - z * uy; F[f + 7] = z * ux - x * uz; F[f + 8] = x * uy - y * ux;
      tx = x; ty = y; tz = z;
    }
  }
}

static void hairBandSolve(double *A, double *b, int M) {
  for (int r = 0; r < M; r++) {
    int p = r * HBAND, from = r > 8 ? r - 8 : 0;
    for (int c = from; c <= r; c++) {
      double t = A[p + r - c]; int q = c * HBAND, k0 = from > (c - 8) ? from : (c - 8);
      for (int k = k0; k < c; k++) t -= A[p + r - k] * A[q + c - k];
      A[p + r - c] = (c == r) ? sqrt(fmax(t, 1e-9)) : (t / A[q]);
    }
    double t = b[r]; for (int k = from; k < r; k++) t -= A[p + r - k] * b[k]; b[r] = t / A[p];
  }
  for (int r = M - 1; r >= 0; r--) {
    double t = b[r]; int k1 = (M - 1) < (r + 8) ? (M - 1) : (r + 8);
    for (int k = r + 1; k <= k1; k++) t -= A[k * HBAND + k - r] * b[k];
    b[r] = t / A[r * HBAND];
  }
}

static void hairStepAndGrad(
  int count, int n, double dt, const double *H,
  double pBend, double pStretch, double pAir, double pRub, double pFric, double pGrav,
  double pContact, double pGrip, double pSlip, double pAero, double pAeroTan, double maxTotStrain,
  const double *rest, const double *restF, const double *natural, const double *hArr, const double *stiff,
  const double *clear, const double *held, const double *crowd, const double *shield,
  const double *drift, const double *airVel, const double *pull,
  double *plane, double *head, double *F, double *x, double *v, double *gradOut
) {
  hairCarryFrames(count, n, x, F, restF, head);
  int Sg = n - 1, M = (n - 2) * 3;
  double invDt = 1.0 / dt, invDt2 = invDt * invDt;
  if (gradOut) memset(gradOut, 0, (size_t)(count * n * 3) * sizeof(double));

  for (int s = 0; s < count; s++) {
    int base = s * n * 3;
    double h = hArr[s], cb = (pBend * stiff[s]) / (h * h), kb = cb / h, ks = pStretch / h;
    double Dl[6], Q[9];
    double *A = calloc((size_t)(M * HBAND), sizeof(double)), *b = calloc((size_t)M, sizeof(double));
    for (int i = 0; i < 2; i++) {
      int o = base + i * 3;
      double a0 = rest[o], a1 = rest[o + 1], a2 = rest[o + 2];
      for (int k = 0; k < 3; k++) Dl[i * 3 + k] = H[k * 4] * a0 + H[k * 4 + 1] * a1 + H[k * 4 + 2] * a2 + H[k * 4 + 3] - x[o + k];
    }

    #define HADD(ii, jj, kk, a00, a01, a02, a10, a11, a12, a20, a21, a22) do { \
      int _i = (ii), _j = (jj); \
      if (_i >= 2) { \
        int _r = (_i - 2) * 3; double _k = (kk); \
        if (_j < 2) { int _c = _j * 3; \
          b[_r]     -= _k * ((a00) * Dl[_c] + (a01) * Dl[_c + 1] + (a02) * Dl[_c + 2]); \
          b[_r + 1] -= _k * ((a10) * Dl[_c] + (a11) * Dl[_c + 1] + (a12) * Dl[_c + 2]); \
          b[_r + 2] -= _k * ((a20) * Dl[_c] + (a21) * Dl[_c + 1] + (a22) * Dl[_c + 2]); \
        } else { int _off = (_i - _j) * 3, _p = _r * HBAND; \
          A[_p + _off] += _k * (a00); A[_p + HBAND + _off + 1] += _k * (a10); A[_p + HBAND + _off] += _k * (a11); \
          A[_p + 2 * HBAND + _off + 2] += _k * (a20); A[_p + 2 * HBAND + _off + 1] += _k * (a21); A[_p + 2 * HBAND + _off] += _k * (a22); \
          if (_off) { A[_p + _off - 1] += _k * (a01); A[_p + _off - 2] += _k * (a02); A[_p + HBAND + _off - 1] += _k * (a12); } \
        } \
      } \
    } while (0)

    for (int i = 2; i < n; i++) {
      int q = s * n + i, o = q * 3, r = (i - 2) * 3, f = (s * Sg + i - 1) * 9;
      double mass = (i == n - 1) ? 0.5 * h : h, w = mass * invDt2, rub = pRub * crowd[q];
      double ca = (mass * (pAir + rub)) * invDt, cl = (mass * (0.5 * pAir + rub)) * invDt - ca;
      double tx = F[f], ty = F[f + 1], tz = F[f + 2];
      double rx = -drift[o] * dt, ry = -drift[o + 1] * dt, rz = -drift[o + 2] * dt;
      double tdu = tx * rx + ty * ry + tz * rz;
      double gx = w * (-dt * v[o]) - mass * pull[o] + ca * rx + cl * tdu * tx;
      double gy = w * (-dt * v[o + 1]) - mass * pull[o + 1] + ca * ry + cl * tdu * ty + mass * pGrav;
      double gz = w * (-dt * v[o + 2]) - mass * pull[o + 2] + ca * rz + cl * tdu * tz;
      double k0 = w + ca;
      double h00 = k0 + cl * tx * tx, h01 = cl * tx * ty, h02 = cl * tx * tz;
      double h11 = k0 + cl * ty * ty, h12 = cl * ty * tz, h22 = k0 + cl * tz * tz;

      if (pAero > 0.0) {
        double sh = shield ? shield[q] : 1.0, qp = mass * pAero * sh * invDt2, ql = qp * pAeroTan;
        const double *aSrc = airVel ? airVel : drift;
        double arx = -aSrc[o] * dt, ary = -aSrc[o + 1] * dt, arz = -aSrc[o + 2] * dt;
        double atdu = tx * arx + ty * ary + tz * arz;
        double px = arx - atdu * tx, py = ary - atdu * ty, pz = arz - atdu * tz;
        double lPerp = sqrt(px * px + py * py + pz * pz), absPar = fabs(atdu);
        gx += qp * lPerp * px + ql * absPar * atdu * tx;
        gy += qp * lPerp * py + ql * absPar * atdu * ty;
        gz += qp * lPerp * pz + ql * absPar * atdu * tz;
        double invL = lPerp > 1e-15 ? 1.0 / lPerp : 0.0, cIso = qp * lPerp, cTan = 2.0 * ql * absPar - cIso;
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
        double l = sqrt(ex * ex + ey * ey + ez * ez), kg = mass * held[q] * fmin(pGrip, pSlip / fmax(l, 1e-6));
        gx -= kg * ex; gy -= kg * ey; gz -= kg * ez;
        h00 += kg; h11 += kg; h22 += kg;
      }

      int c = q * 8;
      if (plane[c + 7]) {
        double nx = plane[c], ny = plane[c + 1], nz = plane[c + 2];
        double sx = plane[c + 4] * dt, sy = plane[c + 5] * dt, sz = plane[c + 6] * dt;
        double gap = nx * x[o] + ny * x[o + 1] + nz * x[o + 2] - plane[c + 3];
        double sn = nx * sx + ny * sy + nz * sz, vn = (nx * v[o] + ny * v[o + 1] + nz * v[o + 2]) * dt;
        if (gap + fmin(0.0, vn - sn) < clear[q]) {
          double kc = mass * pContact, deep = fmin(clear[q] - gap, 0.6 * dt) + sn;
          double ex = v[o] * dt - sx, ey = v[o + 1] * dt - sy, ez = v[o + 2] * dt - sz;
          double en = ex * nx + ey * ny + ez * nz;
          double slide = sqrt((ex - en * nx) * (ex - en * nx) + (ey - en * ny) * (ey - en * ny) + (ez - en * nz) * (ez - en * nz));
          double kf = (pFric * kc * fmax(0.0, fmin(deep, 0.004))) / fmax(slide, 2e-4), kn = kc - kf;
          double wx = -sx + sn * nx, wy = -sy + sn * ny, wz = -sz + sn * nz;
          gx += -kc * deep * nx + kf * wx; gy += -kc * deep * ny + kf * wy; gz += -kc * deep * nz + kf * wz;
          h00 += kf + kn * nx * nx; h11 += kf + kn * ny * ny; h22 += kf + kn * nz * nz;
          h01 += kn * nx * ny; h02 += kn * nx * nz; h12 += kn * ny * nz;
        }
      }
      if (gradOut) { gradOut[o] += gx; gradOut[o + 1] += gy; gradOut[o + 2] += gz; }
      b[r] -= gx; b[r + 1] -= gy; b[r + 2] -= gz;
      HADD(i, i, 1.0, h00, h01, h02, h01, h11, h12, h02, h12, h22);
    }

    // If gradOut is requested (matching RodStep.gradient(G) with placeHeld()), evaluate stretch & bend gradients at d_held = Dl, d_free = 0!
    for (int j = 1; j < Sg; j++) {
      int o = base + j * 3;
      double ex = x[o + 3] - x[o], ey = x[o + 4] - x[o + 1], ez = x[o + 5] - x[o + 2];
      double l = fmax(1e-9, sqrt(ex * ex + ey * ey + ez * ez)), tx = ex / l, ty = ey / l, tz = ez / l;
      double T = ks * (l - h), gg = fmax(0.0, T / l), aa = ks - gg;
      double xx = gg + aa * tx * tx, yy = gg + aa * ty * ty, zz = gg + aa * tz * tz, xy = aa * tx * ty, xz = aa * tx * tz, yz = aa * ty * tz;
      if (j + 1 >= 2) { int r1 = (j - 1) * 3; b[r1] -= T * tx; b[r1 + 1] -= T * ty; b[r1 + 2] -= T * tz; }
      if (j >= 2)     { int r0 = (j - 2) * 3; b[r0] += T * tx; b[r0 + 1] += T * ty; b[r0 + 2] += T * tz; }
      HADD(j, j, 1.0, xx, xy, xz, xy, yy, yz, xz, yz, zz);
      HADD(j + 1, j + 1, 1.0, xx, xy, xz, xy, yy, yz, xz, yz, zz);
      HADD(j + 1, j, -1.0, xx, xy, xz, xy, yy, yz, xz, yz, zz);

      if (gradOut) {
        double p0x = x[o] + (j < 2 ? Dl[j * 3] : 0), p0y = x[o + 1] + (j < 2 ? Dl[j * 3 + 1] : 0), p0z = x[o + 2] + (j < 2 ? Dl[j * 3 + 2] : 0);
        double p1x = x[o + 3] + (j + 1 < 2 ? Dl[(j + 1) * 3] : 0), p1y = x[o + 4] + (j + 1 < 2 ? Dl[(j + 1) * 3 + 1] : 0), p1z = x[o + 5] + (j + 1 < 2 ? Dl[(j + 1) * 3 + 2] : 0);
        double gdx = p1x - p0x, gdy = p1y - p0y, gdz = p1z - p0z, gl = fmax(1e-12, sqrt(gdx * gdx + gdy * gdy + gdz * gdz));
        double gT = ks * (gl - h) / gl;
        gradOut[o] -= gT * gdx; gradOut[o + 1] -= gT * gdy; gradOut[o + 2] -= gT * gdz;
        gradOut[o + 3] += gT * gdx; gradOut[o + 4] += gT * gdy; gradOut[o + 5] += gT * gdz;
      }
    }

    for (int k = 1; k < Sg; k++) {
      int o = base + k * 3, f = (s * Sg + k - 1) * 9;
      double d0 = natural[o], d1 = natural[o + 1], d2 = natural[o + 2];
      double ax = F[f], ay = F[f + 1], az = F[f + 2];
      double bx = d0 * ax + d1 * F[f + 3] + d2 * F[f + 6], by = d0 * ay + d1 * F[f + 4] + d2 * F[f + 7], bz = d0 * az + d1 * F[f + 5] + d2 * F[f + 8];
      double cx = ay * bz - az * by, cy = az * bx - ax * bz, cz = ax * by - ay * bx;
      double cc = ax * bx + ay * by + az * bz, kk = 1.0 / fmax(0.05, 1.0 + cc);
      Q[0] = cc + kk * cx * cx; Q[1] = kk * cx * cy - cz; Q[2] = kk * cx * cz + cy;
      Q[3] = kk * cx * cy + cz; Q[4] = cc + kk * cy * cy; Q[5] = kk * cy * cz - cx;
      Q[6] = kk * cx * cz - cy; Q[7] = kk * cy * cz + cx; Q[8] = cc + kk * cz * cz;

      double e0x = x[o] - x[o - 3], e0y = x[o + 1] - x[o - 2], e0z = x[o + 2] - x[o - 1];
      double rx = kb * ((x[o + 3] - x[o]) - (Q[0] * e0x + Q[1] * e0y + Q[2] * e0z));
      double ry = kb * ((x[o + 4] - x[o + 1]) - (Q[3] * e0x + Q[4] * e0y + Q[5] * e0z));
      double rz = kb * ((x[o + 5] - x[o + 2]) - (Q[6] * e0x + Q[7] * e0y + Q[8] * e0z));
      double qx = Q[0] * rx + Q[3] * ry + Q[6] * rz, qy = Q[1] * rx + Q[4] * ry + Q[7] * rz, qz = Q[2] * rx + Q[5] * ry + Q[8] * rz;

      if (k + 1 >= 2) { int r2 = (k - 1) * 3; b[r2] -= rx; b[r2 + 1] -= ry; b[r2 + 2] -= rz; }
      if (k >= 2)     { int r1 = (k - 2) * 3; b[r1] += rx + qx; b[r1 + 1] += ry + qy; b[r1 + 2] += rz + qz; }
      if (k - 1 >= 2) { int r0 = (k - 3) * 3; b[r0] -= qx; b[r0 + 1] -= qy; b[r0 + 2] -= qz; }

      HADD(k - 1, k - 1, kb, 1, 0, 0, 0, 1, 0, 0, 0, 1);
      HADD(k + 1, k + 1, kb, 1, 0, 0, 0, 1, 0, 0, 0, 1);
      HADD(k, k, kb, 2 + 2 * Q[0], Q[1] + Q[3], Q[2] + Q[6], Q[1] + Q[3], 2 + 2 * Q[4], Q[5] + Q[7], Q[2] + Q[6], Q[5] + Q[7], 2 + 2 * Q[8]);
      HADD(k, k - 1, -kb, 1 + Q[0], Q[1], Q[2], Q[3], 1 + Q[4], Q[5], Q[6], Q[7], 1 + Q[8]);
      HADD(k + 1, k, -kb, 1 + Q[0], Q[1], Q[2], Q[3], 1 + Q[4], Q[5], Q[6], Q[7], 1 + Q[8]);
      HADD(k + 1, k - 1, kb, Q[0], Q[1], Q[2], Q[3], Q[4], Q[5], Q[6], Q[7], Q[8]);

      if (gradOut) {
        double pMx = x[o - 3] + (k - 1 < 2 ? Dl[(k - 1) * 3] : 0), pMy = x[o - 2] + (k - 1 < 2 ? Dl[(k - 1) * 3 + 1] : 0), pMz = x[o - 1] + (k - 1 < 2 ? Dl[(k - 1) * 3 + 2] : 0);
        double p0x = x[o] + (k < 2 ? Dl[k * 3] : 0), p0y = x[o + 1] + (k < 2 ? Dl[k * 3 + 1] : 0), p0z = x[o + 2] + (k < 2 ? Dl[k * 3 + 2] : 0);
        double p1x = x[o + 3], p1y = x[o + 4], p1z = x[o + 5];
        double gex = p0x - pMx, gey = p0y - pMy, gez = p0z - pMz;
        double grx = kb * ((p1x - p0x) - (Q[0] * gex + Q[1] * gey + Q[2] * gez));
        double gry = kb * ((p1y - p0y) - (Q[3] * gex + Q[4] * gey + Q[5] * gez));
        double grz = kb * ((p1z - p0z) - (Q[6] * gex + Q[7] * gey + Q[8] * gez));
        double gqx = Q[0] * grx + Q[3] * gry + Q[6] * grz, gqy = Q[1] * grx + Q[4] * gry + Q[7] * grz, gqz = Q[2] * grx + Q[5] * gry + Q[8] * grz;
        gradOut[o + 3] += grx; gradOut[o + 4] += gry; gradOut[o + 5] += grz;
        gradOut[o] -= grx + gqx; gradOut[o + 1] -= gry + gqy; gradOut[o + 2] -= grz + gqz;
        gradOut[o - 3] += gqx; gradOut[o - 2] += gqy; gradOut[o - 1] += gqz;
      }
    }
    #undef HADD

    hairBandSolve(A, b, M);
    for (int i = 0; i < 6; i++) { x[base + i] += Dl[i]; v[base + i] = Dl[i] * invDt; }
    for (int r = 0; r < M; r++) { x[base + 6 + r] += b[r]; v[base + 6 + r] = b[r] * invDt; }

    for (int i = 2; i < n; i++) {
      int o = base + i * 3;
      double ex = x[o] - x[o - 3], ey = x[o + 1] - x[o - 2], ez = x[o + 2] - x[o - 1];
      double l = sqrt(ex * ex + ey * ey + ez * ez);
      if (l > 1.004 * h) {
        double k = (1.004 * h) / l - 1.0;
        for (int j = i; j < n; j++) {
          int q = base + j * 3;
          x[q] += k * ex; x[q + 1] += k * ey; x[q + 2] += k * ez;
          v[q] += k * ex * invDt; v[q + 1] += k * ey * invDt; v[q + 2] += k * ez * invDt;
        }
      }
      int c = (s * n + i) * 8;
      if (plane[c + 7]) {
        double nx = plane[c], ny = plane[c + 1], nz = plane[c + 2];
        double gap = nx * x[o] + ny * x[o + 1] + nz * x[o + 2] - plane[c + 3] - dt * (nx * plane[c + 4] + ny * plane[c + 5] + nz * plane[c + 6]);
        double least = fmin(clear[s * n + i], 0.0) - 0.0005;
        if (gap < least) {
          double e = fmin(least - gap, fmin(1.5 * dt, 0.5 * h));
          for (int q = o; q < base + n * 3; q += 3) { x[q] += e * nx; x[q + 1] += e * ny; x[q + 2] += e * nz; }
          double vn = nx * (v[o] - plane[c + 4]) + ny * (v[o + 1] - plane[c + 5]) + nz * (v[o + 2] - plane[c + 6]);
          if (vn < 0.0) { v[o] -= vn * nx; v[o + 1] -= vn * ny; v[o + 2] -= vn * nz; }
        }
      }
    }

    if (maxTotStrain > 0.0 && n > 2) {
      double tot = 0.0, restTot = h * (double)(n - 2);
      for (int i = 2; i < n; i++) { int o = base + i * 3; tot += sqrt((x[o] - x[o - 3]) * (x[o] - x[o - 3]) + (x[o + 1] - x[o - 2]) * (x[o + 1] - x[o - 2]) + (x[o + 2] - x[o - 1]) * (x[o + 2] - x[o - 1])); }
      double hiTot = restTot * (1.0 + maxTotStrain), loTot = restTot * fmax(0.2, 1.0 - maxTotStrain);
      if ((tot > hiTot || tot < loTot) && tot > 1e-12) {
        double sc = (tot > hiTot ? hiTot : loTot) / tot;
        for (int i = 2; i < n; i++) {
          int o = base + i * 3;
          double ex = (x[o] - x[o - 3]) * (sc - 1.0), ey = (x[o + 1] - x[o - 2]) * (sc - 1.0), ez = (x[o + 2] - x[o - 1]) * (sc - 1.0);
          for (int j = i; j < n; j++) { int q = base + j * 3; x[q] += ex; x[q + 1] += ey; x[q + 2] += ez; v[q] += ex * invDt; v[q + 1] += ey * invDt; v[q + 2] += ez * invDt; }
        }
      }
    }
    free(A); free(b);
  }
  head[0] = H[0]; head[1] = H[1]; head[2] = H[2];
  head[3] = H[4]; head[4] = H[5]; head[5] = H[6];
  head[6] = H[8]; head[7] = H[9]; head[8] = H[10];
  for (int q = 0; q < count * n * 8; q += 8) if (plane[q + 7]) plane[q + 3] += dt * (plane[q] * plane[q + 4] + plane[q + 1] * plane[q + 5] + plane[q + 2] * plane[q + 6]);
}

static void hairBake(const char *tissuePath, const char *clothPath, const char *outPath) {
  int count = (int)param("hairCount"), n = (int)param("hairPoints"), headBone = (int)param("hairHeadBone");
  int Sg = n - 1, N = count * n;
  float *fRest = get("hairRest", NULL), *fRestF = get("hairRestF", NULL), *fNat = get("hairNatural", NULL);
  float *fH = get("hairH", NULL), *fStiff = get("hairStiff", NULL), *fHeld = get("hairHeld", NULL), *fClear = get("hairClear", NULL);
  double *rest = malloc(N * 3 * 8), *restF = malloc(count * Sg * 9 * 8), *nat = malloc(N * 3 * 8);
  double *hArr = malloc(count * 8), *stiff = malloc(count * 8), *held = malloc(N * 8), *clear = malloc(N * 8);
  for (int i = 0; i < N * 3; i++) { rest[i] = fRest[i]; nat[i] = fNat[i]; }
  for (int i = 0; i < count * Sg * 9; i++) restF[i] = fRestF[i];
  for (int i = 0; i < count; i++) { hArr[i] = fH[i]; stiff[i] = fStiff[i]; }
  for (int i = 0; i < N; i++) { held[i] = fHeld[i]; clear[i] = fClear[i]; }

  double pBend = optParam("hairBend", 9.4e-4f), pStretch = optParam("hairStretch", 1e5f), pAir = optParam("hairAir", 1.6f);
  double pRub = optParam("hairRub", 7.0f), pFric = optParam("hairFriction", 0.3f), pGrav = optParam("hairGravity", 9.81f);
  double pContact = optParam("hairContact", 1.2e5f), pGrip = optParam("hairGrip", 2500.0f), pSlip = optParam("hairSlipping", 30.0f);
  double pAero = optParam("hairAero", 0.42f), pAeroTan = optParam("hairAeroTan", 0.08f), maxTotStrain = optParam("hairMaxStrain", 0.008f);
  double wx = optParam("windX", 0.0f), wy = optParam("windY", 0.0f), wz = optParam("windZ", 0.0f);

  float dt = optParam("hairDt", 1.0f / 240.0f), start = param("start"), end = param("end"), fps = param("fps");
  int steps = (int)lroundf((end - start) / dt), every = (int)lroundf(1.0f / (fps * dt));
  if (every < 1) every = 1;

  // Optional skin & dress colliders
  int s3 = 0, bf3 = 0, cf3 = 0;
  V *skin = tryGet("skinRest", &s3); int S = s3 / 3;
  int *si = tryGet("skinBone", NULL), *bf = tryGet("bodyFaces", &bf3); int nB = bf3 / 3;
  float *sw = tryGet("skinWeight", NULL);
  int *cell = tryGet("skinCell", NULL); float *cw = tryGet("skinShare", NULL);
  int *cf = tryGet("clothFaces", &cf3); int nCF = cf3 / 3;

  int hasTissue = tissuePath && strcmp(tissuePath, "none") && strcmp(tissuePath, "-");
  int hasCloth = clothPath && strcmp(clothPath, "none") && strcmp(clothPath, "-") && cf;
  int tNodes = 0, tFrames = (int)lroundf((end - start) * fps) + 1;
  V *tOff = NULL, *tDisp = NULL;
  if (hasTissue) {
    FILE *tf = fopen(tissuePath, "rb");
    if (tf) {
      fread(&tNodes, 4, 1, tf);
      tOff = malloc((size_t)tFrames * tNodes * 12);
      fread(tOff, 12, (size_t)tFrames * tNodes, tf);
      fclose(tf);
      tDisp = malloc((size_t)tNodes * 12);
    } else hasTissue = 0;
  }
  int cVerts = 0; V *cFrames = NULL;
  if (hasCloth) {
    FILE *cfFile = fopen(clothPath, "rb");
    if (cfFile) {
      fread(&cVerts, 4, 1, cfFile);
      cFrames = malloc((size_t)tFrames * cVerts * 12);
      fread(cFrames, 12, (size_t)tFrames * cVerts, cfFile);
      fclose(cfFile);
    } else hasCloth = 0;
  }

  float *M = malloc((size_t)bonesN * 48);
  V *skinPrev = S ? malloc((size_t)S * 12) : NULL, *skinNext = S ? malloc((size_t)S * 12) : NULL, *skinNrm = S ? malloc((size_t)S * 12) : NULL;
  V *clothPrev = hasCloth ? malloc((size_t)cVerts * 12) : NULL, *clothNext = hasCloth ? malloc((size_t)cVerts * 12) : NULL;

  int totalTris = nB + (hasCloth ? nCF : 0);
  V *triLo = totalTris ? malloc((size_t)totalTris * 12) : NULL, *triHi = totalTris ? malloc((size_t)totalTris * 12) : NULL;
  Grid gTri = {0.028f, 1 << 15, NULL, NULL, 0}, *gTri_ = &gTri;

  void (^poseAll)(float, V *, V *) = ^(float t, V *sOut, V *cOut) {
    matricesAt(t, M);
    if (S && sOut) {
      carry(S, skin, si, sw, 4, M, sOut);
      if (hasTissue && cell && cw) {
        float u = (t - start) * fps; int k = (int)floorf(u); u -= k;
        float w[4] = {-0.5f * u + u * u - 0.5f * u * u * u, 1 - 2.5f * u * u + 1.5f * u * u * u, 0.5f * u + 2 * u * u - 1.5f * u * u * u, -0.5f * u * u + 0.5f * u * u * u};
        memset(tDisp, 0, (size_t)tNodes * 12);
        for (int j = 0; j < 4; j++) { int idx = k - 1 + j; idx = idx < 0 ? 0 : idx >= tFrames ? tFrames - 1 : idx; cblas_saxpy(tNodes * 3, w[j], (float *)(tOff + (size_t)idx * tNodes), 1, (float *)tDisp, 1); }
        for (int i = 0; i < S; i++) if (cell[i * 8] >= 0) { V sum = {0, 0, 0}; for (int q = i * 8; q < i * 8 + 8; q++) sum = madd(sum, tDisp[cell[q]], cw[q]); sOut[i] = add(sOut[i], sum); }
      }
    }
    if (hasCloth && cOut) {
      float u = (t - start) * fps; int k = (int)floorf(u); u -= k;
      int i0 = k < 0 ? 0 : k >= tFrames ? tFrames - 1 : k;
      int i1 = (k + 1) < 0 ? 0 : (k + 1) >= tFrames ? tFrames - 1 : (k + 1);
      for (int i = 0; i < cVerts; i++) cOut[i] = add(mul(cFrames[(size_t)i0 * cVerts + i], 1.0f - u), mul(cFrames[(size_t)i1 * cVerts + i], u));
    }
  };

  double *x = malloc((size_t)N * 3 * 8), *v = calloc((size_t)N * 3, 8), *F = malloc((size_t)count * Sg * 9 * 8);
  double *crowd = calloc((size_t)N, 8), *shield = malloc((size_t)N * 8), *drift = calloc((size_t)N * 3, 8), *airVel = calloc((size_t)N * 3, 8), *pull = calloc((size_t)N * 3, 8), *plane = calloc((size_t)N * 8, 8);
  for (int i = 0; i < N; i++) { shield[i] = 1.0; airVel[i * 3] = wx; airVel[i * 3 + 1] = wy; airVel[i * 3 + 2] = wz; drift[i * 3] = wx; drift[i * 3 + 1] = wy; drift[i * 3 + 2] = wz; }

  poseAll(start, skinPrev, clothPrev);
  double H[12], head[9];
  const float *mh0 = M + headBone * 12;
  double unit = cbrt(fabs((double)mh0[0] * (mh0[5] * mh0[10] - mh0[6] * mh0[9]) - (double)mh0[1] * (mh0[4] * mh0[10] - mh0[6] * mh0[8]) + (double)mh0[2] * (mh0[4] * mh0[9] - mh0[5] * mh0[8])));
  if (unit <= 1e-8) unit = 1.0;
  for (int k = 0; k < 12; k++) H[k] = mh0[k] / unit;
  head[0] = H[0]; head[1] = H[1]; head[2] = H[2]; head[3] = H[4]; head[4] = H[5]; head[5] = H[6]; head[6] = H[8]; head[7] = H[9]; head[8] = H[10];
  for (int i = 0; i < N; i++) {
    int o = i * 3;
    for (int r = 0; r < 3; r++) x[o + r] = H[r * 4] * rest[o] + H[r * 4 + 1] * rest[o + 1] + H[r * 4 + 2] * rest[o + 2] + H[r * 4 + 3];
  }

  // Probe mode for check-hair.mjs: evaluate C RodStep gradient and single-step update on a non-trivial perturbed state with contact & wind!
  if (getenv("nedo_hair_probe")) {
    matricesAt(start + dt, M);
    const float *mh1 = M + headBone * 12;
    for (int k = 0; k < 12; k++) H[k] = mh1[k] / unit;
    for (int i = 0; i < N; i++) {
      int o = i * 3, c = i * 8;
      if (i % n >= 2) {
        x[o] += 0.0015 * sin(i * 1.3); x[o + 1] -= 0.0012 * cos(i * 0.9); x[o + 2] += 0.0011 * sin(i * 2.1);
        v[o] = 0.25 * cos(i); v[o + 1] = -0.15; v[o + 2] = 0.18 * sin(i);
      }
      crowd[i] = 0.35 + 0.05 * (i % 5);
      shield[i] = 0.5 + 0.5 * ((double)(i % n) / n);
      drift[o] = 1.8; drift[o + 1] = 0.2; drift[o + 2] = -0.9;
      airVel[o] = 3.2; airVel[o + 1] = 0.3; airVel[o + 2] = -1.5;
      pull[o] = 0.12 * sin(i); pull[o + 1] = 0.0; pull[o + 2] = 0.08 * cos(i);
      if (i % n > 3) {
        plane[c] = 0.0; plane[c + 1] = 0.6; plane[c + 2] = 0.8;
        plane[c + 3] = 0.6 * x[o + 1] + 0.8 * x[o + 2] - 0.0005;
        plane[c + 4] = 0.04; plane[c + 5] = 0.0; plane[c + 6] = -0.02; plane[c + 7] = 1.0;
      }
    }
    double *xBefore = malloc((size_t)N * 3 * 8), *vBefore = malloc((size_t)N * 3 * 8), *headBefore = malloc(9 * 8), *planeBefore = malloc((size_t)N * 8 * 8), *gradC = malloc((size_t)N * 3 * 8);
    memcpy(xBefore, x, (size_t)N * 3 * 8); memcpy(vBefore, v, (size_t)N * 3 * 8); memcpy(headBefore, head, 9 * 8); memcpy(planeBefore, plane, (size_t)N * 8 * 8);

    hairStepAndGrad(count, n, (double)dt, H, pBend, pStretch, pAir, pRub, pFric, pGrav, pContact, pGrip, pSlip, pAero, pAeroTan, maxTotStrain,
      rest, restF, nat, hArr, stiff, clear, held, crowd, shield, drift, airVel, pull, plane, head, F, x, v, gradC);

    FILE *pf = fopen(getenv("nedo_hair_probe"), "wb");
    int32_t hdr[2] = {count, n};
    double dtD = (double)dt, paramsD[12] = {pBend, pStretch, pAir, pRub, pFric, pGrav, pContact, pGrip, pSlip, pAero, pAeroTan, maxTotStrain};
    fwrite(hdr, 4, 2, pf);
    fwrite(&dtD, 8, 1, pf);
    fwrite(paramsD, 8, 12, pf);
    fwrite(H, 8, 12, pf);
    fwrite(headBefore, 8, 9, pf);
    fwrite(xBefore, 8, (size_t)N * 3, pf);
    fwrite(vBefore, 8, (size_t)N * 3, pf);
    fwrite(crowd, 8, (size_t)N, pf);
    fwrite(shield, 8, (size_t)N, pf);
    fwrite(drift, 8, (size_t)N * 3, pf);
    fwrite(airVel, 8, (size_t)N * 3, pf);
    fwrite(pull, 8, (size_t)N * 3, pf);
    fwrite(planeBefore, 8, (size_t)N * 8, pf);
    fwrite(gradC, 8, (size_t)N * 3, pf);
    fwrite(x, 8, (size_t)N * 3, pf);
    fclose(pf);
    exit(0);
  }

  FILE *out = fopen(outPath, "wb");
  int32_t outHdr[2] = {count, n};
  fwrite(outHdr, 4, 2, out);
  float *outF32 = malloc((size_t)N * 3 * 4);
  double began = now();
  long writtenFrames = 0;

  for (int s = 0; s <= steps; s++) {
    if (s % every == 0) {
      for (int i = 0; i < N * 3; i++) outF32[i] = (float)x[i];
      fwrite(outF32, 4, (size_t)N * 3, out);
      writtenFrames++;
    }
    if (s == steps) break;

    poseAll(start + (s + 1) * dt, skinNext, clothNext);
    const float *mh = M + headBone * 12;
    for (int k = 0; k < 12; k++) H[k] = mh[k] / unit;

    if (totalTris > 0 && skinNext) {
      memset(skinNrm, 0, (size_t)S * 12);
      for (int f = 0; f < nB; f++) {
        int *t = bf + f * 3;
        V a = skinNext[t[0]], b = skinNext[t[1]], c = skinNext[t[2]];
        V fn = cross(sub(b, a), sub(c, a));
        skinNrm[t[0]] = add(skinNrm[t[0]], fn); skinNrm[t[1]] = add(skinNrm[t[1]], fn); skinNrm[t[2]] = add(skinNrm[t[2]], fn);
        triLo[f] = v3(fminf(a.x, fminf(b.x, c.x)) - 0.02f, fminf(a.y, fminf(b.y, c.y)) - 0.02f, fminf(a.z, fminf(b.z, c.z)) - 0.02f);
        triHi[f] = v3(fmaxf(a.x, fmaxf(b.x, c.x)) + 0.02f, fmaxf(a.y, fmaxf(b.y, c.y)) + 0.02f, fmaxf(a.z, fmaxf(b.z, c.z)) + 0.02f);
      }
      if (hasCloth && clothNext) {
        for (int f = 0; f < nCF; f++) {
          int *t = cf + f * 3;
          V a = clothNext[t[0]], b = clothNext[t[1]], c = clothNext[t[2]];
          triLo[nB + f] = v3(fminf(a.x, fminf(b.x, c.x)) - 0.02f, fminf(a.y, fminf(b.y, c.y)) - 0.02f, fminf(a.z, fminf(b.z, c.z)) - 0.02f);
          triHi[nB + f] = v3(fmaxf(a.x, fmaxf(b.x, c.x)) + 0.02f, fmaxf(a.y, fmaxf(b.y, c.y)) + 0.02f, fmaxf(a.z, fmaxf(b.z, c.z)) + 0.02f);
        }
      }
      fill(gTri_, totalTris, triLo, triHi);

      float invUnit = (float)(1.0 / unit), invDtF = 1.0f / dt, gk = 1.0f / gTri_->cell;
      for (int i = 0; i < N; i++) {
        int o = i * 3, pc = i * 8;
        if (i % n < 2) { plane[pc + 7] = 0; continue; }
        V p = v3((float)(x[o] * unit), (float)(x[o + 1] * unit), (float)(x[o + 2] * unit));
        int cx = (int)floorf(p.x * gk), cy = (int)floorf(p.y * gk), cz = (int)floorf(p.z * gk);
        uint32_t hk = hashOf(cx, cy, cz, gTri_->size);
        float bestD2 = 0.026f * 0.026f;
        int bestF = -1; float bw[3] = {1, 0, 0}; V bestQ = p;
        for (int q = gTri_->start[hk]; q < gTri_->start[hk + 1]; q++) {
          int f = gTri_->item[q];
          V a, b, c;
          if (f < nB) { int *t = bf + f * 3; a = skinNext[t[0]]; b = skinNext[t[1]]; c = skinNext[t[2]]; }
          else { int *t = cf + (f - nB) * 3; a = clothNext[t[0]]; b = clothNext[t[1]]; c = clothNext[t[2]]; }
          float w[3]; V cp = closestOnTriangle(p, a, b, c, w), diff = sub(p, cp);
          float d2 = dot(diff, diff);
          if (d2 < bestD2) { bestD2 = d2; bestF = f; bw[0] = w[0]; bw[1] = w[1]; bw[2] = w[2]; bestQ = cp; }
        }
        if (bestF >= 0) {
          V nrm, vel;
          if (bestF < nB) {
            int *t = bf + bestF * 3;
            nrm = add(add(mul(skinNrm[t[0]], bw[0]), mul(skinNrm[t[1]], bw[1])), mul(skinNrm[t[2]], bw[2]));
            V prevQ = add(add(mul(skinPrev[t[0]], bw[0]), mul(skinPrev[t[1]], bw[1])), mul(skinPrev[t[2]], bw[2]));
            vel = mul(sub(bestQ, prevQ), invDtF * invUnit);
          } else {
            int *t = cf + (bestF - nB) * 3;
            nrm = cross(sub(clothNext[t[1]], clothNext[t[0]]), sub(clothNext[t[2]], clothNext[t[0]]));
            V prevQ = add(add(mul(clothPrev[t[0]], bw[0]), mul(clothPrev[t[1]], bw[1])), mul(clothPrev[t[2]], bw[2]));
            vel = mul(sub(bestQ, prevQ), invDtF * invUnit);
            // Dress pad thickness
            bestQ = madd(bestQ, mul(nrm, 1.0f / fmaxf(1e-7f, len(nrm))), 0.0025f);
          }
          float nl = fmaxf(1e-7f, len(nrm)); nrm = mul(nrm, 1.0f / nl);
          V diff = sub(p, bestQ);
          float sg = dot(diff, nrm) >= 0 ? 1.0f : -1.0f;
          float dist = sg * sqrtf(dot(diff, diff)) * invUnit;
          plane[pc] = nrm.x; plane[pc + 1] = nrm.y; plane[pc + 2] = nrm.z;
          plane[pc + 3] = nrm.x * x[o] + nrm.y * x[o + 1] + nrm.z * x[o + 2] - dist;
          plane[pc + 4] = vel.x; plane[pc + 5] = vel.y; plane[pc + 6] = vel.z;
          plane[pc + 7] = 1.0;
        } else {
          plane[pc + 7] = 0.0;
        }
      }
    }

    hairStepAndGrad(count, n, (double)dt, H, pBend, pStretch, pAir, pRub, pFric, pGrav, pContact, pGrip, pSlip, pAero, pAeroTan, maxTotStrain,
      rest, restF, nat, hArr, stiff, clear, held, crowd, shield, drift, airVel, pull, plane, head, F, x, v, NULL);

    if (skinNext) memcpy(skinPrev, skinNext, (size_t)S * 12);
    if (hasCloth && clothNext) memcpy(clothPrev, clothNext, (size_t)cVerts * 12);
  }

  fclose(out);
  printf("{\"guides\":%d,\"points\":%d,\"steps\":%d,\"frames\":%ld,\"seconds\":%.2f}\n", count, n, steps, writtenFrames, now() - began);
}

int main(int c, char **a) {
  if (c < 4) { fprintf(stderr, "nedo tissue scene.bin out.bin | nedo cloth scene.bin tissue.bin out.bin | nedo hair scene.bin tissue.bin cloth.bin hair.bin\n"); return 1; }
  load(a[2]); int n; keys = get("keys", &n); bonesN = (int)param("bones"); keyN = n / (bonesN * 12); keyRate = param("keyRate"); keyStart = param("keyStart");
  if (!strcmp(a[1], "crossings")) crossings(a[3]);
  else if (!strcmp(a[1], "tissue")) tissue(a[3]);
  else if (!strcmp(a[1], "hair")) hairBake(a[3], c >= 5 ? a[4] : "none", c >= 6 ? a[5] : a[4]);
  else cloth(a[3], a[4]);
  return 0;
}
