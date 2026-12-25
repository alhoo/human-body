// The part of correctives.js that goes over every point of the skin. Built by correctives.build.sh into model/correctives.wasm
//   carry: blended turns, and the learned shift on top.   settle: skin out of skin, and every joint the flesh it had at rest.   back: as a body at rest.
#include <stdint.h>
#define OUT(name) __attribute__((export_name(name)))
#define FOR(i, n) for (int i = 0; i < (n); i++)
typedef struct { float x, y, z; } V;
extern unsigned char __heap_base; static uint32_t top;
OUT("alloc") void *alloc(uint32_t bytes) { if (!top) top = (uint32_t)&__heap_base; top = (top + 15) & ~15u; void *p = (void *)top; top += bytes; uint32_t need = (top + 65535) >> 16, have = __builtin_wasm_memory_size(0); if (need > have) __builtin_wasm_memory_grow(0, need - have + 16); return p; }
static void zero(void *p, uint32_t bytes) { __builtin_memset(p, 0, bytes); }
static void copy(void *a, const void *b, uint32_t bytes) { __builtin_memcpy(a, b, bytes); }
static inline float root(float x) { return __builtin_sqrtf(x); }
static inline float low(float a, float b) { return a < b ? a : b; }
static inline float high(float a, float b) { return a > b ? a : b; }
static inline float hold(float x, float a, float b) { return low(b, high(a, x)); }
static inline V v3(float x, float y, float z) { return (V){x, y, z}; }
static inline V add(V a, V b) { return v3(a.x + b.x, a.y + b.y, a.z + b.z); }
static inline V sub(V a, V b) { return v3(a.x - b.x, a.y - b.y, a.z - b.z); }
static inline V mul(V a, float s) { return v3(a.x * s, a.y * s, a.z * s); }
static inline V madd(V a, V b, float s) { return v3(a.x + b.x * s, a.y + b.y * s, a.z + b.z * s); }
static inline float dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline V cross(V a, V b) { return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
static inline float len(V a) { return root(dot(a, a)); }
static float angle(float c) { float x = c < 0 ? -c : c, r; x = low(x, 1); r = root(1 - x) * (1.5707288f + x * (-0.2121144f + x * (0.0742610f - 0.0187293f * x))); return c < 0 ? 3.14159265f - r : r; }

static int nv, nF, n, patches; // all points, triangles; points in use, patches of them
static int *face, *used, *slot, *patchOf, *start, *item, *ringFrom, *ringTo; static signed char *limbFace; static float *freeAt, *area; static V *S, *N, *fn, *D, *E_; static float *window_, *w1, *w2, *pushes; static unsigned char *touch, *mark;
static float *area0, *bow, *tight; static V *way;
static V *mid, *mean; static float *size, *cone; static int *rayStart, *rayItem;
#define BUCKETS 32768
#define ITEMS 2600000
#define RAYS 700000
OUT("init") void init(int nv_, int nF_, int n_, int patches_, int *face_, int *used_, int *patch_, signed char *limb_, V *rest, float *free_, float *win) {
  nv = nv_; nF = nF_; n = n_; patches = patches_; face = face_; used = used_; patchOf = patch_; limbFace = limb_; S = rest; freeAt = free_; window_ = win; slot = alloc(nv * 4); FOR(v, nv) slot[v] = -1; FOR(u, n) slot[used[u]] = u;
  N = alloc(nv * 12); area = alloc(nv * 4); fn = alloc(nF * 12); D = alloc(nv * 12); E_ = alloc(nv * 12); w1 = alloc(nv * 4); w2 = alloc(nv * 4); pushes = alloc(nv * 4); touch = alloc(nv); mark = alloc(patches + nv); mid = alloc(patches * 12); mean = alloc(patches * 12); size = alloc(patches * 4); cone = alloc(patches * 4);
  area0 = alloc(nv * 4); bow = alloc(n * 4); tight = alloc(nv * 4); way = alloc(nv * 12);
  start = alloc((BUCKETS + 1) * 4); item = alloc(ITEMS * 4); rayItem = alloc(RAYS * 4); rayStart = alloc(400000 * 4);
  ringFrom = alloc((nv + 2) * 4); zero(ringFrom, (nv + 2) * 4); FOR(i, nF * 3) ringFrom[face[i] + 1] += 2; FOR(v, nv) ringFrom[v + 1] += ringFrom[v]; ringTo = alloc(ringFrom[nv] * 4); int *at = alloc(nv * 4); copy(at, ringFrom, nv * 4); FOR(f, nF) FOR(k, 3) { int a = face[f * 3 + k]; ringTo[at[a]++] = face[f * 3 + (k + 1) % 3]; ringTo[at[a]++] = face[f * 3 + (k + 2) % 3]; } // inside a closed skin every neighbour comes twice, which changes no mean
}

// ---------------------------------------------------------------- carry
OUT("shift") void shift(const float *U, const float *c, const int *points, int count, int k, float *out) { FOR(v, count) { float *o = out + points[v] * 3; FOR(d, 3) { float s = 0; FOR(q, k) s += U[q] * c[q]; U += k; o[d] += s; } } }
OUT("both") void both(const float *A, const float *B, const int *own, const float *ownShare, const int *twin, const float *twinShare, const float *part, float *out) { FOR(u, n) { float g = part[u] * freeAt[u], h = (1 - part[u]) * freeAt[u]; V s = {0, 0, 0}; for (int k = u * 3; k < u * 3 + 3; k++) { const float *p = A + own[k] * 3, *q = B + twin[k] * 3; float w = ownShare[k] * g, t = twinShare[k] * h; s.x += w * p[0] - t * q[0]; s.y += w * p[1] + t * q[1]; s.z += w * p[2] + t * q[2]; } out[u * 3] = s.x; out[u * 3 + 1] = s.y; out[u * 3 + 2] = s.z; } }
/** M: 3 x 4 per bone. Q: the same as dual quaternions. blend: the blended matrix of every point, with where it puts the point in the last column. */
OUT("carry") void carry(const float *M, const float *Q, const uint16_t *bone, const float *weight, const V *shifts, float *blend, V *X) {
  FOR(v, nv) {
    int u = slot[v]; const uint16_t *K = bone + v * 4; const float *W = weight + v * 4; V p = S[v]; float b[12] = {0}, a[8] = {0}; int lead = 0; FOR(i, 4) if (W[i] > W[lead]) lead = i; const float *L = Q + K[lead] * 8;
    FOR(i, 4) { float w = W[i]; if (!w) continue; const float *m = M + K[i] * 12, *q = Q + K[i] * 8; FOR(j, 12) b[j] += w * m[j]; if (u < 0) continue; float s = q[0] * L[0] + q[1] * L[1] + q[2] * L[2] + q[3] * L[3] < 0 ? -w : w; FOR(j, 8) a[j] += s * q[j]; }
    V l = v3(b[0] * p.x + b[1] * p.y + b[2] * p.z + b[3], b[4] * p.x + b[5] * p.y + b[6] * p.z + b[7], b[8] * p.x + b[9] * p.y + b[10] * p.z + b[11]); if (u < 0) { X[v] = l; continue; }
    float f = freeAt[u], i = 1 / root(a[0] * a[0] + a[1] * a[1] + a[2] * a[2] + a[3] * a[3]); FOR(j, 8) a[j] *= i; V r = v3(a[1], a[2], a[3]), d = v3(a[5], a[6], a[7]), y = add(mul(p, f), shifts[u]), t = mul(cross(r, y), 2), move = mul(add(add(mul(r, -a[4]), mul(d, a[0])), cross(r, d)), 2 * f);
    X[v] = add(add(add(madd(y, t, a[0]), cross(r, t)), move), mul(l, 1 - f)); float *o = blend + u * 12; copy(o, b, 48); o[3] = l.x; o[7] = l.y; o[11] = l.z;
  }
}
/** The body at rest that plain skinning would take to X. */
OUT("back") void back(const V *X, const float *blend, V *before) {
  FOR(u, n) { int v = used[u]; const float *b = blend + u * 12; V c0 = v3(b[0], b[4], b[8]), c1 = v3(b[1], b[5], b[9]), c2 = v3(b[2], b[6], b[10]), d = sub(X[v], v3(b[3], b[7], b[11])); float g0 = dot(c0, d), g1 = dot(c1, d), g2 = dot(c2, d), h = 1e-3f, xx = dot(c0, c0) + h, yy = dot(c1, c1) + h, zz = dot(c2, c2) + h, xy = dot(c0, c1), xz = dot(c0, c2), yz = dot(c1, c2), A = yy * zz - yz * yz, B = xz * yz - xy * zz, C = xy * yz - xz * yy, i = 1 / (xx * A + xy * B + xz * C);
    before[v] = add(S[v], mul(v3(A * g0 + B * g1 + C * g2, B * g0 + (xx * zz - xz * xz) * g1 + (xy * xz - xx * yz) * g2, C * g0 + (xy * xz - xx * yz) * g1 + (xx * yy - xy * xy) * g2), i)); }
}
OUT("normals") void normals(const V *X, V *out) { zero(out, nv * 12); FOR(f, nF) { int a = face[f * 3], b = face[f * 3 + 1], c = face[f * 3 + 2]; V m = cross(sub(X[b], X[a]), sub(X[c], X[a])); out[a] = add(out[a], m); out[b] = add(out[b], m); out[c] = add(out[c], m); } FOR(v, nv) out[v] = mul(out[v], 1 / (len(out[v]) + 1e-20f)); }

// ---------------------------------------------------------------- settle
/** Normals, areas, and the five volumes: elbows and knees as seen from the joint, and the rest. centre: 5 points. */
OUT("measure") void measure(const V *X, const V *centre, float *volume) {
  double s[5] = {0}; zero(N, nv * 12); FOR(f, nF) { int a = face[f * 3], b = face[f * 3 + 1], c = face[f * 3 + 2]; V m = cross(sub(X[b], X[a]), sub(X[c], X[a])); fn[f] = m; N[a] = add(N[a], m); N[b] = add(N[b], m); N[c] = add(N[c], m); s[4] += dot(m, sub(X[a], centre[4])); int k = limbFace[f]; if (k >= 0) s[k] += dot(m, sub(X[a], centre[k])); }
  FOR(v, nv) { float l = len(N[v]) + 1e-20f; N[v] = mul(N[v], 1 / l); area[v] = l / 6; } FOR(k, 5) volume[k] = s[k] / 6; volume[4] -= volume[0] + volume[1] + volume[2] + volume[3];
}
static inline uint32_t bucket(int x, int y, int z) { return ((uint32_t)x * 73856093u ^ (uint32_t)y * 19349663u ^ (uint32_t)z * 83492791u) & (BUCKETS - 1); }
static inline int down(float x) { int i = (int)x; return i > x ? i - 1 : i; }
static V nearestOn(V p, V a, V b, V c, float *w) {
  V ab = sub(b, a), ac = sub(c, a), ap = sub(p, a); float d1 = dot(ab, ap), d2 = dot(ac, ap); if (d1 <= 0 && d2 <= 0) { w[0] = 1; w[1] = w[2] = 0; return a; } V bp = sub(p, b); float d3 = dot(ab, bp), d4 = dot(ac, bp); if (d3 >= 0 && d4 <= d3) { w[1] = 1; w[0] = w[2] = 0; return b; }
  float vc = d1 * d4 - d3 * d2; if (vc <= 0 && d1 >= 0 && d3 <= 0) { float t = d1 / (d1 - d3); w[0] = 1 - t; w[1] = t; w[2] = 0; return madd(a, ab, t); } V cp = sub(p, c); float d5 = dot(ab, cp), d6 = dot(ac, cp); if (d6 >= 0 && d5 <= d6) { w[2] = 1; w[0] = w[1] = 0; return c; }
  float vb = d5 * d2 - d1 * d6; if (vb <= 0 && d2 >= 0 && d6 <= 0) { float t = d2 / (d2 - d6); w[0] = 1 - t; w[1] = 0; w[2] = t; return madd(a, ac, t); } float va = d3 * d6 - d5 * d4; if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) { float t = (d4 - d3) / (d4 - d3 + d5 - d6); w[0] = 0; w[1] = 1 - t; w[2] = t; return madd(b, sub(c, b), t); }
  float i = 1 / (va + vb + vc), t = vb * i, s = vc * i; w[0] = 1 - t - s; w[1] = t; w[2] = s; return madd(madd(a, ab, t), ac, s);
}
static float rayY, rayZ; static int rayNy, rayNz;
#define RAY 0.008f
static void sideGrid(const V *p) { // triangles by where they lie seen from the side, for counting how often the skin goes round a point
  float ly = 9, hy = -9, lz = 9, hz = -9; FOR(i, nv) { ly = low(ly, p[i].y); hy = high(hy, p[i].y); lz = low(lz, p[i].z); hz = high(hz, p[i].z); } rayY = ly - RAY; rayZ = lz - RAY; rayNy = (hy - ly) / RAY + 3; rayNz = (hz - lz) / RAY + 3; int cells = rayNy * rayNz; if (cells > 399998) { rayNy = 0; return; } zero(rayStart, (cells + 1) * 4);
  FOR(pass, 2) { FOR(i, nF) { V a = p[face[i * 3]], b = p[face[i * 3 + 1]], c = p[face[i * 3 + 2]]; int y0 = (low(a.y, low(b.y, c.y)) - rayY) / RAY, y1 = (high(a.y, high(b.y, c.y)) - rayY) / RAY, z0 = (low(a.z, low(b.z, c.z)) - rayZ) / RAY, z1 = (high(a.z, high(b.z, c.z)) - rayZ) / RAY; for (int y = y0; y <= y1; y++) for (int z = z0; z <= z1; z++) { int h = y * rayNz + z; if (!pass) rayStart[h]++; else rayItem[--rayStart[h]] = i; } }
    if (!pass) { int s = 0; FOR(h, cells + 1) { s += rayStart[h]; rayStart[h] = s; } if (s > RAYS) { rayNy = 0; return; } } }
}
static int inside(const V *p, V x) {
  if (!rayNy || x.y < rayY || x.z < rayZ) return 0; int y = (x.y - rayY) / RAY, z = (x.z - rayZ) / RAY, w = 0; if (y >= rayNy || z >= rayNz) return 0; int h = y * rayNz + z;
  for (int i = rayStart[h]; i < rayStart[h + 1]; i++) { const int *f = face + rayItem[i] * 3; V a = p[f[0]], b = p[f[1]], c = p[f[2]]; double e0 = (double)(b.y - a.y) * (x.z - a.z) - (double)(b.z - a.z) * (x.y - a.y), e1 = (double)(c.y - b.y) * (x.z - b.z) - (double)(c.z - b.z) * (x.y - b.y), e2 = (double)(a.y - c.y) * (x.z - c.z) - (double)(a.z - c.z) * (x.y - c.y); if (!((e0 > 0 && e1 > 0 && e2 > 0) || (e0 < 0 && e1 < 0 && e2 < 0))) continue; double s = e0 + e1 + e2; if ((e1 * a.x + e2 * b.x + e0 * c.x) / s > x.x) w += s > 0 ? 1 : -1; }
  return w;
}
#define DEEP 0.036f
/** Finds skin inside other skin; puts how far each point has to go into D. Returns the number of points more than 0.5 mm in; *deepest in metres. */
static int contacts(const V *X, float reach, float *deepest) {
  FOR(p, patches) { mid[p] = mean[p] = v3(0, 0, 0); size[p] = 0; cone[p] = 1; mark[p] = 0; w2[p] = 0; } FOR(u, n) { int p = patchOf[u], v = used[u]; mid[p] = add(mid[p], X[v]); mean[p] = add(mean[p], N[v]); w2[p]++; } FOR(p, patches) { mid[p] = mul(mid[p], 1 / w2[p]); mean[p] = mul(mean[p], 1 / (len(mean[p]) + 1e-9f)); }
  FOR(u, n) { int p = patchOf[u], v = used[u]; V d = sub(X[v], mid[p]); size[p] = high(size[p], dot(d, d)); cone[p] = low(cone[p], dot(N[v], mean[p])); } FOR(p, patches) { size[p] = root(size[p]) + 0.006f; cone[p] = angle(cone[p]) + 0.15f; }
  int any = 0; FOR(p, patches) for (int q = p; q < patches; q++) { V d = sub(mid[p], mid[q]); float r = size[p] + size[q] + reach; if (dot(d, d) > r * r || (p == q ? 2 * cone[p] : angle(dot(mean[p], mean[q])) + cone[p] + cone[q]) < 1.72f) continue; mark[p] = mark[q] = 1; any = 1; }
  zero(D, nv * 12); zero(w1, nv * 4); zero(pushes, nv * 4); zero(touch, nv); *deepest = 0; if (!any) return 0; float k = 1 / (reach + 0.004f); zero(start, (BUCKETS + 1) * 4);
  FOR(pass, 2) { FOR(i, nF) { const int *f = face + i * 3; int s0 = slot[f[0]], s1 = slot[f[1]], s2 = slot[f[2]]; if (s0 < 0 || s1 < 0 || s2 < 0 || !(mark[patchOf[s0]] | mark[patchOf[s1]] | mark[patchOf[s2]])) continue; V a = X[f[0]], b = X[f[1]], c = X[f[2]]; int x0 = down((low(a.x, low(b.x, c.x)) - reach) * k), x1 = down((high(a.x, high(b.x, c.x)) + reach) * k), y0 = down((low(a.y, low(b.y, c.y)) - reach) * k), y1 = down((high(a.y, high(b.y, c.y)) + reach) * k), z0 = down((low(a.z, low(b.z, c.z)) - reach) * k), z1 = down((high(a.z, high(b.z, c.z)) + reach) * k);
      if (!pass) fn[i] = mul(fn[i], 1 / (len(fn[i]) + 1e-20f)); for (int x = x0; x <= x1; x++) for (int y = y0; y <= y1; y++) for (int z = z0; z <= z1; z++) { uint32_t h = bucket(x, y, z); if (!pass) start[h]++; else item[--start[h]] = i; } }
    if (!pass) { int s = 0; FOR(h, BUCKETS + 1) { s += start[h]; start[h] = s; } if (s > ITEMS) return -1; } }
  int bad = 0, side = 0;
  FOR(u, n) {
    if (!mark[patchOf[u]]) continue; int v = used[u], tri = -1; V x = X[v], way = {0, 0, 0}; float best = 1, w[3], gap = 9; uint32_t h = bucket(down(x.x * k), down(x.y * k), down(x.z * k));
    for (int i = start[h]; i < start[h + 1]; i++) { int t = item[i]; const int *f = face + t * 3; V m = fn[t]; if (dot(m, N[v]) > -0.15f || f[0] == v || f[1] == v || f[2] == v) continue; float s = dot(sub(x, X[f[0]]), m); if (s > 0.005f || s < -DEEP) continue; float c[3]; V d = sub(x, nearestOn(x, X[f[0]], X[f[1]], X[f[2]], c)); float l = len(d); if (l >= best || l > DEEP) continue; s = dot(d, m); if (s > 0.0015f) continue; best = l; tri = t; copy(w, c, 12); gap = s < 0 ? -l : l; way = l > 2e-4f ? mul(d, 1 / gap) : m; }
    if (tri < 0) continue; const int *f = face + tri * 3; if (gap < -5e-5f) { if (!side) { sideGrid(X); side = 1; } if (!inside(X, madd(x, N[v], 1e-4f))) continue; } touch[v] = 1; FOR(c, 3) touch[f[c]] = 1; if (gap >= -2e-4f) continue; if (gap < -5e-4f) bad++; if (-gap > *deepest) *deepest = -gap;
    float s = low(-gap, 0.012f) * 0.5f; D[v] = madd(D[v], way, s); pushes[v] += 1; w1[v] = 1; FOR(c, 3) { D[f[c]] = madd(D[f[c]], way, -s * w[c]); pushes[f[c]] += w[c]; if (w[c] > 0.1f) w1[f[c]] = 1; }
  }
  FOR(v, nv) if (pushes[v] > 1) D[v] = mul(D[v], 1 / pushes[v]); // pushed by many: their mean, not their sum
  return bad;
}
/** Skin crumpled at the bottom of a fold: a face that looks the other way from its own corner. Marked for evening out. */
static int crumpled(void) { int c = 0; FOR(f, nF) { FOR(k, 3) { int v = face[f * 3 + k], u = slot[v]; if (u < 0 || !freeAt[u]) continue; V m = fn[f]; float d = dot(m, N[v]); if (d < 0.08f * len(m)) { if (w1[v] != 1) c++; w1[v] = 1; } } } return c; }
/** How far the skin round a point lies out from it along `along`: above 0 it sits in a hollow. */
static inline float bowOf(const V *X, int v, V along) { int a = ringFrom[v], b = ringFrom[v + 1]; V m = {0, 0, 0}; for (int i = a; i < b; i++) m = add(m, sub(X[ringTo[i]], X[v])); return dot(m, along); }
static void smoothWays(void) { copy(way, N, nv * 12); FOR(t, 3) { copy(E_, way, nv * 12); FOR(u, n) { int v = used[u]; V m = E_[v]; for (int i = ringFrom[v]; i < ringFrom[v + 1]; i++) m = add(m, E_[ringTo[i]]); way[v] = mul(m, 1 / (len(m) + 1e-9f)); } } }
/** Call after `measure` of the body at rest. */
OUT("atRest") void atRest(void) { copy(area0, area, nv * 4); smoothWays(); FOR(u, n) bow[u] = bowOf(S, used[u], way[used[u]]); }
/** Skin drawn over the outside of a bend is taut: it cannot sink in between the bones, so its hollows are drawn flat. */
static void taut(V *X, int times) {
  zero(tight, nv * 4); int any = 0; FOR(u, n) { int v = used[u]; float t = touch[v] ? 0 : hold((area[v] / area0[v] - 1.04f) / 0.25f, 0, 1) * freeAt[u]; tight[v] = t; if (t > 0) any = 1; } if (!any) return; smoothWays();
  FOR(t, 2) { copy(w2, tight, nv * 4); FOR(u, n) { int v = used[u]; float m = 0; for (int i = ringFrom[v]; i < ringFrom[v + 1]; i++) m += w2[ringTo[i]]; tight[v] = high(w2[v], m / (ringFrom[v + 1] - ringFrom[v])) * (freeAt[u] > 0 && !touch[v]); } }
  FOR(t, times) { FOR(u, n) { int v = used[u]; w1[v] = 0; if (tight[v] < 0.02f) continue; int a = ringFrom[v], b = ringFrom[v + 1]; float h = (bowOf(X, v, way[v]) - low(bow[u], 0)) / (b - a); w1[v] = hold(h, -0.002f, 0.004f) * tight[v] * (h > 0 ? 0.6f : 0.3f); } FOR(u, n) { int v = used[u]; if (w1[v]) X[v] = madd(X[v], way[v], w1[v]); } }
}
static float report[4];
/** centre, goal: as in measure. act: for elbows and knees the share they take of what the trunk is out by, for the five places of the trunk how far they are bent,
 *  and last how much of it the trunk sees to itself. Returns contacts left, deepest (m), rounds. */
OUT("settle") float *settle(V *X, const V *centre, const float *goal, const float *act, int rounds) {
  float V_[5], give[9], room[9]; int bad = 0, r = 0, flat = 0; report[1] = 0; zero(touch, nv); measure(X, centre, V_); taut(X, 80);
  for (; r < rounds; r++) {
    // the volume that comes back must not bring the hollows along; it does so early, and later on this would only disturb the contacts
    measure(X, centre, V_); if (r && r < 8) { taut(X, 6); measure(X, centre, V_); }
    float deepest; bad = contacts(X, r < 2 || report[1] > 0.007f ? 0.028f : 0.012f, &deepest); report[1] = deepest; flat = crumpled(); float off = 0; FOR(k, 5) { float e = goal[k] - V_[k] + (k < 4 ? act[k] * (goal[4] - V_[4]) : 0); if (k == 4) e *= act[9]; off = high(off, e < 0 ? -e : e); } if (bad <= 0 && !flat && off < 1e-5f && r) break;
    // flesh that is pressed goes elsewhere in the same joint
    zero(room, 36); FOR(k, 9) { const float *w = window_ + k * n; FOR(u, n) if (!touch[used[u]]) room[k] += w[u] * area[used[u]]; } float whole = 0; for (int k = 4; k < 9; k++) whole += act[k] * room[k]; FOR(k, 9) give[k] = hold(k < 4 ? (goal[k] - V_[k] + act[k] * (goal[4] - V_[4])) / (room[k] + 1e-6f) : whole > 1e-5f ? act[9] * act[k] * (goal[4] - V_[4]) / whole : 0, -0.006f, 0.006f);
    // the skin beside a dent gives way with it
    copy(E_, D, nv * 12); FOR(t, 3) { FOR(u, n) { int v = used[u], a = ringFrom[v], b = ringFrom[v + 1]; V m = {0, 0, 0}; if (touch[v] && w1[v]) { fn[u] = D[v]; continue; } for (int i = a; i < b; i++) m = add(m, E_[ringTo[i]]); fn[u] = mul(m, 1.0f / (b - a)); } FOR(u, n) E_[used[u]] = fn[u]; }
    FOR(u, n) { int v = used[u]; float g = 0; if (!touch[v]) FOR(k, 9) g += window_[k * n + u] * give[k]; X[v] = add(X[v], mul(madd(E_[v], N[v], g), freeAt[u] > 0.3f ? 1 : freeAt[u] / 0.3f)); }
    // and is evened out where it was crossed
    if (bad > 0 || flat) { FOR(t, 2) { copy(w2, w1, nv * 4); FOR(u, n) { int v = used[u]; for (int i = ringFrom[v]; i < ringFrom[v + 1]; i++) w2[v] = high(w2[v], w1[ringTo[i]] * 0.6f); } copy(w1, w2, nv * 4); } copy(E_, X, nv * 12); FOR(u, n) { int v = used[u], a = ringFrom[v], b = ringFrom[v + 1]; if (!w1[v] || !freeAt[u]) continue; V m = {0, 0, 0}; for (int i = a; i < b; i++) m = add(m, E_[ringTo[i]]); X[v] = madd(E_[v], sub(mul(m, 1.0f / (b - a)), E_[v]), 0.5f * w1[v]); } }
  }
  report[0] = bad; report[2] = r; report[3] = flat; return report;
}
