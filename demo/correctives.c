// The part of correctives.js that goes over every point of the skin. Built by correctives.build.sh into model/correctives.wasm
//   carry: blended turns, and the learned shift on top.   settle: skin out of skin, and every joint the flesh it had at rest.   back: as a body at rest.
#include <stdint.h>
#include <wasm_simd128.h>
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

static int nv, nF, n, patches, areas; // all points, triangles; points in use, patches of them, areas of patches
static int *face, *used, *slot, *patchOf, *ringFrom, *ringTo; static signed char *limbFace; static float *freeAt, *area; static V *S, *N, *fn, *D, *E_; static float *window_, *w1, *w2, *pushes; static unsigned char *touch, *mark;
static float *area0, *bow, *tight; static V *way;
// Triangles with a point in use: only they change while the skin settles. moving: their corners. still: what all other triangles add.
static int movingFaces, movingPoints, *movingFace, *movingPoint; static V *stillN; static double stillVolume[5];
static V *unsettled, *kept; static unsigned char *pressed; // see resume
// Patches of skin, about 15 mm across, in areas of about 45 mm. Points and triangles in use lie patch by patch and patches area by area, each number in an array of its
// own, so that four can be looked at together.
static int *patchFrom, *pointsFrom, *trisFrom, *pointAt, *triAt; static float *px, *py, *pz, *nx, *ny, *nz, *nearest, *ax, *ay, *az, *mx, *my, *mz, *wide; // a point and its normal, and the nearest skin so far; a corner of a triangle, its normal and its longest edge there
typedef struct { float *x, *y, *z, *mx, *my, *mz, *points, *tris, *pointCone, *triCone, *cosPoint, *sinPoint, *cosTri, *sinTri; } Balls; static Balls P, A; // middle, mean normal, how far points and triangles go from the middle, how far their normals turn away from the mean, cosine and sine of FACING less the cone of the points, and of the cone of the triangles
static int *nearTri, *asks, *askNext, *askWinding; static float *nearAt; static V *nearWay, *askAt;
#define ROWS 1024
static int askRow[ROWS];
static void balls(Balls *b, int count) { float **all[] = {&b->x, &b->y, &b->z, &b->mx, &b->my, &b->mz, &b->points, &b->tris, &b->pointCone, &b->triCone, &b->cosPoint, &b->sinPoint, &b->cosTri, &b->sinTri}; FOR(i, 14) *all[i] = alloc(count * 4 + 16); }
/** patch: of every point in use; patches are numbered area by area. area: first patch of every area, and the number of patches. */
OUT("init") void init(int nv_, int nF_, int n_, int patches_, int areas_, int *face_, int *used_, int *patch_, int *area_, signed char *limb_, V *rest, float *free_, float *win) {
  nv = nv_; nF = nF_; n = n_; patches = patches_; areas = areas_; patchFrom = area_; face = face_; used = used_; patchOf = patch_; limbFace = limb_; S = rest; freeAt = free_; window_ = win; slot = alloc(nv * 4); FOR(v, nv) slot[v] = -1; FOR(u, n) slot[used[u]] = u;
  N = alloc(nv * 12); area = alloc(nv * 4); fn = alloc(nF * 12); D = alloc(nv * 12); E_ = alloc(nv * 12); w1 = alloc(nv * 4); w2 = alloc(nv * 4); pushes = alloc(nv * 4); touch = alloc(nv); mark = alloc(nv); stillN = alloc(nv * 12); unsettled = alloc(n * 12); kept = alloc(n * 12); pressed = alloc(n);
  area0 = alloc(nv * 4); bow = alloc(n * 4); tight = alloc(nv * 4); way = alloc(nv * 12);
  movingFace = alloc(nF * 4); movingPoint = alloc(nv * 4); zero(mark, nv); FOR(f, nF) { int *c = face + f * 3; if (slot[c[0]] < 0 && slot[c[1]] < 0 && slot[c[2]] < 0) continue; movingFace[movingFaces++] = f; FOR(k, 3) mark[c[k]] = 1; } FOR(v, nv) if (mark[v]) movingPoint[movingPoints++] = v;
  int tris = 0; FOR(i, movingFaces) { int *c = face + movingFace[i] * 3; tris += slot[c[0]] >= 0 && slot[c[1]] >= 0 && slot[c[2]] >= 0; } float **points[] = {&px, &py, &pz, &nx, &ny, &nz, &nearest}, **corners[] = {&ax, &ay, &az, &mx, &my, &mz, &wide}; FOR(i, 7) { *points[i] = alloc(n * 4 + 16); *corners[i] = alloc(tris * 4 + 16); } balls(&P, patches); balls(&A, areas);
  pointsFrom = alloc((patches + 1) * 4); trisFrom = alloc((patches + 1) * 4); pointAt = alloc(n * 4); triAt = alloc(tris * 4); zero(pointsFrom, (patches + 1) * 4); zero(trisFrom, (patches + 1) * 4);
  FOR(u, n) pointsFrom[patchOf[u]]++; FOR(p, patches) pointsFrom[p + 1] += pointsFrom[p]; for (int u = n - 1; u >= 0; u--) { int i = --pointsFrom[patchOf[u]]; pointAt[i] = u; }
  FOR(pass, 2) { for (int i = movingFaces - 1; i >= 0; i--) { int *c = face + movingFace[i] * 3; if (slot[c[0]] < 0 || slot[c[1]] < 0 || slot[c[2]] < 0) continue; int p = patchOf[slot[c[0]]]; if (!pass) trisFrom[p]++; else triAt[--trisFrom[p]] = movingFace[i]; } if (!pass) FOR(p, patches) trisFrom[p + 1] += trisFrom[p]; }
  nearTri = alloc(n * 4); nearAt = alloc(n * 16); nearWay = alloc(n * 12); asks = alloc(n * 4); askNext = alloc(n * 4); askWinding = alloc(n * 4); askAt = alloc(n * 12);
  // neighbours of every point
  ringFrom = alloc((nv + 2) * 4); int *all = alloc((nv + 2) * 4), *to = alloc(nF * 24), *at = alloc(nv * 4), out = 0; zero(all, (nv + 2) * 4); FOR(i, nF * 3) all[face[i] + 1] += 2; FOR(v, nv) all[v + 1] += all[v]; copy(at, all, nv * 4); FOR(f, nF) FOR(k, 3) { int a = face[f * 3 + k]; to[at[a]++] = face[f * 3 + (k + 1) % 3]; to[at[a]++] = face[f * 3 + (k + 2) % 3]; } ringTo = to;
  FOR(v, nv) { int first = out; for (int i = all[v]; i < all[v + 1]; i++) { int w = to[i], known = 0; for (int j = first; j < out; j++) known |= to[j] == w; if (!known) to[out++] = w; } ringFrom[v] = first; } ringFrom[nv] = out;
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
/** What the blended matrix b of a point takes to d. */
static inline V undo(const float *b, V d) { V c0 = v3(b[0], b[4], b[8]), c1 = v3(b[1], b[5], b[9]), c2 = v3(b[2], b[6], b[10]); float g0 = dot(c0, d), g1 = dot(c1, d), g2 = dot(c2, d), h = 1e-3f, xx = dot(c0, c0) + h, yy = dot(c1, c1) + h, zz = dot(c2, c2) + h, xy = dot(c0, c1), xz = dot(c0, c2), yz = dot(c1, c2), A = yy * zz - yz * yz, B = xz * yz - xy * zz, C = xy * yz - xz * yy, i = 1 / (xx * A + xy * B + xz * C);
  return mul(v3(A * g0 + B * g1 + C * g2, B * g0 + (xx * zz - xz * xz) * g1 + (xy * xz - xx * yz) * g2, C * g0 + (xy * xz - xx * yz) * g1 + (xx * yy - xy * xy) * g2), i); }
/** The body at rest that plain skinning would take to X. */
OUT("back") void back(const V *X, const float *blend, V *before) { FOR(u, n) { int v = used[u]; const float *b = blend + u * 12; before[v] = add(S[v], undo(b, sub(X[v], v3(b[3], b[7], b[11])))); } }
// What `settle` did to a picture is where the next one starts. It is kept as a shift of the body at rest, so it goes along with the limbs, and where skin
// no longer touches skin it fades.
static void resume(V *X, const float *blend, int fresh, float fade, float held) {
  FOR(u, n) { int v = used[u]; const float *b = blend + u * 12; unsettled[u] = X[v]; if (fresh) continue; V k = mul(kept[u], pressed[u] ? held : fade); X[v] = add(X[v], v3(b[0] * k.x + b[1] * k.y + b[2] * k.z, b[4] * k.x + b[5] * k.y + b[6] * k.z, b[8] * k.x + b[9] * k.y + b[10] * k.z)); }
}
OUT("keep") void keep(const V *X, const float *blend) { FOR(u, n) { kept[u] = undo(blend + u * 12, sub(X[used[u]], unsettled[u])); pressed[u] = touch[used[u]]; } }
OUT("normals") void normals(const V *X, V *out) { zero(out, nv * 12); FOR(f, nF) { int a = face[f * 3], b = face[f * 3 + 1], c = face[f * 3 + 2]; V m = cross(sub(X[b], X[a]), sub(X[c], X[a])); out[a] = add(out[a], m); out[b] = add(out[b], m); out[c] = add(out[c], m); } FOR(v, nv) out[v] = mul(out[v], 1 / (len(out[v]) + 1e-20f)); }

// ---------------------------------------------------------------- settle
/** Normals, areas, and the five volumes: elbows and knees as seen from the joint, and the rest. centre: 5 points. */
static inline void addFace(const V *X, const V *centre, int f, V *to, double *s) { int a = face[f * 3], b = face[f * 3 + 1], c = face[f * 3 + 2]; V m = cross(sub(X[b], X[a]), sub(X[c], X[a])); fn[f] = m; to[a] = add(to[a], m); to[b] = add(to[b], m); to[c] = add(to[c], m); s[4] += dot(m, sub(X[a], centre[4])); int k = limbFace[f]; if (k >= 0) s[k] += dot(m, sub(X[a], centre[k])); }
/** Before `remeasure` in a new pose. */
static void measureStill(const V *X, const V *centre) { zero(stillN, nv * 12); FOR(k, 5) stillVolume[k] = 0; int i = 0; FOR(f, nF) { if (i < movingFaces && movingFace[i] == f) i++; else addFace(X, centre, f, stillN, stillVolume); } }
static void remeasure(const V *X, const V *centre, float *volume) {
  double s[5]; FOR(k, 5) s[k] = stillVolume[k]; FOR(i, movingPoints) { int v = movingPoint[i]; N[v] = stillN[v]; } FOR(i, movingFaces) addFace(X, centre, movingFace[i], N, s);
  FOR(i, movingPoints) { int v = movingPoint[i]; float l = len(N[v]) + 1e-20f; N[v] = mul(N[v], 1 / l); area[v] = l / 6; } FOR(k, 5) volume[k] = s[k] / 6; volume[4] -= volume[0] + volume[1] + volume[2] + volume[3];
}
OUT("measure") void measure(const V *X, const V *centre, float *volume) { measureStill(X, centre); remeasure(X, centre, volume); }
static inline int within(int x, int a, int b) { return x < a ? a : x > b ? b : x; }
static V nearestOn(V p, V a, V b, V c, float *w) {
  V ab = sub(b, a), ac = sub(c, a), ap = sub(p, a); float d1 = dot(ab, ap), d2 = dot(ac, ap); if (d1 <= 0 && d2 <= 0) { w[0] = 1; w[1] = w[2] = 0; return a; } V bp = sub(p, b); float d3 = dot(ab, bp), d4 = dot(ac, bp); if (d3 >= 0 && d4 <= d3) { w[1] = 1; w[0] = w[2] = 0; return b; }
  float vc = d1 * d4 - d3 * d2; if (vc <= 0 && d1 >= 0 && d3 <= 0) { float t = d1 / (d1 - d3); w[0] = 1 - t; w[1] = t; w[2] = 0; return madd(a, ab, t); } V cp = sub(p, c); float d5 = dot(ab, cp), d6 = dot(ac, cp); if (d6 >= 0 && d5 <= d6) { w[2] = 1; w[0] = w[1] = 0; return c; }
  float vb = d5 * d2 - d1 * d6; if (vb <= 0 && d2 >= 0 && d6 <= 0) { float t = d2 / (d2 - d6); w[0] = 1 - t; w[1] = 0; w[2] = t; return madd(a, ac, t); } float va = d3 * d6 - d5 * d4; if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) { float t = (d4 - d3) / (d4 - d3 + d5 - d6); w[0] = 0; w[1] = 1 - t; w[2] = t; return madd(b, sub(c, b), t); }
  float i = 1 / (va + vb + vc), t = vb * i, s = vc * i; w[0] = 1 - t - s; w[1] = t; w[2] = s; return madd(madd(a, ab, t), ac, s);
}
#define ROW 0.008f
/** How often the skin goes round each of the `count` points of `askAt`, counted along x. The points wait in rows by height, and the triangles go past them. */
static void windings(const V *p, int count) {
  float ly = 9, hy = -9; FOR(i, count) { ly = low(ly, askAt[i].y); hy = high(hy, askAt[i].y); } FOR(r, ROWS) askRow[r] = -1; FOR(i, count) { int r = within((askAt[i].y - ly) / ROW, 0, ROWS - 1); askNext[i] = askRow[r]; askRow[r] = i; askWinding[i] = 0; }
  FOR(t, nF) {
    const int *f = face + t * 3; V a = p[f[0]], b = p[f[1]], c = p[f[2]]; float y0 = low(a.y, low(b.y, c.y)), y1 = high(a.y, high(b.y, c.y)); if (y1 < ly || y0 > hy) continue; float z0 = low(a.z, low(b.z, c.z)), z1 = high(a.z, high(b.z, c.z)); int r1 = within((y1 - ly) / ROW, 0, ROWS - 1);
    for (int r = within((y0 - ly) / ROW, 0, ROWS - 1); r <= r1; r++) for (int i = askRow[r]; i >= 0; i = askNext[i]) {
      V x = askAt[i]; if (x.z < z0 || x.z > z1 || x.y < y0 || x.y > y1) continue;
      double e0 = (double)(b.y - a.y) * (x.z - a.z) - (double)(b.z - a.z) * (x.y - a.y), e1 = (double)(c.y - b.y) * (x.z - b.z) - (double)(c.z - b.z) * (x.y - b.y), e2 = (double)(a.y - c.y) * (x.z - c.z) - (double)(a.z - c.z) * (x.y - c.y); if (!((e0 > 0 && e1 > 0 && e2 > 0) || (e0 < 0 && e1 < 0 && e2 < 0))) continue; double s = e0 + e1 + e2; if ((e1 * a.x + e2 * b.x + e0 * c.x) / s > x.x) askWinding[i] += s > 0 ? 1 : -1;
    }
  }
}
#define DEEP 0.036f
#define FACING 1.7214f
#define ALL(x) wasm_f32x4_splat(x)
#define L(a, i) wasm_v128_load((a) + (i))
#define DOT3(ax, ay, az, bx, by, bz) wasm_f32x4_add(wasm_f32x4_add(wasm_f32x4_mul(ax, bx), wasm_f32x4_mul(ay, by)), wasm_f32x4_mul(az, bz))
/** Which of the next four hold, as bits, when only `left` are left. */
#define FIRST(m, left) (wasm_i32x4_bitmask(m) & ((left) < 4 ? (1 << (left)) - 1 : 15))
/** Runs for every i in [from, to) for which `test`, which looks at four from i4 on, holds; LANE(i4) is i. */
#define FOR4(i4, from, to, test) for (int i4 = (from), i4##end = (to); i4 < i4##end; i4 += 4) for (int i4##bits = FIRST(test, i4##end - i4); i4##bits; i4##bits &= i4##bits - 1)
#define LANE(i4) (i4 + __builtin_ctz(i4##bits))
static void circle(float x, float *c, float *s) { float y = x * x; *c = 1 - y * (0.5f - y * (1 / 24.0f - y * (1 / 720.0f - y * (1 / 40320.0f - y / 3628800)))); *s = x * (1 - y * (1 / 6.0f - y * (1 / 120.0f - y * (1 / 5040.0f - y / 362880)))); }
static void ball(Balls *b, int i, V c, V m, float points, float tris, float pointCone, float triCone) {
  b->x[i] = c.x; b->y[i] = c.y; b->z[i] = c.z; b->mx[i] = m.x; b->my[i] = m.y; b->mz[i] = m.z; b->points[i] = points + 1e-5f; b->tris[i] = tris + 1e-5f; b->pointCone[i] = pointCone + 0.01f; b->triCone[i] = triCone + 0.01f;
  circle(FACING - b->pointCone[i], b->cosPoint + i, b->sinPoint + i); circle(low(b->triCone[i], 3.1416f), b->cosTri + i, b->sinTri + i);
}
/** Can triangles of ball p be near points of the balls q4 to q4 + 3 and face them? */
static inline v128_t meet(const Balls *b, int p, int q4, float most) {
  v128_t dx = wasm_f32x4_sub(L(b->x, q4), ALL(b->x[p])), dy = wasm_f32x4_sub(L(b->y, q4), ALL(b->y[p])), dz = wasm_f32x4_sub(L(b->z, q4), ALL(b->z[p])), r = wasm_f32x4_add(L(b->points, q4), ALL(b->tris[p] + most)), near = wasm_f32x4_le(DOT3(dx, dy, dz, dx, dy, dz), wasm_f32x4_mul(r, r)); if (!wasm_v128_any_true(near)) return near;
  v128_t left = wasm_f32x4_add(wasm_f32x4_add(wasm_f32x4_mul(L(b->cosPoint, q4), ALL(b->cosTri[p])), wasm_f32x4_mul(L(b->sinPoint, q4), ALL(b->sinTri[p]))), ALL(0.01f)) /* cosine of what is left of FACING after both cones */, turn = DOT3(L(b->mx, q4), L(b->my, q4), L(b->mz, q4), ALL(b->mx[p]), ALL(b->my[p]), ALL(b->mz[p]));
  return wasm_v128_and(near, wasm_v128_or(wasm_f32x4_le(turn, left), wasm_f32x4_ge(wasm_f32x4_add(L(b->pointCone, q4), ALL(b->triCone[p])), ALL(FACING))));
}
/** Can the triangles t4 to t4 + 3 be near points in a ball about (bx, by, bz) and face them? */
static inline v128_t reaches(int t4, v128_t bx, v128_t by, v128_t bz, v128_t ox, v128_t oy, v128_t oz, v128_t away, v128_t top, v128_t bottom, v128_t round) {
  v128_t ux = L(mx, t4), uy = L(my, t4), uz = L(mz, t4), ex = wasm_f32x4_sub(bx, L(ax, t4)), ey = wasm_f32x4_sub(by, L(ay, t4)), ez = wasm_f32x4_sub(bz, L(az, t4)), off = DOT3(ex, ey, ez, ux, uy, uz), rr = wasm_f32x4_add(L(wide, t4), round);
  return wasm_v128_and(wasm_v128_and(wasm_f32x4_le(DOT3(ox, oy, oz, ux, uy, uz), away), wasm_f32x4_le(DOT3(ex, ey, ez, ex, ey, ez), wasm_f32x4_mul(rr, rr))), wasm_v128_and(wasm_f32x4_le(off, top), wasm_f32x4_ge(off, bottom)));
}
/** Finds skin inside other skin; puts how far each point has to go into D. Returns the number of points more than 0.5 mm in; *deepest in metres. */
static int contacts(const V *X, float reach, float *deepest) {
  zero(D, nv * 12); zero(w1, nv * 4); zero(pushes, nv * 4); zero(touch, nv); *deepest = 0; const float most = reach + 0.008f;
  FOR(i, n) { int u = pointAt[i], v = used[u]; V x = X[v], m = N[v]; px[i] = x.x; py[i] = x.y; pz[i] = x.z; nx[i] = m.x; ny[i] = m.y; nz[i] = m.z; nearest[i] = most; nearTri[u] = -1; }
  FOR(p, patches) {
    int i0 = pointsFrom[p], i1 = pointsFrom[p + 1], t0 = trisFrom[p], t1 = trisFrom[p + 1]; V c = {0, 0, 0}, m = {0, 0, 0}; for (int i = i0; i < i1; i++) { c = add(c, v3(px[i], py[i], pz[i])); m = add(m, v3(nx[i], ny[i], nz[i])); } c = mul(c, 1.0f / (i1 - i0)); m = mul(m, 1 / (len(m) + 1e-9f));
    float far = 0, least = 1; for (int i = i0; i < i1; i++) { V d = sub(v3(px[i], py[i], pz[i]), c); far = high(far, dot(d, d)); least = low(least, m.x * nx[i] + m.y * ny[i] + m.z * nz[i]); } float cone = angle(least), wideFar = 0, wideLeast = 1;
    for (int i = t0; i < t1; i++) { int t = triAt[i]; const int *f = face + t * 3; V a = X[f[0]], ab = sub(X[f[1]], a), ac = sub(X[f[2]], a), w = fn[t] = mul(fn[t], 1 / (len(fn[t]) + 1e-20f)); float e = root(high(dot(ab, ab), dot(ac, ac))); ax[i] = a.x; ay[i] = a.y; az[i] = a.z; mx[i] = w.x; my[i] = w.y; mz[i] = w.z; wide[i] = e; wideFar = high(wideFar, len(sub(a, c)) + e); wideLeast = low(wideLeast, dot(w, m)); }
    ball(&P, p, c, m, root(far), wideFar, cone, angle(wideLeast));
  }
  FOR(g, areas) {
    int p0 = patchFrom[g], p1 = patchFrom[g + 1]; V c = {0, 0, 0}, m = {0, 0, 0}; for (int p = p0; p < p1; p++) { c = add(c, v3(P.x[p], P.y[p], P.z[p])); m = add(m, v3(P.mx[p], P.my[p], P.mz[p])); } c = mul(c, 1.0f / (p1 - p0)); m = mul(m, 1 / (len(m) + 1e-9f));
    float far = 0, wideFar = 0, cone = 0, triCone = 0; for (int p = p0; p < p1; p++) { float d = len(sub(v3(P.x[p], P.y[p], P.z[p]), c)), e = angle(m.x * P.mx[p] + m.y * P.my[p] + m.z * P.mz[p]); far = high(far, d + P.points[p]); wideFar = high(wideFar, d + P.tris[p]); cone = high(cone, e + P.pointCone[p]); triCone = high(triCone, e + P.triCone[p]); } ball(&A, g, c, m, far, wideFar, cone, triCone);
  }
  // Triangles against points: first areas as balls with a cone of normals, then patches, then triangle by triangle, then point by point.
  const v128_t facing = wasm_f32x4_splat(-0.15f), above = wasm_f32x4_splat(0.005f + 1e-6f), eps = wasm_f32x4_splat(1e-6f);
  FOR(g, areas) FOR4(g4, 0, areas, meet(&A, g, g4, most)) {
    int h = LANE(g4); for (int p = patchFrom[g]; p < patchFrom[g + 1]; p++) { int t0 = trisFrom[p], t1 = trisFrom[p + 1]; if (t0 == t1) continue; FOR4(q4, patchFrom[h], patchFrom[h + 1], meet(&P, p, q4, most)) {
      int q = LANE(q4), i0 = pointsFrom[q], i1 = pointsFrom[q + 1]; float size = P.points[q]; const v128_t bx = ALL(P.x[q]), by = ALL(P.y[q]), bz = ALL(P.z[q]), ox = ALL(P.mx[q]), oy = ALL(P.my[q]), oz = ALL(P.mz[q]), away = ALL(P.pointCone[q] >= FACING ? 2 : P.cosPoint[q] + 1e-3f), top = ALL(size + 0.005f), bottom = ALL(-size - most), round = ALL(size + most);
      FOR4(t4, t0, t1, reaches(t4, bx, by, bz, ox, oy, oz, away, top, bottom, round)) {
        int t = triAt[LANE(t4)]; const int *f = face + t * 3; V a = X[f[0]], b = X[f[1]], c = X[f[2]], m = fn[t]; const v128_t wx = ALL(m.x), wy = ALL(m.y), wz = ALL(m.z), at = ALL(dot(a, m));
        for (int i = i0; i < i1; i += 4) {
          v128_t h = wasm_f32x4_sub(DOT3(wx, wy, wz, L(px, i), L(py, i), L(pz, i)), at);
          for (int hits = FIRST(wasm_v128_and(wasm_v128_and(wasm_f32x4_le(DOT3(wx, wy, wz, L(nx, i), L(ny, i), L(nz, i)), facing), wasm_f32x4_le(h, above)), wasm_f32x4_le(wasm_f32x4_abs(h), wasm_f32x4_add(L(nearest, i), eps))), i1 - i); hits; hits &= hits - 1) {
            int j = i + __builtin_ctz(hits), u = pointAt[j], v = used[u]; if (f[0] == v || f[1] == v || f[2] == v) continue; V x = X[v]; float s = dot(sub(x, a), m); if (s > 0.005f || s < -DEEP) continue; float w[3]; V d = sub(x, nearestOn(x, a, b, c, w)); float l = len(d); if (l > nearest[j] || (l == nearest[j] && t < nearTri[u])) continue; s = dot(d, m); if (s > 0.0015f) continue;
            nearest[j] = l; nearTri[u] = t; float *k = nearAt + u * 4; copy(k, w, 12); k[3] = s < 0 ? -l : l; nearWay[u] = l > 2e-4f ? mul(d, 1 / k[3]) : m;
          }
        }
      }
    } }
  }
  int bad = 0, ask = 0; FOR(u, n) if (nearTri[u] >= 0) { asks[u] = -1; if (nearAt[u * 4 + 3] < -5e-5f) { asks[u] = ask; askAt[ask++] = madd(X[used[u]], N[used[u]], 1e-4f); } } if (ask) windings(X, ask);
  FOR(u, n) {
    if (nearTri[u] < 0 || (asks[u] >= 0 && !askWinding[asks[u]])) continue; int v = used[u]; const int *f = face + nearTri[u] * 3; const float *w = nearAt + u * 4; float gap = w[3]; V way = nearWay[u]; touch[v] = 1; FOR(c, 3) touch[f[c]] = 1; if (gap >= -2e-4f) continue; if (gap < -5e-4f) bad++; if (-gap > *deepest) *deepest = -gap;
    float s = low(-gap, 0.012f) * 0.5f; D[v] = madd(D[v], way, s); pushes[v] += 1; w1[v] = 1; FOR(c, 3) { D[f[c]] = madd(D[f[c]], way, -s * w[c]); pushes[f[c]] += w[c]; if (w[c] > 0.1f) w1[f[c]] = 1; }
  }
  FOR(v, nv) if (pushes[v] > 1) D[v] = mul(D[v], 1 / pushes[v]); // pushed by many: their mean, not their sum
  return bad;
}
/** Skin crumpled at the bottom of a fold: a face that looks the other way from its own corner. Marked for evening out. */
static int crumpled(void) { int c = 0; FOR(i, movingFaces) { int f = movingFace[i]; FOR(k, 3) { int v = face[f * 3 + k], u = slot[v]; if (u < 0 || !freeAt[u]) continue; V m = fn[f]; float d = dot(m, N[v]); if (d < 0.08f * len(m)) { if (w1[v] != 1) c++; w1[v] = 1; } } } return c; }
/** How far the skin round a point lies out from it along `along`: above 0 it sits in a hollow. */
static inline float bowOf(const V *X, int v, V along) { int a = ringFrom[v], b = ringFrom[v + 1]; V m = {0, 0, 0}; for (int i = a; i < b; i++) m = add(m, sub(X[ringTo[i]], X[v])); return dot(m, along); }
static void smoothWays(void) { copy(way, N, nv * 12); FOR(t, 3) { copy(E_, way, nv * 12); FOR(u, n) { int v = used[u]; V m = mul(E_[v], 0.5f); for (int i = ringFrom[v]; i < ringFrom[v + 1]; i++) m = add(m, E_[ringTo[i]]); way[v] = mul(m, 1 / (len(m) + 1e-9f)); } } }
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
 *  and last how much of it the trunk sees to itself. on: X goes on from the picture before, see `resume`. Returns contacts left, deepest (m), rounds. */
OUT("settle") float *settle(V *X, const V *centre, const float *goal, const float *act, int rounds, int live, const float *blend, float fade, float held) {
  float V_[5], give[9], room[9]; int bad = 0, r = 0, flat = 0, on = live == 2; if (!on) report[1] = 0; zero(touch, nv); measureStill(X, centre); remeasure(X, centre, V_); taut(X, 80);
  if (live) { resume(X, blend, !on, fade, held); if (on) { remeasure(X, centre, V_); taut(X, 6); } }
  for (; r < rounds; r++) {
    // the volume that comes back must not bring the hollows along; it does so early, and later on this would only disturb the contacts
    remeasure(X, centre, V_); if (r && r < 8) { taut(X, 6); remeasure(X, centre, V_); }
    float deepest; bad = contacts(X, (r < 2 && !on) || report[1] > 0.007f ? 0.028f : 0.012f, &deepest); report[1] = deepest; flat = crumpled(); float off = 0; FOR(k, 5) { float e = goal[k] - V_[k] + (k < 4 ? act[k] * (goal[4] - V_[4]) : 0); if (k == 4) e *= act[9]; off = high(off, e < 0 ? -e : e); } if (bad <= 0 && !flat && off < 1e-5f && r) break;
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
