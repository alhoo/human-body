// How flesh folds when a joint bends: the resting balance of an elastic body whose bones have been moved.
//
//   clang -O3 -ffast-math -fno-finite-math-only -mcpu=native -fblocks bend.c -framework Accelerate -o bend
//   bend solve scene.bin out.bin     skin in every pose (float32 x, y, z of each vertex)
//   bend check mesh.bin              volume and self-overlap of given poses, one line of JSON each
//
// Tissue: stable Neo-Hookean tetrahedra as in ../dance/nedo.c. Muscles shorten along their fibres and thicken across them by what the
// moved bones ask. Skin that meets skin is held apart by springs between a point and the triangle it would pass. Every pose is walked to
// from rest in small steps, so a forearm meets the upper arm from the right side. Poses run side by side, one to a core.
#include <dispatch/dispatch.h>
#include <mach/mach_time.h>
#include <math.h>
#include <stdint.h>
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
static void *get(const char *name, int *n) { for (int i = 0; i < blockCount; i++) if (!strncmp(blocks[i].name, name, 24)) { if (n) *n = (int)blocks[i].n; return blocks[i].data; } fprintf(stderr, "missing block %s\n", name); exit(1); }
static float param(const char *name) { char s[40]; snprintf(s, 40, "bend_%s", name); const char *e = getenv(s); return e ? atof(e) : ((float *)get(name, NULL))[0]; }
static double now(void) { static mach_timebase_info_data_t t; if (!t.denom) mach_timebase_info(&t); return mach_absolute_time() * 1e-9 * t.numer / t.denom; }

typedef struct { float x, y, z; } V;
static inline V v3(float x, float y, float z) { return (V){x, y, z}; }
static inline V add(V a, V b) { return v3(a.x + b.x, a.y + b.y, a.z + b.z); }
static inline V sub(V a, V b) { return v3(a.x - b.x, a.y - b.y, a.z - b.z); }
static inline V mul(V a, float s) { return v3(a.x * s, a.y * s, a.z * s); }
static inline V madd(V a, V b, float s) { return v3(a.x + b.x * s, a.y + b.y * s, a.z + b.z * s); }
static inline float dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline V cross(V a, V b) { return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
static inline float len(V a) { return sqrtf(dot(a, a)); }
static inline V unit(V a) { float l = len(a); return l > 1e-12f ? mul(a, 1 / l) : v3(0, 0, 0); }
static inline V moved(const float *m, V p) { return v3(m[0] * p.x + m[1] * p.y + m[2] * p.z + m[3], m[4] * p.x + m[5] * p.y + m[6] * p.z + m[7], m[8] * p.x + m[9] * p.y + m[10] * p.z + m[11]); }
static V closestOnTriangle(V p, V a, V b, V c, float *w) {
  V ab = sub(b, a), ac = sub(c, a), n = cross(ab, ac); float A = dot(n, n); if (A > 0) { float v = dot(cross(sub(p, a), ac), n) / A, u = dot(cross(ab, sub(p, a)), n) / A, t = 1 - v - u; if (v >= 0 && u >= 0 && t >= 0) { w[0] = t; w[1] = v; w[2] = u; return add(a, add(mul(ab, v), mul(ac, u))); } }
  V q[3] = {a, b, c}, best = a; float d = dot(sub(p, a), sub(p, a)); w[0] = 1; w[1] = w[2] = 0; for (int i = 0; i < 3; i++) { int j = (i + 1) % 3; V e = sub(q[j], q[i]); float l = dot(e, e), t = l > 0 ? dot(sub(p, q[i]), e) / l : 0; t = t < 0 ? 0 : t > 1 ? 1 : t; V o = madd(q[i], e, t); float f = dot(sub(p, o), sub(p, o)); if (f < d) { d = f; best = o; w[0] = w[1] = w[2] = 0; w[i] = 1 - t; w[j] = t; } } return best;
}
// the same for four at a time
typedef float F4 __attribute__((ext_vector_type(4))); typedef int I4 __attribute__((ext_vector_type(4))); typedef struct { F4 x, y, z; } Q;
static inline Q qadd(Q a, Q b) { return (Q){a.x + b.x, a.y + b.y, a.z + b.z}; }
static inline Q qsub(Q a, Q b) { return (Q){a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline Q qmul(Q a, F4 s) { return (Q){a.x * s, a.y * s, a.z * s}; }
static inline Q qmadd(Q a, Q b, F4 s) { return (Q){a.x + b.x * s, a.y + b.y * s, a.z + b.z * s}; }
static inline F4 qdot(Q a, Q b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline Q qcross(Q a, Q b) { return (Q){a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
static inline F4 pick(I4 c, F4 a, F4 b) { return (F4)(((I4)a & c) | ((I4)b & ~c)); }
static inline F4 fmax4(F4 a, F4 b) { return pick(a > b, a, b); }
static inline Q take(const V *p, const int *i) { return (Q){(F4){p[i[0]].x, p[i[1]].x, p[i[2]].x, p[i[3]].x}, (F4){p[i[0]].y, p[i[1]].y, p[i[2]].y, p[i[3]].y}, (F4){p[i[0]].z, p[i[1]].z, p[i[2]].z, p[i[3]].z}}; }
static inline void give(V *p, const int *i, Q v) { for (int k = 0; k < 4; k++) { V *o = p + i[k]; o->x += v.x[k]; o->y += v.y[k]; o->z += v.z[k]; } }
typedef struct { int i[4][4]; F4 W; } Four; // corners of four tetrahedra, and their firmness times volume
typedef struct { float cell; int size, *start, *item, cap; } Grid;
static inline uint32_t hashOf(int x, int y, int z, int size) { return (((uint32_t)x * 73856093u) ^ ((uint32_t)y * 19349663u) ^ ((uint32_t)z * 83492791u)) & (size - 1); }

// ---------------------------------------------------------------------------- skin
typedef struct { int n, nF, nAll, *face, *all, *part; V *rest, *nRest; float *area; } Skin; // part: 0 left out (head, hands, feet); faces kept only if all their corners take part
static Skin skin;
static void normals(int n, int nF, const int *f, const V *p, V *out, float *area) {
  memset(out, 0, n * 12); if (area) memset(area, 0, n * 4);
  for (int i = 0; i < nF; i++) { V c = cross(sub(p[f[i * 3 + 1]], p[f[i * 3]]), sub(p[f[i * 3 + 2]], p[f[i * 3]])); float a = len(c) / 6; for (int k = 0; k < 3; k++) { out[f[i * 3 + k]] = add(out[f[i * 3 + k]], c); if (area) area[f[i * 3 + k]] += a; } }
  for (int i = 0; i < n; i++) out[i] = unit(out[i]);
}
static void readSkin(void) {
  int n3, f3; skin.rest = get("skinRest", &n3); skin.n = n3 / 3; int *all = get("skinFaces", &f3); skin.all = all; skin.nAll = f3 / 3; skin.part = get("skinPart", NULL); skin.face = malloc(f3 * 4); skin.nRest = malloc(n3 * 4); skin.area = malloc(skin.n * 4);
  normals(skin.n, f3 / 3, all, skin.rest, skin.nRest, skin.area); for (int i = 0; i < f3 / 3; i++) if (skin.part[all[i * 3]] && skin.part[all[i * 3 + 1]] && skin.part[all[i * 3 + 2]]) { memcpy(skin.face + skin.nF * 3, all + i * 3, 12); skin.nF++; }
}
#define DEEP 0.026f  // a point farther behind a triangle than this belongs to the other side of the same limb
static float FIRMLY = 0.02f; // a spring between skins stops growing stronger here
typedef struct { int v, t; float w[3], k; V n; float gap; } Touch;
typedef struct { float y, z; int ny, nz, *start, *item, cap; } Rays; // triangles by where they lie seen from the side
typedef struct { Grid g; Rays r; V *n, *fn; Touch *c; int count, cap; } Contact;
#define RAY 0.008f
static void sideGrid(Rays *g, const V *p) {
  float ly = 9, hy = -9, lz = 9, hz = -9; for (int i = 0; i < skin.n; i++) { ly = fminf(ly, p[i].y); hy = fmaxf(hy, p[i].y); lz = fminf(lz, p[i].z); hz = fmaxf(hz, p[i].z); } g->y = ly - RAY; g->z = lz - RAY; g->ny = (hy - ly) / RAY + 3; g->nz = (hz - lz) / RAY + 3; free(g->start); int n = g->ny * g->nz, total = 0; g->start = calloc(n + 1, 4);
  for (int pass = 0; pass < 2; pass++) { for (int i = 0; i < skin.nAll; i++) { const int *f = skin.all + i * 3; V a = p[f[0]], b = p[f[1]], c = p[f[2]]; int y0 = (fminf(a.y, fminf(b.y, c.y)) - g->y) / RAY, y1 = (fmaxf(a.y, fmaxf(b.y, c.y)) - g->y) / RAY, z0 = (fminf(a.z, fminf(b.z, c.z)) - g->z) / RAY, z1 = (fmaxf(a.z, fmaxf(b.z, c.z)) - g->z) / RAY; for (int y = y0; y <= y1; y++) for (int z = z0; z <= z1; z++) { int h = y * g->nz + z; if (!pass) { g->start[h]++; total++; } else g->item[--g->start[h]] = i; } }
    if (!pass) { if (total > g->cap) { g->cap = total * 3 / 2; free(g->item); g->item = malloc(g->cap * 4); } int s = 0; for (int h = 0; h <= n; h++) { s += g->start[h]; g->start[h] = s; } } }
}
/** How many times the surface goes round the point: 0 outside, 1 inside, 2 where two parts of the body overlap. */
static int winding(const Rays *g, const V *p, V x) {
  int y = (x.y - g->y) / RAY, z = (x.z - g->z) / RAY, w = 0; if (x.y < g->y || x.z < g->z || y >= g->ny || z >= g->nz) return 0; int h = y * g->nz + z;
  for (int i = g->start[h]; i < g->start[h + 1]; i++) { const int *f = skin.all + g->item[i] * 3; V a = p[f[0]], b = p[f[1]], c = p[f[2]]; double e0 = (double)(b.y - a.y) * (x.z - a.z) - (double)(b.z - a.z) * (x.y - a.y), e1 = (double)(c.y - b.y) * (x.z - b.z) - (double)(c.z - b.z) * (x.y - b.y), e2 = (double)(a.y - c.y) * (x.z - c.z) - (double)(a.z - c.z) * (x.y - c.y);
    if (!((e0 > 0 && e1 > 0 && e2 > 0) || (e0 < 0 && e1 < 0 && e2 < 0))) continue; double s = e0 + e1 + e2, at = (e1 * a.x + e2 * b.x + e0 * c.x) / s; if (at > x.x) w += s > 0 ? 1 : -1; }
  return w;
}
static void gridTriangles(Grid *g, const V *p, float reach) {
  if (!g->start) { g->cell = 0.016f; g->size = 1 << 16; g->start = malloc((g->size + 1) * 4); } memset(g->start, 0, (g->size + 1) * 4); float k = 1 / g->cell; int total = 0;
  for (int pass = 0; pass < 2; pass++) { for (int i = 0; i < skin.nF; i++) { const int *f = skin.face + i * 3; V a = p[f[0]], b = p[f[1]], c = p[f[2]]; float lx = fminf(a.x, fminf(b.x, c.x)) - reach, hx = fmaxf(a.x, fmaxf(b.x, c.x)) + reach, ly = fminf(a.y, fminf(b.y, c.y)) - reach, hy = fmaxf(a.y, fmaxf(b.y, c.y)) + reach, lz = fminf(a.z, fminf(b.z, c.z)) - reach, hz = fmaxf(a.z, fmaxf(b.z, c.z)) + reach;
      for (int x = floorf(lx * k); x <= floorf(hx * k); x++) for (int y = floorf(ly * k); y <= floorf(hy * k); y++) for (int z = floorf(lz * k); z <= floorf(hz * k); z++) { uint32_t h = hashOf(x, y, z, g->size); if (!pass) { g->start[h]++; total++; } else g->item[--g->start[h]] = i; } }
    if (!pass) { if (total > g->cap) { g->cap = total * 3 / 2; free(g->item); g->item = malloc(g->cap * 4); } int s = 0; for (int h = 0; h <= g->size; h++) { s += g->start[h]; g->start[h] = s; } } }
}
/** Nearest triangle that faces the point's own skin; signed distance (negative: the point is inside), 9 if none. */
static float facing(const Contact *q, const V *p, int v, float above, int *tri, float *w, V *way) {
  const Grid *g = &q->g; float k = 1 / g->cell, best = 1; V x = p[v], nv = q->n[v]; uint32_t h = hashOf(floorf(x.x * k), floorf(x.y * k), floorf(x.z * k), g->size); float sign = 9;
  for (int i = g->start[h]; i < g->start[h + 1]; i++) { int t = g->item[i]; const int *f = skin.face + t * 3; V n = q->fn[t]; if (dot(n, nv) > -0.15f) continue; if (f[0] == v || f[1] == v || f[2] == v) continue; float side = dot(sub(x, p[f[0]]), n); if (side > above + 0.004f || side < -DEEP) continue;
    float u[3]; V o = closestOnTriangle(x, p[f[0]], p[f[1]], p[f[2]], u), d = sub(x, o); float l = len(d); if (l >= best) continue; float s = dot(d, n); if (l > DEEP || s > above) continue;
    best = l; *tri = t; memcpy(w, u, 12); sign = s < 0 ? -l : l; *way = l > 2e-4f ? mul(d, 1 / sign) : n; }
  if (sign < -5e-5f && !winding(&q->r, p, madd(x, nv, 1e-4f))) return 9; // behind a triangle, but not inside any flesh
  return sign;
}
static void prepare(Contact *q, const V *p, float reach) { if (!q->n) { q->n = malloc(skin.n * 12); q->fn = malloc(skin.nF * 12); } normals(skin.n, skin.nF, skin.face, p, q->n, NULL); for (int i = 0; i < skin.nF; i++) { const int *f = skin.face + i * 3; q->fn[i] = unit(cross(sub(p[f[1]], p[f[0]]), sub(p[f[2]], p[f[0]]))); } gridTriangles(&q->g, p, reach); sideGrid(&q->r, p); }

// ---------------------------------------------------------------------------- tidy
static int *ringStart, *ringNext;
static int byValue(const void *a, const void *b) { return *(int *)a - *(int *)b; }
static void buildRings(void) {
  int n = skin.n; ringStart = calloc(n + 2, 4); for (int i = 0; i < skin.nAll * 3; i++) ringStart[skin.all[i] + 1] += 2; for (int i = 0; i < n; i++) ringStart[i + 1] += ringStart[i]; int *at = malloc(n * 4), *all = malloc(ringStart[n] * 4); memcpy(at, ringStart, n * 4);
  for (int i = 0; i < skin.nAll; i++) for (int k = 0; k < 3; k++) { int a = skin.all[i * 3 + k]; all[at[a]++] = skin.all[i * 3 + (k + 1) % 3]; all[at[a]++] = skin.all[i * 3 + (k + 2) % 3]; }
  ringNext = malloc(ringStart[n] * 4); int o = 0, from = 0; for (int v = 0; v < n; v++) { int to = ringStart[v + 1]; qsort(all + from, to - from, 4, byValue); ringStart[v] = o; for (int i = from; i < to; i++) if (i == from || all[i] != all[i - 1]) ringNext[o++] = all[i]; from = to; } ringStart[n] = o; free(at); free(all);
}
/** Skin that got crossed at the tip of a fold is drawn out of it: pushed back to where the two sides meet, then evened out with its neighbours. Returns the rounds used. */
static int untangle(V *p, Contact *q, int rounds) {
  int n = skin.n, round = 0; V *to = malloc(n * 12); float *w = malloc(n * 4), *w2 = malloc(n * 4);
  for (; round < rounds; round++) {
    prepare(q, p, 0.012f); int bad = 0; memset(w, 0, n * 4); memcpy(to, p, n * 12);
    for (int v = 0; v < n; v++) if (skin.part[v]) { int t = 0; V way; float u[3], d = facing(q, p, v, 0.001f, &t, u, &way); if (d >= -2e-4f) continue; if (d < -5e-4f) bad++; float s = fminf(-d, 0.004f) * 0.5f; to[v] = madd(to[v], way, s); w[v] = 1; for (int k = 0; k < 3; k++) { int c = skin.face[t * 3 + k]; to[c] = madd(to[c], way, -s * u[k]); if (u[k] > 0.1f) w[c] = 1; } }
    if (!bad) break; memcpy(p, to, n * 12);
    for (int spread = 0; spread < 2; spread++) { memcpy(w2, w, n * 4); for (int v = 0; v < n; v++) if (skin.part[v]) for (int k = ringStart[v]; k < ringStart[v + 1]; k++) if (w[ringNext[k]] * 0.6f > w2[v]) w2[v] = w[ringNext[k]] * 0.6f; memcpy(w, w2, n * 4); }
    for (int v = 0; v < n; v++) if (w[v] > 0 && skin.part[v]) { V m = {0, 0, 0}; int c = ringStart[v + 1] - ringStart[v]; for (int k = ringStart[v]; k < ringStart[v + 1]; k++) m = add(m, p[ringNext[k]]); m = mul(m, 1.0f / c); to[v] = madd(p[v], sub(m, p[v]), 0.5f * w[v]); } else to[v] = p[v];
    memcpy(p, to, n * 12);
  }
  free(to); free(w); free(w2); return round;
}
/** The correction to plain skinning, evened out over neighbours: the cells of the lattice are coarser than the skin. */
static void even(V *p, const V *plain, int times) {
  int n = skin.n; V *d = malloc(n * 12), *e = malloc(n * 12); for (int v = 0; v < n; v++) d[v] = sub(p[v], plain[v]);
  for (int i = 0; i < times * 2; i++) { float k_ = i & 1 ? -0.53f : 0.5f; for (int v = 0; v < n; v++) { if (!skin.part[v]) { e[v] = v3(0, 0, 0); continue; } V m = {0, 0, 0}; int c = ringStart[v + 1] - ringStart[v]; for (int k = ringStart[v]; k < ringStart[v + 1]; k++) m = add(m, d[ringNext[k]]); e[v] = madd(d[v], sub(mul(m, 1.0f / c), d[v]), k_); } V *t = d; d = e; e = t; } // every second round gives back what the first one shrank
  for (int v = 0; v < n; v++) p[v] = add(plain[v], d[v]); free(d); free(e);
}

// ---------------------------------------------------------------------------- solve
/** Joint whose flesh a point belongs to, -1 if none; `r`: how far out it is, 0 to 1. */
static int regionOf(V p, const V *joints, const float *reach, int n, float *r) { int best = -1; *r = 1; for (int k = 0; k < n; k++) { float d = len(sub(p, joints[k])) / reach[k]; if (d < *r) { *r = d; best = k; } } return best; }
#define FORM(f, a, b, c, m) f[0] = qadd(qadd(qmul(a, m[0].x), qmul(b, m[1].x)), qmul(c, m[2].x)); f[1] = qadd(qadd(qmul(a, m[0].y), qmul(b, m[1].y)), qmul(c, m[2].y)); f[2] = qadd(qadd(qmul(a, m[0].z), qmul(b, m[1].z)), qmul(c, m[2].z));
#define SPREAD(h, s_, m, w) for (int j = 0; j < 3; j++) h[j] = qmul(qadd(qadd(qmul(s_[0], m[j].x), qmul(s_[1], m[j].y)), qmul(s_[2], m[j].z)), w);
static void solve(const char *outPath) {
  if (getenv("FIRM")) FIRMLY = atof(getenv("FIRM")); readSkin(); int n3, T4, h4; V *rest = get("nodeRest", &n3); int N = n3 / 3, *tets = get("tets", &T4), T = T4 / 4, per = (int)param("nodePer"), bones = (int)param("bones"), steps = (int)param("steps"), holds = (int)param("holds"), muscles = (int)param("muscles"); float *mass = get("nodeMass", NULL), *tie = get("nodeHold", NULL), *E = get("tetE", NULL), *vol = get("tetVol", NULL), *nw = get("nodeWeight", NULL); int *pin = get("nodePin", NULL), *ni = get("nodeBone", NULL), *tm = get("tetMuscle", NULL), *cell = get("skinCell", NULL); V *fibre = get("tetFibre", NULL); float *share = get("skinShare", NULL), *keys = get("keys", &h4), *lambda = get("muscleLength", NULL);
  int regions = (int)param("regions"); V *joints = get("regionAt", NULL); float *reach = get("regionReach", NULL); buildRings(); V *plain = get("plain", NULL); int poses = h4 / (steps * bones * 12); float nu = param("poisson"), dt = param("dt"), r = param("contactRadius"), kc = param("contactStiffness"), tol = param("tolerance"), a_ = 1 / (2 * (1 + nu)), l_ = nu / ((1 + nu) * (1 - 2 * nu)) + a_;
  { int k = 0; for (int t = 0; t < T; t++) { int *q = tets + t * 4; if (pin[q[0]] && pin[q[1]] && pin[q[2]] && pin[q[3]]) continue; memmove(tets + k * 4, q, 16); E[k] = E[t]; vol[k] = vol[t]; tm[k] = tm[t]; fibre[k] = fibre[t]; k++; } T = k & ~3; } // a few of the last ones are dropped to have full fours
  float *Dm = malloc(T * 36), *W = malloc(T * 4); for (int t = 0; t < T; t++) { int *q = tets + t * 4; V a = sub(rest[q[1]], rest[q[0]]), b = sub(rest[q[2]], rest[q[0]]), c = sub(rest[q[3]], rest[q[0]]); float d = dot(a, cross(b, c)); V r0 = mul(cross(b, c), 1 / d), r1 = mul(cross(c, a), 1 / d), r2 = mul(cross(a, b), 1 / d); float *m = Dm + t * 9; m[0] = r0.x; m[1] = r0.y; m[2] = r0.z; m[3] = r1.x; m[4] = r1.y; m[5] = r1.z; m[6] = r2.x; m[7] = r2.y; m[8] = r2.z; W[t] = E[t] * vol[t]; if (d <= 0) { fprintf(stderr, "tet %d is inside out\n", t); exit(1); } }
  int B4 = T / 4; Four *four = aligned_alloc(16, sizeof(Four) * B4); for (int b = 0; b < B4; b++) for (int k = 0; k < 4; k++) { for (int c = 0; c < 4; c++) four[b].i[c][k] = tets[(b * 4 + k) * 4 + c]; four[b].W[k] = W[b * 4 + k]; }
  float *result = malloc((size_t)poses * skin.n * 12); double began = now(); char **line = calloc(poses, sizeof(char *)); const int only = getenv("bend_only") ? atoi(getenv("bend_only")) : -1; __block int finished = 0;
  dispatch_apply(poses, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t pose) {
    if (only >= 0 && (int)pose != only) return; double t0 = now(); size_t nb = (size_t)N * 12; V *x = malloc(nb), *xk = malloc(nb), *xn = malloc(nb), *inert = malloc(nb), *g = malloc(nb), *res = malloc(nb), *p = malloc(nb), *z = malloc(nb), *Ap = malloc(nb), *dx = malloc(nb), *S = malloc(skin.n * 12), *Sn = malloc(skin.n * 12); Q *F = aligned_alloc(16, sizeof(Q) * 3 * B4), *C = aligned_alloc(16, sizeof(Q) * 3 * B4), *B = aligned_alloc(16, sizeof(Q) * 3 * B4); F4 *Ph = aligned_alloc(16, 16 * B4); float *Pi = malloc((size_t)N * 24); Contact q = {0}; float reg = 1 / (dt * dt); long its = 0, newtons = 0; double last = 0, moved_ = 0; memcpy(x, rest, nb); memcpy(xk, rest, nb);
    for (int s = 0; s < steps + holds; s++) {
      int k = s < steps ? s : steps - 1; const float *M = keys + ((size_t)pose * steps + k) * bones * 12, *lam = lambda + ((size_t)pose * steps + k) * muscles;
      for (int i = 0; i < N; i++) { V o = {0, 0, 0}; for (int j = i * per; j < (i + 1) * per; j++) if (nw[j] > 0) o = madd(o, moved(M + ni[j] * 12, rest[i]), nw[j]); xn[i] = o; inert[i] = pin[i] ? o : add(x[i], sub(o, xk[i])); }
      for (int t = 0; t < T; t++) { const float *m = Dm + t * 9; Q *b = B + (t >> 2) * 3; float l = tm[t] >= 0 ? lam[tm[t]] : 1, c = sqrtf(l), d = 1 / l - c; V f = fibre[t]; for (int j = 0; j < 3; j++) { V w = v3(m[j * 3], m[j * 3 + 1], m[j * 3 + 2]), o = l == 1 ? w : madd(mul(w, c), f, d * dot(w, f)); b[j].x[t & 3] = o.x; b[j].y[t & 3] = o.y; b[j].z[t & 3] = o.z; } }
      memcpy(x, inert, nb); int most = s < steps ? 3 : 12;
      for (int newton = 0; newton < most; newton++) {
        // elastic forces
        memset(g, 0, nb); for (int t = 0; t < B4; t++) { const Four *q4 = four + t; const Q *m = B + t * 3; Q o = take(x, q4->i[0]), a = qsub(take(x, q4->i[1]), o), b = qsub(take(x, q4->i[2]), o), c = qsub(take(x, q4->i[3]), o), *f = F + t * 3, *e = C + t * 3; FORM(f, a, b, c, m) e[0] = qcross(f[1], f[2]); e[1] = qcross(f[2], f[0]); e[2] = qcross(f[0], f[1]);
          F4 J = qdot(f[0], e[0]), P = l_ * (J - 1) - a_, p00 = qdot(f[0], f[0]), p11 = qdot(f[1], f[1]), p22 = qdot(f[2], f[2]), p01 = fmax4(qdot(f[0], f[1]), -qdot(f[0], f[1])), p02 = fmax4(qdot(f[0], f[2]), -qdot(f[0], f[2])), p12 = fmax4(qdot(f[1], f[2]), -qdot(f[1], f[2])), big = fmax4(p00 + p01 + p02, fmax4(p01 + p11 + p12, p02 + p12 + p22)), top; for (int k = 0; k < 4; k++) top[k] = a_ / sqrtf(big[k]); Ph[t] = pick(P < -top, -top, pick(P > top, top, P)); // the second derivative is kept convex
          Q s_[3], h[3]; for (int j = 0; j < 3; j++) s_[j] = qmadd(qmul(f[j], a_), e[j], P); SPREAD(h, s_, m, q4->W) give(g, q4->i[1], h[0]); give(g, q4->i[2], h[1]); give(g, q4->i[3], h[2]); give(g, q4->i[0], qmul(qadd(h[0], qadd(h[1], h[2])), -1)); }
        for (int i = 0; i < N; i++) if (!pin[i]) { g[i] = madd(madd(g[i], sub(x[i], inert[i]), mass[i] * reg), sub(x[i], xn[i]), tie[i]); }
        // skin on skin
        for (int v = 0; v < skin.n; v++) { V o = {0, 0, 0}; for (int j = v * 8; j < v * 8 + 8; j++) o = madd(o, x[cell[j]], share[j]); S[v] = o; }
        prepare(&q, S, 0.010f); q.count = 0; for (int v = 0; v < skin.n; v++) if (skin.part[v]) { Touch c; float d = facing(&q, S, v, r, &c.t, c.w, &c.n); if (d >= r) continue; c.v = v; c.k = kc * skin.area[v] * 1e4f; c.gap = d; if (q.count == q.cap) { q.cap = q.cap ? q.cap * 2 : 1024; q.c = realloc(q.c, q.cap * sizeof(Touch)); } q.c[q.count++] = c; }
        #define EACH(c, body) { for (int j = 0; j < 8; j++) { int i_ = cell[(c)->v * 8 + j]; float u_ = share[(c)->v * 8 + j]; body; } for (int a_i = 0; a_i < 3; a_i++) { int v_ = skin.face[(c)->t * 3 + a_i]; for (int j = 0; j < 8; j++) { int i_ = cell[v_ * 8 + j]; float u_ = -(c)->w[a_i] * share[v_ * 8 + j]; body; } } }
        for (int i = 0; i < q.count; i++) { Touch *c = q.c + i; float f = -c->k * fminf(r - c->gap, FIRMLY); if (r - c->gap > FIRMLY) c->k *= FIRMLY / (r - c->gap); EACH(c, g[i_] = madd(g[i_], c->n, f * u_)) }
        double gn = 0, scale = 0; for (int i = 0; i < N; i++) { if (pin[i]) g[i] = v3(0, 0, 0); gn += dot(g[i], g[i]); scale += pow(mass[i] * 9.81, 2); } last = sqrt(gn / scale); if (getenv("bend_trace")) fprintf(stderr, "pose %zu step %d newton %d residual %.2f touches %d\n", pose, s, newton, last, q.count); if (last < tol) break; newtons++;
        // 3 x 3 blocks on the diagonal, inverted
        memset(Pi, 0, (size_t)N * 24); for (int t = 0; t < B4; t++) { const Q *m = B + t * 3, *e = C + t * 3; F4 w = four[t].W; for (int j = 0; j < 4; j++) { Q r_ = j ? m[j - 1] : qmul(qadd(m[0], qadd(m[1], m[2])), -1), c = qadd(qadd(qmul(e[0], r_.x), qmul(e[1], r_.y)), qmul(e[2], r_.z)); F4 d = w * a_ * qdot(r_, r_), l = w * l_, v[6] = {d + l * c.x * c.x, l * c.x * c.y, l * c.x * c.z, d + l * c.y * c.y, l * c.y * c.z, d + l * c.z * c.z}; for (int k = 0; k < 4; k++) { float *o = Pi + four[t].i[j][k] * 6; for (int z_ = 0; z_ < 6; z_++) o[z_] += v[z_][k]; } } }
        for (int i = 0; i < q.count; i++) { Touch *c = q.c + i; EACH(c, float *o = Pi + i_ * 6; float k_ = c->k * u_ * u_; o[0] += k_ * c->n.x * c->n.x; o[1] += k_ * c->n.x * c->n.y; o[2] += k_ * c->n.x * c->n.z; o[3] += k_ * c->n.y * c->n.y; o[4] += k_ * c->n.y * c->n.z; o[5] += k_ * c->n.z * c->n.z) }
        for (int i = 0; i < N; i++) { float *o = Pi + i * 6, q_ = mass[i] * reg + tie[i], s_[6] = {o[0] + q_, o[1], o[2], o[3] + q_, o[4], o[5] + q_}, A = s_[3] * s_[5] - s_[4] * s_[4], B_ = s_[2] * s_[4] - s_[1] * s_[5], D_ = s_[1] * s_[4] - s_[2] * s_[3], d = 1 / (s_[0] * A + s_[1] * B_ + s_[2] * D_); o[0] = A * d; o[1] = B_ * d; o[2] = D_ * d; o[3] = (s_[0] * s_[5] - s_[2] * s_[2]) * d; o[4] = (s_[1] * s_[2] - s_[0] * s_[4]) * d; o[5] = (s_[0] * s_[3] - s_[1] * s_[1]) * d; }
        #define STEER(i, q_) ({ const float *o_ = Pi + (i) * 6; V v_ = (q_); v3(o_[0] * v_.x + o_[1] * v_.y + o_[2] * v_.z, o_[1] * v_.x + o_[3] * v_.y + o_[4] * v_.z, o_[2] * v_.x + o_[4] * v_.y + o_[5] * v_.z); })
        double rz = 0; for (int i = 0; i < N; i++) { res[i] = pin[i] ? v3(0, 0, 0) : mul(g[i], -1); dx[i] = v3(0, 0, 0); p[i] = z[i] = pin[i] ? v3(0, 0, 0) : STEER(i, res[i]); rz += dot(res[i], z[i]); } double first = rz;
        for (int cg = 0; cg < (s < steps ? 50 : 160); cg++) {
          memset(Ap, 0, nb); for (int t = 0; t < B4; t++) { const Four *q4 = four + t; const Q *m = B + t * 3, *f = F + t * 3, *e = C + t * 3; Q o = take(p, q4->i[0]), a = qsub(take(p, q4->i[1]), o), b = qsub(take(p, q4->i[2]), o), c = qsub(take(p, q4->i[3]), o), D[3], s_[3], h[3]; FORM(D, a, b, c, m) F4 dJ = l_ * (qdot(e[0], D[0]) + qdot(e[1], D[1]) + qdot(e[2], D[2])), pr = Ph[t];
            Q c0 = qadd(qcross(D[1], f[2]), qcross(f[1], D[2])), c1 = qadd(qcross(D[2], f[0]), qcross(f[2], D[0])), c2 = qadd(qcross(D[0], f[1]), qcross(f[0], D[1])); s_[0] = qmadd(qmadd(qmul(D[0], a_), e[0], dJ), c0, pr); s_[1] = qmadd(qmadd(qmul(D[1], a_), e[1], dJ), c1, pr); s_[2] = qmadd(qmadd(qmul(D[2], a_), e[2], dJ), c2, pr);
            SPREAD(h, s_, m, q4->W) give(Ap, q4->i[1], h[0]); give(Ap, q4->i[2], h[1]); give(Ap, q4->i[3], h[2]); give(Ap, q4->i[0], qmul(qadd(h[0], qadd(h[1], h[2])), -1)); }
          for (int i = 0; i < q.count; i++) { Touch *c = q.c + i; V u = {0, 0, 0}; EACH(c, u = madd(u, p[i_], u_)) float f = c->k * dot(u, c->n); EACH(c, Ap[i_] = madd(Ap[i_], c->n, f * u_)) }
          double pq = 0; for (int i = 0; i < N; i++) { if (pin[i]) Ap[i] = v3(0, 0, 0); else Ap[i] = madd(Ap[i], p[i], mass[i] * reg + tie[i]); pq += dot(p[i], Ap[i]); } its++; if (pq <= 0) { if (!cg) memcpy(dx, z, nb); break; }
          float al = rz / pq; double rn = 0; for (int i = 0; i < N; i++) if (!pin[i]) { dx[i] = madd(dx[i], p[i], al); res[i] = madd(res[i], Ap[i], -al); z[i] = STEER(i, res[i]); rn += dot(res[i], z[i]); } if (rn < 4e-3 * first) break; float be = rn / rz; rz = rn; for (int i = 0; i < N; i++) if (!pin[i]) p[i] = madd(z[i], p[i], be); }
        // a step that would raise the energy is halved; the touching pairs stay as found
        double (^energy)(void) = ^double(void) { double e = 0; for (int t = 0; t < B4; t++) { const Four *q4 = four + t; const Q *m = B + t * 3; Q o = take(x, q4->i[0]), a = qsub(take(x, q4->i[1]), o), b = qsub(take(x, q4->i[2]), o), c = qsub(take(x, q4->i[3]), o), f[3]; FORM(f, a, b, c, m) F4 J = qdot(f[0], qcross(f[1], f[2])), h = J - 1 - a_ / l_, u = q4->W * (0.5f * a_ * (qdot(f[0], f[0]) + qdot(f[1], f[1]) + qdot(f[2], f[2]) - 3) + 0.5f * l_ * h * h); e += u[0] + u[1] + u[2] + u[3]; }
          for (int i = 0; i < N; i++) if (!pin[i]) { V o = sub(x[i], inert[i]), h = sub(x[i], xn[i]); e += 0.5 * mass[i] * reg * dot(o, o) + 0.5 * tie[i] * dot(h, h); } return e; };
        double (^touching)(float) = ^double(float part) { double e = 0; for (int i = 0; i < q.count; i++) { Touch *c = q.c + i; V u = {0, 0, 0}; EACH(c, u = madd(u, dx[i_], u_)) float d = r - c->gap - part * dot(u, c->n); if (d > 0) e += 0.5 * c->k * d * d; } return e; };
        double e0 = energy() + touching(0), slope = 0, part = 1; for (int i = 0; i < N; i++) slope += dot(g[i], dx[i]); for (int i = 0; i < N; i++) x[i] = add(x[i], dx[i]); for (int cut = 0; cut < 8 && energy() + touching(part) > e0 + 1e-4 * part * slope + 1e-6 * fabs(e0); cut++) { part /= 2; for (int i = 0; i < N; i++) x[i] = madd(x[i], dx[i], -part); }
        double far = 0; for (int v = 0; v < skin.n; v++) if (skin.part[v]) { V o = {0, 0, 0}; for (int j = v * 8; j < v * 8 + 8; j++) o = madd(o, dx[cell[j]], share[j]); double d = dot(o, o); if (d > far) far = d; } moved_ = sqrt(far) * part * 1000; if (getenv("bend_trace")) fprintf(stderr, "  moved %.2f mm at most, part %.2f\n", moved_, part); if (s >= steps && moved_ < 0.05) break;
      }
      memcpy(xk, xn, nb);
    }
    for (int v = 0; v < skin.n; v++) { V o = {0, 0, 0}; for (int j = v * 8; j < v * 8 + 8; j++) o = madd(o, x[cell[j]], share[j]); S[v] = o; }
    // flesh does not lose volume: what the balance of forces still squeezed away round a joint comes back as an even swelling there
    double *lost = calloc(regions, 8), *room = calloc(regions, 8); float *swell = calloc(skin.n, 4); int *of = malloc(skin.n * 4); for (int t = 0; t < T; t++) { const Q *f_ = F + (t >> 2) * 3, *e_ = C + (t >> 2) * 3; float r_ = 0; int k = regionOf(rest[tets[t * 4]], joints, reach, regions, &r_); if (k >= 0) lost[k] += (1 - qdot(f_[0], e_[0])[t & 3]) * vol[t]; }
    for (int v = 0; v < skin.n; v++) { float r_ = 1; of[v] = skin.part[v] ? regionOf(skin.rest[v], joints, reach, regions, &r_) : -1; if (of[v] >= 0) swell[v] = (1 - r_ * r_) * (1 - r_ * r_); } for (int i = 0; i < q.count; i++) { swell[q.c[i].v] = 0; for (int k = 0; k < 3; k++) swell[skin.face[q.c[i].t * 3 + k]] = 0; } for (int v = 0; v < skin.n; v++) if (of[v] >= 0) room[of[v]] += swell[v] * skin.area[v];
    normals(skin.n, skin.nF, skin.face, S, Sn, NULL); for (int v = 0; v < skin.n; v++) if (of[v] >= 0 && room[of[v]] > 0) { float d = lost[of[v]] * swell[v] / room[of[v]]; S[v] = madd(S[v], Sn[v], d > 0.006f ? 0.006f : d < -0.002f ? -0.002f : d); } free(lost); free(room); free(swell); free(of); free(Sn);
    float deepest = 0; int touches = q.count; for (int i = 0; i < q.count; i++) if (q.c[i].gap < deepest) deepest = q.c[i].gap; even(S, plain + pose * skin.n, (int)param("even")); int rounds = untangle(S, &q, (int)param("untangle")); memcpy(result + (size_t)pose * skin.n * 3, S, skin.n * 12);
    int turned = 0; float least = 1; for (int t = 0; t < T; t++) { const int *c4 = tets + t * 4; if (pin[c4[0]] + pin[c4[1]] + pin[c4[2]] + pin[c4[3]] > 1 || 0) continue; const Q *f_ = F + (t >> 2) * 3, *e_ = C + (t >> 2) * 3; float J = qdot(f_[0], e_[0])[t & 3]; if (J < least) least = J; if (J < 0) turned++; }
    asprintf(&line[pose], "{\"pose\":%zu,\"seconds\":%.1f,\"newtons\":%ld,\"products\":%ld,\"residual\":%.2e,\"insideOut\":%d,\"leastVolume\":%.2f,\"moved\":%.2f,\"touches\":%d,\"deepest\":%.2f,\"rounds\":%d}", pose, now() - t0, newtons, its, last, turned, least, moved_, touches, deepest * 1000, rounds);
    free(x); free(xk); free(xn); free(inert); free(g); free(res); free(p); free(z); free(Ap); free(dx); free(F); free(C); free(S); free(Ph); free(B); free(Pi); free(q.g.start); free(q.g.item); free(q.r.start); free(q.r.item); free(q.n); free(q.fn); free(q.c); int done = __sync_add_and_fetch(&finished, 1); if (getenv("bend_verbose")) fprintf(stderr, "\r%d of %d, %.0f s ", done, poses, now() - began);
  });
  for (int i = 0; i < poses; i++) if (line[i]) puts(line[i]);
  FILE *f = fopen(outPath, "wb"); fwrite(result, 12, (size_t)poses * skin.n, f); fclose(f); fprintf(stderr, "%d nodes, %d tets, %d poses, %.1f s\n", N, T, poses, now() - began);
}

// ---------------------------------------------------------------------------- check
/** Volume round each joint and the deepest overlap of skin with skin. Blocks: skinRest, skinFaces, skinPart, joints (region weights, one float a vertex and region), poses. */
static void check(void) {
  readSkin(); int n, regions = (int)param("regions"); V *poses = get("poses", &n); int count = n / 3 / skin.n; float *share = get("regionShare", NULL); int f3, *all = get("skinFaces", &f3); char **line = calloc(count, sizeof(char *));
  dispatch_apply(count, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
    const V *p = poses + i * skin.n; Contact q = {0}; prepare(&q, p, 0.012f); double total = 0; for (int f = 0; f < f3 / 3; f++) total += dot(p[all[f * 3]], cross(p[all[f * 3 + 1]], p[all[f * 3 + 2]])) / 6.0;
    float *deep = calloc(regions, 4); int *where = calloc(regions, 4), *bad = calloc(regions, 4); float worst = 0; int at = -1, over = 0;
    for (int v = 0; v < skin.n; v++) if (skin.part[v]) { int t = 0; V way; float w[3], d = facing(&q, p, v, 0.001f, &t, w, &way); if (d >= 0) continue; if (-d > 0.002f) over++; if (-d > worst) { worst = -d; at = v; } int k = 0; for (int j = 1; j < regions; j++) if (share[v * regions + j] > share[v * regions + k]) k = j; if (-d > 0.002f) bad[k]++; if (-d > deep[k]) { deep[k] = -d; where[k] = v; } }
    char *s = malloc(4096); int o = snprintf(s, 4096, "{\"litres\":%.6f,\"deepest\":%.2f,\"at\":%d,\"over2mm\":%d,\"regions\":[", total * 1000, worst * 1000, at, over); for (int k = 0; k < regions; k++) o += snprintf(s + o, 4096 - o, "%s[%.2f,%d,%d]", k ? "," : "", deep[k] * 1000, where[k], bad[k]); snprintf(s + o, 4096 - o, "]}"); line[i] = s; free(deep); free(where); free(bad); free(q.g.start); free(q.g.item); free(q.r.start); free(q.r.item); free(q.n); free(q.fn); });
  for (int i = 0; i < count; i++) puts(line[i]);
}
int main(int argc, char **argv) { if (argc > 3 && !strcmp(argv[1], "solve")) { load(argv[2]); solve(argv[3]); return 0; } if (argc > 2 && !strcmp(argv[1], "check")) { load(argv[2]); check(); return 0; } fprintf(stderr, "bend solve scene.bin out.bin | bend check mesh.bin\n"); return 1; }
