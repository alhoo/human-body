/* Phase 3 helper: solid parts -> labelled voxels -> one surface shared by neighbouring tissues -> fewer triangles.
   Volumes are [x][y][z], z fastest. Positions are in voxel units of that grid; voxel i covers i..i+1. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct { int col; float z; signed char s; } Hit;
static int by_hit(const void *a, const void *b) {
  const Hit *p = a, *q = b;
  if (p->col != q->col) return p->col < q->col ? -1 : 1;
  return p->z < q->z ? -1 : p->z > q->z;
}

/* Adds the share of each voxel that lies inside a closed mesh (0..255) to out, for the box at (x0,y0,z0). Four columns per
   voxel, exact along z. A column whose surface is not closed is taken as inside only where both ends agree. */
int raster(const float *V, const int *F, int nf, int x0, int y0, int z0, int nx, int ny, int nz, unsigned char *out) {
  size_t cap = 1 << 16, n = 0; Hit *H = malloc(cap * sizeof *H); int open = 0;
  for (int f = 0; f < nf; f++) {
    const float *a = V + 3 * F[3 * f], *b = V + 3 * F[3 * f + 1], *c = V + 3 * F[3 * f + 2];
    double ax = (a[0] - x0) * 2, ay = (a[1] - y0) * 2, bx = (b[0] - x0) * 2, by = (b[1] - y0) * 2, cx = (c[0] - x0) * 2, cy = (c[1] - y0) * 2;
    double d = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
    if (fabs(d) < 1e-12) continue;
    const double e = 0.5037; /* columns sit just off the half-voxel, so they miss vertices and edges */
    int i0 = (int)ceil(fmin(ax, fmin(bx, cx)) - e), i1 = (int)floor(fmax(ax, fmax(bx, cx)) - e), j0 = (int)ceil(fmin(ay, fmin(by, cy)) - e), j1 = (int)floor(fmax(ay, fmax(by, cy)) - e);
    if (i0 < 0) i0 = 0; if (j0 < 0) j0 = 0; if (i1 >= 2 * nx) i1 = 2 * nx - 1; if (j1 >= 2 * ny) j1 = 2 * ny - 1;
    for (int i = i0; i <= i1; i++) for (int j = j0; j <= j1; j++) {
      double px = i + e, py = j + e;
      double v = ((px - ax) * (cy - ay) - (py - ay) * (cx - ax)) / d, w = ((bx - ax) * (py - ay) - (by - ay) * (px - ax)) / d;
      if (v < 0 || w < 0 || v + w > 1) continue;
      if (n == cap) H = realloc(H, (cap *= 2) * sizeof *H);
      H[n++] = (Hit){i * 2 * ny + j, (float)(a[2] + v * (b[2] - a[2]) + w * (c[2] - a[2]) - z0), d > 0 ? 1 : -1};
    }
  }
  qsort(H, n, sizeof *H, by_hit);
  /* outward surface: the first crossing has a normal towards -z, so d < 0 enters */
  long long vote = 0;
  for (size_t p = 0; p < n;) { size_t q = p; while (q < n && H[q].col == H[p].col) q++; vote += H[p].s; p = q; }
  int in = vote > 0 ? 1 : -1;
  float *acc = calloc((size_t)nz, sizeof *acc);
  for (size_t p = 0; p < n;) {
    size_t q = p; int total = 0; while (q < n && H[q].col == H[p].col) total += H[q++].s * in;
    if (total) open++;
    int w = 0; memset(acc, 0, nz * sizeof *acc);
    for (size_t r = p; r + 1 < q; r++) {
      w += H[r].s * in;
      if (w > 0 && w - total > 0) { /* counted from the near end, and from the far end */
        double lo = H[r].z, hi = H[r + 1].z; if (lo < 0) lo = 0; if (hi > nz) hi = nz;
        for (int k = (int)lo; k < nz && k < hi; k++) { double l = fmax(lo, k), u = fmin(hi, k + 1); if (u > l) acc[k] += (float)(u - l); }
      }
    }
    int i = H[p].col / (2 * ny) / 2, j = H[p].col % (2 * ny) / 2; unsigned char *o = out + ((size_t)i * ny + j) * nz;
    for (int k = 0; k < nz; k++) if (acc[k] > 0) { int x = o[k] + (int)(fminf(acc[k], 1) * 63.75f + 0.5f); o[k] = x > 255 ? 255 : x; }
    p = q;
  }
  free(acc); free(H);
  return open;
}

/* Voxels labelled `fill` take the label of the nearest source, up to `reach` thirds of a voxel away (3-4-5 distance). */
void spread_labels(unsigned char *L, int nx, int ny, int nz, int fill, const unsigned char *source, int reach) {
  size_t N = (size_t)nx * ny * nz; int nb[26], cost[26], m = 0;
  for (int a = -1; a <= 1; a++) for (int b = -1; b <= 1; b++) for (int c = -1; c <= 1; c++) if (a || b || c) { nb[m] = (a * ny + b) * nz + c; cost[m++] = 2 + abs(a) + abs(b) + abs(c); }
  typedef struct { size_t *p; size_t n, cap; } Q; Q q[6]; memset(q, 0, sizeof q);
  unsigned char *done = calloc(N / 8 + 1, 1);
#define PUSH(d, v) do { Q *t = &q[(d) % 6]; if (t->n == t->cap) t->p = realloc(t->p, (t->cap = t->cap ? 2 * t->cap : 4096) * sizeof(size_t)); t->p[t->n++] = (v); } while (0)
  /* queue entries hold the voxel to be filled and, in the high bits, the label it would take */
  for (int i = 1; i < nx - 1; i++) for (int j = 1; j < ny - 1; j++) for (int k = 1; k < nz - 1; k++) {
    size_t v = ((size_t)i * ny + j) * nz + k; if (!source[L[v]] || L[v] == fill) continue;
    for (int e = 0; e < 26; e++) if (L[v + nb[e]] == fill) PUSH(cost[e], (v + nb[e]) | (size_t)L[v] << 48);
  }
  /* costs are 3..5, so sources above were pushed into three buckets; walk the distances in order */
  for (int d = 3; d <= reach; d++) {
    Q *t = &q[d % 6];
    for (size_t x = 0; x < t->n; x++) {
      size_t v = t->p[x] & 0xffffffffffffULL; int l = (int)(t->p[x] >> 48);
      if (done[v >> 3] >> (v & 7) & 1) continue;
      done[v >> 3] |= 1 << (v & 7); L[v] = l;
      int i = v / ((size_t)ny * nz), j = v / nz % ny, k = v % nz; if (i < 1 || j < 1 || k < 1 || i > nx - 2 || j > ny - 2 || k > nz - 2) continue;
      for (int e = 0; e < 26; e++) { size_t u = v + nb[e]; if (L[u] == fill && !(done[u >> 3] >> (u & 7) & 1)) PUSH(d + cost[e], u | (size_t)l << 48); }
    }
    t->n = 0;
  }
  for (int i = 0; i < 6; i++) free(q[i].p);
  free(done);
}

/* Remove crumbs: a voxel with at most one like neighbour among its six (in soft tissue: fewer than eight among 26, less than a sheet
   has) takes the commonest label around it. */
int tidy(unsigned char *L, int nx, int ny, int nz, int rounds, const unsigned char *soft) {
  long nc[26]; int m = 0; for (int a = -1; a <= 1; a++) for (int b = -1; b <= 1; b++) for (int c = -1; c <= 1; c++) if (a || b || c) nc[m++] = ((long)a * ny + b) * nz + c;
  const long nb[6] = {-(long)ny * nz, (long)ny * nz, -nz, nz, -1, 1}; int total = 0;
  for (int r = 0; r < rounds; r++) for (int i = 1; i < nx - 1; i++) for (int j = 1; j < ny - 1; j++) for (int k = 1; k < nz - 1; k++) {
    unsigned char *v = L + ((size_t)i * ny + j) * nz + k; int same = 0; for (int e = 0; e < 6; e++) same += v[nb[e]] == *v; if (same == 6) continue;
    if (soft[*v]) {
      int near = 0; unsigned char seen[26], num[26]; int ns = 0, bad = 0;
      for (int e = 0; e < 26; e++) { int l = v[nc[e]]; if (l == *v) { near++; continue; } if (!soft[l]) continue; int f = 0; while (f < ns && seen[f] != l) f++; if (f == ns) { seen[ns] = l; num[ns++] = 0; } num[f]++; }
      if (near < 8 && ns) { for (int f = 1; f < ns; f++) if (num[f] > num[bad]) bad = f; if (num[bad] >= near) { *v = seen[bad]; total++; continue; } }
    }
    if (same > 1) continue;
    int b = 0, l = *v; for (int e = 0; e < 6; e++) { int c = 0; for (int f = 0; f < 6; f++) c += v[nb[f]] == v[nb[e]]; if (c > b) { b = c; l = v[nb[e]]; } }
    if (l != *v) { *v = l; total++; }
  }
  return total;
}

/* Distance to the nearest set voxel in thirds of a voxel (3-4-5), at most 255. */
void chamfer(const unsigned char *M, int nx, int ny, int nz, unsigned char *D) {
  size_t N = (size_t)nx * ny * nz; for (size_t v = 0; v < N; v++) D[v] = M[v] ? 0 : 255;
  int nb[13], cost[13], m = 0; for (int a = -1; a <= 0; a++) for (int b = -1; b <= 1; b++) for (int c = -1; c <= 1; c++) if (a < 0 || b < 0 || (!b && c < 0)) { nb[m] = (a * ny + b) * nz + c; cost[m++] = 2 + abs(a) + abs(b) + abs(c); }
  for (int way = 0; way < 2; way++) for (int i_ = 1; i_ < nx - 1; i_++) for (int j_ = 1; j_ < ny - 1; j_++) for (int k_ = 1; k_ < nz - 1; k_++) {
    int i = way ? nx - 1 - i_ : i_, j = way ? ny - 1 - j_ : j_, k = way ? nz - 1 - k_ : k_; size_t v = ((size_t)i * ny + j) * nz + k; int d = D[v]; if (!d) continue;
    for (int e = 0; e < 13; e++) { int x = D[way ? v - nb[e] : v + nb[e]] + cost[e]; if (x < d) d = x; }
    D[v] = d;
  }
}

/* ---- shared surface: one vertex per mixed cell, one quad per pair of unlike neighbours */
typedef struct { float *V; int *T; unsigned char *AB; int nv, nt; } Mesh;
static int kinds(const unsigned char *x, int n) { int c = 0; for (int i = 0; i < n; i++) { int j = 0; while (j < i && x[j] != x[i]) j++; c += j == i; } return c; }

Mesh *nets(const unsigned char *L, int nx, int ny, int nz, int rounds) {
  Mesh *M = calloc(1, sizeof *M); int capv = 1 << 20, capt = 1 << 21; float *V = malloc(capv * 12); int (*nb)[6] = malloc(capv * sizeof *nb); unsigned char *K = malloc(capv), *J = malloc(capv);
  int *T = malloc(capt * 12); unsigned char *AB = malloc(capt * 2); int nv = 0, nt = 0;
  int *slab[2] = {malloc((size_t)ny * nz * 4), malloc((size_t)ny * nz * 4)}; memset(slab[0], -1, (size_t)ny * nz * 4);
#define AT(i, j, k) L[((size_t)(i) * ny + (j)) * nz + (k)]
  for (int i = 0; i < nx - 1; i++) {
    int *cur = slab[(i + 1) & 1], *old = slab[i & 1]; memset(cur, -1, (size_t)ny * nz * 4);
    for (int j = 0; j < ny - 1; j++) for (int k = 0; k < nz - 1; k++) {
      unsigned char c[8]; int same = 1;
      for (int e = 0; e < 8; e++) { c[e] = AT(i + (e >> 2), j + (e >> 1 & 1), k + (e & 1)); same &= c[e] == c[0]; }
      if (same) continue;
      if (nv == capv) { capv *= 2; V = realloc(V, (size_t)capv * 12); nb = realloc(nb, capv * sizeof *nb); K = realloc(K, capv); J = realloc(J, capv); }
      /* start at the mean of the crossed edges */
      static const int E[12][2] = {{0, 1}, {2, 3}, {4, 5}, {6, 7}, {0, 2}, {1, 3}, {4, 6}, {5, 7}, {0, 4}, {1, 5}, {2, 6}, {3, 7}};
      double s[3] = {0, 0, 0}; int m = 0;
      for (int e = 0; e < 12; e++) if (c[E[e][0]] != c[E[e][1]]) { int a = E[e][0], b = E[e][1]; s[0] += ((a >> 2) + (b >> 2)) * .5; s[1] += ((a >> 1 & 1) + (b >> 1 & 1)) * .5; s[2] += ((a & 1) + (b & 1)) * .5; m++; }
      V[3 * nv] = i + .5f + s[0] / m; V[3 * nv + 1] = j + .5f + s[1] / m; V[3 * nv + 2] = k + .5f + s[2] / m;
      K[nv] = kinds(c, 8); J[nv] = 0; for (int e = 0; e < 6; e++) nb[nv][e] = -1;
      /* neighbours through cell faces that carry a boundary; J marks faces where three or more tissues meet */
      int me = nv; unsigned char fx[4] = {c[0], c[1], c[2], c[3]}, fy[4] = {c[0], c[1], c[4], c[5]}, fz[4] = {c[0], c[2], c[4], c[6]}; int kx = kinds(fx, 4), ky = kinds(fy, 4), kz = kinds(fz, 4), o;
      if (kx > 1 && i && (o = old[j * nz + k]) >= 0) { nb[me][0] = o; nb[o][1] = me; if (kx > 2) { J[me] |= 1; J[o] |= 2; } }
      if (ky > 1 && j && (o = cur[(j - 1) * nz + k]) >= 0) { nb[me][2] = o; nb[o][3] = me; if (ky > 2) { J[me] |= 4; J[o] |= 8; } }
      if (kz > 1 && k && (o = cur[j * nz + k - 1]) >= 0) { nb[me][4] = o; nb[o][5] = me; if (kz > 2) { J[me] |= 16; J[o] |= 32; } }
      cur[j * nz + k] = nv++;
    }
    for (int j = 1; j < ny - 1; j++) for (int k = 1; k < nz - 1; k++) {
      unsigned char a = AT(i, j, k), b;
      if (nt + 8 > capt) { capt *= 2; T = realloc(T, (size_t)capt * 12); AB = realloc(AB, (size_t)capt * 2); }
#define QUAD(p, q, r, s) do { int w[4] = {p, q, r, s}; int f = 0; /* split along the shorter diagonal */ \
        double d0 = 0, d1 = 0; for (int t = 0; t < 3; t++) { double x = V[3 * w[0] + t] - V[3 * w[2] + t], y = V[3 * w[1] + t] - V[3 * w[3] + t]; d0 += x * x; d1 += y * y; } f = d1 < d0; \
        int t0[6] = {w[0], w[1], w[2], w[0], w[2], w[3]}, t1[6] = {w[1], w[2], w[3], w[1], w[3], w[0]}; memcpy(T + 3 * nt, f ? t1 : t0, 24); AB[2 * nt] = AB[2 * nt + 2] = a; AB[2 * nt + 1] = AB[2 * nt + 3] = b; nt += 2; } while (0)
      /* quads are wound so that the normal points from a to b */
      if ((b = AT(i + 1, j, k)) != a) QUAD(cur[(j - 1) * nz + k - 1], cur[j * nz + k - 1], cur[j * nz + k], cur[(j - 1) * nz + k]);
      if (i && (b = AT(i, j + 1, k)) != a) QUAD(old[j * nz + k - 1], old[j * nz + k], cur[j * nz + k], cur[j * nz + k - 1]);
      if (i && (b = AT(i, j, k + 1)) != a) QUAD(old[(j - 1) * nz + k], cur[(j - 1) * nz + k], cur[j * nz + k], old[j * nz + k]);
    }
  }
  /* relax: every vertex stays near its cell, so nothing moves further than about a voxel and thin sheets keep their two sides */
  float *C = malloc((size_t)nv * 12), *U = malloc((size_t)nv * 12); for (int v = 0; v < 3 * nv; v++) C[v] = floorf(V[v] - .5f) + 1.f; /* cell centre */
  for (int r = 0; r < rounds; r++) {
    float g = r % 2 ? -.52f : .5f;
    for (int v = 0; v < nv; v++) {
      double s[3] = {0, 0, 0}; int m = 0, junction = K[v] > 2;
      for (int e = 0; e < 6; e++) if (nb[v][e] >= 0 && (!junction || J[v] >> e & 1)) { for (int t = 0; t < 3; t++) s[t] += V[3 * nb[v][e] + t]; m++; }
      if (junction && m < 2) m = 0;
      for (int t = 0; t < 3; t++) { float x = V[3 * v + t]; if (m) x += g * (s[t] / m - x); float c = C[3 * v + t]; U[3 * v + t] = x < c - .72f ? c - .72f : x > c + .72f ? c + .72f : x; }
    }
    float *t = V; V = U; U = t;
  }
  free(C); free(U); free(nb); free(K); free(J); free(slab[0]); free(slab[1]);
  M->V = V; M->T = T; M->AB = AB; M->nv = nv; M->nt = nt; return M;
}

/* ---- simplification by edge collapse. A vertex on a line where tissues meet only slides along that line, so neighbours stay glued. */
typedef struct { double q[10]; } Quad;
typedef struct { float cost; int u, v, stamp; } Edge;
typedef struct { int *t; int n, cap; } List;
static Edge *heap; static int hn, hcap;
static void hpush(Edge e) { if (hn == hcap) heap = realloc(heap, (hcap = hcap ? hcap * 2 : 1 << 20) * sizeof *heap); int i = hn++; while (i && heap[(i - 1) / 2].cost > e.cost) { heap[i] = heap[(i - 1) / 2]; i = (i - 1) / 2; } heap[i] = e; }
static Edge hpop(void) { Edge r = heap[0], e = heap[--hn]; int i = 0; for (;;) { int c = 2 * i + 1; if (c >= hn) break; if (c + 1 < hn && heap[c + 1].cost < heap[c].cost) c++; if (heap[c].cost >= e.cost) break; heap[i] = heap[c]; i = c; } heap[i] = e; return r; }
static void ladd(List *l, int t) { if (l->n == l->cap) l->t = realloc(l->t, (l->cap = l->cap ? l->cap * 2 : 8) * 4); l->t[l->n++] = t; }
static double qeval(const Quad *a, const Quad *b, const double *p) {
  double q[10]; for (int i = 0; i < 10; i++) q[i] = a->q[i] + b->q[i]; double x = p[0], y = p[1], z = p[2];
  return q[0] * x * x + 2 * q[1] * x * y + 2 * q[2] * x * z + 2 * q[3] * x + q[4] * y * y + 2 * q[5] * y * z + 2 * q[6] * y + q[7] * z * z + 2 * q[8] * z + q[9];
}
static void plane(Quad *q, const double *n, double d, double w) { double p[4] = {n[0], n[1], n[2], d}; int k = 0; for (int i = 0; i < 4; i++) for (int j = i; j < 4; j++) q->q[k++] += w * p[i] * p[j]; }

/* size[v]: largest edge allowed at v; tol[v]: largest distance to the original surface; same units as V. Returns the new triangle count. */
int simplify(double *V, int nv, int *T, unsigned char *AB, int nt, const float *tol, const float *size, int *stats) {
  List *L = calloc(nv, sizeof *L); Quad *Q = calloc(nv, sizeof *Q); int *stamp = calloc(nv, 4), *mark = calloc(nv, 4); char *dead = calloc(nt, 1); int tick = 0; double *area = calloc(nv, 8); hn = 0;
  for (int t = 0; t < nt; t++) for (int e = 0; e < 3; e++) ladd(&L[T[3 * t + e]], t);
#define SUB(o, a, b) double o[3] = {(a)[0] - (b)[0], (a)[1] - (b)[1], (a)[2] - (b)[2]}
#define CROSS(o, a, b) double o[3] = {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}
#define DOT(a, b) (a[0] * b[0] + a[1] * b[1] + a[2] * b[2])
  for (int t = 0; t < nt; t++) {
    double *a = V + 3 * T[3 * t], *b = V + 3 * T[3 * t + 1], *c = V + 3 * T[3 * t + 2]; SUB(x, b, a); SUB(y, c, a); CROSS(n, x, y); double l = sqrt(DOT(n, n)); if (l < 1e-12) continue;
    for (int i = 0; i < 3; i++) n[i] /= l; for (int i = 0; i < 3; i++) { plane(&Q[T[3 * t + i]], n, -DOT(n, a), l / 6); area[T[3 * t + i]] += l / 6; }
  }
  /* what meets at a vertex: the set of tissue pairs, as a small list; and along an edge */
#define PAIR(t) (AB[2 * (t)] < AB[2 * (t) + 1] ? AB[2 * (t)] << 8 | AB[2 * (t) + 1] : AB[2 * (t) + 1] << 8 | AB[2 * (t)])
  int around[256], along[256];
#define ADDSET(set, n, p) do { int h_ = 0; for (int q_ = 0; q_ < n; q_++) h_ |= set[q_] == (p); if (!h_ && n < 256) set[n++] = (p); } while (0)
  /* lines where tissues meet hold their course: a plane through the line, square to each face there */
  for (int t = 0; t < nt; t++) for (int e = 0; e < 3; e++) {
    int u = T[3 * t + e], v = T[3 * t + (e + 1) % 3], line = 0; for (int i = 0; i < L[u].n; i++) { int s = L[u].t[i]; if (s != t && (T[3 * s] == v || T[3 * s + 1] == v || T[3 * s + 2] == v) && PAIR(s) != PAIR(t)) line = 1; }
    if (!line) continue;
    double *a = V + 3 * T[3 * t], *b = V + 3 * T[3 * t + 1], *c = V + 3 * T[3 * t + 2]; SUB(x, b, a); SUB(y, c, a); CROSS(n, x, y); SUB(d, V + 3 * v, V + 3 * u); CROSS(m, d, n); double l = sqrt(DOT(m, m)); if (l < 1e-12) continue;
    for (int i = 0; i < 3; i++) m[i] /= l; double w = DOT(d, d) / 4; plane(&Q[u], m, -DOT(m, (V + 3 * u)), w); plane(&Q[v], m, -DOT(m, (V + 3 * u)), w);
  }
#define COST(u, v) do { double p_[3]; int o_ = 0; best(V, Q, u, v, p_, &o_); double c_ = qeval(&Q[u], &Q[v], p_) / (area[u] + area[v] + 1e-12); SUB(d_, V + 3 * (u), V + 3 * (v)); hpush((Edge){(float)(fmax(c_, 0) + 1e-5 * DOT(d_, d_)), u, v, stamp[u] + stamp[v]}); } while (0)
  /* candidate positions: either end or the middle */
  void best(const double *V_, const Quad *Q_, int u, int v, double *p, int *o);
  for (int t = 0; t < nt; t++) for (int e = 0; e < 3; e++) { int u = T[3 * t + e], v = T[3 * t + (e + 1) % 3]; if (u < v || L[u].n < 2) COST(u, v); }
  int alive = nt, done = 0, no_line = 0, no_link = 0, no_flip = 0;
  while (hn) {
    Edge E = hpop(); int u = E.u, v = E.v; if (!L[u].n || !L[v].n || E.stamp != stamp[u] + stamp[v]) continue;
    double p[3]; int o = 0; best(V, Q, u, v, p, &o);
    double dev = qeval(&Q[u], &Q[v], p) / (area[u] + area[v] + 1e-12), tl = fminf(tol[u], tol[v]); if (dev > tl * tl) continue;
    int na = 0, nu = 0, nw = 0, ne = 0; int pu[256], pv[256]; (void)around; (void)na;
    for (int i = 0; i < L[u].n; i++) { int s = L[u].t[i], q = PAIR(s); ADDSET(pu, nu, q); if (T[3 * s] == v || T[3 * s + 1] == v || T[3 * s + 2] == v) { ADDSET(along, ne, q); } }
    for (int i = 0; i < L[v].n; i++) { int q = PAIR(L[v].t[i]); ADDSET(pv, nw, q); }
    if (!ne) continue;
    /* a vertex may vanish only if everything that meets there also meets along the edge */
    int uok = nu == ne, vok = nw == ne; if (!uok && !vok) { no_line++; continue; }
    if (!uok) { p[0] = V[3 * u]; p[1] = V[3 * u + 1]; p[2] = V[3 * u + 2]; } else if (!vok) { p[0] = V[3 * v]; p[1] = V[3 * v + 1]; p[2] = V[3 * v + 2]; }
    if (!uok || !vok) { dev = qeval(&Q[u], &Q[v], p) / (area[u] + area[v] + 1e-12); if (dev > tl * tl) continue; }
    /* link: the two may share only the third corners of the triangles on the edge */
    tick++; int shared = 0, tri = 0; for (int i = 0; i < L[u].n; i++) for (int e = 0; e < 3; e++) mark[T[3 * L[u].t[i] + e]] = tick;
    tick++; for (int i = 0; i < L[v].n; i++) { int s = L[v].t[i], has = 0; for (int e = 0; e < 3; e++) { int w = T[3 * s + e]; has |= w == u; if (w != u && w != v && mark[w] == tick - 1) { mark[w] = tick; shared++; } } tri += has; }
    if (shared != tri) { no_link++; continue; }
    int bad = 0; float lim = fminf(size[u], size[v]);
    for (int g = 0; g < 2 && !bad; g++) { int a = g ? v : u, b = g ? u : v; for (int i = 0; i < L[a].n && !bad; i++) {
      int s = L[a].t[i], *t = T + 3 * s; if (t[0] == b || t[1] == b || t[2] == b) continue; double *q[3], *w[3]; for (int e = 0; e < 3; e++) { q[e] = V + 3 * t[e]; w[e] = t[e] == a ? p : q[e]; }
      SUB(x, q[1], q[0]); SUB(y, q[2], q[0]); CROSS(n, x, y); SUB(x2, w[1], w[0]); SUB(y2, w[2], w[0]); CROSS(m, x2, y2); double ln = sqrt(DOT(n, n)), lm = sqrt(DOT(m, m)); SUB(z2, w[2], w[1]);
      double e0 = DOT(x2, x2), e1 = DOT(y2, y2), e2 = DOT(z2, z2), em = fmax(e0, fmax(e1, e2)), old = fmax(DOT(x, x), DOT(y, y));
      if (ln > 1e-9 && DOT(n, m) < .5 * ln * lm) bad = 1; if (lm < .06 * em) bad |= lm / em < .5 * ln / (old + 1e-12); if (em > lim * lim) bad = 1; } }
    if (bad) { no_flip++; continue; }
    for (int i = 0; i < 3; i++) V[3 * v + i] = p[i]; for (int i = 0; i < 10; i++) Q[v].q[i] += Q[u].q[i]; area[v] += area[u];
    for (int i = 0; i < L[u].n; i++) { int s = L[u].t[i], *t = T + 3 * s; if (t[0] == v || t[1] == v || t[2] == v) { dead[s] = 1; alive--; for (int e = 0; e < 3; e++) if (t[e] != u) { List *l = &L[t[e]]; for (int q = 0; q < l->n; q++) if (l->t[q] == s) { l->t[q] = l->t[--l->n]; break; } } }
      else { for (int e = 0; e < 3; e++) if (t[e] == u) t[e] = v; ladd(&L[v], s); } }
    L[u].n = 0; stamp[v]++; done++;
    tick++; for (int i = 0; i < L[v].n; i++) for (int e = 0; e < 3; e++) { int w = T[3 * L[v].t[i] + e]; if (w != v && mark[w] != tick) { mark[w] = tick; COST(v, w); } }
  }
  int m = 0; for (int t = 0; t < nt; t++) if (!dead[t]) { memmove(T + 3 * m, T + 3 * t, 12); AB[2 * m] = AB[2 * t]; AB[2 * m + 1] = AB[2 * t + 1]; m++; }
  for (int i = 0; i < nv; i++) free(L[i].t); free(L); free(Q); free(stamp); free(mark); free(dead); free(area);
  stats[0] = done; stats[1] = no_line; stats[2] = no_link; stats[3] = no_flip; return m;
}
void best(const double *V, const Quad *Q, int u, int v, double *p, int *o) {
  double c = 1e300; for (int k = 0; k < 3; k++) { double q[3]; for (int i = 0; i < 3; i++) q[i] = k == 0 ? V[3 * v + i] : k == 1 ? V[3 * u + i] : (V[3 * u + i] + V[3 * v + i]) / 2; double x = qeval(&Q[u], &Q[v], q); if (x < c - 1e-15) { c = x; memcpy(p, q, 24); *o = k; } }
}
void drop(Mesh *m) { free(m->V); free(m->T); free(m->AB); free(m); }
