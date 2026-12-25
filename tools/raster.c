// Minimal z-buffer rasteriser for review stills: orthographic, smooth normals, per-vertex colour.
// Built on demand by raster.py; no dependencies.
#include <math.h>
#include <stdint.h>

// P: n*3 screen-space positions (x right, y down, z towards the viewer), N: n*3 view normals, C: n*3 colours 0..1
void draw(const float *P, const float *N, const float *C, const int32_t *F, int32_t nf,
          int32_t w, int32_t h, float *zb, uint8_t *img) {
  const float L1[3] = {-0.45f, 0.62f, 0.64f}, L2[3] = {0.80f, 0.10f, 0.35f};
  for (int32_t f = 0; f < nf; f++) {
    const int32_t a = F[f * 3], b = F[f * 3 + 1], c = F[f * 3 + 2];
    const float *A = P + a * 3, *B = P + b * 3, *D = P + c * 3;
    const float area = (B[0] - A[0]) * (D[1] - A[1]) - (B[1] - A[1]) * (D[0] - A[0]);
    if (fabsf(area) < 1e-12f) continue;
    int x0 = (int)floorf(fminf(A[0], fminf(B[0], D[0]))), x1 = (int)ceilf(fmaxf(A[0], fmaxf(B[0], D[0])));
    int y0 = (int)floorf(fminf(A[1], fminf(B[1], D[1]))), y1 = (int)ceilf(fmaxf(A[1], fmaxf(B[1], D[1])));
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 >= w) x1 = w - 1;
    if (y1 >= h) y1 = h - 1;
    for (int y = y0; y <= y1; y++) for (int x = x0; x <= x1; x++) {
      const float px = x + 0.5f, py = y + 0.5f;
      const float u = ((px - A[0]) * (D[1] - A[1]) - (py - A[1]) * (D[0] - A[0])) / area;
      const float v = ((B[0] - A[0]) * (py - A[1]) - (B[1] - A[1]) * (px - A[0])) / area;
      const float t = 1.f - u - v;
      if (u < -1e-5f || v < -1e-5f || t < -1e-5f) continue;
      const float z = t * A[2] + u * B[2] + v * D[2];
      const int k = y * w + x;
      if (z <= zb[k]) continue;
      zb[k] = z;
      float n[3], l = 0, col[3];
      for (int i = 0; i < 3; i++) {
        n[i] = t * N[a * 3 + i] + u * N[b * 3 + i] + v * N[c * 3 + i];
        col[i] = t * C[a * 3 + i] + u * C[b * 3 + i] + v * C[c * 3 + i];
        l += n[i] * n[i];
      }
      l = l > 0 ? 1.f / sqrtf(l) : 0;
      float d1 = 0, d2 = 0;
      for (int i = 0; i < 3; i++) { d1 += n[i] * l * L1[i]; d2 += n[i] * l * L2[i]; }
      const float s = 0.16f + 0.78f * fmaxf(d1, 0) + 0.22f * fmaxf(d2, 0);
      for (int i = 0; i < 3; i++) {
        const float o = powf(fminf(col[i] * s, 1.f), 1 / 2.2f) * 255.f;
        img[k * 3 + i] = (uint8_t)(o + 0.5f);
      }
    }
  }
}
