// What nedo.c takes from macOS (Accelerate, libdispatch, mach time), in plain C and POSIX threads. Used on every other system, and on macOS with -DNEDO_PORTABLE.
#pragma once
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

enum { CblasRowMajor = 101, CblasNoTrans = 111, CblasTrans = 112 };

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static void cblas_saxpy(int n, float a, const float *x, int incX, float *y, int incY) { (void)incX; (void)incY; for (int i = 0; i < n; i++) y[i] += a * x[i]; }

/** y = alpha x wT + beta y: the only product nedo.c asks for (row major, second factor transposed). */
static void cblas_sgemm(int order, int transA, int transB, int rows, int out, int in, float alpha, const float *x, int ldx, const float *w, int ldw, float beta, float *y, int ldy) {
  (void)order; (void)transA; (void)transB;
  for (int r = 0; r < rows; r++) for (int o = 0; o < out; o++) {
    const float *a = x + (size_t)r * ldx, *b = w + (size_t)o * ldw; float s = 0;
    for (int k = 0; k < in; k++) s += a[k] * b[k];
    float *to = y + (size_t)r * ldy + o; *to = alpha * s + (beta ? beta * *to : 0);
  }
}
static void vvexpf(float *y, const float *x, const int *n) { for (int i = 0; i < *n; i++) y[i] = expf(x[i]); }
static void vvtanhf(float *y, const float *x, const int *n) { for (int i = 0; i < *n; i++) y[i] = tanhf(x[i]); }

// A pool that waits between jobs: the solver starts thousands of short loops a second. A loop started inside another runs on its own thread.
typedef struct { void (^body)(int, int); int n, chunk, chunks; atomic_int next; } Job;
static struct { pthread_mutex_t lock; pthread_cond_t wake, done; Job *job; unsigned turn; int threads, busy; } pool_ = {PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER, PTHREAD_COND_INITIALIZER, NULL, 0, 0, 0};
static _Thread_local int inside_;

static void work_(Job *j) {
  inside_ = 1;
  for (int i; (i = atomic_fetch_add(&j->next, 1)) < j->chunks;) { int a = i * j->chunk, b = a + j->chunk; j->body(a, b < j->n ? b : j->n); }
  inside_ = 0;
}
static void *worker_(void *none) {
  unsigned seen = 0; (void)none; pthread_mutex_lock(&pool_.lock);
  for (;;) {
    while (!pool_.job || pool_.turn == seen) pthread_cond_wait(&pool_.wake, &pool_.lock);
    seen = pool_.turn; Job *j = pool_.job; pool_.busy++; pthread_mutex_unlock(&pool_.lock);
    work_(j);
    pthread_mutex_lock(&pool_.lock); if (!--pool_.busy) pthread_cond_signal(&pool_.done);
  }
  return NULL;
}
static void parallel(int n, int chunk, void (^body)(int from, int to)) {
  int chunks = (n + chunk - 1) / chunk; if (chunks <= 0) return;
  if (chunks == 1 || inside_) { for (int a = 0; a < n; a += chunk) body(a, a + chunk < n ? a + chunk : n); return; }
  if (!pool_.threads) {
    long cores = sysconf(_SC_NPROCESSORS_ONLN); const char *asked = getenv("NEDO_THREADS"); pool_.threads = asked ? atoi(asked) : (int)cores; if (pool_.threads < 1) pool_.threads = 1;
    for (int i = 1; i < pool_.threads; i++) { pthread_t t; if (!pthread_create(&t, NULL, worker_, NULL)) pthread_detach(t); }
  }
  Job j = {body, n, chunk, chunks, 0};
  pthread_mutex_lock(&pool_.lock); pool_.job = &j; pool_.turn++; pthread_cond_broadcast(&pool_.wake); pthread_mutex_unlock(&pool_.lock);
  work_(&j);
  pthread_mutex_lock(&pool_.lock); pool_.job = NULL; while (pool_.busy) pthread_cond_wait(&pool_.done, &pool_.lock); pthread_mutex_unlock(&pool_.lock);
}
