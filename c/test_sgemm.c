#include "sgemm.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static void naive(bool trans_b, int M, int N, int K, float alpha,
                  const float *A, int lda, const float *B, int ldb,
                  float *C, int ldc) {
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            float s = 0.0f;
            for (int k = 0; k < K; k++) {
                float a = A[m * lda + k];
                float b = trans_b ? B[n * ldb + k] : B[k * ldb + n];
                s += a * b;
            }
            C[m * ldc + n] = alpha * s;
        }
    }
}

static int test(bool trans_b, int M, int N, int K) {
    float *A = (float *)malloc(M * K * sizeof(float));
    float *B = (float *)malloc(K * N * sizeof(float));
    float *R = (float *)calloc(M * N, sizeof(float));
    float *C = (float *)calloc(M * N, sizeof(float));
    int lda = K;
    int ldb = trans_b ? K : N;
    for (int i = 0; i < M * K; i++) A[i] = (float)(i * 0.3) - 1.5f;
    for (int i = 0; i < K * N; i++) B[i] = (float)((i * 7) % 13) * 0.1f - 0.5f;
    float alpha = 0.7f;
    naive(trans_b, M, N, K, alpha, A, lda, B, ldb, R, N);
    sgemm_rm(trans_b, M, N, K, alpha, A, lda, B, ldb, C, N);
    float max_diff = 0.0f;
    for (int i = 0; i < M * N; i++) {
        float d = fabsf(R[i] - C[i]);
        if (d > max_diff) max_diff = d;
    }
    float scale = fabsf(R[0]) + 1.0f;
    int ok = max_diff < 1e-3f * scale;
    printf("  trans_b=%d  M=%-4d N=%-4d K=%-4d  max_diff=%.3e  ref=%.3f  %s\n",
           trans_b, M, N, K, max_diff, R[0], ok ? "ok" : "FAIL");
    free(A); free(B); free(C); free(R);
    return ok;
}

int main(void) {
    sgemm_set_threads(1);
    int fails = 0;
    // Shapes used by the model
    fails += !test(true,  1,   2,    256);  // classifier out
    fails += !test(true,  1,   256,  1024); // classifier projector
    fails += !test(true,  99,  1024, 512);  // feature_projection
    fails += !test(true,  99,  1024, 1024); // attn QKV, out
    fails += !test(true,  99,  4096, 1024); // ffn in
    fails += !test(true,  99,  1024, 4096); // ffn out
    fails += !test(true,  99,  99,   64);   // per-head QK^T
    fails += !test(false, 99,  64,   99);   // per-head S@V
    fails += !test(false, 512, 6399, 10);   // conv0 after im2col
    // Edge cases
    fails += !test(false, 3,   3,    3);
    fails += !test(true,  5,   9,    7);
    fails += !test(false, 16,  16,   16);
    fails += !test(true,  100, 100,  100);
    return fails ? 1 : 0;
}
