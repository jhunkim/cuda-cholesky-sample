#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>

// 16x16 행렬
#define MAT_SIZE 16
#define MAT_ELEMENTS 256

/**
 * @brief 초저지연 단일 16x16 Cholesky Decomposition 커널 (Batch = 1)
 * L4 GPU에서 최소 사이클을 달성하기 위해 1개의 Warp(32 스레드)만 사용합니다.
 */
__global__ void singleCholesky16x16(const float *__restrict__ A_in, float *__restrict__ L_out)
{
    // 스레드 ID (0 ~ 31)
    int tid = threadIdx.x;

    // Shared Memory 할당 [ROW][COL]
    // 뱅크 충돌(Bank Conflict)을 완벽히 제거하기 위해 COL(16)을 17로 패딩
    __shared__ float s_A[MAT_SIZE][MAT_SIZE + 1];

    // 1. 글로벌 메모리 -> 공유 메모리로 행렬 로드
    // 32개 스레드가 각각 8번씩 읽어 256개의 요소를 로드합니다.
    // 메모리 접근이 병합(Coalesced)되도록 인덱스를 계산합니다.
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        int idx = tid + i * 32;
        int r = idx / 16;
        int c = idx % 16;
        s_A[r][c] = A_in[idx];
    }

    // 로드 완료 동기화 (블록 전체 동기화가 아닌 가벼운 워프 동기화)
    __syncwarp();

    // 2. Cholesky Decomposition (Right-looking)
    // 앞의 16개 스레드만 실제 연산에 참여합니다 (각 스레드가 1개의 행(Row)을 전담)
    if (tid < MAT_SIZE) {
        // 루프 완전 언롤링: 루프 오버헤드와 분기 예측 실패를 제거
        #pragma unroll
        for (int j = 0; j < MAT_SIZE; j++) {

            // a) 대각 성분 계산 (rsqrtf 사용)
            float inv_diag;
            if (tid == j) {
                // sqrtf 후 나눗셈을 하는 대신, 하드웨어 내장 rsqrtf(역수 제곱근)를 사용하여 사이클 단축
                inv_diag = rsqrtf(s_A[j][j]);
                s_A[j][j] = 1.0f / inv_diag; // L 행렬의 대각 성분 저장
            }

            // b) j번째 스레드가 계산한 역수(inv_diag)를 0~15번 모든 스레드에 1사이클만에 브로드캐스트
            inv_diag = __shfl_sync(0x0000FFFF, inv_diag, j);

            // c) 열(Column) 업데이트: 나눗셈 대신 브로드캐스트 받은 역수를 곱합니다.
            if (tid > j) {
                s_A[tid][j] *= inv_diag;
            }
            __syncwarp(0x0000FFFF);

            // d) 하위 행렬(Submatrix) 업데이트
            if (tid > j) {
                float l_ij = s_A[tid][j];
                #pragma unroll
                for (int k = j + 1; k <= tid; k++) { // k <= tid 로 하삼각(Lower triangular) 부분만 연산
                    s_A[tid][k] -= l_ij * s_A[k][j];
                }
            }
            __syncwarp(0x0000FFFF);
        }
    }

    // 3. 연산 완료된 행렬을 공유 메모리 -> 글로벌 메모리로 저장
    // 상삼각(Upper) 부분은 0으로 채워서 반환
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        int idx = tid + i * 32;
        int r = idx / 16;
        int c = idx % 16;
        float val = (r >= c) ? s_A[r][c] : 0.0f;
        L_out[idx] = val;
    }
}

int main() {
    size_t size = MAT_ELEMENTS * sizeof(float);

    float *h_A = (float *)malloc(size);
    float *h_L = (float *)malloc(size);

    // 양의 정부호(Positive-Definite) 행렬 생성
    for (int i = 0; i < MAT_SIZE; i++) {
        for (int j = 0; j < MAT_SIZE; j++) {
            if (i == j) h_A[i * 16 + j] = 20.0f;
            else h_A[i * 16 + j] = 1.0f;
        }
    }

    float *d_A, *d_L;
    cudaMalloc((void **)&d_A, size);
    cudaMalloc((void **)&d_L, size);
    cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);

    // L4 성능 최적화: 단일 배치, 단일 16x16 행렬이므로 1블록, 1워프(32스레드)만 할당
    int blocksPerGrid = 1;
    int threadsPerBlock = 32;

    printf("Launching Single Matrix Cholesky Kernel: %d block, %d threads\n", blocksPerGrid, threadsPerBlock);

    // Warm-up (초기 오버헤드 제거)
    singleCholesky16x16<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_L);
    cudaDeviceSynchronize();

    // 시간 측정 (매우 짧은 시간이므로 수만 번 반복하여 평균 측정)
    int iterations = 10000;
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    for(int i=0; i<iterations; i++) {
        singleCholesky16x16<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_L);
    }
    cudaEventRecord(stop);
    cudaDeviceSynchronize();

    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    float avg_ms = milliseconds / iterations;

    printf("Total Time for %d iterations: %.4f ms\n", iterations, milliseconds);
    printf("Average Time per matrix: %.6f ms (%.2f ns)\n", avg_ms, avg_ms * 1e6);

    // 결과 복사 및 검증
    cudaMemcpy(h_L, d_L, size, cudaMemcpyDeviceToHost);

    // A = L * L^T 검증
    bool passed = true;
    for (int i = 0; i < MAT_SIZE; i++) {
        for (int j = 0; j < MAT_SIZE; j++) {
            float sum = 0.0f;
            for (int k = 0; k < MAT_SIZE; k++) {
                // L은 하삼각 행렬이므로 L[i][k] * L[j][k]
                sum += h_L[i * 16 + k] * h_L[j * 16 + k];
            }
            if (fabs(sum - h_A[i * 16 + j]) > 1e-4) {
                printf("Verification failed at [%d][%d]: Expected %.4f, Got %.4f\n", i, j, h_A[i * 16 + j], sum);
                passed = false;
                break;
            }
        }
        if (!passed) break;
    }

    if (passed) {
        printf("Verification PASSED: L * L^T == A\n");
    }

    // 메모리 해제
    cudaFree(d_A); cudaFree(d_L);
    free(h_A); free(h_L);

    return 0;
}