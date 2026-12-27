// Ling 3.3. Each block handles one layer, including all speculative positions.
// Bucketed recency. Never evict a row referenced anywhere in this batch.
#include <cuda_runtime.h>
#include <stdint.h>
using V = uint4;
struct Rows {
    V *a, *b, *c, *d;
    float *g1, *ga, *g2;
};
struct State {
    int step, count;
    int map[512], inverse[512], age[512], misses[512], uses[512];
    int src[512], dst[512];
};
__global__ void select_rows(State* state, int* ids, int* out, int n, int slots, Rows src, Rows dst) {
    __shared__ int request[512], keep[512], hist[32], victims[512], count;
    int t = threadIdx.x;
    request[t] = keep[t] = 0;
    if (t < 32) hist[t] = 0;
    if (!t) { count = 0; ++state->step; }
    __syncthreads();
    int e = t < n ? ids[t] : -1;
    bool live = unsigned(e) < 512;
    if (live) atomicAdd(request+e,1);
    __syncthreads();
    int old = state->map[t] - 1;
    int rank = -1;
    if (request[t]) {
        state->uses[t] += request[t];
        if (old >= 0) keep[old] = 1;
        else {
            rank = atomicAdd(&count,1);
            ++state->misses[t];
        }
    }
    __syncthreads();
    int step = state->step;
    bool free_row = t < slots && !keep[t];
    int prior = state->age[t];
    int bucket = prior ? __clz(unsigned(step - prior)) : 0;
    int pos = 0;
    if (free_row) pos = atomicAdd(hist + bucket,1);
    else if (keep[t]) state->age[t] = step;
    __syncthreads();
    if (t < 32) {
        int x = hist[t];
        #pragma unroll
        for (int offset=1; offset<32; offset*=2) {
            int y = __shfl_up_sync(0xffffffff,x,offset);
            if (t >= offset) x += y;
        }
        hist[t] = x;
    }
    __syncthreads();
    if (free_row) {
        int idx = pos + (bucket ? hist[bucket-1] : 0);
        if (idx < count) {
            victims[idx] = t;
            int evict = state->inverse[t] - 1;
            if (evict >= 0) state->map[evict] = 0;
        }
    }
    __syncthreads();
    if (rank >= 0) {
        int v = victims[rank];
        state->age[v] = step;
        state->map[t] = v + 1;
        state->inverse[v] = t + 1;
        state->src[rank] = t;
        state->dst[rank] = v;
        dst.g1[v] = src.g1[t]; dst.ga[v] = src.ga[t]; dst.g2[v] = src.g2[t];
    }
    if (!t) state->count = count;
    __syncthreads();
    if (t < n) out[t] = live ? state->map[e] - 1 : slots;
}
// Sizes in 16-byte vectors for H=4096, I=1280. Contiguous expert-major kernel layout.
__global__ void fill_rows(const State* state, Rows src, Rows dst) {
    constexpr int A=327680, B=163840, C=40960, D=20480, TOTAL=A+B+C+D;
    int count=state->count;
    for (int x=blockIdx.x * blockDim.x + threadIdx.x; x<count*TOTAL; x+=gridDim.x*blockDim.x) {
        int r=x/TOTAL, off=x-r*TOTAL, e=state->src[r], v=state->dst[r];
        if(off<A) dst.a[v*A+off]=src.a[e*A+off];
        else if(off<A+B) dst.b[v*B+off-A]=src.b[e*B+off-A];
        else if(off<A+B+C) dst.c[v*C+off-A-B]=src.c[e*C+off-A-B];
        else dst.d[v*D+off-A-B-C]=src.d[e*D+off-A-B-C];
    }
}
extern "C" int update(cudaStream_t stream, State* state, int* ids, int* out, int n, int slots,
                       Rows* src, Rows* dst, int blocks) {
    select_rows<<<1,512,0,stream>>>(state,ids,out,n,slots,*src,*dst);
    fill_rows<<<blocks,256,0,stream>>>(state,*src,*dst);
    return int(cudaGetLastError());
}
