// One warp per token. Map expert ids, compact rows and publish their data before the sequence change.
#include <cuda_runtime.h>
#include <stdint.h>
struct IO {
    int *lut, *limit, *remote, *local, *pos, *count;
    int8_t *live;
    float *weights;
    uint16_t *rows;
};
template<int WARPS>
__global__ void pack(const uint16_t* x, int stride, const int* ids, const float* weights, int tokens, IO io) {
    __shared__ unsigned mask;
    __shared__ int mapped[WARPS * 8];
    const int t=threadIdx.x, warp=t/32, lane=t%32;
    if(!t) mask=0;
    __syncthreads();
    int idx=warp*8+lane;
    int e=(warp<tokens && lane<8) ? ids[idx] : -1;
    int code=unsigned(e)<512 ? io.lut[e] : -1;
    int id=code>=0 && (code>>10)<*io.limit ? code&1023 : -1;
    unsigned any=__ballot_sync(0xffffffff,id>=0);
    if(lane<8 && warp<tokens) {
        io.local[idx]=id>=0 ? 512 : e;
        mapped[idx]=id;
    }
    if(!lane && any) atomicOr(&mask,1u<<warp);
    __syncthreads();
    if(!t) *io.count=__popc(mask);
    if(warp>=tokens) return;
    int row=__popc(mask & ((1u<<warp)-1));
    if(!lane) {
        io.live[warp]=any!=0;
        io.pos[warp]=row;
    }
    if(!any) return;
    if(lane<8) {
        io.remote[row*8+lane]=mapped[idx];
        io.weights[row*8+lane]=weights[idx];
    }
    const uint4* src=reinterpret_cast<const uint4*>(x+stride*warp);
    uint4* dst=reinterpret_cast<uint4*>(io.rows+4096*row);
    #pragma unroll
    for(int i=lane;i<512;i+=32) dst[i]=src[i];
    __threadfence_system();
}
extern "C" int route(cudaStream_t stream, const uint16_t* x, int stride, const int* ids,
                     const float* weights, int n, IO* io) {
    if(n<=8) pack<8><<<1,256,0,stream>>>(x,stride,ids,weights,n,*io);
    else if(n<=16) pack<16><<<1,512,0,stream>>>(x,stride,ids,weights,n,*io);
    else pack<32><<<1,1024,0,stream>>>(x,stride,ids,weights,n,*io);
    return int(cudaGetLastError());
}
