#include <cuda_runtime.h>

__global__ void kernel(const float* input, float* output, int* count, int n){
    
    extern __shared__ int s[];

    int tid = threadIdx.x;
    int f = input[tid] !=0.0f ? 1 : 0;
    s[tid] = f;
    __syncthreads();

    for(int off = 1;off<n; off <<=1){
        int add = tid >= off ? s[tid-off] : 0;
        __syncthreads();
        s[tid] += add;
        __syncthreads();
    }
    int incl = s[tid]; // inclusive position
    int excl = incl - f;

    if(f) output[excl] = input[tid];
    if(tid == n-1) *count = incl;

}

void solve(const float* input, float* output, int* count, int n) {
    // TODO
    float* ip_d;
    float* op_d;
    int* c_d;
    cudaMalloc((void**)&ip_d,sizeof(float)*n);
    cudaMalloc((void**)&c_d,sizeof(int));
    cudaMalloc((void**)&op_d,sizeof(float)*n);
    
    cudaMemcpy(ip_d,input,sizeof(float)*n,cudaMemcpyHostToDevice);
    int smem_sz = sizeof(int)*n;
    kernel<<<1,n,smem_sz>>>(ip_d,op_d,c_d,n);

    cudaMemcpy(count,c_d,sizeof(int),cudaMemcpyDeviceToHost);

    cudaMemcpy(output,op_d,sizeof(float)*(*count),cudaMemcpyDeviceToHost);

    cudaFree(ip_d);
    cudaFree(op_d);
    cudaFree(c_d);
}
