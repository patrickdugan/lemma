// lemma: launch mlp grid 1 block 256
__global__ void mlp(float* ret, const float* x, const float* w, const float* b) {
    int t = threadIdx.x;
    float s = x[t] * w[t] + b[t];
    ret[t] = s > 0.0f ? s : 0.0f;
}
