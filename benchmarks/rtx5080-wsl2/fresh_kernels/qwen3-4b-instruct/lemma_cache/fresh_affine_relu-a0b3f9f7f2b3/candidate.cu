/// lemma: launch affine_relu grid 1 block 256
__global__ void affine_relu(float* ret, const float* x, const float* w, const float* b) {
    int v0 = threadIdx.x;
    float t0 = x[v0] * w[v0];
    float t1 = t0 + b[v0];
    ret[v0] = t1 > 0.0f ? t1 : 0.0f;
}
