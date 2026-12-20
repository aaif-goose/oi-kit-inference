#define KV_ENTRY(T, SUFFIX) \
kernel void kv_pack_##SUFFIX(device const T *x [[buffer(0)]], device const float *params [[buffer(1)]], \
    device uchar *out [[buffer(2)]], uint id [[thread_position_in_grid]]) { \
    threadgroup float a[512], b[512]; threadgroup uint c[512]; \
    kv_pack(x,params,out,id/32,id%32,a,b,c); \
} \
kernel void kv_unpack_##SUFFIX(device const uchar *x [[buffer(0)]], device const float *params [[buffer(1)]], \
    device T *out [[buffer(2)]], uint id [[thread_position_in_grid]]) { \
    threadgroup float a[512], b[512]; \
    kv_unpack(x,params,out,id/32,id%32,a,b); \
}
KV_ENTRY(float,f32)
KV_ENTRY(half,f16)
KV_ENTRY(bfloat,bf16)
#undef KV_ENTRY
