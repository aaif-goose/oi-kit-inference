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

kernel void kv_packed_bf16_scores(device const bfloat *q [[buffer(0)]],
    device const uchar *keys [[buffer(1)]], device const float *params [[buffer(2)]],
    device bfloat *out [[buffer(3)]], constant uint *args [[buffer(4)]],
    uint id [[thread_position_in_grid]]) {
    threadgroup bfloat k[256];
    threadgroup float z[256], signs[256];
    kv_scores(q,keys,params,args,out,id,k,z,signs);
}

kernel void kv_packed_bf16_values(device const bfloat *p [[buffer(0)]],
    device const uchar *values [[buffer(1)]], device const float *params [[buffer(2)]],
    device const float *previous [[buffer(3)]], device float *out [[buffer(4)]],
    constant uint *args [[buffer(5)]], uint id [[thread_position_in_grid]]) {
    threadgroup bfloat v[2048];
    threadgroup float z[2048], signs[2048];
    kv_values(p,values,params,previous,args,out,id,v,z,signs);
}

#define KV_PRODUCT(T, SUFFIX) \
kernel void kv_packed_scores_##SUFFIX(device const float *q [[buffer(0)]], \
    device const uchar *keys [[buffer(1)]], device const float *params [[buffer(2)]], \
    device float *out [[buffer(3)]], constant uint *args [[buffer(4)]], \
    uint id [[thread_position_in_grid]]) { \
    threadgroup T k[256]; \
    threadgroup float z[256], signs[256]; \
    kv_scores(q,keys,params,args,out,id,k,z,signs); \
} \
 \
kernel void kv_packed_product_##SUFFIX(device const float *p [[buffer(0)]], \
    device const uchar *values [[buffer(1)]], device const float *params [[buffer(2)]], \
    device float *out [[buffer(3)]], constant uint *args [[buffer(4)]], \
    uint id [[thread_position_in_grid]]) { \
    if (args[5]) { kv_parallel_product<T>(p,values,params,args,out,id); return; } \
    threadgroup T v[2048]; \
    threadgroup float z[2048], signs[2048]; \
    kv_values<false>(p,values,params,p,args,out,id,v,z,signs); \
}
KV_PRODUCT(float,f32)
KV_PRODUCT(half,f16)
KV_PRODUCT(bfloat,bf16)
#undef KV_PRODUCT

kernel void kv_basis(device const float *x [[buffer(0)]], device const float *params [[buffer(1)]],
    device float *out [[buffer(2)]], constant uint *args [[buffer(3)]], uint id [[thread_position_in_grid]]) {
    threadgroup float scratch[256];
    kv_transform(x,params,out,id,args[0]!=0,scratch);
}

kernel void kv_flash_pages(
    device const float *query [[buffer(0)]],
    device const float *kt [[buffer(1)]],
    device const float *vt [[buffer(2)]],
    device const int *geometry [[buffer(3)]],
    device const float *maximum [[buffer(4)]],
    device const float *mass [[buffer(5)]],
    device const uchar *k0 [[buffer(6)]],
    device const uchar *k1 [[buffer(7)]],
    device const uchar *k2 [[buffer(8)]],
    device const uchar *k3 [[buffer(9)]],
    device const uchar *k4 [[buffer(10)]],
    device const uchar *k5 [[buffer(11)]],
    device const uchar *k6 [[buffer(12)]],
    device const uchar *k7 [[buffer(13)]],
    device const uchar *v0 [[buffer(14)]],
    device const uchar *v1 [[buffer(15)]],
    device const uchar *v2 [[buffer(16)]],
    device const uchar *v3 [[buffer(17)]],
    device const uchar *v4 [[buffer(18)]],
    device const uchar *v5 [[buffer(19)]],
    device const uchar *v6 [[buffer(20)]],
    device const uchar *v7 [[buffer(21)]],
    device float *output [[buffer(22)]], uint id [[thread_position_in_grid]]) {
device const uchar *keys[8]={reinterpret_cast<device const uchar *>(k0),reinterpret_cast<device const uchar *>(k1),reinterpret_cast<device const uchar *>(k2),reinterpret_cast<device const uchar *>(k3),reinterpret_cast<device const uchar *>(k4),reinterpret_cast<device const uchar *>(k5),reinterpret_cast<device const uchar *>(k6),reinterpret_cast<device const uchar *>(k7)};
device const uchar *values[8]={reinterpret_cast<device const uchar *>(v0),reinterpret_cast<device const uchar *>(v1),reinterpret_cast<device const uchar *>(v2),reinterpret_cast<device const uchar *>(v3),reinterpret_cast<device const uchar *>(v4),reinterpret_cast<device const uchar *>(v5),reinterpret_cast<device const uchar *>(v6),reinterpret_cast<device const uchar *>(v7)};
kv_flash(query,kt,vt,geometry,maximum,mass,keys,values,output,id);
}

kernel void kv_flash_merge(device const float *partials [[buffer(0)]],device const int *geometry [[buffer(1)]],
    device float *output [[buffer(2)]],uint id [[thread_position_in_grid]]) {
    kv_merge_splits(partials,geometry,output,id);
}
