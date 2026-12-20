// One 32-lane SIMD group owns a complete vector. Byte loads support odd strides.
inline void kv_write_float(device uchar *p, float x) {
    uint u = as_type<uint>(x);
    for (uint j=0; j<4; ++j) p[j] = uchar(u >> (8*j));
}
template<typename Ptr> inline float kv_read_float(Ptr p) {
    return as_type<float>(uint(p[0]) | uint(p[1])<<8 | uint(p[2])<<16 | uint(p[3])<<24);
}

// Normalized H D on input and D H on output. Each SIMD group owns its slice.
template<typename Signs>
inline void kv_wht(threadgroup float *x, Signs signs, uint lane, uint d, bool inverse) {
    if (!inverse) for (uint i=lane;i<d;i+=32) x[i]*=signs[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step=1;step<d;step*=2) {
        for (uint i=lane;i<d/2;i+=32) {
            uint lo=(i/step)*2*step+i%step;
            float a=x[lo], b=x[lo+step];
            x[lo]=a+b;
            x[lo+step]=a-b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i=lane;i<d;i+=32) x[i]*=rsqrt(float(d))*(inverse ? signs[i] : 1.f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template<typename Input, typename Params>
inline void kv_transform(Input src, Params table, device float *dst, uint id, bool inverse,
                         threadgroup float *x) {
    uint d=uint(table[0]), lane=id%32;
    size_t base=size_t(id/32)*d;
    for (uint i=lane;i<d;i+=32) x[i]=src[base+i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    kv_wht(x,table+5+uint(table[4]),lane,d,inverse);
    for (uint i=lane;i<d;i+=32) dst[base+i]=x[i];
}

template<typename Input, typename Params, typename T>
inline void kv_pack(Input src, Params table, device T *dst,
                    uint row, uint lane, threadgroup float *x, threadgroup float *z,
                    threadgroup uint *codes) {
    uint d=uint(table[0]), stride=uint(table[1]), tag=uint(table[3]);
    uint bits=tag & 15, levels=uint(table[4]);
    bool prod=tag==196, turbo=tag>=128;
    auto centers=table+5; auto rotation=centers+levels; auto proj=rotation+d*d;
    src += size_t(row)*d;
    dst += size_t(row)*stride;
    float lo=INFINITY, hi=-INFINITY, sum=0;
    for (uint i=lane;i<d;i+=32) {
        float v=float(src[i]);
        x[i]=v;
        lo=min(lo,v); hi=max(hi,v); sum+=v*v;
    }
    lo=simd_min(lo); hi=simd_max(hi);
    float norm=sqrt(simd_sum(sum));
    if (lane==0) {
        dst[0]=uchar(d); dst[1]=uchar(d>>8); dst[2]=uchar(table[2]); dst[3]=uchar(tag);
        kv_write_float(dst+4,turbo?norm:lo);
        if (!turbo) kv_write_float(dst+8,hi);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool wht=(tag&240)==160;
    if (wht) kv_wht(x,rotation,lane,d,false);
    for (uint i=lane;i<d;i+=32) {
        if (turbo) {
            float a=wht ? x[i] : 0;
            if (!wht) for (uint j=0;j<d;++j) a+=rotation[i*d+j]*x[j];
            uint c=0;
            while (c+1<levels && 2*a>norm*(centers[c]+centers[c+1])) ++c;
            codes[i]=c;
            z[i]=norm*centers[c];
        } else {
            float t=hi==lo?0:clamp((x[i]-lo)/(hi-lo),0.f,1.f);
            codes[i]=uint(floor(t*float((1u<<bits)-1)+0.5f));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (prod) {
        sum=0;
        for (uint i=lane;i<d;i+=32) {
            float r=x[i];
            for (uint j=0;j<d;++j) r-=rotation[j*d+i]*z[j];
            x[i]=r;
            sum+=r*r;
        }
        float gamma=sqrt(simd_sum(sum));
        if (lane==0) kv_write_float(dst+stride-4,gamma);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i=lane;i<d;i+=32) {
            float a=0;
            for (uint j=0;j<d;++j) a+=proj[i*d+j]*x[j];
            if (a>=0) codes[i]|=8;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // A single writer per byte also handles three-bit codes spanning two bytes.
    for (uint b=lane;b<(d*bits+7)/8;b+=32) {
        uint j=b*8/bits, shift=(b*8)%bits, word=codes[j]>>shift;
        for (uint s=bits-shift;s<8 && ++j<d;s+=bits) word|=codes[j]<<s;
        dst[(turbo?8:12)+b]=uchar(word);
    }
}

template<typename T, bool Attention=false, typename Input, typename Params, typename Output>
inline void kv_decode(Input src, Params table, Output dst,
                      uint row, uint lane, threadgroup float *z, threadgroup float *signs) {
    uint d=uint(table[0]), stride=uint(table[1]), tag=uint(table[3]);
    uint bits=tag&15, levels=uint(table[4]);
    bool prod=tag==196, turbo=tag>=128;
    auto centers=table+5; auto rotation=centers+levels; auto proj=rotation+d*d;
    src+=size_t(row)*stride;

    float first=kv_read_float(src+4);
    auto data=src+(turbo?8:12);
    for (uint i=lane;i<d;i+=32) {
        uint bit=i*bits, shift=bit%8, code=uint(data[bit/8])>>shift;
        if (shift+bits>8) code|=uint(data[bit/8+1])<<(8-shift);
        code&=(1u<<bits)-1;
        if (turbo) {
            z[i]=first*centers[code&(levels-1)];
            if (prod) signs[i]=(code&8)?1.f:-1.f;
        } else {
            dst[i]=T(mix(first,kv_read_float(src+8),float(code)/float((1u<<bits)-1)));
        }
    }
    if (!turbo) return;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tag&240)==160) {
        if (!Attention || table[2]!=1) kv_wht(z,rotation,lane,d,true);
        for (uint i=lane;i<d;i+=32)
            dst[i]=T(table[2]==2 ? clamp(z[i],-65504.f,65504.f) : z[i]);
        return;
    }
    float scale=prod ? 1.2533141373155f*kv_read_float(src+stride-4)/float(d) : 0;
    for (uint i=lane;i<d;i+=32) {
        float a=0, b=0;
        for (uint j=0;j<d;++j) {
            a+=rotation[j*d+i]*z[j];
            if (prod) b+=proj[j*d+i]*signs[j];
        }
        float v=a+b*scale;
        if (table[2]==2) v=clamp(v,-65504.f,65504.f);
        dst[i]=T(v);
    }
}

template<typename Input, typename Params, typename T>
inline void kv_unpack(Input src, Params table, device T *dst,
                      uint row, uint lane, threadgroup float *z, threadgroup float *signs) {
    kv_decode<T>(src,table,dst+size_t(row)*uint(table[0]),row,lane,z,signs);
}
