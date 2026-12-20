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

// Each SIMD group shares one reconstructed key across a tile of query rows.
// A bank covers the consecutive query heads that share a KV head.
template<typename T, typename Query, typename Input, typename Params, typename Args,typename Output>
inline void kv_scores(Query q, Input keys, Params table, Args args, device Output *out,
                      uint id, threadgroup T *k, threadgroup float *z, threadgroup float *signs) {
    #pragma clang fp reassociate(off)
    uint lane=id%32, group=id/32, width=args[0], rows=args[1], d=uint(table[0]);
    uint key=group%width, tile=group/width, tiles=(rows+31)/32;
    uint bank=tile/tiles, start=(tile%tiles)*32;
    kv_decode<T,true>(keys,table,k,bank*width+key,lane,z,signs);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r=start;r<min(start+32,rows);++r) {
        size_t row=size_t(bank)*rows+r;
        float sum=0;
        if (args[2]) {
            if (lane==0) for (uint i=0;i<d;++i) sum+=float(q[row*d+i])*float(k[i]);
        } else {
            for (uint i=lane;i<d;i+=32) sum+=float(q[row*d+i])*float(k[i]);
            sum+=simd_shuffle_down(sum,16);
            sum+=simd_shuffle_down(sum,8);
            sum+=simd_shuffle_down(sum,4);
            float a=simd_shuffle(sum,1), b=simd_shuffle(sum,2), c=simd_shuffle(sum,3);
            sum=(sum+a)+(b+c);
        }
        if (lane==0) out[row*width+key]=Output(sum);
    }
}

// Decode with one SIMD group per output coordinate. Only affine rows and
// FP32 Hadamard rows in the rotated basis support independent channel reads.
template<typename T, typename Prob, typename Input, typename Params, typename Args>
inline void kv_parallel_product(Prob p, Input values, Params table, Args args,
                                device float *out, uint id) {
    uint lane=id%32, i=id/32, width=args[0], rows=args[1];
    uint d=uint(table[0]), stride=uint(table[1]), tag=uint(table[3]), bits=tag&15;
    uint row=i/d, bank=row/rows, bit=(i%d)*bits, shift=bit%8;
    uint mask=(1u<<bits)-1;
    float sum=0;
    for (uint j=lane;j<width;j+=32) {
        auto src=values+(size_t(bank)*width+j)*stride;
        auto data=src+(tag>=128 ? 8 : 12);
        uint code=uint(data[bit/8])>>shift;
        if (shift+bits>8) code|=uint(data[bit/8+1])<<(8-shift);
        code&=mask;
        float first=kv_read_float(src+4);
        float value=tag>=128 ? first*table[5+code]
                             : mix(first,kv_read_float(src+8),float(code)/float(mask));
        sum+=float(p[size_t(row)*width+j])*float(T(value));
    }
    sum=simd_sum(sum);
    if (lane==0) out[i]=sum;
}

// Eight SIMD groups reconstruct eight values into local memory.
// Each thread keeps ordered sums across tiles. Even the partial final
// tile has all groups participate in the decoder's threadgroup barriers.
template<bool Ordered=true, typename T, typename Prob, typename Input, typename Params, typename Prev, typename Args>
inline void kv_values(Prob p, Input values, Params table, Prev previous, Args args,
                      device float *out, uint id, threadgroup T *v,
                      threadgroup float *z, threadgroup float *signs) {
    #pragma clang fp reassociate(off)
    uint width=args[0], rows=args[1], lanes=args[2], first=args[3], interleaved=args[4];
    uint d=uint(table[0]), tid=id%256, simd=tid/32, group=id/256;
    uint count=rows*d, tiles=(count+1023)/1024, bank=group/tiles;
    // A small decode bank fits in one threadgroup per reduction lane.
    // The four groups visit disjoint columns and need no cross-group merge.
    if (Ordered && count<=256 && width>=32) {
        bank=group/4;
        uint l=group%4;
        if (l>=lanes) return;
        size_t i=size_t(bank)*count+tid;
        float sum=tid<count ? previous[i*lanes+l] : 0;
        uint limit=lanes==1 ? width : interleaved;
        uint offset=(l+lanes-first)%lanes;
        uint n=limit>offset ? 1+(limit-1-offset)/lanes : 0;
        uint total=n+(l==0 ? width-limit : 0);
        for (uint start=0;start<total;start+=8) {
            uint j=start+simd;
            uint key=j<n ? offset+j*lanes : limit+j-n;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            kv_decode<T,true>(values,table,v+simd*d,bank*width+min(key,width-1),
                         tid%32,z+simd*d,signs+simd*d);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid<count) {
                for (uint t=0;t<min(8u,total-start);++t) {
                    uint col=start+t;
                    uint k=col<n ? offset+col*lanes : limit+col-n;
                    sum+=float(p[(i/d)*width+k])*float(v[t*d+tid%d]);
                }
            }
        }
        if (tid<count) out[i*lanes+l]=sum;
        return;
    }
    uint pos=(group%tiles)*1024+tid;
    size_t base=size_t(bank)*count;
    float sums[4][4];
    for (uint j=0;j<4;++j) {
        uint i=pos+j*256;
        if (i<count) for (uint l=0;l<lanes;++l) sums[j][l]=Ordered ? previous[(base+i)*lanes+l] : 0.f;
    }
    for (uint start=0;start<width;start+=8) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        kv_decode<T,true>(values,table,v+simd*d,bank*width+min(start+simd,width-1),
                     tid%32,z+simd*d,signs+simd*d);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j=0;j<4;++j) {
            uint i=pos+j*256;
            if (i>=count) continue;
            size_t row=(base+i)/d;
            for (uint t=0;t<min(8u,width-start);++t) {
                uint key=start+t;
                uint l=lanes==1 || key>=interleaved ? 0 : (first+key)%4;
                sums[j][l]+=float(p[row*width+key])*float(v[t*d+i%d]);
            }
        }
    }
    for (uint j=0;j<4;++j) {
        uint i=pos+j*256;
        if (i<count) for (uint l=0;l<lanes;++l) out[(base+i)*lanes+l]=sums[j][l];
    }
}

// FP32 dense rows have tag zero. Affine and rotated centroid rows can
// address each coordinate independently without materializing a page.
template<typename Table>
inline float kv_channel(device const uchar *page, Table table, uint tag, uint d, uint row, uint i) {
    if (!tag) return reinterpret_cast<device const float *>(page)[size_t(row)*d+i];
    auto src=page+size_t(row)*uint(table[1]);
    uint bits=tag&15, mask=(1u<<bits)-1, bit=i*bits, shift=bit%8;
    auto data=src+(tag>=128 ? 8 : 12);
    uint code=uint(data[bit/8])>>shift;
    if (shift+bits>8) code|=uint(data[bit/8+1])<<(8-shift);
    code&=mask;
    float first=kv_read_float(src+4);
    return tag>=128 ? first*table[5+code] : mix(first,kv_read_float(src+8),float(code)/float(mask));
}

template<typename Q, typename K, typename V, typename A, typename M, typename S>
inline void kv_flash(Q q,K kt,V vt,A args,M maximum,S mass,
                     device const uchar *thread *keys, device const uchar *thread *values,
                     device float *out,uint id) {
    uint lane=id%32, group=id/32, width=args[0], d=args[1], rows=args[2], splits=args[3];
    uint split=group%splits, pairs=(rows+1)/2, bank=group/splits/pairs;
    uint first=2*((group/splits)%pairs), count=min(2u,rows-first);
    uint entry=args[8+split], page=entry>>16, start=entry&65535;
    uint head=bank*rows+first, mode=args[7];
    float scale=as_type<float>(int(args[6]));
    float query[2][4], acc[2][4]={{0}}, high[2]={-INFINITY,-INFINITY}, sum[2]={0,0};
    for(uint r=0;r<count;++r) for(uint i=0;i<d/32;++i)
        query[r][i]=q[(head+r)*d+lane+i*32];
    for(uint t=start;t<min(start+32,width);++t) {
        float dots[2]={0,0}, val[4];
        for(uint i=0;i<d/32;++i) {
            uint j=lane+i*32;
            float key=kv_channel(keys[page],kt,args[4],d,bank*width+t,j);
            if(mode!=1) val[i]=kv_channel(values[page],vt,args[5],d,bank*width+t,j);
            for(uint r=0;r<count;++r) dots[r]+=key*query[r][i];
        }
        for(uint r=0;r<count;++r) {
            float score=simd_sum(dots[r])*scale;
            float factor=1, weight;
            if(mode==2) {
                weight=exp(score-maximum[head+r])/mass[head+r];
            }else{
                float next=max(high[r],score);
                factor=t==start?0:exp(high[r]-next);
                weight=exp(score-next);
                high[r]=next;
                sum[r]=sum[r]*factor+weight;
            }
            if(mode!=1) for(uint i=0;i<d/32;++i) acc[r][i]=acc[r][i]*factor+val[i]*weight;
        }
    }
    for(uint r=0;r<count;++r) {
        uint base=((head+r)*splits+split)*(d+2);
        if(lane==0){out[base]=mode==2?0:high[r];out[base+1]=sum[r];}
        for(uint i=0;i<d/32;++i) out[base+2+lane+i*32]=acc[r][i];
    }
}

template<typename P,typename A>
inline void kv_merge_splits(P partials,A args,device float *out,uint id){
    uint lane=id%32,index=id/32,stride=args[1]+2,channel=index%stride,splits=args[3];
    uint base=(index/stride)*splits*stride;
    float high=-INFINITY;
    for(uint s=lane;s<splits;s+=32) high=max(high,partials[base+s*stride]);
    high=simd_max(high);
    float sum=0;
    for(uint s=lane;s<splits;s+=32){
        uint pos=base+s*stride;
        sum+=partials[pos+channel]*exp(partials[pos]-high);
    }
    sum=simd_sum(sum);
    if(lane==0)out[index]=channel==0?high:sum;
}
