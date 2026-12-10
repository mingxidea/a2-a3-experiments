// CPU inference translation of upstream BiWKV4 CUDA forward.
// Same FP32 token splitting, max shifts, self boost, and epsilon.
#include <algorithm>
#include <cmath>
#include <cstddef>

constexpr int Partitions = 32;
constexpr float Floor = -1e38f;
constexpr float Epsilon = 1.e-6f;
struct Accum {
    float numerator = 0, denominator = 0, log_scale = Floor;
};
static void join(Accum& dest, const Accum& other, float decay) {
    float scaled = other.log_scale - decay;
    float next = std::max(dest.log_scale, scaled);
    float old_weight=std::exp(dest.log_scale-next), add_weight=std::exp(scaled-next);
    dest.numerator=dest.numerator*old_weight+other.numerator*add_weight;
    dest.denominator=dest.denominator*old_weight+other.denominator*add_weight;
    dest.log_scale=next;
}
static void add(Accum& dest,float key,float v) {
    join(dest,Accum{v,1,key},0);
}
extern "C" __declspec(dllexport) void biwkv_cpu(
    int B,int T,int C,const float* weight,const float* boost,
    const float* keys,const float* values,float* output
) {
    int block=(T+Partitions-1)/Partitions;
    int valid=(T+block-1)/block;
    #pragma omp parallel for schedule(static)
    for (int bc=0;bc<B*C;++bc) {
        int channel=bc%C;
        std::size_t offset=static_cast<std::size_t>(bc/C)*T*C+channel;
        const float* k=keys+offset;
        const float* v=values+offset;
        float* y=output+offset;
        float w=weight[channel],u=boost[channel];
        Accum right_part[Partitions],left_part[Partitions];
        for(int q=0;q<valid;++q) {
            int begin=q*block,end=std::min(begin+block,T);
            for(int i=begin;i<end;++i) {
                add(right_part[q],k[i*C]-w*(i-begin),v[i*C]);
                int j=2*begin+(end-begin)-1-i;
                add(left_part[q],k[j*C]-w*(end-j),v[j*C]);
            }
        }
        for(int q=0;q<valid;++q) {
            int begin=q*block,end=std::min(begin+block,T);
            Accum left,right;
            for(int j=0;j<q;++j) join(left,left_part[j],w*((q-j-1)*block));
            for(int j=q;j<valid;++j) join(right,right_part[j],w*((j-q)*block));
            float self_start=std::exp(k[begin*C]-right.log_scale);
            right.numerator-=self_start*v[begin*C];
            right.denominator-=self_start;
            for(int i=begin;i<end;++i) {
                int at=i*C;
                float self=u+k[at];
                float shift=std::max(std::max(left.log_scale,right.log_scale),self);
                float ew_left=std::exp(left.log_scale-shift),ew_right=std::exp(right.log_scale-shift);
                float ew_self=std::exp(self-shift);
                y[at]=(right.numerator*ew_right+left.numerator*ew_left+ew_self*v[at])/
                    (right.denominator*ew_right+left.denominator*ew_left+ew_self+Epsilon);
                left.log_scale-=w;
                add(left,k[at],v[at]);
                if(i+1<end) {
                    int following=(i+1)*C;
                    float next=std::max(right.log_scale+w,k[following]+w);
                    float ew_old=std::exp(right.log_scale+w-next),ew_drop=std::exp(k[following]+w-next);
                    right.numerator=ew_old*right.numerator-ew_drop*v[following];
                    right.denominator=ew_old*right.denominator-ew_drop;
                    right.log_scale=next;
                }
            }
        }
    }
}

