// ======================================================================
// Dolus TAE — src/zero/eval_net.h
// 책임: 희소 기물·규칙 특징 → 증분 누산 256 → 은닉 128 → WDL·Progress·Policy.
// Progress는 단일 sigmoid, Policy는 출발·도착·승격/캐슬링 공유 투영 + 수별 저차원 보정.
// 평가망·탐색망을 하나의 CRC 파일에 보존하여 서로 다른 시점의 망을 혼합하지 않는다.
// ======================================================================
#pragma once
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstring>
#include <memory>
#include <vector>
#include "features.h"
#include "policy.h"
#include "search_net.h"
#include "../util/fileio.h"
#include "../util/rng.h"

namespace dolus::zero {
enum WDLClass { WDL_WIN=0, WDL_DRAW=1, WDL_LOSS=2, WDL_NB=3 };
inline float sigmoid(float z) { const double a=std::exp(-std::abs(double(z))); return float(z>=0?1/(1+a):a/(1+a)); }
inline float clip_act(float x) { return std::max(0.f,std::min(1.f,x)); }
inline float clip_grad(float x) { return x>0 && x<1 ? 1.f:0.f; }
inline float dot(const float* a,const float* b,int n) {
    float s[8]={}; int i=0; for(;i+8<=n;i+=8) for(int j=0;j<8;++j) s[j]+=a[i+j]*b[i+j];
    for(;i<n;++i) s[0]+=a[i]*b[i];
    return s[0]+s[1]+s[2]+s[3]+s[4]+s[5]+s[6]+s[7];
}
inline void axpy(int n,float a,const float* x,float* y) { for(int i=0;i<n;++i) y[i]+=a*x[i]; }
struct NetConfig {
    int d=256, mlp=128, kind=TK_PIECE;
    uint32_t tokens=FEATURE_MASK;
    bool valid() const {return d>=8&&d<=1024&&mlp>=8&&mlp<=512&&kind==TK_PIECE&&tokens&&!(tokens&~FEATURE_MASK);}
    bool operator==(const NetConfig& o) const {return d==o.d&&mlp==o.mlp&&tokens==o.tokens&&kind==o.kind;}
};
constexpr int POLICY_SHARED=64+64+7, POLICY_RANK=8, POLICY_CHANNELS=POLICY_SHARED+POLICY_RANK;
inline int move_tag(Move m) {
    if(is_castle(m)) return move_flags(m)==FLAG_QUEEN_CASTLE ? 6:5;
    return is_promotion(m)?1+int(promotion_type(m))-int(KNIGHT):0;
}
class Net {
public:
    NetConfig cfg;
    std::vector<float> w;
    SearchNet search;
    size_t emb[TOKEN_NB]={}, accB, hiddenW, hiddenB, wdlW, wdlB, progressW, progressB, policyW, policyB, moveW, moveB;
    explicit Net(const NetConfig& c=NetConfig()):cfg(c) {
        size_t n=0; auto take=[&](size_t k){auto o=n;n+=k;return o;};
        for(int t=0;t<TOKEN_NB;++t) emb[t]=take(size_t(token_feats(t))*c.d);
        accB=take(c.d); hiddenW=take(size_t(c.d)*c.mlp); hiddenB=take(c.mlp);
        wdlW=take(3*c.mlp); wdlB=take(3); progressW=take(c.mlp); progressB=take(1);
        policyW=take(size_t(POLICY_CHANNELS)*c.mlp); policyB=take(POLICY_CHANNELS);
        moveW=take(size_t(POLICY_NB)*POLICY_RANK); moveB=take(POLICY_NB);
        w.resize(n);
    }
    void init(uint64_t seed) {
        util::Rng rng(seed);
        auto fill=[&](size_t o,size_t n,float r){for(size_t i=0;i<n;++i) w[o+i]=float((rng.real01()*2-1)*r);};
        std::fill(w.begin(),w.end(),0.f);
        fill(0,accB,.035f);
        std::fill_n(w.data()+accB,cfg.d,.3f);
        fill(hiddenW,size_t(cfg.d)*cfg.mlp,float(std::sqrt(6.0/cfg.d)));
        std::fill_n(w.data()+hiddenB,cfg.mlp,.2f);
        fill(wdlW,3*cfg.mlp,.05f); fill(progressW,cfg.mlp,.05f);
        fill(policyW,size_t(POLICY_CHANNELS)*cfg.mlp,.05f); fill(moveW,size_t(POLICY_NB)*POLICY_RANK,.1f);
        search.init(seed^0x544145ULL);
    }
    void write(util::BinWriter& b) const {
        b.bytes("TAEN",4); b.u32(1); b.u32(cfg.d); b.u32(cfg.mlp); b.u32(cfg.tokens);
        b.u64(w.size()); b.f32_array(w.data(),w.size());
        b.u64(search.steps); b.u64(search.w.size()); b.f32_array(search.w.data(),search.w.size());
    }
    static std::shared_ptr<Net> read(util::BinReader& r,std::string* err=nullptr) {
        auto fail=[&](const char* m)->std::shared_ptr<Net>{if(err)*err=m;return {};};
        char magic[4]={};r.bytes(magic,4);if(std::memcmp(magic,"TAEN",4)||r.u32()!=1) return fail("TAE 망 형식이 아닙니다 (새 실행 필요)");
        NetConfig c;c.d=int(r.u32());c.mlp=int(r.u32());c.tokens=r.u32();uint64_t n=r.u64();
        if(!r.ok()||!c.valid())return fail("TAE 망 구조 오류");
        auto net=std::make_shared<Net>(c);
        if(n!=net->w.size())return fail("TAE 평가망 크기 오류");
        r.f32_array(net->w.data(),net->w.size());
        net->search.steps=r.u64();if(r.u64()!=SearchNet::COUNT)return fail("TAE 탐색망 크기 오류");
        r.f32_array(net->search.w.data(),net->search.w.size());
        if(!r.ok())return fail("TAE 파일 잘림");
        for(float x:net->w)if(!std::isfinite(x))return fail("평가망 수치 오류");
        for(float x:net->search.w)if(!std::isfinite(x))return fail("탐색망 수치 오류");
        return net;
    }
    bool save(const std::string& path) const {util::BinWriter b;write(b);b.u32(util::crc32(b.data()));return util::atomic_save(path,b.data(),false);}
    static std::shared_ptr<Net> load(const std::string& path,std::string* err=nullptr){
        std::vector<uint8_t> v;if(!util::read_file(path,v)||v.size()<8){if(err)*err="망 읽기 실패";return {};}
        util::BinReader tail(v.data()+v.size()-4,4);if(tail.u32()!=util::crc32(v.data(),v.size()-4)){if(err)*err="망 CRC 오류";return {};}
        util::BinReader r(v.data(),v.size()-4);auto net=read(r,err);if(r.remaining()){if(err)*err="망 길이 오류";return {};}return net;
    }
};
// 희소 특징의 중복 개수도 보존한다. 바뀐 행만 더하고 빼며 double 누산으로 드리프트를 줄인다.
struct FirstLayerCache {
    std::vector<std::pair<size_t,float>> active;
    std::vector<double> sum;
    const Net* owner=nullptr;
    uint64_t hits=0,misses=0;
    void clear(){active.clear();sum.clear();owner=nullptr;hits=misses=0;}
    void get(const Net& net,std::vector<std::pair<size_t,float>> a,float* out) {
        std::sort(a.begin(),a.end());
        size_t n=0;for(const auto& p:a){if(n&&a[n-1].first==p.first)a[n-1].second+=p.second;else a[n++]=p;}a.resize(n);
        int d=net.cfg.d;
        if(owner!=&net||sum.size()!=size_t(d)){active.clear();sum.assign(net.w.data()+net.accB,net.w.data()+net.accB+d);owner=&net;}
        size_t i=0,j=0;
        while(i<active.size()||j<a.size()) {
            size_t row;float diff;
            if(j==a.size()||(i<active.size()&&active[i].first<a[j].first)){row=active[i].first;diff=-active[i++].second;}
            else if(i==active.size()||a[j].first<active[i].first){row=a[j].first;diff=a[j++].second;}
            else {row=a[j].first;diff=a[j++].second-active[i++].second;}
            if(diff==0){++hits;continue;} ++misses;
            for(int k=0;k<d;++k)sum[k]+=double(diff)*net.w[row+k];
        }
        active.swap(a);for(int k=0;k<d;++k)out[k]=float(sum[k]);
    }
};
class Pass {
    struct Row{
        std::vector<float> a,h,ca,ch,y,prob,logp,dy,da;
        std::vector<Move> legal;
        std::vector<std::pair<size_t,float>> active;
        std::array<float,3> wdl{},wdllog{},progress{};
    };
    std::vector<Row> rows_;
    static void softmax(std::vector<float>& x,std::vector<float>& p){
        p.resize(x.size());if(x.empty())return;float mx=*std::max_element(x.begin(),x.end());double sum=0;
        for(float z:x)sum+=std::exp(double(z-mx));
        for(size_t k=0;k<x.size();++k){x[k]=float(double(x[k]-mx)-std::log(sum));p[k]=std::exp(x[k]);}
    }
public:
    void forward(const Net& net,const Features* const* fs,int B,float* out=nullptr,const float* scale=nullptr,
                 const int* slotOff=nullptr,float* wdlOut=nullptr,float* tOut=nullptr,const std::vector<Move>* legal=nullptr,FirstLayerCache* cache=nullptr){
        rows_.resize(B);int d=net.cfg.d,h=net.cfg.mlp;const float* w=net.w.data();
        for(int b=0;b<B;++b){
            Row& r=rows_[b];const Features& f=*fs[b];r.active.clear();r.a.resize(d);r.ca.resize(d);r.h.resize(h);r.ch.resize(h);
            for(int s=0;s<f.slots;++s)if(!slotOff||slotOff[b]!=s)
                for(int k=f.start[s];k<f.start[s+1];++k){
                    int t=f.info[k];float x=f.value(k)*(scale?scale[b*TOKEN_NB+t]:1.f);
                    if(x!=0)r.active.emplace_back(net.emb[t]+size_t(f.idx[k])*d,x);
                }
            if(cache&&B==1&&!scale&&!slotOff)cache->get(net,r.active,r.a.data());
            else {
                // double 누산 기준을 캐시 경로와 동일하게 유지한다.
                std::vector<double> sum(w+net.accB,w+net.accB+d);
                for(auto [o,x]:r.active)for(int k=0;k<d;++k)sum[k]+=double(x)*w[o+k];
                for(int k=0;k<d;++k)r.a[k]=float(sum[k]);
            }
            for(int k=0;k<d;++k)r.ca[k]=clip_act(r.a[k]);
            for(int k=0;k<h;++k){r.h[k]=w[net.hiddenB+k]+dot(w+net.hiddenW+size_t(k)*d,r.ca.data(),d);r.ch[k]=clip_act(r.h[k]);}
            std::vector<float> z(3),p;
            for(int k=0;k<3;++k)z[k]=w[net.wdlB+k]+dot(w+net.wdlW+size_t(k)*h,r.ch.data(),h);
            softmax(z,p);std::copy_n(z.data(),3,r.wdllog.data());std::copy_n(p.data(),3,r.wdl.data());
            const float t=sigmoid(w[net.progressB]+dot(w+net.progressW,r.ch.data(),h));r.progress.fill(t);
            if(out)out[b]=(p[0]-p[2])*t;
            if(wdlOut)std::copy_n(p.data(),3,wdlOut+b*3);
            if(tOut)std::fill_n(tOut+b*3,3,t);
            r.legal=legal?legal[b]:std::vector<Move>{};r.logp.resize(r.legal.size());r.y.resize(POLICY_CHANNELS);
            if(!r.legal.empty()){
                for(int k=0;k<POLICY_CHANNELS;++k)r.y[k]=w[net.policyB+k]+dot(w+net.policyW+size_t(k)*h,r.ch.data(),h);
                for(size_t k=0;k<r.legal.size();++k){Move m=r.legal[k];int id=policy_index(m);assert(id>=0);
                    r.logp[k]=r.y[from_sq(m)]+r.y[64+to_sq(m)]+r.y[128+move_tag(m)]+w[net.moveB+id]+dot(w+net.moveW+size_t(id)*POLICY_RANK,r.y.data()+POLICY_SHARED,POLICY_RANK);}
            }
            softmax(r.logp,r.prob);
        }
    }
    const std::vector<float>& policy_prob(int b)const{return rows_[b].prob;}
    float policy_nll(int b,int j)const{return -rows_[b].logp[j];}
    const float* wdl_prob(int b)const{return rows_[b].wdl.data();}
    const float* progress_prob(int b)const{return rows_[b].progress.data();}
    float wdl_nll(int b,int j)const{return -rows_[b].wdllog[j];}
    const float* input_grad(const Net&,int b,int)const{return rows_[b].da.data();}
    void backward(const Net& net,const Features* const*,const float* dOut,float* g,const float* dWdl=nullptr,const float* dProg=nullptr,const std::vector<float>* dPol=nullptr){
        int d=net.cfg.d,h=net.cfg.mlp;const float* w=net.w.data();
        for(size_t b=0;b<rows_.size();++b){
            Row& r=rows_[b];std::vector<float> dh(h,0.f),dy(POLICY_CHANNELS,0.f);
            auto linear=[&](size_t wo,size_t bo,float dz){g[bo]+=dz;axpy(h,dz,r.ch.data(),g+wo);axpy(h,dz,w+wo,dh.data());};
            float q=r.wdl[0]-r.wdl[2],t=r.progress[0],dv=dOut?dOut[b]:0.f,dt=dv*q;
            for(int k=0;k<3;++k){
                float dz=dWdl?dWdl[b*3+k]:0.f;dz+=dv*t*r.wdl[k]*(float(1-k)-q);
                linear(net.wdlW+size_t(k)*h,net.wdlB+k,dz);
                if(dProg)dt+=dProg[b*3+k];
            }
            linear(net.progressW,net.progressB,dt*t*(1-t));
            if(dPol&&!dPol[b].empty()){
                for(size_t k=0;k<r.legal.size();++k){
                    const Move m=r.legal[k];const int id=policy_index(m);float dz=dPol[b][k];
                    dy[from_sq(m)]+=dz;dy[64+to_sq(m)]+=dz;dy[128+move_tag(m)]+=dz;g[net.moveB+id]+=dz;
                    for(int j=0;j<POLICY_RANK;++j){auto o=net.moveW+size_t(id)*POLICY_RANK+j;g[o]+=dz*r.y[POLICY_SHARED+j];dy[POLICY_SHARED+j]+=dz*w[o];}
                }
                for(int k=0;k<POLICY_CHANNELS;++k)linear(net.policyW+size_t(k)*h,net.policyB+k,dy[k]);
            }
            r.da.assign(d,0.f);
            for(int k=0;k<h;++k){const float dz=dh[k]*clip_grad(r.h[k]);g[net.hiddenB+k]+=dz;auto o=net.hiddenW+size_t(k)*d;axpy(d,dz,r.ca.data(),g+o);axpy(d,dz,w+o,r.da.data());}
            for(int k=0;k<d;++k){r.da[k]*=clip_grad(r.a[k]);g[net.accB+k]+=r.da[k];}
            for(auto [o,x]:r.active)axpy(d,x,r.da.data(),g+o);
        }
    }
};
} // namespace dolus::zero
