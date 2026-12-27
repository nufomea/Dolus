// ======================================================================
// Dolus TAE — 평가망·탐색망 순전파/역전파 및 증분 누산 검증.
// ======================================================================
#pragma once
#include "../zero/eval_net.h"
#include "../core/movegen.h"
namespace dolus::test {
inline bool zero_progress_tests(std::string& msg) {
    using namespace zero;using namespace core;
    auto check=[&](bool yes,const char* why){if(!yes)msg=why;return yes;};
    NetConfig c;c.d=24;c.mlp=16;Net net(c);net.init(3);
    Position pos;StateInfo si;if(!pos.set(StartFEN,si))return false;
    Features f;extract(board_of(pos),f);const Features* ptr=&f;
    std::vector<Move> legal;for(const auto& e:MoveList<LEGAL>(pos))legal.push_back(e.move);
    Pass p;float wdl[3],t[3],val;
    auto loss=[&](){
        p.forward(net,&ptr,1,&val,nullptr,nullptr,wdl,t,&legal);
        return .7*p.wdl_nll(0,0)+.4*p.policy_nll(0,0)+.3*double(t[0]-.75f)*(t[0]-.75f)+.2*val;
    };
    loss();float dw[3],dt[3]={.6f*(t[0]-.75f),0,0},dv=.2f;
    for(int k=0;k<3;++k)dw[k]=.7f*(wdl[k]-float(k==0));
    std::vector<float> dp=p.policy_prob(0);for(size_t i=0;i<dp.size();++i)dp[i]=.4f*(dp[i]-float(i==0));
    std::vector<float> g(net.w.size());p.backward(net,&ptr,&dv,g.data(),dw,dt,&dp);
    const std::vector<float> keep=net.w;
    for(auto range: {std::pair<size_t,size_t>{0,net.hiddenW},{net.hiddenW,net.wdlW},{net.wdlW,net.progressW},{net.progressW,net.policyW},{net.policyW,net.moveW},{net.moveW,net.w.size()}}){
        double norm=0;for(size_t i=range.first;i<range.second;++i)norm+=double(g[i])*g[i];norm=std::sqrt(norm);
        if(!check(norm>0,"평가망 미분 0"))return false;
        for(size_t i=range.first;i<range.second;++i)net.w[i]=float(keep[i]+.0005*g[i]/norm);
        double up=loss();
        for(size_t i=range.first;i<range.second;++i)net.w[i]=float(keep[i]-.0005*g[i]/norm);
        double down=loss();
        net.w=keep;
        if(!check(std::abs((up-down)/.001-norm)<.003+norm*.015,"TAE 평가망 수치 미분"))return false;
    }
    SearchInput x{};for(size_t k=0;k<x.size();++k)x[k]=float(k)*.02f;
    net.search.w[SearchNet::W3]=.23f;
    std::vector<float> sg(SearchNet::COUNT);net.search.backward(x,1,sg);
    const auto prefix=net.search.common(x);
    if(!check(std::abs(net.search.forward(x)-net.search.forward(x,nullptr,&prefix))<1e-7,"탐색망 공통 투영"))return false;
    for(size_t k=0;k<sg.size();++k)if(std::abs(sg[k])>.001){
        const float original=net.search.w[k];net.search.w[k]=original+.0001f;float up=net.search.forward(x);
        net.search.w[k]=original-.0001f;float down=net.search.forward(x);net.search.w[k]=original;
        if(!check(std::abs((up-down)/.0002f-sg[k])<.002,"탐색망 수치 미분"))return false;
    }
    net.search.steps=7;util::BinWriter b;net.write(b);util::BinReader reader(b.data());
    auto saved=Net::read(reader,&msg);
    if(!check(saved&&saved->cfg==c&&saved->w==net.w&&saved->search.w==net.search.w&&saved->search.steps==7,"TAE 두 망 저장"))return false;
    util::BinWriter old;old.bytes("D4ZN",4);old.u32(5);util::BinReader orr(old.data());
    if(!check(!Net::read(orr),"ViT 망 거부"))return false;
    FirstLayerCache cache;Pass cached,plain;
    auto compare=[&](){
        Features f;extract(board_of(pos),f);const Features* fp=&f;
        std::vector<Move> l;for(const auto& e:MoveList<LEGAL>(pos))l.push_back(e.move);
        float a,b,w1[3],w2[3],t1[3],t2[3];
        cached.forward(net,&fp,1,&a,nullptr,nullptr,w1,t1,&l,&cache);
        plain.forward(net,&fp,1,&b,nullptr,nullptr,w2,t2,&l);
        if(!check(std::abs(a-b)<1e-6,"증분 누산 값"))return false;
        for(int k=0;k<3;++k)if(!check(std::abs(w1[k]-w2[k])<1e-6&&std::abs(t1[k]-t2[k])<1e-6,"증분 누산 WDL Progress"))return false;
        for(size_t k=0;k<l.size();++k)if(!check(std::abs(cached.policy_prob(0)[k]-plain.policy_prob(0)[k])<1e-6,"증분 누산 Policy"))return false;
        return true;
    };
    for(const char* fen:{StartFEN,"r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1","7k/8/8/3pP3/8/8/8/K7 w - d6 0 1","7k/P7/8/8/8/8/8/K7 w - - 0 1"}){
        StateInfo state;if(!pos.set(fen,state)||!compare()||!compare())return false;
        for(const auto& e:MoveList<LEGAL>(pos)){StateInfo child;pos.do_move(e.move,child);if(!compare())return false;pos.undo_move(e.move);if(!compare())return false;}
    }
    if(!check(cache.hits>0&&cache.misses>0,"증분 캐시 적중"))return false;
    return true;
}
}
