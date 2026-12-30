// ======================================================================
// Dolus TAE — src/zero/search_net.h
// 책임: 노드 통계에서 탐색 우선순위를 계산하는 64→32 MLP와 역전파.
// 탐색 점수는 대국의 수 평가와 다르며, 최악 응수 뒤 승률 차이와 증명된 수으로 학습한다.
// ======================================================================
#pragma once
#include <array>
#include <algorithm>
#include <cmath>
#include <vector>
#include "../util/rng.h"
#include "../core/types.h"

namespace dolus::zero {
constexpr int CONTEXT = 128, SEARCH_INPUTS = 37 + CONTEXT, SEARCH_H1 = 64, SEARCH_H2 = 32;
using SearchInput = std::array<float, SEARCH_INPUTS>;
struct SearchNet {
    static constexpr size_t B1=SEARCH_INPUTS*SEARCH_H1, W2=B1+SEARCH_H1,
        B2=W2+SEARCH_H1*SEARCH_H2, W3=B2+SEARCH_H2, B3=W3+SEARCH_H2, COUNT=B3+1;
    std::vector<float> w = std::vector<float>(COUNT);
    uint64_t steps = 0;
    struct Cache { std::array<float, SEARCH_H1> a{}; std::array<float, SEARCH_H2> b{}; };
    void init(uint64_t seed) {
        util::Rng rng(seed);
        std::fill(w.begin(), w.end(), 0.f);
        for(size_t i=0;i<B1;++i) w[i]=float((rng.real01()*2-1)*.15);
        for(size_t i=W2;i<B2;++i) w[i]=float((rng.real01()*2-1)*.15);
        // 초기에는 모든 후보의 우선순위가 같다. 첫 학습에서 출력층부터 갱신한다.
        steps=0;
    }
    // 공통 입력(전역·부모)은 한 번만 투영하여 형제 간에 재사용할 수 있다.
    static constexpr int COMMON = 15;
    std::array<float,SEARCH_H1> common(const SearchInput& x) const {
        std::array<float,SEARCH_H1> a{};
        for(int j=0;j<SEARCH_H1;++j) {
            float z=w[B1+j]; for(int k=0;k<COMMON;++k) z+=w[size_t(j)*SEARCH_INPUTS+k]*x[k];
            for(int k=37;k<SEARCH_INPUTS;++k) z+=w[size_t(j)*SEARCH_INPUTS+k]*x[k];
            a[j]=z;
        }
        return a;
    }
    float forward(const SearchInput& x, Cache* cache=nullptr, const std::array<float,SEARCH_H1>* prefix=nullptr) const {
        Cache local; Cache& c=cache?*cache:local;
        auto p=prefix?*prefix:common(x);
        for(int j=0;j<SEARCH_H1;++j) {
            float z=p[j]; for(int k=COMMON;k<37;++k) z+=w[size_t(j)*SEARCH_INPUTS+k]*x[k];
            c.a[j]=(z>=0?z:.1f*z);
        }
        for(int j=0;j<SEARCH_H2;++j) {
            float z=w[B2+j]; for(int k=0;k<SEARCH_H1;++k) z+=w[W2+size_t(j)*SEARCH_H1+k]*c.a[k];
            c.b[j]=(z>=0?z:.1f*z);
        }
        float z=w[B3]; for(int k=0;k<SEARCH_H2;++k) z+=w[W3+k]*c.b[k];
        return z;
    }
    void backward(const SearchInput& x, float dy, std::vector<float>& g) const {
        Cache c; forward(x,&c);
        float da[SEARCH_H1]={}; g[B3]+=dy;
        for(int j=0;j<SEARCH_H2;++j) {
            g[W3+j]+=dy*c.b[j]; const float dz=dy*w[W3+j]*(c.b[j]>=0?1.f:.1f);
            g[B2+j]+=dz;
            for(int k=0;k<SEARCH_H1;++k) { g[W2+size_t(j)*SEARCH_H1+k]+=dz*c.a[k]; da[k]+=dz*w[W2+size_t(j)*SEARCH_H1+k]; }
        }
        for(int j=0;j<SEARCH_H1;++j) {
            const float dz=da[j]*(c.a[j]>=0?1.f:.1f); g[B1+j]+=dz;
            for(int k=0;k<SEARCH_INPUTS;++k) g[size_t(j)*SEARCH_INPUTS+k]+=dz*x[k];
        }
    }
};
struct SearchChoice {
    std::vector<SearchInput> input;
    std::vector<core::Move> moves;
    std::vector<float> prob;
    bool mate = false, supervised = false;
    size_t chosen=0;
    int depth=0;
};
} // namespace dolus::zero
