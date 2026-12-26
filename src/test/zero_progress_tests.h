// ======================================================================
// Dolus 4 — src/test/zero_progress_tests.h
// ======================================================================
// 책임: Policy·WDL·조건부 진척도 머리의 순전파, 수치 미분, 선택한 결과의 진척도만
//       학습하는 마스크, 첫 레이어 캐시 일치, v5 형식 직렬화 검증.
// 구현 규칙: 헤더 구현, namespace dolus::test, 상대 경로 include.
// ======================================================================
#pragma once

#include <array>
#include <cmath>
#include <string>
#include <vector>

#include "../zero/vit.h"
#include "../core/movegen.h"

namespace dolus::test {

inline bool zero_progress_tests(std::string& msg) {
    using namespace core;
    using namespace zero;
    auto check = [&](bool cond, const std::string& why) {
        if (!cond) msg = why;
        return cond;
    };
    constexpr int B = 3;
    const char* fens[B] = {
        "6k1/5ppp/8/8/8/8/8/3R2K1 w - - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        StartFEN
    };
    for (int kind : {TK_PIECE, TK_SQUARE}) {
        NetConfig c;
        c.kind = kind;
        c.d = 24;
        c.layers = 2;
        c.heads = 3;
        c.mlp = 40;
        Net net(c);
        net.init(3);
        std::array<Features, B> fs;
        const Features* ptr[B];
        std::vector<Move> legal[B];
        Position p;
        StateInfo si;
        for (int i = 0; i < B; ++i) {
            if (!check(p.set(fens[i], si), "테스트 FEN")) return false;
            extract(board_of(p), fs[i], c.kind, c.tokens);
            ptr[i] = &fs[i];
            for (const ExtMove& e : MoveList<LEGAL>(p)) legal[i].push_back(e.move);
        }
        Pass ps;
        float co[B] = {1.0f, -0.7f, 0.4f};
        float target[B] = {0.91f, 0.27f, 0.65f};
        float score[B], prob[B * WDL_NB], t[B * WDL_NB];
        std::vector<float> grad(net.w.size(), 0.f);
        auto loss = [&]() {
            ps.forward(net, ptr, B, score, nullptr, nullptr, prob, t, legal);
            double s = 0;
            for (int i = 0; i < B; ++i) {
                const double e = double(t[i * WDL_NB + i]) - target[i];  // 정답 결과의 t 만 사용
                s += double(co[i]) * score[i] + 0.4 * ps.wdl_nll(i, i) + 0.9 * e * e + 0.7 * ps.policy_nll(i, 0);
            }
            return s;
        };
        loss();
        float dw[B * WDL_NB], dt[B * WDL_NB] = {};
        std::vector<float> dp[B], savedPolicy[B];
        for (int i = 0; i < B; ++i) {
            const int j = i * WDL_NB;
            float sum = 0;
            for (int k = 0; k < WDL_NB; ++k) {
                if (!check(prob[j + k] >= 0 && prob[j + k] <= 1 && t[j + k] >= 0 && t[j + k] <= 1, "확률/진척도 범위")) return false;
                sum += prob[j + k];
                dw[j + k] = 0.4f * (prob[j + k] - (k == i ? 1.0f : 0.0f));
            }
            if (!check(std::abs(sum - 1) < 1e-6 && std::abs(score[i] - (prob[j] * t[j] - prob[j + 2] * t[j + 2])) < 1e-6,
                       "WDL 확률합/효용")) return false;
            dt[j + i] = 1.8f * (t[j + i] - target[i]);
            savedPolicy[i] = ps.policy_prob(i);
            if (!check(savedPolicy[i].size() == legal[i].size(), "합법수 Policy 크기")) return false;
            float policySum = 0;
            dp[i].resize(legal[i].size());
            for (size_t k = 0; k < legal[i].size(); ++k) {
                policySum += savedPolicy[i][k];
                dp[i][k] = 0.7f * (savedPolicy[i][k] - float(k == 0));
            }
            if (!check(std::abs(policySum - 1) < 1e-6, "Policy 정규화")) return false;
            const auto att = ps.cls_attention(net, i);
            double attSum = 0;
            for (double a : att) attSum += a;
            if (!check(att.size() == size_t(fs[i].slots + c.registers) && std::abs(attSum - 1) < 1e-6, "CLS 주목")) return false;
        }
        ps.backward(net, ptr, co, grad.data(), dw, dt, dp);
        // 배치와 개별 포지션의 값은 동일하다.
        for (int i = 0; i < B; ++i) {
            float sv, pv[WDL_NB], tv[WDL_NB];
            ps.forward(net, &ptr[i], 1, &sv, nullptr, nullptr, pv, tv, &legal[i]);
            for (size_t k = 0; k < legal[i].size(); ++k)
                if (!check(std::abs(savedPolicy[i][k] - ps.policy_prob(0)[k]) < 1e-6, "배치 Policy")) return false;
            if (!check(std::abs(sv - score[i]) < 1e-5, "배치 효용")) return false;
            for (int k = 0; k < WDL_NB; ++k)
                if (!check(std::abs(pv[k] - prob[i * WDL_NB + k]) < 1e-5 && std::abs(tv[k] - t[i * WDL_NB + k]) < 1e-5,
                           "배치 WDL·진척도")) return false;
        }
        // 각 매개변수 묶음의 기울기 방향으로 유한 차분: 직접 머리뿐 아니라 공유 ViT 경로까지 검증한다.
        std::vector<std::pair<size_t, size_t>> groups = {{net.emb[0], net.emb[3]}, {net.emb[TOK_CASTLE], net.tokBias},
                                                        {net.tokBias, net.layer[0].ln1}};
        for (const Net::Layer& l : net.layer)
            for (const auto& r : {std::pair<size_t, size_t>{l.ln1, l.qkv}, {l.qkv, l.qkvB}, {l.qkvB, l.out}, {l.out, l.outB},
                                  {l.outB, l.ln2}, {l.ln2, l.w1}, {l.w1, l.b1}, {l.b1, l.w2}, {l.w2, l.b2}, {l.b2, l.b2 + size_t(c.d)}})
                groups.push_back(r);
        groups.push_back({net.finLN, net.registerW});
        groups.push_back({net.registerW, net.wdlW});
        groups.push_back({net.wdlW, net.wdlB});
        groups.push_back({net.wdlB, net.progressW});
        groups.push_back({net.progressW, net.progressB});
        groups.push_back({net.progressB, net.policyW});
        groups.push_back({net.policyW, net.policyB});
        groups.push_back({net.policyB, net.w.size()});
        for (const auto& [lo, hi] : groups) {
            double nrm = 0;
            for (size_t i = lo; i < hi; ++i) nrm += double(grad[i]) * grad[i];
            nrm = std::sqrt(nrm);
            if (!check(nrm > 1e-7, "기울기 0: " + std::to_string(lo))) return false;
            const std::vector<float> keep = net.w;
            const double eps = 1e-3;
            for (size_t i = lo; i < hi; ++i) net.w[i] = float(keep[i] + eps * grad[i] / nrm);
            double want = loss();
            for (size_t i = lo; i < hi; ++i) net.w[i] = float(keep[i] - eps * grad[i] / nrm);
            want = (want - loss()) / (2 * eps);
            net.w = keep;
            if (!check(std::abs(want - nrm) < 0.02 * nrm + 2e-3,
                       "수치 미분: " + std::to_string(lo) + ", 수치 " + std::to_string(want) + ", 역전파 " + std::to_string(nrm))) return false;
        }
        // 기울기가 0인 비합법수의 Policy 행은 없어야 한다 (가중치 감쇠는 학습기에서 별도).
        std::array<bool, POLICY_NB> seen{};
        for (const auto& moves : legal) for (Move m : moves) seen[size_t(policy_index(m))] = true;
        for (int i = 0; i < POLICY_NB; ++i) if (!seen[size_t(i)]) {
            if (!check(grad[net.policyB + size_t(i)] == 0, "비합법수 Policy 편향")) return false;
            for (int j = 0; j < c.d; ++j)
                if (!check(grad[net.policyW + size_t(i) * c.d + j] == 0, "비합법수 Policy 가중치")) return false;
        }

        // 진척도 손실만, 패배 조건의 t 만 학습할 때 다른 머리 직접 기울기는 0 이어야 한다.
        ps.forward(net, ptr, 1, nullptr);
        std::fill(grad.begin(), grad.end(), 0.f);
        float onlyT[WDL_NB] = {0, 0, 1};
        ps.backward(net, ptr, nullptr, grad.data(), nullptr, onlyT);
        for (size_t i = net.wdlW; i < net.progressW + size_t(2 * c.d); ++i)
            if (!check(grad[i] == 0, "조건부 진척도 마스크")) return false;
        if (!check(grad[net.progressB] == 0 && grad[net.progressB + 1] == 0 && grad[net.progressB + 2] > 0,
                   "조건부 진척도 편향 마스크")) return false;
    }

    NetConfig c;
    c.d = c.mlp = 16;
    c.layers = 1;
    c.heads = 2;
    c.kind = TK_SQUARE;
    auto net = std::make_shared<Net>(c);
    net->init(55);
    util::BinWriter b;
    net->write(b);
    util::BinReader br(b.data());
    auto restored = Net::read(br, &msg);
    if (!check(restored && restored->cfg == c && restored->w == net->w, "v5 망 왕복")) return false;
    for (uint32_t v : {1u, 2u, 3u, 4u, 6u}) {
        util::BinWriter old;
        old.bytes("D4ZN", 4);
        old.u32(v);
        util::BinReader r(old.data());
        std::string err;
        if (!check(!Net::read(r, &err) && !err.empty(), "호환되지 않는 버전 거부")) return false;
    }
    // 증분 캐시: 실제 인접 포지션과 되돌린 포지션에서 WDL·진척도·Policy 동일성.
    // 수의 이동/잡기/캐슬링/앙파상/승격에 따라 토큰 수와 순서도 바뀐다.
    for (int kind : {TK_PIECE, TK_SQUARE}) {
        NetConfig cfg = c;
        cfg.kind = kind;
        cfg.layers = 2;
        Net model(cfg);
        model.init(33);
        Pass cachedPass, plainPass;
        FirstLayerCache cache;
        auto compare = [&](Position& pos) {
            Features f;
            extract(board_of(pos), f, cfg.kind, cfg.tokens);
            const Features* ptr = &f;
            std::vector<Move> legal;
            for (const auto& e : MoveList<LEGAL>(pos)) legal.push_back(e.move);
            float a, b, av[3], bv[3], at[3], bt[3];
            cachedPass.forward(model, &ptr, 1, &a, nullptr, nullptr, av, at, &legal, &cache);
            plainPass.forward(model, &ptr, 1, &b, nullptr, nullptr, bv, bt, &legal);
            if (!check(std::abs(a - b) < 1e-6, "증분 캐시 효용")) return false;
            for (int j = 0; j < 3; ++j)
                if (!check(std::abs(av[j] - bv[j]) < 1e-6 && std::abs(at[j] - bt[j]) < 1e-6, "증분 캐시 WDL·t")) return false;
            for (size_t j = 0; j < legal.size(); ++j)
                if (!check(std::abs(cachedPass.policy_prob(0)[j] - plainPass.policy_prob(0)[j]) < 1e-6, "증분 캐시 Policy")) return false;
            return true;
        };
        const char* scenario[] = {StartFEN,
            "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
            "7k/8/8/3pP3/8/8/8/K7 w - d6 0 1",
            "7k/P7/8/8/8/8/8/K7 w - - 0 1"};
        for (const char* fen : scenario) {
            StateInfo root, child;
            Position pos;
            if (!check(pos.set(fen, root), "캐시 테스트 FEN") || !compare(pos)) return false;
            const uint64_t misses = cache.misses, hits = cache.hits;
            if (!compare(pos) || !check(cache.misses == misses && cache.hits > hits, "같은 입력 전체 캐시 적중")) return false;
            for (const auto& e : MoveList<LEGAL>(pos)) {
                pos.do_move(e.move, child);
                if (!compare(pos)) return false;
                pos.undo_move(e.move);
                if (!compare(pos)) return false;
            }
            if (!check(cache.misses > misses && cache.hits > hits, "인접 입력 변화 및 일부 캐시 적중")) return false;
        }
        // 같은 Net 객체의 가중치가 바뀌면 clear() 해야 한다.
        cache.clear();
        model.init(67);
        StateInfo root;
        Position pos;
        if (!check(pos.set(StartFEN, root), "갱신된 망 캐시 FEN") || !compare(pos)) return false;
    }
    Pass ps;
    Features f;
    StateInfo si;
    Position pos;
    if (!check(pos.set(StartFEN, si), "극단 로짓 FEN")) return false;
    extract(board_of(pos), f, c.kind, c.tokens);
    const Features* ptr = &f;
    std::fill_n(net->w.begin() + long(net->wdlW), WDL_NB * c.d, 0.f);
    std::fill_n(net->w.begin() + long(net->progressW), WDL_NB * c.d, 0.f);
    net->w[net->wdlB + WDL_WIN] = -1000;
    net->w[net->wdlB + WDL_LOSS] = 1000;
    net->w[net->progressB + WDL_WIN] = -1000;
    net->w[net->progressB + WDL_LOSS] = 1000;
    float value;
    ps.forward(*net, &ptr, 1, &value);
    if (!check(ps.wdl_prob(0)[WDL_LOSS] == 1 && std::abs(ps.wdl_nll(0, WDL_WIN) - 2000) < 1e-3,
               "극단 WDL 로짓에서 안정적 CE")) return false;
    if (!check(ps.progress_prob(0)[WDL_WIN] == 0 && ps.progress_prob(0)[WDL_LOSS] == 1 && value == -1,
               "극단 진척도 로짓에서 안정적 sigmoid")) return false;
    return true;
}

}  // namespace dolus::test
