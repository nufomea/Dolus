// ======================================================================
// Dolus 4 — src/test/zero_progress_tests.h
// ======================================================================
// 책임: WDL·조건부 진척도 머리의 순전파, 수치 미분, 선택한 결과의 진척도만
//       학습하는 마스크, 종국 및 차례 관점, v4 형식 직렬화 검증.
// 구현 규칙: 헤더 구현, namespace dolus::test, 상대 경로 include.
// ======================================================================
#pragma once

#include <array>
#include <cmath>
#include <string>
#include <vector>

#include "../zero/agent.h"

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
    for (int kind = 0; kind < TOKEN_KIND_NB; ++kind) {
        NetConfig c;
        c.kind = kind;
        c.d = 24;
        c.layers = 2;
        c.heads = 3;
        c.mlp = 40;
        c.tokens &= ~(1u << 5);
        Net net(c);
        net.init(3);
        std::array<Features, B> fs;
        const Features* ptr[B];
        Position p;
        StateInfo si;
        for (int i = 0; i < B; ++i) {
            if (!check(p.set(fens[i], si), "테스트 FEN")) return false;
            extract(board_of(p), fs[i], c.kind, c.tokens);
            ptr[i] = &fs[i];
        }
        Pass ps;
        float co[B] = {1.0f, -0.7f, 0.4f};
        float target[B] = {0.91f, 0.27f, 0.65f};
        float score[B], prob[B * WDL_NB], t[B * WDL_NB];
        std::vector<float> grad(net.w.size(), 0.f);
        auto loss = [&]() {
            ps.forward(net, ptr, B, score, nullptr, nullptr, prob, t);
            double s = 0;
            for (int i = 0; i < B; ++i) {
                const double e = double(t[i * WDL_NB + i]) - target[i];  // 정답 결과의 t 만 사용
                s += double(co[i]) * score[i] + 0.4 * ps.wdl_nll(i, i) + 0.9 * e * e;
            }
            return s;
        };
        loss();
        float dw[B * WDL_NB], dt[B * WDL_NB] = {};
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
            const auto att = ps.cls_attention(net, i);
            double attSum = 0;
            for (double a : att) attSum += a;
            if (!check(att.size() == size_t(fs[i].slots + c.registers) && std::abs(attSum - 1) < 1e-6, "CLS 주목")) return false;
        }
        ps.backward(net, ptr, co, grad.data(), dw, dt);
        // 배치와 개별 포지션의 값은 동일하다.
        for (int i = 0; i < B; ++i) {
            float sv, pv[WDL_NB], tv[WDL_NB];
            ps.forward(net, &ptr[i], 1, &sv, nullptr, nullptr, pv, tv);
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
        groups.push_back({net.progressB, net.w.size()});
        for (const auto& [lo, hi] : groups) {
            double nrm = 0;
            for (size_t i = lo; i < hi; ++i) nrm += double(grad[i]) * grad[i];
            nrm = std::sqrt(nrm);
            if (!check(nrm > 1e-7, "기울기 0: " + std::to_string(lo))) return false;
            const std::vector<float> keep = net.w;
            const double eps = 3e-4;
            for (size_t i = lo; i < hi; ++i) net.w[i] = float(keep[i] + eps * grad[i] / nrm);
            double want = loss();
            for (size_t i = lo; i < hi; ++i) net.w[i] = float(keep[i] - eps * grad[i] / nrm);
            want = (want - loss()) / (2 * eps);
            net.w = keep;
            if (!check(std::abs(want - nrm) < 0.02 * nrm + 2e-3,
                       "수치 미분: " + std::to_string(lo) + ", 수치 " + std::to_string(want) + ", 역전파 " + std::to_string(nrm))) return false;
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
    if (!check(restored && restored->cfg == c && restored->w == net->w, "v4 망 왕복")) return false;
    for (uint32_t v : {1u, 2u, 3u, 5u}) {
        util::BinWriter old;
        old.bytes("D4ZN", 4);
        old.u32(v);
        util::BinReader r(old.data());
        std::string err;
        if (!check(!Net::read(r, &err) && !err.empty(), "호환되지 않는 버전 거부")) return false;
    }
    StateInfo si;
    Position pos;
    if (!check(pos.set(fens[0], si), "메이트 FEN")) return false;
    Agent agent(restored);
    Pass ps;
    Features f;
    const Features* ptr = &f;
    int exact = 0, estimated = 0;
    for (const MoveScore& m : agent.evaluate(pos)) {
        if (!check(m.hasWDL, "항상 WDL")) return false;
        if (m.exact) {
            ++exact;
            if (!check(m.wdl[WDL_WIN] == 1 && m.wdl[WDL_DRAW] == 0 && m.wdl[WDL_LOSS] == 0 && m.score == 1,
                       "규칙 종국 승리")) return false;
            for (float t : m.progress)
                if (!check(t == 1, "종국 t=1")) return false;
        } else {
            ++estimated;
            StateInfo child;
            pos.do_move(m.move, child);
            extract(board_of(pos), f, c.kind, c.tokens);
            pos.undo_move(m.move);
            float value;
            ps.forward(*restored, &ptr, 1, &value);
            if (!check(std::abs(m.score + value) < 1e-5, "효용 관점 전환")) return false;
            for (int k = 0; k < WDL_NB; ++k) {
                if (!check(std::abs(m.wdl[k] - ps.wdl_prob(0)[2 - k]) < 1e-6, "WDL 관점 전환")) return false;
                if (!check(std::abs(m.progress[k] - ps.progress_prob(0)[2 - k]) < 1e-6, "t 관점 전환")) return false;
            }
        }
    }
    if (!check(exact > 0 && estimated > 0, "종국과 비종국 포함")) return false;
    if (!check(pos.set("8/8/8/8/8/2k5/r7/K7 w - - 0 1", si), "무승부 FEN")) return false;
    bool draw = false;
    for (const MoveScore& m : agent.evaluate(pos)) {
        if (!m.exact) continue;
        draw = true;
        if (!check(m.wdl[WDL_DRAW] == 1 && m.wdl[WDL_WIN] == 0 && m.wdl[WDL_LOSS] == 0 && m.score == 0 && m.progress[WDL_DRAW] == 1,
                   "규칙 종국 무승부")) return false;
    }
    if (!check(draw, "종국 무승부 후보 포함")) return false;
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
