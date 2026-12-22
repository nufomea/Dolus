// ======================================================================
// Dolus 4 (예비) — src/zero/explain.h
// ======================================================================
// 책임: 망이 어떤 정보를 중요하게 보는지 재는 통계 (포지션 하나, 여러 포지션 평균, 가중치 자체).
//
// 토큰별 지표 (docs/DOLUS4.md §5):
//   주목     CLS 토큰이 그 토큰에 준 어텐션 비율 (층·머리 평균). "보았다"는 뜻일 뿐 결과를 바꿨다는 뜻은 아니다
//   제거     그 토큰의 가중치를 0 으로 했을 때 승률이 얼마나 달라지나 (원래 − 제거, %p). 가장 믿을 만한 지표
//   2배      가중치를 2배로 했을 때 (2배 − 원래, %p)
//   기여     입력 × 기울기의 합 (1차 근사, %p). 칸 단위로 쪼갤 수 있다
//   수 변경  그 토큰을 없애면 최선수가 바뀌는 비율
// 구현 규칙: 헤더 구현, namespace dolus::zero, 상대 경로 include.
// ======================================================================
#pragma once

#include <array>
#include <deque>
#include <fstream>
#include <iomanip>
#include <ostream>

#include "trainer.h"
#include "../game/notation.h"

namespace dolus::zero {

struct TokenReport {
    double value = 0;  // 망 평가 (차례 기준 −1 ~ 1)
    std::array<double, TOKEN_NB> attention{}, removal{}, doubled{}, contrib{};
    std::array<int, TOKEN_NB> active{};  // 켜진 특징 수
    struct Item { int token, feat; double contrib; };
    std::vector<Item> items;  // 특징(칸)별 기여, 절댓값이 큰 순
};

class Explainer {
public:
    explicit Explainer(std::shared_ptr<const Net> n) : net_(std::move(n)), agent_(net_) {}

    // 포지션 하나를 망이 평가한 값의 분해 (그 포지션의 차례인 쪽 기준)
    TokenReport position(const Board& b) {
        TokenReport r;
        extract(b, f_);
        const int B = 1 + 2 * TOKEN_NB;
        std::vector<const Features*> p(size_t(B), &f_);
        std::vector<float> out(static_cast<size_t>(B)), sc(size_t(B) * TOKEN_NB, 1.0f);
        for (int t = 0; t < TOKEN_NB; ++t) {
            sc[size_t(1 + t) * TOKEN_NB + t] = 0;
            sc[size_t(1 + TOKEN_NB + t) * TOKEN_NB + t] = 2;
        }
        pass_.forward(*net_, p.data(), B, out.data(), sc.data());
        r.value = out[0];
        float att[TOKEN_NB];
        pass_.cls_attention(*net_, 0, att);
        // 기울기: 원래 포지션만 다시 통과
        float v1;
        pass_.forward(*net_, p.data(), 1, &v1);
        grad_.assign(net_->w.size(), 0.0f);
        const float one = 1;
        pass_.backward(*net_, p.data(), &one, grad_.data(), &dTok_);
        const int d = net_->cfg.d;
        for (int t = 0; t < TOKEN_NB; ++t) {
            r.attention[size_t(t)] = att[t];
            r.removal[size_t(t)] = (out[0] - out[size_t(1 + t)]) * 50;
            r.doubled[size_t(t)] = (out[size_t(1 + TOKEN_NB + t)] - out[0]) * 50;
            r.active[size_t(t)] = f_.start[t + 1] - f_.start[t];
            if (!(net_->cfg.tokens >> t & 1)) continue;
            for (int k = f_.start[t]; k < f_.start[t + 1]; ++k) {
                const float* e = net_->w.data() + net_->emb[t] + size_t(f_.idx[k]) * d;
                double c = 0;
                for (int i = 0; i < d; ++i) c += double(dTok_[size_t(t) * d + i]) * e[i];
                c *= f_.value(t, k) * 50;
                r.contrib[size_t(t)] += c;
                r.items.push_back({t, f_.idx[k], c});
            }
        }
        std::sort(r.items.begin(), r.items.end(), [](const auto& a, const auto& b2) { return std::abs(a.contrib) > std::abs(b2.contrib); });
        return r;
    }

    // 토큰 하나씩 없앴을 때의 최선수. base = 원래 최선수
    std::array<Move, TOKEN_NB> best_without(Position& pos, Move& base) {
        std::array<Move, TOKEN_NB> r{};
        base = MOVE_NONE;
        int i = agent_.choose(pos);
        if (i < 0) return r;
        base = agent_.scores()[size_t(i)].move;
        float sc[TOKEN_NB];
        for (int t = 0; t < TOKEN_NB; ++t) {
            std::fill_n(sc, TOKEN_NB, 1.0f);
            sc[t] = 0;
            agent_.rescore(sc);
            r[size_t(t)] = agent_.scores()[size_t(agent_.pick())].move;
        }
        return r;
    }

    Agent& agent() { return agent_; }
    const Net& net() const { return *net_; }

private:
    std::shared_ptr<const Net> net_;
    Agent agent_;
    Pass pass_;
    Features f_;
    std::vector<float> grad_, dTok_;
};

inline std::string pad(const std::string& s, int width) {  // 한글(3바이트)은 두 칸으로 세어 맞춘다
    int w = 0;
    for (size_t i = 0; i < s.size(); ++i) {
        const unsigned char c = (unsigned char)s[i];
        if (c < 0x80) ++w;
        else if ((c & 0xF0) == 0xE0) w += 2;
        else if ((c & 0xE0) == 0xC0) ++w;
    }
    return s + std::string(size_t(std::max(1, width - w)), ' ');
}

// 포지션 하나 설명: 후보 수, 고른 수를 둔 뒤의 포지션에서 토큰별 지표 (두는 쪽 기준으로 바꿔 보여 준다)
inline void explain_position(Explainer& ex, Position& pos, std::ostream& out, int topMoves = 5, int topItems = 12) {
    Move base;
    const auto alt = ex.best_without(pos, base);
    if (base == MOVE_NONE) { out << "합법수가 없습니다\n"; return; }
    std::vector<MoveScore> ms = ex.agent().evaluate(pos);
    std::stable_sort(ms.begin(), ms.end(), [](const MoveScore& a, const MoveScore& b) { return a.score > b.score; });
    out << std::fixed << std::setprecision(1) << "후보 수 (두는 쪽 승률)\n";
    for (int i = 0; i < topMoves && i < int(ms.size()); ++i)
        out << "  " << (i + 1) << ". " << pad(game::to_san(pos, ms[size_t(i)].move), 9) << win_percent(ms[size_t(i)].score) << "%"
            << (ms[size_t(i)].exact ? "  (규칙으로 확정)" : "") << "\n";
    const std::string san = game::to_san(pos, ms[0].move);
    if (ms[0].exact) { out << san << ": 규칙으로 끝나는 수라 망을 쓰지 않았습니다\n"; return; }
    const Color me = pos.side_to_move();
    StateInfo si;
    pos.do_move(ms[0].move, si);
    const Board b = board_of(pos);
    pos.undo_move(ms[0].move);
    TokenReport r = ex.position(b);
    // 망은 수를 둔 뒤 상대 차례의 포지션을 본다: 망의 '아군' = 상대. 읽기 쉽게 나/상대로 바꾸고 부호를 뒤집는다
    auto label = [](int t) {
        if (t >= TOK_CASTLE) return token_name(t);
        return std::string(t < INFO_NB ? "상대 " : "나의 ") + INFO_NAME[t % INFO_NB];
    };
    out << "\n" << san << " 를 둔 뒤의 평가: 승률 " << win_percent(-r.value) << "%  (아래 +는 두는 쪽에 유리, 단위 %p)\n"
        << "  " << pad("정보 토큰", 28) << pad("주목", 9) << pad("제거", 9) << pad("2배", 9) << pad("기여", 9) << pad("켜진 수", 9) << "없으면 두는 수\n";
    std::vector<int> ord;
    for (int t = 0; t < TOKEN_NB; ++t)
        if (ex.net().cfg.tokens >> t & 1) ord.push_back(t);
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int c) { return std::abs(r.removal[size_t(a)]) > std::abs(r.removal[size_t(c)]); });
    auto num = [](double v, bool sign) {
        std::ostringstream s;
        s << std::fixed << std::setprecision(1) << (sign ? std::showpos : std::noshowpos) << v;
        return s.str();
    };
    for (int t : ord)
        out << "  " << pad(label(t), 28) << pad(num(100 * r.attention[size_t(t)], false) + "%", 9) << pad(num(-r.removal[size_t(t)], true), 9)
            << pad(num(-r.doubled[size_t(t)], true), 9) << pad(num(-r.contrib[size_t(t)], true), 9) << pad(std::to_string(r.active[size_t(t)]), 9)
            << (alt[size_t(t)] == base ? "그대로" : game::to_san(pos, alt[size_t(t)])) << "\n";
    out << "\n칸 단위로 크게 기여한 정보\n";
    for (int i = 0; i < topItems && i < int(r.items.size()); ++i) {
        const auto& it = r.items[size_t(i)];
        std::string n = feat_name(it.token, it.feat, b.stm);
        if (n.rfind("아군", 0) == 0) n = "상대" + n.substr(std::string("아군").size());
        else if (n.rfind("상대", 0) == 0) n = "나의" + n.substr(std::string("상대").size());
        out << "  " << num(-it.contrib, true) << "  " << n << "\n";
    }
    (void)me;
}

// 여러 포지션 평균. 포지션은 망끼리의 자기대국에서 뽑는다. csv 가 비어 있지 않으면 표를 파일로도 쓴다
inline void explain_stats(std::shared_ptr<const Net> net, int positions, uint64_t seed, int threads, const std::string& csv, std::ostream& out) {
    struct Sum {
        std::array<double, TOKEN_NB> att{}, rem{}, dbl{}, con{}, chg{}, act{};
        int n = 0;
        void add(const Sum& o) {
            for (size_t t = 0; t < TOKEN_NB; ++t) {
                att[t] += o.att[t]; rem[t] += o.rem[t]; dbl[t] += o.dbl[t]; con[t] += o.con[t]; chg[t] += o.chg[t]; act[t] += o.act[t];
            }
            n += o.n;
        }
    } total;
    std::mutex mtx;
    std::atomic<int> game{0}, taken{0};
    auto work = [&]() {
        Explainer ex(net);
        ZeroConfig c;
        Sum s;
        while (taken < positions) {
            std::vector<train::PackedSample> g;
            Agent a(net);
            const uint64_t id = uint64_t(game++);
            play_selfplay_game(a, c, seed * 1000003 + id, g);
            util::Rng rng(seed ^ (id * 7919 + 13));
            for (int k = 0; k < 4 && taken < positions; ++k) {  // 한 게임에서 4 포지션만 (비슷한 포지션 중복 방지)
                Position pos;
                StateInfo si;
                if (!pos.set(train::sample_fen(g[rng.uniform(g.size())]), si) || !has_legal_move(pos)) continue;
                if (taken++ >= positions) break;
                const TokenReport r = ex.position(board_of(pos));
                Move base;
                const auto alt = ex.best_without(pos, base);
                for (size_t t = 0; t < TOKEN_NB; ++t) {
                    s.att[t] += r.attention[t];
                    s.rem[t] += std::abs(r.removal[t]);
                    s.dbl[t] += std::abs(r.doubled[t]);
                    s.con[t] += std::abs(r.contrib[t]);
                    s.chg[t] += alt[t] != base;
                    s.act[t] += r.active[t];
                }
                ++s.n;
            }
        }
        std::lock_guard<std::mutex> lk(mtx);
        total.add(s);
    };
    std::vector<std::thread> th;
    for (int i = 1; i < threads; ++i) th.emplace_back(work);
    work();
    for (std::thread& t : th) t.join();
    // 가중치 크기: 특징 임베딩 행의 평균 길이
    std::array<double, TOKEN_NB> norm{};
    for (int t = 0; t < TOKEN_NB; ++t) {
        for (int f = 0; f < token_feats(t); ++f) {
            double q = 0;
            for (int i = 0; i < net->cfg.d; ++i) {
                const double x = net->w[net->emb[t] + size_t(f) * size_t(net->cfg.d) + size_t(i)];
                q += x * x;
            }
            norm[size_t(t)] += std::sqrt(q) / token_feats(t);
        }
    }
    const double n = std::max(1, total.n);
    std::vector<int> ord;
    for (int t = 0; t < TOKEN_NB; ++t)
        if (net->cfg.tokens >> t & 1) ord.push_back(t);
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return total.chg[size_t(a)] > total.chg[size_t(b)]; });
    out << "포지션 " << total.n << "개 평균 (아군 = 차례인 쪽, 변화는 절댓값 %p, '수 변경' 순)\n  " << pad("정보 토큰", 28) << pad("수 변경", 10)
        << pad("제거", 9) << pad("2배", 9) << pad("기여", 9) << pad("주목", 9) << pad("켜진 수", 10) << "가중치 크기\n";
    std::ofstream f;
    if (!csv.empty()) {
        f.open(csv);
        f << "token,best_move_change,removal_pp,double_pp,contrib_pp,attention,active,weight_norm\n";
    }
    auto num = [](double v, int p) {
        std::ostringstream s;
        s << std::fixed << std::setprecision(p) << v;
        return s.str();
    };
    for (int ti : ord) {
        const size_t t = size_t(ti);
        out << "  " << pad(token_name(ti), 28) << pad(num(100 * total.chg[t] / n, 1) + "%", 10) << pad(num(total.rem[t] / n, 2), 9)
            << pad(num(total.dbl[t] / n, 2), 9) << pad(num(total.con[t] / n, 2), 9) << pad(num(100 * total.att[t] / n, 1) + "%", 9)
            << pad(num(total.act[t] / n, 1), 10) << num(norm[t], 3) << "\n";
        if (f) f << token_key(ti) << ',' << total.chg[t] / n << ',' << total.rem[t] / n << ',' << total.dbl[t] / n << ',' << total.con[t] / n << ','
                 << total.att[t] / n << ',' << total.act[t] / n << ',' << norm[t] << "\n";
    }
}

}  // namespace dolus::zero
