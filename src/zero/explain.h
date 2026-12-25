// ======================================================================
// Dolus 4 (예비) — src/zero/explain.h
// ======================================================================
// 책임: 망이 어떤 정보를 중요하게 보는지 재는 통계 (포지션 하나, 여러 포지션 평균, 가중치 자체).
//
// 정보별 지표 (docs/DOLUS4.md §5). 기물별·칸별 망에서는 슬롯(기물·칸)마다의 표도 함께 낸다:
//   주목     CLS 토큰이 그 토큰에 준 어텐션 비율 (층·머리 평균). "보았다"는 뜻일 뿐 결과를 바꿨다는 뜻은 아니다
//   제거     그 토큰의 가중치를 0 으로 했을 때 효용의 표시 점수가 얼마나 달라지나 (원래 − 제거, %p). 가장 믿을 만한 지표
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
    std::array<float, WDL_NB> wdl{};
    std::array<float, WDL_NB> progress{};
    bool hasWDL = true;
    std::vector<double> registerAttention;  // 보드 슬롯과 같은 분모의 CLS 주목
    std::array<double, TOKEN_NB> attention{}, removal{}, doubled{}, contrib{};
    std::array<int, TOKEN_NB> active{};  // 켜진 특징 수
    struct Slot { int slot; double attention, removal, contrib; };
    std::vector<Slot> slots;  // 기물별·칸별: 슬롯마다의 지표 (정보별 망에서는 비움)
    struct Item { int slot, k; double contrib; };
    std::vector<Item> items;  // 특징별 기여, 절댓값이 큰 순
};

class Explainer {
public:
    explicit Explainer(std::shared_ptr<const Net> n) : net_(std::move(n)), agent_(net_) {}

    // 포지션 하나를 망이 평가한 값의 분해 (그 포지션의 차례인 쪽 기준)
    TokenReport position(const Board& b) {
        TokenReport r;
        const bool bySlot = net_->cfg.kind != TK_INFO;
        extract(b, f_, net_->cfg.kind, net_->cfg.tokens);
        const int S = bySlot ? f_.slots : 0, B = 1 + 2 * TOKEN_NB + S;
        std::vector<const Features*> p(size_t(B), &f_);
        std::vector<float> out(static_cast<size_t>(B)), sc(size_t(B) * TOKEN_NB, 1.0f);
        std::vector<int> off(static_cast<size_t>(B), -1);
        for (int t = 0; t < TOKEN_NB; ++t) {
            sc[size_t(1 + t) * TOKEN_NB + t] = 0;
            sc[size_t(1 + TOKEN_NB + t) * TOKEN_NB + t] = 2;
        }
        for (int i = 0; i < S; ++i) off[size_t(1 + 2 * TOKEN_NB + i)] = i;
        for (int lo = 0; lo < B; lo += 32)  // 칸별 망은 토큰이 많아 나눠 계산
            pass_.forward(*net_, p.data() + lo, std::min(32, B - lo), out.data() + lo, &sc[size_t(lo) * TOKEN_NB], &off[size_t(lo)]);
        r.value = out[0];
        // 어텐션과 기울기: 원래 포지션만 다시 통과
        float v1;
        pass_.forward(*net_, p.data(), 1, &v1);
        const std::vector<double> att = pass_.cls_attention(*net_, 0);
        std::copy_n(pass_.wdl_prob(0), WDL_NB, r.wdl.begin());
        std::copy_n(pass_.progress_prob(0), WDL_NB, r.progress.begin());
        r.registerAttention.assign(att.begin() + f_.slots, att.end());
        grad_.assign(net_->w.size(), 0.0f);
        const float one = 1;
        pass_.backward(*net_, p.data(), &one, grad_.data());
        for (int t = 0; t < TOKEN_NB; ++t) {
            r.removal[size_t(t)] = (out[0] - out[size_t(1 + t)]) * 50;
            r.doubled[size_t(t)] = (out[size_t(1 + TOKEN_NB + t)] - out[0]) * 50;
        }
        const int d = net_->cfg.d;
        for (int i = 0; i < f_.slots; ++i) {
            const float* g = pass_.input_grad(*net_, 0, i);
            double sum = 0;
            for (int k = f_.start[i]; k < f_.start[i + 1]; ++k) {
                const float* e = net_->w.data() + net_->emb[f_.info[k]] + size_t(f_.idx[k]) * d;
                double c = 0;
                for (int x = 0; x < d; ++x) c += double(g[x]) * e[x];
                c *= f_.value(k) * 50;
                sum += c;
                r.contrib[f_.info[k]] += c;
                ++r.active[f_.info[k]];
                r.items.push_back({i, k, c});
            }
            if (bySlot) r.slots.push_back({i, att[size_t(i)], (out[0] - out[size_t(1 + 2 * TOKEN_NB + i)]) * 50.0, sum});
            else r.attention[size_t(f_.bias[i] - 1)] = att[size_t(i)];
        }
        std::sort(r.items.begin(), r.items.end(), [](const auto& a, const auto& b2) { return std::abs(a.contrib) > std::abs(b2.contrib); });
        return r;
    }
    const Features& features() const { return f_; }  // 직전 position() 의 특징

    // 정보 하나씩 없앴을 때의 최선수. base = 원래 최선수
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
    std::vector<float> grad_;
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
    out << std::fixed << std::setprecision(1) << "후보 수 (두는 쪽 효용 점수 및 승/무/패)\n";
    for (int i = 0; i < topMoves && i < int(ms.size()); ++i) {
        const MoveScore& m = ms[size_t(i)];
        out << "  " << (i + 1) << ". " << pad(game::to_san(pos, m.move), 9) << win_percent(m.score) << "%";
        if (m.hasWDL) out << "  WDL " << 100 * m.wdl[WDL_WIN] << "/" << 100 * m.wdl[WDL_DRAW] << "/" << 100 * m.wdl[WDL_LOSS] << "%";
        out << "  t " << std::setprecision(3) << m.progress[WDL_WIN] << "/" << m.progress[WDL_DRAW] << "/" << m.progress[WDL_LOSS] << std::setprecision(1);
        out << (m.exact ? "  (규칙으로 확정)" : "") << "\n";
    }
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
    out << "\n" << san << " 를 둔 뒤의 평가: 효용 점수 " << win_percent(-r.value) << "%";
    if (r.hasWDL) out << "  WDL " << 100 * r.wdl[WDL_LOSS] << "/" << 100 * r.wdl[WDL_DRAW] << "/" << 100 * r.wdl[WDL_WIN] << "%";
    out << "  t " << std::setprecision(3) << r.progress[WDL_LOSS] << "/" << r.progress[WDL_DRAW] << "/" << r.progress[WDL_WIN] << std::setprecision(1);
    out << "  (아래 +는 두는 쪽에 유리, 효용 점수 변화 %p)\n"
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
        out << "  " << pad(label(t), 28) << pad(ex.net().cfg.kind == TK_INFO ? num(100 * r.attention[size_t(t)], false) + "%" : "-", 9) << pad(num(-r.removal[size_t(t)], true), 9)
            << pad(num(-r.doubled[size_t(t)], true), 9) << pad(num(-r.contrib[size_t(t)], true), 9) << pad(std::to_string(r.active[size_t(t)]), 9)
            << (alt[size_t(t)] == base ? "그대로" : game::to_san(pos, alt[size_t(t)])) << "\n";
    if (!r.registerAttention.empty()) {
        out << "\n레지스터 주목:";
        for (size_t i = 0; i < r.registerAttention.size(); ++i)
            out << "  R" << i + 1 << " " << 100 * r.registerAttention[i] << "%";
        out << "\n";
    }
    const Features& f = ex.features();
    const int kind = ex.net().cfg.kind;
    if (kind != TK_INFO) {
        auto sl = r.slots;
        std::stable_sort(sl.begin(), sl.end(), [](const auto& a, const auto& c) { return std::abs(a.removal) > std::abs(c.removal); });
        out << "\n" << (kind == TK_PIECE ? "기물" : "칸") << "별 (제거 = 그 토큰의 정보를 모두 지웠을 때)\n  " << pad("토큰", 22) << pad("주목", 9) << pad("제거", 9) << "기여\n";
        for (int i = 0; i < topItems && i < int(sl.size()); ++i) {
            const int q = sl[size_t(i)].slot, pc = f.piece[q];
            const std::string nm = f.square[q] < 0 ? "공통(상태·캐슬링)"
                                 : (pc ? std::string(pc < 8 ? "상대 " : "나의 ") : "") + PIECE_NAME[pc & 7] + " " + sq_name(f.square[q]);
            out << "  " << pad(nm, 22) << pad(num(100 * sl[size_t(i)].attention, false) + "%", 9) << pad(num(-sl[size_t(i)].removal, true), 9)
                << num(-sl[size_t(i)].contrib, true) << "\n";
        }
    }
    out << "\n크게 기여한 정보 하나하나\n";
    for (int i = 0; i < topItems && i < int(r.items.size()); ++i) {
        const auto& it = r.items[size_t(i)];
        std::string n = feat_name(f, kind, it.slot, it.k, b.stm);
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
        // 기물별·칸별 망: 기물 종류마다 (공통 0, 아군 1~6, 상대 9~14, 빈 칸 8)
        std::array<double, 16> sAtt{}, sRem{}, sCnt{};
        std::array<double, 32> regAtt{};  // NetConfig 의 최대 레지스터 수
        int n = 0;
        void add(const Sum& o) {
            for (size_t k = 0; k < regAtt.size(); ++k) regAtt[k] += o.regAtt[k];
            for (size_t k = 0; k < 16; ++k) { sAtt[k] += o.sAtt[k]; sRem[k] += o.sRem[k]; sCnt[k] += o.sCnt[k]; }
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
            play_selfplay_game(a, c, seed * 1000003 + id, g, -1, {}, true);
            if (g.empty()) continue;  // 시작 포지션을 생성하지 못한 경우
            util::Rng rng(seed ^ (id * 7919 + 13));
            for (int k = 0; k < 4 && taken < positions; ++k) {  // 한 게임에서 4 포지션만 (비슷한 포지션 중복 방지)
                Position pos;
                StateInfo si;
                if (!pos.set(train::sample_fen(g[rng.uniform(g.size())]), si) || !has_legal_move(pos)) continue;
                if (taken++ >= positions) break;
                const TokenReport r = ex.position(board_of(pos));
                for (size_t k = 0; k < r.registerAttention.size(); ++k) s.regAtt[k] += r.registerAttention[k];
                for (const auto& q : r.slots) {
                    const Features& f = ex.features();
                    const size_t g = size_t(f.square[q.slot] < 0 ? 0 : f.piece[q.slot] ? f.piece[q.slot] : 8);
                    s.sAtt[g] += q.attention;
                    s.sRem[g] += std::abs(q.removal);
                    ++s.sCnt[g];
                }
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
        for (int f = 0; f < info_rows(net->cfg.kind, t); ++f) {
            double q = 0;
            for (int i = 0; i < net->cfg.d; ++i) {
                const double x = net->w[net->emb[t] + size_t(f) * size_t(net->cfg.d) + size_t(i)];
                q += x * x;
            }
            norm[size_t(t)] += std::sqrt(q) / info_rows(net->cfg.kind, t);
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
            << pad(num(total.dbl[t] / n, 2), 9) << pad(num(total.con[t] / n, 2), 9) << pad(net->cfg.kind == TK_INFO ? num(100 * total.att[t] / n, 1) + "%" : "-", 9)
            << pad(num(total.act[t] / n, 1), 10) << num(norm[t], 3) << "\n";
        if (f) f << token_key(ti) << ',' << total.chg[t] / n << ',' << total.rem[t] / n << ',' << total.dbl[t] / n << ',' << total.con[t] / n << ','
                 << total.att[t] / n << ',' << total.act[t] / n << ',' << norm[t] << "\n";
    }
    if (net->cfg.registers) {
        out << "\n레지스터 평균 주목:" << std::fixed << std::setprecision(1);
        for (int i = 0; i < net->cfg.registers; ++i) out << "  R" << i + 1 << " " << 100 * total.regAtt[size_t(i)] / n << "%";
        out << "\n";
    }
    if (net->cfg.kind == TK_INFO) return;
    out << "\n토큰 종류별 (토큰 하나당 평균)\n  " << pad("토큰", 16) << pad("포지션당 수", 13) << pad("주목", 9) << "제거\n";
    for (int g = 0; g < 16; ++g) {
        const double c = total.sCnt[size_t(g)];
        if (c == 0) continue;
        const std::string nm = g == 0 ? "공통" : g == 8 ? "빈 칸" : std::string(g < 8 ? "아군 " : "상대 ") + PIECE_NAME[g & 7];
        out << "  " << pad(nm, 16) << pad(num(c / n, 1), 13) << pad(num(100 * total.sAtt[size_t(g)] / c, 1) + "%", 9) << num(total.sRem[size_t(g)] / c, 2) << "\n";
    }
}

}  // namespace dolus::zero
