// ======================================================================
// Dolus 4 (예비) — src/zero/trainer.h
// ======================================================================
// 책임: 자기대국 강화 학습. 사람 지식(HCE)도 Dolus 3 의 망도 쓰지 않는다. 배우는 것은 게임 결과뿐이다.
//
// 한 세대: 최신 망으로 자기대국 games_per_gen 판 → 재생 버퍼에 추가 → 새 샘플 수 × reuse 만큼 AdamW 학습
//   보상: 승 +1, 무 0, 패 −1. 목표값 G_t = −γ·[ (1 − λ)·v(s_{t+1}) + λ·G_{t+1} ], 끝 포지션 G_T = −1(메이트 당함) 또는 0
//         (G 와 v 는 그 포지션의 차례인 쪽 기준. λ = 1 이면 할인된 최종 결과 그대로)
//   시작: start_mix 비율은 표준 시작 + 무작위 수, 나머지는 무작위 기물 배치
//
// 포함할 내용: struct ZeroConfig, play_selfplay_game(), class ZeroRun (상태 저장·재개·학습 루프)
// 구현 규칙: 헤더 구현, namespace dolus::zero, 상대 경로 include.
// ======================================================================
#pragma once

#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>

#include "zero_match.h"
#include "proofs.h"
#include "../game/random_pos.h"
#include "../util/kvconfig.h"
#include "../util/timer.h"

namespace dolus::zero {

struct ZeroConfig {
    // 망
    int d_model = 128, layers = 4, heads = 4, mlp = 256, registers = 4;
    bool wdl = true;
    std::string token_kind = "info";  // 토큰화 방식: info | piece | square
    std::string tokens_off;  // 끌 정보 키를 쉼표로 (예: us_pmate,them_pmate)
    // 자기대국
    int games_per_gen = 128, max_plies = 200, random_plies_min = 2, random_plies_max = 10;
    double start_mix = 0.5;
    double temp = 0.01, temp_late = 0.003;  // 처음 temp_plies 수까지 temp, 그 뒤 temp_late (점수 −1 ~ 1 기준 온도)
    int temp_plies = 20;
    // 보상
    double gamma = 0.995, lambda = 0.8;  // λ 비교: docs/DOLUS4.md §4
    // 학습
    int batch = 256, buffer = 300000;
    double reuse = 3, lr = 5e-4, lr_min = 5e-5, wd = 0.01;
    int warmup_steps = 300, max_gens = 2000, lr_cycle_steps = 10000;
    double lr_cycle_decay = 0.9;
    double wdl_weight = 1.0;
    // 자기대국 전에 규칙으로 증명된 포지션만 학습. optimizer step 으로 진행도를 기록한다.
    int pretrain_steps = 1000, pretrain_samples = 4096, pretrain_mate = 2;
    bool mirror = true;  // 캐슬링 권리가 없으면 절반을 좌우 반전
    // 평가
    int eval_every = 50, eval_games = 100, keep_every = 100;
    uint64_t seed = 1;

    template <class F>
    void each(F&& f) {
        f("d_model", d_model); f("layers", layers); f("heads", heads); f("mlp", mlp); f("registers", registers); f("wdl", wdl); f("token_kind", token_kind); f("tokens_off", tokens_off);
        f("games_per_gen", games_per_gen); f("max_plies", max_plies);
        f("random_plies_min", random_plies_min); f("random_plies_max", random_plies_max);
        f("start_mix", start_mix); f("temp", temp); f("temp_late", temp_late); f("temp_plies", temp_plies);
        f("gamma", gamma); f("lambda", lambda); f("batch", batch); f("buffer", buffer); f("reuse", reuse);
        f("lr", lr); f("lr_min", lr_min); f("wd", wd); f("warmup_steps", warmup_steps); f("max_gens", max_gens);
        f("lr_cycle_steps", lr_cycle_steps); f("lr_cycle_decay", lr_cycle_decay); f("wdl_weight", wdl_weight);
        f("pretrain_steps", pretrain_steps); f("pretrain_samples", pretrain_samples); f("pretrain_mate", pretrain_mate);
        f("mirror", mirror); f("eval_every", eval_every); f("eval_games", eval_games); f("keep_every", keep_every); f("seed", seed);
    }
    static bool parse(const std::string& s, int& v) { return num(s, [&](size_t* p) { v = std::stoi(s, p); }); }
    static bool parse(const std::string& s, uint64_t& v) { return num(s, [&](size_t* p) { v = std::stoull(s, p); }); }
    static bool parse(const std::string& s, double& v) { return num(s, [&](size_t* p) { v = std::stod(s, p); }); }
    static bool parse(const std::string& s, bool& v) {
        v = s == "1" || s == "true" || s == "on";
        return v || s == "0" || s == "false" || s == "off";
    }
    static bool parse(const std::string& s, std::string& v) { v = s; return true; }
    static bool structural(const std::string& k) {
        return k == "d_model" || k == "layers" || k == "heads" || k == "mlp" || k == "token_kind" || k == "tokens_off" || k == "registers" || k == "wdl"
            || k == "pretrain_steps" || k == "pretrain_samples" || k == "pretrain_mate";
    }
    bool set(const std::string& key, const std::string& val) {
        bool ok = false;
        each([&](const char* k, auto& v) { if (key == k) ok = parse(val, v); });
        return ok;
    }
    bool load(const std::string& path) {
        util::KvConfig kv;
        if (!kv.load(path)) return false;
        // 이전 실행은 구조와 사전학습/스케줄을 조용히 변경하지 않는다.
        if (!kv.has("registers")) registers = 0;
        if (!kv.has("wdl")) wdl = false;
        if (!kv.has("pretrain_steps")) pretrain_steps = 0;
        if (!kv.has("lr_cycle_steps")) lr_cycle_steps = 0;
        bool ok = true;
        each([&](const char* k, auto& v) { if (kv.has(k) && !parse(kv.get(k), v)) ok = false; });
        return ok;
    }
    bool save(const std::string& path) {
        util::KvConfig kv;
        each([&](const char* k, auto& v) {
            std::ostringstream s;
            s << std::setprecision(std::numeric_limits<double>::max_digits10) << v;
            kv.set(k, s.str());
        });
        return kv.save(path, "Dolus 4 예비 학습 설정 (docs/DOLUS4.md)");
    }
    bool valid(std::string* why) const {
        auto bad = [&](const char* m) { if (why) *why = m; return false; };
        NetConfig n;
        if (!net_config(n)) return bad("token_kind 는 info|piece|square, tokens_off 는 zero tokens 의 키만 (모두 끌 수는 없음)");
        if (!n.valid()) return bad("망 구조 값이 범위를 벗어났습니다 (d_model 은 heads 의 배수, 16~1024)");
        if (games_per_gen < 1 || max_plies < 10 || random_plies_min < 0 || random_plies_max < random_plies_min) return bad("자기대국 값 오류");
        if (start_mix < 0 || start_mix > 1 || temp < 0 || temp_late < 0) return bad("start_mix 는 0~1, temp 는 0 이상");
        if (!std::isfinite(gamma) || !std::isfinite(lambda) || gamma <= 0 || gamma > 1 || lambda < 0 || lambda > 1) return bad("gamma 는 0~1, lambda 는 0~1");
        if (batch < 1 || buffer < batch || reuse <= 0 || lr <= 0 || lr_min < 0 || lr_min > lr || wd < 0 || max_gens < 1) return bad("학습 값 오류");
        if (!std::isfinite(lr) || !std::isfinite(lr_min) || !std::isfinite(lr_cycle_decay) || !std::isfinite(wdl_weight)
            || warmup_steps < 0 || lr_cycle_steps < 0 || (lr_cycle_steps && (lr_cycle_steps < 3 || warmup_steps > lr_cycle_steps - 2 || lr_min <= 0))
            || lr_cycle_decay <= 0 || lr_cycle_decay > 1 || wdl_weight < 0)
            return bad("순환 학습률 또는 WDL 가중치 오류");
        if (pretrain_steps < 0 || pretrain_samples < 3 || pretrain_samples > 100000 || pretrain_mate < 1 || pretrain_mate > 3)
            return bad("사전학습 설정 오류");
        if (eval_every < 0 || eval_games < 2 || keep_every < 0) return bad("평가 값 오류");
        return true;
    }
    bool net_config(NetConfig& n) const {
        n.d = d_model;
        n.layers = layers;
        n.heads = heads;
        n.mlp = mlp;
        n.registers = registers;
        n.wdl = wdl;
        n.kind = -1;
        for (int k = 0; k < TOKEN_KIND_NB; ++k)
            if (token_kind == TOKEN_KIND_KEY[k]) n.kind = k;
        if (n.kind < 0) return false;
        std::stringstream ss(tokens_off);
        for (std::string k; std::getline(ss, k, ',');) {
            if (k.empty()) continue;
            const int t = token_from_key(k);
            if (t < 0) return false;
            n.tokens &= ~(1u << t);
        }
        return n.tokens != 0;
    }

private:
    template <class F>
    static bool num(const std::string& s, F&& f) {
        try {
            size_t p = 0;
            f(&p);
            return p == s.size() && !s.empty();
        } catch (...) { return false; }
    }
};

// optimizer_step 은 완료한 업데이트 수. 목표 세대 수를 늘려도 새 실행의 학습률은 그대로 이어진다.
// 매 주기 바닥 → warmup → cosine → 바닥. 주기 최고값은 최초 진폭의 25% 아래로 떨어지지 않는다.
inline double zero_lr(const ZeroConfig& c, uint64_t optimizer_step, int gen) {
    if (!c.lr_cycle_steps) {  // 기존 실행 호환 모드
        const double p = std::min(1.0, double(gen) / c.max_gens);
        return (c.lr_min + (c.lr - c.lr_min) * 0.5 * (1 + std::cos(3.141592653589793 * p)))
            * std::min(1.0, double(optimizer_step + 1) / std::max(1, c.warmup_steps));
    }
    const uint64_t cycle = optimizer_step / uint64_t(c.lr_cycle_steps);
    const int step = int(optimizer_step % uint64_t(c.lr_cycle_steps));
    const double peak = c.lr_min + (c.lr - c.lr_min) * std::max(0.25, std::pow(c.lr_cycle_decay, double(cycle)));
    const int warm = std::max(1, c.warmup_steps);
    if (step < warm) return c.lr_min + (peak - c.lr_min) * double(step) / warm;
    const double p = double(step - warm) / (c.lr_cycle_steps - 1 - warm);
    return c.lr_min + (peak - c.lr_min) * 0.5 * (1 + std::cos(3.141592653589793 * p));
}

// ---------------------------------------------------------------- 자기대국 한 판
// 샘플: PackedSample 의 search_score = 목표값 × 32000, hce = 그때 망의 평가 × 32000,
// trap = 반복 여부, result = 결과(차례 기준, WDL 실행에서 최대 수 도달로 중단한 게임은 2 = 미확정).
struct GameStats {
    int plies = 0, result = 0;  // result: 백 기준
    bool mate = false;
    bool from_random = false;
};

inline GameStats play_selfplay_game(Agent& agent, const ZeroConfig& c, uint64_t seed, std::vector<train::PackedSample>& out) {
    util::Rng rng(seed);
    std::deque<StateInfo> st(1);
    Position pos;
    GameStats gs;
    gs.from_random = rng.real01() >= c.start_mix;
    if (gs.from_random) {
        static const game::RandomPosConfig rc;
        if (!game::generate_random_position(rng, rc, pos, st[0])) pos.set(StartFEN, st[0]);
    } else {
        while (true) {
            st.clear();
            st.emplace_back();
            pos.set(StartFEN, st[0]);
            const int n = c.random_plies_min + int(rng.uniform(uint64_t(c.random_plies_max - c.random_plies_min + 1)));
            int i = 0;
            for (; i < n; ++i) {
                MoveList<LEGAL> l(pos);
                if (!l.size()) break;
                st.emplace_back();
                pos.do_move(l.begin()[rng.uniform(l.size())].move, st.back());
            }
            float exact;
            if (i == n && !terminal_after(pos, exact)) break;
        }
    }
    const size_t first = out.size();
    std::vector<float> v;  // v[i]: 샘플 i 에 대한 망 평가 (차례 기준). 첫 포지션은 평가한 적이 없어 0 (쓰이지 않음)
    auto record = [&](float value) {
        train::PackedSample s = train::pack(pos);
        s.trap = pos.state()->repetition != 0;
        s.ply = uint16_t(gs.plies);
        s.hce = int16_t(value * 32000);
        out.push_back(s);
        v.push_back(value);
    };
    record(0);
    double G = 0;  // 끝 포지션의 값 (차례 기준)
    bool terminal = false;
    while (gs.plies < c.max_plies) {
        const int i = agent.choose(pos, &rng, gs.plies < c.temp_plies ? c.temp : c.temp_late);
        const MoveScore m = agent.scores()[size_t(i)];
        st.emplace_back();
        pos.do_move(m.move, st.back());
        ++gs.plies;
        if (m.exact) {
            G = -m.score;
            gs.mate = m.score > 0;
            terminal = true;
            break;
        }
        record(-m.score);
    }
    gs.result = G == 0 ? 0 : (pos.side_to_move() == WHITE ? -1 : 1);
    // 뒤에서 앞으로 λ-수익. 최대 수에 닿은 게임은 무승부(0)로 본다
    const size_t n = v.size();
    if (!terminal) G = 0;
    for (size_t i = n; i-- > 0;) {
        if (i + 1 < n) G = -c.gamma * ((1 - c.lambda) * v[i + 1] + c.lambda * G);
        else if (terminal) G = -c.gamma * G;
        train::PackedSample& s = out[first + i];
        s.search_score = int16_t(std::lround(G * 32000));
        s.plies_to_end = uint16_t(gs.plies - int(i));
        // 시간 제한 무승부는 가치 보상에서만 0. WDL 에서는 규칙으로 확정되지 않았으므로 제외한다.
        s.result = int8_t(!terminal && agent.net().cfg.wdl ? 2 : (s.stm() == WHITE ? gs.result : -gs.result));
    }
    return gs;
}

// ---------------------------------------------------------------- AdamW (한 줄 배열)
class ZeroAdam {
public:
    uint64_t t = 0;
    std::vector<float> m, v;
    void reset(size_t n) {
        t = 0;
        m.assign(n, 0.0f);
        v.assign(n, 0.0f);
    }
    void step(Net& net, const std::vector<float>& g, float gscale, double lr, double wd, const std::vector<uint8_t>& decay, int threads) {
        ++t;
        const float b1 = 0.9f, b2 = 0.999f;
        const float a = float(lr / (1 - std::pow(0.9, double(t)))), c2 = float(1 / (1 - std::pow(0.999, double(t)))), w1 = float(lr * wd);
        const size_t n = net.w.size();
        auto part = [&](size_t lo, size_t hi) {
            float *w = net.w.data(), *mm = m.data(), *vv = v.data();
            const float* gg = g.data();
            const uint8_t* dd = decay.data();
            for (size_t i = lo; i < hi; ++i) {
                const float x = gg[i] * gscale;
                mm[i] = b1 * mm[i] + (1 - b1) * x;
                vv[i] = b2 * vv[i] + (1 - b2) * x * x;
                w[i] -= a * mm[i] / (std::sqrt(vv[i] * c2) + 1e-8f) + w1 * float(dd[i]) * w[i];
            }
        };
        std::vector<std::thread> th;
        for (int k = 1; k < threads; ++k) th.emplace_back(part, n * size_t(k) / size_t(threads), n * size_t(k + 1) / size_t(threads));
        part(0, n / size_t(threads));
        for (std::thread& x : th) x.join();
        // LayerNorm 이득은 역전파에서 나누므로 0 에서 떨어뜨린다 (vit.h norm_back)
        const size_t d = size_t(net.cfg.d);
        auto guard = [&](size_t o) {
            for (size_t i = o; i < o + d; ++i) net.w[i] = std::max(net.w[i], 1e-2f);
        };
        guard(net.finLN);
        for (const Net::Layer& l : net.layer) { guard(l.ln1); guard(l.ln2); }
    }
};

// 가중치 감쇠 대상: 행렬만 (편향, LayerNorm, 토큰 편향 제외)
inline std::vector<uint8_t> decay_mask(const Net& n) {
    std::vector<uint8_t> k(n.w.size(), 1);
    const size_t d = size_t(n.cfg.d), m = size_t(n.cfg.mlp);
    auto off = [&](size_t o, size_t c) { std::fill_n(k.begin() + long(o), c, uint8_t(0)); };
    off(n.tokBias, size_t(slot_biases(n.cfg.kind)) * d);
    off(n.finLN, 2 * d);
    off(n.headB, 1);
    if (n.cfg.registers) off(n.registerW, size_t(n.cfg.registers) * d);
    if (n.cfg.wdl) off(n.wdlB, 3);
    for (const Net::Layer& l : n.layer) { off(l.ln1, 2 * d); off(l.ln2, 2 * d); off(l.qkvB, 3 * d); off(l.outB, d); off(l.b1, m); off(l.b2, d); }
    return k;
}

// 할인 가치 MSE 와 확정 결과 WDL CE 의 기울기. WDL 은 정답이 있는 샘플끼리만 평균한다.
class GradWorker {
public:
    double run(const Net& net, const std::vector<const train::PackedSample*>& batch, const std::vector<uint8_t>& flip, int threads,
               std::vector<float>& grad, double wdl_weight = 1.0) {
        known = correct = 0;
        wdl_loss = 0;
        for (const auto* sample : batch)
            if (net.cfg.wdl && sample->result >= -1 && sample->result <= 1) ++known;
        const int B = int(batch.size()), T = std::max(1, std::min(threads, B));
        if (int(w_.size()) < T) w_.resize(size_t(T));
        std::vector<std::thread> th;
        auto job = [&](int k) {
            W& w = w_[size_t(k)];
            w.g.assign(net.w.size(), 0.0f);
            w.loss = w.wdl_loss = 0;
            w.correct = 0;
            constexpr int CH = 32;  // 캐시에 맞는 작은 묶음
            w.f.resize(CH);
            for (int lo = B * k / T, hi = B * (k + 1) / T; lo < hi; lo += CH) {
                const int n = std::min(CH, hi - lo);
                const Features* p[CH];
                float out[CH], dout[CH], probs[CH * 3], dwdl[CH * 3] = {};
                for (int i = 0; i < n; ++i) {
                    extract(board_of(*batch[size_t(lo + i)]), w.f[size_t(i)], net.cfg.kind, net.cfg.tokens, flip[size_t(lo + i)] != 0);
                    p[i] = &w.f[size_t(i)];
                }
                w.pass.forward(net, p, n, out, nullptr, nullptr, net.cfg.wdl ? probs : nullptr);
                for (int i = 0; i < n; ++i) {
                    const float e = out[i] - float(batch[size_t(lo + i)]->search_score) / 32000.0f;
                    w.loss += double(e) * e;
                    dout[i] = 2 * e / float(B);
                    const int result = batch[size_t(lo + i)]->result;
                    if (net.cfg.wdl && result >= -1 && result <= 1) {
                        const int label = 1 - result;
                        w.wdl_loss += w.pass.wdl_nll(i, label);
                        const float* pp = probs + 3 * i;
                        w.correct += int(std::max_element(pp, pp + 3) - pp) == label;
                        for (int k = 0; k < 3; ++k)
                            dwdl[3 * i + k] = float(wdl_weight / known) * (pp[k] - float(k == label));
                    }
                }
                w.pass.backward(net, p, dout, w.g.data(), net.cfg.wdl ? dwdl : nullptr);
            }
        };
        for (int k = 1; k < T; ++k) th.emplace_back(job, k);
        job(0);
        for (std::thread& t : th) t.join();
        double loss = w_[0].loss;
        wdl_loss = w_[0].wdl_loss;
        correct = w_[0].correct;
        grad.swap(w_[0].g);
        for (int k = 1; k < T; ++k) {
            loss += w_[size_t(k)].loss;
            wdl_loss += w_[size_t(k)].wdl_loss;
            correct += w_[size_t(k)].correct;
            const float* s = w_[size_t(k)].g.data();
            float* o = grad.data();
            for (size_t i = 0; i < grad.size(); ++i) o[i] += s[i];
        }
        wdl_loss /= std::max(1, known);
        return loss / B;
    }
    int known = 0, correct = 0;
    double wdl_loss = 0;

private:
    struct W {
        Pass pass;
        std::vector<Features> f;
        std::vector<float> g;
        double loss = 0, wdl_loss = 0;
        int correct = 0;
    };
    std::deque<W> w_;
};

// ---------------------------------------------------------------- 학습 실행
class ZeroRun {
public:
    explicit ZeroRun(std::string name) : dir_("runs/" + std::move(name)) {}
    ZeroConfig cfg;
    int gen = 0;
    std::shared_ptr<Net> net;

    std::string dir() const { return dir_; }
    std::string net_path() const { return dir_ + "/net.d4"; }
    bool pretraining_pending() const { return adam_.t < uint64_t(cfg.pretrain_steps); }

    bool create(const ZeroConfig& c, std::string* err) {
        if (util::file_exists(dir_ + "/state.bin")) { *err = "이미 있는 실행입니다: " + dir_; return false; }
        cfg = c;
        NetConfig nc;
        if (!cfg.valid(err) || !cfg.net_config(nc)) return false;
        util::make_dirs(dir_ + "/nets");
        net = std::make_shared<Net>(nc);
        net->init(cfg.seed);
        adam_.reset(net->w.size());
        return cfg.save(dir_ + "/config.cfg") && save(err);
    }
    bool open(std::string* err) {
        std::vector<uint8_t> v;
        if (!cfg.load(dir_ + "/config.cfg") || !util::read_file(dir_ + "/state.bin", v) || v.size() < 8) { *err = "실행이 없습니다: " + dir_; return false; }
        util::BinReader tail(v.data() + v.size() - 4, 4);
        if (tail.u32() != util::crc32(v.data(), v.size() - 4)) { *err = "state.bin 이 손상되었습니다"; return false; }
        util::BinReader r(v);
        net = Net::read(r, err);
        if (!net) return false;
        NetConfig nc;
        if (!cfg.valid(err) || !cfg.net_config(nc) || !(net->cfg == nc)) {
            *err = "설정과 저장된 망의 구조가 일치하지 않습니다";
            return false;
        }
        gen = int(r.u32());
        games_ = r.u64();
        samples_ = r.u64();
        seconds_ = double(r.u64()) / 1000;
        adam_.reset(net->w.size());
        adam_.t = r.u64();
        r.f32_array(adam_.m.data(), adam_.m.size());
        r.f32_array(adam_.v.data(), adam_.v.size());
        const uint64_t n = r.u64();
        if (!r.ok() || r.remaining() < 4 || n > (r.remaining() - 4) / train::PackedSample::BYTES) { *err = "state.bin 이 잘렸습니다"; return false; }
        for (uint64_t i = 0; i < n; ++i) {
            uint8_t b[train::PackedSample::BYTES];
            r.bytes(b, sizeof(b));
            train::PackedSample s;
            s.read(b);
            buf_.push_back(s);
        }
        return true;
    }
    bool save(std::string* err) const {
        util::BinWriter b;
        net->write(b);
        b.u32(uint32_t(gen));
        b.u64(games_);
        b.u64(samples_);
        b.u64(uint64_t(seconds_ * 1000));
        b.u64(adam_.t);
        b.f32_array(adam_.m.data(), adam_.m.size());
        b.f32_array(adam_.v.data(), adam_.v.size());
        b.u64(buf_.size());
        for (const train::PackedSample& s : buf_) {
            uint8_t o[train::PackedSample::BYTES];
            s.write(o);
            b.bytes(o, sizeof(o));
        }
        b.u32(util::crc32(b.data()));
        if (!util::atomic_save(dir_ + "/state.bin", b.data(), false) || !net->save(net_path())) {
            if (err) *err = "저장 실패: " + dir_;
            return false;
        }
        return true;
    }

    // maxSec(0 = 무제한) 또는 max_gens 까지 학습한다. stop 이 참이 되면 그 세대를 마치고 저장한다
    bool train(int threads, double maxSec, std::ostream& out, std::atomic<bool>* stop, std::string* err) {
        util::Stopwatch total;
        const double sec0 = seconds_;
        double lastSave = 0, lastGen = 0;
        const std::vector<uint8_t> decay = decay_mask(*net);
        std::vector<float> grad;
        if (adam_.t < uint64_t(cfg.pretrain_steps)) {
            if (!pretrain(threads, maxSec, total, sec0, decay, grad, out, stop, err)) return false;
            if (adam_.t < uint64_t(cfg.pretrain_steps)) return save(err);
        }
        while (gen < cfg.max_gens && !(stop && *stop)) {
            const double now = total.elapsed_ms() / 1000.0;
            if (maxSec > 0 && now + lastGen > maxSec) break;
            util::Stopwatch sw;
            // 자기대국: 게임 시드는 (seed, 세대, 게임 번호)로 정해 쓰레드 수와 무관
            std::vector<std::vector<train::PackedSample>> got(static_cast<size_t>(cfg.games_per_gen));
            std::vector<GameStats> gs(got.size());
            std::atomic<int> next{0};
            const std::shared_ptr<const Net> snap = net;
            auto play = [&]() {
                Agent a(snap);
                for (int i; (i = next++) < cfg.games_per_gen;)
                    gs[size_t(i)] = play_selfplay_game(a, cfg, (cfg.seed * 1000003 + uint64_t(gen)) * 1000003 + uint64_t(i), got[size_t(i)]);
            };
            run_threads(threads, play);
            const double playSec = sw.elapsed_ms() / 1000.0;
            size_t fresh = 0;
            int w = 0, d = 0, l = 0;
            double plies = 0, verr = 0;
            for (size_t i = 0; i < got.size(); ++i) {
                (gs[i].result > 0 ? w : gs[i].result < 0 ? l : d)++;
                plies += gs[i].plies;
                for (size_t k = 0; k < got[i].size(); ++k) {
                    const double e = (got[i][k].hce - got[i][k].search_score) / 32000.0;
                    if (k) verr += e * e;
                    buf_.push_back(got[i][k]);
                }
                fresh += got[i].size();
            }
            while (int(buf_.size()) > cfg.buffer) buf_.pop_front();
            games_ += got.size();
            samples_ += fresh;
            // 학습
            util::Rng rng(cfg.seed ^ (0x5EED0000ULL + uint64_t(gen) * 7919));
            const int steps = std::max(1, int(double(fresh) * cfg.reuse / cfg.batch));
            double loss = 0, lr = 0, gn = 0, ce = 0;
            uint64_t known = 0, correct = 0;
            for (int s = 0; s < steps; ++s) {
                std::vector<const train::PackedSample*> b(static_cast<size_t>(cfg.batch));
                std::vector<uint8_t> flip(b.size());
                for (size_t i = 0; i < b.size(); ++i) {
                    b[i] = &buf_[rng.uniform(buf_.size())];
                    flip[i] = cfg.mirror && !b[i]->castling() && (rng.next() & 1);
                }
                loss += gw_.run(*net, b, flip, threads, grad, cfg.wdl_weight);
                ce += gw_.wdl_loss * gw_.known;
                known += gw_.known; correct += gw_.correct;
                double g2 = 0;
                for (float g : grad) g2 += double(g) * g;
                const double norm = std::sqrt(g2);
                if (!std::isfinite(norm)) { *err = "기울기가 발산했습니다 (lr 을 낮추세요)"; return false; }
                gn += norm;
                lr = zero_lr(cfg, adam_.t, gen);
                adam_.step(*net, grad, float(norm > 1 ? 1 / norm : 1), lr, cfg.wd, decay, threads);
            }
            ++gen;
            lastGen = sw.elapsed_ms() / 1000.0;
            seconds_ = sec0 + total.elapsed_ms() / 1000.0;
            std::ostringstream row;
            row << std::fixed << gen << ',' << games_ << ',' << samples_ << ',' << std::setprecision(1) << seconds_ << ',' << playSec << ','
                << lastGen - playSec << ',' << std::setprecision(4) << loss / steps << ',' << verr / std::max<size_t>(1, fresh - got.size())
                << ',' << w << ',' << d << ',' << l << ',' << std::setprecision(1) << plies / double(got.size()) << ',' << buf_.size() << ','
                << std::setprecision(6) << lr << ',' << std::setprecision(3) << gn / steps;
            append("log.csv", "gen,games,samples,sec,play_sec,train_sec,loss,value_err,white_win,draw,black_win,avg_plies,buffer,lr,grad_norm", row.str());
            if (cfg.wdl) {
                std::ostringstream wr;
                wr << gen << ',' << adam_.t << ',' << known << ',' << ce / std::max<uint64_t>(1, known)
                   << ',' << double(correct) / std::max<uint64_t>(1, known);
                append("wdl.csv", "gen,optimizer_step,known,wdl_ce,wdl_accuracy", wr.str());
            }
            out << "세대 " << gen << ": 백승 " << w << " 무 " << d << " 흑승 " << l << ", 평균 " << std::fixed << std::setprecision(0)
                << plies / double(got.size()) << "수, 손실 " << std::setprecision(4) << loss / steps << ", 자기대국 " << std::setprecision(1)
                << playSec << "초 학습 " << lastGen - playSec << "초";
            if (cfg.wdl) out << ", WDL CE " << std::setprecision(4) << ce / std::max<uint64_t>(1, known)
                             << " (정답 " << known << ", 정확도 " << double(correct) / std::max<uint64_t>(1, known) << ")";
            out << "\n" << std::flush;
            if (cfg.keep_every && gen % cfg.keep_every == 0) {
                char f[64];
                std::snprintf(f, sizeof(f), "/nets/gen_%05d.d4", gen);
                net->save(dir_ + f);
            }
            if (cfg.eval_every && gen % cfg.eval_every == 0) evaluate(threads, out);
            seconds_ = sec0 + total.elapsed_ms() / 1000.0;
            if (total.elapsed_ms() / 1000.0 - lastSave > 300) {
                if (!save(err)) return false;
                lastSave = total.elapsed_ms() / 1000.0;
            }
        }
        return save(err);
    }

    void status(std::ostream& out) const {
        out << dir_ << ": 세대 " << gen << " / " << cfg.max_gens << ", 게임 " << games_ << ", 포지션 " << samples_ << ", 버퍼 " << buf_.size()
            << ", 학습 시간 " << std::fixed << std::setprecision(1) << seconds_ / 3600 << "시간\n  망 d" << net->cfg.d << " 층 " << net->cfg.layers << " 머리 "
            << net->cfg.heads << " mlp " << net->cfg.mlp << ", 매개변수 " << net->w.size() << "개, 토큰 "
            << TOKEN_KIND_KEY[net->cfg.kind] << ", 정보 " << __builtin_popcount(net->cfg.tokens) << "종"
            << ", 레지스터 " << net->cfg.registers << ", WDL " << (net->cfg.wdl ? "on" : "off") << "\n"
            << "  사전학습 " << std::min(adam_.t, uint64_t(cfg.pretrain_steps)) << "/" << cfg.pretrain_steps
            << ", 총 optimizer step " << adam_.t << ", 다음 lr " << std::setprecision(8) << zero_lr(cfg, adam_.t, gen) << "\n";
    }

private:
    template <class F>
    static void run_threads(int n, F& f) {
        std::vector<std::thread> th;
        for (int i = 1; i < n; ++i) th.emplace_back([&f]() { f(); });
        f();
        for (std::thread& t : th) t.join();
    }
    void append(const char* file, const char* header, const std::string& row) const {
        const std::string p = dir_ + "/" + file;
        const bool fresh = !util::file_exists(p);
        std::ofstream o(p, std::ios::app);
        if (fresh) o << header << "\n";
        o << row << "\n";
    }
    // 검증 데이터는 학습 데이터와 보드(좌우 대칭 포함)가 겹치지 않으며 optimizer 에 전달하지 않는다.
    void proof_eval(const std::vector<train::PackedSample>& data, double lr, double train_loss, double train_ce, std::ostream& out) const {
        double mse = 0, ce = 0;
        int correct = 0;
        Pass pass;
        constexpr int CH = 32;
        std::vector<Features> f(CH);
        for (size_t lo = 0; lo < data.size(); lo += CH) {
            const int n = int(std::min<size_t>(CH, data.size() - lo));
            const Features* p[CH];
            float v[CH], probs[CH * 3];
            for (int i = 0; i < n; ++i) {
                extract(board_of(data[lo + size_t(i)]), f[size_t(i)], net->cfg.kind, net->cfg.tokens);
                p[i] = &f[size_t(i)];
            }
            pass.forward(*net, p, n, v, nullptr, nullptr, cfg.wdl ? probs : nullptr);
            for (int i = 0; i < n; ++i) {
                const auto& x = data[lo + size_t(i)];
                const double e = v[i] - x.search_score / 32000.0;
                mse += e * e;
                if (cfg.wdl) {
                    const int label = 1 - x.result;
                    ce += pass.wdl_nll(i, label);
                    const float* pp = probs + 3 * i;
                    correct += int(std::max_element(pp, pp + 3) - pp) == label;
                }
            }
        }
        mse /= data.size(); ce /= data.size();
        const double acc = double(correct) / data.size();
        // 메이트 1은 Agent 가 종국을 규칙으로 감지하므로 제외. 검증 퍼즐에서 선택한 한 수가
        // 최단 강제 메이트임을 별도 증명한다. 노드 제한으로 증명되지 않은 수는 성공으로 세지 않는다.
        Agent agent(net);
        int puzzles = 0, solved = 0;
        for (const auto& x : data) {
            if (x.result != 1 || x.plies_to_end < 3) continue;
            Position pos;
            StateInfo si, child;
            if (!train::unpack(x, pos, si)) continue;
            ++puzzles;
            const int idx = agent.choose(pos);
            if (idx < 0) continue;
            const Move move = agent.scores()[size_t(idx)].move;
            pos.do_move(move, child);
            const ProofResult proof = prove_position(pos, int(x.plies_to_end) - 1, 100000);
            if (proof.result == -1 && proof.plies + 1 == x.plies_to_end) ++solved;
        }
        std::ostringstream row;
        row << adam_.t << ',' << lr << ',';
        if (adam_.t) row << train_loss;
        row << ',';
        if (adam_.t && cfg.wdl) row << train_ce;
        row << ',' << mse << ',';
        if (cfg.wdl) row << ce << ',' << acc;
        else row << ',';
        row << ',' << solved << ',' << puzzles;
        append("pretrain.csv", "step,lr,last_batch_mse,last_batch_wdl_ce,val_mse,val_wdl_ce,val_wdl_accuracy,mate_solved,mate_total", row.str());
        out << "  사전학습 " << adam_.t << '/' << cfg.pretrain_steps << ", 검증 MSE " << mse;
        if (cfg.wdl) out << ", 검증 WDL CE " << ce << ", 정확도 " << acc;
        if (puzzles) out << ", 최단 강제 메이트 선택 " << solved << '/' << puzzles;
        out << "\n" << std::flush;
    }
    bool pretrain(int threads, double maxSec, util::Stopwatch& total, double sec0,
                  const std::vector<uint8_t>& decay, std::vector<float>& grad, std::ostream& out,
                  std::atomic<bool>* stop, std::string* err) {
        if (stop && *stop) return true;
        std::vector<train::PackedSample> data, validation;
        ProofStats proof_stats;
        // 재개할 때에도 동일한 데이터와 step 별 RNG 를 재구성한다. 미확정 포지션을 임의 정답으로 채우지 않는다.
        if (!generate_proof_batch(cfg.seed ^ 0xD04A0001ULL, cfg.pretrain_samples, cfg.pretrain_mate, cfg.gamma, data, &proof_stats)) {
            *err = "증명된 사전학습 데이터 생성 실패";
            return false;
        }
        ProofKeys keys;
        for (const auto& x : data) keys.insert(proof_board_key(x));
        if (!generate_proof_batch(cfg.seed ^ 0xD04A0002ULL, 192, cfg.pretrain_mate, cfg.gamma, validation, nullptr, &keys)) {
            *err = "독립 검증 데이터 생성 실패";
            return false;
        }
        out << "규칙 증명 사전학습: 학습 " << data.size() << "개, 검증 " << validation.size()
            << "개, 최대 " << cfg.pretrain_mate << "수 메이트"
            << " (학습 W/D/L " << proof_stats.wdl[0] << '/' << proof_stats.wdl[1] << '/' << proof_stats.wdl[2]
            << ", 증명된 자식 " << proof_stats.child_samples << "개, 탐색 노드 " << proof_stats.nodes << ")\n" << std::flush;
        double lastSave = total.elapsed_ms() / 1000.0;
        if (adam_.t == 0) proof_eval(validation, zero_lr(cfg, 0, gen), 0, 0, out);
        while (adam_.t < uint64_t(cfg.pretrain_steps) && !(stop && *stop)) {
            if (maxSec > 0 && total.elapsed_ms() / 1000.0 >= maxSec) break;
            util::Rng rng(cfg.seed ^ (0xD04A1000ULL + adam_.t * 7919));
            std::vector<const train::PackedSample*> b(static_cast<size_t>(cfg.batch));
            std::vector<uint8_t> flip(b.size());
            for (size_t i = 0; i < b.size(); ++i) {
                b[i] = &data[rng.uniform(data.size())];
                flip[i] = cfg.mirror && !b[i]->castling() && (rng.next() & 1);
            }
            const double loss = gw_.run(*net, b, flip, threads, grad, cfg.wdl_weight);
            double g2 = 0;
            for (float g : grad) g2 += double(g) * g;
            const double norm = std::sqrt(g2);
            if (!std::isfinite(norm)) { *err = "사전학습 기울기 발산"; return false; }
            const double lr = zero_lr(cfg, adam_.t, gen);
            adam_.step(*net, grad, float(norm > 1 ? 1 / norm : 1), lr, cfg.wd, decay, threads);
            if (adam_.t % 100 == 0 || adam_.t == uint64_t(cfg.pretrain_steps))
                proof_eval(validation, lr, loss, gw_.wdl_loss, out);
            seconds_ = sec0 + total.elapsed_ms() / 1000.0;
            if (total.elapsed_ms() / 1000.0 - lastSave > 300) {
                if (!save(err)) return false;
                lastSave = total.elapsed_ms() / 1000.0;
            }
        }
        seconds_ = sec0 + total.elapsed_ms() / 1000.0;
        if (!save(err)) return false;
        if (adam_.t == uint64_t(cfg.pretrain_steps)) out << "사전학습 완료: 자기대국 시작\n" << std::flush;
        return true;
    }
    // 정해진 상대와의 대국: 무작위, Dolus 3 HCE 깊이 1
    void evaluate(int threads, std::ostream& out) const {
        for (const char* opp : {"random", "hce@d1"}) {
            ZeroMatchConfig m;
            std::string e;
            m.a.kind = PlayerSpec::ZERO;
            m.a.net = std::make_shared<Net>(*net);
            parse_player(opp, m.b, &e);
            m.games = cfg.eval_games;
            m.conc = threads;
            m.seed = 777;
            const game::SprtState s = run_zero_match(m);
            std::ostringstream row;
            row << gen << ',' << opp << ',' << s.w << ',' << s.d << ',' << s.l;
            append("eval.csv", "gen,opponent,win,draw,loss", row.str());
            out << "  평가 대 " << opp << ": +" << s.w << " =" << s.d << " -" << s.l << "\n" << std::flush;
        }
    }

    std::string dir_;
    uint64_t games_ = 0, samples_ = 0;
    double seconds_ = 0;
    ZeroAdam adam_;
    std::deque<train::PackedSample> buf_;
    GradWorker gw_;
};

}  // namespace dolus::zero
