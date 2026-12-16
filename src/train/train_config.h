// ======================================================================
// Dolus 3 — src/train/train_config.h
// ======================================================================
// 책임: 학습 설정 (runs/<name>/config.cfg).
//
// 포함할 내용:
//   - enum class TrainMode { FAST, DEEP }, LossKind { MSE, HUBER, SIGMOID }
//   - struct TrainConfig { 공통(workers, games_per_gen, epochs, window_gens, batch, lr, wd, lr_decay(세대 단위), max_plies,
//       loss, mirror_aug, ckpt 주기 ...), RandomPosConfig, FAST(fast_*, w_res/w_hce/w_imp/w_trap), DEEP(deep_*, lambda, h0, gate_*) }
//   - load/save(kvconfig), set(key, value), uint32_t hash() (결과에 영향 주는 키만)
//   - 색 반전 증강은 구조상 항등(입력이 같음)이라 두지 않는다 (DESIGN §6.1)
//
// 사용처: train/*
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::train, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "../eval/nnue_arch.h"
#include "../game/random_pos.h"
#include "../util/kvconfig.h"
#include "../util/version.h"

namespace dolus::train {


enum class TrainMode { FAST, DEEP };
enum class LossKind { MSE, HUBER, SIGMOID };
enum class LrSchedule { STEP, COSINE, WARM_COSINE };

inline const char* train_mode_name(TrainMode m) { return m == TrainMode::FAST ? "fast" : "deep"; }
inline const char* loss_name(LossKind l) { return l == LossKind::MSE ? "mse" : l == LossKind::HUBER ? "huber" : "sigmoid"; }

// 학습 설정 전체. config.cfg (kvconfig) 로 저장·복원한다.
// "결과에 영향 없는" 키(workers, train_threads, 체크포인트 주기, max_gens)는 hash() 에서 뺀다.
struct TrainConfig {
    TrainMode mode = TrainMode::FAST;
    uint64_t seed = 1;          // 마스터 시드 (초기 가중치·게임 시드·셔플 모두 여기서 파생)
    std::string from;           // 시작 망 (비면 무작위 초기화)

    // ---- 공통
    int workers = 1;            // 자기대국 동시 게임 수 (결과에 영향 없음)
    int train_threads = 1;      // 학습 쓰레드 수 (결과에 영향 없음: 기울기 샤드 고정)
    int games_per_gen = 500;
    int epochs = 2;             // 새 FAST 실행은 1 (TrainRun::create, SPRT H1), DEEP 은 2
    int window_gens = 4;
    int batch = 512;
    double lr = 4e-4;           // 최고 학습률 (1e-3 → 4e-4: 로컬 FAST 에서 5e-4 를 넘는 구간의 망은 best 보다 −50 ~ −250 Elo)
    double wd = 1e-5;
    double beta1 = 0.9, beta2 = 0.999;
    double lr_decay = 0.5;      // step: 세대 단위 스텝 감쇠 lr · lr_decay^floor(gen / lr_decay_gens)
    int lr_decay_gens = 20;
    LrSchedule lr_schedule = LrSchedule::WARM_COSINE;  // 기본: warmup + cosine 주기 반복 (step 은 GitHub 처럼 세대가 빠르면 1시간 만에 lr≈0)
    double lr_min = 5e-5;       // cosine·warmcos: 바닥 학습률
    int lr_cosine_gens = 200;   // cosine: 이 세대에 lr_min 에 닿고 이후 유지
    int lr_warmup_gens = 120;   // warmcos: 주기마다 lr_min → 최고값으로 반코사인으로 천천히 올리는 세대 수
    int lr_cycle_gens = 600;    // warmcos: 주기 길이 (warmup 포함). 주기가 끝나면 다시 lr_min 근처에서 warmup 부터
    double lr_cycle_decay = 0.7;  // warmcos: 주기마다 최고 학습률에 곱한다 (lr, lr·0.7, lr·0.49 … 하한 lr_min).
                                  // 측정: warmup 5세대·주기 200 은 재시작이 급격해 게이트가 −25 ~ −100 Elo 로 졌다
    int hidden = 256;           // 망 타입: 은닉 크기 128 | 256 (기본 256: 15시간 학습 비교에서 H128 대비 +55 ± 14 Elo). 학습 시작 때 정하고 이후 바꿀 수 없다
    int max_plies = 300;
    LossKind loss = LossKind::MSE;
    bool mirror_aug = false;    // 좌우 반전 (캐슬링 없는 샘플만, 확률 0.5)
    int val_every = 20;         // N번째 게임마다 1판을 검증 세트로 (게임 단위, 학습 제외)
    int ckpt_every_games = 50;
    int ckpt_every_batches = 2000;
    int max_gens = 0;           // 0 = 무한 (stop 까지)
    int selfplay_hash_mb = 2;

    // ---- 시작 포지션 (§6.2)
    game::RandomPosConfig pos;

    // ---- 모드 A (FAST)
    bool fast_qsearch = true;
    int fast_random_margin = 30;
    int fast_random_candidates = 4;
    int fast_max_nodes = 20000;  // 깊이 1 탐색의 노드 상한 (무작위 포지션의 QS 폭주 방지, 결정적)
    double fast_epsilon = 0.05;
    double fast_gamma = 0.99;
    double w_res = 1.0, w_hce = 1.0, w_imp = 0.5;
    double w_trap = 0.0;  // 함정 수 추세 항 (targets.h trap_trend). 0 = 끔 (기력 검증 전까지 기본 끔)
    int fast_patience = 10;        // 게이트 연속 불합격이 이만큼이면 FAST 를 끝내고 같은 실행에서 DEEP 으로 (0 = 끔)
    int fast_min_gens = 600;       // FAST 최소 학습 세대 (학습률 주기 한 번): 이 전에는 연속 불합격이어도 전환하지 않는다.
                                   // FAST 는 처음부터 탐색으로 배우면 느리니 기본기만 알려주는 단계라 길게 끌지 않는다
    bool fast_quiet_only = true;   // 학습·검증에 조용한 샘플만 (SF_NOISY 없는 것). 데이터는 모두 기록된다.
                                   // SPRT H1 (2 시드) 로 기본 켬
    int quiet_margin = 60;         // 기록 시: |정적 재료 − 재료 QS| > margin 이면 시끄러운 샘플

    // ---- 모드 B (DEEP, §6.4)
    int deep_depth = 6;
    int deep_nodes = 8000;
    int deep_random_margin = 15;
    int deep_random_until_ply = 16;
    double deep_gamma = 0.995;
    double lambda = 0.3;
    double h0 = 0.0, h_min = 0.0;
    int anneal_gens = 0;
    bool record_hce = false;
    bool filter_check = true, filter_capture = true, adjudicate = true;
    int gate_every = 10, gate_max_games = 800;  // 두 모드 공통. 게이트 탐색 제한은 자기대국과 같다
                                                // (2세대마다면 DEEP 시간의 약 70% 가 게이트였다)
    double gate_elo0 = 0, gate_elo1 = 15;      // (0, 10)·최대 400판은 +50 Elo 미만 향상을 거의 판정하지 못했다

    // 실행 중 값 (config.cfg 에 저장하지 않음): 현재 모드가 시작된 세대. FAST→DEEP 전환 뒤
    // 학습률 스케줄과 HCE 비중 감쇠(anneal)는 이 세대부터 다시 센다 (TrainRun 이 체크포인트에서 채움)
    int stage_start = 0;

    void to_kv(util::KvConfig& kv) const {
        kv.set("mode", train_mode_name(mode));
        kv.set("seed", std::to_string(seed));
        kv.set("from", from.empty() ? std::string("-") : from);
        kv.set("workers", workers);
        kv.set("train_threads", train_threads);
        kv.set("games_per_gen", games_per_gen);
        kv.set("epochs", epochs);
        kv.set("window_gens", window_gens);
        kv.set("batch", batch);
        kv.set("lr", lr);
        kv.set("wd", wd);
        kv.set("beta1", beta1);
        kv.set("beta2", beta2);
        kv.set("lr_decay", lr_decay);
        kv.set("lr_decay_gens", lr_decay_gens);
        kv.set("lr_schedule", lr_schedule == LrSchedule::COSINE ? "cosine" : lr_schedule == LrSchedule::WARM_COSINE ? "warmcos" : "step");
        kv.set("lr_min", lr_min);
        kv.set("lr_cosine_gens", lr_cosine_gens);
        kv.set("lr_warmup_gens", lr_warmup_gens);
        kv.set("lr_cycle_gens", lr_cycle_gens);
        kv.set("lr_cycle_decay", lr_cycle_decay);
        kv.set("hidden", hidden);
        kv.set("max_plies", max_plies);
        kv.set("loss", loss_name(loss));
        kv.set("mirror_aug", mirror_aug);
        kv.set("val_every", val_every);
        kv.set("ckpt_every_games", ckpt_every_games);
        kv.set("ckpt_every_batches", ckpt_every_batches);
        kv.set("max_gens", max_gens);
        kv.set("selfplay_hash_mb", selfplay_hash_mb);
        kv.set("material_profile", game::material_profile_name(pos.profile));
        kv.set("max_material_diff", pos.max_material_diff);
        kv.set("castling_prob", pos.castling_prob);
        kv.set("strict_double_check", pos.strict_double_check);
        kv.set("start_mix", pos.start_mix);
        kv.set("promo_prob", pos.promo_prob);
        kv.set("fast_qsearch", fast_qsearch);
        kv.set("fast_random_margin", fast_random_margin);
        kv.set("fast_random_candidates", fast_random_candidates);
        kv.set("fast_max_nodes", fast_max_nodes);
        kv.set("fast_epsilon", fast_epsilon);
        kv.set("fast_gamma", fast_gamma);
        kv.set("w_res", w_res);
        kv.set("w_hce", w_hce);
        kv.set("w_imp", w_imp);
        kv.set("w_trap", w_trap);
        kv.set("fast_patience", fast_patience);
        kv.set("fast_min_gens", fast_min_gens);
        kv.set("fast_quiet_only", fast_quiet_only);
        kv.set("quiet_margin", quiet_margin);
        kv.set("deep_depth", deep_depth);
        kv.set("deep_nodes", deep_nodes);
        kv.set("deep_random_margin", deep_random_margin);
        kv.set("deep_random_until_ply", deep_random_until_ply);
        kv.set("deep_gamma", deep_gamma);
        kv.set("lambda", lambda);
        kv.set("h0", h0);
        kv.set("h_min", h_min);
        kv.set("anneal_gens", anneal_gens);
        kv.set("record_hce", record_hce);
        kv.set("filter_check", filter_check);
        kv.set("filter_capture", filter_capture);
        kv.set("adjudicate", adjudicate);
        kv.set("gate_every", gate_every);
        kv.set("gate_max_games", gate_max_games);
        kv.set("gate_elo0", gate_elo0);
        kv.set("gate_elo1", gate_elo1);
    }

    // 키 하나 설정. 반환 false = 알 수 없는 키 또는 잘못된 값
    bool set(const std::string& k, const std::string& v, std::string* err = nullptr) {
        try {
            auto b = [&]() { return v == "1" || v == "true" || v == "on" || v == "yes"; };
            if (k == "mode") {
                if (v == "fast") mode = TrainMode::FAST;
                else if (v == "deep") mode = TrainMode::DEEP;
                else throw 0;
            } else if (k == "seed") seed = std::stoull(v);
            else if (k == "from") from = v == "-" ? "" : v;
            else if (k == "workers") workers = std::max(1, std::stoi(v));
            else if (k == "train_threads") train_threads = std::max(1, std::stoi(v));
            else if (k == "games_per_gen") games_per_gen = std::max(1, std::stoi(v));
            else if (k == "epochs") epochs = std::max(1, std::stoi(v));
            else if (k == "window_gens") window_gens = std::max(1, std::stoi(v));
            else if (k == "batch") batch = std::max(1, std::stoi(v));
            else if (k == "lr") lr = std::stod(v);
            else if (k == "wd") wd = std::stod(v);
            else if (k == "beta1") beta1 = std::stod(v);
            else if (k == "beta2") beta2 = std::stod(v);
            else if (k == "lr_decay") lr_decay = std::stod(v);
            else if (k == "lr_decay_gens") lr_decay_gens = std::max(1, std::stoi(v));
            else if (k == "max_plies") max_plies = std::max(10, std::stoi(v));
            else if (k == "loss") {
                if (v == "mse") loss = LossKind::MSE;
                else if (v == "huber") loss = LossKind::HUBER;
                else if (v == "sigmoid") loss = LossKind::SIGMOID;
                else throw 0;
            } else if (k == "mirror_aug") mirror_aug = b();
            else if (k == "val_every") val_every = std::max(2, std::stoi(v));
            else if (k == "ckpt_every_games") ckpt_every_games = std::max(1, std::stoi(v));
            else if (k == "ckpt_every_batches") ckpt_every_batches = std::max(1, std::stoi(v));
            else if (k == "max_gens") max_gens = std::max(0, std::stoi(v));
            else if (k == "selfplay_hash_mb") selfplay_hash_mb = std::max(1, std::stoi(v));
            else if (k == "material_profile") {
                if (!game::parse_material_profile(v, pos.profile)) throw 0;
            } else if (k == "max_material_diff") pos.max_material_diff = std::max(0, std::stoi(v));
            else if (k == "castling_prob") pos.castling_prob = std::stod(v);
            else if (k == "strict_double_check") pos.strict_double_check = b();
            else if (k == "start_mix") pos.start_mix = std::stod(v);
            else if (k == "promo_prob") pos.promo_prob = std::stod(v);
            else if (k == "fast_qsearch") fast_qsearch = b();
            else if (k == "fast_random_margin") fast_random_margin = std::max(0, std::stoi(v));
            else if (k == "fast_random_candidates") fast_random_candidates = std::max(2, std::stoi(v));
            else if (k == "fast_max_nodes") fast_max_nodes = std::max(100, std::stoi(v));
            else if (k == "fast_epsilon") fast_epsilon = std::stod(v);
            else if (k == "fast_gamma") fast_gamma = std::stod(v);
            else if (k == "w_res") w_res = std::stod(v);
            else if (k == "w_hce") w_hce = std::stod(v);
            else if (k == "w_imp") w_imp = std::stod(v);
            else if (k == "w_trap") w_trap = std::stod(v);
            else if (k == "fast_patience") fast_patience = std::max(0, std::stoi(v));
            else if (k == "fast_min_gens") fast_min_gens = std::max(0, std::stoi(v));
            else if (k == "fast_quiet_only") fast_quiet_only = b();
            else if (k == "quiet_margin") quiet_margin = std::max(0, std::stoi(v));
            else if (k == "lr_schedule") {
                if (v == "step") lr_schedule = LrSchedule::STEP;
                else if (v == "cosine") lr_schedule = LrSchedule::COSINE;
                else if (v == "warmcos") lr_schedule = LrSchedule::WARM_COSINE;
                else throw std::invalid_argument("lr_schedule");
            }
            else if (k == "lr_min") lr_min = std::max(0.0, std::stod(v));
            else if (k == "lr_cosine_gens") lr_cosine_gens = std::max(1, std::stoi(v));
            else if (k == "lr_warmup_gens") lr_warmup_gens = std::max(0, std::stoi(v));
            else if (k == "lr_cycle_gens") lr_cycle_gens = std::max(2, std::stoi(v));
            else if (k == "lr_cycle_decay") lr_cycle_decay = std::clamp(std::stod(v), 0.0, 1.0);
            else if (k == "hidden") {
                const int n = std::stoi(v);
                if (!eval::valid_hidden(n)) throw std::invalid_argument("hidden");
                hidden = n;
            }
            else if (k == "deep_depth") deep_depth = std::max(1, std::stoi(v));
            else if (k == "deep_nodes") deep_nodes = std::max(1, std::stoi(v));
            else if (k == "deep_random_margin") deep_random_margin = std::max(0, std::stoi(v));
            else if (k == "deep_random_until_ply") deep_random_until_ply = std::max(0, std::stoi(v));
            else if (k == "deep_gamma") deep_gamma = std::stod(v);
            else if (k == "lambda") lambda = std::stod(v);
            else if (k == "h0") h0 = std::stod(v);
            else if (k == "h_min") h_min = std::stod(v);
            else if (k == "anneal_gens") anneal_gens = std::max(0, std::stoi(v));
            else if (k == "record_hce") record_hce = b();
            else if (k == "filter_check") filter_check = b();
            else if (k == "filter_capture") filter_capture = b();
            else if (k == "adjudicate") adjudicate = b();
            else if (k == "gate_every") gate_every = std::max(1, std::stoi(v));
            else if (k == "gate_max_games") gate_max_games = std::max(2, std::stoi(v));
            else if (k == "gate_elo0") gate_elo0 = std::stod(v);
            else if (k == "gate_elo1") gate_elo1 = std::stod(v);
            else {
                if (err) *err = "알 수 없는 키";
                return false;
            }
        } catch (...) {
            if (err) *err = "잘못된 값";
            return false;
        }
        return true;
    }

    bool load(const std::string& path, std::string* err = nullptr) {
        util::KvConfig kv;
        if (!kv.load(path)) {
            if (err) *err = "설정 파일을 읽을 수 없음: " + path;
            return false;
        }
        for (const auto& [k, v] : kv.items())
            if (!set(k, v, err)) {
                if (err) *err = k + ": " + *err;
                return false;
            }
        return true;
    }
    bool save(const std::string& path) const {
        util::KvConfig kv;
        to_kv(kv);
        return kv.save(path, std::string(util::ENGINE_NAME) + " 학습 설정 (train config <name> <키> <값> 으로 수정)");
    }

    // 결과에 영향을 주는 설정의 해시 (체크포인트에 기록, 재개 시 바뀌었는지 알림)
    uint32_t hash() const {
        util::KvConfig kv;
        to_kv(kv);
        static const char* ignore[] = {"workers", "train_threads", "ckpt_every_games", "ckpt_every_batches", "max_gens"};
        uint32_t h = 2166136261u;
        for (const auto& [k, v] : kv.items()) {
            bool skip = false;
            for (const char* ig : ignore) skip |= k == ig;
            if (skip) continue;
            for (char c : k + "=" + v + ";") h = (h ^ uint32_t(uint8_t(c))) * 16777619u;
        }
        return h;
    }

    double lr_at_gen(int gen) const {
        gen = std::max(0, gen - stage_start);
        if (lr_schedule == LrSchedule::WARM_COSINE) {
            const double lo = std::min(lr_min, lr);
            const int cyc = std::max(2, lr_cycle_gens);
            const int w = std::min(lr_warmup_gens, cyc - 1);
            const int x = gen % cyc;
            const double hi = std::max(lo, lr * std::pow(lr_cycle_decay, double(gen / cyc)));  // 이번 주기의 최고값
            if (x < w)  // warmup: 반코사인 (lr_min 근처에서 천천히 출발 → 마지막 warmup 세대에 hi, 내려가는 cosine 과 꺾임 없이 이어짐)
                return lo + (hi - lo) * 0.5 * (1.0 - std::cos(3.14159265358979323846 * double(x + 1) / double(w)));
            const double t = double(x - w) / double(cyc - w);              // 0 → 1 (주기 끝 직전에 lr_min 근처)
            return lo + (hi - lo) * 0.5 * (1.0 + std::cos(3.14159265358979323846 * t));
        }
        if (lr_schedule == LrSchedule::COSINE) {
            const double x = double(std::min(gen, lr_cosine_gens)) / lr_cosine_gens;
            const double lo = std::min(lr_min, lr);
            return lo + (lr - lo) * 0.5 * (1.0 + std::cos(3.14159265358979323846 * x));
        }
        return lr * std::pow(lr_decay, double(gen / lr_decay_gens));
    }
};

}  // namespace dolus::train
