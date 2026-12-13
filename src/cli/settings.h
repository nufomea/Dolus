// ======================================================================
// Dolus 3.0 — src/cli/settings.h
// ======================================================================
// 책임: 사용자 설정 (dolus.cfg): 엔진 옵션, 기본 제한, 랜덤 선택, 표시 옵션.
//
// 포함할 내용:
//   - struct Settings { EngineOptions engine; SearchLimits limits; SelectionPolicy policy; bool live_stats; std::string base_dir; }
//   - load/save, apply_set(key, value), print()
//
// 사용처: cli/*
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::cli, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>
#include <sstream>
#include <thread>

#include "../search/limits.h"
#include "../util/kvconfig.h"

namespace dolus::cli {

// 사용자 설정 (dolus.cfg 에 저장)
struct Settings {
    search::EngineOptions engine;
    search::SearchLimits limits;   // 대국 기본 제한
    bool live_stats = true;
    int clock_min = 0, clock_inc_sec = 0;  // 0 = 시계 없음
    std::string path = "dolus.cfg";

    Settings() {
        limits.time_ms = 3000;
        // 기본 쓰레드 = 코어 수 / 2 (모바일 빅코어 추정, DESIGN §4.5)
        engine.threads = std::max(1, int(std::thread::hardware_concurrency()) / 2);
    }

    bool load() {
        util::KvConfig kv;
        if (!kv.load(path)) return false;
        eval::EvalMode m;
        if (eval::parse_eval_mode(kv.get("eval_mode", "nnue"), m)) engine.eval_mode = m;
        engine.hce_weight = kv.get_double("hce_weight", engine.hce_weight);
        engine.threads = int(kv.get_int("threads", engine.threads));
        engine.hash_mb = size_t(kv.get_int("hash_mb", (long long)engine.hash_mb));
        engine.keep_tt = kv.get_bool("keep_tt", engine.keep_tt);
        engine.net_path = kv.get("net_path", engine.net_path);
        limits.time_ms = kv.get_int("limit_time_ms", limits.time_ms);
        limits.nodes = uint64_t(kv.get_int("limit_nodes", (long long)limits.nodes));
        limits.depth = int(kv.get_int("limit_depth", limits.depth));
        clock_min = int(kv.get_int("clock_min", clock_min));
        clock_inc_sec = int(kv.get_int("clock_inc_sec", clock_inc_sec));
        live_stats = kv.get_bool("live_stats", live_stats);
        auto& sel = engine.selection;
        sel.random_margin_cp = int(kv.get_int("random_margin", sel.random_margin_cp));
        sel.random_until_ply = int(kv.get_int("random_until_ply", sel.random_until_ply));
        sel.random_max_candidates = int(kv.get_int("random_candidates", sel.random_max_candidates));
        sel.weighted = kv.get("random_mode", sel.weighted ? "weighted" : "uniform") == "weighted";
        sel.temperature = kv.get_double("random_temp", sel.temperature);
        auto& f = engine.features;
        f.rfp = kv.get_bool("prune_rfp", f.rfp);
        f.iir = kv.get_bool("prune_iir", f.iir);
        f.lmp = kv.get_bool("prune_lmp", f.lmp);
        f.futility = kv.get_bool("prune_futility", f.futility);
        f.see_prune = kv.get_bool("prune_see", f.see_prune);
        f.trap = kv.get_bool("trap_adjust", f.trap);
        engine.hce_exchange = kv.get_bool("hce_exchange", engine.hce_exchange);
        return true;
    }

    bool save() const {
        util::KvConfig kv;
        kv.set("eval_mode", eval::eval_mode_name(engine.eval_mode));
        kv.set("hce_weight", engine.hce_weight);
        kv.set("threads", engine.threads);
        kv.set("hash_mb", (long long)engine.hash_mb);
        kv.set("keep_tt", engine.keep_tt);
        kv.set("net_path", engine.net_path);
        kv.set("limit_time_ms", (long long)limits.time_ms);
        kv.set("limit_nodes", (long long)limits.nodes);
        kv.set("limit_depth", limits.depth);
        kv.set("clock_min", clock_min);
        kv.set("clock_inc_sec", clock_inc_sec);
        kv.set("live_stats", live_stats);
        const auto& sel = engine.selection;
        kv.set("random_margin", sel.random_margin_cp);
        kv.set("random_until_ply", sel.random_until_ply);
        kv.set("random_candidates", sel.random_max_candidates);
        kv.set("random_mode", std::string(sel.weighted ? "weighted" : "uniform"));
        kv.set("random_temp", sel.temperature);
        const auto& f = engine.features;
        kv.set("prune_rfp", f.rfp);
        kv.set("prune_iir", f.iir);
        kv.set("prune_lmp", f.lmp);
        kv.set("prune_futility", f.futility);
        kv.set("prune_see", f.see_prune);
        kv.set("trap_adjust", f.trap);
        kv.set("hce_exchange", engine.hce_exchange);
        return kv.save(path, "Dolus 3.0 설정");
    }

    // set <key> <value>. 성공 시 true
    bool apply_set(const std::string& key, const std::string& value, std::string* err = nullptr) {
        try {
            if (key == "eval_mode") {
                eval::EvalMode m;
                if (!eval::parse_eval_mode(value, m)) throw std::invalid_argument("nnue|hce|hybrid");
                engine.eval_mode = m;
            } else if (key == "hce_weight") {
                const double w = std::stod(value);
                if (w < 0.0 || w > 1.0) throw std::invalid_argument("0.0 ~ 1.0");
                engine.hce_weight = w;
            } else if (key == "threads") engine.threads = std::max(1, std::stoi(value));
            else if (key == "hash_mb") engine.hash_mb = size_t(std::max(1, std::stoi(value)));
            else if (key == "keep_tt") engine.keep_tt = value == "true" || value == "on" || value == "1";
            else if (key == "net_path") engine.net_path = value;
            else if (key == "limit_time_ms") limits.time_ms = std::stoll(value);
            else if (key == "limit_nodes") limits.nodes = std::stoull(value);
            else if (key == "limit_depth") limits.depth = std::stoi(value);
            else if (key == "clock_min") clock_min = std::stoi(value);
            else if (key == "clock_inc_sec") clock_inc_sec = std::stoi(value);
            else if (key == "live_stats") live_stats = value == "true" || value == "on" || value == "1";
            else if (key == "random_margin") engine.selection.random_margin_cp = std::max(0, std::stoi(value));
            else if (key == "random_until_ply") engine.selection.random_until_ply = std::max(0, std::stoi(value));
            else if (key == "random_candidates") engine.selection.random_max_candidates = std::max(2, std::stoi(value));
            else if (key == "random_mode") {
                if (value != "uniform" && value != "weighted") throw std::invalid_argument("uniform|weighted");
                engine.selection.weighted = value == "weighted";
            } else if (key == "random_temp") engine.selection.temperature = std::max(0.01, std::stod(value));
            else if (key.rfind("prune_", 0) == 0) {  // [Phase 2] 가지치기 스위치 (rfp, iir, lmp, futility, see)
                if (!engine.features.set_phase2(key.substr(6), value == "true" || value == "on" || value == "1"))
                    throw std::invalid_argument("prune_rfp|prune_iir|prune_lmp|prune_futility|prune_see");
            }
            else if (key == "trap_adjust") engine.features.trap = value == "true" || value == "on" || value == "1";
            else if (key == "hce_exchange") engine.hce_exchange = value == "true" || value == "on" || value == "1";
            else throw std::invalid_argument("알 수 없는 키");
        } catch (const std::exception& e) {
            if (err) *err = e.what();
            return false;
        }
        return true;
    }

    static const char* onoff(bool b) { return b ? "true" : "false"; }

    void print(std::ostream& out) const {
        out << "eval_mode      " << eval::eval_mode_name(engine.eval_mode) << "\n"
            << "hce_weight     " << engine.hce_weight << "   (hybrid 전용)\n"
            << "threads        " << engine.threads << "   (Lazy SMP)\n"
            << "hash_mb        " << engine.hash_mb << "\n"
            << "keep_tt        " << (engine.keep_tt ? "true" : "false") << "\n"
            << "net_path       " << engine.net_path << "\n"
            << "limit_time_ms  " << limits.time_ms << "\n"
            << "limit_nodes    " << limits.nodes << "\n"
            << "limit_depth    " << limits.depth << "\n"
            << "clock_min      " << clock_min << "\n"
            << "clock_inc_sec  " << clock_inc_sec << "\n"
            << "live_stats     " << (live_stats ? "true" : "false") << "\n"
            << "random_margin  " << engine.selection.random_margin_cp << "   (cp, 0 = 끔)\n"
            << "random_until_ply " << engine.selection.random_until_ply << " (0 = 항상)\n"
            << "random_candidates " << engine.selection.random_max_candidates << "\n"
            << "random_mode    " << (engine.selection.weighted ? "weighted" : "uniform") << "\n"
            << "random_temp    " << engine.selection.temperature << "\n"
            << "prune_rfp      " << onoff(engine.features.rfp) << "   ([Phase 2] 가지치기 스위치)\n"
            << "prune_iir      " << onoff(engine.features.iir) << "\n"
            << "prune_lmp      " << onoff(engine.features.lmp) << "\n"
            << "prune_futility " << onoff(engine.features.futility) << "\n"
            << "prune_see      " << onoff(engine.features.see_prune) << "\n"
            << "trap_adjust    " << onoff(engine.features.trap) << "   (함정 수 보정: 깊이에 따른 루트 점수 추세)\n"
            << "hce_exchange   " << onoff(engine.hce_exchange) << "   (HCE 교환 성향: 재료 차 × 교환 진행도)\n";
    }
};

// NNUE 망 파일을 공유 망으로 불러온다. 성공하면 결과를 출력하고 true.
inline bool load_net_file(const std::string& path, std::ostream& out) {
    std::string err;
    if (!eval::load_shared_network(path, &err)) {
        out << "망 불러오기 실패: " << err << "\n";
        return false;
    }
    const auto net = eval::current_network();
    out << "NNUE 망: " << path << " (H=" << eval::HIDDEN << ", SCALE=" << net->scale << ", 출력 연산 "
        << (net->dotFits32 ? util::SIMD_NAME : "int64") << ")\n";
    return true;
}

// 설정의 net_path 가 지금 불러온 망과 다르면 불러온다. 파일이 없으면 조용히 넘어간다(quiet 일 때).
inline void sync_net_with_settings(const Settings& s, std::ostream& out, bool quiet) {
    const std::string& p = s.engine.net_path;
    if (p.empty() || p == eval::current_network_path()) return;
    if (!util::file_exists(p)) {
        if (!quiet) out << "망 파일 없음: " << p << "\n";
        return;
    }
    if (quiet) {
        std::ostringstream sink;
        if (!load_net_file(p, sink)) out << sink.str();
    } else load_net_file(p, out);
}

}  // namespace dolus::cli
