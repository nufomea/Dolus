// ======================================================================
// Dolus 3.0 — src/util/kvconfig.h
// ======================================================================
// 책임: `key = value` 텍스트 설정 파일 파싱/저장 (주석 #).
//
// 포함할 내용:
//   - class KvConfig { load(path), save(path), get<T>(key, default), set(key, value), keys() }
//
// 사용처: eval/hce_weights.h, train/train_config.h, cli/settings.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::util, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <fstream>
#include <map>
#include <sstream>
#include <string>

namespace dolus::util {

// `key = value` 형식 텍스트 설정. '#' 이후는 주석. 키 순서는 사전순으로 저장된다.
class KvConfig {
public:
    bool load(const std::string& path) {
        std::ifstream in(path);
        if (!in) return false;
        std::string line;
        while (std::getline(in, line)) {
            const size_t hash = line.find('#');
            if (hash != std::string::npos) line.erase(hash);
            const size_t eq = line.find('=');
            if (eq == std::string::npos) continue;
            const std::string k = trim(line.substr(0, eq)), v = trim(line.substr(eq + 1));
            if (!k.empty()) items_[k] = v;
        }
        return true;
    }

    bool save(const std::string& path, const std::string& header = "") const {
        std::ofstream out(path);
        if (!out) return false;
        if (!header.empty()) out << "# " << header << "\n";
        for (const auto& [k, v] : items_) out << k << " = " << v << "\n";
        return bool(out);
    }

    bool has(const std::string& k) const { return items_.count(k) != 0; }
    std::string get(const std::string& k, const std::string& def = "") const {
        auto it = items_.find(k);
        return it == items_.end() ? def : it->second;
    }
    long long get_int(const std::string& k, long long def) const {
        try { return has(k) ? std::stoll(get(k)) : def; } catch (...) { return def; }
    }
    double get_double(const std::string& k, double def) const {
        try { return has(k) ? std::stod(get(k)) : def; } catch (...) { return def; }
    }
    bool get_bool(const std::string& k, bool def) const {
        if (!has(k)) return def;
        const std::string v = get(k);
        return v == "1" || v == "true" || v == "on" || v == "yes";
    }

    void set(const std::string& k, const std::string& v) { items_[k] = v; }
    void set(const std::string& k, const char* v) { items_[k] = v; }
    void set(const std::string& k, long long v) { items_[k] = std::to_string(v); }
    void set(const std::string& k, int v) { items_[k] = std::to_string(v); }
    void set(const std::string& k, double v) {
        std::ostringstream ss;
        ss << v;
        items_[k] = ss.str();
    }
    void set(const std::string& k, bool v) { items_[k] = v ? "true" : "false"; }

    const std::map<std::string, std::string>& items() const { return items_; }

private:
    static std::string trim(const std::string& s) {
        const size_t b = s.find_first_not_of(" \t\r\n");
        if (b == std::string::npos) return "";
        const size_t e = s.find_last_not_of(" \t\r\n");
        return s.substr(b, e - b + 1);
    }
    std::map<std::string, std::string> items_;
};

}  // namespace dolus::util
