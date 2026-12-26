// ======================================================================
// Dolus 3 — src/game/pgn.h
// ======================================================================
// 책임: PGN 읽기 (기보 평가용). 한 파일에 여러 판이 있어도 된다.
//
// 포함할 내용:
//   - struct PgnGame { std::vector<std::pair<std::string,std::string>> tags; std::string start_fen; std::vector<Move> moves; std::vector<std::string> san; std::string result; std::string error; }
//   - std::vector<PgnGame> parse_pgn(const std::string& text)
//   - std::string pgn_tag(const PgnGame&, key)
//
// 해석 규칙: 주석 {…}·;줄 주석·변화 (…)·NAG($n)·수 번호(12. 12...)·주석 기호(!?+#)는 건너뛴다.
//   [SetUp "1"][FEN "…"] 이 있으면 그 국면에서 시작. 불법 수를 만나면 error 에 적고 그 앞까지만 남긴다.
//
// 사용처: game/review.h, cli/review_cli.h, test/unit_tests.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::game, 상대 경로 include.
// ======================================================================
#pragma once

#include <cctype>
#include <deque>
#include <string>
#include <utility>
#include <vector>

#include "../core/movegen.h"
#include "notation.h"

namespace dolus::game {

using namespace core;

struct PgnGame {
    std::vector<std::pair<std::string, std::string>> tags;  // 파일에 적힌 순서
    std::string start_fen;                                  // 시작 국면 (정규화된 FEN)
    std::vector<Move> moves;
    std::vector<std::string> san;                           // Dolus 가 다시 만든 SAN
    std::string result = "*";
    std::string error;                                      // 비어 있으면 정상
};

inline std::string pgn_tag(const PgnGame& g, const std::string& key) {
    for (const auto& [k, v] : g.tags)
        if (k == key) return v;
    return "";
}

namespace pgn_detail {

inline bool is_result(const std::string& t) { return t == "1-0" || t == "0-1" || t == "1/2-1/2" || t == "*"; }

// 수 번호 "12." "12..." 를 떼어낸다 ("12.e4" 처럼 붙어 있어도 된다)
inline std::string strip_move_number(const std::string& t) {
    size_t i = 0;
    while (i < t.size() && std::isdigit(static_cast<unsigned char>(t[i]))) ++i;
    if (i == 0 || i >= t.size() || t[i] != '.') return t;
    while (i < t.size() && t[i] == '.') ++i;
    return t.substr(i);
}

// 수 텍스트(태그 뒤)를 토큰으로: 주석·변화·NAG 는 버린다
inline std::vector<std::string> movetext_tokens(const std::string& s) {
    std::vector<std::string> out;
    std::string cur;
    int paren = 0;
    auto flush = [&] {
        if (!cur.empty()) out.push_back(cur);
        cur.clear();
    };
    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (c == '{') {  // 중괄호 주석 (중첩 없음)
            flush();
            const size_t e = s.find('}', i);
            if (e == std::string::npos) break;
            i = e;
        } else if (c == ';') {  // 줄 끝까지 주석
            flush();
            const size_t e = s.find('\n', i);
            if (e == std::string::npos) break;
            i = e;
        } else if (c == '(') {
            flush();
            ++paren;
        } else if (c == ')') {
            flush();
            if (paren > 0) --paren;
        } else if (paren > 0) {
            continue;
        } else if (std::isspace(static_cast<unsigned char>(c))) {
            flush();
        } else {
            cur += c;
        }
    }
    flush();
    return out;
}

}  // namespace pgn_detail

// 한 판의 수 텍스트를 해석해 g 에 채운다
inline void pgn_play(PgnGame& g, const std::string& movetext) {
    std::string fen = StartFEN;
    const std::string setup = pgn_tag(g, "SetUp"), tagFen = pgn_tag(g, "FEN");
    if (!tagFen.empty() && setup != "0") fen = tagFen;
    std::deque<StateInfo> st(1);
    Position pos;
    std::string err;
    if (!pos.set(fen, st.back(), &err)) {
        g.error = "FEN 오류: " + err;
        return;
    }
    g.start_fen = pos.fen();
    for (const std::string& raw : pgn_detail::movetext_tokens(movetext)) {
        if (!raw.empty() && raw[0] == '$') continue;  // NAG
        if (pgn_detail::is_result(raw)) {
            g.result = raw;
            continue;
        }
        const std::string tok = pgn_detail::strip_move_number(raw);
        if (tok.empty() || tok.find_first_not_of(".") == std::string::npos) continue;
        if (tok.find_first_not_of("!?") == std::string::npos) continue;  // 떨어져 있는 주석 기호
        const Move m = from_san(pos, tok);
        if (m == MOVE_NONE) {
            g.error = std::to_string(1 + pos.game_ply() / 2) + (pos.side_to_move() == WHITE ? "." : "...") + " "
                    + tok + ": 해석할 수 없는 수";
            return;
        }
        g.san.push_back(to_san(pos, m));
        g.moves.push_back(m);
        st.emplace_back();
        pos.do_move(m, st.back());
    }
}

// 여러 판이 든 PGN 텍스트 → 판 목록. 태그 줄([…])이 다시 나오면 새 판으로 본다.
inline std::vector<PgnGame> parse_pgn(const std::string& text) {
    std::vector<PgnGame> games;
    PgnGame cur;
    std::string movetext;
    bool inMoves = false, any = false;
    auto braces_open = [&] {  // 수 텍스트에 아직 닫히지 않은 { 주석이 있는가
        int open = 0;
        for (char c : movetext) open += c == '{' ? 1 : c == '}' ? -1 : 0;
        return open > 0;
    };
    auto finish = [&] {
        if (!any) return;
        pgn_play(cur, movetext);
        games.push_back(std::move(cur));
        cur = PgnGame{};
        movetext.clear();
        inMoves = false;
        any = false;
    };
    size_t pos = 0;
    while (pos <= text.size()) {
        size_t e = text.find('\n', pos);
        if (e == std::string::npos) e = text.size();
        std::string line = text.substr(pos, e - pos);
        pos = e + 1;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        size_t b = line.find_first_not_of(" \t");
        if (b != std::string::npos && line[b] == '[' && line.find(']') != std::string::npos && !braces_open()) {
            if (inMoves) finish();
            // [Key "Value"]
            const size_t q1 = line.find('"', b), q2 = line.rfind('"');
            std::string key = line.substr(b + 1, (q1 == std::string::npos ? line.find(']') : q1) - b - 1);
            while (!key.empty() && key.back() == ' ') key.pop_back();
            std::string val;
            if (q1 != std::string::npos && q2 > q1) {
                for (size_t i = q1 + 1; i < q2; ++i) {
                    if (line[i] == '\\' && i + 1 < q2) ++i;
                    val += line[i];
                }
            }
            cur.tags.emplace_back(key, val);
            any = true;
            continue;
        }
        if (b == std::string::npos) continue;
        movetext += line + "\n";
        inMoves = true;
        any = true;
        // 결과 토큰이 나오면 그 판은 끝 (태그 없이 이어진 여러 판 대비)
        bool ended = false;
        for (const std::string& t : pgn_detail::movetext_tokens(line))
            if (pgn_detail::is_result(t)) ended = true;
        if (ended && !braces_open()) finish();
        if (e >= text.size()) break;
    }
    finish();
    return games;
}

}  // namespace dolus::game
