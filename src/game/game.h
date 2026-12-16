// ======================================================================
// Dolus 3 — src/game/game.h
// ======================================================================
// 책임: 대국 기록과 종료 판정, 무르기/다시 두기.
//
// 포함할 내용:
//   - enum class Termination { NONE, CHECKMATE, STALEMATE, FIFTY_MOVES, INSUFFICIENT, THREEFOLD, RESIGN, ADJUDICATION, MAX_PLIES }
//   - enum class GameResult { WHITE_WIN, BLACK_WIN, DRAW, ONGOING }
//   - class Game { start(fen); bool play(Move); undo(n); redo(n); const Position& pos(); std::vector<Key> key_history(); Termination check_end(); resign(Color); std::string pgn(tags); std::string movetext(width) }
//   - StateInfo는 std::deque로 보관 (포인터 안정성)
//
// 사용처: game/match.h, train/selfplay.h, cli/play_session.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::game, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <deque>
#include <map>
#include <string>
#include <vector>

#include "../util/version.h"
#include "../core/movegen.h"
#include "notation.h"

namespace dolus::game {

using namespace core;

enum class Termination { NONE, CHECKMATE, STALEMATE, FIFTY_MOVES, INSUFFICIENT, THREEFOLD, RESIGN, TIMEOUT, ADJUDICATION, MAX_PLIES };
enum class GameResult { ONGOING, WHITE_WIN, BLACK_WIN, DRAW };

inline const char* termination_name(Termination t) {
    switch (t) {
    case Termination::NONE: return "진행 중";
    case Termination::CHECKMATE: return "체크메이트";
    case Termination::STALEMATE: return "스테일메이트";
    case Termination::FIFTY_MOVES: return "50수 규칙";
    case Termination::INSUFFICIENT: return "기물 불충분";
    case Termination::THREEFOLD: return "3회 동형";
    case Termination::RESIGN: return "기권";
    case Termination::TIMEOUT: return "시간 초과";
    case Termination::ADJUDICATION: return "판정";
    case Termination::MAX_PLIES: return "최대 수 도달";
    }
    return "";
}

class Game {
public:
    Game() { start(StartFEN); }
    Game(const Game&) = delete;
    Game& operator=(const Game&) = delete;

    bool start(const std::string& fen, std::string* error = nullptr) {
        std::deque<StateInfo> tmp(1);
        Position test;
        if (!test.set(fen, tmp[0], error)) return false;
        startFen_ = test.fen();
        moves_.clear();
        san_.clear();
        redo_.clear();
        rebuild(0);
        return true;
    }

    const std::string& start_fen() const { return startFen_; }
    Position& pos() { return pos_; }
    const Position& pos() const { return pos_; }
    const std::vector<Move>& moves() const { return moves_; }
    const std::vector<std::string>& san_moves() const { return san_; }
    size_t ply_count() const { return moves_.size(); }
    Move last_move() const { return moves_.empty() ? MOVE_NONE : moves_.back(); }

    // 합법수만 받는다. 게임이 끝났으면 false
    bool play(Move m) {
        if (over() || m == MOVE_NONE || !pos_.is_pseudo_legal(m) || !pos_.is_legal(m)) return false;
        san_.push_back(to_san(pos_, m));
        states_.emplace_back();
        pos_.do_move(m, states_.back());
        moves_.push_back(m);
        redo_.clear();
        update_end();
        return true;
    }

    // n 수를 무른다. 실제로 무른 수를 반환
    int undo(int n) {
        int done = 0;
        while (done < n && !moves_.empty()) {
            redo_.push_back(moves_.back());
            moves_.pop_back();
            san_.pop_back();
            ++done;
        }
        if (done) rebuild(moves_.size());
        return done;
    }

    int redo(int n) {
        int done = 0;
        std::vector<Move> keep;
        while (done < n && !redo_.empty()) {
            const Move m = redo_.back();
            redo_.pop_back();
            keep = redo_;
            if (!play(m)) break;
            redo_ = keep;  // play() 가 redo 스택을 비우므로 복구
            ++done;
        }
        return done;
    }
    size_t redo_available() const { return redo_.size(); }

    void resign(Color loser) { finish(Termination::RESIGN, loser == WHITE ? GameResult::BLACK_WIN : GameResult::WHITE_WIN); }
    void timeout(Color loser) { finish(Termination::TIMEOUT, loser == WHITE ? GameResult::BLACK_WIN : GameResult::WHITE_WIN); }
    void adjudicate(GameResult r, Termination t = Termination::ADJUDICATION) { finish(t, r); }

    bool over() const { return result_ != GameResult::ONGOING; }
    Termination termination() const { return term_; }
    GameResult result() const { return result_; }

    std::string result_string() const {
        switch (result_) {
        case GameResult::WHITE_WIN: return "1-0";
        case GameResult::BLACK_WIN: return "0-1";
        case GameResult::DRAW: return "1/2-1/2";
        default: return "*";
        }
    }

    // 시작 포지션부터 현재까지 Zobrist 키 (search 에 반복 정보를 넘길 때 사용)
    std::vector<Key> key_history() const {
        std::vector<Key> keys;
        for (const StateInfo& st : states_) keys.push_back(st.key);
        return keys;
    }

    std::string pgn(std::map<std::string, std::string> tags = {}) const {
        if (!tags.count("Event")) tags["Event"] = std::string(util::ENGINE_NAME) + " game";
        if (!tags.count("Site")) tags["Site"] = "?";
        if (!tags.count("Date")) tags["Date"] = "????.??.??";
        if (!tags.count("Round")) tags["Round"] = "-";
        if (!tags.count("White")) tags["White"] = "?";
        if (!tags.count("Black")) tags["Black"] = "?";
        tags["Result"] = result_string();
        static const std::string normalizedStart = [] {
            Position p0;
            StateInfo s0;
            p0.set(StartFEN, s0);
            return p0.fen();
        }();
        if (startFen_ != normalizedStart) {
            tags["SetUp"] = "1";
            tags["FEN"] = startFen_;
        }
        if (term_ != Termination::NONE) tags["Termination"] = termination_name(term_);

        std::string out;
        static const char* order[] = {"Event", "Site", "Date", "Round", "White", "Black", "Result"};
        for (const char* k : order) out += std::string("[") + k + " \"" + tags[k] + "\"]\n";
        for (const auto& [k, v] : tags) {
            bool seven = false;
            for (const char* o : order) seven |= k == o;
            if (!seven) out += "[" + k + " \"" + v + "\"]\n";
        }
        out += "\n";

        return out + movetext();
    }

    // 번호 붙은 SAN 수순 + 결과 (width 자 줄바꿈). 흑부터 시작하면 "1... e5" 처럼 표기
    std::string movetext(size_t width = 80) const {
        Position p;
        StateInfo si;
        p.set(startFen_, si);
        const bool blackFirst = p.side_to_move() == BLACK;
        int moveNo = 1 + p.game_ply() / 2;
        std::string line, text;
        auto add = [&](const std::string& tok) {
            if (!line.empty() && line.size() + tok.size() + 1 > width) {
                text += line + "\n";
                line.clear();
            }
            line += (line.empty() ? "" : " ") + tok;
        };
        for (size_t i = 0; i < san_.size(); ++i) {
            const bool whiteMove = blackFirst ? (i % 2 == 1) : (i % 2 == 0);
            if (whiteMove) add(std::to_string(moveNo) + ".");
            else if (i == 0) add(std::to_string(moveNo) + "...");
            add(san_[i]);
            if (!whiteMove) ++moveNo;
        }
        add(result_string());
        text += line + "\n";
        return text;
    }


private:
    void rebuild(size_t count) {
        states_.clear();
        states_.emplace_back();
        pos_.set(startFen_, states_.back());
        for (size_t i = 0; i < count; ++i) {
            states_.emplace_back();
            pos_.do_move(moves_[i], states_.back());
        }
        result_ = GameResult::ONGOING;
        term_ = Termination::NONE;
        update_end();
    }

    void update_end() {
        if (!has_legal_move(pos_)) {
            if (pos_.checkers())
                finish(Termination::CHECKMATE, pos_.side_to_move() == WHITE ? GameResult::BLACK_WIN : GameResult::WHITE_WIN);
            else
                finish(Termination::STALEMATE, GameResult::DRAW);
        } else if (pos_.rule50_reached())
            finish(Termination::FIFTY_MOVES, GameResult::DRAW);
        else if (pos_.has_insufficient_material())
            finish(Termination::INSUFFICIENT, GameResult::DRAW);
        else if (pos_.is_threefold())
            finish(Termination::THREEFOLD, GameResult::DRAW);
    }

    void finish(Termination t, GameResult r) {
        term_ = t;
        result_ = r;
    }

    std::string startFen_;
    Position pos_;
    std::deque<StateInfo> states_;  // deque: push_back 해도 기존 원소 주소가 바뀌지 않는다
    std::vector<Move> moves_, redo_;
    std::vector<std::string> san_;
    Termination term_ = Termination::NONE;
    GameResult result_ = GameResult::ONGOING;
};

}  // namespace dolus::game
