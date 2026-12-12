// ======================================================================
// Dolus 3.0 — src/search/movepick.h
// ======================================================================
// 책임: 단계식 MovePicker.
//
// 포함할 내용:
//   - enum Stage { TT_MOVE, GEN_CAPTURES, GOOD_CAPTURES, KILLERS, COUNTER, GEN_QUIETS, QUIETS, BAD_CAPTURES, EVASION_TT, EVASIONS, QS_TT, QS_CAPTURES, QS_CHECKS }
//   - class MovePicker { 주탐색용 생성자(pos, ttMove, depth, history, killers, counter), QS용 생성자(pos, ttMove, depth); Move next_move(bool skipQuiets) }
//   - 부분 선택 정렬, SEE<0 캡처는 BAD_CAPTURES로 이월
//
// 사용처: search/search.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::search, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <utility>

#include "../core/movegen.h"
#include "history.h"

namespace dolus::search {

using namespace core;

// "전술 수" = CAPTURES 생성기가 내는 수: 퀸 프로모션(캡처 포함)과 프로모션이 아닌 캡처.
// 언더프로모션(캡처 포함)은 QUIETS 에서 나오므로 조용한 수로 취급한다.
inline bool is_tactical(Move m) { return is_promotion(m) ? promotion_type(m) == QUEEN : is_capture(m); }

// 단계식 수 공급기. 의사 합법수를 내고, 합법성(is_legal)은 탐색이 확인한다.
// 주탐색: TT → 좋은 캡처(SEE≥0) → 킬러1·킬러2·카운터 → 조용한 수(히스토리) → 나쁜 캡처
// 체크 중: TT → 회피 수 전체 / QS: TT → 캡처(+퀸 프로모션)
// 나쁜 캡처는 같은 배열 앞쪽으로 옮겨 두어 스택 사용을 줄인다 (모바일·헬퍼 쓰레드 스택 고려).
class MovePicker {
public:
    enum Stage {
        MAIN_TT, GEN_CAPTURES, GOOD_CAPTURES, KILLER1, KILLER2, COUNTER, GEN_QUIETS, QUIETS, BAD_CAPTURES,
        EVASION_TT, GEN_EVASIONS, EVASIONS,
        QS_TT, QS_GEN_CAPTURES, QS_CAPTURES,
        DONE
    };

    // 주탐색용. hist == nullptr 이면 히스토리 없이 (MVV-LVA·킬러만) 정렬한다.
    MovePicker(const Position& pos, Move ttm, const HistoryTables* hist, Move k1, Move k2, Move counter)
        : pos_(pos), hist_(hist), ttMove_(ttm), refut_{k1, k2, counter} {
        if (pos.checkers()) stage_ = EVASION_TT;
        else stage_ = MAIN_TT;
        if (!ttm || !pos.is_pseudo_legal(ttm)) {
            ttMove_ = MOVE_NONE;
            ++stage_;
        }
    }

    // QS용
    MovePicker(const Position& pos, Move ttm, const HistoryTables* hist)
        : pos_(pos), hist_(hist), ttMove_(ttm), refut_{MOVE_NONE, MOVE_NONE, MOVE_NONE} {
        const bool inCheck = pos.checkers();
        stage_ = inCheck ? EVASION_TT : QS_TT;
        if (!ttm || !pos.is_pseudo_legal(ttm) || (!inCheck && !is_tactical(ttm))) {
            ttMove_ = MOVE_NONE;
            ++stage_;
        }
    }

    int stage() const { return stage_; }

    // 다음 수 (없으면 MOVE_NONE). skipQuiets: 조용한 수(킬러·카운터 포함)를 건너뛴다 (Phase 2 LMP 용)
    Move next_move(bool skipQuiets = false) {
        while (true) {
            switch (stage_) {
            case MAIN_TT:
            case EVASION_TT:
            case QS_TT:
                ++stage_;
                return ttMove_;

            case GEN_CAPTURES:
            case QS_GEN_CAPTURES:
                cur_ = endBad_ = moves_;
                end_ = generate<core::CAPTURES>(pos_, moves_);
                score_captures();
                ++stage_;
                break;

            case GOOD_CAPTURES:
                while (cur_ < end_) {
                    const ExtMove em = *pick_best(cur_++);
                    if (em.move == ttMove_) continue;
                    if (pos_.see_ge(em.move, 0)) return em.move;
                    *endBad_++ = em;  // 나쁜 캡처: 나중에
                }
                ++stage_;
                break;

            case KILLER1:
            case KILLER2:
            case COUNTER: {
                const int i = stage_ - KILLER1;
                ++stage_;
                const Move m = refut_[i];
                // 실제로 낸 수만 refut_ 에 남긴다 (QUIETS 단계에서 중복 제거용). 캡처(언더프로모션 캡처 포함)는
                // 캡처 단계·QUIETS 단계에서 나오므로 여기서는 내지 않는다.
                const bool ok = !skipQuiets && m && m != ttMove_ && !is_capture(m) && !is_tactical(m)
                             && !(i >= 1 && m == refut_[0]) && !(i == 2 && m == refut_[1]) && pos_.is_pseudo_legal(m);
                if (ok) return m;
                refut_[i] = MOVE_NONE;
                break;
            }

            case GEN_QUIETS:
                if (skipQuiets) {
                    stage_ = BAD_CAPTURES;
                    cur_ = moves_;
                    break;
                }
                cur_ = endBad_;
                end_ = generate<core::QUIETS>(pos_, cur_);
                score_quiets(cur_, end_);
                ++stage_;
                break;

            case QUIETS:
                while (cur_ < end_ && !skipQuiets) {
                    const Move m = pick_best(cur_++)->move;
                    if (m == ttMove_ || m == refut_[0] || m == refut_[1] || m == refut_[2]) continue;
                    return m;
                }
                ++stage_;
                cur_ = moves_;
                break;

            case BAD_CAPTURES:
                while (cur_ < endBad_) {
                    const Move m = (cur_++)->move;
                    if (m != ttMove_) return m;
                }
                stage_ = DONE;
                break;

            case GEN_EVASIONS:
                cur_ = moves_;
                end_ = generate<core::EVASIONS>(pos_, moves_);
                score_evasions();
                ++stage_;
                break;

            case EVASIONS:
            case QS_CAPTURES:
                while (cur_ < end_) {
                    const Move m = pick_best(cur_++)->move;
                    if (m != ttMove_) return m;
                }
                stage_ = DONE;
                break;

            default:
                return MOVE_NONE;
            }
        }
    }

private:
    PieceType captured_type(Move m) const { return is_ep(m) ? PAWN : type_of(pos_.piece_on(to_sq(m))); }

    int capture_score(Move m) const {
        const PieceType victim = is_capture(m) ? captured_type(m) : NO_PIECE_TYPE;
        int s = PieceValue[victim] * 16;
        if (is_promotion(m)) s += PieceValue[promotion_type(m)] * 8;
        if (hist_) s += hist_->capture.get(pos_.piece_on(from_sq(m)), to_sq(m), victim) / 16;
        else s -= PieceValue[type_of(pos_.piece_on(from_sq(m)))] / 16;  // 히스토리 없으면 LVA
        return s;
    }

    void score_captures() {
        for (ExtMove* it = moves_; it < end_; ++it) it->score = capture_score(it->move);
    }

    void score_quiets(ExtMove* b, ExtMove* e) {
        const Color us = pos_.side_to_move();
        for (ExtMove* it = b; it < e; ++it) it->score = hist_ ? hist_->butterfly.get(us, it->move) : 0;
    }

    void score_evasions() {
        const Color us = pos_.side_to_move();
        for (ExtMove* it = moves_; it < end_; ++it) {
            const Move m = it->move;
            if (is_capture(m)) it->score = (1 << 28) + PieceValue[captured_type(m)] * 16 - PieceValue[type_of(pos_.piece_on(from_sq(m)))] / 16;
            else it->score = hist_ ? hist_->butterfly.get(us, m) : 0;
        }
    }

    // 부분 선택 정렬: [p, end_) 에서 최고 점수를 p 로
    ExtMove* pick_best(ExtMove* p) {
        ExtMove* best = p;
        for (ExtMove* it = p + 1; it < end_; ++it)
            if (it->score > best->score) best = it;
        std::swap(*p, *best);
        return p;
    }

    const Position& pos_;
    const HistoryTables* hist_;
    Move ttMove_;
    Move refut_[3];
    int stage_ = DONE;
    ExtMove* cur_ = moves_;
    ExtMove* end_ = moves_;
    ExtMove* endBad_ = moves_;
    ExtMove moves_[MAX_MOVES];
};

}  // namespace dolus::search
