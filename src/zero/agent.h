// ======================================================================
// Dolus TAE — src/zero/agent.h
// ======================================================================
// 책임: 평가망과 독립 탐색망으로 탐색하고 예산을 제한한다.
//   - 간선 통계는 수를 두는 쪽 관점. WDL 의 승·패를 바꾸고, 결과별
//     진척도는 매 반수 0.01씩 감소시키고 0에서 자른다.
//   - 증명은 실제 규칙의 종국 및 자식 증명으로만 전파한다. 신경망은 증명하지 않는다.
//   - 학습 모드에서는 탐색망만 확장 순위를 정하고, 최종 수는 최선 응수 후 승률로 정한다.
// 정확한 종국과 탐색으로 알아낸 승패를 구별한다. 실제 대국은 종국까지 계속한다.
// 구현 규칙: 헤더 구현, namespace dolus::zero, 상대 경로 include.
// ======================================================================
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <vector>

#include "eval_net.h"
#include "../util/timer.h"
#include "../core/movegen.h"

namespace dolus::zero {

// 효용의 표시 척도. 실제 승률이 아닌 점수이다.
inline double win_percent(double v) { return 50.0 * (v + 1.0); }

struct SearchConfig {
    int nodes = 128, depth = 16, time_ms = 0;
    bool learned = true, principal = false;
    double lambda = .05, cpuct = 1.5, kappa = .1, score_gap = .10, temperature = .03;
    bool use_cache = true;  // 캐시 적용 전후 검증 및 속도 비교용
    bool valid() const {
        return (!principal || learned) && nodes >= 0 && nodes <= 1000000 && depth >= 0 && depth <= 256 && time_ms >= 0 && (nodes || depth || time_ms) && std::isfinite(lambda) && lambda >= 0 && lambda <= 1
            && std::isfinite(cpuct) && cpuct > 0 && std::isfinite(kappa) && kappa >= 0
            && std::isfinite(score_gap) && score_gap >= 0
            && std::isfinite(temperature) && temperature >= 0;
    }
};

enum class ProofStatus : int { LOSS = -1, DRAW = 0, WIN = 1, UNKNOWN = 2 };
inline ProofStatus opposite(ProofStatus p) { return p == ProofStatus::UNKNOWN ? p : ProofStatus(-int(p)); }

struct MoveScore {
    Move move = MOVE_NONE;
    float initialWin = 0;
    float score = 0;  // TAE는 미니맥스 승률, PUCT 비교 모드는 신뢰도 감점 점수
    bool exact = false; // 바로 이 수로 실제 대국이 끝나는 경우만 true
    std::array<float, WDL_NB> wdl{};
    std::array<float, WDL_NB> progress{};
    bool hasWDL = false;
    ProofStatus proof = ProofStatus::UNKNOWN; // 두는 쪽 기준 탐색 증명 결과
    int visits = 0;
    float q = 0, r = 0, prior = 0;
    bool eligible = false; // 확정 결과·방문·점수 차이 필터를 모두 통과했는가
};

// 수를 둔 뒤의 포지션이 규칙으로 끝났으면 true, 두는 쪽 기준 점수를 준다.
// 체크메이트가 50수 무승부보다 우선하고 반복은 실제 3회만 센다.
inline bool terminal_after(const Position& after, float& score) {
    if (!has_legal_move(after)) score = after.checkers() ? 1.0f : 0.0f;
    else if (after.rule50_count() >= 100 || after.has_insufficient_material() || after.state()->repetition < 0) score = 0.0f;
    else return false;
    return true;
}

namespace mcts_detail {

// p[k]·t[k] 를 누적해야 E[p·t] 를 보존한다. E[p]·E[t] 는 일반적으로 같지 않다.
struct Value {
    std::array<double, WDL_NB> p{}, pt{};
    static Value known(ProofStatus s, double t) {
        Value v;
        const size_t k = size_t(1 - int(s));
        v.p[k] = 1; v.pt[k] = t;
        return v;
    }
    Value parent(double decrement = .01) const {
        Value v;
        for (int k = 0; k < WDL_NB; ++k) {
            v.p[k] = p[WDL_LOSS - k];
            v.pt[k] = std::max(0.0, pt[WDL_LOSS - k] - decrement * v.p[k]);
        }
        return v;
    }
    void add(const Value& v) {
        for (int k = 0; k < WDL_NB; ++k) { p[k] += v.p[k]; pt[k] += v.pt[k]; }
    }
    Value mean(int n) const {
        Value v;
        if (n) for (int k = 0; k < WDL_NB; ++k) { v.p[k] = p[k] / n; v.pt[k] = pt[k] / n; }
        return v;
    }
    double q() const { return p[WDL_WIN] - p[WDL_LOSS]; }
    double r() const { return pt[WDL_WIN] - pt[WDL_LOSS]; }
    double utility(double lambda) const { return (1 - lambda) * q() + lambda * r(); }
};

struct Node;
struct Edge {
    Move move = MOVE_NONE;
    float prior = 0;
    int visits = 0;
    Value sum, initial;
    double q2=0, lastq=0;
    std::unique_ptr<Node> child;
    ProofStatus proof() const;
    void backup(const Value& v) { if(!visits) initial=v; ++visits; sum.add(v); q2+=v.q()*v.q(); lastq=v.q(); }
};
struct Node {
    bool expanded = false, terminal = false, exhausted = false;
    ProofStatus proof = ProofStatus::UNKNOWN;
    int distance = 0; // 증명된 수순의 거리(미탐색 최단 DTM 을 보장하지는 않음)
    int visits = 0; // 자식 간선을 지난 횟수
    float parent_prior=1.f;
    Value estimate, sum, minimax;
    std::array<float,CONTEXT> context{};
    std::vector<Edge> edges;
};
inline ProofStatus Edge::proof() const { return child ? opposite(child->proof) : ProofStatus::UNKNOWN; }

inline void update_proof(Node& n) {
    if (n.terminal || n.edges.empty()) return;
    int win = std::numeric_limits<int>::max(), loss = 0, draw = std::numeric_limits<int>::max();
    bool unknown = false;
    for (const Edge& e : n.edges) {
        switch (e.proof()) {
            case ProofStatus::WIN: win = std::min(win, 1 + e.child->distance); break;
            case ProofStatus::LOSS: loss = std::max(loss, 1 + e.child->distance); break;
            case ProofStatus::DRAW: draw = std::min(draw, 1 + e.child->distance); break;
            case ProofStatus::UNKNOWN: unknown = true; break;
        }
    }
    if (win != std::numeric_limits<int>::max()) { n.proof = ProofStatus::WIN; n.distance = win; }
    else if (unknown) n.proof = ProofStatus::UNKNOWN;
    else if (draw != std::numeric_limits<int>::max()) { n.proof = ProofStatus::DRAW; n.distance = draw; }
    else { n.proof = ProofStatus::LOSS; n.distance = loss; }
}

inline Value proven_value(ProofStatus proof, int distance) {
    return Value::known(proof, std::max(0.0, 1.0 - double(distance) / 100));
}
inline Value edge_value(const Edge& e) {
    if (e.proof() != ProofStatus::UNKNOWN) return proven_value(e.proof(), 1 + e.child->distance);
    return e.sum.mean(e.visits);
}

// 매 노드에서 현재 차례의 승률을 최대화하고 동률이면 패배율을 최소화한다.
inline bool improves(const Value& a, const Value& b, int) {
    return a.p[0] != b.p[0] ? a.p[0] > b.p[0] : a.p[2] < b.p[2];
}
inline Value line_value(const Edge& e) {
    return e.proof() == ProofStatus::UNKNOWN ? e.child->minimax.parent() : edge_value(e);
}
inline Edge* best_edge(Node& n, int depth) {
    Edge* best = nullptr;
    for (auto& e : n.edges)
        if (e.visits && (!best || improves(line_value(e),line_value(*best),depth))) best = &e;
    return best;
}
inline Value minimax_value(const Node& n, int depth) {
    if (n.proof != ProofStatus::UNKNOWN) return proven_value(n.proof,n.distance);
    Value best = n.estimate;
    bool seen = false;
    for (const auto& e : n.edges) {
        if (!e.visits) continue;
        const auto v = line_value(e);
        if (!seen || improves(v,best,depth)) best = v;
        seen = true;
    }
    return best;
}

// 루트 선택 분포. 확정 결과 우선 → 방문/신뢰도 → 최고점 차이 → softmax.
// 시간 중단 등으로 미패배 방문수가 0이면 유일한 예외로 미방문 합법수를 사용한다.
inline void final_policy(std::vector<MoveScore>& ms, double gap, double temperature, std::vector<double>& out) {
    out.assign(ms.size(), 0);
    for (MoveScore& m : ms) m.eligible = false;
    if (ms.empty()) return;
    int wins = 0;
    bool allLoss = true;
    for (const MoveScore& m : ms) {
        wins += m.proof == ProofStatus::WIN;
        allLoss &= m.proof == ProofStatus::LOSS;
    }
    if (wins) {
        for (size_t i = 0; i < ms.size(); ++i)
            if ((ms[i].eligible = ms[i].proof == ProofStatus::WIN)) out[i] = 1.0 / wins;
        return;
    }
    auto allowed = [&](const MoveScore& m) { return allLoss || m.proof != ProofStatus::LOSS; };
    float best = -std::numeric_limits<float>::infinity();
    for (const MoveScore& m : ms)
        if (allowed(m) && m.visits > 0) best = std::max(best, m.score);
    if (!std::isfinite(best)) {
        // 탐색이 방문한 수가 없을 때도 불법수/이미 확정된 패배 수는 선택하지 않는다.
        size_t pick = 0;
        bool found = false;
        for (size_t i = 0; i < ms.size(); ++i)
            if (allowed(ms[i]) && (!found || ms[i].prior > ms[pick].prior)) { pick = i; found = true; }
        if (found) { ms[pick].eligible = true; out[pick] = 1; }
        return;
    }
    size_t bestIndex = 0;
    bool found = false;
    double total = 0;
    for (size_t i = 0; i < ms.size(); ++i) {
        MoveScore& m = ms[i];
        if (!allowed(m) || !m.visits || double(m.score) < double(best) - gap) continue;
        m.eligible = true;
        if (!found || m.score > ms[bestIndex].score) { bestIndex = i; found = true; }
        if (temperature > 0) total += out[i] = std::exp((double(m.score) - best) / temperature);
    }
    if (temperature <= 0) { if (found) out[bestIndex] = 1; }
    else if (total > 0) for (double& x : out) x /= total;
}

}  // namespace mcts_detail

class Agent {
public:
    explicit Agent(std::shared_ptr<const Net> net, const SearchConfig& c = {}) : net_(std::move(net)), cfg_(c.valid() ? c : SearchConfig()) {}
    const Net& net() const { return *net_; }
    const SearchConfig& search_config() const { return cfg_; }
    void set_search_config(const SearchConfig& c) { if (c.valid()) cfg_ = c; }
    void set_net(std::shared_ptr<const Net> n) { net_ = std::move(n); new_game(); }
    struct CacheStats { uint64_t feature_hits, feature_misses, qkv_hits, qkv_misses; };
    CacheStats cache_stats() const { return {feature_hits_, feature_misses_, first_cache_.hits, first_cache_.misses}; }
    void new_game() {
        feature_cache_.clear();
        first_cache_.clear();
        feature_hits_ = feature_misses_ = 0;
        ms_.clear(); prob_.clear();
    }

    // tokenScale 을 바꿀 때에는 기존 트리와 임베딩 캐시의 결과를 사용하지 않는다.
    // Position 의 실제 반복 이력을 보존하는 do/undo 만 사용하므로 같은 FEN 만으로 판정하지 않는다.
    const std::vector<MoveScore>& evaluate(Position& pos, const float* tokenScale = nullptr,
                                           const std::function<bool()>& stop = {}, util::Rng* learning_rng=nullptr, std::vector<SearchChoice>* trace=nullptr, SearchChoice* defense=nullptr) {
        using namespace mcts_detail;
        ms_.clear(); prob_.clear();
        Node root;
        nodes_=0; max_depth_=0; root_=&root; timer_=util::Stopwatch();
        stop_ = stop; learning_rng_=learning_rng; trace_=trace;
        // 루트는 합법수/균등 사전확률을 확보한다. 이후 새 노드 평가 전마다 제한을 검사한다.
        expand(root, pos, tokenScale, 0);
        if (defense) *defense = {};
        if (cfg_.learned && !root.terminal) {
            survey(root,pos,tokenScale,0);
            if (defense && root.proof == ProofStatus::UNKNOWN && root.visits == int(root.edges.size())) {
                const auto best = minimax_value(root,0);
                const auto* leader = best_edge(root,0);
                if (leader) defense->chosen = size_t(leader-root.edges.data());
                for (const auto& e : root.edges) {
                    if (e.proof()!=ProofStatus::UNKNOWN || e.child->exhausted) continue;
                    defense->moves.push_back(e.move);
                    defense->input.push_back(inputs(root,e,0,best,best.q()));
                }
            }
        }
        if (cfg_.principal) follow_best(root,pos,tokenScale);
        else if (!root.terminal) while(root.proof==ProofStatus::UNKNOWN && !root.exhausted && !limited()) {
            LeafValue value;
            if(!simulate(root,pos,tokenScale,0,value)) break;
        }
        // 미니맥스는 탐색한 가지에만 적용한다. 미방문 응수까지 증명한 것은 아니다.
        proof_ = root.proof;
        backed_ = cfg_.learned ? minimax_value(root,0) : proof_ != ProofStatus::UNKNOWN ? proven_value(proof_, root.distance)
                  : root.visits ? root.sum.mean(root.visits) : root.estimate;
        root_estimate_=root.estimate;root_=nullptr; trace_=nullptr; learning_rng_=nullptr; stop_={};
        if(root.terminal) return ms_;
        ms_.reserve(root.edges.size());
        for (const Edge& e : root.edges) {
            MoveScore m;
            m.initialWin = float(e.initial.p[0]); m.move = e.move; m.visits = e.visits; m.prior = e.prior; m.proof = e.proof();
            m.exact = e.child && e.child->terminal;
            m.hasWDL = e.visits > 0 || m.proof != ProofStatus::UNKNOWN;
            if (m.hasWDL) {
                const Value v = cfg_.learned ? line_value(e) : edge_value(e);
                m.q = float(v.q()); m.r = float(v.r());
                double penalty = m.proof == ProofStatus::UNKNOWN ? cfg_.kappa / std::sqrt(double(e.visits)) : 0.0;
                m.score = cfg_.learned ? float(v.p[0]) : float(v.utility(cfg_.lambda) - penalty);
                for (int k = 0; k < WDL_NB; ++k) {
                    m.wdl[k] = float(v.p[k]);
                    m.progress[k] = v.p[k] > 0 ? float(v.pt[k] / v.p[k]) : 0;
                }
            } else m.score = -2; // 미방문: 실제 값이 없어 최종 풀에 포함하지 않는다.
            ms_.push_back(m);
        }
        build_policy(cfg_.temperature);
        return ms_;
    }
    const std::vector<MoveScore>& rescore(Position& pos, const float* tokenScale) { return evaluate(pos, tokenScale); }

    // temperature 0 = 결정적 최대 S. 확정된 승리 중 하나는 rng 가 있을 때 균등 표본 추출한다.
    int choose(Position& pos, util::Rng* rng = nullptr, double temperature = 0, float* best = nullptr,
               const std::function<bool()>& stop = {}) {
        evaluate(pos, nullptr, stop);
        return pick(rng, temperature, best);
    }
    int pick(util::Rng* rng = nullptr, double temperature = 0, float* best = nullptr) {
        build_policy(temperature);
        int b = -1, last = -1;
        for (size_t i = 0; i < ms_.size(); ++i)
            if (prob_[i] > 0) {
                if (b < 0 || ms_[i].score > ms_[size_t(b)].score) b = int(i);
                last = int(i);
            }
        if (b < 0) return -1;
        if (best) *best = ms_[size_t(b)].score;
        if (!rng) return b;
        double r = rng->real01();
        for (size_t i = 0; i < prob_.size(); ++i)
            if (prob_[i] > 0 && (r -= prob_[i]) < 0) return int(i);
        return last;
    }
    ProofStatus proof() const { return proof_; }
    const mcts_detail::Value& backed() const { return backed_; }
    const mcts_detail::Value& root_estimate() const {return root_estimate_;}
    int nodes() const {return nodes_;}
    int max_depth() const {return max_depth_;}
    const std::vector<MoveScore>& scores() const { return ms_; }

private:
    using Node = mcts_detail::Node;
    using Edge = mcts_detail::Edge;
    using LeafValue = mcts_detail::Value;

    void build_policy(double temperature) {
        if (!cfg_.learned) {
            mcts_detail::final_policy(ms_, cfg_.score_gap, temperature, prob_);
            return;
        }
        // 탐색 우선순위는 최종 선택에 사용하지 않는다.
        mcts_detail::final_policy(ms_, 1, 0, prob_);
        if (proof_ == ProofStatus::WIN) return;
        int best = -1;
        for (size_t i=0; i<ms_.size(); ++i) {
            const auto& m = ms_[i];
            if (!m.eligible || !m.hasWDL) continue;
            if (best < 0 || m.wdl[0] > ms_[best].wdl[0] ||
                (m.wdl[0] == ms_[best].wdl[0] && m.wdl[2] < ms_[best].wdl[2])) best = int(i);
        }
        if (best >= 0) for (size_t i=0; i<ms_.size(); ++i) {
            ms_[i].eligible = int(i)==best;
            prob_[i] = int(i)==best ? 1.0 : 0.0;
        }
    }

    bool limited() const {
        return (stop_ && stop_()) || (cfg_.nodes && nodes_>=cfg_.nodes) ||
               (cfg_.time_ms && timer_.elapsed_ms()>=cfg_.time_ms);
    }
    LeafValue expand(Node& n, Position& pos, const float* tokenScale, int depth) {
        const MoveList<LEGAL> list(pos);
        ++nodes_; max_depth_=std::max(max_depth_,depth); n.expanded=true;
        if (!list.size() || pos.rule50_reached() || pos.has_insufficient_material() || pos.is_threefold()) {
            n.terminal=n.exhausted=true;
            n.proof=!list.size()&&pos.checkers()?ProofStatus::LOSS:ProofStatus::DRAW;
            return n.estimate=LeafValue::known(n.proof,1.0);
        }

        const bool canExpand=!cfg_.depth||depth<cfg_.depth;
        if(canExpand) for(const ExtMove& m:list) {
            n.edges.emplace_back(); n.edges.back().move=m.move;
        }
        else n.exhausted=true;
        const bool cached=cfg_.use_cache&&!tokenScale;
        extract(board_of(pos),feats_,net_->cfg.kind,net_->cfg.tokens,false,cached?&feature_cache_:nullptr);
        if(cached){feature_hits_+=uint64_t(feature_cache_.hits);feature_misses_+=uint64_t(feature_cache_.misses);}
        const Features* f=&feats_;
        pass_.forward(*net_,&f,1,nullptr,tokenScale,nullptr,nullptr,nullptr,cached?&first_cache_:nullptr);
        // 기본 128차원은 그대로, 넓은 실험망은 같은 슬롯별 평균으로 투영한다.
        if (cfg_.learned) {
            const auto& h = pass_.hidden(0);
            for (size_t k=0;k<h.size();++k)
                n.context[k%CONTEXT] += h[k] / (1 + (h.size()-1-k%CONTEXT)/CONTEXT);
        }
        const auto* wdl=pass_.wdl_prob(0); const float t=pass_.progress_prob(0)[0];
        for(int k=0;k<3;++k){n.estimate.p[k]=wdl[k];n.estimate.pt[k]=wdl[k]*t;}
        for (auto& edge : n.edges) edge.prior = 1.f / n.edges.size();
        // 직접 종국 검사에서 증명된 노드는 예산에 포함한다. 시간·노드 제한을 넘겨 확장하지 않는다.
        if(depth==0) for(Edge& e:n.edges) {
            if(limited())break;
            StateInfo si;pos.do_move(e.move,si);float result=0;
            const bool terminal=terminal_after(pos,result);pos.undo_move(e.move);
            if(!terminal)continue;
            ++nodes_; max_depth_=std::max(max_depth_,1);
            e.child=std::make_unique<Node>(); e.child->expanded=e.child->terminal=e.child->exhausted=true;
            e.child->proof=opposite(ProofStatus(int(result)));e.child->estimate=LeafValue::known(e.child->proof,1);
            auto v=e.child->estimate.parent();e.backup(v);n.sum.add(v);++n.visits;
        }
        mcts_detail::update_proof(n);
        if (trace_ && !depth && n.proof == ProofStatus::WIN) {
            SearchChoice c;
            Node start;
            start.estimate = n.estimate; start.context = n.context;
            double total = 0;
            for (const auto& e : n.edges) {
                Edge unvisited;
                unvisited.move = e.move;
                unvisited.prior = e.prior;
                c.moves.push_back(e.move);
                c.input.push_back(inputs(start, unvisited, 0, start.estimate, -1));
                c.prob.push_back(2 * net_->search.forward(c.input.back()));
            }
            const float mx = *std::max_element(c.prob.begin(), c.prob.end());
            for (float& x : c.prob) total += (x = std::exp(x - mx));
            for (float& x : c.prob) x /= total;
            c.supervised = true;
            trace_->push_back(std::move(c));
        }
        return n.proof!=ProofStatus::UNKNOWN?mcts_detail::proven_value(n.proof,n.distance):n.estimate;
    }
    static float progress(const LeafValue& v){return float(v.pt[0]+v.pt[1]+v.pt[2]);}
    static float count(int n){ return float(std::log1p(n)/14.0); }
    SearchInput inputs(const Node& n,const Edge& e,int depth,const LeafValue& rootBest,double best) const {
        SearchInput x{};
        const LeafValue par=n.visits?n.sum.mean(n.visits):n.estimate;
        const LeafValue cur=e.visits?mcts_detail::line_value(e):LeafValue{};
        x[0]=count(nodes_);x[1]=cfg_.nodes?float(cfg_.nodes-nodes_)/cfg_.nodes:1.f;
        x[2]=cfg_.time_ms?std::max(0.f,1.f-float(timer_.elapsed_ms())/cfg_.time_ms):1.f;
        x[3]=float(rootBest.p[0]);x[4]=float(rootBest.p[1]);x[5]=float(rootBest.p[2]);
        x[6]=count(n.visits);x[7]=float(n.estimate.p[0]);x[8]=float(n.estimate.p[1]);x[9]=float(n.estimate.p[2]);
        x[10]=float(par.p[0]);x[11]=float(par.p[1]);x[12]=float(par.p[2]);x[13]=progress(par);x[14]=n.parent_prior;
        x[15]=count(e.visits);x[16]=e.prior;x[17]=progress(cur);
        for(int k=0;k<3;++k){x[18+k]=float(e.initial.p[k]);x[21+k]=float(cur.p[k]);}
        x[24]=progress(e.initial);x[25]=float(cur.q()-e.initial.q());
        x[26]=e.visits?float(std::max(0.0,e.q2/e.visits-cur.q()*cur.q())):0;
        x[27]=float(e.lastq-cur.q());x[28]=float(best-cur.q());x[29]=e.visits?1.f:0.f;
        x[30]=float(depth)/32.f;x[31]=float(e.visits)/std::max(1,n.visits);
        // 균등 prior에서도 방문 전 형제 수를 구분한다. 같은 출발·도착의 승격도 분리한다.
        const int from = from_sq(e.move), to = to_sq(e.move);
        x[32] = (from & 7) / 7.f; x[33] = (from >> 3) / 7.f;
        x[34] = (to & 7) / 7.f; x[35] = (to >> 3) / 7.f;
        std::copy(n.context.begin(),n.context.end(),x.begin()+37);
        x[36] = move_flags(e.move) / 15.f;
        return x;
    }
    // 한 단계는 모든 자식을 평가한 뒤에만 공개한다. 시간 중단으로 남은
    // 미완성 자식은 방문 수가 0이어서 기존 추정과 증명에 영향을 주지 않는다.
    bool survey(Node& n, Position& pos, const float* scale, int depth) {
        using namespace mcts_detail;
        if (n.exhausted || n.proof != ProofStatus::UNKNOWN) return false;
        if (depth && cfg_.nodes && int(n.edges.size()) > cfg_.nodes-nodes_) {
            n.exhausted = true;
            return false;
        }
        for (auto& e : n.edges) {
            if (e.child) continue;
            if (limited()) {
                if (depth) {
                    for (auto& x : n.edges) x.child.reset();
                    return false;
                }
                break; // 첫 수 전체가 예산을 넘을 때만 평가한 합법수 중 선택
            }
            e.child = std::make_unique<Node>();
            e.child->parent_prior = e.prior;
            StateInfo si;
            pos.do_move(e.move,si);
            e.child->minimax = expand(*e.child,pos,scale,depth+1);
            pos.undo_move(e.move);
        }
        for (auto& e : n.edges) {
            if (!e.child || e.visits) continue;
            const auto v = e.child->minimax.parent();
            e.backup(v); n.sum.add(v); ++n.visits;
        }
        update_proof(n);
        n.minimax = minimax_value(n,depth);
        return n.visits > 0;
    }

    // 가장 위에서 선택이 바뀐 지점까지만 보드를 되돌린다. 다른 가지의
    // 이미 조사한 하위 트리도 보존한다. 현재 최선수가 소진되면 종료한다.
    void follow_best(Node& root, Position& pos, const float* scale) {
        using namespace mcts_detail;
        std::vector<Node*> path{&root};
        std::vector<Edge*> line;
        std::deque<StateInfo> states;
        auto unwind = [&](size_t depth) {
            while (line.size() > depth) {
                pos.undo_move(line.back()->move);
                line.pop_back(); path.pop_back(); states.pop_back();
            }
        };
        while (!limited() && root.proof == ProofStatus::UNKNOWN) {
            Node& n = *path.back();
            if (n.proof != ProofStatus::UNKNOWN || n.exhausted) break;
            if (n.visits) {
                Edge* e = best_edge(n,int(line.size()));
                if (!e || e->child->exhausted || e->proof()!=ProofStatus::UNKNOWN) break;
                states.emplace_back();
                pos.do_move(e->move,states.back());
                line.push_back(e); path.push_back(e->child.get());
                continue;
            }
            if (!survey(n,pos,scale,int(line.size()))) break;
            size_t keep = line.size();
            for (int j=int(line.size())-1;j>=0;--j) {
                auto& p = *path[j];
                const auto v = path[j+1]->minimax.parent();
                line[j]->backup(v); p.sum.add(v); ++p.visits;
                update_proof(p);
                p.minimax = minimax_value(p,j);
                if (p.proof != ProofStatus::UNKNOWN || best_edge(p,j)!=line[j]) keep=j;
            }
            unwind(keep);
        }
        unwind(0);
    }
    bool simulate(Node& n,Position& pos,const float* tokenScale,int depth,LeafValue& result) {
        using namespace mcts_detail;
        if(limited())return false;
        if (!n.expanded) {
            result = n.minimax = expand(n,pos,tokenScale,depth);
            return true;
        }
        if(n.proof!=ProofStatus::UNKNOWN||n.exhausted)return false;
        if (cfg_.learned && !n.visits) {
            if (!survey(n,pos,tokenScale,depth)) return false;
            result = n.minimax;
            return true;
        }
        const bool use = cfg_.learned;
        const LeafValue rootBest = use ? minimax_value(*root_,0) : LeafValue{};
        const double localBest = use ? minimax_value(n,depth).q() : 0;
        std::vector<Edge*> candidates; std::vector<double> scores;
        SearchChoice choice;choice.depth=depth;
        std::array<float,SEARCH_H1> common{};SearchInput commonInput{};bool first=true;
        for(Edge& e:n.edges){
            if(e.proof()!=ProofStatus::UNKNOWN||(e.child&&e.child->exhausted))continue;
            double u;
            if (!use) {
                const double q = e.visits ? e.sum.mean(e.visits).utility(cfg_.lambda) : 0;
                u = q + cfg_.cpuct * std::sqrt(1.0+n.visits) * e.prior / (1+e.visits);
            } else {
                auto x=inputs(n,e,depth,rootBest,localBest);
                if(first){commonInput=x;common=net_->search.common(x);first=false;}else std::copy_n(commonInput.begin(),SearchNet::COMMON,x.begin());
                u=net_->search.forward(x,nullptr,&common);
                if(trace_){choice.input.push_back(x);choice.moves.push_back(e.move);}
            }
            candidates.push_back(&e);scores.push_back(u);
        }
        if(candidates.empty()){update_proof(n);n.exhausted=true;return false;}
        size_t selected=size_t(std::max_element(scores.begin(),scores.end())-scores.begin());
        if (use && !learning_rng_) {
            // 초기 출력처럼 완전히 같은 우선순위일 때만 덜 방문한 후보를 먼저 본다.
            for (size_t i=0; i<scores.size(); ++i)
                if (scores[i]==scores[selected] && candidates[i]->visits<candidates[selected]->visits) selected=i;
        }
        if(learning_rng_&&use) {
            const double mx=scores[selected]; double total=0;
            choice.prob.resize(scores.size());
            for(size_t i=0;i<scores.size();++i){choice.prob[i]=float(std::exp((scores[i]-mx)/.5));total+=choice.prob[i];}
            double draw=learning_rng_->real01();for(float& p:choice.prob)p=float(p/total);
            for(size_t i=0;i<choice.prob.size();++i){draw-=choice.prob[i];if(draw<=0||i+1==choice.prob.size()){selected=i;break;}}
            choice.chosen=selected;
        }
        Edge& e=*candidates[selected];
        if(!e.child){e.child=std::make_unique<Node>();e.child->parent_prior=e.prior;}
        StateInfo si;pos.do_move(e.move,si);LeafValue leaf;
        const bool ok=simulate(*e.child,pos,tokenScale,depth+1,leaf);pos.undo_move(e.move);
        if(!ok){
            if(e.child->exhausted&&!limited())return simulate(n,pos,tokenScale,depth,result);
            return false;
        }
        if (trace_ && !choice.prob.empty()) {
            choice.mate = e.proof() == ProofStatus::WIN;
            trace_->push_back(std::move(choice));
        }
        const LeafValue here=leaf.parent();e.backup(here);n.sum.add(here);++n.visits;
        update_proof(n);
        if (use) n.minimax = minimax_value(n,depth);
        result=use ? n.minimax : n.proof!=ProofStatus::UNKNOWN?proven_value(n.proof,n.distance):here;return true;
    }

    ProofStatus proof_ = ProofStatus::UNKNOWN;
    mcts_detail::Value root_estimate_, backed_;
    int nodes_=0,max_depth_=0;
    util::Stopwatch timer_;
    Node* root_=nullptr;
    std::function<bool()> stop_;
    util::Rng* learning_rng_=nullptr;
    std::vector<SearchChoice>* trace_=nullptr;
    std::shared_ptr<const Net> net_;
    SearchConfig cfg_;
    Pass pass_;
    Features feats_;
    FeatureCache feature_cache_;
    FirstLayerCache first_cache_;
    uint64_t feature_hits_ = 0, feature_misses_ = 0;
    std::vector<MoveScore> ms_;
    std::vector<double> prob_;
};

}  // namespace dolus::zero
