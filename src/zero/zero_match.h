// ======================================================================
// Dolus TAE — src/zero/zero_match.h
// ======================================================================
// 책임: Dolus 4 망과 다른 선수(무작위, Dolus 3)의 대국.
//
// 선수 표기: random | zero:<망.d4> | hce<제한> | nnue:<망.nnue><제한>
//   제한: @d<깊이> | @t<수당 ms> | @n<노드>   (예: hce@d1, nnue:nets/dolus.nnue@t1500). 없으면 @d1
//   주의: Dolus 3 은 깊이 1 이어도 정지 탐색(QS)과 체크 연장을 하므로 "한 수 앞만"보다 더 본다.
// 구현 규칙: 헤더 구현, namespace dolus::zero, 상대 경로 include.
// ======================================================================
#pragma once

#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include "agent.h"
#include "../game/match.h"
#include "../util/kvconfig.h"

namespace dolus::zero {

struct PlayerSpec {
    enum Kind { RANDOM, ZERO, ENGINE } kind = RANDOM;
    std::string name = "random";
    std::shared_ptr<const Net> net;
    std::shared_ptr<const eval::Network> nnue;
    SearchConfig search;
    search::EngineOptions opt;
    search::SearchLimits limits;
};

// 실행 디렉터리의 망이면 같은 탐색 설정을 재사용한다. 외부 단독 망은 기본값.
inline SearchConfig search_for_file(const std::string& path) {
    SearchConfig c;
    const size_t slash = path.find_last_of("/\\");
    if (slash == std::string::npos) return c;
    util::KvConfig kv;
    if (!kv.load(path.substr(0, slash + 1) + "config.cfg")) return c;
    c.nodes=int(kv.get_int("search_nodes",c.nodes));
    c.depth=int(kv.get_int("search_depth",c.depth));c.time_ms=int(kv.get_int("search_time_ms",c.time_ms));
    c.lambda = kv.get_double("mcts_lambda", c.lambda);
    c.cpuct = kv.get_double("mcts_cpuct", c.cpuct);
    c.kappa = kv.get_double("mcts_kappa", c.kappa);
    c.score_gap = kv.get_double("mcts_gap", c.score_gap);

    c.temperature = kv.get_double("temp", c.temperature);
    c.use_cache = kv.get_bool("mcts_cache", c.use_cache);
    return c.valid() ? c : SearchConfig();
}

inline bool tae_limits(const std::string& suffix,SearchConfig& c,std::string* err){
        if(!suffix.empty()){
            if(suffix=="@pv"){c.principal=true;return true;}
            if(suffix=="@p"){c.learned=false;return true;}
            c.nodes=c.depth=c.time_ms=0;
            size_t i=0;
            while(i<suffix.size()){
                if(suffix[i]!='@'||i+1>=suffix.size()){if(err)*err="TAE 제한 형식 오류";return false;}
                const size_t j=suffix.find('@',i+1);
                const auto val=suffix.substr(i+2,j==std::string::npos?j:j-i-2);
                const char key=i+1<suffix.size()?suffix[i+1]:0;long long v=0;
                if(key=='p'&&val=="v"){c.principal=true;if(j==std::string::npos)break;
                i=j;continue;}
                if(key=='p'&&val.empty()){c.learned=false;if(j==std::string::npos)break;
                i=j;continue;}
                try{size_t used=0;v=std::stoll(val,&used);if(used!=val.size())v=0;}catch(...){}
                if(v<=0||v>1000000||(key!='n'&&key!='d'&&key!='t')){if(err)*err="TAE 제한: @d<깊이>@n<노드>@t<ms>, @p는 PUCT, @pv는 최선수순";return false;}
                if(key=='n')c.nodes=int(v);else if(key=='d')c.depth=int(v);else c.time_ms=int(v);
                if(j==std::string::npos)break;
                i=j;
            }
            if(!c.valid()){if(err)*err="TAE 탐색 제한 오류";return false;}
        }
    return true;
}

inline bool parse_player(const std::string& s, PlayerSpec& p, std::string* err) {
    p = PlayerSpec();
    p.name = s;
    if (s == "random") return true;
    if (s.rfind("zero:", 0) == 0) {
        p.kind = PlayerSpec::ZERO;
        const size_t at=s.find('@',5);
        const std::string path=s.substr(5,at==std::string::npos?at:at-5);
        p.search=search_for_file(path);
        if(at!=std::string::npos&&!tae_limits(s.substr(at),p.search,err))return false;
        p.net = Net::load(path, err);
        return p.net != nullptr;
    }
    p.kind = PlayerSpec::ENGINE;
    const size_t at = s.rfind('@');
    const std::string base = s.substr(0, at);
    p.limits.depth = 1;
    if (at != std::string::npos) {
        long long v = 0;
        try { v = std::stoll(s.substr(std::min(s.size(), at + 2))); } catch (...) {}
        const char k = at + 1 < s.size() ? s[at + 1] : 0;
        if (v <= 0 || (k != 'd' && k != 't' && k != 'n')) {
            if (err) *err = "제한은 @d<깊이>, @t<ms>, @n<노드>: " + s;
            return false;
        }
        p.limits.depth = k == 'd' ? int(v) : 0;
        if (k == 't') p.limits.time_ms = v;
        if (k == 'n') p.limits.nodes = uint64_t(v);
    }
    p.opt.hash_mb = 16;
    if (base == "hce") {
        p.opt.eval_mode = eval::EvalMode::HCE;
        return true;
    }
    if (base.rfind("nnue:", 0) == 0) {
        p.nnue = std::shared_ptr<const eval::Network>(eval::load_network(base.substr(5), err));
        p.opt.eval_mode = eval::EvalMode::NNUE;
        return p.nnue != nullptr;
    }
    if (err) *err = "선수 표기: random | zero:<망.d4> | hce@d1 | nnue:<망.nnue>@t1500 (받은 값 " + s + ")";
    return false;
}

class Player {
public:
    explicit Player(const PlayerSpec& s) : s_(s) {
        if (s.kind == PlayerSpec::ZERO) agent_ = std::make_unique<Agent>(s.net, s.search);
        if (s.kind == PlayerSpec::ENGINE) {
            engine_ = std::make_unique<search::Engine>();
            engine_->set_options(s.opt);
            if (s.nnue) engine_->set_fixed_network(s.nnue);
        }
    }
    void new_game() {
        if (engine_) engine_->new_game();
        if (agent_) agent_->new_game();
    }
    Move move(game::Game& g, util::Rng& rng, const std::function<bool()>& stop = {}) {
        if (agent_) {
            util::Stopwatch sw;
            const int i = agent_->choose(g.pos(), &rng, 0, nullptr, [&] {
                return (stop && stop()) || (s_.limits.time_ms > 0 && sw.elapsed_ms() >= s_.limits.time_ms);
            });
            return i < 0 ? MOVE_NONE : agent_->scores()[size_t(i)].move;
        }
        if (engine_) return engine_->go(g.start_fen(), g.moves(), s_.limits).best;
        MoveList<LEGAL> list(g.pos());
        return list.begin()[rng.uniform(list.size())].move;
    }

private:
    PlayerSpec s_;
    std::unique_ptr<Agent> agent_;
    std::unique_ptr<search::Engine> engine_;
};

struct ZeroMatchConfig {
    PlayerSpec a, b;
    int games = 100, conc = 1, opening_plies = 8, max_plies = 300;
    uint64_t seed = 1;
    bool sprt = false;
    game::SprtState params;
};

// A 대 B: 같은 무작위 오프닝을 색을 바꿔 두 판씩. 결과는 A 기준
inline game::SprtState run_zero_match(const ZeroMatchConfig& cfg, const std::function<void(const game::SprtState&)>& onGame = {},
                                      const std::function<bool()>& stop = {}) {
    const int pairs = (cfg.games + 1) / 2;
    std::atomic<int> next{0};
    std::atomic<bool> done{false};
    std::mutex mtx;
    game::SprtState st = cfg.params;
    st.w = st.d = st.l = 0;
    auto worker = [&]() {
        Player a(cfg.a), b(cfg.b);
        for (int p; !done && !(stop && stop()) && (p = next++) < pairs;) {
            const game::Opening op = game::pair_opening(cfg.seed, p, cfg.opening_plies, false);
            for (int side = 0; side < 2 && !done && !(stop && stop()); ++side) {
                util::Rng rng(cfg.seed * 7919 + uint64_t(p) * 2 + uint64_t(side));
                game::Game g;
                for (Move m : op.moves) g.play(m);
                a.new_game();
                b.new_game();
                while (!g.over() && !(stop && stop())) {
                    if (int(g.ply_count()) >= cfg.max_plies) {
                        g.adjudicate(game::GameResult::DRAW, game::Termination::MAX_PLIES);
                        break;
                    }
                    const bool white = g.pos().side_to_move() == WHITE;
                    Player& pl = white == (side == 0) ? a : b;
                    const Move m = pl.move(g, rng, stop);
                    if (stop && stop()) break;
                    if (!g.play(m)) g.adjudicate(white ? game::GameResult::BLACK_WIN : game::GameResult::WHITE_WIN);
                }
                std::lock_guard<std::mutex> lk(mtx);
                if (done || !g.over()) break;
                if (g.result() == game::GameResult::DRAW) ++st.d;
                else ++((g.result() == game::GameResult::WHITE_WIN) == (side == 0) ? st.w : st.l);
                if (onGame) onGame(st);
                if (cfg.sprt && st.decide() != 0) done = true;
            }
        }
    };
    std::vector<std::thread> th;
    for (int i = 1; i < std::max(1, std::min(cfg.conc, pairs)); ++i) th.emplace_back(worker);
    worker();
    for (std::thread& t : th) t.join();
    return st;
}

}  // namespace dolus::zero
