// Dolus TAE 실험. 기존 엔진과 별도로 빌드한다.
#include <NeuroCore.hpp>
#include "../../src/game/match.h"
#include <unordered_map>
#include <set>
#include "../../src/game/game.h"
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <chrono>
namespace dolus::five {
using namespace core;
using namespace neurocore;
using namespace std;
using V = nn::Var;
constexpr int I = 792, H = 256, K = 128, M = 133, O = 5 + 2 * M;
using Input = vector<int>;
using Output = array<float, O>;
using W = array<float, 3>;
void require(bool ok) {
    if (!ok)
        throw runtime_error("TAE5 check failed");
}
Input encode(const Position &p) {
    Input x;
    for (int i = 0; i < 64; i++) {
        auto pc = p.piece_on(Square(i));
        if (pc)
            x.push_back(64 * (6 * int(color_of(pc)) + type_of(pc) - 1) + i);
    }
    if (p.side_to_move() == BLACK)
        x.push_back(768);
    for (int j = 0; j < 4; j++)
        if (p.castling_rights() & (1 << j))
            x.push_back(769 + j);
    if (p.ep_square() != SQ_NONE)
        x.push_back(773 + file_of(p.ep_square()));
    x.push_back(781 + min(9, p.rule50_count() / 10));
    if (p.state()->repetition)
        x.push_back(791);
    return x;
}
// 합법수만 정규화한다. 승격 기물도 별도 구분한다.
array<int, 3> indices(Move m) {
    return {from_sq(m), 64 + to_sq(m), 128 + (is_promotion(m) ? 1 + promotion_type(m) - KNIGHT : 0)};
}
float logit(const float *y, Move m, int start) {
    float z = 0;
    for (int k : indices(m))
        z += y[start + k];
    return z;
}
float sig(float x) {
    return 1 / (1 + exp(-x));
}
template <class A> void normalize(A &a) {
    float hi = *max_element(a.begin(), a.end()), s = 0;
    for (float &v : a)
        s += (v = exp(v - hi));
    for (float &v : a)
        v /= s;
}
W wdl(const float *y) {
    W w{y[0], y[1], y[2]};
    normalize(w);
    return w;
}
W flip(W a) {
    swap(a[0], a[2]);
    return a;
}
// 전체 후보에서 승률 선두를 먼저 결정해야 비교 순서에 따라 기준이 달라지지 않는다.
int bestIndex(const vector<W> &values) {
    require(!values.empty());
    int win = 0, draw = 0;
    for (size_t i = 1; i < values.size(); ++i) {
        const auto &a = values[i];
        if (make_pair(a[0], a[1]) > make_pair(values[win][0], values[win][1]))
            win = int(i);
        if (make_pair(a[1], a[0]) > make_pair(values[draw][1], values[draw][0]))
            draw = int(i);
    }
    return values[win][2] > values[win][0] ? draw : win;
}
float randomRate(double t) {
    return pow(.02, clamp(t, 0., 1.));
}
float rate(int64_t t, double high = .0005, double mid = .000125, double low = .00005, double decay = .9,
           int cycle = 12000) {
    require(cycle >= 2 && high >= mid && mid >= low && low > 0 && decay > 0 && decay <= 1);
    auto peak = [&](int64_t n) { return max(mid, high * pow(decay, n)); };
    int k = t % cycle, h = cycle / 2;
    return low + ((k < h ? peak(t / cycle) : peak(t / cycle + 1)) - low) * .5 *
                     (1 + cos(acos(-1.) * (k < h ? double(k) / h : 1. + double(k - h) / (cycle - h))));
}
struct Target {
    int pick = 0, result = 0, left = 0;
    float swing = 0;
};
struct Sample {
    Input x;
    vector<Move> moves;
    vector<Target> labels;
};
using Losses = array<double, 5>;
vector<float> policy(const float *y, const vector<Move> &moves) {
    vector<float> a;
    for (auto m : moves)
        a.push_back(logit(y, m, 5));
    normalize(a);
    return a;
}
// 승패가 확정된 대국에서만 호출. 패배 CE의 부호를 뒤집지 않고 -log(1-p)를 사용한다.
Output gradient(const float *y, const Sample &row, const Target &s, Losses &loss) {
    auto ce = [](float v) { return -log(max(1e-30f, v)); };
    Output g{};
    auto a = wdl(y);
    for (int i = 0; i < 3; i++)
        g[i] = a[i] - (i == s.result);
    float remaining = float(s.left) / (100.f + s.left);
    g[3] = .1f * (sig(y[3]) - (s.result == 2)) * (s.result == 0 ? 10.f : s.result == 2 ? 1 + remaining : 1.f);
    g[4] = .2f * (sig(y[4]) - remaining);
    auto m = row.moves[s.pick];
    loss[0] += ce(a[s.result]);
    loss[2] += .1 * ce(sig(s.result == 2 ? y[3] : -y[3])) *
               (s.result == 0   ? 10
                : s.result == 2 ? 1 + remaining
                                : 1);
    loss[3] += .2 * ce(sig((s.swing ? 1 : -1) * logit(y, m, 5 + M)));
    loss[4] += .2 * (remaining * ce(sig(y[4])) + (1 - remaining) * ce(sig(-y[4])));
    for (int j : indices(m))
        g[5 + M + j] += .2f * (sig(logit(y, m, 5 + M)) - s.swing);
    if (s.result != 1 && row.moves.size() > 1) {
        auto p = policy(y, row.moves);
        loss[1] += ce(s.result == 0 ? p[s.pick] : 1 - p[s.pick]);
        vector<float> other;
        if (s.result == 2) {
            for (auto mv : row.moves)
                other.push_back(logit(y, mv, 5));
            other[s.pick] = -numeric_limits<float>::infinity();
            normalize(other);
        }
        for (size_t i = 0; i < p.size(); i++) {
            float d = s.result == 0 ? p[i] - (int(i) == s.pick) : p[s.pick] * ((int(i) == s.pick) - other[i]);
            for (int j : indices(row.moves[i]))
                g[5 + j] += d;
        }
    }
    return g;
}
// 국면마다 한 번만 순전파한다. 수와 결과의 결합 관계를 보존해 손실별 기울기를 평균한다.
Output averaged(const float *y, const Sample &row, Losses &stats) {
    require(!row.labels.empty());
    Output mean{};
    Losses ls{};
    for (const auto &t : row.labels) {
        auto g = gradient(y, row, t, ls);
        for (int k = 0; k < O; k++)
            mean[k] += g[k] / row.labels.size();
    }
    for (int k = 0; k < 5; k++)
        stats[k] += ls[k] / row.labels.size();
    return mean;
}
struct Net {
    nn::Sequential model{42};
    unique_ptr<nn::Adam> adam;
    Losses losses{};
    // 이전 15시간 파일은 기존 Adam 모멘트와 저장 형식을 유지한다.
    void bindLegacy() {
        nn::Sequential restored(42);
        for (int i = 0; i < 6; i += 2) {
            nn::Linear layer(1, 1);
            layer.weight = p[i];
            layer.bias = p[i + 1];
            restored.linear(layer);
            if (i < 4)
                restored.activation(nn::Activation::ReLU);
        }
        model = move(restored);
    }
    vector<V> p;
    vector<float> m, v;
    int64_t step = 0, games = 0;
    Net() {

        model.linear(I, H)
            .activation(nn::Activation::ReLU)
            .linear(H, K)
            .activation(nn::Activation::ReLU)
            .linear(K, O);
        p = model.parameters();
        adam = make_unique<nn::Adam>(p, rate(0));
    }
    V forward(Matrix x) const {
        auto h1 = nn::activate(nn::matmul(V(move(x)), p[0]) + p[1], nn::Activation::ReLU);
        auto h2 = nn::activate(nn::matmul(h1, p[2]) + p[3], nn::Activation::ReLU);
        return nn::matmul(h2, p[4]) + p[5];
    }
    void train(const vector<Sample> &data, size_t start, size_t n) {
        nn::SparseBatch batch;
        batch.offsets.push_back(0);
        for (size_t i = start; i < start + n; i++) {
            auto &ids = data[i].x;
            batch.indices.insert(batch.indices.end(), ids.begin(), ids.end());
            batch.offsets.push_back(batch.indices.size());
        }
        V y = nn::sparse_forward(model, move(batch));
        Matrix seed({n, O});
        for (size_t i = 0; i < n; i++) {
            auto g = averaged(y.value().data() + i * O, data[start + i], losses);
            for (int j = 0; j < O; j++)
                seed(i, j) = g[j] / n;
        }
        y.backward(seed);
        if (adam) {
            adam->set_lr(rate(step));
            adam->step();
            step = adam->steps();
            return;
        }
        float lr = rate(step++);
        size_t k = 0;
        double c1 = 1 - pow(.9, step), c2 = 1 - pow(.999, step);
        for (auto &a : p) {
            Matrix b(a.value().shape());
            for (size_t i = 0; i < b.size(); i++, k++) {
                float d = a.grad().data()[i];
                require(isfinite(d));
                m[k] = .9f * m[k] + .1f * d;
                v[k] = .999f * v[k] + .001f * d * d;
                b.data()[i] = a.value().data()[i] - lr * (m[k] / c1) / (sqrt(v[k] / c2) + 1e-8);
            }
            a = V(move(b));
        }
        bindLegacy();
    }
    void checkpoint(const string &path, bool save) {
        fstream f(save ? path + ".tmp" : path, ios::binary | (save ? ios::out | ios::trunc : ios::in));
        f.exceptions(ios::failbit | ios::badbit);
        auto io = [&](auto *ptr, size_t n) {
            auto b = reinterpret_cast<char *>(ptr);
            if (save)
                f.write(b, n * sizeof(*ptr));
            else
                f.read(b, n * sizeof(*ptr));
        };
        constexpr uint64_t legacy = 0x5441453500020001ULL, current = 0x5441453500020002ULL;
        uint64_t id = adam ? current : legacy;
        io(&id, 1);
        if (id != legacy && id != current)
            throw runtime_error("256/128 체크포인트가 필요합니다. 새 파일명을 사용하세요.");
        if (id == current) {
            io(&games, 1);
            if (save)
                nn::Checkpoint::save(f, model, *adam);
            else {
                nn::Checkpoint::load(f, model, *adam);
                p = model.parameters();
                step = adam->steps();
                require(games >= 0 && p.size() == 6);
                const size_t widths[] = {I, H, K, O};
                for (int i = 0; i < 3; i++)
                    require(p[2 * i].value().shape() == Shape<2>{widths[i], widths[i + 1]});
            }
        } else {
            adam.reset();
            m.resize(I * H + H + H * K + K + K * O + O);
            v.resize(m.size());
            io(&step, 1);
            io(&games, 1);
            require(step >= 0 && games >= 0);
            for (auto &a : p) {
                Matrix b(a.value().shape());
                if (save)
                    copy_n(a.value().data(), b.size(), b.data());
                io(b.data(), b.size());
                if (!save)
                    a = V(move(b));
            }
            io(m.data(), m.size());
            io(v.data(), v.size());
            if (!save)
                bindLegacy();
        }
        f.close();
        if (save)
            require(rename((path + ".tmp").c_str(), path.c_str()) == 0);
    }
};
// NeuroCore 스냅샷은 라운드 동안 불변이다. 작업 공간은 실행 스레드마다 분리한다.
struct Fast {
    const Net &net;
    nn::Quantized snapshot;
    Fast(const Net &n) : net(n), snapshot(n.model, n.step) {}
    Output eval(const Input &x, bool full = true, bool quant = true) const {
        Output y{};
        if (quant) {
            thread_local nn::Quantized::Scratch scratch;
            auto state = snapshot.begin(vector<size_t>(x.begin(), x.end()));
            auto result = snapshot.predict(state, scratch, 0, full ? O : 3);
            copy_n(result.data(), result.size(), y.data());
        } else {
            Matrix a({1, I});
            for (int j : x)
                a(0, j) = 1;
            auto result = net.model.predict(move(a));
            copy_n(result.data(), full ? O : 3, y.data());
        }
        return y;
    }
};
vector<Move> legal(Position &p) {
    vector<Move> r;
    for (auto e : MoveList<LEGAL>(p))
        r.push_back(e.move);
    return r;
}
bool terminal(Position &p, W &a) {
    if (!has_legal_move(p)) {
        a = p.checkers() ? W{0, 0, 1} : W{0, 1, 0};
        return true;
    }
    if (p.rule50_count() >= 100 || p.has_insufficient_material() || p.state()->repetition < 0) {
        a = {0, 1, 0};
        return true;
    }
    return false;
}
struct Survey {
    vector<W> values;
    int mate = -1, best = 0;
    Survey(Position &p, const Fast &net, const vector<Move> &moves) {
        for (auto m : moves) {
            StateInfo st;
            p.do_move(m, st);
            W a;
            if (!terminal(p, a)) {
                auto y = net.eval(encode(p), false);
                a = wdl(y.data());
            } else if (a[2] == 1)
                mate = int(values.size());
            p.undo_move(m);
            values.push_back(flip(a));
        }
        best = bestIndex(values);
    }
    int select(mt19937 &rng, float epsilon) const {
        if (mate >= 0)
            return mate;
        return bernoulli_distribution(epsilon)(rng)
                   ? uniform_int_distribution<int>(0, int(values.size()) - 1)(rng)
                   : best;
    }
};
using Clock = chrono::steady_clock;
double secondsSince(Clock::time_point t) {
    return chrono::duration<double>(Clock::now() - t).count();
}

// 정확히 절반씩 배정하고 실패하면 같은 종류로 다시 뽑는다.
void startGame(game::Game &g, util::Rng &rng, bool chess, int plies) {
    game::RandomPosConfig cfg;
    for (int trial = 0; trial < 100; trial++) {
        if (chess) {
            require(g.start(game::chess960_fen(rng.uniform(960))));
            for (int i = 0; i < plies && !g.over(); i++) {
                auto moves = legal(g.pos());
                require(g.play(moves[rng.uniform(moves.size())]));
            }
        } else {
            Position p;
            StateInfo st;
            if (!game::generate_random_position(rng, cfg, p, st) || !game::validate_position(p, cfg, nullptr))
                continue;
            require(g.start(p.fen()));
        }
        if (!g.over())
            return;
    }
    throw runtime_error("시작 국면 생성 실패");
}
struct Round {
    vector<Sample> data;
    unordered_map<string, size_t> index;
    set<string> starts;
    set<pair<string, vector<Move>>> records;
    int raw = 0, chess = 0, white = 0, draw = 0, mates = 0, repeats = 0, peak = 0, checks = 0, disagree = 0;
    double error = 0;
    void add(string key, Sample &&row) {
        auto item = index.emplace(move(key), data.size());
        if (item.second)
            data.push_back(move(row));
        else {
            auto &old = data[item.first->second];
            require(old.moves == row.moves && old.x == row.x);
            old.labels.push_back(row.labels.front());
        }
        ++raw;
        peak = max(peak, int(data[item.first->second].labels.size()));
    }
};
string identity(const Position &p) {
    // FEN의 전체 수 번호만 제외한다. 50수 카운터 및 반복 특징은 보존한다.
    auto key = p.fen();
    key.resize(key.rfind(' '));
    key += p.state()->repetition ? " R" : " N";
    return key;
}
void collect(const Fast &net, mt19937 &rng, float epsilon, Round &round, bool chess, int plies) {
    game::Game g;
    util::Rng setup(rng());
    startGame(g, setup, chess, plies);
    round.chess += chess;
    auto initial = identity(g.pos());
    round.starts.insert(initial);
    size_t opening = g.ply_count();
    vector<pair<string, Sample>> rows;
    while (!g.over()) {
        auto &p = g.pos();
        Sample s{encode(p), legal(p), {{}}};
        sort(s.moves.begin(), s.moves.end());
        Survey q(p, net, s.moves);
        auto &t = s.labels[0];
        t.pick = q.select(rng, epsilon);
        t.result = int(p.side_to_move() == WHITE); // 종국까지 실제 착수자 색을 임시 보관한다.
        auto a = wdl(net.eval(s.x, false).data());
        t.swing = abs(q.values[t.pick][0] - a[0]) >= .20f;
        if (rows.empty()) {
            auto b = wdl(net.eval(s.x, false, false).data());
            round.error += max({abs(a[0] - b[0]), abs(a[1] - b[1]), abs(a[2] - b[2])});
            ++round.checks;
            vector<W> fp;
            for (auto m : s.moves) {
                StateInfo st;
                p.do_move(m, st);
                W v;
                if (!terminal(p, v))
                    v = wdl(net.eval(encode(p), false, false).data());
                p.undo_move(m);
                fp.push_back(flip(v));
            }
            round.disagree += q.mate < 0 && bestIndex(fp) != q.best;
        }
        auto m = s.moves[t.pick];
        rows.emplace_back(identity(p), move(s));
        require(g.play(m));
    }
    using R = game::GameResult;
    round.records.emplace(initial, vector<Move>(g.moves().begin() + opening, g.moves().end()));
    round.white += g.result() == R::WHITE_WIN;
    round.draw += g.result() == R::DRAW;
    round.mates += g.termination() == game::Termination::CHECKMATE;
    round.repeats += g.termination() == game::Termination::THREEFOLD;
    int left = rows.size();
    for (auto &entry : rows) {
        auto &t = entry.second.labels[0];
        t.left = left--;
        t.result = g.result() == R::DRAW ? 1 : ((g.result() == R::WHITE_WIN) == bool(t.result) ? 0 : 2);
        round.add(move(entry.first), move(entry.second));
    }
}
// 독립된 시드와 같은 시작 국면으로 선후를 교환한다. 중단한 쌍은 집계하지 않는다.
game::SprtState compare(const Fast &candidate, const Fast &champion, uint64_t seed, int plies,
                        Clock::time_point deadline, int pairs = 80) {
    game::SprtState stat;
    stat.elo1 = 40;
    for (int pair = 0; pair < pairs; pair++) {
        auto next = stat;
        for (int side = 0; side < 2; side++) {
            if (Clock::now() >= deadline)
                return stat;
            util::Rng opening(seed + pair);
            game::Game g;
            startGame(g, opening, pair % 2 == 0, plies);
            for (int i = 0; i < 300 && !g.over(); i++) {
                if (Clock::now() >= deadline)
                    return stat;
                auto &p = g.pos();
                auto moves = legal(p);
                const auto &f = (p.side_to_move() == WHITE) == (side == 0) ? candidate : champion;
                Survey survey(p, f, moves);
                require(g.play(moves[survey.mate >= 0 ? survey.mate : survey.best]));
            }
            if (!g.over() || g.result() == game::GameResult::DRAW)
                ++next.d;
            else if ((g.result() == game::GameResult::WHITE_WIN) == (side == 0))
                ++next.w;
            else
                ++next.l;
        }
        stat = next;
        if (stat.games() >= 20 && stat.decide())
            break;
    }
    return stat;
}
struct Node {
    int visits = 0;
    W sum{};
    vector<Move> moves;
    vector<float> prior;
    vector<Node> children;
    int mate = -1;
    W record(W a) {
        visits++;
        for (int i = 0; i < 3; i++)
            sum[i] += a[i];
        return a;
    }
    W mean() const {
        W a = sum;
        for (auto &x : a)
            x /= visits;
        return a;
    }
};
// Tricky를 탐색 보너스로 사용한다. 기권 신호는 증명으로 취급하지 않는다.
vector<float> priors(const Output &y, const vector<Move> &moves) {
    auto a = policy(y.data(), moves);
    float total = 0;
    for (size_t i = 0; i < a.size(); i++) {
        a[i] = (a[i] + .05f / a.size()) * (1 + sig(logit(y.data(), moves[i], 5 + M)));
        total += a[i];
    }
    for (auto &x : a)
        x /= total;
    return a;
}
W rollout(Position &p, const Fast &net, mt19937 &rng, int depth, Node *leaf = nullptr) {
    W a;
    if (terminal(p, a))
        return a;
    auto y = net.eval(encode(p));
    a = wdl(y.data());
    if (!depth)
        return a;
    auto moves = legal(p);
    Survey q(p, net, moves);
    auto prob = priors(y, moves);
    if (leaf) {
        leaf->moves = moves;
        leaf->prior = prob;
        leaf->mate = q.mate;
        leaf->children.resize(moves.size());
    }
    float explore = .1f + .25f * sig(y[3]) + .2f * sig(y[4]);
    int i = q.mate >= 0                            ? q.mate
            : bernoulli_distribution(explore)(rng) ? discrete_distribution<int>(prob.begin(), prob.end())(rng)
                                                   : q.best;
    StateInfo st;
    p.do_move(moves[i], st);
    auto b = flip(rollout(p, net, rng, depth - 1));
    p.undo_move(moves[i]);
    return b;
}
W simulate(Node &n, Position &p, const Fast &net, mt19937 &rng, int depth = 0) {
    W a;
    if (terminal(p, a))
        return n.record(a);
    if (depth == 96)
        return n.record(rollout(p, net, rng, 0));
    if (!n.visits)
        return n.record(rollout(p, net, rng, 2, &n));
    if (n.mate >= 0)
        return n.record({1, 0, 0});
    float hi = -1;
    int i = 0;
    for (size_t k = 0; k < n.moves.size(); k++) {
        auto &child = n.children[k];
        float score = (child.visits ? (child.sum[2] + .5f * child.sum[1]) / child.visits : .5f) +
                      1.5f * n.prior[k] * sqrt(float(n.visits)) / (1 + child.visits);
        if (score > hi) {
            hi = score;
            i = int(k);
        }
    }
    StateInfo st;
    p.do_move(n.moves[i], st);
    a = flip(simulate(n.children[i], p, net, rng, depth + 1));
    p.undo_move(n.moves[i]);
    return n.record(a);
}
Move search(Position &p, const Fast &net, int budget) {
    require(budget >= 2);
    mt19937 rng(121);
    Node root;
    for (int j = 0; j < budget && root.mate < 0; j++)
        simulate(root, p, net, rng);
    if (root.moves.empty())
        return MOVE_NONE;
    if (root.mate >= 0)
        return root.moves[root.mate];
    vector<W> values;
    vector<Move> tied;
    int visits = 0;
    for (size_t i = 0; i < root.moves.size(); i++) {
        const auto &child = root.children[i];
        if (!child.visits || child.visits < visits)
            continue;
        if (child.visits > visits) {
            visits = child.visits;
            values.clear();
            tied.clear();
        }
        values.push_back(flip(child.mean()));
        tied.push_back(root.moves[i]);
    }
    return tied.at(bestIndex(values));
}
void bench(const Net &n) {
    Fast net(n);
    game::Game g;
    auto &pos = g.pos();
    vector<Input> inputs;
    for (auto e : MoveList<LEGAL>(pos)) {
        StateInfo st;
        pos.do_move(e.move, st);
        inputs.push_back(encode(pos));
        pos.undo_move(e.move);
    }
    for (bool quant : {false, true, true, false}) {
        auto start = chrono::steady_clock::now();
        double sum = 0;
        float err = 0;
        for (int i = 0; i < 10000; i++)
            for (auto &x : inputs)
                sum += wdl(net.eval(x, false, quant).data())[0];
        double ms = chrono::duration<double, milli>(chrono::steady_clock::now() - start).count();
        for (auto &x : inputs) {
            auto a = wdl(net.eval(x, false, false).data()), b = wdl(net.eval(x, false, true).data());
            for (int i = 0; i < 3; i++)
                err = max(err, abs(a[i] - b[i]));
        }
        cout << (quant ? "INT8" : "FP32") << " ms=" << ms << " sum=" << sum << " max_wdl_error=" << err
             << endl;
    }
}
void test() {
    require(bestIndex({{.10f, .30f, .60f}, {.02f, .50f, .48f}}) == 1);
    require(bestIndex({{.05f, .9f, .05f}, {.60f, .1f, .30f}}) == 1);
    require(bestIndex({{.4f, .2f, .4f}, {.01f, .98f, .01f}}) == 0);
    require(bestIndex({{.4f, .1f, .5f}, {.3f, .5f, .2f}, {.1f, .8f, .1f}}) == 2);
    require(abs(randomRate(.5) - sqrt(.02)) < 1e-6 && randomRate(2) == randomRate(1));
    require(randomRate(0) == 1 && abs(randomRate(1) - .02) < 1e-6);
    require(abs(rate(0) - .0005) < 1e-9 && abs(rate(6000) - .00005) < 1e-9 &&
            abs(rate(12000) - .00045) < 1e-9 && abs(rate(180000) - .000125) < 1e-9);
    Net n;
    Fast f(n);
    game::Game g;
    auto &p = g.pos();
    auto key = p.key();
    Sample s{encode(p), legal(p), {{}}};
    Output y{};
    int j = 5 + 64 + to_sq(s.moves[0]);
    Losses ls{};
    auto win = averaged(y.data(), s, ls);
    s.labels[0].result = 2;
    auto loss = averaged(y.data(), s, ls);
    require(win[j] < 0 && loss[j] > 0 && win[3] > 0 && loss[3] < 0);
    Round dup;
    auto duplicate = s;
    dup.add(identity(p), move(duplicate));
    duplicate = s;
    duplicate.labels[0] = Target{};
    dup.add(identity(p), move(duplicate));
    require(dup.data.size() == 1 && dup.peak == 2 && dup.raw == 2);
    const auto &mixed = dup.data.front();
    auto both = averaged(y.data(), mixed, ls);
    for (int i = 0; i < O; i++)
        require(abs(both[i] - (win[i] + loss[i]) / 2) < 1e-6);
    util::Rng setup(119);
    for (int i = 0; i < 32; i++) {
        game::Game random;
        startGame(random, setup, i % 2 == 0, 7);
        require(!random.over());
        if (i % 2 == 0)
            require(random.ply_count() == 7 && random.pos().side_to_move() == BLACK);
        else
            require(game::validate_position(random.pos(), game::RandomPosConfig{}, nullptr));
    }
    require(compare(f, f, 1, 3, Clock::now()).games() == 0);
    auto paired = compare(f, f, 1, 3, Clock::time_point::max(), 2);
    require(paired.games() == 4 && paired.w == paired.l);
    require(dolus::five::search(p, f, 12) != MOVE_NONE && key == p.key());
    require(g.start("7k/6p1/5KQ1/8/8/8/8/8 w - - 0 1"));
    auto moves = legal(p);
    Survey q(p, f, moves);
    mt19937 rng(42);
    require(q.mate >= 0 && q.select(rng, 1) == q.mate && dolus::five::search(p, f, 4) == moves[q.mate]);
    require(g.play(moves[q.mate]) && g.over());
    vector<Sample> batch(8, s);
    n.train(batch, 0, 8);
    Fast updated(n);
    auto raw = updated.eval(s.x, true, false), quant = updated.eval(s.x);
    float err = 0;
    for (int i = 0; i < O; i++)
        err = max(err, abs(raw[i] - quant[i]));
    Matrix x({1, I});
    for (int k : s.x)
        x(0, k) = 1;
    auto reference = n.forward(move(x));
    for (int i = 0; i < O; i++)
        require(abs(reference.value()(0, i) - raw[i]) < .0001f);
    require(err < .05f);
    nn::SparseBatch csr{{0, s.x.size()}, vector<size_t>(s.x.begin(), s.x.end()), {}};
    auto sparse = nn::sparse_forward(n.model, move(csr));
    for (int i = 0; i < O; i++)
        require(abs(sparse.value()(0, i) - raw[i]) < 1e-4);
    cout << "OK max_logit_error=" << err << endl;
}
} // namespace dolus::five
int main(int argc, char **argv) try {
    using namespace dolus::five;
    dolus::core::init();
    if (argc == 2 && string(argv[1]) == "test") {
        test();
        return 0;
    }
    if (argc < 3)
        throw runtime_error("test | bench FILE | (timed FILE seconds | train FILE rounds) [anneal_games] "
                            "[games_per_round] [opening_plies] [sprt_games] | search "
                            "FILE simulations [FEN]");
    Net net;
    string path = argv[2];
    bool exists = bool(ifstream(path));
    if (exists)
        net.checkpoint(path, false);
    if (string(argv[1]) == "bench") {
        require(exists);
        bench(net);
        return 0;
    }
    if (string(argv[1]) == "search") {
        require(exists && argc >= 4);
        dolus::game::Game g;
        if (argc > 4)
            require(g.start(argv[4]));
        auto m = search(g.pos(), Fast(net), stoi(argv[3]));
        cout << (m == MOVE_NONE ? "0000" : dolus::game::to_uci(m)) << endl;
        return 0;
    }
    const bool timed = string(argv[1]) == "timed";
    require((timed || string(argv[1]) == "train") && argc >= 4 && argc <= 8);
    int rounds = stoi(argv[3]), horizon = argc > 4 ? stoi(argv[4]) : 50000;
    int perRound = argc > 5 ? stoi(argv[5]) : 100, plies = argc > 6 ? stoi(argv[6]) : 8;
    int interval = argc > 7 ? stoi(argv[7]) : 10000;
    require(rounds > 0 && horizon > 0 && perRound > 0 && perRound % 2 == 0 && plies >= 0 && plies <= 128 &&
            interval >= 0);
    string bestPath = path + ".best";
    if (!exists && ifstream(bestPath))
        throw runtime_error("기존 최고 모델 파일과 겹칩니다. 새 경로를 사용하세요.");
    if (!ifstream(bestPath))
        net.checkpoint(bestPath, true);
    auto begin = Clock::now(), nextSave = begin;
    auto end = timed ? begin + chrono::seconds(rounds) : Clock::time_point::max();
    double spent = 0;
    while (timed ? Clock::now() < end : rounds-- > 0) {
        auto start = Clock::now();
        Round r;
        auto previous = net.games;
        mt19937 rng(121 + net.games);
        {
            Fast fast(net);
            for (int i = 0; i < perRound; i++)
                collect(fast, rng, randomRate(double(net.games++) / horizon), r, i % 2 == 0, plies);
        }
        r.index.clear();
        auto collected = secondsSince(start);
        auto training = Clock::now();
        auto &data = r.data;
        shuffle(data.begin(), data.end(), rng);
        net.losses = {};
        for (size_t i = 0; i < data.size(); i += 64)
            net.train(data, i, min(size_t(64), data.size() - i));
        double trained = secondsSince(training);
        bool due = interval && previous / interval != net.games / interval;
        if (!timed || Clock::now() >= nextSave || due) {
            net.checkpoint(path, true);
            nextSave = Clock::now() + chrono::minutes(1);
        }
        cout << "games=" << net.games << " round_games=" << perRound << " positions=" << r.raw
             << " unique=" << data.size() << " unique_games=" << r.records.size() << " max_count=" << r.peak
             << " starts=" << r.starts.size() << " chess960=" << r.chess
             << " random_pos=" << perRound - r.chess << " white=" << r.white << " draw=" << r.draw
             << " black=" << perRound - r.white - r.draw << " mates=" << r.mates
             << " repetitions=" << r.repeats << " avg_plies=" << double(r.raw) / perRound
             << " steps=" << net.step << " lr=" << rate(net.step)
             << " random=" << randomRate(double(net.games) / horizon)
             << " quant_wdl_error=" << r.error / r.checks
             << " quant_move_diff=" << double(r.disagree) / r.checks << " collect_s=" << collected
             << " train_s=" << trained;
        const char *names[] = {"wdl", "policy", "resign", "tricky", "progress"};
        for (int i = 0; i < 5; i++)
            cout << " loss_" << names[i] << "=" << net.losses[i] / data.size();
        cout << endl;
        // 매 실행 경과 시간의 2% 이내에서 평가한다. 한 번에 최대 30초.
        double credit = min(30., .02 * secondsSince(begin) - spent);
        if (due && credit > 0 && Clock::now() < end) {
            auto t = Clock::now();
            auto limit =
                min(end, t + chrono::duration_cast<Clock::duration>(chrono::duration<double>(credit)));
            Net best;
            best.checkpoint(bestPath, false);
            auto st = compare(Fast(net), Fast(best), 0xcafe00000000ULL + net.games * 100, plies, limit);
            int decision = st.games() >= 20 ? st.decide() : 0;
            if (decision > 0)
                net.checkpoint(bestPath, true);
            spent += secondsSince(t);
            cout << "sprt_at=" << net.games << " against=" << best.games << " w=" << st.w << " d=" << st.d
                 << " l=" << st.l << " llr=" << st.llr() << " decision=" << decision
                 << " best_games=" << (decision > 0 ? net.games : best.games) << " eval_s=" << secondsSince(t)
                 << " eval_total_s=" << spent << endl;
        }
    }
    if (timed)
        net.checkpoint(path, true);
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
