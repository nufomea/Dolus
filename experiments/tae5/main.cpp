// Dolus TAE 실험. 기존 엔진과 별도로 빌드한다.
#include <neurocore/nn.hpp>
#include "../../src/game/game.h"
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <chrono>
#ifdef __AVX2__
#include <immintrin.h>
#endif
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
    return pow(.01, clamp(t, 0., 1.));
}
float rate(int64_t t, double high = .0005, double mid = .000125, double low = .00005, double decay = .9,
           int cycle = 12000) {
    require(cycle >= 2 && high >= mid && mid >= low && low > 0 && decay > 0 && decay <= 1);
    auto peak = [&](int64_t n) { return max(mid, high * pow(decay, n)); };
    int k = t % cycle, h = cycle / 2;
    return low + ((k < h ? peak(t / cycle) : peak(t / cycle + 1)) - low) * .5 *
                     (1 + cos(acos(-1.) * (k < h ? double(k) / h : 1. + double(k - h) / (cycle - h))));
}
struct Sample {
    Input x;
    vector<Move> moves;
    int pick = 0, result = 0, left = 0;
    float swing = 0;
};
vector<float> policy(const float *y, const vector<Move> &moves) {
    vector<float> a;
    for (auto m : moves)
        a.push_back(logit(y, m, 5));
    normalize(a);
    return a;
}
// 승패가 확정된 대국에서만 호출. 패배 CE의 부호를 뒤집지 않고 -log(1-p)를 사용한다.
Output gradient(const float *y, const Sample &s) {
    Output g{};
    auto a = wdl(y);
    for (int i = 0; i < 3; i++)
        g[i] = a[i] - (i == s.result);
    float remaining = float(s.left) / (100.f + s.left);
    g[3] = .1f * (sig(y[3]) - (s.result == 2)) * (s.result == 0 ? 10.f : s.result == 2 ? 1 + remaining : 1.f);
    g[4] = .2f * (sig(y[4]) - remaining);
    auto m = s.moves[s.pick];
    for (int j : indices(m))
        g[5 + M + j] += .2f * (sig(logit(y, m, 5 + M)) - s.swing);
    if (s.result != 1 && s.moves.size() > 1) {
        auto p = policy(y, s.moves);
        vector<float> other;
        if (s.result == 2) {
            for (auto mv : s.moves)
                other.push_back(logit(y, mv, 5));
            other[s.pick] = -numeric_limits<float>::infinity();
            normalize(other);
        }
        for (size_t i = 0; i < p.size(); i++) {
            float d = s.result == 0 ? p[i] - (int(i) == s.pick) : p[s.pick] * ((int(i) == s.pick) - other[i]);
            for (int j : indices(s.moves[i]))
                g[5 + j] += d;
        }
    }
    return g;
}
struct Net {
    vector<V> p;
    vector<float> m, v;
    int64_t step = 0, games = 0;
    Net() {
        nn::Sequential model(42);
        model.linear(I, H)
            .activation(nn::Activation::ReLU)
            .linear(H, K)
            .activation(nn::Activation::ReLU)
            .linear(K, O);
        p = model.parameters();
        m.resize(I * H + H + H * K + K + K * O + O);
        v = m;
    }
    V forward(Matrix x) const {
        auto h1 = nn::activate(nn::matmul(V(move(x)), p[0]) + p[1], nn::Activation::ReLU);
        auto h2 = nn::activate(nn::matmul(h1, p[2]) + p[3], nn::Activation::ReLU);
        return nn::matmul(h2, p[4]) + p[5];
    }
    void train(const vector<Sample> &data, size_t start, size_t n) {
        Matrix x({n, I});
        for (size_t i = 0; i < n; i++)
            for (int k : data[start + i].x)
                x(i, k) = 1;
        V y = forward(move(x));
        V loss(Matrix({1, 1}), {y}, [&](const V &z) {
            for (size_t i = 0; i < n; i++) {
                auto g = gradient(z.input(0).value().data() + i * O, data[start + i]);
                for (int j = 0; j < O; j++)
                    z.input(0).accumulate(i * O + j, g[j] / n);
            }
        });
        loss.backward();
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
        uint64_t id = 0x5441453500020001ULL;
        io(&id, 1);
        if (id != 0x5441453500020001ULL)
            throw runtime_error("256/128 체크포인트가 필요합니다. 새 파일명을 사용하세요.");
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
        f.close();
        if (save)
            require(rename((path + ".tmp").c_str(), path.c_str()) == 0);
    }
};
// 희소 입력의 활성 행만 더한다. 출력층은 요청한 헤드만 계산한다.
struct Fast {
    const Net &net;
    vector<int8_t> w;
    float scale = 1e-9f;
    array<int16_t, H> bias{};
    array<float, K> scales{};
    vector<int16_t> second;
    Fast(const Net &n) : net(n), w(I * H), second(K * H) {
        auto a = n.p[0].value().data();
        for (int i = 0; i < I * H; i++)
            scale = max(scale, abs(a[i]) / 127);
        for (int j = 0; j < H; j++)
            scale = max(scale, abs(n.p[1].value().data()[j]) / 16384);
        for (int j = 0; j < H; j++)
            bias[j] = int16_t(round(n.p[1].value().data()[j] / scale));
        for (int i = 0; i < I * H; i++)
            w[i] = int8_t(round(a[i] / scale));
        // 두 번째 층은 출력별로 양자화하고 연속 내적을 위해 전치한다.
        auto b = n.p[2].value().data();
        for (int k = 0; k < K; k++) {
            float factor = 1e-9f;
            for (int j = 0; j < H; j++)
                factor = max(factor, abs(b[j * K + k]) / 127);
            scales[k] = factor * scale;
            for (int j = 0; j < H; j++)
                second[k * H + j] = int16_t(round(b[j * K + k] / factor));
        }
    }
    Output eval(const Input &x, bool full = true, bool quant = true) const {
        auto &p = net.p;
        array<float, K> h{};
        copy_n(p[3].value().data(), K, h.data());
        if (quant) {
            auto sum = bias;
#ifdef __AVX2__
            static_assert(H % 64 == 0);
            for (int offset = 0; offset < H; offset += 64) {
                __m256i acc[4];
                for (int j = 0; j < 4; j++)
                    acc[j] =
                        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bias.data() + offset + 16 * j));
                for (int i : x) {
                    auto row = w.data() + i * H + offset;
                    for (int j = 0; j < 4; j++) {
                        auto a = _mm_loadu_si128(reinterpret_cast<const __m128i *>(row + 16 * j));
                        acc[j] = _mm256_add_epi16(acc[j], _mm256_cvtepi8_epi16(a));
                    }
                }
                for (int j = 0; j < 4; j++)
                    _mm256_storeu_si256(reinterpret_cast<__m256i *>(sum.data() + offset + 16 * j),
                                        _mm256_max_epi16(acc[j], _mm256_setzero_si256()));
            }
#else
            for (int i : x)
                for (int j = 0; j < H; j++)
                    sum[j] += w[i * H + j];
            for (auto &u : sum)
                u = max<int16_t>(0, u);
#endif
            // 활성 입력 최대 72개. (16384+72*127)*127*256은 int32 범위다.
            for (int k = 0; k < K; k++) {
                int32_t dot = 0;
                for (int j = 0; j < H; j++)
                    dot += sum[j] * second[k * H + j];
                h[k] += dot * scales[k];
            }
        } else {
            array<float, H> first{};
            for (int i : x)
                for (int j = 0; j < H; j++)
                    first[j] += p[0].value().data()[i * H + j];
            for (int j = 0; j < H; j++) {
                float u = max(0.f, first[j] + p[1].value().data()[j]);
                if (u)
                    for (int k = 0; k < K; k++)
                        h[k] += u * p[2].value().data()[j * K + k];
            }
        }
        Output y{};
        int width = full ? O : 3;
        copy_n(p[5].value().data(), width, y.data());
        for (int j = 0; j < K; j++) {
            float u = max(0.f, h[j]);
            if (u)
                for (int k = 0; k < width; k++)
                    y[k] += u * p[4].value().data()[j * O + k];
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
void collect(const Fast &net, mt19937 &rng, float epsilon, vector<Sample> &data) {
    game::Game g;
    size_t start = data.size();
    while (!g.over()) {
        auto &p = g.pos();
        Sample s{encode(p), legal(p)};
        Survey q(p, net, s.moves);
        s.pick = q.select(rng, epsilon);
        s.swing = abs(q.values[s.pick][0] - wdl(net.eval(s.x, false).data())[0]) >= .20f;
        require(g.play(s.moves[s.pick]));
        data.push_back(move(s));
    }
    using R = game::GameResult;
    for (size_t i = start; i < data.size(); i++) {
        auto &s = data[i];
        s.left = int(data.size() - i);
        s.result =
            g.result() == R::DRAW ? 1 : ((g.result() == R::WHITE_WIN) == ((i - start) % 2 == 0) ? 0 : 2);
    }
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
    require(abs(randomRate(.5) - .1) < 1e-6 && randomRate(2) == randomRate(1));
    require(randomRate(0) == 1 && abs(randomRate(1) - .01) < 1e-6);
    require(abs(rate(0) - .0005) < 1e-9 && abs(rate(6000) - .00005) < 1e-9 &&
            abs(rate(12000) - .00045) < 1e-9 && abs(rate(180000) - .000125) < 1e-9);
    Net n;
    Fast f(n);
    game::Game g;
    auto &p = g.pos();
    auto key = p.key();
    Sample s{encode(p), legal(p)};
    Output y{};
    int j = 5 + 64 + to_sq(s.moves[0]);
    auto win = gradient(y.data(), s);
    s.result = 2;
    auto loss = gradient(y.data(), s);
    require(win[j] < 0 && loss[j] > 0 && win[3] > 0 && loss[3] < 0);
    require(search(p, f, 12) != MOVE_NONE && key == p.key());
    require(g.start("7k/6p1/5KQ1/8/8/8/8/8 w - - 0 1"));
    auto moves = legal(p);
    Survey q(p, f, moves);
    mt19937 rng(42);
    require(q.mate >= 0 && q.select(rng, 1) == q.mate && search(p, f, 4) == moves[q.mate]);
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
        throw runtime_error("test | bench FILE | timed FILE seconds | train FILE rounds [anneal_games] [games_per_round] | search "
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
    require((timed && argc == 4) || (string(argv[1]) == "train" && argc >= 4));
    int rounds = stoi(argv[3]), horizon = argc > 4 ? stoi(argv[4]) : 256;
    int perRound = argc > 5 ? stoi(argv[5]) : 100;
    require(perRound > 0);
    require(rounds > 0 && horizon > 0);
    // 시간 모드에서는 마지막 라운드의 학습과 원자적 저장까지 완료한다.
    const auto end = chrono::steady_clock::now() + chrono::seconds(rounds);
    auto nextSave = chrono::steady_clock::now();
    while (timed ? chrono::steady_clock::now() < end : rounds-- > 0) {
        vector<Sample> data;
        mt19937 rng(121 + net.games);
        {
            Fast fast(net);
            for (int i = 0; i < perRound; i++)
                collect(fast, rng, randomRate(double(net.games++) / horizon), data);
        }
        shuffle(data.begin(), data.end(), rng);
        for (size_t i = 0; i < data.size(); i += 64)
            net.train(data, i, min(size_t(64), data.size() - i));
        // 장시간 실행에서는 매 라운드 수 MB씩 디스크에 쓰지 않는다.
        if (!timed || chrono::steady_clock::now() >= nextSave) {
            net.checkpoint(path, true);
            nextSave = chrono::steady_clock::now() + chrono::minutes(1);
        }
        cout << "games=" << net.games << " round_games=" << perRound << " positions=" << data.size() << " steps=" << net.step
             << " lr=" << rate(net.step) << " random=" << randomRate(double(net.games) / horizon) << endl;
    }
    if (timed)
        net.checkpoint(path, true);
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
