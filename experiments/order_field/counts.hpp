// Static continuations and a strict-prefix sliding cache.
#pragma once
#include "suffix.hpp"
#include <cmath>
#include <unordered_map>

namespace field {
constexpr int H = K + 1, W = 1024, F = 18, P = 6;
using Cell = std::array<float, F + P>;
using Grid = std::array<Cell, H>;

inline double discount(Offset n) {
    return !n ? 0 : n < 2 ? .70 : n < 3 ? 1.0 : 1.25;
}

struct Marginal {
    Offset total = 0, types = 0, once = 0, peak = 0;
    double sum_nlogn = 0, removed = 0;
    void add(Offset n) {
        total += n;
        types++;
        once += n == 1;
        peak = std::max(peak, n);
        removed += discount(n);
        sum_nlogn += n * std::log(double(n));
    }
    void emit(Offset n, float *features, float *p) const {
        if (!total)
            return;
        features[0] = std::log1p(double(total));
        features[1] = std::log1p(double(types));
        features[2] = double(peak) / total;
        features[3] = double(once) / types;
        features[4] = std::log(double(total)) - sum_nlogn / total;
        features[5] = removed / total;
        p[0] = double(n) / total;
        p[1] = (n - discount(n)) / (total - removed);
    }
};

struct Child {
    Span span;
    Id id;
    Offset left;
};
struct Branch {
    Marginal raw, continuation;
    std::vector<Child> children;
    Child get(Id target) const {
        auto it = std::lower_bound(children.begin(), children.end(), target,
                                   [](const Child &c, Id t) { return c.id < t; });
        if (it != children.end() && it->id == target)
            return *it;
        return {};
    }
};

class Counts {
    const Memory &mem;
    std::vector<unsigned> stamp = std::vector<unsigned>(V + 1);
    unsigned serial = 0;
    std::unordered_map<std::uint64_t, Branch> large;
    Branch scratch;

    // For each next token w after history h, count both its occurrences
    // and how many distinct symbols precede 'h w' in training. The left
    // boundary has its own symbol. A suffix ending in h has no next token.
    void summarize(Branch &b, Span s, int k) {
        b.raw = {};
        b.continuation = {};
        b.children.clear();
        Offset i = s.begin;
        while (i < s.end && mem.at(mem.pos[i], k) < 0)
            ++i;
        while (i < s.end) {
            const int w = mem.at(mem.pos[i], k);
            Offset first = i, l = 0;
            if (++serial == 0) {
                std::fill(stamp.begin(), stamp.end(), 0);
                ++serial;
            }
            do {
                auto &seen = stamp[mem.at(mem.pos[i], -1) + 1];
                if (seen != serial) {
                    seen = serial;
                    ++l;
                }
                ++i;
            } while (i < s.end && mem.at(mem.pos[i], k) == w);
            b.raw.add(i - first);
            b.continuation.add(l);
            b.children.push_back({{first, i}, static_cast<Id>(w), l});
        }
    }

  public:
    explicit Counts(const Memory &m) : mem(m) {}
    const Branch &branch(Span s, int k) {
        if (s.size() < 128) {
            summarize(scratch, s, k);
            return scratch;
        }
        // At fixed depth, a nonempty interval has one unique left edge.
        auto key = (std::uint64_t(k) << 32) | s.begin;
        auto [it, fresh] = large.try_emplace(key);
        if (fresh)
            summarize(it->second, s, k);
        return it->second;
    }
};

struct Local {
    std::vector<int> count = std::vector<int>(V);
    std::vector<Id> touched;
    int total = 0, peak = 0, nearest = 0;
    double mass = 0, matched = 0;
    void add(Id w, int lag, double a, Id target) {
        if (!count[w])
            touched.push_back(w);
        peak = std::max(peak, ++count[w]);
        if (!total++)
            nearest = lag;
        mass += a;
        if (w == target)
            matched += a;
    }
    void emit(Cell &c, Id target) {
        if (!total)
            return;
        c[12] = std::log1p(double(total));
        c[13] = std::log1p(double(touched.size()));
        c[14] = double(peak) / total;
        c[15] = std::log1p(double(nearest));
        c[16] = std::log1p(mass);
        c[17] = mass / total;
        c[F + 4] = double(count[target]) / total;
        c[F + 5] = matched / mass;
        for (auto w : touched)
            count[w] = 0;
        touched.clear();
        total = peak = nearest = 0;
        mass = matched = 0;
    }
};

class Predictor {
    Counts &counts;
    std::array<Span, H> spans{};
    std::array<Local, H> local{};
    std::array<double, W + 1> decay{};

  public:
    Predictor(Counts &c, Offset n) : counts(c) {
        spans[0] = {0, n};
        for (int i = 1; i <= W; ++i)
            decay[i] = std::exp2(-double(i) / 64);
    }

    // At i, spans[k] describes exactly q[i-k:i]. features depend on
    // q[:i] only. The six target likelihoods and next spans use q[i].
    Grid score(const std::vector<Id> &q, size_t i) {
        Grid out{};
        Id y = q.at(i);
        for (int k = K; k >= 0; --k) {
            Span next{};
            if (spans[k].size()) {
                const auto &b = counts.branch(spans[k], k);
                const auto child = b.get(y);
                next = child.span;
                auto p = out[k].data();
                b.raw.emit(next.size(), p, p + F);
                b.continuation.emit(child.left, p + 6, p + F + 2);
            }
            if (k < K)
                spans[k + 1] = next;
        }
        const int cap = int(std::min<size_t>(i, W));
        for (int lag = 1; lag <= cap; ++lag) {
            auto w = q[i - lag];
            local[0].add(w, lag, decay[lag], y);
            for (int k = 1; k <= K && lag + k <= cap; ++k) {
                if (q[i - k] != q[i - lag - k])
                    break;
                local[k].add(w, lag, decay[lag], y);
            }
        }
        for (int k = 0; k < H; ++k)
            local[k].emit(out[k], y);
        return out;
    }
};
} // namespace field
