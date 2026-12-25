// Assemble all 50,257 next-token columns from a prefix alone. This is
// slower than extract.cpp and independently exercises the probability model.
#include "counts.hpp"

namespace field {
void predict(const std::vector<Id> &prefix, Counts &counts, Offset n, std::ostream &out) {
    std::vector<float> dense(H * P * V);
    auto at = [&](int k, int j, Id word) -> float & { return dense[(k * P + j) * V + word]; };
    const int len = static_cast<int>(std::min(prefix.size(), size_t(W)));
    auto end = prefix.end();
    Grid grid{};
    for (int k = 0; k < H && k <= len; ++k) {
        Span s{0, n};
        for (int d = 0; d < k && s.size(); ++d)
            s = counts.branch(s, d).get(*(end - k + d)).span;
        const auto &b = counts.branch(s, k);
        // emit() features are properties of the marginal, independent of w.
        auto *x = grid[k].data();
        float pair[2]{};
        b.raw.emit(0, x, pair);
        b.continuation.emit(0, x + 6, pair);
        for (const auto &ch : b.children) {
            b.raw.emit(ch.span.size(), x, pair);
            at(k, 0, ch.id) = pair[0];
            at(k, 1, ch.id) = pair[1];
            b.continuation.emit(ch.left, x + 6, pair);
            at(k, 2, ch.id) = pair[0];
            at(k, 3, ch.id) = pair[1];
        }
        Local local;
        std::vector<double> decayed(V);
        for (int lag = 1; lag + k <= len; ++lag) {
            if (!std::equal(end - k, end, end - lag - k))
                continue;
            const auto word = *(end - lag);
            const double a = std::exp2(-double(lag) / 64);
            local.add(word, lag, a, 0);
            decayed[word] += a;
        }
        for (auto w : local.touched) {
            at(k, 4, w) = double(local.count[w]) / local.total;
            at(k, 5, w) = decayed[w] / local.mass;
        }
        local.emit(grid[k], 0);
    }
    for (const auto &cell : grid)
        out.write(reinterpret_cast<const char *>(cell.data()), F * sizeof(float));
    out.write(reinterpret_cast<const char *>(dense.data()), dense.size() * sizeof(float));
}
} // namespace field

int main(int argc, char **argv) try {
    using namespace field;
    if (argc < 5 || argc % 2 == 0)
        throw std::runtime_error(
            "usage: predict memory.u16 memory.idx prefix.u16 output.f32 [...]");
    Memory mem{corpus(argv[1]), load<Offset>(argv[2])};
    mem.verify();
    Counts counts(mem);
    for (int i = 3; i < argc; i += 2) {
        auto q = corpus(argv[i]);
        std::ofstream out(argv[i + 1], std::ios::binary);
        predict(q, counts, static_cast<Offset>(mem.ids.size()), out);
        out.close();
        if (!out)
            throw std::runtime_error("cannot write distributions");
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
