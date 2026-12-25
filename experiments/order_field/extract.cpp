#include "counts.hpp"

int main(int argc, char **argv) try {
    using namespace field;
    if (argc < 5 || argc % 2 == 0)
        throw std::runtime_error(
            "usage: extract memory.u16 memory.idx query.u16 out.f32 [--block out.f32] [...]");
    Memory mem{corpus(argv[1]), load<Offset>(argv[2])};
    mem.verify();
    Counts counts(mem);
    static_assert(sizeof(Grid) == H * (F + P) * sizeof(float));
    for (int j = 3; j < argc; j += 2) {
        const bool block = std::string(argv[j]) == "--block";
        if (block && (j == 3 || std::string(argv[j - 2]) == "--block"))
            throw std::runtime_error("--block must follow a query pair");
        const auto q = corpus(argv[j - (block ? 2 : 0)]);
        if (q.size() < 2)
            throw std::runtime_error("empty evaluation");
        std::ofstream out(argv[j + 1], std::ios::binary);
        const size_t stride = block ? W : q.size();
        for (size_t start = 0; start + 1 < q.size(); start += stride) {
            std::vector<Id> view(q.begin() + start,
                                 q.begin() + std::min(q.size(), start + stride + 1));
            Predictor predictor(counts, static_cast<Offset>(mem.ids.size()));
            predictor.score(view, 0); // one primer. No prediction target is lost across windows.
            for (size_t i = 1; i < view.size(); ++i) {
                auto grid = predictor.score(view, i);
                out.write(reinterpret_cast<const char *>(grid.data()), sizeof(grid));
                if ((start + i) % 65536 == 0)
                    std::cerr << "emitted " << start + i << " of " << q.size() - 1 << "\n";
            }
        }
        out.close();
        if (!out)
            throw std::runtime_error("feature write failed");
        std::cout << argv[j + 1] << ": " << q.size() - 1 << " examples\n";
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
