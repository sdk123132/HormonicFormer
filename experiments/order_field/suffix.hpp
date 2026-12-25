// An in-memory, bounded-prefix suffix index for a fixed training stream.
// For K context tokens, only the first K+1 tokens of each suffix matter.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace field {
using Id = std::uint16_t;
using Offset = std::uint32_t;
constexpr int V = 50257;
constexpr int K = 7;

template <class T> std::vector<T> load(const std::string &path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f)
        throw std::runtime_error("cannot open " + path);
    const auto n = static_cast<std::streamoff>(f.tellg());
    if (n <= 0 || n % sizeof(T) || n / sizeof(T) >= UINT32_MAX)
        throw std::runtime_error("invalid input length " + path);
    f.seekg(0);
    std::vector<T> out(n / sizeof(T));
    if (!f.read(reinterpret_cast<char *>(out.data()), n))
        throw std::runtime_error("short read " + path);
    return out;
}

inline std::vector<Id> corpus(const std::string &path) {
    if (std::uint16_t e = 1; *reinterpret_cast<unsigned char *>(&e) != 1)
        throw std::runtime_error("expected little-endian host");
    auto ids = load<Id>(path);
    if (*std::max_element(ids.begin(), ids.end()) >= V)
        throw std::runtime_error("token out of range");
    return ids;
}

struct Span {
    Offset begin = 0, end = 0;
    Offset size() const { return end - begin; }
};

struct Memory {
    std::vector<Id> ids;
    std::vector<Offset> pos;

    int at(Offset p, int delta) const {
        const auto i = std::int64_t(p) + delta;
        return i < 0 || i >= std::int64_t(ids.size()) ? -1 : ids[i];
    }

    bool less(Offset a, Offset b, int d) const {
        for (; d <= K; ++d) {
            const int x = at(a, d), y = at(b, d);
            if (x != y)
                return x < y;
            if (x < 0)
                return false;
        }
        return false;
    }

    void build() {
        pos.resize(ids.size());
        std::iota(pos.begin(), pos.end(), 0u);
        std::vector<Offset> count(V + 1), write(V + 1);
        auto visit = [&](auto &&dfs, Span s, int depth) -> void {
            if (s.size() < 2 || depth > K)
                return;
            auto first = pos.begin() + s.begin;
            auto last = pos.begin() + s.end;
            if (s.size() <= 384) {
                std::sort(first, last, [&](Offset a, Offset b) { return less(a, b, depth); });
                return;
            }
            // In-place American flag sort for large buckets. Recurse only into
            // occupied children. The 0 sentinel marks a suffix that ends here.
            auto key = [&](Offset i) { return at(pos[i], depth) + 1; };
            std::vector<int> present;
            for (auto i = s.begin; i < s.end; ++i) {
                int k = key(i);
                if (count[k]++ == 0)
                    present.push_back(k);
            }
            std::sort(present.begin(), present.end());
            std::vector<Span> children;
            Offset start = s.begin;
            for (int k : present) {
                write[k] = start;
                children.push_back({start, start + count[k]});
                start += count[k];
                count[k] = 0;
            }
            for (size_t j = 0; j < present.size(); ++j) {
                int k = present[j];
                while (write[k] < children[j].end) {
                    const auto p = write[k];
                    int dest = key(p);
                    std::swap(pos[p], pos[write[dest]++]);
                }
            }
            for (size_t j = 0; j < present.size(); ++j) {
                if (depth == 0 && j % 5000 == 0)
                    std::cerr << "prefix bucket " << j << "/" << present.size() << "\n";
                if (present[j] != 0)
                    dfs(dfs, children[j], depth + 1);
            }
        };
        visit(visit, {0, static_cast<Offset>(pos.size())}, 0);
    }

    void verify() const {
        if (pos.size() != ids.size())
            throw std::runtime_error("index length mismatch");
        std::vector<bool> used(pos.size());
        for (size_t i = 0; i < pos.size(); ++i) {
            if (pos[i] >= pos.size() || used[pos[i]] || (i && less(pos[i], pos[i - 1], 0)))
                throw std::runtime_error("not a sorted suffix permutation");
            used[pos[i]] = true;
        }
    }
};
} // namespace field
