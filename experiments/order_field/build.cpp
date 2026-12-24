#include "suffix.hpp"
int main(int argc, char **argv) try {
    if (argc != 3)
        throw std::runtime_error("usage: build memory.u16 memory.idx");
    field::Memory mem{field::corpus(argv[1]), {}};
    mem.build();
    mem.verify();
    std::ofstream out(argv[2], std::ios::binary);
    out.write(reinterpret_cast<const char *>(mem.pos.data()),
              mem.pos.size() * sizeof(field::Offset));
    out.close();
    if (!out)
        throw std::runtime_error("index write failed");
    std::cout << "verified " << mem.ids.size() << " suffixes, prefix length " << field::K + 1
              << "\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
