// Stream three-placement predecessor recipes into two conservative membership tables.
#define main reverse_database_entry
#include "reverse_pc.cpp"
#undef main

namespace {

constexpr Key magic = UINT64_C(0x5154524953463031);

Key mix_board(Key value) {
    value ^= value >> 30;
    value *= UINT64_C(0xbf58476d1ce4e5b9);
    value ^= value >> 27;
    value *= UINT64_C(0x94d049bb133111eb);
    return value ^ (value >> 31);
}

Key rotate(Key value, unsigned n) {
    return (value << n) | (value >> ((64 - n) & 63));
}

bool compact_rows(Key board) {
    for (; board; board >>= cols)
        if (!(board & full)) return false;
    return true;
}

void make_stream(const std::string& boards, const std::string& words, int height,
                 int bits, const std::filesystem::path& output,
                 const std::filesystem::path& candidates) {
    if (height < 4 || height > 6 || bits < 1 || bits > 26 ||
        std::filesystem::exists(output) ||
        (!candidates.empty() && std::filesystem::exists(candidates))) throw std::runtime_error("Invalid settings or output exists");
    std::ifstream data(boards, std::ios::binary), recipes(words, std::ios::binary);
    if (!data || !recipes) throw std::runtime_error("Input could not be opened");
    const auto shapes = placements(height);
    const auto candidate_sets = patterns(shapes, height);
    const Key slots = Key{1} << bits;
    std::vector<Key> table(2 * slots);
    std::vector<Key> typed_boards;
    std::uint64_t predecessors = 0, arcs = 0;
    std::array<unsigned char, 12> record;
    while (data.read(reinterpret_cast<char*>(record.data()), record.size())) {
        const int depth = record[8];
        constexpr std::array<int, 4> lengths{0, 1, 7, 43};
        if (depth < 1 || depth > 3) throw std::runtime_error("Invalid layer");
        std::array<unsigned char, 43> raw{};
        if (!recipes.read(reinterpret_cast<char*>(raw.data()), lengths[depth]))
            throw std::runtime_error("Truncated recipes");
        if (depth != 2) continue;
        Key successor = 0;
        for (int i = 0; i < 8; ++i) successor |= Key{record[i]} << (8 * i);
        int room = height - board_height(successor);
        if (room < 0) continue;
        ++predecessors;
        Key encoded = 0;
        for (int i = 0; i < 49; ++i)
            if ((raw[i / 8] >> (i % 8)) & 1) encoded |= Key{1} << ((7 * i) & 63);
        for (const auto& pattern : candidate_sets) {
            if (pattern.clears > room) continue;
            const Key expanded = insert_rows(successor, pattern.mask, height);
            for (const auto* piece : pattern.candidates) {
                if ((expanded & piece->cells) != piece->cells) continue;
                const Key board = expanded ^ piece->cells;
                if (!board || (!piece->floor && !(board & (piece->cells >> cols))) ||
                    !compact_rows(board)) continue;
                if (piece->piece != t_piece &&
                    warm_credit(board, successor, *piece, pattern.clears, false) < 0)
                    continue;
                const Key h = mix_board(board);
                table[h & (slots - 1)] |= rotate(encoded, ((h >> 24) + piece->piece) & 63);
                table[slots + ((h >> 32) & (slots - 1))] |=
                    rotate(encoded, ((h >> 56) + piece->piece) & 63);
                if (!candidates.empty()) typed_boards.push_back((board << 3) | piece->piece);
                ++arcs;
            }
        }
    }
    if (!data.eof() || data.gcount() || recipes.peek() != std::char_traits<char>::eof())
        throw std::runtime_error("Misaligned input rows or recipes");
    if (!candidates.empty()) {
        std::sort(typed_boards.begin(), typed_boards.end());
        std::ofstream next(candidates, std::ios::binary);
        next.exceptions(std::ios::badbit | std::ios::failbit);
        std::size_t i = 0, count = 0;
        while (i < typed_boards.size()) {
            Key board = typed_boards[i] >> 3;
            unsigned char first = 0;
            do { first |= 1u << (typed_boards[i++] & 7); }
            while (i < typed_boards.size() && (typed_boards[i] >> 3) == board);
            next.write(reinterpret_cast<const char*>(&board), sizeof(board));
            next.put(static_cast<char>(first));
            ++count;
        }
        next.close();
        std::cout << "distinct predecessor boards=" << count << '\n';
    }
    const std::array<Key,4> header{magic, Key(height), Key(bits), arcs};
    auto temp = output;
    temp += ".tmp";
    if (std::filesystem::exists(temp)) throw std::runtime_error("Temporary output exists");
    std::ofstream out(temp, std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.write(reinterpret_cast<const char*>(header.data()), sizeof(header));
    out.write(reinterpret_cast<const char*>(table.data()), table.size()*sizeof(Key));
    out.close();
    std::filesystem::create_hard_link(temp, output);
    std::filesystem::remove(temp);
    std::cout << "suffix boards=" << predecessors << " geometric arcs=" << arcs
              << " table bytes=" << table.size()*sizeof(Key) << '\n';
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 6 && argc != 7) {
        std::cerr << "Usage: terminal_index_stream BOARDS RECIPES HEIGHT BITS OUTPUT [CANDIDATES]\n";
        return 1;
    }
    try {
        make_stream(argv[1], argv[2], std::stoi(argv[3]), std::stoi(argv[4]), argv[5],
                    argc == 7 ? argv[6] : "");
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
