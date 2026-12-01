// Generate a geometric low-board pattern database for perfect-clear suffixes.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

using Key = std::uint64_t;
constexpr int cols = 10;
constexpr int full = (1 << cols) - 1;
constexpr int max_height = 6;
constexpr int max_depth = 3;
constexpr int sequence_words = 6;
constexpr int t_piece = 5;

// Top-down orientation masks in I, J, L, O, S, T, Z order.
constexpr int shapes[7][4][4] = {
    {{0, 15, 0, 0}, {4, 4, 4, 4}, {0, 0, 15, 0}, {2, 2, 2, 2}},
    {{1, 7, 0, 0}, {6, 2, 2, 0}, {0, 7, 4, 0}, {2, 2, 3, 0}},
    {{4, 7, 0, 0}, {2, 2, 6, 0}, {0, 7, 1, 0}, {3, 2, 2, 0}},
    {{6, 6, 0, 0}, {6, 6, 0, 0}, {6, 6, 0, 0}, {6, 6, 0, 0}},
    {{6, 3, 0, 0}, {2, 6, 4, 0}, {0, 6, 3, 0}, {1, 3, 2, 0}},
    {{2, 7, 0, 0}, {2, 6, 2, 0}, {0, 7, 2, 0}, {2, 3, 2, 0}},
    {{3, 6, 0, 0}, {4, 6, 2, 0}, {0, 3, 6, 0}, {2, 3, 1, 0}},
};

struct Placement {
    Key cells = 0;
    Key corners = 0;
    Key front_corners = 0;
    unsigned rows = 0;
    unsigned char piece = 0;
    unsigned char wall_corners = 0;
    unsigned char wall_front_corners = 0;
    bool floor = false;
    bool left_wall = false;
    bool right_wall = false;
};

struct Entry {
    std::array<Key, sequence_words> recipes{};
    unsigned char credit = 0;
    unsigned char first_pieces = 0;
};

struct Record {
    Key board;
    unsigned char depth;
    unsigned char credit;
    unsigned char first_pieces;
    unsigned char recipe_count;
    std::uint32_t recipe_index;
};

struct Database {
    std::vector<Record> records;
    std::vector<std::array<Key, sequence_words>> recipes;
};

struct Options {
    int height = 4;
    int depth = 3;
    std::size_t max_states = 0;
    double seconds = 0;
    bool optimistic_t_kicks = false;
    bool require_full_t = false;
    std::filesystem::path output;
    std::filesystem::path recipe_output;
};

struct RowPattern {
    unsigned mask;
    int clears;
    std::vector<const Placement*> candidates;
};

int count(Key bits) {
    return __builtin_popcountll(bits);
}

Key cell(int x, int y) {
    return Key{1} << (cols * y + x);
}

std::vector<Placement> placements(int height) {
    std::vector<Placement> result;
    constexpr std::array<std::array<int, 2>, 4> corners{{{0,0}, {2,0}, {2,2}, {0,2}}};
    for (int piece = 0; piece < 7; ++piece) {
        std::unordered_set<Key> seen;
        for (int rotation = 0; rotation < 4; ++rotation) {
            const auto& shape = shapes[piece][rotation];
            int min_x = 4, min_y = 4, max_x = 0, max_y = 0;
            for (int y = 0; y < 4; ++y) {
                for (int x = 0; x < 4; ++x) {
                    if (!(shape[y] & (1 << x))) continue;
                    min_x = std::min(min_x, x);
                    min_y = std::min(min_y, y);
                    max_x = std::max(max_x, x);
                    max_y = std::max(max_y, y);
                }
            }
            for (int bottom = 0; bottom + max_y - min_y < height; ++bottom) {
                for (int left = 0; left + max_x - min_x < cols; ++left) {
                    Placement p;
                    p.piece = static_cast<unsigned char>(piece);
                    p.floor = bottom == 0;
                    p.left_wall = left == 0;
                    p.right_wall = left + max_x - min_x == cols - 1;
                    for (int y = min_y; y <= max_y; ++y) {
                        int row = bottom + max_y - y;
                        if (shape[y]) p.rows |= 1u << row;
                        for (int x = min_x; x <= max_x; ++x) {
                            if (shape[y] & (1 << x)) p.cells |= cell(left + x - min_x, row);
                        }
                    }
                    if (!seen.insert(p.cells).second) continue;
                    if (piece == t_piece) {
                        for (int i = 0; i < 4; ++i) {
                            const auto& corner = corners[(rotation + i) % 4];
                            int x = left + corner[0] - min_x;
                            int y = bottom + max_y - corner[1];
                            if (x < 0 || x >= cols || y < 0) {
                                ++p.wall_corners;
                                if (i < 2) ++p.wall_front_corners;
                            } else if (y < height) {
                                p.corners |= cell(x, y);
                                if (i < 2) p.front_corners |= cell(x, y);
                            }
                        }
                    }
                    result.push_back(p);
                }
            }
        }
    }
    return result;
}

std::vector<RowPattern> patterns(const std::vector<Placement>& all, int height) {
    std::vector<RowPattern> result;
    for (unsigned mask = 0; mask < (1u << height); ++mask) {
        int cleared = count(mask);
        if (cleared > 4) continue;
        RowPattern pattern{mask, cleared, {}};
        for (const auto& placement : all) {
            if ((placement.rows & mask) == mask) pattern.candidates.push_back(&placement);
        }
        result.push_back(std::move(pattern));
    }
    return result;
}

Key insert_rows(Key after, unsigned inserted, int height) {
    Key before = 0;
    for (int y = 0; y < height; ++y) {
        if (inserted & (1u << y)) {
            before |= Key{full} << (cols * y);
        } else {
            before |= (after & full) << (cols * y);
            after >>= cols;
        }
    }
    return before;
}

int warm_credit(Key parent, Key successor, const Placement& p, int cleared, bool optimistic_t) {
    if (!p.floor && !(parent & (p.cells >> cols))) return -1;
    if (!cleared) return 0;
    if (!successor) return 7;
    if (cleared == 4) return 6;
    if (p.piece == t_piece) {
        int corners = p.wall_corners + count(parent & p.corners);
        int front = p.wall_front_corners + count(parent & p.front_corners);
        if (corners < 3) return -1;
        return (front == 2 || optimistic_t) ? 2 * cleared + 2 : cleared + 1;
    }
    if (!(parent & (p.cells << cols))) return -1;
    if (!p.left_wall && !(parent & (p.cells >> 1))) return -1;
    if (!p.right_wall && !(parent & (p.cells << 1))) return -1;
    return cleared + 1;
}

void append_recipe(Entry& entry, const Entry& suffix, int piece) {
    entry.first_pieces |= static_cast<unsigned char>(1u << piece);
    for (int i = 0; i < sequence_words; ++i) {
        Key remaining = suffix.recipes[i];
        while (remaining) {
            int next = 7 * (64 * i + __builtin_ctzll(remaining)) + piece;
            entry.recipes[next / 64] |= Key{1} << (next % 64);
            remaining &= remaining - 1;
        }
    }
}

int board_height(Key board) {
    if (!board) return 0;
    return (63 - __builtin_clzll(board)) / cols + 1;
}

void add_predecessor(Entry& slot, const Entry& suffix, int gain, int piece) {
    slot.credit = static_cast<unsigned char>(std::max<int>(slot.credit, suffix.credit + gain));
    append_recipe(slot, suffix, piece);
}

Database generate(const Options& options) {
    auto start = std::chrono::steady_clock::now();
    const auto all_placements = placements(options.height);
    const auto row_patterns = patterns(all_placements, options.height);
    std::unordered_map<Key, Entry> previous{{0, Entry{}}};
    std::unordered_map<Key, Entry> prior_full_t;
    previous.at(0).recipes[0] = 1;
    Database data;
    auto& records = data.records;
    for (int depth = 1; depth <= options.depth; ++depth) {
        std::unordered_map<Key, Entry> current;
        std::unordered_map<Key, Entry> current_full_t;
        std::size_t visited = 0;
        std::size_t transitions = 0;
        for (const auto& [successor, entry] : previous) {
            auto qualified = prior_full_t.find(successor);
            if (options.seconds && (++visited % 256 == 1) &&
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() >= options.seconds) {
                throw std::runtime_error("Generation exceeded the time limit");
            }
            int remaining_rows = options.height - board_height(successor);
            for (const auto& pattern : row_patterns) {
                if (pattern.clears > remaining_rows) continue;
                Key expanded = insert_rows(successor, pattern.mask, options.height);
                for (const Placement* p : pattern.candidates) {
                    if ((expanded & p->cells) != p->cells) continue;
                    // Every inserted row loses a piece cell and every other row was non-full.
                    Key parent = expanded ^ p->cells;
                    if (!parent) continue;
                    int gain = warm_credit(parent, successor, *p, pattern.clears, options.optimistic_t_kicks);
                    if (gain < 0) continue;
                    ++transitions;
                    if (!options.require_full_t || depth < options.depth) {
                        add_predecessor(current[parent], entry, gain, p->piece);
                    }
                    if (options.require_full_t) {
                        bool full_t = successor && p->piece == t_piece && pattern.clears &&
                            gain == 2 * pattern.clears + 2;
                        if (full_t) {
                            add_predecessor(current_full_t[parent], entry, gain, p->piece);
                        } else if (qualified != prior_full_t.end()) {
                            add_predecessor(current_full_t[parent], qualified->second, gain, p->piece);
                        }
                    }
                    if (options.max_states && current.size() + current_full_t.size() + records.size() > options.max_states) {
                        throw std::runtime_error("Generation exceeded the record limit");
                    }
                }
            }
        }
        const auto& output = options.require_full_t ? current_full_t : current;
        const std::size_t layer_count = output.size();
        records.reserve(records.size() + layer_count);
        for (const auto& [parent, entry] : output) {
            int recipes = 0;
            for (Key bits : entry.recipes) recipes += count(bits);
            auto index = static_cast<std::uint32_t>(data.recipes.size());
            if (!options.recipe_output.empty()) data.recipes.push_back(entry.recipes);
            records.push_back({parent, static_cast<unsigned char>(depth), entry.credit,
                               entry.first_pieces, static_cast<unsigned char>(std::min(recipes, 255)), index});
        }
        previous.swap(current);
        prior_full_t.swap(current_full_t);
        std::cout << "depth=" << depth << " boards=" << layer_count
                  << " transitions=" << transitions << '\n';
    }
    std::sort(records.begin(), records.end(), [](const Record& a, const Record& b) {
        return a.board < b.board;
    });
    return data;
}

void write(const Database& data, const Options& options) {
    auto temp = options.output;
    temp += ".tmp";
    auto recipe_temp = options.recipe_output;
    const bool save_recipes = !recipe_temp.empty();
    if (save_recipes) recipe_temp += ".tmp";
    if (std::filesystem::exists(temp) || (save_recipes && std::filesystem::exists(recipe_temp))) {
        throw std::runtime_error("Temporary output already exists");
    }
    bool published_recipes = false;
    try {
        std::ofstream out(temp, std::ios::binary);
        out.exceptions(std::ios::badbit | std::ios::failbit);
        std::ofstream recipe;
        if (save_recipes) {
            recipe.open(recipe_temp, std::ios::binary);
            recipe.exceptions(std::ios::badbit | std::ios::failbit);
        }
        for (const auto& row : data.records) {
            std::array<char, 12> bytes{};
            for (int i = 0; i < 8; ++i) bytes[i] = static_cast<char>((row.board >> (8 * i)) & 255);
            bytes[8] = static_cast<char>(row.depth);
            bytes[9] = static_cast<char>(row.credit);
            bytes[10] = static_cast<char>(row.first_pieces);
            bytes[11] = static_cast<char>(row.recipe_count);
            out.write(bytes.data(), bytes.size());
            if (save_recipes) {
                const auto& bits = data.recipes[row.recipe_index];
                constexpr std::array<int, 4> lengths{0, 1, 7, 43};
                for (int i = 0; i < lengths[row.depth]; ++i) {
                    recipe.put(static_cast<char>((bits[i / 8] >> (8 * (i % 8))) & 255));
                }
            }
        }
        out.close();
        if (save_recipes) {
            recipe.close();
            std::filesystem::create_hard_link(recipe_temp, options.recipe_output);
            published_recipes = true;
            std::filesystem::remove(recipe_temp);
        }
        std::filesystem::create_hard_link(temp, options.output);
        std::filesystem::remove(temp);
    } catch (...) {
        std::filesystem::remove(temp);
        if (save_recipes) std::filesystem::remove(recipe_temp);
        if (published_recipes) std::filesystem::remove(options.recipe_output);
        throw;
    }
}

Options parse(int argc, char** argv) {
    if (argc < 2) throw std::runtime_error("An output path is required");
    Options options;
    options.output = argv[1];
    for (int i = 2; i < argc; ++i) {
        const std::string option = argv[i];
        if (option == "--require-full-t") {
            options.require_full_t = true;
            continue;
        }
        if (option == "--optimistic-t-kicks") {
            options.optimistic_t_kicks = true;
            continue;
        }
        if (i + 1 >= argc) throw std::runtime_error("Missing value for " + option);
        const std::string value = argv[++i];
        if (option == "--height") options.height = std::stoi(value);
        else if (option == "--depth") options.depth = std::stoi(value);
        else if (option == "--max-states") options.max_states = std::stoull(value);
        else if (option == "--seconds") options.seconds = std::stod(value);
        else if (option == "--recipes") options.recipe_output = value;
        else throw std::runtime_error("Unknown option " + option);
    }
    if (options.height < 1 || options.height > max_height || options.depth < 1 ||
        options.depth > max_depth || !(options.seconds >= 0)) {
        throw std::runtime_error("Expected height 1–6, depth 1–3, and a nonnegative time limit");
    }
    return options;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const auto options = parse(argc, argv);
        if (std::filesystem::exists(options.output) ||
            (!options.recipe_output.empty() && std::filesystem::exists(options.recipe_output))) {
            throw std::runtime_error("Output already exists");
        }
        if (!options.recipe_output.empty() &&
            std::filesystem::absolute(options.output).lexically_normal() ==
                std::filesystem::absolute(options.recipe_output).lexically_normal()) {
            throw std::runtime_error("Table and recipe sidecar need distinct paths");
        }
        const auto start = std::chrono::steady_clock::now();
        const auto data = generate(options);
        write(data, options);
        std::cout << "records=" << data.records.size() << " bytes=" << data.records.size() * 12
                  << " height=" << options.height << " depth=" << options.depth
                  << " optimistic_t_kicks=" << options.optimistic_t_kicks
                  << " seconds=" << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        std::cerr << "Usage: reverse_pc OUTPUT [--height 4] [--depth 3] "
                     "[--max-states N] [--seconds N] [--optimistic-t-kicks] [--recipes FILE]\n";
        return 1;
    }
}
