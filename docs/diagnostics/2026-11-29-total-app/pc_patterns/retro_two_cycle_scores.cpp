#include <algorithm>
#include <array>
#include <cstdint>
#include <unordered_map>

namespace {
constexpr int Cycle = 10;
constexpr int Span = 2 * Cycle;

uint64_t unit(int piece) { return UINT64_C(1) << (5 * (piece - 1)); }

class KnownDraws {
public:
    KnownDraws(int root, const int* offsets, const int* edges, const int* ranges,
               const uint64_t* profiles, const int* raw, int horizon)
        : root_(root), offsets_(offsets), edges_(edges), ranges_(ranges),
          profiles_(profiles), raw_(raw), horizon_(horizon) {
        for (int i = Span - 1; i >= 0; --i)
            supply_[i] = unit(raw[i]) + ((i + 1) % Cycle ? supply_[i + 1] : 0);
    }

    int after(int depth, int edge, int held, int combo) {
        auto link = edges_ + 4 * edge;
        int lines = link[1];
        int gain = lines ? 1 + link[2] * (4 + std::max(0, combo)) / 4 : 0;
        if (depth + 1 == horizon_) return gain;
        int node = depth + 1 == Cycle ? root_ : link[0];
        int next = best(depth + 1, node, held, lines ? combo + 1 : -1);
        return next < 0 ? -1 : gain + next;
    }

private:
    int root_;
    const int *offsets_, *edges_, *ranges_;
    const uint64_t* profiles_;
    const int* raw_;
    int horizon_;
    std::array<uint64_t, Span + 1> supply_{};
    std::unordered_map<uint64_t, int> cache_;

    bool fits(int depth, int node, int held) const {
        uint64_t counts = supply_[depth] + unit(held);
        const auto first = profiles_ + ranges_[node], last = profiles_ + ranges_[node + 1];
        for (int p = 1; p <= 7; ++p) {
            auto u = unit(p);
            if ((counts & (31 * u)) && std::binary_search(first, last, counts - u)) return true;
        }
        return false;
    }

    int best(int depth, int node, int held, int combo) {
        uint64_t key = ((uint64_t(node) << 5 | depth) << 3 | held) << 8 | (combo + 1);
        auto it = cache_.find(key);
        if (it != cache_.end()) return it->second;
        int top = -1;
        if (fits(depth, node, held)) {
            int active = raw_[depth];
            for (int swap = 0; swap < 2; ++swap) {
                if (swap && active == held) continue;
                int piece = swap ? held : active;
                int branch = 14 * node + 2 * (piece - 1) + swap;
                for (int edge = offsets_[branch]; edge < offsets_[branch + 1]; ++edge)
                    top = std::max(top, after(depth, edge, swap ? active : held, combo));
            }
        }
        cache_.emplace(key, top);
        return top;
    }
};
}

extern "C" int ordered_first_actions(int root, const int* offsets, const int* edges,
        const int* ranges, const uint64_t* profiles, const int* raw, int hold, int combo,
        int* ids, int* scores, int capacity) {
    if (hold < 1 || hold > 7 || combo < -1 || combo > 100) return -1;
    for (int i = 0; i < Span; ++i) if (raw[i] < 1 || raw[i] > 7) return -1;
    KnownDraws first(root, offsets, edges, ranges, profiles, raw, Cycle);
    KnownDraws both(root, offsets, edges, ranges, profiles, raw, Span);
    int n = 0;
    for (int swap = 0; swap < 2; ++swap) {
        if (swap && hold == raw[0]) continue;
        int piece = swap ? hold : raw[0];
        int branch = 14 * root + 2 * (piece - 1) + swap;
        for (int edge = offsets[branch]; edge < offsets[branch + 1]; ++edge) {
            if (n >= capacity) return -1;
            ids[n] = edge;
            int after_hold = swap ? raw[0] : hold;
            scores[2 * n] = first.after(0, edge, after_hold, combo);
            scores[2 * n + 1] = both.after(0, edge, after_hold, combo);
            ++n;
        }
    }
    return n;
}
