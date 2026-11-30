#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <new>
#include <tuple>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
constexpr int Locks = 10;
constexpr int Preview = 6;
constexpr int Bag = 127;
constexpr int Ways = 4;

constexpr uint64_t unit(int piece) { return uint64_t{1} << (5 * (piece - 1)); }
constexpr uint64_t Guards = (unit(1) | unit(2) | unit(3) | unit(4) |
                             unit(5) | unit(6) | unit(7)) << 4;
constexpr uint64_t InventoryHit = UINT64_C(1) << 63;

constexpr auto queue_counts() {
    std::array<uint64_t, 512> table{};
    for (size_t i = 0; i < table.size(); ++i) {
        for (int bit = 0; bit < 9; bit += 3) {
            int piece = (i >> bit) & 7;
            if (piece) table[i] += unit(piece);
        }
    }
    return table;
}

constexpr auto QueueCounts = queue_counts();

struct Result {
    int completed = 0;
    int profitable = 0;
    int credit = 0;
    int attempted_credit = 0;
    int attempted_locks = 0;
    int edge = -1;
};

struct Reveal {
    uint32_t queue;
    int mask, mass;
};

struct Slot {
    uint64_t key = 0;
    uint32_t age = 0;
    uint8_t bank = 0;
    Result result;
};

enum class Stop { Time = 1, Nodes = 2 };

struct Budget {
    Clock::time_point deadline;
    int max_nodes;
    int calls = 0;
    int nodes = 0;
    int hits = 0;
    int rejects = 0;
    int actions = 0;
    int inv_cache_hits = 0;
    int inv_checks = 0;

    void check() const {
        if (Clock::now() >= deadline) throw Stop::Time;
    }

    void visit() {
        if ((++calls & 31) == 0) check();
    }
};

int suffixes(int mask, int length) {
    int total = 1;
    int available = mask ? __builtin_popcount(static_cast<unsigned>(mask)) : 7;
    while (length-- > 0) {
        if (!available) available = 7;
        total *= available--;
    }
    return total;
}

int remaining_pieces(int locks, int hold) { return locks + (locks > 0 && !hold); }

int payable(int bank) { return bank >= 4 ? bank : 0; }

uint64_t hash(uint64_t key) {
    key ^= key >> 30;
    key *= UINT64_C(0xbf58476d1ce4e5b9);
    key ^= key >> 27;
    key *= UINT64_C(0x94d049bb133111eb);
    return key ^ (key >> 31);
}

class Solver {
public:
    Solver(const uint8_t* depths, int nodes, const int32_t* offsets,
           const int32_t* edges, const int32_t* profile_offsets,
           const uint64_t* profiles, int log_slots)
        : depths_(depths), nodes_(nodes), offsets_(offsets), edges_(edges),
          profile_offsets_(profile_offsets), profiles_(profiles),
          table_(size_t{1} << log_slots), sets_(table_.size() / Ways),
          inventory_cache_(size_t{1} << std::min(log_slots, 20)),
          exact_offsets_(nodes + 1), clears_(nodes, false) {
        for (int node = 0; node < nodes; ++node) {
            if (Locks - depths_[node] <= Preview && depths_[node] < Locks)
                add_exact_supersets(node);
            exact_offsets_[node + 1] = exact_profiles_.size();
            for (int edge = offsets_[14 * node]; edge < offsets_[14 * (node + 1)]; ++edge) {
                if (edges_[4 * edge + 1]) {
                    clears_[node] = true;
                    break;
                }
            }
        }
    }

    int query(int node, uint32_t queue, int mask, int hold, int bank, int combo, int target,
              int64_t nanoseconds, int max_nodes, int64_t* out) {
        std::fill(out, out + 12, 0);
        inv_hits_ = inv_checks_ = 0;
        out[0] = -1;
        if (node < 0 || node >= nodes_ || mask < 0 || mask >= Bag || hold < 0 ||
            hold > 7 || bank < -1 || combo < -1 || combo > 100 || target < 0 || target > 63 ||
            max_nodes < 1) return -1;
        for (int i = 0; i < Preview; ++i) {
            if (((queue >> (3 * i)) & 7) == 0) return -1;
        }
        int pieces = remaining_pieces(Locks - depths_[node], hold);
        out[1] = suffixes(mask, pieces - Preview);
        if (nanoseconds <= 0) return static_cast<int>(Stop::Time);
        Budget budget{Clock::now() + std::chrono::nanoseconds(nanoseconds), max_nodes};
        int status = 0;
        Result result;
        try {
            result = solve(node, queue, mask, hold, std::min(bank, 4), combo, target, budget);
            budget.check();
        } catch (Stop reason) {
            status = static_cast<int>(reason);
        }
        out[0] = status == 0 ? result.edge : -1;
        if (status == 0) {
            out[2] = result.profitable;
            out[3] = result.completed;
            out[4] = result.credit;
            out[5] = result.attempted_credit;
            out[6] = result.attempted_locks;
        }
        out[7] = budget.nodes;
        out[8] = budget.hits;
        out[9] = budget.rejects;
        out[10] = budget.actions;
        out[11] = budget.calls;
        inv_hits_ = budget.inv_cache_hits;
        inv_checks_ = budget.inv_checks;
        return status;
    }

    void cache_stats(int64_t* out) const {
        out[0] = inv_hits_;
        out[1] = inv_checks_;
        out[2] = exact_profiles_.size();
        out[3] = inventory_cache_.capacity() * sizeof(uint64_t) +
                 exact_profiles_.capacity() * sizeof(uint64_t) +
                 exact_offsets_.capacity() * sizeof(size_t) + clears_.capacity() / 8;
    }

private:
    const uint8_t* depths_;
    int nodes_;
    const int32_t* offsets_;
    const int32_t* edges_;
    const int32_t* profile_offsets_;
    const uint64_t* profiles_;
    std::vector<Slot> table_;
    size_t sets_;
    uint32_t age_ = 0;
    std::vector<uint64_t> inventory_cache_;
    std::vector<size_t> exact_offsets_;
    std::vector<uint64_t> exact_profiles_;
    std::vector<bool> clears_;
    int inv_hits_ = 0, inv_checks_ = 0;

    Slot* slots(uint64_t key) {
        return table_.data() + (hash(key) & (sets_ - 1)) * Ways;
    }

    void add_exact_supersets(int node) {
        for (int i = profile_offsets_[node]; i < profile_offsets_[node + 1]; ++i) {
            for (int piece = 1; piece <= 7; ++piece)
                exact_profiles_.push_back(profiles_[i] + unit(piece));
        }
        auto first = exact_profiles_.begin() + exact_offsets_[node];
        std::sort(first, exact_profiles_.end());
        exact_profiles_.erase(std::unique(first, exact_profiles_.end()), exact_profiles_.end());
    }

    bool verify_inventory(int node, uint64_t known, bool exact) const {
        if (exact) {
            auto first = exact_profiles_.begin() + exact_offsets_[node];
            auto last = exact_profiles_.begin() + exact_offsets_[node + 1];
            return std::binary_search(first, last, known);
        }
        const uint64_t* first = profiles_ + profile_offsets_[node];
        const uint64_t* last = profiles_ + profile_offsets_[node + 1];
        for (; first != last; ++first) {
            uint64_t misses = Guards ^ (((*first | Guards) - known) & Guards);
            if (misses == 0) return true;
            if ((misses & (misses - 1)) == 0) {
                int shift = 59 - __builtin_clzll(misses);
                if (((known >> shift) & 31) == ((*first >> shift) & 31) + 1) return true;
            }
        }
        return false;
    }

    bool inventory(int node, uint32_t queue, int hold, bool exact, Budget& budget) {
        uint64_t known = QueueCounts[queue & 511] + QueueCounts[(queue >> 9) & 511];
        if (hold) known += unit(hold);
        uint64_t key = known | (uint64_t(node) << 35) | (uint64_t(exact) << 57);
        auto& entry = inventory_cache_[hash(key) & (inventory_cache_.size() - 1)];
        if ((entry & ~InventoryHit) == key) {
            ++budget.inv_cache_hits;
            return entry & InventoryHit;
        }
        ++budget.inv_checks;
        bool possible = verify_inventory(node, known, exact);
        entry = key | (possible ? InventoryHit : 0);
        return possible;
    }

    int rank(int edge) const { return edges_[4 * edge + 3]; }

    bool better(const Result& candidate, const Result& saved) const {
        auto left = std::tie(candidate.profitable, candidate.completed, candidate.credit);
        auto right = std::tie(saved.profitable, saved.completed, saved.credit);
        return left > right || (left == right && candidate.completed &&
                                rank(candidate.edge) < rank(saved.edge));
    }

    int reveal_cases(uint32_t tail, int mask, int known_tail, int needed, int reveals,
                     std::array<Reveal, 42>& cases) const {
        if (!reveals) {
            cases[0] = Reveal{tail, mask, 1};
            return 1;
        }
        int count = 0;
        int bag = mask ? mask : Bag;
        int unknown = needed - known_tail - reveals;
        for (int next = bag; next != 0; next &= next - 1) {
            int piece = __builtin_ctz(static_cast<unsigned>(next)) + 1;
            int after_mask = bag ^ (1 << (piece - 1));
            uint32_t visible = tail | (uint32_t(piece) << (3 * known_tail));
            if (reveals == 1) {
                cases[count++] = Reveal{visible, after_mask, suffixes(after_mask, unknown)};
                continue;
            }
            int second_bag = after_mask ? after_mask : Bag;
            for (int next_two = second_bag; next_two != 0; next_two &= next_two - 1) {
                int second = __builtin_ctz(static_cast<unsigned>(next_two)) + 1;
                int final_mask = second_bag ^ (1 << (second - 1));
                cases[count++] = Reveal{visible | (uint32_t(second) << (3 * (known_tail + 1))),
                                        final_mask, suffixes(final_mask, unknown)};
            }
        }
        return count;
    }

    Result solve(int node, uint32_t queue, int mask, int hold, int bank, int combo, int target,
                 Budget& budget) {
        budget.visit();
        int left = Locks - depths_[node];
        if (!left) return Result{1, target <= 0, 0, 0, 0, -1};
        if (!clears_[node]) combo = -1;
        int needed = remaining_pieces(left, hold);
        int length = std::min(needed, Preview);
        bool exact = needed <= Preview;
        if (exact) {
            queue &= (1u << (3 * length)) - 1;
            mask = 0;
        }
        if (!inventory(node, queue, hold, exact, budget)) {
            ++budget.rejects;
            return {};
        }
        int goal = exact ? 0 : std::max(0, target);
        uint64_t key = uint64_t{queue} | (uint64_t(mask) << 18) |
            (uint64_t(hold) << 25) | (uint64_t(combo + 1) << 28) |
            (uint64_t(goal) << 35) | (uint64_t(node) << 41);
        uint8_t bank_key = static_cast<uint8_t>(bank + 1);
        Slot* bucket = slots(key ^ (uint64_t{bank_key} * UINT64_C(0x9e3779b97f4a7c15)));
        for (int i = 0; i < Ways; ++i) {
            if (bucket[i].key == key && bucket[i].bank == bank_key) {
                ++budget.hits;
                bucket[i].age = ++age_;
                Result result = bucket[i].result;
                if (exact && result.credit < target) result.profitable = 0;
                return result;
            }
        }
        if (budget.nodes >= budget.max_nodes) throw Stop::Nodes;
        ++budget.nodes;
        int active = queue & 7;
        Result best;
        for (int swap = 0; swap < 2; ++swap) {
            if (swap && active == hold) continue;
            int piece = swap ? (hold ? hold : (queue >> 3) & 7) : active;
            int branch = 14 * node + 2 * (piece - 1) + swap;
            if (offsets_[branch] == offsets_[branch + 1]) continue;
            int after_hold = swap ? active : hold;
            int consumed = 1 + (swap && !hold);
            int known_tail = length - consumed;
            int child_needed = remaining_pieces(left - 1, after_hold);
            int reveals = std::min(consumed, std::max(0, child_needed - known_tail));
            uint32_t tail = queue >> (3 * consumed);
            std::array<Reveal, 42> cases;
            int case_count = reveal_cases(tail, mask, known_tail, child_needed, reveals, cases);
            int total_mass = exact ? 1 : suffixes(mask, needed - Preview);
            for (int edge = offsets_[branch]; edge < offsets_[branch + 1]; ++edge) {
                ++budget.actions;
                const int32_t* link = edges_ + 4 * edge;
                bool clears = link[1] != 0;
                int after_combo = clears ? combo + 1 : -1;
                int after_bank = bank + clears;
                int gain = clears ? placement_gain(link[2], bank, after_bank, combo) : 0;
                Result candidate;
                candidate.edge = edge;
                int pending = total_mass;
                bool dominated = false;
                for (int i = 0; i < case_count; ++i) {
                    const Reveal& observation = cases[i];
                    Result child = solve(link[0], observation.queue, observation.mask, after_hold,
                                         std::min(after_bank, 4), after_combo, goal - gain, budget);
                    candidate.completed += child.completed;
                    candidate.profitable += child.profitable;
                    candidate.credit += child.credit + gain * child.completed;
                    candidate.attempted_credit += child.attempted_credit + gain * observation.mass;
                    candidate.attempted_locks += child.attempted_locks + observation.mass;
                    pending -= observation.mass;
                    int optimistic_targets = candidate.profitable + pending;
                    dominated = optimistic_targets < best.profitable ||
                        (optimistic_targets == best.profitable &&
                         candidate.completed + pending < best.completed);
                    if (dominated) {
                        break;
                    }
                }
                if (!dominated && better(candidate, best)) best = candidate;
            }
        }
        Slot* victim = bucket;
        for (int i = 0; i < Ways; ++i) {
            if (!bucket[i].key || (bucket[i].key == key && bucket[i].bank == bank_key)) {
                victim = &bucket[i];
                break;
            }
            if (bucket[i].age < victim->age) victim = &bucket[i];
        }
        *victim = Slot{key, ++age_, bank_key, best};
        if (exact && best.credit < target) best.profitable = 0;
        return best;
    }

    static int placement_gain(int base, int bank, int after_bank, int combo) {
        int attack = base - (bank < 0);
        if (combo > 0) {
            if (attack) {
                attack = attack * (4 + combo) / 4;
            } else {
                attack = static_cast<int>(std::log1p(1.25 * combo));
            }
        }
        return attack + payable(after_bank) - payable(bank);
    }
};
}

extern "C" void* warm_bellman_create(
    const uint8_t* depths, int nodes, const int32_t* offsets, const int32_t* edges,
    const int32_t* profile_offsets, const uint64_t* profiles, int log_slots) {
    if (nodes < 1 || nodes >= (1 << 22) || log_slots < 4 || log_slots > 23) return nullptr;
    try {
        return new Solver(depths, nodes, offsets, edges, profile_offsets, profiles, log_slots);
    } catch (const std::bad_alloc&) {
        return nullptr;
    }
}

extern "C" void warm_bellman_destroy(void* handle) { delete static_cast<Solver*>(handle); }

extern "C" int warm_bellman_solve(void* handle, int node, uint32_t queue, int remainder,
                                  int hold, int combo, int target, int64_t deadline_ns,
                                  int max_nodes, int64_t* out) {
    if (hold < 1) return -1;
    return static_cast<Solver*>(handle)->query(
        node, queue, remainder, hold, 4, combo, target, deadline_ns, max_nodes, out);
}

extern "C" int public_bellman_solve(void* handle, int node, uint32_t queue, int remainder,
                                    int hold, int bank, int combo, int target, int64_t deadline_ns,
                                    int max_nodes, int64_t* out) {
    return static_cast<Solver*>(handle)->query(
        node, queue, remainder, hold, bank, combo, target, deadline_ns, max_nodes, out);
}

extern "C" void public_bellman_inventory_stats(void* handle, int64_t* out) {
    static_cast<Solver*>(handle)->cache_stats(out);
}
