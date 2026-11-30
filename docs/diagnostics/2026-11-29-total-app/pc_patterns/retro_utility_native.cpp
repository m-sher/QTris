#include <algorithm>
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
constexpr int Scale = 1000;

struct Result {
    int completed = 0;
    int completed_credit = 0;
    int generated = 0;
    int net_payable = 0;
    int attempted_locks = 0;
    int edge = -1;
};

struct Slot {
    uint64_t key = 0;
    uint32_t age = 0;
    Result result;
};

enum class Stop { Time = 1, Nodes = 2 };

struct Budget {
    Clock::time_point deadline;
    int max_nodes;
    int calls = 0;
    int nodes = 0;
    int hits = 0;
    int actions = 0;

    void check() const {
        if (Clock::now() >= deadline) throw Stop::Time;
    }

    void visit() {
        if ((++calls & 31) == 0) check();
    }
};

int suffixes(int mask, int length) {
    int count = 1;
    int available = mask ? __builtin_popcount(static_cast<unsigned>(mask)) : 7;
    while (length-- > 0) {
        if (!available) available = 7;
        count *= available--;
    }
    return count;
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
    Solver(const uint8_t* depths, int nodes, const int32_t* offsets, const int32_t* edges,
           int rate, int bonus, int log_slots)
        : depths_(depths), nodes_(nodes), offsets_(offsets), edges_(edges),
          rate_(rate), bonus_(bonus), table_(size_t{1} << log_slots),
          sets_(table_.size() / Ways) {}

    int query(int node, uint32_t queue, int mask, int hold, int bank, int combo,
              int64_t nanoseconds, int max_nodes, int64_t* out) {
        std::fill(out, out + 12, 0);
        out[0] = -1;
        if (node < 0 || node >= nodes_ || mask < 0 || mask >= Bag || hold < 0 || hold > 7 ||
            bank < -1 || combo < -1 || combo > 100 || max_nodes < 1) return -1;
        for (int i = 0; i < Preview; ++i)
            if (((queue >> (3 * i)) & 7) == 0) return -1;

        out[1] = suffixes(mask, remaining_pieces(Locks - depths_[node], hold) - Preview);
        if (nanoseconds <= 0) return static_cast<int>(Stop::Time);
        Budget budget{Clock::now() + std::chrono::nanoseconds(nanoseconds), max_nodes};
        int status = 0;
        try {
            Result result = solve(node, queue, mask, hold, std::min(bank, 4), combo, budget);
            budget.check();
            out[0] = result.edge;
            out[2] = result.completed;
            out[3] = result.completed_credit;
            out[4] = result.generated;
            out[5] = result.net_payable;
            out[6] = result.attempted_locks;
            out[7] = utility(result);
        } catch (Stop why) {
            status = static_cast<int>(why);
        }
        out[8] = budget.nodes;
        out[9] = budget.hits;
        out[10] = budget.actions;
        out[11] = budget.calls;
        return status;
    }

private:
    const uint8_t* depths_;
    int nodes_;
    const int32_t* offsets_;
    const int32_t* edges_;
    int rate_, bonus_;
    std::vector<Slot> table_;
    size_t sets_;
    uint32_t age_ = 0;

    int64_t utility(const Result& result) const {
        return Scale * (int64_t(result.generated) + result.net_payable)
            - int64_t(rate_) * result.attempted_locks + int64_t(bonus_) * result.completed;
    }

    bool better(const Result& candidate, const Result& saved) const {
        int64_t left = utility(candidate), right = utility(saved);
        if (left != right) return left > right;
        if (saved.edge < 0) return false;
        if (candidate.completed != saved.completed) return candidate.completed > saved.completed;
        if (candidate.attempted_locks != saved.attempted_locks)
            return candidate.attempted_locks < saved.attempted_locks;
        return edges_[4 * candidate.edge + 3] < edges_[4 * saved.edge + 3];
    }

    Result solve(int node, uint32_t queue, int mask, int hold, int bank, int combo,
                 Budget& budget) {
        budget.visit();
        int left = Locks - depths_[node];
        if (!left) return Result{1};
        int needed = remaining_pieces(left, hold);
        int length = std::min(needed, Preview);
        if (needed <= Preview) {
            queue &= (1u << (3 * length)) - 1;
            mask = 0;
        }
        uint64_t key = uint64_t{queue} | (uint64_t(mask) << 18) | (uint64_t(hold) << 25) |
            (uint64_t(combo + 1) << 28) | (uint64_t(bank + 1) << 35) |
            (uint64_t(node) << 38);
        Slot* bucket = table_.data() + (hash(key) & (sets_ - 1)) * Ways;
        for (int i = 0; i < Ways; ++i) {
            if (bucket[i].key == key) {
                ++budget.hits;
                bucket[i].age = ++age_;
                return bucket[i].result;
            }
        }
        if (budget.nodes >= budget.max_nodes) throw Stop::Nodes;
        ++budget.nodes;

        int active = queue & 7;
        Result best;
        for (int swap = 0; swap < 2; ++swap) {
            if (swap && active == hold) continue;
            int piece = swap ? (hold ? hold : (queue >> 3) & 7) : active;
            int after_hold = swap ? active : hold;
            int consumed = 1 + (swap && !hold);
            int known_tail = length - consumed;
            int child_needed = remaining_pieces(left - 1, after_hold);
            int reveals = std::min(consumed, std::max(0, child_needed - known_tail));
            uint32_t tail = queue >> (3 * consumed);
            int branch = 14 * node + 2 * (piece - 1) + swap;
            for (int edge = offsets_[branch]; edge < offsets_[branch + 1]; ++edge) {
                ++budget.actions;
                const int32_t* link = edges_ + 4 * edge;
                bool clears = link[1] != 0;
                int after_combo = clears ? combo + 1 : -1;
                int after_bank = bank + clears;
                int earned = clears ? generated(link[2], bank, combo) : 0;
                int delta = payable(after_bank) - payable(bank);
                Result candidate;
                candidate.edge = edge;
                auto branch_value = [&](uint32_t shown, int remaining, int mass) {
                    Result child = solve(link[0], shown, remaining, after_hold,
                                         std::min(after_bank, 4), after_combo, budget);
                    candidate.completed += child.completed;
                    candidate.completed_credit += child.completed_credit +
                        (earned + delta) * child.completed;
                    candidate.generated += child.generated + earned * mass;
                    candidate.net_payable += child.net_payable + delta * mass;
                    candidate.attempted_locks += child.attempted_locks + mass;
                };
                if (!reveals) {
                    branch_value(tail, mask, 1);
                } else {
                    int bag = mask ? mask : Bag;
                    int unknown = child_needed - known_tail - reveals;
                    for (int next = bag; next != 0; next &= next - 1) {
                        int first = __builtin_ctz(static_cast<unsigned>(next)) + 1;
                        int after_mask = bag ^ (1 << (first - 1));
                        uint32_t shown = tail | (uint32_t(first) << (3 * known_tail));
                        if (reveals == 1) {
                            branch_value(shown, after_mask, suffixes(after_mask, unknown));
                            continue;
                        }
                        int second_bag = after_mask ? after_mask : Bag;
                        for (int more = second_bag; more != 0; more &= more - 1) {
                            int second = __builtin_ctz(static_cast<unsigned>(more)) + 1;
                            int final_mask = second_bag ^ (1 << (second - 1));
                            branch_value(shown | (uint32_t(second) << (3 * (known_tail + 1))),
                                         final_mask, suffixes(final_mask, unknown));
                        }
                    }
                }
                if (better(candidate, best)) best = candidate;
            }
        }
        Slot* victim = bucket;
        for (int i = 0; i < Ways; ++i) {
            if (bucket[i].key == 0 || bucket[i].key == key) {
                victim = &bucket[i];
                break;
            }
            if (bucket[i].age < victim->age) victim = &bucket[i];
        }
        *victim = Slot{key, ++age_, best};
        return best;
    }

    static int generated(int base, int bank, int combo) {
        int attack = base - (bank < 0);
        if (combo > 0) {
            if (attack) attack = attack * (4 + combo) / 4;
            else attack = static_cast<int>(std::log1p(1.25 * combo));
        }
        return attack;
    }
};
}

extern "C" void* pc_utility_create(
    const uint8_t* depths, int nodes, const int32_t* offsets, const int32_t* edges,
    int rate, int bonus, int log_slots) {
    if (nodes < 1 || nodes >= (1 << 22) || log_slots < 4 || log_slots > 23 ||
        rate < 0 || bonus < 0 || rate > 100 * Scale || bonus > 100 * Scale) return nullptr;
    try {
        return new Solver(depths, nodes, offsets, edges, rate, bonus, log_slots);
    } catch (const std::bad_alloc&) {
        return nullptr;
    }
}

extern "C" void pc_utility_destroy(void* handle) { delete static_cast<Solver*>(handle); }

extern "C" int pc_utility_query(
    void* handle, int node, uint32_t queue, int remainder, int hold, int bank, int combo,
    int64_t deadline_ns, int max_nodes, int64_t* out) {
    return static_cast<Solver*>(handle)->query(
        node, queue, remainder, hold, bank, combo, deadline_ns, max_nodes, out);
}
