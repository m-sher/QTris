#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <new>
#include <tuple>
#include <vector>

#define private public
#include "retro_bellman_native_v2.cpp"
#undef private

namespace {

struct RootBranch {
    std::array<Reveal, 42> cases;
    int count = 0;
    int hold = 0;
};

struct RootEdge {
    int edge;
    int swap;
};

int anytime(Solver& solver, int node, uint32_t queue, int mask, int hold, int bank,
            int combo, int target, int preferred, int64_t nanoseconds, int max_nodes,
            int64_t* out) {
    std::fill(out, out + 16, 0);
    out[0] = -1;
    solver.inv_hits_ = solver.inv_checks_ = 0;
    if (node < 0 || node >= solver.nodes_ || mask < 0 || mask >= Bag || hold < 0 ||
        hold > 7 || bank < -1 || combo < -1 || combo > 100 || target < 0 || target > 63 ||
        max_nodes < 1) return -1;
    for (int i = 0; i < Preview; ++i) {
        if (((queue >> (3 * i)) & 7) == 0) return -1;
    }
    int left = Locks - solver.depths_[node];
    int needed = remaining_pieces(left, hold);
    out[1] = suffixes(mask, needed - Preview);
    if (nanoseconds <= 0) return static_cast<int>(Stop::Time);
    Budget budget{Clock::now() + std::chrono::nanoseconds(nanoseconds), max_nodes};
    if (!left) {
        out[2] = target == 0;
        out[3] = 1;
        out[11] = 1;
        return 0;
    }
    if (!solver.clears_[node]) combo = -1;
    int length = std::min(needed, Preview);
    bool exact = needed <= Preview;
    if (exact) {
        queue &= (1u << (3 * length)) - 1;
        mask = 0;
    }
    bank = std::min(bank, 4);
    int goal = exact ? 0 : target;
    Result best;
    int status = 0;
    try {
        budget.visit();
        if (!solver.inventory(node, queue, hold, exact, budget)) {
            ++budget.rejects;
        } else {
            ++budget.nodes;
            std::array<RootBranch, 2> branches;
            std::vector<RootEdge> edges;
            int active = queue & 7;
            for (int swap = 0; swap < 2; ++swap) {
                if (swap && active == hold) continue;
                int piece = swap ? (hold ? hold : (queue >> 3) & 7) : active;
                int branch = 14 * node + 2 * (piece - 1) + swap;
                int from = solver.offsets_[branch], to = solver.offsets_[branch + 1];
                if (from == to) continue;
                int consumed = 1 + (swap && !hold);
                int known_tail = length - consumed;
                auto& result = branches[swap];
                result.hold = swap ? active : hold;
                int child_needed = remaining_pieces(left - 1, result.hold);
                int reveals = std::min(consumed, std::max(0, child_needed - known_tail));
                result.count = solver.reveal_cases(queue >> (3 * consumed), mask, known_tail,
                                                   child_needed, reveals, result.cases);
                for (int edge = from; edge < to; ++edge) {
                    edges.push_back({edge, swap});
                    if (edge == preferred) out[15] = 1;
                }
            }
            out[12] = edges.size();
            std::sort(edges.begin(), edges.end(), [&](RootEdge a, RootEdge b) {
                if (a.edge == preferred || b.edge == preferred) return b.edge != preferred;
                return std::make_tuple(solver.rank(a.edge), a.edge) <
                       std::make_tuple(solver.rank(b.edge), b.edge);
            });
            for (RootEdge entry : edges) {
                budget.check();
                ++budget.actions;
                const int32_t* link = solver.edges_ + 4 * entry.edge;
                const RootBranch& branch = branches[entry.swap];
                bool clears = link[1] != 0;
                int after_bank = bank + clears;
                int after_combo = clears ? combo + 1 : -1;
                int gain = clears ? solver.placement_gain(link[2], bank, after_bank, combo) : 0;
                int pending = out[1];
                Result candidate;
                candidate.edge = entry.edge;
                for (int i = 0; i < branch.count; ++i) {
                    budget.check();
                    const Reveal& obs = branch.cases[i];
                    Result child = solver.solve(link[0], obs.queue, obs.mask, branch.hold,
                                                std::min(after_bank, 4), after_combo,
                                                goal - gain, budget);
                    candidate.completed += child.completed;
                    candidate.profitable += child.profitable;
                    candidate.credit += child.credit + gain * child.completed;
                    candidate.attempted_credit += child.attempted_credit + gain * obs.mass;
                    candidate.attempted_locks += child.attempted_locks + obs.mass;
                    pending -= obs.mass;
                    int optimistic = candidate.profitable + pending;
                    if (pending && (optimistic < best.profitable ||
                        (optimistic == best.profitable &&
                         candidate.completed + pending < best.completed))) break;
                }
                budget.check();
                if (pending) {
                    ++out[14];
                    continue;
                }
                ++out[13];
                if (solver.better(candidate, best)) best = candidate;
            }
        }
        budget.check();
    } catch (Stop reason) {
        status = static_cast<int>(reason);
    } catch (const std::bad_alloc&) {
        return -1;
    }
    if (exact && best.credit < target) best.profitable = 0;
    if (best.completed) {
        out[0] = best.edge;
        out[2] = best.profitable;
        out[3] = best.completed;
        out[4] = best.credit;
        out[5] = best.attempted_credit;
        out[6] = best.attempted_locks;
    }
    out[7] = budget.nodes;
    out[8] = budget.hits;
    out[9] = budget.rejects;
    out[10] = budget.actions;
    out[11] = budget.calls;
    solver.inv_hits_ = budget.inv_cache_hits;
    solver.inv_checks_ = budget.inv_checks;
    return status;
}

}

extern "C" int public_bellman_anytime_solve(
    void* handle, int node, uint32_t queue, int remainder, int hold, int bank, int combo,
    int target, int preferred_edge, int64_t deadline_ns, int max_nodes, int64_t* out) {
    return anytime(*static_cast<Solver*>(handle), node, queue, remainder, hold, bank, combo,
                   target, preferred_edge, deadline_ns, max_nodes, out);
}
