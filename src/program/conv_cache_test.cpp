// src/program/conv_cache_test.cpp - the conversation cache's retention policy: the shared root survives,
// the leaves rotate by least recent use.
//
// The scenarios, in the serve loop's terms (generate.cpp): checkpoints are a prefix chain - stamps[0] is
// the root, the deepest point every request so far has shared (the end of the system prompt, in practice).
// A stamp advances on creation, when a new checkpoint lands on an existing length, and when a request
// mounts through the checkpoint.
//
//   1. one conversation over its budget: the oldest leaf leaves - with fresh stamps in creation order this
//      is exactly the previous first-in-first-out behaviour;
//   2. the root survives arbitrarily many newer checkpoints however old its stamp is;
//   3. a mount advances a checkpoint's stamp and the rotation then takes a different leaf;
//   4. a one-slot budget has no room for root and leaf, so the pin is off and the oldest leaves (the
//      newest point stays, as before);
//   5. the policy is pure: the same stamps, the same victim.
#include "strata/program/conv_cache.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <string>
#include <vector>

using strata::program::conv_cache::eviction_victim;
using strata::program::conv_cache::forget_evicted_tail;
using strata::program::conv_cache::protect_adjacent_tail;
using strata::program::conv_cache::recent_tail_victim;
using strata::program::conv_cache::spread_recent_tail_victim_v2;
using strata::program::conv_cache::spread_victim;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
}  // namespace

// a conversation of `turns` turns of `turn` tokens each after a `root`-token system prompt, a checkpoint at every turn's
// end and at most `cap` kept; returns how many tokens a request whose prompt differs `back` tokens before the end reuses
int64_t reuse_after_edit(bool spread, int64_t root, int64_t turn, int turns, int64_t cap, int64_t back) {
    std::vector<int64_t> lens = {root};
    std::vector<uint64_t> stamps = {1};
    for (int t = 1; t <= turns; ++t) {
        lens.push_back(root + t * turn);
        stamps.push_back(uint64_t(t + 1));
        while ((int64_t) lens.size() > cap) {
            const size_t v = spread ? spread_victim(lens.data(), stamps.data(), lens.size(), cap, nullptr, nullptr)
                                    : eviction_victim(stamps.data(), stamps.size(), cap);
            lens.erase(lens.begin() + (std::ptrdiff_t) v);
            stamps.erase(stamps.begin() + (std::ptrdiff_t) v);
        }
    }
    const int64_t edit = lens.back() - back;
    int64_t reuse = 0;
    for (int64_t l : lens)
        if (l <= edit) reuse = l;
    return reuse;
}

// ---- mini checkpoint-chain replay matching generate.cpp's checkpoint_at / off_path loop ----
struct Node {
    int64_t len;
    uint64_t stamp;
    bool pinned;
};
struct Chain {
    std::vector<Node> c;
    int64_t tail_len = -1;
    uint64_t clock = 0;
    int64_t cap = 6;
    bool tail_enabled = false;
    using VictimFn = std::function<size_t(const int64_t*, const uint64_t*, size_t, int64_t, const bool*, const bool*)>;
    VictimFn victim;

    void add(int64_t L, bool as_tail) {
        for (auto& x : c) {
            if (x.len == L) {
                x.stamp = ++clock;
                if (!as_tail && L == tail_len) tail_len = -1;
                return;
            }
        }
        Node nd{L, ++clock, false};
        if (as_tail) {
            const int64_t old = tail_len;
            c.erase(std::remove_if(c.begin(), c.end(), [&](const Node& n) { return old >= 0 && n.len == old; }), c.end());
            tail_len = L;
        } else if (L == tail_len) {
            tail_len = -1;
        }
        c.push_back(nd);
        while ((int64_t) c.size() > cap) {
            const size_t n = c.size();
            std::vector<int64_t> lens(n);
            std::vector<uint64_t> stamps(n);
            std::unique_ptr<bool[]> tail(new bool[n]);
            std::unique_ptr<bool[]> pin(new bool[n]);
            bool any_pin = false;
            for (size_t i = 0; i < n; ++i) {
                lens[i] = c[i].len;
                stamps[i] = c[i].stamp;
                tail[i] = tail_len >= 0 && c[i].len == tail_len;
                pin[i] = c[i].pinned;
                any_pin = any_pin || pin[i];
            }
            const size_t v = victim(lens.data(), stamps.data(), n, cap, tail.get(), any_pin ? pin.get() : nullptr);
            forget_evicted_tail(tail_len, tail[v]);
            c.erase(c.begin() + (std::ptrdiff_t) v);
        }
    }
    void off_mount(int64_t resume) {
        c.erase(std::remove_if(c.begin(), c.end(), [&](const Node& n) { return resume == 0 || n.len > resume; }), c.end());
        if (resume > 0)
            for (auto& x : c)
                if (x.len == resume) { x.stamp = ++clock; break; }
    }
    int64_t max_le(int64_t L) const {
        int64_t r = 0;
        for (const auto& x : c)
            if (x.len <= L && x.len > r) r = x.len;
        return r;
    }
    bool has(int64_t L) const {
        for (const auto& x : c) if (x.len == L) return true;
        return false;
    }
};

// Replay the exact checkpoint events of the GSQ 120K probe through request 6 (early60).
struct GsqOutcome {
    int64_t tail_edit_reuse;
    int64_t revert_reuse;
    int64_t early60_reuse;
    int64_t early60_fresh;
    bool has_53760_after_early30;
    int64_t tail_ckpt_len_after_early30;
};

GsqOutcome replay_gsq_30k_60k(const std::string& kind) {
    Chain ch;
    ch.tail_enabled = (kind != "plain");
    if (kind == "plain")
        ch.victim = [](const int64_t*, const uint64_t* st, size_t n, int64_t cap, const bool*, const bool* pins) {
            return eviction_victim(st, n, cap, nullptr, pins);
        };
    else if (kind == "recent_tail")
        ch.victim = [](const int64_t*, const uint64_t* st, size_t n, int64_t cap, const bool* tail, const bool* pins) {
            return recent_tail_victim(st, n, cap, tail, pins);
        };
    else if (kind == "spread_recent_tail_v2")
        ch.victim = [](const int64_t* lens, const uint64_t* st, size_t n, int64_t cap, const bool* tail, const bool* pins) {
            return spread_recent_tail_victim_v2(lens, st, n, cap, tail, pins);
        };
    else
        std::abort();

    // request 0 cold: periodic checkpoints + optional tail + turn checkpoint
    for (int64_t L : {18432, 36864, 55296, 73728, 92160, 110592, 116736})
        if (L != 116736 || ch.tail_enabled) ch.add(L, L == 116736);
    ch.add(122875, false);

    // request 1 tail_edit (len 122903, turn_at 122898)
    GsqOutcome out{};
    const int64_t res1 = ch.tail_enabled ? 116736 : 110592;
    out.tail_edit_reuse = res1;
    ch.off_mount(res1);
    if (ch.tail_enabled) ch.add(120064, true);
    ch.add(122898, false);

    // request 2 revert (len 122880, turn_at 122875)
    const int64_t res2 = ch.tail_enabled ? 120064 : 110592;
    out.revert_reuse = res2;
    ch.off_mount(res2);
    ch.add(122875, false);

    // request 3 edit_again (len 122903, turn 122898)
    const int64_t res3 = ch.tail_enabled ? 120064 : 110592;
    ch.off_mount(res3);
    ch.add(122898, false);

    // request 4 same_length branch (len 122903, turn 122898)
    const int64_t res4 = ch.tail_enabled ? 120064 : 110592;
    ch.off_mount(res4);
    ch.add(122898, false);

    // request 5 early30 (len 122886, turn 122881, resume 18432 in all policies)
    ch.off_mount(18432);
    for (int64_t L : {36096, 53760, 71424, 89088, 106752}) ch.add(L, false);
    if (ch.tail_enabled) ch.add(118528, true);
    ch.add(122881, false);

    out.has_53760_after_early30 = ch.has(53760);
    out.tail_ckpt_len_after_early30 = ch.tail_len;
    // request 6 early60 common prefix is 61440/61441
    out.early60_reuse = ch.max_le(61440);
    out.early60_fresh = 122892 - out.early60_reuse;
    return out;
}

int main() {
    std::printf("conv_cache_test\n");
    {   // --prompt-cache-spread: 200 turns of 1,000 tokens after a 9,525-token system prompt, 6 checkpoints
        const int64_t end = 9525 + 200 * 1000;
        const int64_t lru6 = reuse_after_edit(false, 9525, 1000, 200, 6, 6000);
        const int64_t spread6 = reuse_after_edit(true, 9525, 1000, 200, 6, 6000);
        std::printf("  an edit 6K before the end: least recent use reuses %lld, spread %lld of %lld\n", (long long) lru6,
                    (long long) spread6, (long long) end);
        check(lru6 == 9525, "least recent use: an edit 6K back falls through to the root");
        check(end - spread6 < 4 * 6000, "spread: an edit 6K back reads less than 24K again");
        const int64_t spread42 = reuse_after_edit(true, 9525, 1000, 200, 6, 42000);
        check(end - spread42 < 4 * 42000, "spread: an edit 42K back reads less than 168K again");
        check(reuse_after_edit(true, 9525, 1000, 200, 6, 500) == end - 1000, "spread: the turn before is still kept");
    }
    {
        const std::vector<int64_t> lens = {100, 200, 300, 400};
        const std::vector<uint64_t> stamps = {1, 2, 3, 4};
        const bool pinned[] = {false, true, true, false};
        check(spread_victim(lens.data(), stamps.data(), 4, 3, nullptr, pinned) ==
                  eviction_victim(stamps.data(), 4, 3, nullptr, pinned),
              "spread: every candidate pinned - the plain policy");
        check(spread_victim(lens.data(), stamps.data(), 2, 1, nullptr, nullptr) == 0,
              "spread: two items, one slot - the plain policy");
    }
    {
        const std::vector<uint64_t> stamps = {1, 2, 3, 4, 5, 6, 7};   // chat A: root + six turns, one over
        check(eviction_victim(stamps.data(), stamps.size(), 6) == 1,
              "over budget with fresh stamps: the oldest leaf leaves (the FIFO it was)");
    }
    {
        // chat B mounts through the root long after it was created; its stamp stays ancient
        const std::vector<uint64_t> stamps = {1, 100, 101, 102, 103, 104, 105};
        const size_t v = eviction_victim(stamps.data(), stamps.size(), 6);
        check(v == 1, "the root's stale stamp never makes it the victim");
        check(v != 0, "the root - the shared prefix - is never the victim");
    }
    {
        // the same chain after mounting checkpoint 1: its stamp jumps, the rotation moves to the next leaf
        const std::vector<uint64_t> stamped = {1, 8, 3, 4, 5, 6, 7};
        check(eviction_victim(stamped.data(), stamped.size(), 6) == 2,
              "after a mount, the rotation takes the next least recently used leaf");
    }
    {
        const std::vector<uint64_t> stamps = {1, 90, 91, 92};
        check(eviction_victim(stamps.data(), stamps.size(), 2) == 1,
              "a two-slot budget keeps root + newest and drops the leaf in between");
        check(eviction_victim(stamps.data(), stamps.size(), 1) == 0,
              "a one-slot budget has no pin: the oldest leaves, the newest point stays");
    }
    {
        const std::vector<uint64_t> stamps = {7, 3, 3, 5};
        const size_t a = eviction_victim(stamps.data(), stamps.size(), 4);
        const size_t b = eviction_victim(stamps.data(), stamps.size(), 4);
        check(a == 1 && b == 1, "ties among equally stale leaves: the earlier index, deterministically");
    }
    {   // --prompt-cache-tail: the tail checkpoint goes first; never the root, never the newest item
        const std::vector<uint64_t> st = {1, 2, 3, 4, 5, 6, 7};
        const bool t2[7] = {false, false, false, true, false, false, false};
        check(eviction_victim(st.data(), st.size(), 6, t2) == 3, "a stale tail checkpoint leaves before the oldest leaf");
        const bool t3[7] = {false, false, false, false, false, false, true};
        check(eviction_victim(st.data(), st.size(), 6, t3) == 1, "the newest item, even a tail, is not the victim");
        const bool t4[7] = {true, false, false, false, false, false, false};
        check(eviction_victim(st.data(), st.size(), 6, t4) == 1, "the root is never the victim, tail flag or not");
        check(eviction_victim(st.data(), st.size(), 6, nullptr) == 1, "no tail flags: the plain policy");
    }
    {   // pin=N: a pinned shared prefix is never the victim, however stale its stamp
        const std::vector<uint64_t> st = {1, 2, 30, 4, 5, 6, 7};
        const bool pin1[7] = {false, true, false, false, false, false, false};
        check(eviction_victim(st.data(), st.size(), 6, nullptr, pin1) == 3,
              "the oldest checkpoint is pinned: the next least recently used leaves");
        check(eviction_victim(st.data(), st.size(), 6, nullptr, nullptr) == 1, "no pin flags: the plain policy");
        const bool pin2[7] = {false, true, false, true, false, false, false};
        check(eviction_victim(st.data(), st.size(), 6, nullptr, pin2) == 4, "two pins: the third oldest leaves");
        const bool tail3[7] = {false, false, false, true, false, false, false};
        check(eviction_victim(st.data(), st.size(), 6, tail3, pin2) == 4, "a pinned item is not taken as the tail either");
        const bool all[4] = {false, true, true, true};
        const std::vector<uint64_t> s4 = {1, 9, 3, 5};
        check(eviction_victim(s4.data(), s4.size(), 4, nullptr, all) == 2, "everything pinned: the oldest pin leaves, never the root");
        check(eviction_victim(s4.data(), s4.size(), 1, nullptr, all) == 0, "a one-slot budget keeps no pin: the oldest leaves");
    }
    {
        const uint64_t stamps[] = {1, 10, 20, 30, 40};
        const bool tail[] = {false, false, false, true, false};
        const bool pinned[] = {false, true, false, false, false};
        const size_t r = strata::program::conv_cache::recent_tail_victim(stamps, 5, 4, tail, pinned);
        check(r == 2, "pinned older candidate skipped");
    }
    {
        const uint64_t stamps[] = {1, 10, 20, 30, 40};
        const bool tail[] = {false, false, false, true, false};
        const bool pinned[] = {false, false, false, false, false};
        const size_t r = strata::program::conv_cache::recent_tail_victim(stamps, 5, 2, tail, pinned);
        check(r == 3, "small cap falls back to tail");
    }
    {
        const uint64_t stamps[] = {1, 30, 10, 20, 40};
        const bool pinned[] = {false, false, false, false, false};
        const size_t r = strata::program::conv_cache::recent_tail_victim(stamps, 5, 4, nullptr, pinned);
        check(r == 2, "no tail falls back to LRU");
    }
    {
        const uint64_t stamps[] = {1, 30, 40, 20, 50};
        const bool tail[] = {false, false, false, true, false};
        const bool pinned[] = {false, false, false, false, false};
        const size_t r = strata::program::conv_cache::recent_tail_victim(stamps, 5, 4, tail, pinned);
        check(r == 3, "old tail has no older victim and falls back");
    }
    {
        const uint64_t stamps[] = {1, 10, 20, 30, 40};
        const bool tail[] = {false, false, true, false, false};
        const bool pinned[] = {false, false, false, false, false};
        const size_t r = strata::program::conv_cache::recent_tail_victim(stamps, 5, 4, tail, pinned);
        check(r == 2, "unflagged preceding tail uses existing policy");
    }
    {
        const uint64_t st[] = {1, 2, 3, 4};
        const bool tail[] = {false, false, true, false};
        const bool pin[] = {false, true, false, false};
        using strata::program::conv_cache::recent_tail_victim;
        check(eviction_victim(st, 4, 3, tail) == 2, "existing policy still drops the adjacent tail");
        check(recent_tail_victim(st, 4, 3, tail, nullptr) == 1, "a new turn keeps the adjacent tail");
        check(recent_tail_victim(st, 4, 3, tail, pin) == 2, "no rescue at the expense of a pin");
    }
    {
        const uint64_t st[] = {1, 2, 3};
        const bool tail[] = {false, true, false};
        int64_t marker = 16000;
        using strata::program::conv_cache::forget_evicted_tail;
        forget_evicted_tail(marker, false);
        check(marker == 16000, "evicting an older periodic item leaves the tail intact");
        forget_evicted_tail(marker, tail[eviction_victim(st, 3, 2, tail)]);
        check(marker == -1, "a new periodic checkpoint at 16000 cannot inherit the old marker");
    }
    // ================= new tests: protect_adjacent_tail / spread_recent_tail_victim_v2 =================
    {
        const int64_t lens[] = {100, 200, 300, 400, 500, 600};
        const uint64_t stamps[] = {1, 2, 3, 4, 5, 6};
        const bool tail[] = {false, false, false, false, true, false};   // protected tail at n-2 = 4
        const bool pinned[] = {false, false, true, false, false, false};
        check(protect_adjacent_tail(stamps, 6, 5, tail, pinned),
              "tail protection condition (cap>=3,n>=4,adjacent tail,other candidate)");
        const size_t v2 = spread_recent_tail_victim_v2(lens, stamps, 6, 5, tail, pinned);
        check(v2 == 3, "v2 normalized gap picks the dense interior point 400, skipping pin 300");
        check(v2 != 0 && v2 != 5 && v2 != 4 && !pinned[v2], "v2: never root/newest/tail/pinned");
    }
    {
        // no other unpinned candidate: protection does not trigger -> existing spread_victim drops the tail
        const int64_t lens[] = {100, 200, 300, 400};
        const uint64_t stamps[] = {1, 2, 3, 4};
        const bool tail[] = {false, false, true, false};
        const bool pinned[] = {false, true, false, false};
        check(!protect_adjacent_tail(stamps, 4, 3, tail, pinned), "no rescue at the expense of a pin (protection off)");
        check(spread_recent_tail_victim_v2(lens, stamps, 4, 3, tail, pinned) == 2,
              "v2 falls back to drop the unprotected tail when only candidates are pinned");
    }
    {
        // cap edges, n<4, no tail, non-adjacent stale tail: all fall back to spread_victim exactly
        const int64_t lens[] = {100, 200, 300, 400, 500};
        const uint64_t stamps[] = {1, 2, 3, 4, 5};
        const bool cap_tail[] = {false, false, false, true, false};
        const bool nonadj_tail[] = {false, false, true, false, false};
        check(!protect_adjacent_tail(stamps, 5, 1, cap_tail, nullptr), "cap=1 disables tail protection");
        check(spread_recent_tail_victim_v2(lens, stamps, 5, 1, cap_tail, nullptr) ==
                  spread_victim(lens, stamps, 5, 1, cap_tail, nullptr), "v2 cap=1 falls back to spread_victim");
        check(!protect_adjacent_tail(stamps, 5, 2, cap_tail, nullptr), "cap=2 disables tail protection");
        check(spread_recent_tail_victim_v2(lens, stamps, 5, 2, cap_tail, nullptr) ==
                  spread_victim(lens, stamps, 5, 2, cap_tail, nullptr), "v2 cap=2 falls back to spread_victim");
        check(protect_adjacent_tail(stamps, 5, 3, cap_tail, nullptr), "cap=3 enables tail protection");
        check(!protect_adjacent_tail(stamps, 3, 3, cap_tail, nullptr), "n<4 disables tail protection");
        const int64_t l3[] = {100, 200, 300};
        const bool t3[] = {false, true, false};
        check(spread_recent_tail_victim_v2(l3, stamps, 3, 2, t3, nullptr) ==
                  spread_victim(l3, stamps, 3, 2, t3, nullptr), "v2 n=3 falls back to spread_victim");
        check(spread_recent_tail_victim_v2(lens, stamps, 5, 4, nullptr, nullptr) ==
                  spread_victim(lens, stamps, 5, 4, nullptr, nullptr), "v2 no tail: identical to spread_victim");
        check(!protect_adjacent_tail(stamps, 5, 4, nonadj_tail, nullptr), "non-adjacent tail does not trigger protection");
        check(spread_recent_tail_victim_v2(lens, stamps, 5, 4, nonadj_tail, nullptr) == 2,
              "v2 non-adjacent stale tail still leaves first");
    }
    {
        // lens[i] <= 0 guard: a non-positive candidate must be skipped before dividing
        const int64_t lens[] = {100, -5, 300, 400, 500, 600};
        const uint64_t stamps[] = {1, 2, 3, 4, 5, 6};
        const bool tail[] = {false, false, false, false, true, false};
        const size_t v = spread_recent_tail_victim_v2(lens, stamps, 6, 5, tail, nullptr);
        check(v == 3, "v2 skips lens[i] <= 0 candidate (no division by zero / negative gap)");
        const int64_t lens0[] = {100, 0, 300, 400, 500, 600};
        check(spread_recent_tail_victim_v2(lens0, stamps, 6, 5, tail, nullptr) == 3,
              "v2 skips lens[i] == 0 candidate too");
    }
    {
        // tail-eviction marker clearing under v2
        const int64_t lens[] = {100, 200, 300};
        const uint64_t st[] = {1, 2, 3};
        const bool tail[] = {false, true, false};
        const size_t v = spread_recent_tail_victim_v2(lens, st, 3, 2, tail, nullptr);
        int64_t marker = 300;
        forget_evicted_tail(marker, tail[v]);
        check(v == 1 && marker == -1, "v2: evicted tail clears the length marker");
        const int64_t lens4[] = {100, 200, 300, 400};
        const uint64_t st4[] = {1, 2, 3, 4};
        const bool t4[] = {false, false, true, false};
        const bool p4[] = {false, true, false, false};
        const size_t v4 = spread_recent_tail_victim_v2(lens4, st4, 4, 3, t4, p4);
        int64_t marker2 = 300;
        forget_evicted_tail(marker2, t4[v4]);
        check(v4 == 2 && marker2 == -1, "v2: all other candidates pinned -> tail evicted and marker cleared");
    }
    {
        // exact GSQ 120K 30K->60K chain replay
        const GsqOutcome a = replay_gsq_30k_60k("plain");
        const GsqOutcome b = replay_gsq_30k_60k("recent_tail");
        const GsqOutcome s2 = replay_gsq_30k_60k("spread_recent_tail_v2");
        check(a.tail_edit_reuse == 110592 && a.revert_reuse == 110592,
              "GSQ replay A plain matches measured reuse (110592 tail edit/restore)");
        check(b.tail_edit_reuse == 116736 && b.revert_reuse == 120064,
              "GSQ replay B recent_tail matches measured reuse (116736 / 120064)");
        check(a.has_53760_after_early30 && a.early60_reuse == 53760 && a.early60_fresh == 69132,
              "GSQ replay A plain keeps 53760 -> early60 fresh 69132 (measured)");
        check(!b.has_53760_after_early30 && b.early60_reuse == 18432 && b.early60_fresh == 104460,
              "GSQ replay B recent_tail loses 53760 -> early60 fresh 104460 (+47.16% regression)");
        check(s2.tail_edit_reuse == 116736 && s2.revert_reuse == 120064,
              "v2 preserves the tail-edit/restore gains (116736 / 120064)");
        check(s2.has_53760_after_early30 && s2.early60_reuse == 53760 && s2.early60_fresh == 69132,
              "v2 keeps 53760 -> early60 fresh 69132 (regression eliminated)");
        check(s2.tail_ckpt_len_after_early30 == 118528,
              "v2 keeps the recent tail checkpoint 118528 alive after early30");
    }
    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}
