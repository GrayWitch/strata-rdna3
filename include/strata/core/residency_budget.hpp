#pragma once
#include <cstdint>

namespace strata::core {

constexpr int64_t compact_kv_floor(int64_t normal, int64_t min_resident, int64_t context) {
    return (normal > 0 && min_resident > 0 && context > normal &&
            normal % 2 == 0 && normal / 2 >= min_resident)
               ? normal / 2
               : 0;
}

// Only trade KV pages for a complete cache, never to squeeze in a few more slots.
// The regular layout gets its existing tolerance; the compact one must meet the full reserve.
constexpr bool keep_compact_kv(int64_t loaded_slots,
                               int64_t total_slots,
                               int64_t free_bytes,
                               int64_t reserve_bytes,
                               int64_t grow_bytes,
                               int64_t tolerance_bytes) {
    if (loaded_slots <= 0 || total_slots <= 0 || loaded_slots != total_slots) {
        return false;
    }
    if (reserve_bytes <= 0 || free_bytes < reserve_bytes) {
        return false;
    }
    if (grow_bytes <= 0) {
        return false;
    }
    if (tolerance_bytes < 0 || tolerance_bytes >= reserve_bytes) {
        return false;
    }

    const int64_t floor_bytes = reserve_bytes - tolerance_bytes;
    return (free_bytes - grow_bytes) < floor_bytes;
}

// A compact trial fell below the reserve after touching every slot. Refund
// both the observed deficit and the cost of restoring normal KV before retrying.
constexpr int64_t retry_cache_bytes(int64_t size, int64_t free, int64_t target, int64_t grow, int zero_reads) {
    if (size < 0 || free < 0 || target < 0 || grow < 0 || zero_reads < 0) return 0;
    if (free >= target || grow <= 0) return 0;
    if (size == 0) return 0;

    int64_t refund = target - free;
    if (refund >= size) return 0;

    if (grow >= size - refund) return 0;
    refund += grow;

    constexpr int64_t kChunk = 64LL * 1024LL * 1024LL;
    if (kChunk >= size - refund) return 0;
    refund += kChunk;

    if (free < 16LL * 1024LL * 1024LL) {
        const int64_t minimum = (zero_reads == 1 || zero_reads == 2)
            ? 1024LL * 1024LL * 1024LL
            : size / 4LL;
        if (refund < minimum) refund = minimum;
    }

    return refund >= size ? 0 : size - refund;
}

} // namespace strata::core
