#include <cstdio>
#include <cstdint>
#include "strata/core/residency_budget.hpp"

#define CHECK(expr)                                                        \
    do {                                                                   \
        if (!(expr)) {                                                     \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);   \
            return 1;                                                      \
        }                                                                  \
    } while (0)

int main() {
    using strata::core::keep_compact_kv;
    using strata::core::compact_kv_floor;
    CHECK(compact_kv_floor(800, 400, 1600) == 400);
    CHECK(compact_kv_floor(800, 401, 1600) == 0);
    CHECK(compact_kv_floor(800, 400, 800) == 0);
    CHECK(compact_kv_floor(801, 200, 1600) == 0);
    CHECK(compact_kv_floor(800, 0, 1600) == 0);

    // Exact boundary, +/-1, and free above reserve.
    CHECK(!keep_compact_kv(10, 10, 1000, 1000, 100, 100));
    CHECK( keep_compact_kv(10, 10, 1000, 1000, 101, 100));
    CHECK(!keep_compact_kv(10, 10, 1000, 1000, 99, 100));
    CHECK(!keep_compact_kv(7, 7, 1005, 1000, 105, 100));
    CHECK( keep_compact_kv(7, 7, 1005, 1000, 106, 100));
    CHECK(!keep_compact_kv(7, 7, 1005, 1000, 104, 100));

    // Tolerance edges.
    CHECK( keep_compact_kv(1, 1, 1000, 1000, 1000, 0));
    CHECK(!keep_compact_kv(1, 1, 1001, 1000, 1, 0));
    CHECK( keep_compact_kv(1, 1, 1001, 1000, 2, 0));
    CHECK(!keep_compact_kv(1, 1, 1000, 1000, 999, 999));
    CHECK( keep_compact_kv(1, 1, 1000, 1000, 1000, 999));

    // Invalid, partial, under budget, and enough for normal.
    CHECK(!keep_compact_kv(0, 0, 1000, 1000, 1, 0));
    CHECK(!keep_compact_kv(-1, -1, 1000, 1000, 1, 0));
    CHECK(!keep_compact_kv(10, 9, 1000, 1000, 1000, 100));
    CHECK(!keep_compact_kv(9, 10, 1000, 1000, 1000, 100));
    CHECK(!keep_compact_kv(10, 10, 999, 1000, 1000, 100));
    CHECK(!keep_compact_kv(10, 10, 1000, 0, 1, 0));
    CHECK(!keep_compact_kv(10, 10, 1000, -1, 1, 0));
    CHECK(!keep_compact_kv(10, 10, 1000, 1000, 0, 100));
    CHECK(!keep_compact_kv(10, 10, 1000, 1000, -5, 100));
    CHECK(!keep_compact_kv(10, 10, 1000, 1000, 500, -1));
    CHECK(!keep_compact_kv(10, 10, 1000, 1000, 500, 1000));
    CHECK(!keep_compact_kv(10, 10, 1000, 1000, 500, 1001));
    CHECK(!keep_compact_kv(10, 10, 5000, 1000, 1, 100));

    // INT64_MAX without additive overflow.
    constexpr int64_t M = INT64_MAX;
    CHECK(!keep_compact_kv(3, 3, M, M, M - 1, M - 1));
    CHECK( keep_compact_kv(3, 3, M, M, M, M - 1));
    CHECK(!keep_compact_kv(3, 3, M, M - 100, 101, M - 200));
    CHECK( keep_compact_kv(3, 3, M, M - 100, M, M - 200));

    // Huge values and exact huge boundary.
    constexpr int64_t H = 9000000000000000000LL;
    CHECK(!keep_compact_kv(5, 5, H, H - 1000, H - 1000, H - 2000));
    CHECK( keep_compact_kv(5, 5, H, H - 1000, H - 999, H - 2000));
    CHECK(!keep_compact_kv(5, 5, H, H - 1000, H - 1001, H - 2000));
    CHECK( keep_compact_kv(5, 5, H, H - 1000, H, H - 2000));

    using strata::core::retry_cache_bytes;
    constexpr int64_t mb = 1LL << 20;
    CHECK(retry_cache_bytes(12000*mb, 2900*mb, 3000*mb, 368*mb, 0) == 11468*mb);
    CHECK(retry_cache_bytes(12000*mb, 2900*mb, 3000*mb, 0, 0) == 0);
    CHECK(retry_cache_bytes(12000*mb, 3000*mb, 3000*mb, 368*mb, 0) == 0);
    CHECK(retry_cache_bytes(12000*mb, 0, 100*mb, 1*mb, 1) == 10976*mb);
    CHECK(retry_cache_bytes(12000*mb, 0, 100*mb, 1*mb, 3) == 9000*mb);
    CHECK(retry_cache_bytes(12000*mb, 0, 3000*mb, 368*mb, 1) == 8568*mb);
    CHECK(retry_cache_bytes(M, 0, M - 1, 2, 1) == 0);
    CHECK(retry_cache_bytes(M, 20*mb, 20*mb+1, 1, 0) == M - 64*mb - 2);
    CHECK(retry_cache_bytes(100*mb, 20*mb, 55*mb, mb, 0) == 0);

    std::printf("all tests passed\n");
    return 0;
}
