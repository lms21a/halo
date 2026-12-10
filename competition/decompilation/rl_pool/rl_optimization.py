"""Fresh Stage 3-5 optimization training functions for the GCC-only RL decompilation pool."""

from corpus import Item, read_cases, scalar_cases, write_cases


def items() -> list[Item]:
    rows: list[Item] = []

    def add(
        number: int, stage: int, name: str, kind: str, skills: str, body: str, cases, alphabet: bytes = b""
    ) -> None:
        rows.append(
            Item(
                f"r{number:03d}",
                name,
                "optimization",
                kind,
                body,
                cases,
                alphabet=alphabet,
                stage=stage,
                skills=tuple(skills.split()),
            )
        )

    # --- Stage 3 (r001..r010) ---

    add(
        1,
        3,
        "stock_cooldown_fee",
        "read",
        "recurrence loop-state signedness bounds",
        """
        if (n < 2) return 0;
        int32_t hold = -(int32_t)p[0];
        int32_t cool = -1000000;
        int32_t idle = 0;
        for (size_t i = 1; i < n; i++) {
            int32_t price = (int32_t)p[i];
            int32_t next_hold = hold;
            if (idle - price > next_hold) next_hold = idle - price;
            int32_t next_cool = hold + price - 3;
            int32_t next_idle = idle > cool ? idle : cool;
            hold = next_hold;
            cool = next_cool;
            idle = next_idle;
        }
        return idle > cool ? idle : cool;
        """,
        read_cases(
            b"",
            [10],
            [10, 12],
            [10, 20, 15, 30],
            [5, 25, 20, 40, 10, 50],
            [50, 40, 30, 20],
            [1, 10, 2, 11, 3, 12, 4, 13],
        ),
        bytes(range(0, 64, 3)),
    )

    add(
        2,
        3,
        "greedy_jump_layers",
        "write",
        "loop-state bounds buffer-writes early-exit",
        """
        size_t lim = (size_t)(x & 3u) + 1u;
        if (n == 0) return -1;
        size_t lo = 0, hi = 0;
        uint8_t step = 0;
        while (lo <= hi && hi < n) {
            size_t reach = hi;
            for (size_t i = lo; i <= hi; i++) {
                size_t span = (size_t)(p[i] & 7u) + lim - 1u;
                if (i + span > reach) reach = i + span;
                p[i] = step;
            }
            if (hi >= n - 1) return (int32_t)step;
            if (reach <= hi) {
                for (size_t i = hi + 1; i < n; i++) p[i] = (uint8_t)(250u + (i & 3u));
                return -1;
            }
            lo = hi + 1;
            hi = reach < n ? reach : n - 1;
            step++;
        }
        return (int32_t)step;
        """,
        write_cases(
            (0, b""),
            (0, [3]),
            (0, [0, 5, 5]),
            (0, [2, 1, 1, 3, 1, 0]),
            (1, [0, 0, 2, 0, 1]),
            (2, [1, 0, 0, 1, 0, 0, 1]),
        ),
        bytes([0, 1, 2, 3, 4, 5]),
    )

    add(
        3,
        3,
        "max_subarray_one_skip",
        "read",
        "recurrence signedness loop-state bounds",
        """
        if (n == 0) return 0;
        int32_t keep = (int32_t)p[0] - 100;
        int32_t drop = -1000000;
        int32_t best = keep;
        for (size_t i = 1; i < n; i++) {
            int32_t v = (int32_t)p[i] - 100;
            int32_t next_drop = drop + v;
            if (keep > next_drop) next_drop = keep;
            int32_t next_keep = keep > 0 ? keep + v : v;
            keep = next_keep;
            drop = next_drop;
            if (keep > best) best = keep;
            if (drop > best) best = drop;
        }
        return best;
        """,
        read_cases(
            b"",
            [50],
            [120, 20, 130],
            [110, 110, 0, 115, 115],
            [80, 90, 85, 70],
            [150, 10, 10, 150],
        ),
        bytes(range(40, 160, 5)),
    )

    add(
        4,
        3,
        "three_coin_min_count",
        "scalar",
        "recurrence bit-fields bounds nested-loops",
        """
        uint32_t target = x & 127u;
        uint32_t c0 = 1u + (y & 7u);
        uint32_t c1 = c0 + 1u + ((y >> 3) & 7u);
        uint32_t c2 = c1 + 1u + ((y >> 6) & 15u);
        uint16_t dp[128];
        dp[0] = 0;
        for (uint32_t s = 1; s <= target; s++) {
            uint16_t best = 500u;
            if (s >= c0 && dp[s - c0] + 1u < best) best = (uint16_t)(dp[s - c0] + 1u);
            if (s >= c1 && dp[s - c1] + 1u < best) best = (uint16_t)(dp[s - c1] + 1u);
            if (s >= c2 && dp[s - c2] + 1u < best) best = (uint16_t)(dp[s - c2] + 1u);
            dp[s] = best;
        }
        return dp[target] >= 500u ? -1 : (int32_t)dp[target];
        """,
        scalar_cases(
            (0, 0),
            (1, 1),
            (11, (2 << 6) | (1 << 3) | 1),
            (63, (5 << 6) | (3 << 3) | 2),
            (127, (15 << 6) | (7 << 3) | 7),
            (7, (0 << 6) | (0 << 3) | 3),
        ),
    )

    add(
        5,
        3,
        "two_pass_rating_rewards",
        "write",
        "buffer-writes ordering loop-state bounds",
        """
        (void)x;
        size_t m = n <= 64 ? n : 64;
        if (m == 0) return 0;
        uint16_t rate[64];
        for (size_t i = 0; i < m; i++) {
            uint16_t cur = p[i];
            rate[i] = cur;
            if (i > 0 && cur > rate[i - 1]) {
                uint32_t nxt = (uint32_t)p[i - 1] + 1u;
                p[i] = (uint8_t)(nxt < 255u ? nxt : 255u);
            } else {
                p[i] = 1u;
            }
        }
        int32_t total = (int32_t)p[m - 1];
        for (size_t i = m - 1; i > 0; i--) {
            if (rate[i - 1] > rate[i]) {
                uint32_t need = (uint32_t)p[i] + 1u;
                if (need > 255u) need = 255u;
                if (need > p[i - 1]) p[i - 1] = (uint8_t)need;
            }
            total += (int32_t)p[i - 1];
        }
        return total;
        """,
        write_cases(
            (0, b""),
            (0, [5]),
            (0, [1, 2, 3, 4]),
            (0, [4, 3, 2, 1]),
            (0, [3, 3, 5, 2, 1, 4]),
            (0, [10, 20, 20, 15, 10, 25, 30]),
        ),
        bytes(range(12)),
    )

    add(
        6,
        3,
        "ring_nonadjacent_gain",
        "read",
        "recurrence bounds loop-state",
        """
        if (n == 0) return 0;
        if (n == 1) return (int32_t)p[0];
        int32_t a0 = 0, a1 = 0;
        for (size_t i = 0; i < n - 1; i++) {
            int32_t take = a0 + (int32_t)p[i];
            int32_t next = take > a1 ? take : a1;
            a0 = a1;
            a1 = next;
        }
        int32_t b0 = 0, b1 = 0;
        for (size_t i = 1; i < n; i++) {
            int32_t take = b0 + (int32_t)p[i];
            int32_t next = take > b1 ? take : b1;
            b0 = b1;
            b1 = next;
        }
        return a1 > b1 ? a1 : b1;
        """,
        read_cases(
            b"",
            [42],
            [10, 25],
            [20, 5, 20],
            [12, 30, 15, 25, 10],
            [100, 1, 1, 100, 1],
        ),
        bytes(range(0, 100, 5)),
    )

    add(
        7,
        3,
        "first_fit_bin_label",
        "write",
        "nested-loops buffer-writes loop-state bounds",
        """
        size_t m = n <= 64 ? n : 64;
        if (m == 0) return 0;
        uint16_t cap = (uint16_t)(32u + (x & 31u));
        uint16_t rem[64];
        size_t bins = 0;
        for (size_t i = 0; i < m; i++) {
            uint16_t sz = (uint16_t)((p[i] & 31u) + 1u);
            size_t chosen = bins;
            for (size_t b = 0; b < bins; b++) {
                if (rem[b] >= sz) {
                    chosen = b;
                    break;
                }
            }
            if (chosen == bins) {
                rem[bins] = (uint16_t)(cap - sz);
                bins++;
            } else {
                rem[chosen] = (uint16_t)(rem[chosen] - sz);
            }
            p[i] = (uint8_t)(chosen + 1u);
        }
        return (int32_t)bins;
        """,
        write_cases(
            (0, b""),
            (0, [31]),
            (0, [20, 20, 10, 10]),
            (16, [30, 15, 18, 12, 25, 20]),
            (31, [10, 10, 10, 10, 10, 10, 10]),
        ),
        bytes(range(32)),
    )

    add(
        8,
        3,
        "circular_tour_origin",
        "read",
        "loop-state signedness early-exit bounds",
        """
        size_t stations = n / 2;
        if (stations == 0) return -1;
        int32_t total = 0;
        int32_t tank = 0;
        size_t start = 0;
        for (size_t i = 0; i < stations; i++) {
            int32_t diff = (int32_t)p[2 * i] - (int32_t)p[2 * i + 1];
            total += diff;
            tank += diff;
            if (tank < 0) {
                start = i + 1;
                tank = 0;
            }
        }
        if (total < 0 || start >= stations) return -1;
        return (int32_t)start;
        """,
        read_cases(
            b"",
            [5],
            [3, 5],
            [5, 3],
            [1, 3, 2, 4, 6, 1, 2, 3],
            [4, 4, 2, 5, 7, 2, 1, 3],
            [2, 5, 2, 5, 2, 5],
        ),
        bytes(range(16)),
    )

    add(
        9,
        3,
        "bitmask_stair_min_cost",
        "scalar",
        "recurrence bit-fields loop-state bounds",
        """
        uint32_t surcharge = 3u + (y & 7u);
        uint32_t hazards = y >> 3;
        int32_t d0 = 0, d1 = 0, d2 = 0;
        for (uint32_t i = 0; i < 24u; i++) {
            int32_t cost = 1;
            if ((x >> i) & 1u) cost += (int32_t)surcharge;
            if ((hazards >> i) & 1u) cost += 2;
            int32_t prev = d2;
            if (d1 < prev) prev = d1;
            if (d0 < prev) prev = d0;
            int32_t cur = prev + cost;
            d0 = d1;
            d1 = d2;
            d2 = cur;
        }
        int32_t ans = d2;
        if (d1 < ans) ans = d1;
        if (d0 < ans) ans = d0;
        return ans;
        """,
        scalar_cases(
            (0, 0),
            (0xFFFFFF, 7),
            (0xAAAAAA, 0x555555),
            (0x924924, 0x249249),
            (0x00FF00, 0x0FF003),
            (0x123456, 0x789ABC),
        ),
    )

    add(
        10,
        3,
        "online_budget_exchange",
        "write",
        "nested-loops buffer-writes loop-state packed-output",
        """
        size_t m = n <= 64 ? n : 64;
        uint32_t budget = (x & 511u) + 16u;
        uint64_t picked = 0;
        uint32_t spent = 0;
        uint32_t count = 0;
        for (size_t i = 0; i < m; i++) {
            uint32_t cost = (uint32_t)p[i] + 1u;
            if (spent + cost <= budget) {
                picked |= (uint64_t)1u << i;
                spent += cost;
                count++;
            } else if (count > 0) {
                size_t worst = m;
                uint32_t max_c = cost;
                for (size_t j = 0; j < i; j++) {
                    if ((picked >> j) & 1u) {
                        uint32_t cj = (uint32_t)p[j] + 1u;
                        if (cj > max_c) {
                            max_c = cj;
                            worst = j;
                        }
                    }
                }
                if (worst < m) {
                    picked &= ~((uint64_t)1u << worst);
                    picked |= (uint64_t)1u << i;
                    spent = spent - max_c + cost;
                }
            }
        }
        for (size_t i = 0; i < m; i++) {
            p[i] = (uint8_t)((picked >> i) & 1u);
        }
        return (int32_t)((count << 12) | (budget - spent));
        """,
        write_cases(
            (0, b""),
            (0, [50, 50, 50]),
            (32, [40, 10, 12, 8, 5, 30]),
            (64, [20, 20, 20, 20, 5, 5, 5]),
            (100, [90, 80, 15, 15, 15, 15, 10]),
        ),
        bytes(range(0, 80, 4)),
    )

    # --- Stage 4 (r011..r024) ---

    add(
        11,
        4,
        "spaced_indep_set_trace",
        "write",
        "recurrence tie-breaking buffer-writes loop-state",
        """
        size_t m = n <= 64 ? n : 64;
        if (m == 0) return 0;
        size_t gap = (size_t)(x & 3u) + 1u;
        int32_t score[64];
        uint8_t cnt[64];
        uint64_t take_bit = 0;
        for (size_t i = 0; i < m; i++) {
            int32_t w = (int32_t)p[i] + 1;
            int32_t t_sc = w;
            uint8_t t_cn = 1u;
            if (i > gap) {
                t_sc += score[i - gap - 1];
                t_cn = (uint8_t)(cnt[i - gap - 1] + 1u);
            }
            int32_t s_sc = i > 0 ? score[i - 1] : 0;
            uint8_t s_cn = i > 0 ? cnt[i - 1] : 0u;
            if (t_sc > s_sc || (t_sc == s_sc && t_cn < s_cn)) {
                score[i] = t_sc;
                cnt[i] = t_cn;
                take_bit |= (uint64_t)1u << i;
            } else {
                score[i] = s_sc;
                cnt[i] = s_cn;
            }
        }
        uint64_t chosen = 0;
        size_t cur = m;
        while (cur > 0) {
            size_t idx = cur - 1;
            if ((take_bit >> idx) & 1u) {
                chosen |= (uint64_t)1u << idx;
                cur = idx > gap ? idx - gap : 0;
            } else {
                cur = idx;
            }
        }
        for (size_t i = 0; i < m; i++) {
            p[i] = (uint8_t)((chosen >> i) & 1u);
        }
        return score[m - 1];
        """,
        write_cases(
            (0, b""),
            (0, [10]),
            (0, [10, 20, 10, 20, 10]),
            (1, [5, 10, 10, 5, 12, 8, 9]),
            (2, [30, 10, 10, 30, 10, 10, 30]),
            (3, [8, 9, 8, 9, 8, 9, 8, 9]),
        ),
        bytes(range(0, 64, 4)),
    )

    add(
        12,
        4,
        "knapsack_pair_budget",
        "read",
        "recurrence nested-loops bounds loop-state",
        """
        size_t k = n / 2;
        if (k == 0) return 0;
        if (k > 32) k = 32;
        int32_t dp[33];
        for (size_t w = 0; w <= 32; w++) dp[w] = (int32_t)w * 0 + 1;
        for (size_t w = 0; w <= 32; w++) dp[w] -= 1;
        for (size_t i = 0; i < k; i++) {
            size_t wt = (size_t)(p[2 * i] & 15u) + 1u;
            int32_t val = (int32_t)p[2 * i + 1];
            for (size_t w = 32; w >= wt; w--) {
                int32_t cand = dp[w - wt] + val;
                if (cand > dp[w]) dp[w] = cand;
            }
        }
        return dp[32];
        """,
        read_cases(
            b"",
            [5],
            [0, 50],
            [15, 40, 15, 45, 7, 30, 7, 35],
            [3, 10, 4, 15, 5, 22, 6, 28, 7, 30],
            [15, 100, 15, 100, 15, 100],
        ),
        bytes(range(0, 128, 4)),
    )

    add(
        13,
        4,
        "knapsack_mask_reconstruct",
        "write",
        "recurrence nested-loops bit-fields buffer-writes",
        """
        size_t k = n / 2;
        if (k == 0) return 0;
        if (k > 24) k = 24;
        size_t cap = (size_t)(x & 31u) + 1u;
        int32_t dp[33];
        uint32_t mask[33];
        for (size_t w = 0; w <= cap; w++) {
            dp[w] = -1000000;
            mask[w] = 0u;
        }
        dp[0] = 0;
        for (size_t i = 0; i < k; i++) {
            size_t wt = (size_t)(p[2 * i] & 7u) + 1u;
            int32_t val = (int32_t)p[2 * i + 1] + 1;
            for (size_t w = cap; w >= wt; w--) {
                if (dp[w - wt] >= 0) {
                    int32_t cand = dp[w - wt] + val;
                    if (cand > dp[w]) {
                        dp[w] = cand;
                        mask[w] = mask[w - wt] | (1u << i);
                    }
                }
            }
        }
        int32_t best = 0;
        uint32_t best_mask = 0u;
        for (size_t w = 1; w <= cap; w++) {
            if (dp[w] > best) {
                best = dp[w];
                best_mask = mask[w];
            }
        }
        for (size_t i = 0; i < k; i++) {
            uint8_t taken = (uint8_t)((best_mask >> i) & 1u);
            p[2 * i] = taken;
            if (!taken) p[2 * i + 1] = 0u;
        }
        return best;
        """,
        write_cases(
            (0, b""),
            (10, [3]),
            (10, [2, 20, 4, 35, 3, 25, 5, 40]),
            (5, [7, 90, 2, 15, 2, 16, 1, 10]),
            (20, [1, 5, 2, 12, 3, 19, 4, 24, 5, 33, 6, 39]),
        ),
        bytes(range(0, 64, 3)),
    )

    add(
        14,
        4,
        "disjoint_two_window_max",
        "read",
        "recurrence loop-state bounds nested-loops",
        """
        if (n < 8) return -1;
        size_t m = n <= 64 ? n : 64;
        int32_t pref[65];
        pref[0] = 0;
        for (size_t i = 0; i < m; i++) pref[i + 1] = pref[i] + (int32_t)p[i];
        int32_t best = -1000000;
        int32_t max3 = -1000000;
        for (size_t i = 3; i + 5 <= m; i++) {
            int32_t w3 = pref[i] - pref[i - 3];
            if (w3 > max3) max3 = w3;
            int32_t w5 = pref[i + 5] - pref[i];
            if (max3 + w5 > best) best = max3 + w5;
        }
        int32_t max5 = -1000000;
        for (size_t i = 5; i + 3 <= m; i++) {
            int32_t w5 = pref[i] - pref[i - 5];
            if (w5 > max5) max5 = w5;
            int32_t w3 = pref[i + 3] - pref[i];
            if (max5 + w3 > best) best = max5 + w3;
        }
        return best;
        """,
        read_cases(
            b"",
            [10, 20, 30],
            [1, 2, 3, 4, 5, 6, 7],
            [10, 10, 10, 1, 20, 20, 20, 20, 20],
            [50, 50, 50, 50, 50, 1, 40, 40, 40],
            [5, 30, 5, 30, 5, 30, 5, 30, 5, 30],
        ),
        bytes(range(0, 64, 3)),
    )

    add(
        15,
        4,
        "min_spread_segment_dp",
        "read",
        "recurrence nested-loops bounds loop-state",
        """
        size_t m = n <= 32 ? n : 32;
        if (m == 0) return 0;
        int32_t dp[33];
        dp[0] = 0;
        for (size_t i = 1; i <= m; i++) {
            int32_t best = 1000000000;
            uint8_t lo = p[i - 1], hi = p[i - 1];
            size_t max_len = i < 4 ? i : 4;
            for (size_t len = 1; len <= max_len; len++) {
                uint8_t v = p[i - len];
                if (v < lo) lo = v;
                if (v > hi) hi = v;
                int32_t seg = (int32_t)(hi - lo) * (int32_t)len + 8;
                int32_t cand = dp[i - len] + seg;
                if (cand < best) best = cand;
            }
            dp[i] = best;
        }
        return dp[m];
        """,
        read_cases(
            b"",
            [10],
            [10, 12, 11, 50, 52, 51],
            [0, 100, 0, 100, 0],
            [20, 20, 20, 20, 20, 20],
            [1, 5, 9, 13, 17, 21, 25, 29],
        ),
        bytes(range(0, 64, 3)),
    )

    add(
        16,
        4,
        "quadratic_block_split_mark",
        "write",
        "recurrence nested-loops buffer-writes tie-breaking",
        """
        size_t m = n <= 48 ? n : 48;
        if (m == 0) return 0;
        int32_t target = (int32_t)(x & 127u) + 16;
        int32_t dp[49];
        uint8_t prev[49];
        dp[0] = 0;
        prev[0] = 0;
        for (size_t i = 1; i <= m; i++) {
            int32_t best = 1000000000;
            uint8_t best_p = (uint8_t)(i - 1);
            int32_t sum = 0;
            size_t lim = i < 4 ? i : 4;
            for (size_t len = 1; len <= lim; len++) {
                sum += (int32_t)(p[i - len] & 63u);
                int32_t diff = sum - target;
                int32_t cost = (diff * diff) / 4 + 5;
                int32_t cand = dp[i - len] + cost;
                if (cand < best) {
                    best = cand;
                    best_p = (uint8_t)(i - len);
                }
            }
            dp[i] = best;
            prev[i] = best_p;
        }
        uint64_t starts = 0;
        size_t cur = m;
        while (cur > 0) {
            size_t st = prev[cur];
            starts |= (uint64_t)1u << st;
            cur = st;
        }
        for (size_t i = 0; i < m; i++) {
            p[i] = (uint8_t)((starts >> i) & 1u);
        }
        return dp[m];
        """,
        write_cases(
            (0, b""),
            (10, [20]),
            (20, [18, 18, 18, 18]),
            (30, [10, 20, 15, 30, 5, 40, 10]),
            (50, [25, 25, 16, 16, 16, 16, 33, 33]),
        ),
        bytes(range(0, 64, 2)),
    )

    add(
        17,
        4,
        "rod_cut_saw_fee",
        "read",
        "recurrence nested-loops signedness bounds",
        """
        size_t m = n <= 32 ? n : 32;
        if (m == 0) return 0;
        int32_t dp[33];
        dp[0] = 0;
        for (size_t len = 1; len <= m; len++) {
            int32_t best = (int32_t)p[len - 1];
            for (size_t cut = 1; cut < len; cut++) {
                int32_t cand = dp[cut] + dp[len - cut] - 5;
                if (cand > best) best = cand;
            }
            dp[len] = best;
        }
        return dp[m];
        """,
        read_cases(
            b"",
            [12],
            [10, 15],
            [12, 20, 25, 30, 32],
            [2, 5, 9, 12, 14, 15, 16, 17],
            [20, 1, 1, 1, 1, 1],
        ),
        bytes(range(0, 64, 2)),
    )

    add(
        18,
        4,
        "deadline_slot_scheduler",
        "write",
        "nested-loops tie-breaking buffer-writes ordering",
        """
        size_t k = n / 2;
        if (k == 0) return 0;
        if (k > 32) k = 32;
        size_t max_slot = (size_t)(x & 15u) + 1u;
        uint32_t used_jobs = 0u;
        uint32_t slot_busy = 0u;
        uint8_t assigned[32];
        for (size_t i = 0; i < k; i++) assigned[i] = 200u;
        int32_t total = 0;
        for (size_t step = 0; step < k; step++) {
            size_t pick = k;
            int32_t best_p = -1;
            for (size_t i = 0; i < k; i++) {
                if ((used_jobs >> i) & 1u) continue;
                int32_t prof = (int32_t)p[2 * i + 1];
                if (prof > best_p) {
                    best_p = prof;
                    pick = i;
                }
            }
            if (pick == k) break;
            used_jobs |= 1u << pick;
            size_t dl = (size_t)(p[2 * pick] & 15u) + 1u;
            if (dl > max_slot) dl = max_slot;
            uint8_t placed = 0u;
            for (size_t s = dl; s > 0; s--) {
                if (((slot_busy >> (s - 1)) & 1u) == 0u) {
                    slot_busy |= 1u << (s - 1);
                    placed = (uint8_t)s;
                    total += best_p;
                    break;
                }
            }
            assigned[pick] = placed;
        }
        for (size_t i = 0; i < k; i++) {
            p[2 * i] = assigned[i] <= 16u ? assigned[i] : 0u;
        }
        return total;
        """,
        write_cases(
            (0, b""),
            (3, [2]),
            (3, [0, 50, 0, 80, 1, 40, 2, 60]),
            (5, [1, 10, 1, 90, 1, 70, 3, 25, 2, 60]),
            (15, [4, 20, 4, 20, 4, 20, 0, 99, 0, 10]),
        ),
        bytes(range(0, 64, 3)),
    )

    add(
        19,
        4,
        "weighted_half_edit_dist",
        "read",
        "recurrence nested-loops bounds loop-state",
        """
        size_t h = n / 2;
        if (h == 0) return 0;
        if (h > 24) h = 24;
        int32_t prev[25];
        int32_t cur[25];
        for (size_t j = 0; j <= h; j++) prev[j] = (int32_t)(j * 3u);
        for (size_t i = 1; i <= h; i++) {
            cur[0] = (int32_t)(i * 2u);
            uint8_t a = p[i - 1];
            for (size_t j = 1; j <= h; j++) {
                uint8_t b = p[h + j - 1];
                int32_t diff = (int32_t)a - (int32_t)b;
                if (diff < 0) diff = -diff;
                int32_t sub = diff == 0 ? 0 : (diff <= 4 ? 1 : 4);
                int32_t best = prev[j - 1] + sub;
                int32_t del_c = prev[j] + 2;
                int32_t ins_c = cur[j - 1] + 3;
                if (del_c < best) best = del_c;
                if (ins_c < best) best = ins_c;
                cur[j] = best;
            }
            for (size_t j = 0; j <= h; j++) prev[j] = cur[j] + 0;
        }
        return prev[h];
        """,
        read_cases(
            b"",
            [9],
            [10, 10],
            [10, 14, 11, 20],
            [1, 2, 3, 4, 1, 2, 3, 4],
            [10, 20, 30, 40, 20, 30, 40, 50],
            [5, 50, 5, 50, 9, 51, 9, 51],
        ),
        bytes(range(0, 32, 2)),
    )

    add(
        20,
        4,
        "dual_lane_switch_trace",
        "write",
        "recurrence tie-breaking buffer-writes loop-state",
        """
        size_t m = n / 2;
        if (m == 0) return 0;
        if (m > 32) m = 32;
        int32_t sw = (int32_t)(x & 31u) + 4;
        int32_t d0 = (int32_t)p[0];
        int32_t d1 = (int32_t)p[1];
        uint32_t from0 = 0u;
        uint32_t from1 = 0u;
        for (size_t i = 1; i < m; i++) {
            int32_t c0 = (int32_t)p[2 * i];
            int32_t c1 = (int32_t)p[2 * i + 1];
            int32_t stay0 = d0 + c0;
            int32_t cross0 = d1 + sw + c0;
            int32_t n0;
            if (cross0 < stay0) {
                n0 = cross0;
                from0 |= 1u << i;
            } else {
                n0 = stay0;
            }
            int32_t stay1 = d1 + c1;
            int32_t cross1 = d0 + sw + c1;
            int32_t n1;
            if (cross1 <= stay1) {
                n1 = cross1;
            } else {
                n1 = stay1;
                from1 |= 1u << i;
            }
            d0 = n0;
            d1 = n1;
        }
        uint32_t lane = d0 <= d1 ? 0u : 1u;
        int32_t ans = d0 <= d1 ? d0 : d1;
        for (size_t i = m; i > 0; i--) {
            size_t idx = i - 1;
            p[2 * idx] = (uint8_t)(lane == 0u ? 1u : 0u);
            p[2 * idx + 1] = (uint8_t)(lane == 1u ? 1u : 0u);
            if (idx > 0) {
                lane = lane == 0u ? ((from0 >> idx) & 1u) : ((from1 >> idx) & 1u);
            }
        }
        return ans;
        """,
        write_cases(
            (0, b""),
            (4, [7]),
            (4, [10, 20, 20, 10, 5, 50]),
            (25, [10, 20, 20, 10, 5, 50]),
            (2, [5, 5, 10, 10, 3, 3]),
            (6, [30, 2, 2, 30, 30, 2, 2, 30]),
        ),
        bytes(range(0, 64, 4)),
    )

    add(
        21,
        4,
        "max_sum_div_seven",
        "read",
        "recurrence loop-state bounds indirect-indexing",
        """
        int32_t dp[7];
        dp[0] = 0;
        for (size_t r = 1; r < 7; r++) dp[r] = -1000000000;
        for (size_t i = 0; i < n; i++) {
            int32_t v = (int32_t)p[i];
            size_t rem = (size_t)(v % 7);
            int32_t nxt[7];
            for (size_t r = 0; r < 7; r++) nxt[r] = dp[r] + 0;
            for (size_t r = 0; r < 7; r++) {
                if (dp[r] < -500000000) continue;
                size_t nr = r + rem;
                if (nr >= 7) nr -= 7;
                if (dp[r] + v > nxt[nr]) nxt[nr] = dp[r] + v;
            }
            for (size_t r = 0; r < 7; r++) dp[r] = nxt[r] + 0;
        }
        return dp[0];
        """,
        read_cases(
            b"",
            [3],
            [7],
            [3, 4, 5, 6],
            [10, 20, 30, 40, 50],
            [1, 2, 3, 4, 5, 6, 7],
        ),
        bytes(range(1, 50, 2)),
    )

    add(
        22,
        4,
        "water_fill_level_raise",
        "write",
        "saturation bounds buffer-writes packed-output",
        """
        if (n == 0) return 0;
        uint32_t budget = (x & 255u) + 16u;
        uint32_t lo = 0u, hi = 255u;
        while (lo < hi) {
            uint32_t mid = (lo + hi + 1u) >> 1;
            uint32_t need = 0u;
            for (size_t i = 0; i < n; i++) {
                if (p[i] < mid) need += mid - (uint32_t)p[i];
            }
            if (need <= budget) lo = mid;
            else hi = mid - 1u;
        }
        uint32_t used = 0u;
        uint32_t raised = 0u;
        for (size_t i = 0; i < n; i++) {
            if (p[i] < lo) {
                used += lo - (uint32_t)p[i];
                p[i] = (uint8_t)lo;
                raised++;
            }
        }
        uint32_t rem = budget - used;
        for (size_t i = 0; i < n && rem > 0u; i++) {
            if (p[i] == lo && p[i] < 255u) {
                p[i] = (uint8_t)(p[i] + 1u);
                rem--;
                raised++;
            }
        }
        return (int32_t)((lo << 8) | (raised & 255u));
        """,
        write_cases(
            (0, b""),
            (0, [250]),
            (10, [1, 5, 10, 20]),
            (50, [10, 10, 10, 10]),
            (255, [240, 245, 250, 254, 255]),
            (40, [0, 30, 5, 40, 2, 25]),
        ),
        bytes(range(0, 128, 5)),
    )

    add(
        23,
        4,
        "compact_dijkstra_ring",
        "scalar",
        "nested-loops bit-fields indirect-indexing loop-state",
        """
        uint32_t src = x & 31u;
        uint32_t dst = (x >> 5) & 31u;
        int32_t dist[32];
        for (uint32_t i = 0; i < 32u; i++) dist[i] = 1000000000;
        dist[src] = 0;
        uint32_t vis = 0u;
        for (uint32_t step = 0; step < 32u; step++) {
            uint32_t u = 32u;
            int32_t best = 1000000000;
            for (uint32_t i = 0; i < 32u; i++) {
                if (((vis >> i) & 1u) == 0u && dist[i] < best) {
                    best = dist[i];
                    u = i;
                }
            }
            if (u == 32u || u == dst) break;
            vis |= 1u << u;
            uint32_t v0 = (u + 1u) & 31u;
            int32_t w0 = 2 + (int32_t)((y >> (u & 15u)) & 3u);
            if (best + w0 < dist[v0]) dist[v0] = best + w0;
            uint32_t v1 = (u + 5u) & 31u;
            int32_t w1 = 4 + (int32_t)((y >> 16) & 7u);
            if (best + w1 < dist[v1]) dist[v1] = best + w1;
            uint32_t v2 = (u ^ 11u) & 31u;
            int32_t w2 = 3 + (int32_t)((y >> 24) & 7u);
            if (best + w2 < dist[v2]) dist[v2] = best + w2;
        }
        return dist[dst];
        """,
        scalar_cases(
            (0, 0),
            ((11 << 5) | 0, 0),
            ((31 << 5) | 0, 0x050300AA),
            ((7 << 5) | 20, 0x12345678),
            ((15 << 5) | 15, 0xFFFFFFFF),
            ((29 << 5) | 2, 0x01020304),
        ),
    )

    add(
        24,
        4,
        "exact_subset_min_coins",
        "write",
        "recurrence nested-loops buffer-writes error-contract",
        """
        size_t m = n <= 16 ? n : 16;
        size_t target = (size_t)(x & 63u) + 1u;
        uint16_t dp[65];
        uint16_t mask[65];
        for (size_t s = 0; s <= target; s++) {
            dp[s] = 500u;
            mask[s] = 0u;
        }
        dp[0] = 0u;
        for (size_t i = 0; i < m; i++) {
            size_t c = (size_t)(p[i] & 15u) + 1u;
            for (size_t s = target; s >= c; s--) {
                if (dp[s - c] + 1u < dp[s]) {
                    dp[s] = (uint16_t)(dp[s - c] + 1u);
                    mask[s] = (uint16_t)(mask[s - c] | (1u << i));
                }
            }
        }
        if (dp[target] >= 500u) return -1;
        uint16_t chosen = mask[target];
        for (size_t i = 0; i < m; i++) {
            p[i] = (uint8_t)((chosen >> i) & 1u);
        }
        return (int32_t)dp[target];
        """,
        write_cases(
            (5, b""),
            (10, [1, 1, 1]),
            (9, [2, 3, 4, 5, 9]),
            (19, [3, 6, 8, 9, 4, 2, 11]),
            (30, [15, 14, 1, 7, 7, 15]),
        ),
        bytes(range(16)),
    )

    # --- Stage 5 (r025..r035) ---

    add(
        25,
        5,
        "asymmetric_pile_merge_dp",
        "read",
        "recurrence nested-loops bounds loop-state",
        """
        size_t m = n <= 16 ? n : 16;
        if (m <= 1) return 0;
        int32_t pref[17];
        pref[0] = 0;
        for (size_t i = 0; i < m; i++) {
            pref[i + 1] = pref[i] + (int32_t)(p[i] & 31u) + 1;
        }
        int32_t dp[16][16];
        for (size_t i = 0; i < m; i++) dp[i][i] = 0;
        for (size_t len = 2; len <= m; len++) {
            for (size_t l = 0; l + len <= m; l++) {
                size_t r = l + len - 1;
                int32_t total = pref[r + 1] - pref[l];
                int32_t best = 1000000000;
                for (size_t k = l; k < r; k++) {
                    int32_t left_s = pref[k + 1] - pref[l];
                    int32_t right_s = pref[r + 1] - pref[k + 1];
                    int32_t diff = left_s - right_s;
                    if (diff < 0) diff = -diff;
                    int32_t cand = dp[l][k] + dp[k + 1][r] + total + diff;
                    if (cand < best) best = cand;
                }
                dp[l][r] = best;
            }
        }
        return dp[0][m - 1];
        """,
        read_cases(
            b"",
            [5],
            [3, 7],
            [2, 5, 8, 1],
            [10, 1, 10, 1, 10],
            [4, 9, 2, 15, 7, 3, 12],
        ),
        bytes(range(32)),
    )

    add(
        26,
        5,
        "weighted_interval_pick_mark",
        "write",
        "ordering recurrence nested-loops buffer-writes",
        """
        size_t k = n / 3;
        if (k == 0) return 0;
        if (k > 20) k = 20;
        int32_t bonus = (int32_t)(x & 15u);
        uint8_t ord[20];
        uint8_t st[20];
        uint8_t en[20];
        int32_t wt[20];
        for (size_t i = 0; i < k; i++) {
            ord[i] = (uint8_t)i;
            uint8_t s = (uint8_t)(p[3 * i] & 31u);
            uint8_t d = (uint8_t)((p[3 * i + 1] & 7u) + 1u);
            st[i] = s;
            en[i] = (uint8_t)(s + d);
            wt[i] = (int32_t)p[3 * i + 2] + 1 + bonus;
        }
        for (size_t i = 1; i < k; i++) {
            uint8_t key = ord[i];
            size_t j = i;
            while (j > 0) {
                uint8_t prev = ord[j - 1];
                if (en[prev] > en[key] || (en[prev] == en[key] && st[prev] > st[key])) {
                    ord[j] = prev;
                    j--;
                } else {
                    break;
                }
            }
            ord[j] = key;
        }
        int32_t dp[21];
        uint32_t mask[21];
        dp[0] = 0;
        mask[0] = 0u;
        for (size_t i = 0; i < k; i++) {
            uint8_t id = ord[i];
            size_t pred = 0;
            for (size_t j = i; j > 0; j--) {
                if (en[ord[j - 1]] <= st[id]) {
                    pred = j;
                    break;
                }
            }
            int32_t take = dp[pred] + wt[id];
            if (take > dp[i]) {
                dp[i + 1] = take;
                mask[i + 1] = mask[pred] | (1u << id);
            } else {
                dp[i + 1] = dp[i];
                mask[i + 1] = mask[i];
            }
        }
        uint32_t chosen = mask[k];
        for (size_t i = 0; i < k; i++) {
            p[3 * i] = (uint8_t)((chosen >> i) & 1u);
        }
        return dp[k];
        """,
        write_cases(
            (0, b""),
            (0, [1, 2]),
            (0, [0, 3, 20, 2, 3, 35, 4, 2, 25]),
            (5, [5, 2, 10, 0, 4, 30, 4, 1, 15, 6, 3, 22]),
            (10, [1, 1, 10, 1, 1, 10, 3, 2, 20, 5, 2, 30, 2, 5, 45]),
        ),
        bytes(range(0, 64, 3)),
    )

    add(
        27,
        5,
        "triple_trade_carry_cooldown",
        "read",
        "recurrence nested-loops signedness state-machine",
        """
        if (n < 2) return 0;
        int32_t hold[4];
        int32_t cool[4];
        int32_t rest[4];
        for (size_t t = 0; t < 4; t++) {
            hold[t] = -1000000000;
            cool[t] = -1000000000;
            rest[t] = -1000000000;
        }
        rest[0] = 0;
        hold[1] = -(int32_t)p[0];
        for (size_t i = 1; i < n; i++) {
            int32_t price = (int32_t)p[i];
            int32_t nh[4], nc[4], nr[4];
            for (size_t t = 0; t < 4; t++) {
                nh[t] = -1000000000;
                nc[t] = -1000000000;
                nr[t] = -1000000000;
            }
            nr[0] = 0;
            for (size_t t = 1; t <= 3; t++) {
                int32_t stay_h = hold[t] > -500000000 ? hold[t] - 1 : -1000000000;
                int32_t buy_h = rest[t - 1] > -500000000 ? rest[t - 1] - price : -1000000000;
                nh[t] = stay_h > buy_h ? stay_h : buy_h;
                nc[t] = hold[t] > -500000000 ? hold[t] + price - 1 : -1000000000;
                nr[t] = rest[t] > cool[t] ? rest[t] : cool[t];
            }
            for (size_t t = 0; t < 4; t++) {
                hold[t] = nh[t] + 0;
                cool[t] = nc[t] + 0;
                rest[t] = nr[t] + 0;
            }
        }
        int32_t best = 0;
        for (size_t t = 1; t <= 3; t++) {
            if (rest[t] > best) best = rest[t];
            if (cool[t] > best) best = cool[t];
        }
        return best;
        """,
        read_cases(
            b"",
            [10],
            [10, 25],
            [5, 20, 10, 30, 8, 28, 4, 35],
            [40, 30, 20, 10, 5],
            [2, 15, 14, 13, 1, 20, 19, 3, 25, 24],
        ),
        bytes(range(0, 64, 3)),
    )

    add(
        28,
        5,
        "biased_two_way_partition",
        "write",
        "recurrence nested-loops bit-fields buffer-writes",
        """
        size_t m = n <= 20 ? n : 20;
        if (m == 0) return 0;
        int32_t bias = (int32_t)((x >> 1) & 15u);
        if ((x & 1u) == 0u) bias = 0;
        uint32_t total = 0;
        uint8_t w[20];
        for (size_t i = 0; i < m; i++) {
            w[i] = (uint8_t)((p[i] & 7u) + 1u);
            total += w[i];
        }
        uint32_t reach[161];
        for (size_t s = 0; s <= total; s++) reach[s] = 0x80000000u;
        reach[0] = 0u;
        for (size_t i = 0; i < m; i++) {
            uint32_t wi = w[i];
            for (size_t s = total; s >= wi; s--) {
                if (reach[s] == 0x80000000u && reach[s - wi] != 0x80000000u) {
                    reach[s] = reach[s - wi] | (1u << i);
                }
            }
        }
        int32_t best_gap = 1000000000;
        uint32_t best_mask = 0u;
        for (size_t s = 0; s <= total; s++) {
            if (reach[s] == 0x80000000u) continue;
            int32_t diff = (int32_t)(2u * (uint32_t)s) - (int32_t)total - bias;
            if (diff < 0) diff = -diff;
            if (diff < best_gap) {
                best_gap = diff;
                best_mask = reach[s];
            }
        }
        for (size_t i = 0; i < m; i++) {
            p[i] = (uint8_t)(((best_mask >> i) & 1u) ? 1u : 2u);
        }
        return best_gap;
        """,
        write_cases(
            (0, b""),
            (0, [5]),
            (0, [3, 3, 3, 3]),
            (1, [7, 6, 5, 4, 3, 2]),
            (11, [1, 2, 3, 4, 5, 6, 7]),
            (0, [7, 7, 7, 1, 2, 3, 4, 5]),
        ),
        bytes(range(8)),
    )

    add(
        29,
        5,
        "balloon_burst_interval_dp",
        "read",
        "recurrence nested-loops bounds loop-state",
        """
        size_t m = n <= 14 ? n : 14;
        if (m == 0) return 0;
        int32_t v[16];
        v[0] = 1;
        for (size_t i = 0; i < m; i++) v[i + 1] = (int32_t)(p[i] & 15u) + 1;
        v[m + 1] = 1;
        int32_t dp[16][16];
        for (size_t i = 0; i <= m + 1; i++) {
            for (size_t j = 0; j <= m + 1; j++) {
                dp[i][j] = (i == j) ? 0 : -1000000;
                if (j <= i + 1) dp[i][j] = 0;
            }
        }
        for (size_t gap = 2; gap <= m + 1; gap++) {
            for (size_t l = 0; l + gap <= m + 1; l++) {
                size_t r = l + gap;
                int32_t best = 0;
                for (size_t k = l + 1; k < r; k++) {
                    int32_t cand = dp[l][k] + dp[k][r] + v[l] * v[k] * v[r];
                    if (cand > best) best = cand;
                }
                dp[l][r] = best;
            }
        }
        return dp[0][m + 1];
        """,
        read_cases(
            b"",
            [5],
            [3, 1, 5, 8],
            [15, 15, 15],
            [2, 9, 4, 11, 3, 7],
            [1, 2, 3, 4, 5, 6, 7, 8],
        ),
        bytes(range(16)),
    )

    add(
        30,
        5,
        "masked_lcs_reconstruct",
        "write",
        "recurrence nested-loops buffer-writes tie-breaking",
        """
        size_t m = n <= 40 ? n : 40;
        size_t a_len = m / 2;
        size_t b_len = m - a_len;
        if (a_len == 0 || b_len == 0) return 0;
        uint8_t sym_mask = (uint8_t)((1u << ((x & 3u) + 2u)) - 1u);
        uint8_t a[20];
        uint8_t b[20];
        for (size_t i = 0; i < a_len; i++) a[i] = (uint8_t)(p[i] & sym_mask);
        for (size_t j = 0; j < b_len; j++) b[j] = (uint8_t)(p[a_len + j] & sym_mask);
        uint8_t dp[21][21];
        for (size_t i = 0; i <= a_len; i++) dp[i][0] = 0u;
        for (size_t j = 0; j <= b_len; j++) dp[0][j] = 0u;
        for (size_t i = 1; i <= a_len; i++) {
            for (size_t j = 1; j <= b_len; j++) {
                if (a[i - 1] == b[j - 1]) {
                    dp[i][j] = (uint8_t)(dp[i - 1][j - 1] + 1u);
                } else {
                    dp[i][j] = dp[i - 1][j] >= dp[i][j - 1] ? dp[i - 1][j] : dp[i][j - 1];
                }
            }
        }
        size_t lcs_len = dp[a_len][b_len];
        size_t pos = lcs_len;
        size_t i = a_len, j = b_len;
        while (i > 0 && j > 0 && pos > 0) {
            if (a[i - 1] == b[j - 1]) {
                p[--pos] = a[i - 1];
                i--;
                j--;
            } else if (dp[i - 1][j] >= dp[i][j - 1]) {
                i--;
            } else {
                j--;
            }
        }
        return (int32_t)lcs_len;
        """,
        write_cases(
            (0, b""),
            (0, [1]),
            (0, [1, 2, 3, 1, 3, 2]),
            (1, [5, 1, 7, 3, 5, 7, 1, 3, 5, 7]),
            (2, [0, 1, 2, 3, 4, 5, 6, 7, 1, 3, 5, 7, 0, 2, 4, 6]),
            (3, [9, 8, 7, 6, 5, 4, 4, 5, 6, 7, 8, 9]),
        ),
        bytes(range(16)),
    )

    add(
        31,
        5,
        "hazard_budget_grid_dp",
        "read",
        "recurrence nested-loops bounds error-contract",
        """
        size_t cols = n / 4;
        if (cols == 0) return -1;
        if (cols > 12) cols = 12;
        int32_t dp[4][12][3];
        for (size_t r = 0; r < 4; r++) {
            for (size_t c = 0; c < cols; c++) {
                for (size_t h = 0; h < 3; h++) dp[r][c][h] = -1000000000;
            }
        }
        for (size_t r = 0; r < 4; r++) {
            for (size_t c = 0; c < cols; c++) {
                uint8_t cell = p[r * cols + c];
                int32_t rew = (int32_t)(cell & 31u);
                size_t haz = (size_t)((cell >> 5) & 1u);
                if (r == 0 && c == 0) {
                    dp[0][0][haz] = rew;
                    continue;
                }
                for (size_t h = haz; h < 3; h++) {
                    int32_t prev = -1000000000;
                    if (r > 0 && dp[r - 1][c][h - haz] > prev) prev = dp[r - 1][c][h - haz];
                    if (c > 0 && dp[r][c - 1][h - haz] > prev) prev = dp[r][c - 1][h - haz];
                    if (prev > -500000000) dp[r][c][h] = prev + rew;
                }
            }
        }
        int32_t best = -1;
        for (size_t h = 0; h < 3; h++) {
            if (dp[3][cols - 1][h] > best) best = dp[3][cols - 1][h];
        }
        return best;
        """,
        read_cases(
            b"",
            [1, 2, 3],
            [5, 10, 15, 20],
            [35, 36, 37, 38],
            [5, 40, 12, 33, 8, 10, 44, 6, 39, 9, 15, 4],
            [32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43],
        ),
        bytes(range(64)),
    )

    add(
        32,
        5,
        "manhattan_tsp_tour_write",
        "write",
        "bit-fields recurrence nested-loops buffer-writes",
        """
        size_t k = n / 2;
        if (k <= 1) {
            if (k == 1) p[0] = 0u;
            return 0;
        }
        if (k > 7) k = 7;
        int32_t px[7], py[7];
        for (size_t i = 0; i < k; i++) {
            px[i] = (int32_t)(p[2 * i] & 31u);
            py[i] = (int32_t)(p[2 * i + 1] & 31u);
        }
        size_t full = (size_t)1u << k;
        int32_t dp[128][7];
        uint8_t par[128][7];
        for (size_t mask = 0; mask < full; mask++) {
            for (size_t i = 0; i < k; i++) {
                dp[mask][i] = 1000000000;
                par[mask][i] = 0u;
            }
        }
        dp[1][0] = 0;
        for (size_t mask = 1; mask < full; mask += 2) {
            for (size_t u = 0; u < k; u++) {
                if (dp[mask][u] >= 500000000) continue;
                for (size_t v = 1; v < k; v++) {
                    if ((mask >> v) & 1u) continue;
                    int32_t dx = px[u] - px[v];
                    if (dx < 0) dx = -dx;
                    int32_t dy = py[u] - py[v];
                    if (dy < 0) dy = -dy;
                    int32_t cand = dp[mask][u] + dx + dy;
                    size_t nm = mask | ((size_t)1u << v);
                    if (cand < dp[nm][v]) {
                        dp[nm][v] = cand;
                        par[nm][v] = (uint8_t)u;
                    }
                }
            }
        }
        int32_t best = 1000000000;
        size_t last = 0;
        int closed = (int)(x & 1u);
        for (size_t u = 1; u < k; u++) {
            int32_t cost = dp[full - 1][u];
            if (closed) {
                int32_t dx = px[u] - px[0];
                if (dx < 0) dx = -dx;
                int32_t dy = py[u] - py[0];
                if (dy < 0) dy = -dy;
                cost += dx + dy;
            }
            if (cost < best) {
                best = cost;
                last = u;
            }
        }
        size_t cur_mask = full - 1;
        size_t cur = last;
        for (size_t pos = k; pos > 0; pos--) {
            p[pos - 1] = (uint8_t)cur;
            size_t prev = par[cur_mask][cur];
            cur_mask &= ~((size_t)1u << cur);
            cur = prev;
        }
        return best;
        """,
        write_cases(
            (0, b""),
            (0, [3, 4]),
            (0, [0, 0, 10, 0, 5, 0]),
            (1, [0, 0, 10, 0, 10, 10, 0, 10]),
            (0, [2, 2, 20, 18, 4, 6, 15, 12, 8, 9]),
            (1, [1, 3, 25, 2, 12, 20, 6, 14, 18, 7, 9, 1]),
        ),
        bytes(range(32)),
    )

    add(
        33,
        5,
        "bitmask_square_assign",
        "read",
        "bit-fields recurrence nested-loops indirect-indexing",
        """
        size_t k = 0;
        while ((k + 1) * (k + 1) <= n && k < 7) k++;
        if (k == 0) return 0;
        size_t full = (size_t)1u << k;
        int32_t dp[128];
        for (size_t mask = 0; mask < full; mask++) dp[mask] = 1000000000;
        dp[0] = 0;
        for (size_t mask = 0; mask + 1 < full; mask++) {
            if (dp[mask] >= 500000000) continue;
            size_t row = 0;
            size_t tmp = mask;
            while (tmp) {
                row += tmp & 1u;
                tmp >>= 1;
            }
            for (size_t col = 0; col < k; col++) {
                if ((mask >> col) & 1u) continue;
                int32_t cand = dp[mask] + (int32_t)p[row * k + col];
                size_t nm = mask | ((size_t)1u << col);
                if (cand < dp[nm]) dp[nm] = cand;
            }
        }
        return dp[full - 1];
        """,
        read_cases(
            b"",
            [9],
            [10, 2, 3, 20],
            [9, 2, 7, 6, 4, 3, 5, 8, 1],
            [1, 5, 9, 4, 2, 8, 7, 3, 6, 1, 2, 9, 8, 7, 6, 5],
            bytes(range(25)),
        ),
        bytes(range(0, 64, 3)),
    )

    add(
        34,
        5,
        "refuel_stops_min_cost",
        "write",
        "recurrence nested-loops buffer-writes error-contract",
        """
        size_t m = n <= 32 ? n : 32;
        if (m == 0) return 0;
        size_t cap = (size_t)((x >> 3) & 3u) + 8u;
        size_t init_f = (size_t)(x & 7u) + 1u;
        if (init_f > cap) init_f = cap;
        int32_t dp[32][12];
        uint8_t prev_f[32][12];
        uint8_t did_refuel[32][12];
        for (size_t i = 0; i < m; i++) {
            for (size_t f = 0; f <= cap; f++) {
                dp[i][f] = 1000000000;
                prev_f[i][f] = 0u;
                did_refuel[i][f] = 0u;
            }
        }
        uint8_t gain0 = (uint8_t)(p[0] & 7u);
        int32_t cost0 = (int32_t)((p[0] >> 3) & 15u) + 1;
        dp[0][init_f] = 0;
        size_t ref0 = init_f + gain0;
        if (ref0 > cap) ref0 = cap;
        if (gain0 > 0 && cost0 < dp[0][ref0]) {
            dp[0][ref0] = cost0;
            did_refuel[0][ref0] = 1u;
        }
        for (size_t i = 1; i < m; i++) {
            size_t gain = (size_t)(p[i] & 7u);
            int32_t fee = (int32_t)((p[i] >> 3) & 15u) + 1;
            for (size_t f = 1; f <= cap; f++) {
                int32_t base = dp[i - 1][f];
                if (base >= 500000000) continue;
                size_t arr = f - 1;
                if (base < dp[i][arr]) {
                    dp[i][arr] = base;
                    prev_f[i][arr] = (uint8_t)f;
                    did_refuel[i][arr] = 0u;
                }
                if (gain > 0) {
                    size_t nf = arr + gain;
                    if (nf > cap) nf = cap;
                    if (base + fee < dp[i][nf]) {
                        dp[i][nf] = base + fee;
                        prev_f[i][nf] = (uint8_t)f;
                        did_refuel[i][nf] = 1u;
                    }
                }
            }
        }
        int32_t best = 1000000000;
        size_t best_f = 0;
        for (size_t f = 0; f <= cap; f++) {
            if (dp[m - 1][f] < best) {
                best = dp[m - 1][f];
                best_f = f;
            }
        }
        if (best >= 500000000) return -1;
        size_t cf = best_f;
        for (size_t i = m; i > 0; i--) {
            size_t idx = i - 1;
            p[idx] = did_refuel[idx][cf];
            cf = prev_f[idx][cf];
        }
        return best;
        """,
        write_cases(
            (0, b""),
            (0, [3]),
            (0, [0, 0, 0, 0]),
            (1, [2, 10, 19, 4, 11, 2]),
            (10, [19, 1, 27, 2, 12, 3, 21, 0]),
            (24, [5, 0, 0, 0, 4, 0, 0]),
        ),
        bytes(range(0, 128, 3)),
    )

    add(
        35,
        5,
        "piecewise_mean_fit_dp",
        "read",
        "recurrence nested-loops rounding bounds",
        """
        size_t m = n <= 24 ? n : 24;
        if (m == 0) return 0;
        int32_t seg_cost[24][24];
        for (size_t l = 0; l < m; l++) {
            int32_t sum = 0;
            for (size_t r = l; r < m; r++) {
                sum += (int32_t)(p[r] & 63u);
                int32_t len = (int32_t)(r - l + 1);
                int32_t mu = (sum + len / 2) / len;
                int32_t err = 12;
                for (size_t k = l; k <= r; k++) {
                    int32_t d = (int32_t)(p[k] & 63u) - mu;
                    err += d < 0 ? -d : d;
                }
                seg_cost[l][r] = err;
            }
        }
        int32_t dp[4][25];
        for (size_t s = 0; s < 4; s++) {
            for (size_t i = 0; i <= m; i++) dp[s][i] = 1000000000;
        }
        dp[0][0] = 0;
        for (size_t s = 1; s <= 3; s++) {
            for (size_t i = 1; i <= m; i++) {
                int32_t best = 1000000000;
                for (size_t j = 0; j < i; j++) {
                    if (dp[s - 1][j] >= 500000000) continue;
                    int32_t cand = dp[s - 1][j] + seg_cost[j][i - 1];
                    if (cand < best) best = cand;
                }
                dp[s][i] = best;
            }
        }
        int32_t ans = dp[1][m];
        if (dp[2][m] < ans) ans = dp[2][m];
        if (dp[3][m] < ans) ans = dp[3][m];
        return ans;
        """,
        read_cases(
            b"",
            [10],
            [5, 6, 5, 50, 52, 51],
            [2, 2, 2, 30, 30, 30, 60, 60, 60],
            [1, 60, 2, 59, 3, 58, 4, 57],
            [10, 12, 14, 16, 18, 20, 22, 24],
        ),
        bytes(range(64)),
    )

    return rows
