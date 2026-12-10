"""Fresh Stage 3-5 ordering training functions for the GCC-only RL decompilation pool."""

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
                "ordering",
                kind,
                body,
                cases,
                alphabet=alphabet,
                stage=stage,
                skills=tuple(skills.split()),
            )
        )

    # --- Stage 3 (r036..r043) ---

    add(
        36,
        3,
        "three_band_partition",
        "write",
        "ordering buffer-writes bounds packed-output",
        """
        uint8_t lo = (uint8_t)(x & 127u);
        uint32_t hi_v = (uint32_t)lo + ((x >> 7) & 127u);
        uint8_t hi = (uint8_t)(hi_v > 255u ? 255u : hi_v);
        size_t lt = 0, i = 0, gt = n;
        while (i < gt) {
            uint8_t v = p[i];
            if (v < lo) {
                p[i] = p[lt];
                p[lt] = v;
                lt++;
                i++;
            } else if (v > hi) {
                gt--;
                p[i] = p[gt];
                p[gt] = v;
            } else {
                i++;
            }
        }
        return (int32_t)(((uint32_t)lt << 8) | (uint32_t)gt);
        """,
        write_cases(
            (0, b""),
            (50 | (50 << 7), [10, 60, 120, 40, 80, 200]),
            (100 | (0 << 7), [100, 99, 101, 100, 50, 150]),
            (0 | (127 << 7), [0, 127, 128, 255, 64]),
            (20 | (40 << 7), [5, 10, 15, 20, 25, 60, 61, 70]),
        ),
        bytes(range(0, 250, 10)),
    )

    add(
        37,
        3,
        "window_weighted_inversions",
        "read",
        "ordering nested-loops bounds loop-state",
        """
        int32_t score = 0;
        for (size_t i = 0; i < n; i++) {
            size_t end = i + 9 < n ? i + 9 : n;
            uint8_t a = p[i];
            for (size_t j = i + 1; j < end; j++) {
                uint8_t b = p[j];
                if (a > b) {
                    score += (a - b <= 16u) ? 1 : 2;
                }
            }
        }
        return score;
        """,
        read_cases(
            b"",
            [5],
            [1, 2, 3, 4],
            [4, 3, 2, 1],
            [50, 10, 40, 20, 30],
            [100, 90, 80, 70, 60, 50, 40, 30, 20, 10],
        ),
        bytes(range(0, 128, 5)),
    )

    add(
        38,
        3,
        "cocktail_shaker_bounded",
        "write",
        "ordering nested-loops buffer-writes early-exit",
        """
        if (n < 2) return 0;
        size_t max_rounds = (size_t)(x & 7u) + 1u;
        size_t lo = 0, hi = n - 1;
        int32_t swaps = 0;
        for (size_t r = 0; r < max_rounds && lo < hi; r++) {
            int moved = 0;
            for (size_t i = lo; i < hi; i++) {
                if (p[i] > p[i + 1]) {
                    uint8_t t = p[i];
                    p[i] = p[i + 1];
                    p[i + 1] = t;
                    swaps++;
                    moved = 1;
                }
            }
            if (!moved) break;
            hi--;
            moved = 0;
            for (size_t i = hi; i > lo; i--) {
                if (p[i - 1] > p[i]) {
                    uint8_t t = p[i - 1];
                    p[i - 1] = p[i];
                    p[i] = t;
                    swaps++;
                    moved = 1;
                }
            }
            if (!moved) break;
            lo++;
        }
        return swaps;
        """,
        write_cases(
            (0, b""),
            (0, [7]),
            (0, [1, 2, 3, 4]),
            (0, [5, 4, 3, 2, 1]),
            (3, [9, 1, 8, 2, 7, 3, 6, 4]),
            (7, [20, 10, 30, 5, 15, 25, 0]),
        ),
        bytes(range(0, 64, 3)),
    )

    add(
        39,
        3,
        "perm_cycles_and_sign",
        "read",
        "ordering indirect-indexing error-contract packed-output",
        """
        if (n == 0 || n > 64) return -1;
        uint64_t seen = 0u;
        for (size_t i = 0; i < n; i++) {
            uint8_t v = p[i];
            if (v >= n) return -1;
            uint64_t bit = (uint64_t)1u << v;
            if (seen & bit) return -1;
            seen |= bit;
        }
        uint64_t vis = 0u;
        uint32_t cycles = 0u;
        for (size_t i = 0; i < n; i++) {
            if ((vis >> i) & 1u) continue;
            cycles++;
            size_t cur = i;
            while (((vis >> cur) & 1u) == 0u) {
                vis |= (uint64_t)1u << cur;
                cur = p[cur];
            }
        }
        uint32_t parity = ((uint32_t)n - cycles) & 1u;
        return (int32_t)((cycles << 1) | parity);
        """,
        read_cases(
            b"",
            [0],
            [1, 0],
            [1, 2, 0],
            [0, 1, 2, 3],
            [2, 0, 1, 4, 3],
            [0, 0, 2],
            [0, 1, 5],
        ),
        bytes(range(8)),
    )

    add(
        40,
        3,
        "brick_sort_phase_cap",
        "write",
        "ordering nested-loops buffer-writes early-exit",
        """
        if (n < 2) return 0;
        size_t limit = (size_t)(x & 15u) + 1u;
        int desc = (int)((x >> 4) & 1u);
        uint32_t phases = 0u;
        uint32_t swaps = 0u;
        for (size_t ph = 0; ph < limit; ph++) {
            int changed = 0;
            for (size_t parity = 0; parity < 2; parity++) {
                for (size_t i = parity; i + 1 < n; i += 2) {
                    uint8_t a = p[i], b = p[i + 1];
                    if (desc ? (a < b) : (a > b)) {
                        p[i] = b;
                        p[i + 1] = a;
                        swaps++;
                        changed = 1;
                    }
                }
            }
            phases++;
            if (!changed) break;
        }
        return (int32_t)((phases << 12) | (swaps & 4095u));
        """,
        write_cases(
            (0, b""),
            (0, [3]),
            (5, [1, 2, 3, 4, 5]),
            (17, [1, 2, 3, 4, 5]),
            (1, [5, 4, 3, 2, 1]),
            (26, [8, 3, 7, 2, 6, 1, 5, 4]),
        ),
        bytes(range(0, 64, 4)),
    )

    add(
        41,
        3,
        "longest_strict_mountain",
        "read",
        "ordering state-machine loop-state packed-output",
        """
        if (n < 3) return 0;
        uint32_t best_len = 0u;
        uint32_t best_peak = 0u;
        size_t i = 1;
        while (i + 1 < n) {
            if (p[i] > p[i - 1] && p[i] > p[i + 1]) {
                size_t l = i - 1;
                while (l > 0 && p[l] > p[l - 1]) l--;
                size_t r = i + 1;
                while (r + 1 < n && p[r] > p[r + 1]) r++;
                uint32_t len = (uint32_t)(r - l + 1);
                if (len > best_len) {
                    best_len = len;
                    best_peak = (uint32_t)i;
                }
                i = r;
            } else {
                i++;
            }
        }
        return (int32_t)((best_len << 8) | best_peak);
        """,
        read_cases(
            b"",
            [1, 2],
            [1, 2, 3, 4],
            [1, 5, 2],
            [1, 3, 5, 4, 2, 6, 8, 9, 7, 1],
            [2, 2, 5, 5, 1],
            [10, 20, 30, 25, 15, 5],
        ),
        bytes(range(16)),
    )

    add(
        42,
        3,
        "stable_residue_front",
        "write",
        "ordering buffer-writes nested-loops loop-state",
        """
        uint8_t target = (uint8_t)(x & 3u);
        size_t dest = 0;
        for (size_t i = 0; i < n; i++) {
            if ((p[i] & 3u) == target) {
                uint8_t val = p[i];
                for (size_t j = i; j > dest; j--) {
                    p[j] = p[j - 1];
                }
                p[dest] = val;
                dest++;
            }
        }
        return (int32_t)dest;
        """,
        write_cases(
            (0, b""),
            (0, [4]),
            (1, [0, 1, 2, 3, 4, 5, 6, 7]),
            (2, [6, 10, 3, 7, 14, 1, 2]),
            (3, [4, 8, 12, 16]),
        ),
        bytes(range(32)),
    )

    add(
        43,
        3,
        "sort_eight_nibbles",
        "scalar",
        "ordering bit-fields nested-loops packed-output",
        """
        uint8_t nib[8];
        for (uint32_t i = 0; i < 8u; i++) {
            nib[i] = (uint8_t)((x >> (i * 4u)) & 15u);
        }
        int desc = (int)(y & 1u);
        for (uint32_t i = 1; i < 8u; i++) {
            uint8_t key = nib[i];
            uint32_t j = i;
            while (j > 0u) {
                int swap_it = desc ? (nib[j - 1] < key) : (nib[j - 1] > key);
                if (!swap_it) break;
                nib[j] = nib[j - 1];
                j--;
            }
            nib[j] = key;
        }
        uint32_t out = 0u;
        for (uint32_t i = 0; i < 8u; i++) {
            out |= (uint32_t)nib[i] << (i * 4u);
        }
        return (int32_t)out;
        """,
        scalar_cases(
            (0x00000000, 0),
            (0x76543210, 0),
            (0x01234567, 1),
            (0xF0E1D2C3, 0),
            (0xF0E1D2C3, 1),
            (0x91827364, 0),
        ),
    )

    # --- Stage 4 (r044..r053) ---

    add(
        44,
        4,
        "shell_sort_gap_shifts",
        "write",
        "ordering nested-loops buffer-writes loop-state",
        """
        if (n < 2) return 0;
        int desc = (int)(x & 1u);
        size_t gaps[4];
        gaps[0] = 23;
        gaps[1] = 10;
        gaps[2] = 4;
        gaps[3] = 1;
        int32_t shifts = 0;
        for (size_t g = 0; g < 4; g++) {
            size_t gap = gaps[g];
            for (size_t i = gap; i < n; i++) {
                uint8_t tmp = p[i];
                size_t j = i;
                while (j >= gap) {
                    int out_of_ord = desc ? (p[j - gap] < tmp) : (p[j - gap] > tmp);
                    if (!out_of_ord) break;
                    p[j] = p[j - gap];
                    j -= gap;
                    shifts++;
                }
                p[j] = tmp;
            }
        }
        return shifts;
        """,
        write_cases(
            (0, b""),
            (0, [9]),
            (0, [1, 2, 3, 4, 5]),
            (1, [1, 2, 3, 4, 5]),
            (0, [30, 5, 25, 10, 20, 15, 35, 0, 40, 2, 18, 7]),
            (1, [30, 5, 25, 10, 20, 15, 35, 0, 40, 2, 18, 7]),
        ),
        bytes(range(0, 64, 3)),
    )

    add(
        45,
        4,
        "step_lex_perm_dir",
        "write",
        "ordering buffer-writes nested-loops packed-output",
        """
        if (n < 2) return -1;
        int backward = (int)(x & 1u);
        size_t steps = (size_t)((x >> 1) & 7u) + 1u;
        uint32_t wraps = 0u;
        uint32_t pivot_acc = 0u;
        for (size_t st = 0; st < steps; st++) {
            size_t cut = n - 1;
            if (!backward) {
                while (cut > 0 && p[cut - 1] >= p[cut]) cut--;
            } else {
                while (cut > 0 && p[cut - 1] <= p[cut]) cut--;
            }
            if (cut == 0) {
                wraps++;
            } else {
                size_t piv = cut - 1;
                size_t mate = n - 1;
                if (!backward) {
                    while (p[mate] <= p[piv]) mate--;
                } else {
                    while (p[mate] >= p[piv]) mate--;
                }
                uint8_t tmp = p[piv];
                p[piv] = p[mate];
                p[mate] = tmp;
                pivot_acc += (uint32_t)(piv + 1);
            }
            for (size_t off = 0; cut + off < n - 1 - off; off++) {
                size_t a = cut + off;
                size_t b = n - 1 - off;
                uint8_t tmp = p[a];
                p[a] = p[b];
                p[b] = tmp;
            }
        }
        return (int32_t)((wraps << 10) | (pivot_acc & 1023u));
        """,
        write_cases(
            (0, b""),
            (0, [5]),
            (0, [1, 2, 3]),
            (1, [1, 2, 3]),
            (4, [3, 2, 1]),
            (5, [3, 2, 1]),
            (7, [4, 1, 3, 2, 5]),
        ),
        bytes(range(6)),
    )

    add(
        46,
        4,
        "lis_length_and_multiplicity",
        "read",
        "ordering recurrence nested-loops packed-output",
        """
        size_t m = n <= 64 ? n : 64;
        if (m == 0) return 0;
        uint8_t len[64];
        uint32_t ways[64];
        uint8_t best_len = 0u;
        for (size_t i = 0; i < m; i++) {
            uint8_t ml = 1u;
            uint32_t mw = 1u;
            for (size_t j = 0; j < i; j++) {
                if (p[j] < p[i]) {
                    uint8_t cand = (uint8_t)(len[j] + 1u);
                    if (cand > ml) {
                        ml = cand;
                        mw = ways[j];
                    } else if (cand == ml) {
                        mw += ways[j];
                        if (mw > 10000u) mw = 10000u;
                    }
                }
            }
            len[i] = ml;
            ways[i] = mw;
            if (ml > best_len) best_len = ml;
        }
        uint32_t total = 0u;
        for (size_t i = 0; i < m; i++) {
            if (len[i] == best_len) {
                total += ways[i];
                if (total > 10000u) total = 10000u;
            }
        }
        return (int32_t)(((uint32_t)best_len << 14) | total);
        """,
        read_cases(
            b"",
            [7],
            [5, 4, 3, 2, 1],
            [1, 3, 5, 4, 7],
            [2, 2, 2, 2],
            [1, 2, 4, 3, 5, 4, 7, 2],
        ),
        bytes(range(16)),
    )

    add(
        47,
        4,
        "comb_sort_capped_swaps",
        "write",
        "ordering nested-loops buffer-writes early-exit",
        """
        if (n < 2) return 0;
        size_t max_passes = (size_t)(x & 15u) + 2u;
        size_t gap = n;
        int32_t swaps = 0;
        for (size_t pass = 0; pass < max_passes; pass++) {
            gap = (gap * 10u) / 13u;
            if (gap < 1) gap = 1;
            int moved = 0;
            for (size_t i = 0; i + gap < n; i++) {
                if (p[i] > p[i + gap]) {
                    uint8_t t = p[i];
                    p[i] = p[i + gap];
                    p[i + gap] = t;
                    swaps++;
                    moved = 1;
                }
            }
            if (gap == 1 && !moved) break;
        }
        return swaps;
        """,
        write_cases(
            (0, b""),
            (0, [4]),
            (5, [1, 2, 3, 4, 5]),
            (2, [9, 8, 7, 6, 5, 4, 3, 2, 1]),
            (10, [15, 3, 12, 7, 1, 14, 6, 10, 2, 9]),
        ),
        bytes(range(0, 64, 3)),
    )

    add(
        48,
        4,
        "quartile_trimmed_mean",
        "read",
        "ordering rounding nested-loops bounds",
        """
        size_t m = n <= 64 ? n : 64;
        if (m == 0) return -1;
        uint16_t buf[64];
        for (size_t i = 0; i < m; i++) {
            uint16_t v = p[i];
            size_t j = i;
            while (j > 0 && buf[j - 1] > v) {
                buf[j] = buf[j - 1];
                j--;
            }
            buf[j] = v;
        }
        size_t trim = m / 4;
        uint32_t sum = 0u;
        size_t cnt = m - 2 * trim;
        for (size_t i = trim; i < m - trim; i++) {
            sum += buf[i];
        }
        return (int32_t)((sum * 2u + (uint32_t)cnt) / (2u * (uint32_t)cnt));
        """,
        read_cases(
            b"",
            [42],
            [10, 21],
            [0, 10, 20, 255],
            [1, 2, 100, 102, 104, 106, 250, 255],
            [50, 50, 50, 51, 51, 51, 51, 51],
        ),
        bytes(range(0, 200, 7)),
    )

    add(
        49,
        4,
        "pancake_prefix_sort",
        "write",
        "ordering nested-loops buffer-writes tie-breaking",
        """
        if (n < 2) return 0;
        size_t budget = (size_t)(x & 31u) + 1u;
        size_t flips = 0;
        for (size_t end = n; end > 1 && flips < budget; end--) {
            size_t max_i = 0;
            for (size_t i = 1; i < end; i++) {
                if (p[i] >= p[max_i]) max_i = i;
            }
            if (max_i == end - 1) continue;
            if (max_i > 0) {
                size_t l = 0, r = max_i;
                while (l < r) {
                    uint8_t t = p[l];
                    p[l] = p[r];
                    p[r] = t;
                    l++;
                    r--;
                }
                flips++;
                if (flips >= budget) break;
            }
            size_t l = 0, r = end - 1;
            while (l < r) {
                uint8_t t = p[l];
                p[l] = p[r];
                p[r] = t;
                l++;
                r--;
            }
            flips++;
        }
        return (int32_t)flips;
        """,
        write_cases(
            (0, b""),
            (0, [3]),
            (5, [1, 2, 3, 4]),
            (10, [3, 2, 4, 1]),
            (2, [5, 1, 4, 2, 3]),
            (20, [7, 7, 2, 5, 2, 9, 1]),
        ),
        bytes(range(16)),
    )

    add(
        50,
        4,
        "lehmer_rank_signed_sum",
        "read",
        "ordering nested-loops signedness loop-state",
        """
        size_t m = n <= 64 ? n : 64;
        if (m == 0) return 0;
        int dup = 0;
        int32_t acc = 0;
        for (size_t i = 0; i < m; i++) {
            uint8_t v = p[i];
            int32_t smaller = 0;
            for (size_t j = i + 1; j < m; j++) {
                if (p[j] < v) smaller++;
                else if (p[j] == v) dup = 1;
            }
            acc += smaller * (int32_t)(i + 1);
        }
        return dup ? (-1 - acc) : acc;
        """,
        read_cases(
            b"",
            [5],
            [1, 2, 3, 4],
            [4, 3, 2, 1],
            [3, 1, 4, 2],
            [3, 1, 3, 2],
            [10, 5, 8, 2, 7, 1],
        ),
        bytes(range(24)),
    )

    add(
        51,
        4,
        "dense_rank_in_place",
        "write",
        "ordering nested-loops buffer-writes tie-breaking",
        """
        size_t m = n <= 64 ? n : 64;
        if (m == 0) return 0;
        int desc = (int)(x & 1u);
        uint16_t uniq[64];
        size_t u = 0;
        for (size_t i = 0; i < m; i++) {
            uint16_t v = p[i];
            int found = 0;
            for (size_t k = 0; k < u; k++) {
                if (uniq[k] == v) {
                    found = 1;
                    break;
                }
            }
            if (!found) {
                size_t pos = u;
                while (pos > 0) {
                    int move = desc ? (uniq[pos - 1] < v) : (uniq[pos - 1] > v);
                    if (!move) break;
                    uniq[pos] = uniq[pos - 1];
                    pos--;
                }
                uniq[pos] = v;
                u++;
            }
        }
        for (size_t i = 0; i < m; i++) {
            uint16_t v = p[i];
            for (size_t k = 0; k < u; k++) {
                if (uniq[k] == v) {
                    p[i] = (uint8_t)k;
                    break;
                }
            }
        }
        return (int32_t)u;
        """,
        write_cases(
            (0, b""),
            (0, [50]),
            (0, [40, 10, 40, 20, 10, 30]),
            (1, [40, 10, 40, 20, 10, 30]),
            (0, [5, 5, 5, 5]),
            (1, [100, 2, 50, 200, 50, 1]),
        ),
        bytes(range(0, 64, 4)),
    )

    add(
        52,
        4,
        "monotone_span_dominance",
        "read",
        "ordering loop-state indirect-indexing bounds",
        """
        size_t m = n <= 64 ? n : 64;
        if (m == 0) return 0;
        uint8_t left_span[64];
        uint8_t stk[64];
        size_t top = 0;
        for (size_t i = 0; i < m; i++) {
            while (top > 0 && p[stk[top - 1]] <= p[i]) top--;
            left_span[i] = (uint8_t)(top == 0 ? (i + 1) : (i - stk[top - 1]));
            stk[top++] = (uint8_t)i;
        }
        top = 0;
        uint32_t total = 0u;
        for (size_t rev = m; rev > 0; rev--) {
            size_t i = rev - 1;
            while (top > 0 && p[stk[top - 1]] < p[i]) top--;
            uint32_t right_span = (uint32_t)(top == 0 ? (m - i) : (stk[top - 1] - i));
            stk[top++] = (uint8_t)i;
            total = (total + (uint32_t)left_span[i] * right_span) % 1000003u;
        }
        return (int32_t)total;
        """,
        read_cases(
            b"",
            [8],
            [1, 2, 3, 4, 5],
            [5, 4, 3, 2, 1],
            [3, 1, 4, 1, 5, 9, 2, 6],
            [4, 4, 4, 4, 4],
        ),
        bytes(range(16)),
    )

    add(
        53,
        4,
        "popcount_key_nibble_sort",
        "scalar",
        "ordering bit-fields tie-breaking packed-output",
        """
        uint8_t arr[8];
        uint8_t pop[8];
        for (uint32_t i = 0; i < 8u; i++) {
            uint8_t v = (uint8_t)((x >> (i * 4u)) & 15u);
            arr[i] = v;
            uint8_t c = (uint8_t)((v & 1u) + ((v >> 1) & 1u) + ((v >> 2) & 1u) + ((v >> 3) & 1u));
            pop[i] = c;
        }
        int rev_tie = (int)(y & 1u);
        for (uint32_t i = 0; i < 8u; i++) {
            uint32_t best = i;
            for (uint32_t j = i + 1u; j < 8u; j++) {
                int better = 0;
                if (pop[j] < pop[best]) better = 1;
                else if (pop[j] == pop[best]) {
                    better = rev_tie ? (arr[j] > arr[best]) : (arr[j] < arr[best]);
                }
                if (better) best = j;
            }
            uint8_t tv = arr[i];
            arr[i] = arr[best];
            arr[best] = tv;
            uint8_t tp = pop[i];
            pop[i] = pop[best];
            pop[best] = tp;
        }
        uint32_t res = 0u;
        for (uint32_t i = 0; i < 8u; i++) {
            res |= (uint32_t)arr[i] << (i * 4u);
        }
        return (int32_t)res;
        """,
        scalar_cases(
            (0x00000000, 0),
            (0xF7318420, 0),
            (0xF7318420, 1),
            (0x12483569, 0),
            (0x12483569, 1),
            (0xABCDEF01, 0),
        ),
    )

    # --- Stage 5 (r054..r060) ---

    add(
        54,
        5,
        "quickselect_median3_kth",
        "write",
        "ordering nested-loops buffer-writes packed-output",
        """
        if (n == 0) return -1;
        size_t k = (size_t)(x % (uint32_t)n);
        size_t lo = 0, hi = n - 1;
        uint32_t calls = 0u;
        while (lo < hi) {
            calls++;
            size_t mid = lo + (hi - lo) / 2;
            if (p[mid] < p[lo]) {
                uint8_t t = p[mid];
                p[mid] = p[lo];
                p[lo] = t;
            }
            if (p[hi] < p[lo]) {
                uint8_t t = p[hi];
                p[hi] = p[lo];
                p[lo] = t;
            }
            if (p[mid] < p[hi]) {
                uint8_t t = p[mid];
                p[mid] = p[hi];
                p[hi] = t;
            }
            uint8_t pivot = p[hi];
            size_t store = lo;
            for (size_t j = lo; j < hi; j++) {
                if (p[j] <= pivot) {
                    uint8_t t = p[store];
                    p[store] = p[j];
                    p[j] = t;
                    store++;
                }
            }
            uint8_t t = p[store];
            p[store] = p[hi];
            p[hi] = t;
            if (store == k) break;
            if (store < k) lo = store + 1;
            else hi = store - 1;
        }
        return (int32_t)(((uint32_t)p[k] << 8) | (calls & 255u));
        """,
        write_cases(
            (0, b""),
            (0, [19]),
            (2, [50, 10, 40, 20, 30]),
            (0, [9, 8, 7, 6, 5, 4, 3, 2, 1]),
            (4, [5, 5, 5, 5, 5, 5]),
            (7, [100, 3, 77, 12, 88, 45, 22, 60, 19, 91]),
        ),
        bytes(range(0, 128, 3)),
    )

    add(
        55,
        5,
        "lis_backtrack_compact",
        "write",
        "ordering recurrence buffer-writes tie-breaking",
        """
        size_t m = n <= 64 ? n : 64;
        if (m == 0) return 0;
        uint8_t dp[64];
        uint8_t par[64];
        uint8_t best_len = 0u;
        size_t best_end = 0;
        for (size_t i = 0; i < m; i++) {
            uint8_t best = 1u;
            uint8_t prev = 255u;
            for (size_t j = 0; j < i; j++) {
                if (p[j] < p[i]) {
                    uint8_t cand = (uint8_t)(dp[j] + 1u);
                    if (cand > best || (cand == best && prev != 255u && p[j] < p[prev])) {
                        best = cand;
                        prev = (uint8_t)j;
                    }
                }
            }
            dp[i] = best;
            par[i] = prev;
            if (best > best_len || (best == best_len && p[i] < p[best_end])) {
                best_len = best;
                best_end = i;
            }
        }
        uint8_t seq[64];
        size_t cur = best_end;
        size_t pos = best_len;
        int write_idx = (int)(x & 1u);
        while (pos > 0) {
            pos--;
            seq[pos] = write_idx ? (uint8_t)cur : p[cur];
            if (par[cur] == 255u) break;
            cur = par[cur];
        }
        for (size_t i = 0; i < best_len; i++) {
            p[i] = seq[i];
        }
        return (int32_t)best_len;
        """,
        write_cases(
            (0, b""),
            (0, [10]),
            (0, [10, 9, 2, 5, 3, 7, 101, 18]),
            (1, [10, 9, 2, 5, 3, 7, 101, 18]),
            (0, [5, 4, 3, 2, 1]),
            (1, [1, 5, 2, 6, 3, 7, 4, 8]),
        ),
        bytes(range(0, 64, 3)),
    )

    add(
        56,
        5,
        "patience_piles_binary",
        "read",
        "ordering bounds loop-state packed-output",
        """
        size_t m = n <= 64 ? n : 64;
        if (m == 0) return 0;
        uint8_t tops[64];
        uint8_t depth[64];
        size_t piles = 0;
        uint32_t probes = 0u;
        for (size_t i = 0; i < m; i++) {
            uint8_t v = p[i];
            size_t lo = 0, hi = piles;
            while (lo < hi) {
                probes++;
                size_t mid = lo + ((hi - lo) >> 1);
                if (tops[mid] < v) lo = mid + 1;
                else hi = mid;
            }
            tops[lo] = v;
            if (lo == piles) {
                depth[piles] = 1u;
                piles++;
            } else {
                depth[lo]++;
            }
        }
        uint32_t max_d = 0u;
        for (size_t i = 0; i < piles; i++) {
            if (depth[i] > max_d) max_d = depth[i];
        }
        return (int32_t)(((uint32_t)piles << 14) | (max_d << 8) | (probes & 255u));
        """,
        read_cases(
            b"",
            [5],
            [1, 2, 3, 4, 5, 6],
            [6, 5, 4, 3, 2, 1],
            [10, 9, 2, 5, 3, 7, 101, 18],
            [3, 3, 3, 3, 3],
            [8, 1, 9, 2, 7, 3, 6, 4, 5],
        ),
        bytes(range(0, 64, 3)),
    )

    add(
        57,
        5,
        "radix_nibble_two_pass",
        "write",
        "ordering bit-fields indirect-indexing buffer-writes",
        """
        size_t m = n <= 64 ? n : 64;
        if (m == 0) return 0;
        uint8_t invert = (x & 1u) ? 255u : 0u;
        uint8_t tmp[64];
        uint16_t cnt[16];
        for (size_t b = 0; b < 16; b++) cnt[b] = 1u;
        for (size_t i = 0; i < m; i++) {
            uint8_t key = (uint8_t)((p[i] ^ invert) & 15u);
            cnt[key]++;
        }
        uint16_t acc = 0u;
        for (size_t b = 0; b < 16; b++) {
            uint16_t c = (uint16_t)(cnt[b] - 1u);
            cnt[b] = acc;
            acc = (uint16_t)(acc + c);
        }
        uint32_t moved1 = 0u;
        for (size_t i = 0; i < m; i++) {
            uint8_t key = (uint8_t)((p[i] ^ invert) & 15u);
            size_t pos = cnt[key]++;
            tmp[pos] = p[i];
            if (pos != i) moved1++;
        }
        for (size_t b = 0; b < 16; b++) cnt[b] = 1u;
        for (size_t i = 0; i < m; i++) {
            uint8_t key = (uint8_t)(((tmp[i] ^ invert) >> 4) & 15u);
            cnt[key]++;
        }
        acc = 0u;
        for (size_t b = 0; b < 16; b++) {
            uint16_t c = (uint16_t)(cnt[b] - 1u);
            cnt[b] = acc;
            acc = (uint16_t)(acc + c);
        }
        uint32_t moved2 = 0u;
        for (size_t i = 0; i < m; i++) {
            uint8_t key = (uint8_t)(((tmp[i] ^ invert) >> 4) & 15u);
            size_t pos = cnt[key]++;
            p[pos] = tmp[i];
            if (pos != i) moved2++;
        }
        return (int32_t)((moved1 << 8) | moved2);
        """,
        write_cases(
            (0, b""),
            (0, [42]),
            (0, [0x35, 0x12, 0x31, 0x15, 0x02, 0x25]),
            (1, [0x35, 0x12, 0x31, 0x15, 0x02, 0x25]),
            (0, [0xFF, 0x00, 0xF0, 0x0F, 0xAA, 0x55]),
            (1, [1, 2, 3, 4, 5, 6, 7, 8]),
        ),
        bytes(range(0, 256, 7)),
    )

    add(
        58,
        5,
        "min_arbitrary_sort_swaps",
        "read",
        "ordering indirect-indexing nested-loops packed-output",
        """
        size_t m = n <= 64 ? n : 64;
        if (m == 0) return 0;
        uint16_t pair[64];
        for (size_t i = 0; i < m; i++) {
            uint16_t elem = (uint16_t)(((uint16_t)p[i] << 8) | (uint16_t)i);
            size_t j = i;
            while (j > 0 && pair[j - 1] > elem) {
                pair[j] = pair[j - 1];
                j--;
            }
            pair[j] = elem;
        }
        uint64_t vis = 0u;
        uint32_t cycles = 0u;
        for (size_t i = 0; i < m; i++) {
            if ((vis >> i) & 1u) continue;
            cycles++;
            size_t cur = i;
            while (((vis >> cur) & 1u) == 0u) {
                vis |= (uint64_t)1u << cur;
                cur = (size_t)(pair[cur] & 255u);
            }
        }
        uint32_t swaps = (uint32_t)m - cycles;
        return (int32_t)((swaps << 8) | cycles);
        """,
        read_cases(
            b"",
            [5],
            [1, 2, 3, 4],
            [4, 3, 2, 1],
            [2, 4, 5, 1, 3],
            [10, 10, 5, 10, 5],
            [7, 1, 6, 2, 5, 3, 4],
        ),
        bytes(range(0, 64, 4)),
    )

    add(
        59,
        5,
        "heap_extract_top_k",
        "write",
        "ordering nested-loops buffer-writes packed-output",
        """
        if (n == 0) return -1;
        uint32_t swaps = 0u;
        for (size_t start = n / 2; start > 0; start--) {
            size_t root = start - 1;
            while (2 * root + 1 < n) {
                size_t child = 2 * root + 1;
                if (child + 1 < n && p[child + 1] > p[child]) child++;
                if (p[root] >= p[child]) break;
                uint8_t t = p[root];
                p[root] = p[child];
                p[child] = t;
                swaps++;
                root = child;
            }
        }
        size_t take = (size_t)(x & 15u) + 1u;
        if (take > n) take = n;
        size_t end = n;
        for (size_t step = 0; step < take; step++) {
            end--;
            uint8_t top = p[0];
            p[0] = p[end];
            p[end] = top;
            swaps++;
            size_t root = 0;
            while (2 * root + 1 < end) {
                size_t child = 2 * root + 1;
                if (child + 1 < end && p[child + 1] > p[child]) child++;
                if (p[root] >= p[child]) break;
                uint8_t t = p[root];
                p[root] = p[child];
                p[child] = t;
                swaps++;
                root = child;
            }
        }
        return (int32_t)(((uint32_t)p[end] << 10) | (swaps & 1023u));
        """,
        write_cases(
            (0, b""),
            (0, [42]),
            (2, [3, 9, 1, 7, 5, 8, 2]),
            (15, [10, 20, 30, 40, 50]),
            (4, [50, 40, 30, 20, 10, 5, 1]),
            (3, [7, 7, 7, 7, 7]),
        ),
        bytes(range(0, 100, 4)),
    )

    add(
        60,
        5,
        "merge_weighted_inversions",
        "read",
        "ordering nested-loops recurrence loop-state",
        """
        size_t m = n <= 64 ? n : 64;
        if (m < 2) return 0;
        uint16_t a[64];
        uint16_t tmp[64];
        for (size_t i = 0; i < m; i++) a[i] = p[i];
        int32_t total = 0;
        for (size_t width = 1; width < m; width <<= 1) {
            for (size_t lo = 0; lo < m; lo += width * 2) {
                size_t mid = lo + width;
                if (mid > m) mid = m;
                size_t hi = lo + width * 2;
                if (hi > m) hi = m;
                int32_t left_sum = 0;
                for (size_t t = lo; t < mid; t++) left_sum += (int32_t)a[t];
                size_t i = lo, j = mid, k = lo;
                while (i < mid && j < hi) {
                    if (a[i] <= a[j]) {
                        left_sum -= (int32_t)a[i];
                        tmp[k++] = a[i++];
                    } else {
                        int32_t rem_cnt = (int32_t)(mid - i);
                        total += left_sum - rem_cnt * (int32_t)a[j];
                        tmp[k++] = a[j++];
                    }
                }
                while (i < mid) tmp[k++] = a[i++];
                while (j < hi) tmp[k++] = a[j++];
                for (size_t t = lo; t < hi; t++) a[t] = (uint16_t)(tmp[t] + 0u);
            }
        }
        return total;
        """,
        read_cases(
            b"",
            [7],
            [1, 2, 3, 4, 5],
            [5, 4, 3, 2, 1],
            [10, 2, 8, 4, 6, 0],
            [20, 20, 10, 10, 5],
            [100, 1, 50, 2, 25, 3, 12, 4],
        ),
        bytes(range(0, 100, 5)),
    )

    return rows
