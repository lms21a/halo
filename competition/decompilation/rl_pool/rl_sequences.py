"""Stage 3-5 sequence algorithm decompilation training functions (r182-r206)."""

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
                "sequences",
                kind,
                body,
                cases,
                alphabet=alphabet,
                stage=stage,
                skills=tuple(skills.split()),
            )
        )

    # --- Stage 3 (8 functions: r182-r189) ---

    add(
        182,
        3,
        "longest_alternating_sign_span",
        "read",
        "loop-state ordering bounds",
        """
        if (n == 0u) return 0;
        uint32_t best = 1u;
        uint32_t cur = 1u;
        int prev_dir = 0;
        for (size_t i = 1; i < n; i++) {
            int dir = 0;
            if (p[i] > p[i - 1]) dir = 1;
            else if (p[i] < p[i - 1]) dir = -1;
            if (dir == 0) {
                cur = 1u;
                prev_dir = 0;
            } else if (dir == -prev_dir) {
                cur++;
                prev_dir = dir;
            } else {
                cur = 2u;
                prev_dir = dir;
            }
            if (cur > best) best = cur;
        }
        return (int32_t)best;
        """,
        read_cases(
            b"",
            b"a",
            b"aaa",
            b"abc",
            b"ababa",
            b"zyxwv",
            b"acbdcefg",
            bytes([1, 5, 2, 6, 3, 3, 7, 1, 8, 0, 9]),
        ),
        bytes([1, 2, 3, 4, 5]),
    )

    add(
        183,
        3,
        "longest_bitonic_mountain",
        "read",
        "loop-state ordering state-machine bounds",
        """
        uint32_t up = 0u;
        uint32_t down = 0u;
        uint32_t best = 0u;
        for (size_t i = 1; i < n; i++) {
            if (p[i] > p[i - 1]) {
                if (down > 0u) {
                    up = 1u;
                    down = 0u;
                } else {
                    up++;
                }
            } else if (p[i] < p[i - 1]) {
                if (up > 0u) {
                    down++;
                    uint32_t len = up + down + 1u;
                    if (len > best) best = len;
                } else {
                    down = 0u;
                }
            } else {
                up = 0u;
                down = 0u;
            }
        }
        return (int32_t)best;
        """,
        read_cases(
            b"",
            b"ab",
            b"aba",
            b"abcba",
            b"abccba",
            b"abcdcbabcdefedcba",
            b"zyx",
            bytes([1, 2, 3, 2, 1, 2, 4, 6, 5, 3, 2, 1]),
        ),
        bytes([1, 2, 3, 4, 5, 6]),
    )

    add(
        184,
        3,
        "double_delta_codec_inplace",
        "write",
        "recurrence buffer-writes loop-state",
        """
        uint8_t s0 = (uint8_t)(x & 255u);
        uint8_t s1 = (uint8_t)((x >> 16) & 255u);
        int decode = (x & 0x100u) != 0u;
        int32_t total = 0;
        if (decode) {
            for (size_t i = 0; i < n; i++) {
                s1 = (uint8_t)(s1 + p[i]);
                s0 = (uint8_t)(s0 + s1);
                p[i] = s0;
                total += s0;
            }
        } else {
            for (size_t i = 0; i < n; i++) {
                uint8_t raw = p[i];
                uint8_t d1 = (uint8_t)(raw - s0);
                uint8_t d2 = (uint8_t)(d1 - s1);
                s0 = raw;
                s1 = d1;
                p[i] = d2;
                total += d2;
            }
        }
        return total;
        """,
        write_cases(
            (0, b""),
            (0, bytes([1, 3, 6, 10, 15])),
            (0x100, bytes([1, 1, 1, 1, 1])),
            (0x0005000A, bytes([20, 35, 55, 80])),
            (0x00020103, bytes([1, 255, 0, 4, 250])),
            (0, bytes([255, 0, 1, 2, 255])),
        ),
    )

    add(
        185,
        3,
        "boyer_moore_strict_majority",
        "read",
        "loop-state bounds early-exit",
        """
        if (n == 0u) return -1;
        uint8_t cand = 0u;
        size_t votes = 0u;
        for (size_t i = 0; i < n; i++) {
            if (votes == 0u) {
                cand = p[i];
                votes = 1u;
            } else if (p[i] == cand) {
                votes++;
            } else {
                votes--;
            }
        }
        size_t hits = 0u;
        for (size_t i = 0; i < n; i++) {
            if (p[i] == cand) hits++;
        }
        return hits * 2u > n ? (int32_t)cand : -1;
        """,
        read_cases(
            b"",
            b"x",
            b"xy",
            b"xyx",
            b"aabb",
            b"abacaba",
            bytes([9, 1, 9, 2, 9, 3, 9]),
            bytes([1, 2, 3, 1, 2, 3]),
        ),
        bytes([1, 2, 3]),
    )

    add(
        186,
        3,
        "rotate_left_three_reversals",
        "write",
        "buffer-writes bounds loop-state packed-output",
        """
        if (n == 0u) return 0;
        size_t k = (size_t)(x % (uint32_t)n);
        for (size_t i = 0, j = k; i + 1u < j; i++, j--) {
            uint8_t t = p[i];
            p[i] = p[j - 1u];
            p[j - 1u] = t;
        }
        for (size_t i = k, j = n; i + 1u < j; i++, j--) {
            uint8_t t = p[i];
            p[i] = p[j - 1u];
            p[j - 1u] = t;
        }
        for (size_t i = 0, j = n; i + 1u < j; i++, j--) {
            uint8_t t = p[i];
            p[i] = p[j - 1u];
            p[j - 1u] = t;
        }
        return (int32_t)(((uint32_t)k << 8) | p[0]);
        """,
        write_cases(
            (3, b""),
            (0, b"abcdef"),
            (2, b"abcdef"),
            (6, b"abcdef"),
            (11, b"abcde"),
            (1, b"z"),
            (7, bytes([10, 20, 30, 40])),
        ),
    )

    add(
        187,
        3,
        "longest_palindrome_center_expand",
        "read",
        "nested-loops bounds tie-breaking packed-output",
        """
        if (n == 0u) return 0;
        size_t best_len = 1u;
        size_t best_pos = 0u;
        for (size_t c = 0; c < n; c++) {
            size_t l = c, r = c;
            while (l > 0u && r + 1u < n && p[l - 1u] == p[r + 1u]) {
                l--;
                r++;
            }
            size_t len = r - l + 1u;
            if (len > best_len) {
                best_len = len;
                best_pos = l;
            }
            if (c + 1u < n && p[c] == p[c + 1u]) {
                l = c;
                r = c + 1u;
                while (l > 0u && r + 1u < n && p[l - 1u] == p[r + 1u]) {
                    l--;
                    r++;
                }
                len = r - l + 1u;
                if (len > best_len) {
                    best_len = len;
                    best_pos = l;
                }
            }
        }
        return (int32_t)(((uint32_t)best_len << 8) | (uint32_t)best_pos);
        """,
        read_cases(
            b"",
            b"a",
            b"abcd",
            b"abacdfgdcaba",
            b"cbbd",
            b"racecar!",
            b"abccba123",
            b"aaaa",
        ),
        b"abc",
    )

    add(
        188,
        3,
        "dedup_at_most_k_runs",
        "write",
        "buffer-writes loop-state bounds bit-fields",
        """
        uint32_t cap = (x & 3u) + 1u;
        int drop_target = (x & 4u) != 0u;
        uint8_t ban = (uint8_t)((x >> 8) & 255u);
        size_t out = 0u;
        uint32_t run = 0u;
        uint8_t prev = 0u;
        for (size_t i = 0; i < n; i++) {
            uint8_t b = p[i];
            if (drop_target && b == ban) continue;
            if (out == 0u || b != prev) {
                prev = b;
                run = 1u;
                p[out++] = b;
            } else if (run < cap) {
                run++;
                p[out++] = b;
            }
        }
        return (int32_t)out;
        """,
        write_cases(
            (0, b""),
            (0, b"aaabbbcc"),
            (1, b"aaabbbcc"),
            (2, b"aaaaabbbbb"),
            (0x6105, b"aabaaabbba"),
            (0x0007, bytes([0, 1, 1, 0, 1, 1, 1, 2])),
        ),
        b"abc\x00\x01",
    )

    add(
        189,
        3,
        "collatz_peak_and_steps",
        "scalar",
        "recurrence loop-state saturation packed-output",
        """
        uint32_t v = (x & 1023u) + 1u;
        uint32_t lim = (y & 127u) + 1u;
        uint32_t peak = v;
        uint32_t steps = 0u;
        while (v != 1u && steps < lim) {
            if ((v & 1u) == 0u) v >>= 1;
            else v = v * 3u + 1u;
            if (v > peak) peak = v;
            steps++;
        }
        if (peak > 65535u) peak = 65535u;
        if (v == 1u) return (int32_t)((peak << 8) | steps);
        return -(int32_t)(v & 0x7FFFu);
        """,
        scalar_cases(
            (0, 10),
            (5, 20),
            (26, 120),
            (26, 10),
            (1023, 127),
            (6, 15),
        ),
    )

    # --- Stage 4 (10 functions: r190-r199) ---

    add(
        190,
        4,
        "longest_k_distinct_subarray",
        "read",
        "nested-loops loop-state bounds packed-output",
        """
        if (n <= 1u) return 0;
        size_t k = (size_t)((p[0] & 7u) + 1u);
        uint8_t vals[9];
        uint8_t cnts[9];
        size_t used = 0u;
        size_t left = 1u;
        size_t best_len = 0u;
        size_t best_start = 0u;
        for (size_t right = 1u; right < n; right++) {
            uint8_t c = p[right];
            size_t found = used;
            for (size_t j = 0; j < used; j++) {
                if (vals[j] == c) {
                    found = j;
                    break;
                }
            }
            if (found < used) {
                cnts[found]++;
            } else {
                vals[used] = c;
                cnts[used] = 1u;
                used++;
            }
            while (used > k) {
                uint8_t rem = p[left++];
                for (size_t j = 0; j < used; j++) {
                    if (vals[j] == rem) {
                        cnts[j]--;
                        if (cnts[j] == 0u) {
                            used--;
                            vals[j] = vals[used];
                            cnts[j] = cnts[used];
                        }
                        break;
                    }
                }
            }
            size_t len = right - left + 1u;
            if (len > best_len) {
                best_len = len;
                best_start = left - 1u;
            }
        }
        return (int32_t)(((uint32_t)best_len << 8) | (uint32_t)best_start);
        """,
        read_cases(
            b"",
            bytes([1]),
            bytes([0, 5, 5, 6, 5, 5, 5]),
            bytes([1, 1, 2, 1, 3, 2, 2, 3, 4]),
            bytes([2, 1, 2, 3, 4, 3, 2, 3, 2, 1]),
            bytes([7, 1, 2, 3, 4, 5, 6, 7, 8, 9]),
        ),
        bytes([0, 1, 2, 3, 4, 5, 6, 7]),
    )

    add(
        191,
        4,
        "sliding_window_bounded_range",
        "read",
        "indirect-indexing loop-state ordering packed-output",
        """
        if (n <= 1u) return 0;
        uint8_t limit = p[0];
        uint8_t maxq[64];
        uint8_t minq[64];
        size_t mxh = 0u, mxt = 0u;
        size_t mnh = 0u, mnt = 0u;
        size_t left = 1u;
        size_t best_len = 0u;
        size_t best_pos = 0u;
        for (size_t right = 1u; right < n; right++) {
            uint8_t v = p[right];
            while (mxt > mxh && p[maxq[mxt - 1u]] <= v) mxt--;
            maxq[mxt++] = (uint8_t)right;
            while (mnt > mnh && p[minq[mnt - 1u]] >= v) mnt--;
            minq[mnt++] = (uint8_t)right;
            while ((uint32_t)p[maxq[mxh]] - (uint32_t)p[minq[mnh]] > (uint32_t)limit) {
                left++;
                if (maxq[mxh] < left) mxh++;
                if (minq[mnh] < left) mnh++;
            }
            size_t len = right - left + 1u;
            if (len > best_len) {
                best_len = len;
                best_pos = left - 1u;
            }
        }
        return (int32_t)(((uint32_t)best_len << 8) | (uint32_t)best_pos);
        """,
        read_cases(
            b"",
            bytes([4]),
            bytes([4, 8, 2, 4, 7]),
            bytes([5, 10, 1, 2, 4, 7, 2]),
            bytes([0, 4, 2, 2, 2, 4, 4]),
            bytes([255, 0, 255, 0, 255]),
            bytes([3, 1, 5, 2, 4, 3, 5, 6, 4]),
        ),
        bytes([0, 2, 4, 5, 7, 8, 10]),
    )

    add(
        192,
        4,
        "fixed_window_spike_excess",
        "read",
        "indirect-indexing loop-state ordering packed-output",
        """
        if (n < 2u) return -1;
        size_t w = (size_t)((p[0] & 15u) + 1u);
        if (n - 1u < w) return -1;
        uint8_t maxd[64];
        size_t head = 0u, tail = 0u;
        uint32_t win_sum = 0u;
        uint32_t spikes = 0u;
        uint32_t best_excess = 0u;
        for (size_t i = 1u; i < n; i++) {
            uint8_t v = p[i];
            win_sum += v;
            while (tail > head && p[maxd[tail - 1u]] <= v) tail--;
            maxd[tail++] = (uint8_t)i;
            if (i > w) {
                win_sum -= p[i - w];
            }
            if (i >= w) {
                size_t lo = i + 1u - w;
                if (maxd[head] < lo) head++;
                uint32_t peak = p[maxd[head]];
                uint32_t excess = win_sum - peak;
                if (excess > best_excess) best_excess = excess;
                if (peak * (uint32_t)w >= win_sum * 2u && win_sum > 0u) spikes++;
            }
        }
        return (int32_t)((spikes << 16) | (best_excess & 0xFFFFu));
        """,
        read_cases(
            b"",
            bytes([2, 10]),
            bytes([0, 5, 10, 20]),
            bytes([2, 1, 1, 20, 2, 2, 1, 30]),
            bytes([3, 100, 100, 100, 100, 100]),
            bytes([1, 0, 255, 0, 255]),
        ),
        bytes([0, 1, 2, 3, 5, 10, 20, 50, 100]),
    )

    add(
        193,
        4,
        "mtf_nibble_codec_inplace",
        "write",
        "buffer-writes indirect-indexing loop-state bit-fields",
        """
        int decode = (x & 1u) != 0u;
        uint32_t rot = (x >> 1) & 15u;
        uint8_t sym[16];
        for (uint32_t k = 0u; k < 16u; k++) {
            sym[k] = (uint8_t)((k + rot) & 15u);
        }
        int32_t cost = 0;
        for (size_t i = 0; i < n; i++) {
            uint8_t hi = p[i] & 0xF0u;
            uint8_t lo = p[i] & 0x0Fu;
            uint32_t pos = 0u;
            uint8_t val = 0u;
            if (!decode) {
                val = lo;
                while (pos < 16u && sym[pos] != val) pos++;
                p[i] = (uint8_t)(hi | pos);
            } else {
                pos = lo;
                val = sym[pos];
                p[i] = (uint8_t)(hi | val);
            }
            cost += (int32_t)pos;
            for (uint32_t j = pos; j > 0u; j--) {
                sym[j] = sym[j - 1u];
            }
            sym[0] = val;
        }
        return cost;
        """,
        write_cases(
            (0, b""),
            (0, bytes([3, 3, 3, 5, 3, 0])),
            (1, bytes([3, 0, 0, 5, 1, 2])),
            (6, bytes([0xA1, 0xB2, 0xC1, 0xD3])),
            (7, bytes([0x10, 0x20, 0x3F, 0x4E])),
            (0, bytes([15, 14, 13, 15, 14, 13])),
        ),
        bytes(range(16)),
    )

    add(
        194,
        4,
        "rle_packbits_decode_inplace",
        "write",
        "buffer-writes bounds error-contract state-machine",
        """
        if (n == 0u) return 0;
        size_t cap = (size_t)(x & 63u);
        if (cap == 0u || cap > n) cap = n;
        int stop_nop = (x & 0x100u) != 0u;
        uint8_t xor_m = (uint8_t)((x >> 16) & 255u);
        uint8_t tmp[64];
        size_t pos = 0u;
        size_t out = 0u;
        while (pos < n) {
            uint8_t c = p[pos++];
            if (c < 128u) {
                size_t len = (size_t)c + 1u;
                if (len > n - pos) return -1;
                if (len > cap - out) return -2;
                for (size_t k = 0; k < len; k++) {
                    tmp[out++] = p[pos++];
                }
            } else if (c > 128u) {
                size_t len = 257u - (size_t)c;
                if (pos >= n) return -1;
                if (len > cap - out) return -2;
                uint8_t v = p[pos++];
                for (size_t k = 0; k < len; k++) {
                    tmp[out++] = v;
                }
            } else if (stop_nop) {
                break;
            }
        }
        for (size_t i = 0; i < out; i++) {
            p[i] = (uint8_t)(tmp[i] ^ xor_m);
        }
        return (int32_t)out;
        """,
        write_cases(
            (0, b""),
            (0, bytes([2, 65, 66, 67, 254, 90])),
            (0x00010108, bytes([1, 10, 20, 128, 250, 99])),
            (0, bytes([253, 7, 128, 0, 8, 0, 9])),
            (0, bytes([5, 1, 2])),
            (3, bytes([252, 9])),
            (0, bytes([255])),
        ),
        bytes([0, 1, 2, 128, 253, 254, 255, 42, 65]),
    )

    add(
        195,
        4,
        "rle_sentinel_compress_inplace",
        "write",
        "buffer-writes loop-state bounds early-exit",
        """
        if (n == 0u) return 0;
        uint8_t sent = (uint8_t)(x & 255u);
        uint8_t bias = (uint8_t)((x >> 8) & 255u);
        uint8_t outbuf[64];
        size_t out = 0u;
        size_t i = 0u;
        while (i < n) {
            uint8_t b = p[i];
            size_t run = 1u;
            while (i + run < n && p[i + run] == b && run < 255u) run++;
            if (run >= 3u || b == sent) {
                if (out + 3u > n) return -1;
                outbuf[out++] = sent;
                outbuf[out++] = (uint8_t)run;
                outbuf[out++] = b;
            } else {
                if (out + run > n) return -1;
                for (size_t k = 0; k < run; k++) outbuf[out++] = b;
            }
            i += run;
        }
        for (size_t k = 0; k < out; k++) {
            p[k] = (uint8_t)(outbuf[k] ^ bias);
        }
        return (int32_t)out;
        """,
        write_cases(
            (0xFE, b""),
            (0xFE, b"aaaaabbcdddd"),
            (0x0161, b"abbbcc"),
            (0xFE, bytes([0xFE])),
            (0xFE, bytes([1, 1, 2, 2, 3, 3])),
            (0x0041, b"AAAAABBB"),
            (0x02FF, bytes([5, 5, 5, 5, 0xFF, 6])),
        ),
        bytes([1, 2, 3, 0xFE, 65, 66]),
    )

    add(
        196,
        4,
        "floyd_cycle_tortoise_hare",
        "read",
        "indirect-indexing loop-state bounds packed-output",
        """
        if (n == 0u) return -1;
        size_t t = 0u;
        size_t h = 0u;
        for (;;) {
            if (p[t] >= n) return -2;
            t = p[t];
            if (p[h] >= n) return -2;
            h = p[h];
            if (p[h] >= n) return -2;
            h = p[h];
            if (t == h) break;
        }
        t = 0u;
        uint32_t mu = 0u;
        while (t != h) {
            t = p[t];
            h = p[h];
            mu++;
        }
        uint32_t lam = 1u;
        h = p[t];
        while (h != t) {
            h = p[h];
            lam++;
        }
        return (int32_t)((mu << 8) | lam);
        """,
        read_cases(
            b"",
            bytes([0]),
            bytes([1, 2, 3]),
            bytes([1, 2, 3, 1]),
            bytes([1, 2, 3, 4, 5, 2]),
            bytes([2, 0, 1]),
            bytes([1, 2, 99, 0]),
            bytes([1, 1, 0]),
        ),
        bytes(range(12)),
    )

    add(
        197,
        4,
        "shortest_period_prefix_kmp",
        "read",
        "recurrence indirect-indexing loop-state packed-output",
        """
        if (n == 0u) return 0;
        uint8_t pi[64];
        pi[0] = 0u;
        uint32_t max_b = 0u;
        for (size_t i = 1u; i < n; i++) {
            size_t j = pi[i - 1u];
            while (j > 0u && p[i] != p[j]) j = pi[j - 1u];
            if (p[i] == p[j]) j++;
            pi[i] = (uint8_t)j;
            if ((uint32_t)j > max_b) max_b = (uint32_t)j;
        }
        uint32_t period = (uint32_t)(n - (size_t)pi[n - 1u]);
        uint32_t exact = ((uint32_t)n % period == 0u && period < (uint32_t)n) ? 1u : 0u;
        return (int32_t)((exact << 16) | (period << 8) | max_b);
        """,
        read_cases(
            b"",
            b"a",
            b"aaaa",
            b"ababab",
            b"abababa",
            b"abcabxabcab",
            b"abcdef",
            b"aabaaabaa",
        ),
        b"abc",
    )

    add(
        198,
        4,
        "stable_partition_pivot_inplace",
        "write",
        "buffer-writes nested-loops ordering packed-output",
        """
        uint8_t thresh = (uint8_t)(x & 255u);
        int rev_pred = (x & 0x100u) != 0u;
        size_t pos = 0u;
        uint32_t shifts = 0u;
        for (size_t i = 0u; i < n; i++) {
            int take = rev_pred ? (p[i] >= thresh) : (p[i] < thresh);
            if (take) {
                for (size_t j = i; j > pos; j--) {
                    uint8_t t = p[j];
                    p[j] = p[j - 1u];
                    p[j - 1u] = t;
                    shifts++;
                }
                pos++;
            }
        }
        return (int32_t)(((uint32_t)pos << 12) | (shifts & 0xFFFu));
        """,
        write_cases(
            (5, b""),
            (5, bytes([9, 1, 8, 2, 7, 3, 6, 4])),
            (0x105, bytes([9, 1, 8, 2, 7, 3, 6, 4])),
            (10, bytes([1, 2, 3, 4])),
            (0, bytes([1, 2, 3, 4])),
            (50, bytes([50, 49, 51, 48, 50, 10])),
        ),
        bytes([1, 5, 10, 20, 50, 100]),
    )

    add(
        199,
        4,
        "pisano_general_period_stats",
        "scalar",
        "recurrence loop-state bounds packed-output",
        """
        uint32_t m = (x & 31u) + 2u;
        uint32_t a0 = (y & 31u) % m;
        uint32_t b0 = ((y >> 5) & 31u) % m;
        uint32_t a = a0;
        uint32_t b = b0;
        uint32_t period = 0u;
        uint32_t zeros = 0u;
        uint32_t max_v = a0 > b0 ? a0 : b0;
        for (uint32_t step = 0u; step < 256u; step++) {
            if (a == 0u) zeros++;
            if (a > max_v) max_v = a;
            uint32_t nxt = a + b;
            if (nxt >= m) nxt -= m;
            a = b;
            b = nxt;
            period++;
            if (a == a0 && b == b0) break;
        }
        return (int32_t)((period << 12) | ((zeros & 63u) << 6) | (max_v & 63u));
        """,
        scalar_cases(
            (0, 0),
            (0, 32),
            (3, 32),
            (8, 33),
            (15, 0x0041),
            (31, 0x00A5),
        ),
    )

    # --- Stage 5 (7 functions: r200-r206) ---

    add(
        200,
        5,
        "boyer_moore_two_thirds_heavy",
        "read",
        "loop-state bounds ordering packed-output",
        """
        if (n == 0u) return -1;
        uint8_t c1 = 0u, c2 = 0u;
        size_t k1 = 0u, k2 = 0u;
        for (size_t i = 0u; i < n; i++) {
            uint8_t v = p[i];
            if (k1 > 0u && v == c1) {
                k1++;
            } else if (k2 > 0u && v == c2) {
                k2++;
            } else if (k1 == 0u) {
                c1 = v;
                k1 = 1u;
            } else if (k2 == 0u) {
                c2 = v;
                k2 = 1u;
            } else {
                k1--;
                k2--;
            }
        }
        size_t n1 = 0u, n2 = 0u;
        for (size_t i = 0u; i < n; i++) {
            if (k1 > 0u && p[i] == c1) n1++;
            else if (k2 > 0u && p[i] == c2) n2++;
        }
        int ok1 = (k1 > 0u && n1 * 3u > n);
        int ok2 = (k2 > 0u && n2 * 3u > n);
        if (!ok1 && !ok2) return -1;
        if (ok1 && ok2) {
            uint32_t lo = c1 < c2 ? c1 : c2;
            uint32_t hi = c1 < c2 ? c2 : c1;
            return (int32_t)((2u << 16) | (hi << 8) | lo);
        }
        uint32_t w = ok1 ? c1 : c2;
        return (int32_t)((1u << 16) | w);
        """,
        read_cases(
            b"",
            b"a",
            b"ab",
            b"abc",
            b"aabbc",
            b"aabacba",
            bytes([5, 5, 1, 2, 5, 3, 4]),
            bytes([9, 8, 9, 8, 7, 9, 8]),
        ),
        bytes([1, 2, 3, 4]),
    )

    add(
        201,
        5,
        "monotone_span_distance_inplace",
        "write",
        "buffer-writes indirect-indexing ordering packed-output",
        """
        if (n == 0u) return 0;
        int stock_span = (x & 1u) != 0u;
        uint8_t idx_stk[64];
        uint8_t val_stk[64];
        size_t sp = 0u;
        uint32_t max_sp = 0u;
        uint32_t best_d = 0u;
        uint32_t sum_d = 0u;
        if (!stock_span) {
            for (size_t i = 0u; i < n; i++) {
                uint8_t cur = p[i];
                while (sp > 0u && val_stk[sp - 1u] < cur) {
                    size_t pos = idx_stk[--sp];
                    uint32_t d = (uint32_t)(i - pos);
                    p[pos] = (uint8_t)d;
                    if (d > best_d) best_d = d;
                    sum_d += d;
                }
                idx_stk[sp] = (uint8_t)i;
                val_stk[sp] = cur;
                sp++;
                if ((uint32_t)sp > max_sp) max_sp = (uint32_t)sp;
            }
            while (sp > 0u) {
                p[idx_stk[--sp]] = 0u;
            }
        } else {
            for (size_t i = 0u; i < n; i++) {
                uint8_t cur = p[i];
                while (sp > 0u && val_stk[sp - 1u] <= cur) sp--;
                uint32_t span = sp == 0u ? (uint32_t)(i + 1u) : (uint32_t)(i - (size_t)idx_stk[sp - 1u]);
                p[i] = (uint8_t)span;
                if (span > best_d) best_d = span;
                sum_d += span;
                idx_stk[sp] = (uint8_t)i;
                val_stk[sp] = cur;
                sp++;
                if ((uint32_t)sp > max_sp) max_sp = (uint32_t)sp;
            }
        }
        return (int32_t)(((max_sp & 127u) << 15) | ((best_d & 127u) << 8) | (sum_d & 0xFFu));
        """,
        write_cases(
            (0, b""),
            (1, b""),
            (0, bytes([73, 74, 75, 71, 69, 72, 76, 73])),
            (1, bytes([100, 80, 60, 70, 60, 75, 85])),
            (0, bytes([5, 4, 3, 2, 1])),
            (1, bytes([1, 2, 3, 4, 5])),
            (0, bytes([3, 3, 3, 4, 3])),
            (1, bytes([50, 50, 50, 50])),
        ),
        bytes([10, 20, 30, 40, 50, 60]),
    )

    add(
        202,
        5,
        "kadane_circular_max_subarray",
        "read",
        "recurrence signedness tie-breaking packed-output",
        """
        if (n == 0u) return 0;
        int32_t v0 = p[0] >= 128u ? (int32_t)p[0] - 256 : (int32_t)p[0];
        int32_t total = v0;
        int32_t cur_max = v0, best_max = v0;
        uint32_t cur_max_len = 1u, best_max_len = 1u;
        int32_t cur_min = v0, best_min = v0;
        uint32_t cur_min_len = 1u, best_min_len = 1u;
        for (size_t i = 1u; i < n; i++) {
            int32_t v = p[i] >= 128u ? (int32_t)p[i] - 256 : (int32_t)p[i];
            total += v;
            if (cur_max + v > v) {
                cur_max += v;
                cur_max_len++;
            } else {
                cur_max = v;
                cur_max_len = 1u;
            }
            if (cur_max > best_max || (cur_max == best_max && cur_max_len < best_max_len)) {
                best_max = cur_max;
                best_max_len = cur_max_len;
            }
            if (cur_min + v < v) {
                cur_min += v;
                cur_min_len++;
            } else {
                cur_min = v;
                cur_min_len = 1u;
            }
            if (cur_min < best_min || (cur_min == best_min && cur_min_len > best_min_len)) {
                best_min = cur_min;
                best_min_len = cur_min_len;
            }
        }
        int32_t best_sum = best_max;
        uint32_t best_len = best_max_len;
        if (best_max >= 0 && best_min_len < (uint32_t)n) {
            int32_t wrap_sum = total - best_min;
            uint32_t wrap_len = (uint32_t)n - best_min_len;
            if (wrap_sum > best_sum || (wrap_sum == best_sum && wrap_len < best_len)) {
                best_sum = wrap_sum;
                best_len = wrap_len;
            }
        }
        return best_sum * 100 + (int32_t)best_len;
        """,
        read_cases(
            b"",
            bytes([5]),
            bytes([250, 253, 251]),
            bytes([5, 253, 5]),
            bytes([3, 255, 2, 255]),
            bytes([10, 240, 240, 10]),
            bytes([1, 2, 3, 4]),
            bytes([0, 0, 0]),
        ),
        bytes([0, 1, 5, 10, 245, 250, 254, 255]),
    )

    add(
        203,
        5,
        "bwt_direct_sort_transform",
        "write",
        "buffer-writes nested-loops ordering indirect-indexing",
        """
        if (n == 0u) return -1;
        int desc = (x & 1u) != 0u;
        uint8_t xor_m = (uint8_t)((x >> 8) & 255u);
        uint8_t idx[64];
        for (size_t i = 0u; i < n; i++) idx[i] = (uint8_t)i;
        for (size_t i = 1u; i < n; i++) {
            uint8_t key = idx[i];
            size_t j = i;
            while (j > 0u) {
                uint8_t a = idx[j - 1u];
                int cmp = 0;
                for (size_t k = 0u; k < n; k++) {
                    size_t pa = (size_t)a + k;
                    if (pa >= n) pa -= n;
                    size_t pk = (size_t)key + k;
                    if (pk >= n) pk -= n;
                    if (p[pa] != p[pk]) {
                        cmp = p[pa] < p[pk] ? -1 : 1;
                        break;
                    }
                }
                if (desc ? (cmp < 0) : (cmp > 0)) {
                    idx[j] = idx[j - 1u];
                    j--;
                } else {
                    break;
                }
            }
            idx[j] = key;
        }
        uint8_t last[64];
        uint32_t primary = 0u;
        for (size_t i = 0u; i < n; i++) {
            if (idx[i] == 0u) primary = (uint32_t)i;
            size_t prev = idx[i] == 0u ? (n - 1u) : ((size_t)idx[i] - 1u);
            last[i] = p[prev];
        }
        uint32_t runs = 1u;
        for (size_t i = 0u; i < n; i++) {
            if (i > 0u && last[i] != last[i - 1u]) runs++;
            p[i] = (uint8_t)(last[i] ^ xor_m);
        }
        return (int32_t)((primary << 8) | runs);
        """,
        write_cases(
            (0, b""),
            (0, b"banana"),
            (1, b"banana"),
            (0x0200, b"abracadabra"),
            (0, b"aaaa"),
            (0, b"x"),
            (1, b"mississippi"),
        ),
        b"abnr",
    )

    add(
        204,
        5,
        "duval_lyndon_and_min_rotation",
        "read",
        "nested-loops ordering loop-state packed-output",
        """
        if (n == 0u) return 0;
        size_t i = 0u;
        uint32_t factors = 0u;
        uint32_t max_len = 0u;
        while (i < n) {
            size_t j = i + 1u;
            size_t k = i;
            while (j < n && p[k] <= p[j]) {
                if (p[k] < p[j]) k = i;
                else k++;
                j++;
            }
            size_t flen = j - k;
            while (i <= k) {
                factors++;
                if ((uint32_t)flen > max_len) max_len = (uint32_t)flen;
                i += flen;
            }
        }
        size_t m2 = n * 2u;
        size_t a = 0u;
        uint32_t min_rot = 0u;
        while (a < n) {
            min_rot = (uint32_t)a;
            size_t b = a + 1u;
            size_t c = a;
            while (b < m2) {
                uint8_t vc = p[c >= n ? c - n : c];
                uint8_t vb = p[b >= n ? b - n : b];
                if (vc > vb) break;
                if (vc < vb) c = a;
                else c++;
                b++;
            }
            size_t step = b - c;
            while (a <= c) a += step;
        }
        return (int32_t)(((factors & 127u) << 14) | ((max_len & 127u) << 7) | (min_rot & 127u));
        """,
        read_cases(
            b"",
            b"a",
            b"dcba",
            b"abcd",
            b"bbaaccaadd",
            b"cabab",
            b"abacaba",
            b"zzzz",
        ),
        b"abcd",
    )

    add(
        205,
        5,
        "z_box_prefix_array_inplace",
        "write",
        "buffer-writes recurrence indirect-indexing packed-output",
        """
        if (n == 0u) return 0;
        uint8_t cap = (uint8_t)(x & 63u);
        if (cap == 0u) cap = 64u;
        int fold_case = (x & 64u) != 0u;
        uint8_t z[64];
        z[0] = (uint8_t)n;
        size_t l = 0u, r = 0u;
        uint32_t max_z = 0u;
        uint32_t sum_z = 0u;
        for (size_t i = 1u; i < n; i++) {
            size_t zi = 0u;
            if (i <= r) {
                size_t rem = r - i + 1u;
                zi = z[i - l] < rem ? (size_t)z[i - l] : rem;
            }
            while (i + zi < n) {
                uint8_t a = p[zi];
                uint8_t b = p[i + zi];
                if (fold_case) {
                    if (a >= 'A' && a <= 'Z') a = (uint8_t)(a + 32u);
                    if (b >= 'A' && b <= 'Z') b = (uint8_t)(b + 32u);
                }
                if (a != b) break;
                zi++;
            }
            z[i] = (uint8_t)zi;
            if (i + zi > r + 1u) {
                l = i;
                r = i + zi - 1u;
            }
            if ((uint32_t)zi > max_z) max_z = (uint32_t)zi;
            sum_z += (uint32_t)zi;
        }
        for (size_t i = 0u; i < n; i++) {
            uint8_t v = z[i] > cap ? cap : z[i];
            p[i] = v;
        }
        return (int32_t)((max_z << 12) | (sum_z & 0xFFFu));
        """,
        write_cases(
            (0, b""),
            (0, b"aabxaabxcaabxaabxay"),
            (64, b"AbcABcabC"),
            (3, b"aaaaaa"),
            (0, b"abcdef"),
            (66, b"aAaAaA"),
        ),
        b"abABx",
    )

    add(
        206,
        5,
        "manacher_parity_lengths_inplace",
        "write",
        "buffer-writes recurrence indirect-indexing packed-output",
        """
        if (n == 0u) return 0;
        int even_mode = (x & 1u) != 0u;
        uint8_t rad[64];
        size_t l = 0u, r = 0u;
        uint32_t best_len = 0u;
        uint32_t best_idx = 0u;
        uint32_t pal_count = 0u;
        if (!even_mode) {
            for (size_t i = 0u; i < n; i++) {
                size_t k = 1u;
                if (i < r) {
                    size_t mir = l + (r - 1u) - i;
                    size_t lim = r - i;
                    k = (size_t)rad[mir] < lim ? (size_t)rad[mir] : lim;
                }
                while (i >= k && i + k < n && p[i - k] == p[i + k]) k++;
                rad[i] = (uint8_t)k;
                if (i + k > r) {
                    l = i + 1u - k;
                    r = i + k;
                }
                uint32_t plen = (uint32_t)(2u * k - 1u);
                if (plen > best_len) {
                    best_len = plen;
                    best_idx = (uint32_t)i;
                }
                pal_count += (uint32_t)k;
            }
            for (size_t i = 0u; i < n; i++) p[i] = (uint8_t)(2u * rad[i] - 1u);
        } else {
            for (size_t i = 0u; i < n; i++) {
                size_t k = 0u;
                if (i < r) {
                    size_t mir = l + r - i;
                    size_t lim = r - i;
                    k = (size_t)rad[mir] < lim ? (size_t)rad[mir] : lim;
                }
                while (i >= k + 1u && i + k < n && p[i - k - 1u] == p[i + k]) k++;
                rad[i] = (uint8_t)k;
                if (k > 0u && i + k > r) {
                    l = i - k;
                    r = i + k;
                }
                uint32_t plen = (uint32_t)(2u * k);
                if (plen > best_len) {
                    best_len = plen;
                    best_idx = (uint32_t)i;
                }
                pal_count += (uint32_t)k;
            }
            for (size_t i = 0u; i < n; i++) p[i] = (uint8_t)(2u * rad[i]);
        }
        return (int32_t)(((pal_count & 0x3FFu) << 12) | ((best_idx & 63u) << 6) | (best_len & 63u));
        """,
        write_cases(
            (0, b""),
            (1, b""),
            (0, b"a"),
            (0, b"abacaba"),
            (1, b"abccba"),
            (1, b"aaaaaa"),
            (0, b"abcdef"),
            (1, b"aabbaacc"),
        ),
        b"abc",
    )

    return rows
