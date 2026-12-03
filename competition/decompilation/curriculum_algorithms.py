"""Sequence, ordering, grid, and optimization questions for the decompilation curriculum."""

from corpus import Item, read_cases, write_cases


def items() -> list[Item]:
    return [
        Item(
            "q36",
            "alternating_parity_span",
            "sequences",
            "read",
            """
            size_t streak = 0, best = 0;
            for (size_t i = 0; i < n; i++) {
                if (i && ((p[i] ^ p[i - 1]) & 1u)) streak++;
                else streak = 1;
                if (streak > best) best = streak;
            }
            return (int32_t)best;
            """,
            read_cases([], [0], [3, 3, 5], [2, 3, 4, 6, 1], range(64), [255] * 64),
            stage=2,
            skills=("bit-fields", "loop-state"),
        ),
        Item(
            "q37",
            "first_high_water_mark",
            "sequences",
            "read",
            """
            int level = 0, peak = 0, at = 0;
            for (size_t i = 0; i < n; i++) {
                level += (int)(p[i] & 15u) - 8;
                if (level > peak) { peak = level; at = (int)i + 1; }
            }
            return peak * 128 + at;
            """,
            read_cases([], [8], [0, 9], [10, 7, 9], [9, 9, 7], [255] * 64, [0] * 64),
            stage=2,
            skills=("signedness", "tie-breaking", "packed-output"),
        ),
        Item(
            "q38",
            "strict_majority",
            "sequences",
            "read",
            """
            unsigned candidate = 0;
            size_t votes = 0;
            for (size_t i = 0; i < n; i++) {
                if (!votes) candidate = p[i];
                if (p[i] == candidate) votes++;
                else votes--;
            }
            size_t count = 0;
            for (size_t i = 0; i < n; i++) count += p[i] == candidate;
            return count > n / 2 ? (int32_t)candidate : -1;
            """,
            read_cases([], [0], [1, 2], [5, 9, 5], [1, 2, 3, 3], [255] * 33 + [0] * 31),
            b"abc",
            stage=3,
            skills=("loop-state", "bounds"),
        ),
        Item(
            "q39",
            "slide_nonzero_left",
            "ordering",
            "write",
            """
            (void)x;
            size_t pos = 0;
            int moved = 0;
            for (size_t i = 0; i < n; i++) {
                if (!p[i]) continue;
                if (i != pos) moved++;
                p[pos++] = p[i];
            }
            while (pos < n) p[pos++] = 0;
            return moved;
            """,
            write_cases((0, []), (1, [0]), (0, [1, 2, 0]), (7, [0, 3, 0, 2]), (3, [0, 1] * 32)),
            bytes(range(4)),
            stage=2,
            skills=("buffer-writes", "ordering", "loop-state"),
        ),
        Item(
            "q40",
            "merge_two_sorted_runs",
            "ordering",
            "write",
            """
            if (n > 64) return -1;
            size_t cut = x % (n + 1);
            for (size_t i = 1; i < n; i++)
                if (i != cut && p[i] < p[i-1]) return -(int32_t)i;
            uint8_t merged[64];
            size_t left = 0, right = cut;
            int crossings = 0;
            for (size_t i = 0; i < n; i++) {
                if (right == n || (left < cut && p[left] <= p[right]))
                    merged[i] = p[left++];
                else {
                    crossings += (int)(cut - left);
                    merged[i] = p[right++];
                }
            }
            for (size_t i = 0; i < n; i++) p[i] = merged[i];
            return crossings;
            """,
            write_cases(
                (0, []),
                (0, [1, 1, 2]),
                (3, [1, 4, 5, 2, 4]),
                (2, [2, 1, 3]),
                (2, [1, 2, 7, 3]),
                (1, [1, 1]),
                (32, list(range(32)) * 2),
            ),
            stage=3,
            skills=("ordering", "error-contract", "buffer-writes", "tie-breaking"),
        ),
        Item(
            "q41",
            "rank_present_nibbles",
            "ordering",
            "read",
            """
            if (n == 0) return -1;
            unsigned rank = p[0] & 15u, mask = 0;
            for (size_t i = 1; i < n; i++) mask |= 1u << (p[i] & 15u);
            for (int value = 15; value >= 0; value--) {
                if (!(mask & (1u << value))) continue;
                if (!rank) return value;
                rank--;
            }
            return -1;
            """,
            read_cases([], [1], [0, 0], [1, 8, 15, 8, 36], [3, 1, 1], [15] + list(range(16))),
            stage=2,
            skills=("bit-fields", "ordering", "early-exit"),
        ),
        Item(
            "q42",
            "next_lexicographic_order",
            "ordering",
            "write",
            """
            (void)x;
            if (n < 2) return -1;
            size_t start = n - 1;
            while (start && p[start - 1] >= p[start]) start--;
            int pivot = -1;
            if (start) {
                pivot = (int)start - 1;
                size_t j = n - 1;
                while (p[j] <= p[pivot]) j--;
                uint8_t t = p[j]; p[j] = p[pivot]; p[pivot] = t;
            }
            for (size_t end = n - 1; start < end; start++, end--) {
                uint8_t t = p[start]; p[start] = p[end]; p[end] = t;
            }
            return pivot;
            """,
            write_cases(
                (0, []), (43, [7]), (0, [1, 3, 2]), (9, [3, 2, 1]), (1, [1, 5, 5]), (0, [1, 1, 1]), (0, range(64))
            ),
            bytes(range(4)),
            stage=3,
            skills=("ordering", "bounds", "buffer-writes"),
        ),
        Item(
            "q43",
            "four_column_diagonal",
            "grids",
            "read",
            """
            int sum = 0;
            for (size_t row = 0; row < 4; row++) {
                size_t left = 4 * row + row;
                size_t right = 4 * row + 3 - row;
                if (left < n) sum += p[left];
                if (right < n) sum -= p[right];
            }
            return sum;
            """,
            read_cases([], [17], [0, 0, 0, 7], range(6), [255, 0, 0, 0] + [0] * 12, range(16), [1] * 16 + [255] * 48),
            stage=2,
            skills=("bounds", "indirect-indexing", "signedness"),
        ),
        Item(
            "q44",
            "voting_neighbours",
            "grids",
            "read",
            """
            if (!n) return 0;
            size_t w = 1 + (p[0] & 7u), count = n - 1;
            unsigned result = 0;
            for (size_t i = 0; i < count; i++) {
                if (p[1+i] & 1u) continue;
                unsigned votes = 0;
                if (i % w) votes += p[i] & 1u;
                if (i % w + 1 < w && i + 1 < count) votes += p[2+i] & 1u;
                if (i >= w) votes += p[1+i-w] & 1u;
                if (i+w < count) votes += p[1+i+w] & 1u;
                if (votes == 2) result++;
            }
            return (int32_t)result;
            """,
            read_cases(
                [], [2], [0, 1, 0, 1], [2, 1, 0, 1, 0, 1], [3, 0, 0, 1, 0, 1], [1, 1, 0, 0, 1], [7] + [1, 0, 1] * 21
            ),
            stage=3,
            skills=("bounds", "indirect-indexing", "bit-fields"),
        ),
        Item(
            "q45",
            "occupied_bounding_box",
            "grids",
            "read",
            """
            if (!n) return -1;
            int w = 1 + (p[0] & 7), x0 = w, x1 = -1, y0 = 64, y1 = -1;
            for (size_t k = 1; k < n; k++) {
                if (p[k] < 128) continue;
                int col = (int)(k - 1) % w, row = (int)(k - 1) / w;
                if (col < x0) x0 = col;
                if (col > x1) x1 = col;
                if (row < y0) y0 = row;
                y1 = row;
            }
            if (x1 < 0) return -1;
            return (y0 << 16) | (y1 << 8) | (x0 << 4) | x1;
            """,
            read_cases([], [3], [0, 127, 128], [2, 0, 128, 0, 255], [7] + [0] * 62 + [128], [0] + [0] * 62 + [255]),
            stage=2,
            skills=("bounds", "packed-output", "loop-state"),
        ),
        Item(
            "q46",
            "rotate_complete_tiles",
            "grids",
            "write",
            """
            size_t w = 1 + (x & 7u);
            int changed = 0;
            for (size_t top = 0; top + w < n; top += 2*w) {
                for (size_t c = 0; c + 1 < w && top + w + c + 1 < n; c += 2) {
                    size_t a = top+c, b = a+1, d = a+w, e = d+1;
                    uint8_t first = p[a];
                    changed += (p[a] != p[d]) + (p[d] != p[e])
                             + (p[e] != p[b]) + (p[b] != first);
                    p[a] = p[d]; p[d] = p[e]; p[e] = p[b]; p[b] = first;
                }
            }
            return changed;
            """,
            write_cases(
                (1, []), (0, range(64)), (1, [1, 2, 3, 4]), (2, range(8)), (3, [7] * 8), (7, range(64)), (3, range(6))
            ),
            stage=3,
            skills=("bounds", "buffer-writes", "indirect-indexing", "nested-loops"),
        ),
        Item(
            "q47",
            "trapped_water_volume",
            "optimization",
            "read",
            """
            if (n < 3) return 0;
            size_t left = 0, right = n-1;
            unsigned lmax = 0, rmax = 0, volume = 0;
            while (left < right) {
                if (p[left] < p[right]) {
                    unsigned v = p[left++];
                    if (v > lmax) lmax = v; else volume += lmax - v;
                } else {
                    unsigned v = p[right--];
                    if (v > rmax) rmax = v; else volume += rmax - v;
                }
            }
            return (int32_t)volume;
            """,
            read_cases([], [1, 0], [3, 1, 3], [4, 0, 1, 0, 3], [1, 2, 3], [255] + [0] * 62 + [255]),
            stage=3,
            skills=("loop-state", "bounds", "ordering"),
        ),
        Item(
            "q48",
            "minimum_three_way_assignment",
            "optimization",
            "read",
            """
            if (n < 9) return -1;
            int best = 766, code = 0;
            for (int a = 0; a < 3; a++) {
                for (int b = 0; b < 3; b++) {
                    if (a == b) continue;
                    int c = 3 - a - b;
                    int cost = p[a] + p[3+b] + p[6+c];
                    if (cost < best) { best = cost; code = 9*a + 3*b + c; }
                }
            }
            return best * 32 + code;
            """,
            read_cases([], [0] * 8, [0] * 9, [255] * 9, [9, 1, 8, 1, 9, 8, 9, 8, 2], [1, 9, 9, 9, 1, 9, 9, 9, 1, 255]),
            stage=3,
            skills=("nested-loops", "indirect-indexing", "tie-breaking", "packed-output"),
        ),
        Item(
            "q49",
            "compatible_meetings",
            "optimization",
            "read",
            """
            unsigned available = 0, count = 0, idle = 0;
            for (;;) {
                unsigned selected = 256, start = 0;
                for (size_t i = 0; i + 1 < n; i += 2) {
                    unsigned a = p[i], b = p[i+1];
                    if (a < available || b <= a) continue;
                    if (b < selected || (b == selected && a > start)) {
                        selected = b; start = a;
                    }
                }
                if (selected == 256) break;
                idle += start - available;
                available = selected;
                count++;
            }
            return (int32_t)(256u * count + idle);
            """,
            read_cases(
                [],
                [2],
                [5, 5],
                [0, 4, 2, 4, 4, 7],
                [8, 9, 0, 2, 1, 8, 2, 7, 77],
                [250, 255],
                [7, 1, 0, 1, 0, 1],
                range(64),
            ),
            stage=4,
            skills=("nested-loops", "ordering", "tie-breaking", "packed-output"),
        ),
        Item(
            "q50",
            "nearest_subset_total",
            "optimization",
            "read",
            """
            if (!n) return 0;
            unsigned target = p[0] & 31u;
            uint32_t sums = 1u;
            for (size_t i = 1; i < n; i++) {
                unsigned v = p[i] & 31u;
                sums |= sums << v;
            }
            unsigned best = 0, distance = target;
            for (unsigned s = 1; s < 32; s++) {
                unsigned d = s < target ? target-s : s-target;
                if (((sums >> s) & 1u) && d <= distance) { best = s; distance = d; }
            }
            return (int32_t)(best + 32u * distance);
            """,
            read_cases([], [13], [3, 2, 4], [7, 3, 4], [31, 31], [0, 0], [30, 29, 3], range(64)),
            stage=4,
            skills=("bit-fields", "recurrence", "tie-breaking", "packed-output"),
        ),
        Item(
            "q51",
            "edit_distance_split",
            "sequences",
            "read",
            """
            if (!n) return 0;
            if (n > 64) return -1;
            size_t cut = p[0] % n, tail = n - 1 - cut;
            unsigned row[64];
            for (size_t j = 0; j <= tail; j++) row[j] = (unsigned)j;
            for (size_t i = 1; i <= cut; i++) {
                unsigned diag = row[0];
                row[0] = (unsigned)i;
                for (size_t j = 1; j <= tail; j++) {
                    unsigned old = row[j];
                    unsigned replace = diag + (p[i] != p[cut+j]);
                    unsigned add = row[j-1] + 1u, del = old + 1u;
                    unsigned best = add < del ? add : del;
                    row[j] = replace < best ? replace : best;
                    diag = old;
                }
            }
            return (int32_t)row[tail];
            """,
            read_cases(
                [],
                [0],
                [0, 1, 2],
                [3, 1, 2, 3],
                [2, 1, 2, 1, 2],
                [2, 1, 2, 2, 1],
                [3, 1, 2, 3, 2, 3],
                [1] + [5] * 63,
                [63] + [7] * 63,
            ),
            bytes(range(5)),
            stage=4,
            skills=("recurrence", "nested-loops", "indirect-indexing"),
        ),
        Item(
            "q52",
            "mark_nonadjacent_optimum",
            "optimization",
            "write",
            """
            if (n > 64) return -1;
            unsigned best[65], take[64];
            best[0] = 0;
            unsigned fee = x & 15u;
            for (size_t i = 0; i < n; i++) {
                unsigned val = p[i] & 127u;
                unsigned candidate = (i ? best[i-1] : 0) + (val > fee ? val-fee : 0);
                take[i] = candidate > best[i];
                best[i+1] = take[i] ? candidate : best[i];
                p[i] &= 127u;
            }
            size_t k = n;
            while (k) {
                --k;
                if (take[k]) {
                    p[k] |= 128u;
                    if (k) --k;
                }
            }
            return (int32_t)best[n];
            """,
            write_cases(
                (0, []),
                (0, [5, 5]),
                (0, [6, 11, 6]),
                (2, [6, 11, 6]),
                (0, [128, 255, 129]),
                (15, [5, 6, 7]),
                (15, [255] * 64),
            ),
            stage=4,
            skills=("recurrence", "tie-breaking", "buffer-writes", "bit-fields"),
        ),
    ]
