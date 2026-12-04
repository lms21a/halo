"""Ordering problems and their first-case witnesses for supervised recovery."""

from corpus import Item, read_cases, scalar_cases, write_cases


def items():
    rows = []

    def add(number, stage, name, kind, skills, body, cases, result, output=None):
        item = Item(f"s{number:03}", name, "ordering", kind, body, cases, stage=stage, skills=tuple(skills.split()))
        rows.append((item, result, cases[0][2] if output is None else bytes(output)))

    add(
        35,
        2,
        "place_after_equal_weights",
        "read",
        "ordering early-exit bounds",
        """
        if (!n) return -1;
        unsigned pos = 0;
        while (pos+1 < n && p[pos+1] >= p[0]) ++pos;
        return pos;
    """,
        read_cases([8, 12, 8, 8, 3], [], [0], [255, 0, 255]),
        3,
    )

    add(
        36,
        3,
        "compare_packed_ranges",
        "scalar",
        "bit-fields ordering packed-output",
        """
        unsigned a = x & 255u, b = (x >> 8) & 255u;
        unsigned c = y & 255u, d = (y >> 8) & 255u;
        if (a > b) { unsigned t = a; a = b; b = t; }
        if (c > d) { unsigned t = c; c = d; d = t; }
        unsigned flags = (a <= c && d <= b) + 2*(c <= a && b <= d);
        if (b < c || d < a) return flags << 16;
        unsigned lo = a > c ? a : c, hi = b < d ? b : d;
        return (flags << 16) | (hi-lo+1);
    """,
        scalar_cases((0x020A, 0x0905), (0, 0), (0, 0xFFFF), (0x0200, 0x0402)),
        (1 << 16) | 5,
    )

    add(
        37,
        3,
        "next_dial_offer",
        "read",
        "ordering tie-breaking packed-output",
        """
        if (n < 2) return -1;
        unsigned best = 257, index = 0;
        for (unsigned i = 1; i < n; ++i) {
            unsigned gap = (p[i] - (unsigned)p[0]) & 255;
            if (!gap) gap = 256;
            if (gap <= best) { best = gap; index = i; }
        }
        return (index << 9) | best;
    """,
        read_cases([250, 250, 4, 249, 4], [], [2], [7, 7]),
        (4 << 9) | 10,
    )

    add(
        38,
        3,
        "shuttle_sweep_right",
        "write",
        "ordering loop-state buffer-writes",
        """
        unsigned count = 0;
        for (size_t i = 1; i < n; ++i) {
            unsigned a = p[i-1], b = p[i];
            if ((a ^ (x & 255u)) > (b ^ (x & 255u))) {
                p[i-1] = b; p[i] = a; ++count;
            }
        }
        return count;
    """,
        write_cases((8, [9, 4, 11, 8, 3]), (0, []), (255, [3, 3]), (0, [1])),
        3,
        [9, 11, 8, 3, 4],
    )

    add(
        39,
        3,
        "compare_ragged_columns",
        "read",
        "ordering bounds early-exit",
        """
        for (unsigned i = 0; i < n; i += 2) {
            unsigned left = p[i], right = i+1 < n ? p[i+1] : 0;
            if (left != right) return left > right ? (int)(i/2+1) : -(int)(i/2+1);
        }
        return 0;
    """,
        read_cases([3, 3, 8, 8, 1], [], [0], [1, 2]),
        3,
    )

    add(
        40,
        3,
        "count_clockwise_triples",
        "read",
        "ordering loop-state bounds",
        """
        unsigned count = 0;
        for (size_t i = 2; i < n; ++i) {
            unsigned a = p[i-2], b = p[i-1], c = p[i];
            if ((a < b && b < c) || (b < c && c < a) || (c < a && a < b)) ++count;
        }
        return count;
    """,
        read_cases([7, 2, 5, 8, 8], [], [1, 2], [3, 2, 1]),
        2,
    )

    add(
        41,
        4,
        "unwind_seat_reversals",
        "read",
        "ordering bit-fields loop-state packed-output",
        """
        if (!n) return -1;
        unsigned pos = p[0] & 15, moves = 0;
        for (size_t i = n; i > 1; --i) {
            unsigned left = p[i-1] >> 4, right = p[i-1] & 15;
            if (pos < left || pos > right) continue;
            unsigned from = left + right - pos;
            if (from != pos) ++moves;
            pos = from;
        }
        return (moves << 4) | pos;
    """,
        read_cases([3, 0x25, 0x06, 0x14], [], [255], [4, 0x17], [0, 0x51]),
        (3 << 4) | 3,
    )

    add(
        42,
        4,
        "ballot_discord",
        "read",
        "nested-loops ordering bit-fields",
        """
        unsigned conflicts = 0, unilateral = 0;
        for (size_t i = 0; i < n; ++i)
            for (size_t j = i+1; j < n; ++j) {
                int a = (p[i] >> 4) - (p[j] >> 4);
                int b = (p[i] & 15) - (p[j] & 15);
                if (a*b < 0) ++conflicts;
                if ((a == 0) != (b == 0)) ++unilateral;
            }
        return (conflicts << 12) | unilateral;
    """,
        read_cases([0x13, 0x22, 0x21, 0x33], [], [255], [0, 0]),
        (2 << 12) | 2,
    )

    add(
        43,
        4,
        "partition_by_badge_class",
        "write",
        "ordering buffer-writes loop-state packed-output",
        """
        unsigned a = 0, i = 0, b = (unsigned)n;
        unsigned lo = x & 15u, hi = (x >> 4) & 15u;
        while (i < b) {
            unsigned v = p[i] & 15;
            if (v < lo) { uint8_t t = p[a]; p[a++] = p[i]; p[i++] = t; }
            else if (v > hi) { uint8_t t = p[--b]; p[b] = p[i]; p[i] = t; }
            else ++i;
        }
        return (a << 8) | b;
    """,
        write_cases((0x63, [8, 5, 1, 7, 2]), (0, []), (0xFF, [15, 1]), (0x04, [5, 3])),
        (2 << 8) | 3,
        [2, 1, 5, 7, 8],
    )

    add(
        44,
        4,
        "ordinal_bell_strike",
        "scalar",
        "ordering loop-state tie-breaking packed-output",
        """
        unsigned step_a = 1+(x & 15u), step_b = 1+((x>>4) & 15u);
        unsigned a = (x>>8) & 7u, b = (y>>8) & 7u;
        unsigned ordinal = y & 255u, time = 0, mask = 0;
        for (unsigned k = 0; k <= ordinal; ++k) {
            time = a < b ? a : b;
            mask = (a == time) + 2u*(b == time);
            if (mask & 1u) a += step_a;
            if (mask & 2u) b += step_b;
        }
        return (time << 2) | mask;
    """,
        scalar_cases((0x42, 0x103), (0, 0), (0x707, 0), (255, 255)),
        (6 << 2) | 3,
    )

    add(
        45,
        4,
        "longest_clockwise_stair",
        "read",
        "loop-state ordering tie-breaking packed-output",
        """
        unsigned len = (unsigned)n;
        if (!len) return -1;
        unsigned run = 1, best = 1, start = 0;
        for (unsigned k = 1; k < 2*len; ++k) {
            unsigned cur = p[k%len], last = p[(k-1)%len];
            if (cur >= last && cur-last <= 2) { if (run < len) ++run; }
            else run = 1;
            unsigned s = k+1-run;
            if (s < len && run > best) { best = run; start = s; }
        }
        return (start << 8) | best;
    """,
        read_cases([5, 6, 20, 2, 4], [], [3], [0, 0, 0]),
        (3 << 8) | 4,
    )

    add(
        46,
        4,
        "two_axis_envelope_depth",
        "read",
        "recurrence indirect-indexing ordering nested-loops",
        """
        unsigned len = n < 64 ? (unsigned)n : 64, depth[64], best = 0;
        for (unsigned w = 0; w < 16; ++w)
            for (unsigned i = 0; i < len; ++i) {
                if ((p[i] >> 4) != w) continue;
                unsigned d = 1;
                for (unsigned j = 0; j < len; ++j)
                    if ((p[j] >> 4) < w && (p[j] & 15) < (p[i] & 15) && depth[j]+1 > d)
                        d = depth[j]+1;
                depth[i] = d;
                if (d > best) best = d;
            }
        return best;
    """,
        read_cases([0x34, 0x12, 0x23, 0x22], [], [0], [0x12, 0x13]),
        3,
    )

    add(
        47,
        4,
        "count_stable_overtakes",
        "read",
        "ordering nested-loops tie-breaking indirect-indexing",
        """
        unsigned len = n < 64 ? (unsigned)n : 64, total = 0;
        for (unsigned i = 0; i < len; ++i) {
            unsigned after = 0;
            for (unsigned j = 0; j < len; ++j)
                if (p[j] < p[i] || (p[j] == p[i] && j < i)) ++after;
            if (after < i) total += i-after;
        }
        return total;
    """,
        read_cases([4, 1, 4, 3], [], [255], [3, 2, 1]),
        3,
    )

    add(
        48,
        4,
        "ribbon_permutation_rank",
        "scalar",
        "nested-loops ordering bit-fields error-contract",
        """
        unsigned rank = 0, len = 1 + (y & 7u);
        for (unsigned i = 0; i < len; ++i) {
            unsigned a = (x >> (4*i)) & 15, below = 0;
            for (unsigned j = i+1; j < len; ++j) {
                unsigned b = (x >> (4*j)) & 15;
                if (a == b) return -1;
                below += b < a;
            }
            rank = rank * (len-i) + below;
        }
        return rank;
    """,
        scalar_cases((0x1324, 3), (0, 0), (0x22, 1), (0x01234567, 7)),
        21,
    )

    add(
        49,
        4,
        "impose_folded_signatures",
        "write",
        "ordering indirect-indexing bounds buffer-writes",
        """
        unsigned cap = 4u*((x & 3u)+1), matches = 0;
        for (unsigned off = 0; off+4 <= n;) {
            unsigned len = (unsigned)n-off;
            if (len > cap) len = cap;
            len -= len % 4;
            uint8_t sheet[16];
            for (unsigned i = 0; i < len; i += 4) {
                unsigned lo = i/2, hi = len-1-lo;
                sheet[i] = p[off+hi]; sheet[i+1] = p[off+lo];
                sheet[i+2] = p[off+lo+1]; sheet[i+3] = p[off+hi-1];
                matches += (sheet[i] == sheet[i+1]) + (sheet[i+2] == sheet[i+3]);
            }
            for (unsigned i = 0; i < len; ++i) p[off+i] = sheet[i];
            off += len;
        }
        return matches;
    """,
        write_cases((1, [5, 6, 7, 8, 8, 20, 6, 5, 14, 30]), (3, []), (0, [1, 2, 3]), (0, [1, 2, 3, 4, 5, 6, 7, 8])),
        3,
        [5, 5, 6, 6, 20, 7, 8, 8, 14, 30],
    )

    add(
        50,
        5,
        "knockout_ancestry",
        "write",
        "ordering indirect-indexing recurrence buffer-writes",
        """
        unsigned len = n < 64 ? (unsigned)n : 64, parent[64], live[64], power[64];
        if (!len) return -1;
        for (unsigned i = 0; i < len; ++i) {
            live[i] = i; parent[i] = i; power[i] = p[i];
        }
        for (unsigned count = len; count > 1;) {
            unsigned next = 0;
            for (unsigned i = 0; i < count; i += 2) {
                unsigned a = live[i];
                if (i+1 < count) {
                    unsigned b = live[i+1];
                    if (power[b] > power[a]) { unsigned t = a; a = b; b = t; }
                    parent[b] = a;
                    unsigned fatigue = (power[b] >> 1) + (x & 7u);
                    power[a] = power[a] > fatigue ? power[a]-fatigue : 0;
                }
                live[next++] = a;
            }
            count = next;
        }
        for (unsigned i = 0; i < len; ++i) {
            unsigned depth = 0;
            for (unsigned j = i; parent[j] != j; j = parent[j]) ++depth;
            p[i] = depth;
        }
        return (live[0] << 8) | power[live[0]];
    """,
        write_cases((0, [8, 6, 9, 3, 7]), (0, []), (7, [0]), (3, [8, 8, 8])),
        (4 << 8) | 4,
        [2, 3, 1, 2, 0],
    )

    add(
        51,
        5,
        "preemptive_press_queue",
        "write",
        "ordering tie-breaking loop-state buffer-writes",
        """
        unsigned len = n < 64 ? (unsigned)n : 64, left[64], finish[64];
        for (unsigned i = 0; i < len; ++i) left[i] = 1+(p[i] & 15);
        unsigned now = 0, done = 0, prior = len, switches = 0;
        while (done < len) {
            unsigned pick = len;
            for (unsigned i = 0; i < len; ++i) {
                if (!left[i] || (p[i] >> 4) > now) continue;
                if (pick == len || left[i] < left[pick] || (left[i] == left[pick] && (x & 1u)))
                    pick = i;
            }
            ++now;
            if (pick == len) continue;
            if (prior < len && left[prior] && prior != pick) ++switches;
            prior = pick;
            if (!--left[pick]) finish[done++] = pick;
        }
        for (unsigned i = 0; i < len; ++i) p[i] = finish[i];
        return (switches << 16) | now;
    """,
        write_cases((0, [0x06, 0x21, 0x30, 0x40]), (1, []), (1, [0xFF]), (1, [0, 0])),
        (1 << 16) | 11,
        [1, 2, 3, 0],
    )

    add(
        52,
        5,
        "snake_draft_crates",
        "write",
        "ordering tie-breaking indirect-indexing buffer-writes",
        """
        unsigned len = n < 64 ? (unsigned)n : 64, rank[64], bins[4] = {0, 0, 0, 0};
        for (unsigned i = 0; i < len; ++i) {
            unsigned j = i;
            while (j && p[rank[j-1]] < p[i]) { rank[j] = rank[j-1]; --j; }
            rank[j] = i;
        }
        unsigned teams = 1 + (x & 3u);
        for (unsigned r = 0; r < len; ++r) {
            unsigned t = r % teams;
            if ((r / teams) & 1) t = teams-1-t;
            bins[t] += p[rank[r]];
            p[rank[r]] = t;
        }
        unsigned lo = bins[0], hi = lo;
        for (unsigned t = 1; t < teams; ++t) {
            if (bins[t] < lo) lo = bins[t];
            if (bins[t] > hi) hi = bins[t];
        }
        return hi-lo;
    """,
        write_cases((2, [2, 9, 3, 6, 7, 4]), (3, []), (0, [255, 255]), (3, [4])),
        1,
        [0, 0, 1, 2, 1, 2],
    )

    add(
        53,
        5,
        "pooled_finish_purses",
        "write",
        "ordering tie-breaking rounding buffer-writes",
        """
        unsigned len = n < 64 ? (unsigned)n : 64, prizes[64], gross = 0;
        unsigned top = x & 255u;
        for (unsigned i = 0; i < len; ++i) {
            unsigned ahead = 0, tied = 0, first = 0;
            for (unsigned j = 0; j < len; ++j) {
                ahead += p[j] < p[i];
                if (p[j] == p[i]) { ++tied; first += j < i; }
            }
            unsigned pool = 0;
            for (unsigned k = 0; k < tied && ahead+k < top; ++k) pool += top-ahead-k;
            prizes[i] = pool/tied + (first < pool%tied);
            gross += prizes[i]*p[i];
        }
        for (unsigned i = 0; i < len; ++i) p[i] = prizes[i];
        return gross;
    """,
        write_cases((4, [8, 3, 8, 1, 8]), (0, []), (1, [2, 2]), (255, [255])),
        37,
        [1, 3, 1, 4, 1],
    )

    add(
        54,
        5,
        "sort_ring_contexts",
        "write",
        "nested-loops indirect-indexing ordering buffer-writes",
        """
        unsigned len = n < 64 ? (unsigned)n : 64, order[64], primary = 0;
        uint8_t tail[64];
        for (unsigned i = 0; i < len; ++i) {
            unsigned j = i;
            while (j) {
                unsigned prev = order[j-1], k = 0;
                while (k < len && p[(prev+k)%len] == p[(i+k)%len]) ++k;
                if (k == len || (p[(prev+k)%len] ^ (x&255u)) < (p[(i+k)%len] ^ (x&255u))) break;
                order[j] = prev; --j;
            }
            order[j] = i;
        }
        for (unsigned j = 0; j < len; ++j) {
            if (order[j] == 0) primary = j;
            tail[j] = p[(order[j]+len-1)%len];
        }
        for (unsigned j = 0; j < len; ++j) p[j] = tail[j];
        return primary;
    """,
        write_cases((0, [2, 1, 2, 3]), (0, []), (255, [2, 2]), (0, [8])),
        1,
        [2, 3, 1, 2],
    )

    return rows
