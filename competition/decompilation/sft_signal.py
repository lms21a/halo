"""Integer sample transforms and event measurements for compiler recovery."""

from corpus import Item, read_cases, scalar_cases, write_cases


def items():
    rows = []

    def add(number, name, kind, stage, skills, body, cases, value, output=None):
        item = Item(f"s{number:03}", name, "signal", kind, body, cases, stage=stage, skills=skills)
        rows.append((item, value, cases[0][2] if output is None else bytes(output)))

    add(
        111,
        "blend_quarter_wave",
        "scalar",
        1,
        ("rounding", "bit-fields"),
        """
        unsigned a = x&255u, b = y&255u;
        return (int)((3*a+b+2)>>2);
    """,
        scalar_cases((9, 3), (0, 2), (0xFFFFFF00, 1), (255, 255)),
        8,
    )

    add(
        112,
        "packed_pulse_duty",
        "read",
        2,
        ("bit-fields", "rounding", "loop-state"),
        """
        unsigned high = 0, total = 0;
        for (size_t i = 0; i < n; ++i) {
            high += p[i]>>4;
            total += (p[i]>>4)+(p[i]&15u);
        }
        return total ? (int)((1000*high+total/2)/total) : -1;
    """,
        read_cases([0x40, 0x23], [], [0], [0xFF], [1]),
        667,
    )

    add(
        113,
        "alternate_channel_balance",
        "read",
        2,
        ("signedness", "bounds", "loop-state"),
        """
        int balance = 0;
        for (size_t i = 0; i+1 < n; i += 2)
            balance += (int)p[i]-(int)p[i+1];
        return balance;
    """,
        read_cases([10, 4, 2, 9, 255], [], [0, 255], [7]),
        -1,
    )

    add(
        114,
        "quadrature_swept_area",
        "read",
        3,
        ("signedness", "loop-state", "bounds"),
        """
        int area = 0;
        for (size_t i = 2; i+1 < n; i += 2) {
            int u = (int)p[i-2]-128, v = (int)p[i-1]-128;
            int r = (int)p[i]-128, s = (int)p[i+1]-128;
            area += u*s-v*r;
        }
        return area;
    """,
        read_cases([128, 128, 130, 128, 130, 131, 128, 131], [], [255, 0, 4], [128, 131, 130, 131]),
        12,
    )

    add(
        115,
        "threshold_pulse_ticks",
        "read",
        3,
        ("state-machine", "bounds", "loop-state"),
        """
        if (n < 2 || p[0] >= p[1]) return -1;
        unsigned high = 0, ticks = 0;
        for (size_t i = 2; i < n; ++i) {
            if (p[i] >= p[1]) high = 1;
            if (p[i] <= p[0]) high = 0;
            ticks += high;
        }
        return ticks;
    """,
        read_cases([2, 7, 5, 7, 4, 2, 8], [], [7, 7, 7], [2, 7]),
        3,
    )

    add(
        116,
        "average_decimate_pairs",
        "write",
        3,
        ("rounding", "bounds", "buffer-writes"),
        """
        size_t out = 0;
        for (size_t i = 0; i < n; i += 2) {
            if (i+1 < n) p[out++] = (p[i]+p[i+1]+(x&1u))/2;
            else p[out++] = p[i];
        }
        return (int)out;
    """,
        write_cases((1, [1, 4, 9, 2, 6]), (0, [1, 4]), (0, [])),
        3,
        [3, 6, 6, 2, 6],
    )

    add(
        117,
        "accumulating_sample_hold",
        "write",
        3,
        ("recurrence", "buffer-writes", "bit-fields"),
        """
        unsigned phase = 0, rate = x&255u, sample = (x>>8)&255u, taken = 0;
        for (size_t i = 0; i < n; ++i) {
            phase += rate;
            if (phase >= 256) { phase -= 256; sample = p[i]; ++taken; }
            p[i] = sample;
        }
        return taken;
    """,
        write_cases((0x0580, [1, 2, 3, 4, 9]), (0, [3, 7]), (255, [])),
        2,
        [5, 2, 2, 4, 4],
    )

    add(
        118,
        "differential_plane_cost",
        "read",
        4,
        ("bit-fields", "nested-loops", "loop-state", "bounds"),
        """
        unsigned bits = 0;
        for (size_t at = 0; at < n; at += 8) {
            size_t size = n-at < 8 ? n-at : 8;
            unsigned planes = 0;
            for (size_t j = 1; j < size; ++j)
                planes |= p[at+j]^p[at+j-1];
            bits += 16;
            while (planes) {
                planes &= planes-1;
                bits += size-1;
            }
        }
        return bits;
    """,
        read_cases([1, 3, 7, 5, 1, 3, 7, 5, 255], [], [1, 2], [3] * 8),
        46,
    )

    add(
        119,
        "peak_hold_release",
        "write",
        4,
        ("state-machine", "recurrence", "saturation", "buffer-writes"),
        """
        unsigned level = 0, hold = 0, falling = 0;
        unsigned length = x & 15u, decay = 1+((x>>4)&15u);
        for (size_t i = 0; i < n; ++i) {
            if (p[i] >= level) { level = p[i]; hold = length; }
            else if (hold) --hold;
            else {
                level = level > decay ? level-decay : 0;
                if (level < p[i]) level = p[i];
                ++falling;
            }
            p[i] = level;
        }
        return falling;
    """,
        write_cases((0x11, [8, 0, 0, 7, 0, 0]), (0, [0, 0]), (0, [])),
        2,
        [8, 8, 6, 7, 7, 5],
    )

    add(
        120,
        "rebuild_lifting_samples",
        "write",
        4,
        ("rounding", "signedness", "saturation", "buffer-writes"),
        """
        size_t pairs = n/2;
        unsigned clips = 0;
        for (size_t j = 0; j < pairs; ++j) {
            int right = (int)p[2*j+1]-128;
            int left = j ? (int)p[2*j-1]-128 : right;
            int value = (int)p[2*j] - (left+right+2)/4;
            if (value < 0 || value > 255) ++clips;
            p[2*j] = value < 0 ? 0 : value > 255 ? 255 : value;
        }
        for (size_t j = 0; j < pairs; ++j) {
            unsigned left = p[2*j];
            unsigned right = j+1 == pairs ? left : p[2*j+2];
            int value = (int)((left+right)/2)+(int)p[2*j+1]-128+(int)(x&7u);
            if (value < 0 || value > 255) ++clips;
            p[2*j+1] = value < 0 ? 0 : value > 255 ? 255 : value;
        }
        return clips;
    """,
        write_cases((0, [10, 130, 20, 132, 99]), (7, [255, 255]), (0, []), (1, [0, 0, 0, 0])),
        0,
        [9, 15, 18, 22, 99],
    )

    add(
        121,
        "four_lane_coincidence",
        "read",
        4,
        ("state-machine", "nested-loops", "bit-fields", "early-exit"),
        """
        unsigned armed = 15, known = 0;
        size_t last[4] = {0};
        for (size_t i = 0; i < n; ++i) {
            unsigned fresh = 0;
            for (unsigned c = 0; c < 4; ++c) {
                unsigned bit = 1u<<c, amplitude = (p[i]>>(2*c))&3u;
                if (amplitude < 2) armed |= bit;
                if (amplitude == 3 && (armed & bit)) {
                    armed ^= bit; known |= bit; last[c] = i;
                }
                if ((known & bit) && i-last[c] <= 3) fresh |= bit;
            }
            if (fresh == 15) return (int)i;
        }
        return -1;
    """,
        read_cases([3, 12, 48, 192], [], [3, 0, 12, 48, 192], [255], [170, 170]),
        3,
    )

    add(
        122,
        "select_stable_loud_segment",
        "write",
        5,
        ("ordering", "recurrence", "tie-breaking", "buffer-writes"),
        """
        if (!n || n > 64) return -1;
        unsigned mean = 0;
        for (size_t i = 0; i < n; ++i) mean += p[i];
        mean = (mean+n/2)/n;
        size_t best = 0, length = 0, left = 0;
        unsigned variation = 0, best_variation = 0;
        for (size_t i = 0; i <= n; ++i) {
            if (i < n && p[i] >= mean) {
                if (i > left) {
                    int d = (int)p[i]-(int)p[i-1];
                    variation += (unsigned)(d < 0 ? -d : d);
                }
                continue;
            }
            size_t span = i-left;
            if (span > length || (span && span == length && variation < best_variation)) {
                best = left; length = span; best_variation = variation;
            }
            left = i+1; variation = 0;
        }
        for (size_t i = 0; i < n; ++i) {
            if (i < best || i >= best+length) p[i] = 0;
            else p[i] = (uint8_t)((unsigned)p[i]-mean+(x&255u));
        }
        return (int)(256*best+length);
    """,
        write_cases((2, [9, 8, 0, 7, 7]), (0, [1, 1]), (4, [9, 0, 9]), (1, [])),
        770,
        [0, 0, 0, 3, 3],
    )

    return rows
