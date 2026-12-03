"""Numeric development functions covering rounding, sequence matching and in-place filters."""

from corpus import Item, read_cases, scalar_cases, write_cases


def items():
    return [
        Item(
            "h01",
            "interpolate_ties_to_even",
            "numeric",
            "scalar",
            """
            int a = (int)(x & 1023) - 512;
            int b = (int)((x >> 10) & 1023) - 512;
            int den = 1 + (int)((y >> 8) & 127);
            int pos = (int)(y & 255);
            if (pos > den) pos = den;
            int num = (den - pos) * a + pos * b;
            int mag = num < 0 ? -num : num;
            int q = mag / den, r = mag % den;
            if (2 * r > den || (2 * r == den && (q & 1))) q++;
            int value = num < 0 ? -q : q;
            int trim = (int)((x >> 20) & 31) - 16;
            value += trim;
            if (value < -512) return -512;
            return value > 511 ? 511 : value;
        """,
            scalar_cases(
                *[
                    (a | (b << 10) | (trim << 20), (den - 1) << 8 | pos)
                    for a, b, trim, den, pos in (
                        (512, 513, 16, 2, 1),
                        (513, 514, 16, 2, 1),
                        (510, 511, 16, 2, 1),
                        (511, 512, 16, 2, 1),
                        (0, 1023, 0, 128, 0),
                        (0, 1023, 31, 128, 255),
                        (47, 87, 7, 3, 1),
                        (811, 19, 31, 18, 17),
                    )
                ]
            ),
            stage=3,
            skills=("rounding", "signedness", "saturation", "tie-breaking"),
        ),
        Item(
            "h02",
            "align_nibble_rings",
            "numeric",
            "scalar",
            """
            unsigned best = 1000, phase = 0, ties = 0;
            for (unsigned k = 0; k < 8; k++) {
                unsigned score = 0;
                for (unsigned i = 0; i < 8; i++) {
                    int a = (int)((x >> (4 * i)) & 15);
                    int b = (int)((y >> (4 * ((i + k) & 7))) & 15);
                    int d = a - b;
                    if (d < 0) d = -d;
                    if (d > 8) d = 16 - d;
                    score += (unsigned)(d * d);
                }
                if (score < best) { best = score; phase = k; ties = 1; }
                else if (score == best) ties++;
            }
            return (int32_t)((best << 8) | (ties << 4) | phase);
        """,
            scalar_cases(
                (0, 0),
                (0, 0xFFFFFFFF),
                (0, 0x88888888),
                (0x12345678, 0x23456781),
                (0xF0F0F0F0, 0x0F0F0F0F),
                (0x88888887, 0x88888889),
                (1, 1 << 28),
            ),
            stage=3,
            skills=("bit-fields", "nested-loops", "tie-breaking", "packed-output"),
        ),
        Item(
            "h03",
            "slew_limited_average",
            "numeric",
            "write",
            """
            int level = (int)(x & 255);
            int residual = 0;
            int limit = 1 + (int)((x >> 8) & 15);
            int clipped = 0;
            for (size_t i = 0; i < n; i++) {
                int error = (int)p[i] - level + residual;
                int step = error / 4;
                residual = error - 4 * step;
                if (step > limit) { step = limit; residual = 0; clipped++; }
                else if (step < -limit) { step = -limit; residual = 0; clipped++; }
                level += step;
                if (level < 0) level = 0;
                if (level > 255) level = 255;
                p[i] = (uint8_t)level;
            }
            return 256 * clipped + level;
        """,
            write_cases(
                (0, b""),
                (3, bytes([0] * 8)),
                (248, bytes([255] * 10)),
                (0x0108, bytes([0, 15, 17, 18, 22, 21])),
                (0xFFFF, bytes([0, 255, 0, 255, 0])),
                (127, bytes([128] * 12 + [125] * 12)),
                (50, bytes([54, 58, 59, 55, 50, 46, 40])),
            ),
            stage=3,
            skills=("recurrence", "signedness", "saturation", "buffer-writes"),
        ),
        Item(
            "h04",
            "best_rising_segment",
            "numeric",
            "read",
            """
            int best = 0, best_start = 0, best_len = 0;
            for (size_t start = 0; start < n; start++) {
                int score = 0, drops = 0;
                for (size_t end = start + 1; end < n; end++) {
                    int d = (int)p[end] - (int)p[end - 1];
                    if (d < 0 && ++drops > 1) break;
                    score += d < 0 ? 2 * d : (d > 20 ? 20 : d);
                    int len = (int)(end - start + 1);
                    if (score > best || (score == best && score > 0 && len < best_len)) {
                        best = score; best_start = (int)start; best_len = len;
                    }
                }
            }
            return (best << 14) | (best_start << 7) | best_len;
        """,
            read_cases(
                b"",
                b"a",
                bytes([0, 21, 42]),
                bytes([2, 12, 12, 22, 12, 32]),
                bytes([50, 40, 30, 50, 51, 50, 72, 72]),
                bytes([8, 28, 2, 22]),
                bytes(range(64)),
                bytes([0, 1, 2, 0, 20, 22, 23]),
                bytes([10, 10, 11, 11]),
            ),
            stage=4,
            skills=("nested-loops", "tie-breaking", "packed-output"),
        ),
        Item(
            "h05",
            "local_peak_prominence",
            "numeric",
            "read",
            """
            int strength = 0, best = -1;
            for (size_t i = 1; i + 1 < n; ) {
                size_t last = i;
                while (last + 1 < n && p[last+1] == p[i]) last++;
                if (last + 1 < n && p[i] > p[i-1] && p[i] > p[last+1]) {
                    int left = p[i-1], right = p[last+1];
                    for (size_t d = 2; d <= 3 && d <= i; d++) {
                        if (p[i-d] > p[i]) break;
                        if (p[i-d] < left) left = p[i-d];
                    }
                    for (size_t d = 2; d <= 3 && last+d < n; d++) {
                        if (p[last+d] > p[i]) break;
                        if (p[last+d] < right) right = p[last+d];
                    }
                    int v = p[i] - (left > right ? left : right);
                    if (v > strength) { strength = v; best = (int)((i + last) / 2); }
                }
                i = last + 1;
            }
            return best < 0 ? -1 : (strength << 8) | best;
        """,
            read_cases(
                b"",
                b"aaa",
                bytes([2, 7, 2]),
                bytes([0, 5, 5, 0]),
                bytes([0, 5, 5, 5, 0]),
                bytes([0, 5, 1, 7, 2, 0]),
                bytes([0, 5, 1, 6, 4, 2, 8, 0]),
                bytes([0, 9, 6, 7, 5, 4, 6, 8, 0]),
                bytes([0, 4, 0, 4, 0]),
                bytes([0, 10, 10, 10]),
            ),
            stage=4,
            skills=("nested-loops", "tie-breaking", "bounds"),
        ),
        Item(
            "h06",
            "packed_spectral_centroid",
            "numeric",
            "read",
            """
            unsigned mass = 0, moment = 0, bit = 0, index = 0;
            while (bit + 5 <= n * 8) {
                unsigned byte = bit >> 3, offset = bit & 7;
                unsigned window = p[byte];
                if (offset > 3) window |= (unsigned)p[byte+1] << 8;
                int sample = (int)((window >> offset) & 31);
                if (sample >= 16) sample -= 32;
                unsigned power = (unsigned)(sample * sample);
                if (power > 4) {
                    mass += power - 4;
                    moment += (power - 4) * index;
                }
                bit += 5; index++;
            }
            if (!mass) return -1;
            unsigned scaled = 16 * moment;
            return (int32_t)((scaled + (mass - 1) / 2) / mass);
        """,
            read_cases(
                b"",
                b"\0",
                bytes([31]),
                bytes([16]),
                bytes([0x20, 0x02]),
                bytes([1, 200, 33]),
                bytes([255] * 8),
                bytes([0x1F, 0x82, 0x1F, 0, 0]),
                bytes(range(64)),
                bytes([0, 0, 0, 0, 128]),
            ),
            stage=3,
            skills=("bit-fields", "signedness", "rounding"),
        ),
        Item(
            "h07",
            "row_quantization_carry",
            "numeric",
            "write",
            """
            size_t width = 1 + ((x >> 8) & 7);
            int quantum = 2 + (int)(x & 15);
            int carry = 0, sum = 0, backward = 0;
            for (size_t row = 0; row < n; row += width) {
                size_t count = n - row;
                if (count > width) count = width;
                for (size_t j = 0; j < count; j++) {
                    size_t pos = row + (backward ? count - 1 - j : j);
                    int value = (int)p[pos] + carry;
                    int rounded = value < 0 ? 0 : ((value + quantum / 2) / quantum) * quantum;
                    if (rounded > 255) rounded = 255;
                    carry = value - rounded;
                    p[pos] = (uint8_t)rounded;
                    sum += rounded;
                }
                backward = !backward;
                carry /= 2;
            }
            return sum * 32 + carry;
        """,
            write_cases(
                (0, b""),
                (0, bytes(range(12))),
                (0x302, bytes([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])),
                (0x705, bytes([255, 254, 252, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])),
                (0x101, bytes([0, 2, 1, 2, 1, 2, 255])),
                (0xFFFF, bytes(range(64))),
            ),
            stage=4,
            skills=("recurrence", "rounding", "buffer-writes", "nested-loops"),
        ),
        Item(
            "h08",
            "two_channel_switch_penalty",
            "numeric",
            "read",
            """
            int a = 0, b = 0;
            size_t i = 0;
            for (; i + 2 < n; i += 3) {
                int toll = 1 + (int)(p[i+2] & 31);
                int next_a = (a <= b + toll ? a : b + toll) + (int)p[i];
                int next_b = (b <= a + toll ? b : a + toll) + (int)p[i+1];
                if (p[i+2] & 128) { int tmp = next_a; next_a = next_b; next_b = tmp; }
                a = next_a; b = next_b;
            }
            if (i != n) return -1 - (int)(n-i);
            return 2 * (a < b ? a : b) + (b < a);
        """,
            read_cases(
                b"",
                b"x",
                b"xy",
                bytes([8, 1, 0]),
                bytes([8, 1, 128]),
                bytes([0, 10, 0, 10, 0, 0]),
                bytes([0, 10, 0, 10, 0, 9]),
                bytes([1, 1, 128, 4, 5, 1]),
                bytes([4, 7, 16, 4, 1, 128, 16, 0, 0]),
                bytes([250, 0, 0, 0, 254, 1] * 10),
            ),
            stage=4,
            skills=("recurrence", "packed-output", "error-contract"),
        ),
    ]
