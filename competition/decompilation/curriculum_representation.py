"""Representation, numerical and signal-processing questions for the curriculum."""

from corpus import Item, read_cases, scalar_cases, write_cases


def items() -> list[Item]:
    return [
        Item(
            "q01",
            "sign_magnitude_11",
            "representation",
            "scalar",
            """
            unsigned magnitude = x & 1023u;
            return (x & 1024u) ? -(int)magnitude : (int)magnitude;
            """,
            scalar_cases((0, 0), (1024, 0), (1023, 0), (2047, 0), (0xFFFFFC03, 99), (0x803, 0)),
            stage=1,
            skills=("bit-fields", "signedness"),
        ),
        Item(
            "q02",
            "expand_rgb565",
            "representation",
            "scalar",
            """
            unsigned r = (x >> 11) & 31u, g = (x >> 5) & 63u, b = x & 31u;
            r = (r << 3) | (r >> 2);
            g = (g << 2) | (g >> 4);
            b = (b << 3) | (b >> 2);
            return (int32_t)((r << 16) | (g << 8) | b);
            """,
            scalar_cases((0, 0), (0xFFFF, 0), (0xF800, 0), (0x07E0, 0), (0x001F, 0), (0x8410, 0), (0xFFFF001F, 1)),
            stage=1,
            skills=("bit-fields", "packed-output"),
        ),
        Item(
            "q03",
            "saturating_gauge_difference",
            "numeric",
            "scalar",
            """
            int a = (int)(x & 4095u), b = (int)(y & 4095u);
            if (a & 2048) a -= 4096;
            if (b & 2048) b -= 4096;
            int d = a - b;
            if (d < -2048) return -2048;
            return d > 2047 ? 2047 : d;
            """,
            scalar_cases((2047, 2048), (2048, 2047), (0, 1), (0xFFF, 0xFFF), (4097, 0x1002), (2048, 0)),
            stage=1,
            skills=("signedness", "saturation"),
        ),
        Item(
            "q04",
            "whole_spools_required",
            "numeric",
            "scalar",
            """
            unsigned length = x & 0x7fffffffu;
            unsigned capacity = y & 65535u;
            if (!capacity) return -1;
            return (int32_t)(length / capacity + (length % capacity != 0));
            """,
            scalar_cases((1, 0), (0, 7), (15, 5), (16, 5), (0xFFFFFFFF, 1), (0x80000001, 65537)),
            stage=1,
            skills=("rounding", "error-contract"),
        ),
        Item(
            "q05",
            "word_swapped_meter",
            "representation",
            "read",
            """
            if (n < 4) return -1;
            unsigned high = p[0] | ((unsigned)p[1] << 8);
            unsigned low = p[2] | ((unsigned)p[3] << 8);
            return (int32_t)(((high & 32767u) << 16) | low);
            """,
            read_cases(b"", [0x23, 1, 0x67], [0x23, 1, 0x67, 0x45], [0, 128, 0, 0], [255] * 5, [1, 2, 3, 4, 99]),
            stage=1,
            skills=("byte-order", "bit-fields", "bounds"),
        ),
        Item(
            "q06",
            "select_set_bit",
            "representation",
            "scalar",
            """
            unsigned rank = y & 31u;
            for (unsigned bit = 0; bit < 32; ++bit) {
                if (!((x >> bit) & 1u)) continue;
                if (!rank) return (int32_t)bit;
                --rank;
            }
            return -1;
            """,
            scalar_cases(
                (0, 0),
                (1, 1),
                (0x80000009, 0),
                (0x80000009, 1),
                (0x80000009, 2),
                (0x80000009, 3),
                (0xFFFFFFFF, 31),
                (4, 32),
            ),
            stage=2,
            skills=("bit-fields", "loop-state", "early-exit"),
        ),
        Item(
            "q07",
            "gray_to_binary_bytes",
            "representation",
            "write",
            """
            unsigned sum = 0;
            for (size_t i = 0; i < n; ++i) {
                unsigned v = p[i];
                v ^= v >> 4;
                v ^= v >> 2;
                v ^= v >> 1;
                p[i] = (uint8_t)v;
                sum += v;
            }
            return (int32_t)sum;
            """,
            write_cases((0, []), (99, [0]), (0, [0, 1, 3, 2]), (0, [0x80, 0xFF]), (1, range(64))),
            stage=2,
            skills=("bit-fields", "buffer-writes"),
        ),
        Item(
            "q08",
            "zero_crossings",
            "signal",
            "read",
            """
            int last = 0, crossings = 0, position = 0;
            for (size_t i = 0; i < n; ++i) {
                if (p[i] == 128) continue;
                int sign = p[i] < 128 ? -1 : 1;
                if (last && last != sign) { ++crossings; position = (int)i; }
                last = sign;
            }
            return crossings * 128 + position;
            """,
            read_cases([], [128] * 5, [129], [0, 128, 255, 128, 128, 0], [128, 127, 128, 127], [0, 255] * 32),
            stage=2,
            skills=("loop-state", "packed-output"),
        ),
        Item(
            "q09",
            "reduce_rational",
            "numeric",
            "scalar",
            """
            unsigned a = x & 32767u, b = y & 65535u;
            if (!b) return -1;
            unsigned u = a, v = b;
            while (v) { unsigned next = u % v; u = v; v = next; }
            return (int32_t)(((a / u) << 16) | (b / u));
            """,
            scalar_cases((0, 0), (0, 5), (6, 8), (15, 4), (65535, 65535), (0x8001, 65536)),
            stage=2,
            skills=("loop-state", "packed-output", "error-contract"),
        ),
        Item(
            "q10",
            "median_stencil",
            "signal",
            "write",
            """
            if (n < 3) return 0;
            unsigned before = p[0], edits = 0;
            for (size_t i = 1; i + 1 < n; ++i) {
                unsigned center = p[i], next = p[i+1];
                unsigned low = before < next ? before : next;
                unsigned high = before > next ? before : next;
                unsigned value = center < low ? low : (center > high ? high : center);
                before = center;
                edits += value != center;
                p[i] = (uint8_t)value;
            }
            return (int32_t)edits;
            """,
            write_cases(
                (0, []),
                (0, [1]),
                (0, [7, 1]),
                (10, [0, 9, 0, 9, 0]),
                (0, [9, 1, 1, 1, 9]),
                (0, range(64)),
                (1, [255, 0, 255]),
            ),
            stage=3,
            skills=("loop-state", "ordering", "buffer-writes"),
        ),
        Item(
            "q11",
            "add_packed_decimal",
            "representation",
            "scalar",
            """
            unsigned carry = 0, result = 0;
            for (unsigned shift = 0; shift < 16; shift += 4) {
                unsigned a = (x >> shift) & 15u, b = (y >> shift) & 15u;
                if (a > 9 || b > 9) return -(int32_t)(1 + shift / 4);
                unsigned digit = a + b + carry;
                carry = digit >= 10;
                result |= (digit - 10 * carry) << shift;
            }
            return (int32_t)(result | (carry << 16));
            """,
            scalar_cases(
                (0, 0),
                (0x99, 1),
                (0x9999, 1),
                (0x9999, 0x9999),
                (0x1234, 0x200A),
                (0x9234, 0xC000),
                (0xFF000008, 1),
                (0x99AF, 1),
            ),
            stage=3,
            skills=("bit-fields", "recurrence", "error-contract", "packed-output"),
        ),
        Item(
            "q12",
            "debounced_pulse_count",
            "signal",
            "read",
            """
            unsigned high = 0, streak = 0, pulses = 0, active_samples = 0;
            for (size_t i = 0; i < n; ++i) {
                unsigned passed = high ? p[i] <= 64 : p[i] >= 192;
                streak = passed ? streak + 1 : 0;
                if (streak == (high ? 2u : 3u)) {
                    high ^= 1u;
                    pulses += high;
                    streak = 0;
                }
                active_samples += high;
            }
            return (int32_t)(pulses * 128 + active_samples);
            """,
            read_cases(
                [],
                [192, 192],
                [192, 192, 192],
                [192, 192, 191, 192, 192],
                [192, 192, 192, 65, 64, 64, 192, 192, 192],
                [255, 255, 255, 0, 100, 0, 0],
            ),
            stage=3,
            skills=("state-machine", "bounds", "packed-output"),
        ),
        Item(
            "q13",
            "transpose_bit_tiles",
            "representation",
            "write",
            """
            int tiles = 0;
            for (size_t i = 0; i + 8 <= n; i += 8) {
                uint8_t column[8];
                for (unsigned b = 0; b < 8; ++b) {
                    unsigned value = 0;
                    for (unsigned row = 0; row < 8; ++row)
                        value |= ((p[i+row] >> b) & 1u) << row;
                    column[b] = (uint8_t)value;
                }
                for (unsigned b = 0; b < 8; ++b) p[i+b] = column[b];
                ++tiles;
            }
            return tiles;
            """,
            write_cases(
                (0, []),
                (0, [255] * 7),
                (0, [255] + [0] * 7 + [99]),
                (0, [128] * 8),
                (4, [1, 2, 4, 8, 16, 32, 64, 128]),
                (0, range(17)),
                (0, range(64)),
            ),
            stage=3,
            skills=("nested-loops", "bit-fields", "buffer-writes"),
        ),
        Item(
            "q14",
            "block_mantissas",
            "signal",
            "write",
            """
            unsigned limit = 1 + (x & 15u), peak = 0;
            for (size_t i = 0; i < n; ++i) {
                int v = (int)p[i] - 128;
                unsigned mag = (unsigned)(v < 0 ? -v : v);
                if (mag > peak) peak = mag;
            }
            unsigned scale = 1, exponent = 0;
            while ((peak + scale / 2) / scale > limit) { scale *= 2; ++exponent; }
            int residual = 0;
            for (size_t i = 0; i < n; ++i) {
                int v = (int)p[i] - 128;
                int mag = (v < 0 ? -v : v) + (int)(scale / 2);
                int q = mag / (int)scale;
                if (v < 0) q = -q;
                p[i] = (uint8_t)(128 + q);
                residual += v - q * (int)scale;
            }
            return (int32_t)exponent * 65536 + residual;
            """,
            write_cases(
                (0, []),
                (0, [128, 128]),
                (0, [127, 129]),
                (0, [126, 129, 130]),
                (15, [0, 127, 128, 255]),
                (7, [111, 112, 113, 143, 144, 145]),
                (3, range(64)),
            ),
            stage=4,
            skills=("signedness", "rounding", "loop-state", "buffer-writes"),
        ),
        Item(
            "q15",
            "unwrap_phase_span",
            "signal",
            "read",
            """
            if (!n) return -1;
            int level = p[0], low = level, high = level;
            for (size_t i = 1; i < n; ++i) {
                int delta = (int)p[i] - (int)p[i-1];
                if (delta >= 128) delta -= 256;
                else if (delta < -128) delta += 256;
                level += delta;
                if (level < low) low = level;
                if (level > high) high = level;
            }
            return high - low;
            """,
            read_cases([], [0], [0, 128, 0], [255, 0, 1, 254], [5, 132, 4], [0, 192, 128, 64, 0], [0, 127] * 32),
            stage=3,
            skills=("signedness", "bounds", "recurrence"),
        ),
        Item(
            "q16",
            "two_tone_palette",
            "signal",
            "read",
            """
            unsigned best = 65535, selected = 0;
            for (unsigned cut = 1; cut < 16; ++cut) {
                unsigned num[2] = {0,0}, sum[2] = {0,0};
                for (size_t i = 0; i < n; ++i) {
                    unsigned v = p[i] >> 4, k = v >= cut;
                    ++num[k]; sum[k] += v;
                }
                if (!num[0] || !num[1]) continue;
                unsigned a = (sum[0] + num[0] / 2) / num[0];
                unsigned b = (sum[1] + num[1] / 2) / num[1];
                unsigned loss = 0;
                for (size_t i = 0; i < n; ++i) {
                    int v = (int)(p[i] >> 4);
                    int d = v - (int)((unsigned)v < cut ? a : b);
                    loss += (unsigned)(d * d);
                }
                if (loss < best) { best = loss; selected = (cut << 8) | (a << 4) | b; }
            }
            return best == 65535 ? -1 : (int32_t)((best << 12) | selected);
            """,
            read_cases(
                [],
                [0],
                [240, 255],
                [0, 255],
                [0, 16, 32],
                [1, 2, 17, 18, 225, 230],
                [0, 0, 16, 32, 48],
                [0, 0, 0, 112, 128, 224, 240, 255],
                [0, 255] * 32,
            ),
            stage=4,
            skills=("nested-loops", "rounding", "tie-breaking", "packed-output"),
        ),
        Item(
            "q17",
            "multilevel_pair_transform",
            "signal",
            "write",
            """
            if (n > 64) return -1;
            uint8_t row[64];
            size_t width = n;
            unsigned levels = 0;
            while (width > 1 && levels < (x & 7u)) {
                size_t pairs = width / 2, low = width - pairs;
                for (size_t i = 0; i < pairs; ++i) {
                    int a = p[2*i], b = p[2*i+1];
                    int d = b - a;
                    row[i] = (uint8_t)(a + d / 2);
                    row[low+i] = (uint8_t)d;
                }
                if (width & 1u) row[pairs] = p[width-1];
                for (size_t j = 0; j < width; ++j) p[j] = row[j];
                width = low; ++levels;
            }
            return (int32_t)(levels * 128 + width);
            """,
            write_cases(
                (3, []),
                (2, [99]),
                (0, [7, 2, 8]),
                (1, [7, 2, 8]),
                (2, [7, 2, 8]),
                (7, [0, 255, 255, 0, 7]),
                (3, [11] * 64),
                (15, range(64)),
            ),
            stage=4,
            skills=("nested-loops", "signedness", "rounding", "buffer-writes"),
        ),
        Item(
            "q18",
            "apportion_bins",
            "numeric",
            "write",
            """
            if (n > 64) return -1;
            unsigned seats = x & 63u, total = 0, used = 0;
            unsigned rem[64];
            for (size_t i = 0; i < n; ++i) total += p[i];
            if (!total) return -1;
            for (size_t i = 0; i < n; ++i) {
                unsigned product = seats * p[i];
                rem[i] = product % total;
                p[i] = (uint8_t)(product / total);
                used += p[i];
            }
            unsigned bonuses = seats - used;
            while (used < seats) {
                size_t best = 0;
                for (size_t i = 1; i < n; ++i)
                    if (rem[i] > rem[best]) best = i;
                ++p[best]; rem[best] = 0;
                ++used;
            }
            return (int32_t)bonuses;
            """,
            write_cases(
                (2, []),
                (1, [0, 0]),
                (0, [1, 4]),
                (2, [1, 1, 1]),
                (6, [1, 1, 1]),
                (3, [1, 4, 1]),
                (63, [0, 1, 255]),
                (127, [1] * 64),
            ),
            stage=4,
            skills=("rounding", "tie-breaking", "nested-loops", "buffer-writes"),
        ),
    ]
