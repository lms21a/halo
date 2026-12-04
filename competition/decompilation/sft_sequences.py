"""Training sources and hand-checked witnesses for sequences."""

from corpus import Item, read_cases, write_cases


def items() -> list[tuple[Item, int, bytes]]:
    return [
        (
            Item(
                "s123",
                "distance_between_ends",
                "sequences",
                "read",
                """
                if (n < 2) return 0;
                return (int32_t)p[0] - p[n - 1];
                """,
                read_cases(
                    [3, 9, 16],
                    b"",
                    [17],
                    [250, 2],
                ),
                stage=1,
                skills=("bounds", "signedness"),
            ),
            -13,
            bytes([3, 9, 16]),
        ),
        (
            Item(
                "s124",
                "first_half_excess",
                "sequences",
                "read",
                """
                int32_t excess = 0;
                for (size_t i = 0; i < n / 2; ++i) excess += (int32_t)p[i] - p[n - 1 - i];
                return excess;
                """,
                read_cases(
                    [9, 6, 99, 3, 2],
                    b"",
                    [7],
                    [1, 255],
                ),
                stage=2,
                skills=("loop-state", "signedness"),
            ),
            10,
            bytes([9, 6, 99, 3, 2]),
        ),
        (
            Item(
                "s125",
                "sum_full_quartets",
                "sequences",
                "read",
                """
                uint32_t sum = 0;
                for (size_t i = 3; i < n; i += 4) sum += p[i] + p[i - 3];
                return (int32_t)sum;
                """,
                read_cases(
                    [2, 7, 6, 5, 4, 3, 2, 1, 250],
                    b"",
                    [1, 2, 3],
                    [4, 5, 6, 7],
                ),
                stage=2,
                skills=("loop-state", "bounds"),
            ),
            12,
            bytes([2, 7, 6, 5, 4, 3, 2, 1, 250]),
        ),
        (
            Item(
                "s126",
                "edge_taper",
                "sequences",
                "write",
                """
                for (size_t i = 0; i < n; ++i) {
                    size_t edge = i < n - 1 - i ? i : n - 1 - i;
                    uint32_t limit = (x & 255u) + (uint32_t)edge;
                    if (p[i] > limit) p[i] = (uint8_t)limit;
                }
                return n ? (int32_t)p[n / 2] : -1;
                """,
                write_cases(
                    (2, [7, 9, 1, 6, 8]),
                    (255, [5, 255]),
                    (0, b""),
                    (0, [1]),
                ),
                stage=2,
                skills=("buffer-writes", "bounds", "ordering"),
            ),
            1,
            bytes([2, 3, 1, 3, 2]),
        ),
        (
            Item(
                "s127",
                "gapped_odometer",
                "sequences",
                "read",
                """
                uint32_t distance = 0;
                for (size_t i = 1; i < n; ++i) {
                    if (p[i] == 255 || p[i - 1] == 255) continue;
                    int32_t step = (int32_t)p[i] - p[i - 1];
                    distance += (uint32_t)(step < 0 ? -step : step);
                }
                return (int32_t)distance;
                """,
                read_cases(
                    [5, 11, 255, 3, 1, 8, 255, 255, 9],
                    [255, 0, 255],
                    [4, 4, 2],
                    b"",
                    [255],
                ),
                stage=3,
                skills=("loop-state", "signedness", "bounds"),
            ),
            15,
            bytes([5, 11, 255, 3, 1, 8, 255, 255, 9]),
        ),
        (
            Item(
                "s128",
                "adjacent_balance_point",
                "sequences",
                "read",
                """
                int32_t balance = 0;
                for (size_t i = 1; i < n; ++i) {
                    balance += (p[i] > p[i - 1]) - (p[i] < p[i - 1]);
                    if (!balance && p[i] != p[i - 1]) return (int32_t)i;
                }
                return -1;
                """,
                read_cases(
                    [7, 7, 8, 9, 6, 1],
                    [2, 2],
                    [3, 2, 1],
                    b"",
                ),
                stage=3,
                skills=("loop-state", "early-exit", "signedness"),
            ),
            5,
            bytes([7, 7, 8, 9, 6, 1]),
        ),
        (
            Item(
                "s129",
                "prefix_debt_crossings",
                "sequences",
                "read",
                """
                int32_t debt = 0, crossings = 0;
                for (size_t i = 0; i < n; ++i) {
                    int32_t before = debt;
                    debt += (int32_t)p[i] - 10;
                    if (before >= 0 && debt < 0) ++crossings;
                }
                return crossings;
                """,
                read_cases(
                    [2, 22, 3, 17, 4],
                    [10, 10],
                    [9],
                    [11, 9],
                    b"",
                ),
                stage=3,
                skills=("recurrence", "signedness", "loop-state"),
            ),
            3,
            bytes([2, 22, 3, 17, 4]),
        ),
        (
            Item(
                "s130",
                "threshold_interval_lag",
                "sequences",
                "read",
                """
                if (!n) return -1;
                size_t i = 1;
                while (i < n && p[i] <= p[0]) ++i;
                if (i == n) return -1;
                size_t j = i + 1;
                while (j < n && p[j] >= p[0]) ++j;
                return j == n ? -1 : (int32_t)(j - i);
                """,
                read_cases(
                    [5, 4, 7, 5, 8, 2],
                    [5, 7, 5],
                    [5, 4],
                    [5],
                    b"",
                ),
                stage=3,
                skills=("bounds", "loop-state", "early-exit"),
            ),
            3,
            bytes([5, 4, 7, 5, 8, 2]),
        ),
        (
            Item(
                "s131",
                "fold_outside_gaps",
                "sequences",
                "write",
                """
                uint32_t sum = 0;
                for (size_t i = 0; i < n / 2; ++i) {
                    uint8_t a = p[i], b = p[n - 1 - i];
                    uint8_t gap = a > b ? a - b : b - a;
                    p[i] = gap;
                    sum += gap;
                }
                return (int32_t)sum;
                """,
                write_cases(
                    (0, [2, 8, 99, 5, 9]),
                    (0, b""),
                    (0, [22]),
                    (0, [7, 7]),
                ),
                stage=3,
                skills=("buffer-writes", "signedness", "bounds"),
            ),
            10,
            bytes([7, 3, 99, 5, 9]),
        ),
        (
            Item(
                "s132",
                "banded_position_sum",
                "sequences",
                "read",
                """
                if (n < 2) return 0;
                uint8_t a = p[0], b = p[1];
                uint32_t sum = 0;
                for (size_t i = 2; i < n; ++i) {
                    if (p[i] >= a && p[i] <= b) sum += (uint32_t)i - 1u;
                }
                return (int32_t)sum;
                """,
                read_cases(
                    [3, 7, 3, 0, 6, 8, 7],
                    [9, 1, 3],
                    [2, 2, 2],
                    b"",
                ),
                stage=3,
                skills=("loop-state", "bounds", "ordering"),
            ),
            9,
            bytes([3, 7, 3, 0, 6, 8, 7]),
        ),
        (
            Item(
                "s133",
                "tail_rebound_height",
                "sequences",
                "read",
                """
                if (!n) return -1;
                uint32_t floor = p[n - 1], best = 0;
                for (size_t i = n; i > 0; --i) {
                    uint32_t here = p[i - 1];
                    if (here < floor) floor = here;
                    if (here - floor > best) best = here - floor;
                }
                return (int32_t)best;
                """,
                read_cases(
                    [1, 8, 5, 7, 2, 4],
                    [1, 2, 3],
                    [2],
                    b"",
                ),
                stage=3,
                skills=("ordering", "loop-state", "bounds"),
            ),
            6,
            bytes([1, 8, 5, 7, 2, 4]),
        ),
        (
            Item(
                "s134",
                "earliest_two_step_rise",
                "sequences",
                "read",
                """
                for (size_t i = 0; i < n; ++i)
                    for (size_t j = i + 1; j + 1 < n; ++j)
                        if (p[i] < p[j] && p[j] < p[j + 1])
                            return (int32_t)(i * 128u + j);
                return -1;
                """,
                read_cases(
                    [9, 1, 7, 5, 6],
                    [1, 1, 2],
                    [1, 3, 2],
                    [1, 2, 3],
                    b"",
                ),
                stage=4,
                skills=("nested-loops", "early-exit", "ordering"),
            ),
            131,
            bytes([9, 1, 7, 5, 6]),
        ),
        (
            Item(
                "s135",
                "fill_between_equal_marks",
                "sequences",
                "write",
                """
                size_t first = n;
                uint32_t count = 0;
                for (size_t i = 0; i < n; ++i) {
                    if (p[i] != (x & 255u)) continue;
                    if (first < n)
                        for (size_t j = first + 1; j < i; ++j) {
                            p[j] = (uint8_t)(j - first);
                            ++count;
                        }
                    first = i;
                }
                return (int32_t)count;
                """,
                write_cases(
                    (7, [8, 7, 0, 0, 7, 7, 9, 7, 0]),
                    (0, b""),
                    (2, [2, 8, 9]),
                    (6, [6, 6]),
                ),
                stage=4,
                skills=("buffer-writes", "loop-state", "bounds"),
            ),
            3,
            bytes([8, 7, 1, 2, 7, 7, 1, 7, 0]),
        ),
        (
            Item(
                "s136",
                "plateau_midpoints",
                "sequences",
                "write",
                """
                size_t start = 0;
                uint32_t groups = 0;
                while (start < n) {
                    size_t end = start + 1;
                    while (end < n && p[end] == p[start]) ++end;
                    size_t middle = start + (end - start - 1) / 2;
                    p[middle] = (uint8_t)(end - start);
                    ++groups;
                    start = end;
                }
                return (int32_t)groups;
                """,
                write_cases(
                    (0, [4, 4, 4, 2, 2, 9]),
                    (0, b""),
                    (0, [5]),
                    (0, [3, 3, 3, 3]),
                ),
                stage=4,
                skills=("buffer-writes", "loop-state", "rounding"),
            ),
            3,
            bytes([4, 3, 4, 2, 2, 1]),
        ),
        (
            Item(
                "s137",
                "record_wait_lengths",
                "sequences",
                "read",
                """
                if (!n) return 0;
                size_t record = 0, longest = 0;
                uint32_t gaps = 0;
                for (size_t i = 1; i < n; ++i) {
                    if (p[i] <= p[record]) continue;
                    if (i - record > longest) longest = i - record;
                    record = i;
                    ++gaps;
                }
                return (int32_t)(longest * 128u + gaps);
                """,
                read_cases(
                    [2, 1, 4, 4, 2, 3, 6, 0],
                    [8, 7, 8],
                    [1, 2],
                    b"",
                ),
                stage=4,
                skills=("loop-state", "tie-breaking", "packed-output"),
            ),
            514,
            bytes([2, 1, 4, 4, 2, 3, 6, 0]),
        ),
        (
            Item(
                "s138",
                "triangular_cell_read",
                "sequences",
                "read",
                """
                uint32_t diagonal = 0;
                size_t row = 0, width = 1;
                while (width <= n - row) {
                    diagonal = diagonal * 3u + p[row + width - 1];
                    row += width++;
                }
                return (int32_t)(diagonal & 0x7fffffffu);
                """,
                read_cases(
                    [3, 8, 2, 7, 4, 5, 1],
                    [9, 9],
                    [1, 2, 3],
                    b"",
                ),
                stage=4,
                skills=("bounds", "loop-state", "indirect-indexing"),
            ),
            38,
            bytes([3, 8, 2, 7, 4, 5, 1]),
        ),
        (
            Item(
                "s139",
                "rotating_sample_columns",
                "sequences",
                "read",
                """
                if (!n) return 0;
                size_t width = 1u + (p[0] & 7u), column = 0;
                uint32_t sum = 0;
                for (size_t row = 1; row < n; row += width) {
                    if (column >= n - row) break;
                    uint8_t sample = p[row + column];
                    sum += sample;
                    column = (column + 1u + sample) % width;
                }
                return (int32_t)sum;
                """,
                read_cases(
                    [2, 1, 7, 3, 5, 2, 9, 4],
                    [2, 1, 7, 3, 4],
                    [0, 9, 2],
                    [7],
                    b"",
                ),
                stage=4,
                skills=("indirect-indexing", "loop-state", "bounds", "recurrence"),
            ),
            14,
            bytes([2, 1, 7, 3, 5, 2, 9, 4]),
        ),
        (
            Item(
                "s140",
                "max_nonzero_product_pair",
                "sequences",
                "read",
                """
                size_t previous = n, best = n;
                uint32_t product = 0;
                for (size_t i = 0; i < n; ++i) {
                    if (!p[i]) continue;
                    if (previous < n) {
                        uint32_t candidate = (uint32_t)p[previous] * p[i];
                        if (candidate >= product) { best = i; product = candidate; }
                    }
                    previous = i;
                }
                return best == n ? -1 : (int32_t)best;
                """,
                read_cases(
                    [0, 4, 0, 6, 2, 12, 0],
                    [0, 2],
                    [3, 0, 3],
                    [1, 1, 1],
                    b"",
                ),
                stage=4,
                skills=("loop-state", "bounds", "tie-breaking"),
            ),
            5,
            bytes([0, 4, 0, 6, 2, 12, 0]),
        ),
        (
            Item(
                "s141",
                "trimmed_three_block_sums",
                "sequences",
                "write",
                """
                size_t out = 0;
                uint32_t discarded = 0;
                for (size_t i = 0; i + 2 < n; i += 3) {
                    uint32_t a = p[i], b = p[i + 1], c = p[i + 2];
                    uint32_t high = a > b ? a : b;
                    if (c > high) high = c;
                    uint32_t sum = a + b + c - high;
                    p[out++] = (uint8_t)(sum > 255u ? 255u : sum);
                    discarded += high;
                }
                return (int32_t)discarded;
                """,
                write_cases(
                    (0, [8, 1, 3, 200, 200, 100, 7]),
                    (0, [3, 4]),
                    (0, b""),
                    (0, [0, 0, 0]),
                ),
                stage=4,
                skills=("ordering", "buffer-writes", "bounds"),
            ),
            208,
            bytes([4, 255, 3, 200, 200, 100, 7]),
        ),
        (
            Item(
                "s142",
                "stamp_shared_prefixes",
                "sequences",
                "write",
                """
                uint8_t separator = (uint8_t)x;
                size_t width = 0;
                while (width < n && p[width] != separator) ++width;
                uint32_t total = 0;
                size_t marker = width;
                while (marker < n) {
                    size_t end = marker + 1;
                    while (end < n && p[end] != separator) ++end;
                    size_t length = 0;
                    while (length < width && length < end - marker - 1 &&
                           p[length] == p[marker + 1 + length]) ++length;
                    p[marker] = (uint8_t)length;
                    total += (uint32_t)length;
                    marker = end;
                }
                return (int32_t)total;
                """,
                write_cases(
                    (124, b"abc|abQ|abc|x|"),
                    (0, [0, 8, 0]),
                    (35, b"###"),
                    (35, b"abc"),
                    (0, b""),
                ),
                stage=5,
                skills=("nested-loops", "buffer-writes", "bounds", "ordering"),
            ),
            5,
            bytes([97, 98, 99, 2, 97, 98, 81, 3, 97, 98, 99, 0, 120, 0]),
        ),
        (
            Item(
                "s143",
                "centered_high_islands",
                "sequences",
                "read",
                """
                if (!n) return -1;
                uint32_t sum = 0;
                for (size_t i = 0; i < n; ++i) sum += p[i];
                uint32_t threshold = sum / (uint32_t)n;
                size_t start = 0, best = 0, length = 0;
                while (start < n) {
                    if (p[start] <= threshold) { ++start; continue; }
                    size_t end = start + 1;
                    while (end < n && p[end] > threshold) ++end;
                    if (end - start >= length) { best = start; length = end - start; }
                    start = end;
                }
                return length ? (int32_t)(best * 128u + length) : -1;
                """,
                read_cases(
                    [8, 9, 0, 0, 9, 8, 0],
                    [4, 4],
                    [0, 5, 0],
                    b"",
                ),
                stage=5,
                skills=("loop-state", "rounding", "tie-breaking", "packed-output"),
            ),
            514,
            bytes([8, 9, 0, 0, 9, 8, 0]),
        ),
        (
            Item(
                "s144",
                "reflected_waterline",
                "sequences",
                "write",
                """
                uint32_t volume = 0;
                size_t start = 0;
                while (start + 2 < n) {
                    size_t end = start + 1;
                    for (size_t i = end + 1; i < n; ++i) {
                        if (p[end] >= p[start]) break;
                        if (p[i] >= p[end]) end = i;
                    }
                    uint8_t level = p[start] < p[end] ? p[start] : p[end];
                    for (size_t i = start + 1; i < end; ++i) {
                        if (p[i] < level) { volume += level - p[i]; p[i] = level; }
                    }
                    start = end;
                }
                return (int32_t)volume;
                """,
                write_cases(
                    (0, [6, 1, 3, 5, 1, 7, 2]),
                    (0, [1, 2, 3]),
                    (0, [6, 4, 4, 2]),
                    (0, b""),
                ),
                stage=5,
                skills=("ordering", "nested-loops", "buffer-writes", "bounds"),
            ),
            14,
            bytes([6, 6, 6, 6, 6, 7, 2]),
        ),
        (
            Item(
                "s145",
                "max_contrast_cut",
                "sequences",
                "read",
                """
                if (n < 2) return -1;
                uint32_t total = 0;
                for (size_t i = 0; i < n; ++i) total += p[i];
                uint32_t best = 0, position = 1, left = 0;
                for (size_t i = 1; i < n; ++i) {
                    left += p[i - 1];
                    int32_t gap = (int32_t)(left / i) - (int32_t)((total - left) / (n - i));
                    uint32_t diff = (uint32_t)(gap < 0 ? -gap : gap);
                    if (diff >= best) { best = diff; position = (uint32_t)i; }
                }
                uint32_t flips = 0;
                for (size_t i = position + 1; i < n; ++i) flips += p[i] < p[i - 1];
                return (int32_t)(position * 128u + flips);
                """,
                read_cases(
                    [1, 1, 9, 8, 7],
                    [7, 7, 7],
                    [0],
                    [0, 255],
                    b"",
                ),
                stage=5,
                skills=("loop-state", "tie-breaking", "signedness", "packed-output"),
            ),
            258,
            bytes([1, 1, 9, 8, 7]),
        ),
        (
            Item(
                "s146",
                "deduct_local_minima",
                "sequences",
                "write",
                """
                if (!n) return 0;
                size_t pivot = 0;
                for (size_t i = 1; i < n; ++i) if (p[i] <= p[pivot]) pivot = i;
                uint32_t total = 0;
                uint8_t floor = p[pivot];
                for (size_t i = pivot; i > 0; --i) {
                    uint8_t v = p[i - 1];
                    p[i - 1] = v > floor ? (uint8_t)(v - floor) : 0;
                    total += p[i - 1];
                    floor = v;
                }
                floor = p[pivot];
                for (size_t i = pivot + 1; i < n; ++i) {
                    uint8_t v = p[i];
                    p[i] = v > floor ? (uint8_t)(v - floor) : 0;
                    total += p[i];
                    floor = v;
                }
                p[pivot] = 0;
                return (int32_t)total;
                """,
                write_cases(
                    (0, [5, 7, 2, 4, 3, 8]),
                    (0, [3, 3, 3]),
                    (0, b""),
                    (0, [1]),
                ),
                stage=5,
                skills=("loop-state", "buffer-writes", "tie-breaking", "recurrence"),
            ),
            12,
            bytes([0, 5, 0, 2, 0, 5]),
        ),
    ]
