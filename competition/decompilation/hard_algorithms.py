"""Bounded sequence, ordering and grid problems for the harder development set."""

from corpus import Item, read_cases, write_cases


def items() -> list[Item]:
    return [
        Item(
            "h17",
            "count_longest_rises",
            "subsequences",
            "read",
            """
            if (n > 64) return -1;
            unsigned char lengths[64], counts[64];
            unsigned best = 0, total = 0;
            for (size_t i = 0; i < n; ++i) {
                unsigned len = 1, ways = 1;
                for (size_t j = 0; j < i; ++j) {
                    if (p[j] >= p[i]) continue;
                    unsigned candidate = lengths[j] + 1u;
                    if (candidate > len) {
                        len = candidate;
                        ways = counts[j];
                    } else if (candidate == len) {
                        ways = (ways + counts[j]) % 251u;
                    }
                }
                lengths[i] = (unsigned char)len;
                counts[i] = (unsigned char)ways;
                if (len > best) {
                    best = len;
                    total = ways;
                } else if (len == best) {
                    total = (total + ways) % 251u;
                }
            }
            return (int32_t)(best * 256u + total);
        """,
            read_cases(
                [],
                [7],
                [1, 1, 1],
                [3, 2, 1],
                [1, 3, 2, 4],
                [0, 255, 1, 2, 255],
                [i for i in range(16) for _ in range(4)],
                range(64),
            ),
            bytes(range(8)),
            stage=4,
            skills=("nested-loops", "recurrence", "packed-output"),
        ),
        Item(
            "h18",
            "stable_record_order",
            "ordering",
            "write",
            """
            unsigned pivot = x & 15u;
            unsigned moved = 0;
            for (size_t i = 2; i + 1 < n; i += 2) {
                uint8_t a = p[i], b = p[i+1];
                unsigned key = (((a + 16u - pivot) & 15u) << 4) | (15u - (b >> 4));
                size_t j = i;
                while (j >= 2) {
                    unsigned prev = (((p[j-2] + 16u - pivot) & 15u) << 4) | (15u - (p[j-1] >> 4));
                    if (prev <= key) break;
                    p[j] = p[j-2];
                    p[j+1] = p[j-1];
                    j -= 2;
                    ++moved;
                }
                p[j] = a;
                p[j+1] = b;
            }
            return (int32_t)moved;
        """,
            write_cases(
                (0, []),
                (0, [1]),
                (0, [4, 3]),
                (0, [2, 8, 1, 4, 44]),
                (2, [2, 0, 1, 240, 3, 16]),
                (0, [17, 32, 1, 47, 1, 240, 0, 0]),
                (0xFFFFFFFF, list(range(64))),
            ),
            stage=4,
            skills=("ordering", "tie-breaking", "buffer-writes"),
        ),
        Item(
            "h19",
            "triangle_switch_cost",
            "dynamic-programming",
            "read",
            """
            int distance[12];
            size_t pos = 0;
            int rows = 0;
            while (rows < 11 && n - pos >= (size_t)(rows + 1)) {
                for (int col = rows; col >= 0; --col) {
                    unsigned cell = p[pos + (size_t)col];
                    int prev = 0;
                    if (rows) {
                        int left = col ? distance[col - 1] + (int)(cell >> 6) : 10000;
                        int right = col < rows ? distance[col] : 10000;
                        prev = left < right ? left : right;
                    }
                    distance[col] = prev + (int)(cell & 31u) - 16;
                }
                ++rows;
                pos += (size_t)rows;
            }
            if (!rows) return -1;
            int best = 0;
            for (int i = 1; i < rows; ++i)
                if (distance[i] <= distance[best]) best = i;
            return distance[best] * 16 + best;
        """,
            read_cases(
                [],
                [255],
                [16, 1],
                [16, 16, 16],
                [16, 16, 80],
                [31, 0, 31, 31, 0, 31, 255, 255],
                [16] * 55,
                [255] * 64,
                range(64),
            ),
            stage=4,
            skills=("recurrence", "nested-loops", "tie-breaking"),
        ),
        Item(
            "h20",
            "rotating_elimination",
            "permutations",
            "write",
            """
            if (n > 64) return -1;
            uint8_t live[64];
            for (size_t i = 0; i < n; ++i) live[i] = p[i];
            size_t left = n, pos = 0;
            unsigned step = (x & 31u) + 1u, score = 0;
            for (size_t i = 0; i < n; ++i) {
                pos = (pos + step - 1) % left;
                uint8_t value = live[pos];
                p[i] = value;
                score = (score * 17u + value + (unsigned)pos) % 4093u;
                step = 1u + ((step ^ value) & 31u);
                --left;
                for (size_t j = pos; j < left; ++j) live[j] = live[j+1];
            }
            return (int32_t)score;
        """,
            write_cases(
                (0, []),
                (0, [255]),
                (0, [0, 0, 0]),
                (1, [5, 2, 5, 0]),
                (31, [1, 2, 3, 4, 5]),
                (32, [1, 2, 3, 4, 5]),
                (0xFFFF, range(64)),
            ),
            stage=4,
            skills=("indirect-indexing", "buffer-writes", "recurrence"),
        ),
        Item(
            "h21",
            "minimum_cover_window",
            "windows",
            "read",
            """
            if (n < 3) return -1;
            uint8_t count[8] = {0}, need[8] = {0};
            ++need[p[0] & 7u];
            ++need[p[1] & 7u];
            ++need[p[2] & 7u];
            size_t left = 3, best = 65, start = 0;
            unsigned missing = 3;
            for (size_t end = 3; end < n; ++end) {
                unsigned k = p[end] & 7u;
                if (count[k]++ < need[k]) --missing;
                while (!missing) {
                    size_t size = end + 1 - left;
                    if (size <= best) { best = size; start = left; }
                    unsigned remove = p[left++] & 7u;
                    if (--count[remove] < need[remove]) ++missing;
                }
            }
            return best == 65 ? -1 : (int32_t)(best * 128 + start);
        """,
            read_cases(
                [],
                [1, 2],
                [0, 1, 2],
                [1, 1, 2, 1, 2],
                [1, 1, 2, 1, 2, 1],
                [0, 1, 2, 3, 8, 9, 7, 10, 8, 9],
                [1] * 64,
                [0, 1, 2] + [3] * 58 + [0, 1, 2],
            ),
            bytes(range(8)),
            stage=4,
            skills=("indirect-indexing", "tie-breaking", "loop-state"),
        ),
        Item(
            "h22",
            "near_tandem_repeat",
            "substrings",
            "read",
            """
            size_t best = 0, start = 0;
            unsigned best_errors = 2;
            for (size_t i = 0; i < n; ++i) {
                for (size_t span = 1; span <= (n-i)/2; ++span) {
                    unsigned errors = 0;
                    for (size_t k = 0; k < span; ++k)
                        if (p[i+k] != p[i+span+k] && ++errors > 1) break;
                    if (errors > 1 || span < best) continue;
                    if (span > best || errors < best_errors) {
                        best = span; start = i; best_errors = errors;
                    }
                }
            }
            if (!best) return -1;
            return (int32_t)(best * 256 + start * 2 + best_errors);
        """,
            read_cases(
                [],
                b"a",
                b"ab",
                b"abb",
                b"abcabd",
                b"xyxyxy",
                b"abcaabc",
                b"zyx" * 20,
                bytes([1] * 32 + [2] + [1] * 31),
            ),
            b"abca",
            stage=4,
            skills=("nested-loops", "tie-breaking", "early-exit"),
        ),
        Item(
            "h23",
            "histogram_rectangle",
            "monotone-stack",
            "read",
            """
            if (n > 64) return -1;
            uint8_t stack[64];
            size_t used = 0, best_area = 0, best_left = 0, best_width = 0;
            for (size_t i = 0; i <= n; ++i) {
                unsigned height = i == n ? 0 : p[i] & 31u;
                while (used && (p[stack[used-1]] & 31u) > height) {
                    unsigned top = stack[--used];
                    size_t left = used ? stack[used-1] + 1u : 0;
                    size_t width = i - left;
                    size_t area = width * (p[top] & 31u);
                    if (area > best_area || (area == best_area && width > best_width)) {
                        best_area = area; best_left = left; best_width = width;
                    }
                }
                if (i < n) stack[used++] = (uint8_t)i;
            }
            return (int32_t)(best_area * 8192 + best_left * 128 + best_width);
        """,
            read_cases(
                [],
                [0],
                [31],
                [4, 2],
                [4, 0, 2, 2],
                [2, 2, 0, 4],
                [5, 5, 1, 5, 5],
                [31] * 64,
                [32, 65, 96, 255],
                range(64),
            ),
            stage=4,
            skills=("indirect-indexing", "tie-breaking", "packed-output"),
        ),
        Item(
            "h24",
            "grid_component_perimeter",
            "grid",
            "read",
            """
            if (n < 2 || n > 64) return 0;
            size_t width = 1u + (p[0] & 7u), cells = n - 1;
            uint8_t seen[64] = {0}, queue[64];
            unsigned best = 0, edge = 0;
            for (size_t i = 0; i < cells; ++i) {
                if (seen[i] || !(p[1+i] & 1u)) continue;
                unsigned first = 0, last = 1, perimeter = 0;
                seen[i] = 1; queue[0] = (uint8_t)i;
                while (first < last) {
                    size_t j = queue[first++];
                    for (unsigned d = 0; d < 4; ++d) {
                        size_t next;
                        if (d == 0 && j % width) next = j - 1;
                        else if (d == 1 && j % width + 1 < width && j + 1 < cells) next = j + 1;
                        else if (d == 2 && j >= width) next = j - width;
                        else if (d == 3 && j + width < cells) next = j + width;
                        else { ++perimeter; continue; }
                        if (!(p[1+next] & 1u)) { ++perimeter; continue; }
                        if (!seen[next]) { seen[next] = 1; queue[last++] = (uint8_t)next; }
                    }
                }
                if (last > best || (last == best && perimeter < edge)) {
                    best = last; edge = perimeter;
                }
            }
            return (int32_t)(best * 512u + edge);
        """,
            read_cases(
                [],
                [2],
                [0, 2],
                [0, 1, 1, 0, 1],
                [1, 1, 1, 1, 1],
                [2, 1, 1, 1, 1, 0, 1, 1, 1, 1],
                [3, 1, 0, 1, 1, 0, 1],
                [3, 1, 1, 0, 1, 1, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1],
                [7] + [255] * 63,
            ),
            bytes(range(4)),
            stage=4,
            skills=("indirect-indexing", "nested-loops", "tie-breaking"),
        ),
    ]
