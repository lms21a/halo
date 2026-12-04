"""Training sources and hand-checked witnesses for text."""

from corpus import Item, read_cases, scalar_cases, write_cases


def items() -> list[tuple[Item, int, bytes]]:
    return [
        (
            Item(
                "s193",
                "one_based_letter",
                "text",
                "scalar",
                """
                uint32_t c = x & 255u;
                if (c >= 'a' && c <= 'z') return (int32_t)(c - 'a' + 1u);
                return 0;
                """,
                scalar_cases(
                    (109, 0),
                    (96, 1),
                    (122, 0),
                    (123, 0),
                ),
                stage=1,
                skills=("bounds", "signedness"),
            ),
            13,
            b"",
        ),
        (
            Item(
                "s194",
                "chapter_number_width",
                "text",
                "read",
                """
                size_t i = 0;
                while (i < n && p[i] == ' ') ++i;
                size_t start = i;
                while (i < n && p[i] >= '0' && p[i] <= '9') ++i;
                return i < n && p[i] == '.' ? (int32_t)(i - start) : -1;
                """,
                read_cases(
                    b"  014. title",
                    b"123",
                    b" .",
                    b".1",
                    b"",
                ),
                stage=2,
                skills=("bounds", "early-exit"),
            ),
            3,
            b"  014. title",
        ),
        (
            Item(
                "s195",
                "compose_backspaced_lines",
                "text",
                "write",
                """
                size_t out = 0, line = 0;
                for (size_t i = 0; i < n; ++i) {
                    uint8_t c = p[i];
                    if (c == 8) {
                        if (out > line) --out;
                    } else {
                        p[out++] = c;
                        if (c == 10) line = out;
                    }
                }
                return (int32_t)out;
                """,
                write_cases(
                    (0, b"ab\bX\n\bq"),
                    (0, b"\b\b"),
                    (0, b"a\b"),
                    (0, b"\n\b"),
                    (0, b""),
                ),
                stage=3,
                skills=("loop-state", "buffer-writes", "bounds"),
            ),
            4,
            b"aX\nq\n\bq",
        ),
        (
            Item(
                "s196",
                "rightmost_decimal_group",
                "text",
                "read",
                """
                size_t end = n;
                while (end && (p[end - 1] < '0' || p[end - 1] > '9')) --end;
                if (!end) return -1;
                size_t start = end;
                while (start && p[start - 1] >= '0' && p[start - 1] <= '9') --start;
                return (int32_t)(start * 128u + end - start);
                """,
                read_cases(
                    b"a12b007..!",
                    b"!",
                    b"75",
                    b"",
                    b"a4a",
                ),
                stage=3,
                skills=("loop-state", "bounds", "early-exit"),
            ),
            515,
            b"a12b007..!",
        ),
        (
            Item(
                "s197",
                "count_indented_lines",
                "text",
                "read",
                """
                uint32_t count = 0;
                int start = 1, indented = 0;
                for (size_t i = 0; i < n; ++i) {
                    if (p[i] == 10) { start = 1; indented = 0; }
                    else if (start && (p[i] == ' ' || p[i] == 9)) indented = 1;
                    else if (start) { count += (uint32_t)indented; start = 0; }
                }
                return (int32_t)count;
                """,
                read_cases(
                    b"  a\n  \nb\n\tc",
                    b"\t\n",
                    b"k",
                    b"",
                ),
                stage=3,
                skills=("loop-state", "bounds", "state-machine"),
            ),
            2,
            b"  a\n  \nb\n\tc",
        ),
        (
            Item(
                "s198",
                "first_ragged_column",
                "text",
                "read",
                """
                size_t width = 0;
                while (width < n && p[width] != 10) ++width;
                size_t start = width < n ? width + 1 : n;
                while (start < n) {
                    size_t end = start;
                    while (end < n && p[end] != 10) ++end;
                    if (end - start != width) return (int32_t)start;
                    start = end < n ? end + 1 : n;
                }
                return -1;
                """,
                read_cases(
                    b"ab\nxy\nx",
                    b"a\nb\n",
                    b"\n\n",
                    b"",
                ),
                stage=4,
                skills=("loop-state", "early-exit", "error-contract"),
            ),
            6,
            b"ab\nxy\nx",
        ),
        (
            Item(
                "s199",
                "trim_note_suffixes",
                "text",
                "write",
                """
                size_t out = 0, keep = 0;
                for (size_t i = 0; i < n; ++i) {
                    uint8_t c = p[i];
                    if (c == ';') {
                        out = keep;
                        while (i + 1 < n && p[i + 1] != 10) ++i;
                    } else {
                        p[out++] = c;
                        if (c != ' ') keep = out;
                    }
                }
                return (int32_t)out;
                """,
                write_cases(
                    (0, b"a  ;x\nbc ;z"),
                    (1, b";"),
                    (0, b"b  "),
                    (0, b""),
                ),
                stage=4,
                skills=("buffer-writes", "loop-state", "state-machine"),
            ),
            4,
            b"a\nbc \nbc ;z",
        ),
        (
            Item(
                "s200",
                "roman_additive_block",
                "text",
                "read",
                """
                uint32_t sum = 0, previous = 1000, repeated = 0;
                for (size_t i = 0; i < n; ++i) {
                    uint32_t value;
                    if (p[i] == 'I') value = 1;
                    else if (p[i] == 'V') value = 5;
                    else if (p[i] == 'X') value = 10;
                    else return -1;
                    repeated = value == previous ? repeated + 1 : 1;
                    if (value > previous || repeated > 3 || (value == 5 && repeated > 1)) return -1;
                    sum += value;
                    previous = value;
                }
                return (int32_t)sum;
                """,
                read_cases(
                    b"XXVIII",
                    b"IIX",
                    b"VV",
                    b"IIII",
                    b"XQ",
                    b"",
                ),
                stage=4,
                skills=("state-machine", "ordering", "error-contract", "loop-state"),
            ),
            28,
            b"XXVIII",
        ),
    ]
