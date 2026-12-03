"""Text transforms, toy record formats and event-driven machines for the curriculum."""

from corpus import Item, read_cases, scalar_cases, write_cases


def items() -> list[Item]:
    return [
        Item(
            "q19",
            "hex_digit_value",
            "text",
            "read",
            """
            if (!n) return -2;
            unsigned c = p[0];
            if (c >= '0' && c <= '9') return (int)(c - '0');
            c |= 32;
            if (c >= 'a' && c <= 'f') return (int)(c - 'a') + 10;
            return -1;
            """,
            read_cases(b"", b"0", b"9!", b"A", b"f", b"F", b"/", b":", b"g", b"\xff"),
            stage=1,
            skills=("bit-fields", "bounds", "error-contract"),
        ),
        Item(
            "q20",
            "map_tile_offset",
            "records",
            "read",
            """
            if (n < 3) return -1;
            int dx = (int)p[1], dy = (int)p[2];
            if (dx >= 128) dx -= 256;
            if (dy >= 128) dy -= 256;
            int col = (p[0] & 15) + dx, row = (p[0] >> 4) + dy;
            if (col < 0 || row < 0 || col > 15 || row > 15) return -2;
            return 16 * row + col;
            """,
            read_cases(
                [],
                [0x32, 255],
                [0x32, 255, 2],
                [0, 0, 0],
                [0, 255, 0],
                [255, 0, 1],
                [255, 0xF1, 0xF1],
                [15, 1, 0],
                [16, 0, 255, 4],
            ),
            stage=1,
            skills=("signedness", "bit-fields", "bounds", "packed-output"),
        ),
        Item(
            "q21",
            "washer_phase_step",
            "state-machines",
            "scalar",
            """
            unsigned phase = x & 3;
            if (y & 8) return 0;
            if (phase == 0) return (y & 3) == 3;
            if (!(y & 1)) return (int)(4 + phase);
            return (int)((phase + ((y >> 2) & 1)) & 3);
            """,
            scalar_cases((0, 0), (0, 3), (1, 1), (1, 5), (2, 0), (3, 5), (3, 13), (0xFFFFFFF2, 5)),
            stage=1,
            skills=("bit-fields", "state-machine"),
        ),
        Item(
            "q22",
            "normalize_line_endings",
            "text",
            "write",
            r"""
            (void)x;
            size_t w = 0;
            for (size_t i = 0; i < n; ++i) {
                unsigned c = p[i];
                if (c == '\r') {
                    if (i + 1 < n && p[i + 1] == '\n') ++i;
                    c = '\n';
                }
                p[w++] = (uint8_t)c;
            }
            return (int32_t)w;
            """,
            write_cases((0, b""), (0, b"\r"), (0, b"\n"), (0, b"a\r\nb\rc"), (1, b"\r\r\n\n"), (3, b"\0\r\n")),
            b"ab\r\n",
            stage=2,
            skills=("bounds", "loop-state", "buffer-writes"),
        ),
        Item(
            "q23",
            "scoreboard_events",
            "records",
            "read",
            """
            int home = 0, away = 0;
            for (size_t i = 0; i < n; ++i) {
                unsigned e = p[i];
                if (e == 255) break;
                int points = e & 15;
                if (e & 64) points = -points;
                if (e & 128) { away += points; if (away < 0) away = 0; }
                else { home += points; if (home < 0) home = 0; }
            }
            return home * 1024 + away;
            """,
            read_cases([], [5, 132, 67], [71, 2], [255, 12], [143, 207, 143], [15] * 64, [0, 128, 255], [5, 255, 128]),
            stage=2,
            skills=("bit-fields", "saturation", "early-exit", "packed-output"),
        ),
        Item(
            "q24",
            "longest_pressed_interval",
            "state-machines",
            "read",
            """
            int active = 0, now = 0, start = 0, longest = 0;
            for (size_t i = 0; i < n; ++i) {
                now += p[i] & 63;
                if (p[i] & 128) {
                    if (!active) { active = 1; start = now; }
                } else if (p[i] & 64) {
                    if (active && now - start > longest) longest = now - start;
                    active = 0;
                }
            }
            return longest;
            """,
            read_cases(
                [],
                [128],
                [128, 65],
                [128, 132, 65],
                [65, 128, 1, 67, 128],
                [128, 63, 63],
                [192, 69],
                [128, 70, 128, 68],
                [128] + [63] * 62 + [127],
            ),
            stage=2,
            skills=("state-machine", "loop-state", "bit-fields"),
        ),
        Item(
            "q25",
            "terminal_column_extent",
            "text",
            "read",
            r"""
            unsigned col = 0, peak = 0;
            for (size_t i = 0; i < n; ++i) {
                unsigned c = p[i];
                if (c == '\t') col = (col | 3u) + 1;
                else if (c == '\r' || c == '\n') col = 0;
                else if (c == 8) { if (col) --col; }
                else if (c >= 32 && c <= 126) ++col;
                if (col > peak) peak = col;
            }
            return (int32_t)(peak * 512u + col);
            """,
            read_cases(b"", b"abc\t!", b"abcd\t", b"a\rbc", b"\ba\b\b", b"\t" * 64, b"ab\t\rX", b"\0\x7f\xff"),
            b"ab\n\t\r\b",
            stage=2,
            skills=("loop-state", "bounds", "packed-output"),
        ),
        Item(
            "q26",
            "sequenced_meter_frames",
            "records",
            "read",
            """
            unsigned expected = 0, total = 0;
            for (size_t pos = 0; pos < n; pos += 3) {
                if (n - pos < 3) return -(int32_t)(pos + 1);
                unsigned first = p[pos], second = p[pos+1], check = p[pos+2];
                if ((first >> 4) != expected) return -(int32_t)(pos + 101);
                if (((first + second + check) & 15) != 0) return -(int32_t)(pos + 201);
                total += ((first & 15) << 8) | second;
                expected = (expected + 1) & 15;
            }
            return (int32_t)total;
            """,
            read_cases(
                [],
                [1, 2],
                [1, 2, 13],
                [1, 2, 12],
                [16, 0, 1],
                [1, 2, 13, 16, 3, 13],
                [1, 2, 13, 255],
                [1, 2, 13, 0, 0, 0],
                [b for i in range(17) for b in ((i & 15) << 4, 0, 0)],
            ),
            stage=3,
            skills=("bit-fields", "loop-state", "error-contract", "bounds"),
        ),
        Item(
            "q27",
            "sustain_pedal_chords",
            "state-machines",
            "read",
            """
            unsigned held = 0, sounding = 0, pedal = 0;
            for (size_t i = 0; i < n; ++i) {
                unsigned cmd = p[i] >> 6, key = 1u << (p[i] & 7);
                if (cmd == 0) { held |= key; sounding |= key; }
                else if (cmd == 1) { held &= ~key; if (!pedal) sounding &= ~key; }
                else if (cmd == 2) pedal = 1;
                else { pedal = 0; sounding = held; }
            }
            return (int32_t)((held << 8) | sounding);
            """,
            read_cases(
                [],
                [2],
                [2, 66],
                [2, 128, 66],
                [2, 128, 66, 1, 192],
                [128, 0, 64, 0, 192],
                [255, 71, 7],
                [1, 1, 65, 65],
            ),
            stage=3,
            skills=("bit-fields", "state-machine", "packed-output"),
        ),
        Item(
            "q28",
            "initials_with_connectors",
            "text",
            "write",
            """
            (void)x;
            size_t w = 0;
            int word = 0;
            for (size_t i = 0; i < n; ++i) {
                unsigned c = p[i], lower = c | 32u;
                if (lower >= 'a' && lower <= 'z') {
                    if (!word) p[w++] = (uint8_t)(lower - 32);
                    word = 1;
                } else if (c != 39 && c != '-') word = 0;
            }
            return (int32_t)w;
            """,
            write_cases(
                (0, b""), (0, b"bb cd"), (1, b"--O'Neil da-Silva"), (0, b"one- two"), (0, b"9x''y\0z"), (0, b"'--")
            ),
            b"aB c-'7",
            stage=2,
            skills=("state-machine", "buffer-writes", "bounds"),
        ),
        Item(
            "q29",
            "parcel_shelf_packing",
            "records",
            "read",
            """
            if (!n) return 0;
            unsigned cap = p[0] + 1u, bins = 0, used = 0;
            for (size_t i = 1; i < n; ++i) {
                unsigned weight = p[i];
                if (!weight) { used = 0; continue; }
                if (weight > cap) return -(int32_t)i;
                if (!used || used + weight > cap) { ++bins; used = 0; }
                used += weight;
            }
            return (int32_t)((bins << 9) | used);
            """,
            read_cases([], [3], [3, 2, 2, 1], [3, 2, 0, 2], [0, 1, 1], [4, 1, 4, 6], [255, 255, 1, 0], [3, 0, 0]),
            bytes(range(9)),
            stage=3,
            skills=("loop-state", "bounds", "error-contract", "packed-output"),
        ),
        Item(
            "q30",
            "directional_lift_stops",
            "state-machines",
            "read",
            """
            unsigned floor = 0, pending = 0, up = 1, stops = 0;
            for (size_t i = 0; i < n; ++i) {
                pending |= p[i] & 15u;
                if (pending & (1u << floor)) { ++stops; pending &= ~(1u << floor); }
                if (pending) {
                    unsigned above = pending >> (floor + 1);
                    unsigned below = pending & ((1u << floor) - 1);
                    if (!above) up = 0;
                    else if (!below) up = 1;
                    if (up) ++floor; else --floor;
                }
            }
            return (int32_t)((stops << 8) | (pending << 4) | floor);
            """,
            read_cases(
                [], [1], [8], [8, 0, 0, 0], [8, 1, 0, 0, 0, 0, 0], [15] * 8, [0, 0, 0], [2, 0, 1, 0], [255, 15, 8]
            ),
            stage=3,
            skills=("bit-fields", "state-machine", "ordering", "packed-output"),
        ),
        Item(
            "q31",
            "editing_undo_word",
            "text",
            "write",
            """
            unsigned w = 0, removed = 0;
            (void)x;
            for (size_t i = 0; i < n; ++i) {
                if (p[i] == '<') {
                    if (w) { --w; ++removed; }
                } else if (p[i] == '^') {
                    while (w && p[w-1] == ' ') { --w; ++removed; }
                    while (w && p[w-1] != ' ') { --w; ++removed; }
                } else p[w++] = p[i];
            }
            return (int32_t)((removed << 8) | w);
            """,
            write_cases(
                (0, b""), (0, b"<^"), (0, b"abc<d"), (0, b"ab cd  ^!"), (0, b"a   ^b^^"), (0, b" ab^"), (3, b"a\0b<c")
            ),
            b"ab c<^",
            stage=3,
            skills=("nested-loops", "buffer-writes", "bounds", "packed-output"),
        ),
        Item(
            "q32",
            "coalesce_timestamp_deltas",
            "records",
            "write",
            """
            unsigned time = 0, sum = 0, groups = 0;
            for (size_t i = 0; i < n; i += 2) {
                if (n-i < 2) return -(int32_t)(i+1);
                unsigned t = p[i], v = p[i+1];
                if (groups && t < time) return -(int32_t)(i+101);
                if (!groups || t != time) { ++groups; time = t; sum = 0; }
                sum += v;
                if (sum > (x & 255)) sum = x & 255;
                p[2*groups-2] = (uint8_t)time;
                p[2*groups-1] = (uint8_t)sum;
            }
            return (int32_t)(groups * 2);
            """,
            write_cases(
                (7, []),
                (7, [2, 3, 2, 6, 4, 1]),
                (255, [1, 255, 1, 2]),
                (0, [0, 255]),
                (7, [2, 1, 2, 5, 1, 9]),
                (7, [2, 1, 2, 5, 9]),
                (7, [0]),
                (7, [1, 7, 2, 9, 3, 0]),
            ),
            stage=3,
            skills=("saturation", "ordering", "buffer-writes", "error-contract"),
        ),
        Item(
            "q33",
            "round_robin_dispatch",
            "state-machines",
            "read",
            """
            unsigned backlog[4] = {0,0,0,0}, cursor = 0, served = 0, dropped = 0;
            for (size_t i = 0; i < n; ++i) {
                unsigned e = p[i], slot = e & 3, add = (e >> 2) & 7;
                backlog[slot] += add;
                if (backlog[slot] > 9) { dropped += backlog[slot] - 9; backlog[slot] = 9; }
                if (e & 128) {
                    unsigned quota = 1 + ((e >> 5) & 3);
                    for (unsigned j = 0; j < 4 && quota; ++j) {
                        unsigned k = (cursor + j) & 3, take = backlog[k];
                        if (take > quota) take = quota;
                        backlog[k] -= take; quota -= take; served += take;
                    }
                    cursor = (cursor + 1) & 3;
                }
            }
            return (int32_t)((dropped << 16) | (served << 7) | (backlog[0] * 10 + backlog[1]));
            """,
            read_cases(
                [],
                [28],
                [28, 28],
                [28, 28, 128],
                [8, 9, 130, 130],
                [1, 1, 224],
                [8, 9, 224, 128],
                [31] * 8 + [224] * 8,
                [255] * 64,
            ),
            stage=4,
            skills=("saturation", "indirect-indexing", "nested-loops", "state-machine"),
        ),
        Item(
            "q34",
            "paint_strip_spans",
            "records",
            "write",
            """
            unsigned width = 1 + (x & 15);
            uint8_t cells[16] = {0};
            size_t i = 0;
            while (i < n && p[i] != 255) {
                if (n-i < 3) return -(int32_t)(i+1);
                unsigned from = p[i], count = p[i+1] & 31, ink = p[i+2];
                if (from >= width || count > width-from) return -(int32_t)(i+101);
                for (unsigned j = 0; j < count; ++j) {
                    if (p[i+1] & 128) cells[from+j] ^= (uint8_t)ink;
                    else cells[from+j] = (uint8_t)ink;
                }
                i += 3;
            }
            if (n < width) return -200;
            unsigned total = 0;
            for (unsigned j = 0; j < width; ++j) { p[j] = cells[j]; total += cells[j]; }
            return (int32_t)total;
            """,
            write_cases(
                (0, []),
                (0, [255]),
                (3, [255, 9, 9, 9]),
                (3, [0, 3, 5, 1, 130, 3, 255]),
                (3, [0, 1, 9, 3, 2, 4]),
                (3, [3, 0, 99, 255]),
                (3, [255]),
                (1, [0, 1, 2, 0]),
                (15, [0, 16, 255, 255] + [7] * 12),
            ),
            stage=4,
            skills=("nested-loops", "indirect-indexing", "error-contract", "buffer-writes"),
        ),
        Item(
            "q35",
            "indented_outline_extent",
            "text",
            "read",
            r"""
            unsigned path[5] = {0}, level = 0, rows = 0, best = 0;
            size_t i = 0;
            while (i < n) {
                unsigned depth = 0;
                while (i < n && p[i] == '>') { ++i; ++depth; }
                size_t begin = i;
                while (i < n && p[i] != '\n') ++i;
                unsigned len = (unsigned)(i - begin);
                if (i < n) ++i;
                if (!len && !depth) continue;
                if (!len || depth > 4 || depth > (rows ? level + 1 : 0)) return -(int32_t)(rows+1);
                path[depth] = len + (depth ? path[depth-1] + 1 : 0);
                if (path[depth] > best) best = path[depth];
                level = depth; ++rows;
            }
            return (int32_t)((best << 8) | rows);
            """,
            read_cases(
                b"",
                b"\n\n",
                b">bad",
                b"a\n>>b",
                b"a\n>b\n>>cd\n>e\nf",
                b"a\n>\n",
                b"a\n>b\n>>c\n>>>d\n>>>>e\n>>>>>f",
                b"a\n\n>b\n",
                b"ab\n>x\n>yy\nz",
            ),
            b">abc\n",
            stage=4,
            skills=("nested-loops", "indirect-indexing", "state-machine", "error-contract"),
        ),
    ]
