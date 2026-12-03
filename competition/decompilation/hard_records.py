"""Nested toy records and stateful text transforms for the harder development set."""

from corpus import Item, read_cases, write_cases


def items() -> list[Item]:
    return [
        Item(
            "h09",
            "nested_tiles",
            "records",
            "read",
            """
            size_t end[4];
            end[0] = n;
            size_t pos = 0;
            unsigned depth = 0, total = 0;
            while (pos < n) {
                while (depth && pos == end[depth]) depth--;
                unsigned header = p[pos++];
                size_t count = header & 31u;
                unsigned mode = header >> 6;
                if (count > end[depth] - pos) return -(int32_t)(100 + pos);
                if (mode == 2) {
                    if (depth == 3) return -(int32_t)(200 + pos);
                    end[++depth] = pos + count;
                    continue;
                }
                if (mode == 3) return -(int32_t)(300 + pos);
                for (size_t i = 0; i < count; i++) {
                    if (mode == 0) total += p[pos + i] * (depth + 1);
                    else total ^= (unsigned)p[pos + i] << ((i + depth) % 5);
                }
                pos += count;
            }
            return (int32_t)total;
            """,
            read_cases(
                b"",
                b"\x00",
                b"\x80\x01A",
                b"\x83\x02ab\x41z",
                b"\x84\x83\x02ab",
                b"\x85\x84\x83\x02ab\x02cd",
                b"\x84\x83\x82\x81\x00",
                b"\x02ok\x82\x02xy",
                b"\x01!\xc0",
                b"\x43abc",
            ),
            stage=4,
            skills=("bounds", "state-machine", "error-contract", "nested-loops"),
        ),
        Item(
            "h10",
            "quoted_columns",
            "text",
            "read",
            """
            unsigned field = 0, width = 0, score = 0;
            int quoted = 0, closed = 0;
            for (size_t i = 0; i < n; ++i) {
                unsigned c = p[i];
                if (quoted) {
                    if (c != 34) { width++; continue; }
                    if (i + 1 < n && p[i+1] == 34) { width++; i++; continue; }
                    quoted = 0; closed = 1;
                } else if (c == ',' || c == ';') {
                    score += (field + 1) * width;
                    field = c == ';' ? 0 : field + 1;
                    width = 0; closed = 0;
                } else if (c == 34 && width == 0 && !closed) {
                    quoted = 1;
                } else if (closed || c == 34) {
                    return -(int32_t)(i + 2);
                } else {
                    width++;
                }
            }
            if (quoted) return -1;
            return (int32_t)(score + (field + 1) * width);
            """,
            read_cases(
                b"",
                b",;",
                b"a,bb;ccc,d",
                b'"a,b","c;d"',
                b'""',
                b'""""',
                b'"""',
                b'"a""b";x',
                b'a,b"c',
                b'a,"x"!z',
                b'a,"x',
                b'a,;,"y"',
            ),
            b'ab,;"',
            stage=3,
            skills=("state-machine", "error-contract", "early-exit"),
        ),
        Item(
            "h11",
            "dated_measurements",
            "records",
            "read",
            """
            unsigned cursor = 0, best = 0, tie = 0, seen = 0;
            for (size_t i = 0; i < n;) {
                unsigned tag = p[i++], delta = tag & 63;
                if (tag & 128) {
                    if (i == n) return -(int32_t)(100 + i);
                    delta = (delta << 8) | p[i++];
                }
                if (tag & 64) {
                    if (delta > cursor) return -(int32_t)(200 + i);
                    cursor -= delta;
                } else cursor += delta;
                if (i == n) return -(int32_t)(300 + i);
                unsigned reading = p[i++];
                if (!seen || reading > best || (reading == best && cursor < tie)) {
                    seen = 1; best = reading; tie = cursor;
                }
            }
            return seen ? (int32_t)((best << 16) | (tie & 65535)) : -1;
            """,
            read_cases(
                b"",
                b"\x00\x00",
                bytes([4, 8, 1, 10, 66, 10, 0, 9]),
                bytes([130, 4, 11, 194, 4, 11]),
                bytes([4, 9, 68, 9]),
                bytes([4, 9, 69, 9]),
                bytes([4, 9, 128]),
                bytes([4, 9, 128, 1]),
                bytes([4, 9, 0]),
                bytes([0xBF, 255, 255]) * 6,
            ),
            stage=3,
            skills=("state-machine", "tie-breaking", "error-contract"),
        ),
        Item(
            "h12",
            "grouped_decimal",
            "text",
            "read",
            """
            unsigned total = 0, value = 0, digits = 0, groups = 0;
            int negative = 0, at_start = 1;
            for (size_t i = 0; i <= n; i++) {
                unsigned c = i == n ? ';' : p[i];
                if (c == ';') {
                    if (!digits || (groups && digits != 3)) return -(int32_t)(i + 1);
                    total = (total + (negative ? 10007u - value : value)) % 10007u;
                    negative = 0; at_start = 1; groups = digits = value = 0;
                } else if (at_start && (c == '-' || c == '+')) {
                    negative = c == '-'; at_start = 0;
                } else if (c == ',') {
                    if (!digits || digits > 3 || (groups && digits != 3)) return -(int32_t)(i + 1);
                    groups++; digits = 0;
                } else if (c >= '0' && c <= '9') {
                    value = (10u * value + c - '0') % 10007u;
                    digits++; at_start = 0;
                } else return -(int32_t)(i + 1);
            }
            return (int32_t)total;
            """,
            read_cases(
                b"",
                b"0",
                b"-1;+2",
                b"-0,001;12,345;+777",
                b"1,234,567",
                b"12345",
                b"1234,567",
                b"1,2",
                b"1,23,456",
                b"9,876;-1,000;0",
                b"12;",
                b"-,123",
                b"10007;9999999",
                b"+1;2x",
                b";",
                b"-",
            ),
            b"00123+-,;9",
            stage=3,
            skills=("state-machine", "signedness", "error-contract"),
        ),
        Item(
            "h13",
            "staged_plane_decoder",
            "records",
            "write",
            """
            size_t r = 0, w = 0;
            unsigned prev = x & 255;
            while (r < n) {
                unsigned h = p[r++], k = h & 15, mode = h >> 4;
                if (k > n - r || mode > 2) return -(int32_t)(r + 1);
                for (unsigned i = 0; i < k; i++) {
                    unsigned v = p[r++];
                    if (mode == 0) prev = v;
                    else if (mode == 1) prev = (prev + v) & 255;
                    else {
                        if (v > 15) return -(int32_t)(100 + r);
                        prev = (prev & 240) | ((prev ^ v) & 15);
                    }
                    if (prev != (x >> 8 & 255)) p[w++] = (uint8_t)prev;
                }
            }
            return (int32_t)w;
            """,
            write_cases(
                (0, b""),
                (0x802, bytes([3, 8, 7, 0, 18, 255, 3, 34, 5, 10])),
                (0xFF, bytes([19, 1, 255, 1])),
                (0x11, bytes([35, 1, 15, 16])),
                (3, bytes([2, 4, 8, 18, 1])),
                (0, bytes([2, 0, 5, 48])),
                (0, b"\x00\x10\x20"),
                (0x101, bytes([19, 0, 1, 255])),
            ),
            stage=4,
            skills=("state-machine", "buffer-writes", "error-contract"),
        ),
        Item(
            "h14",
            "folded_label",
            "text",
            "write",
            r"""
            size_t w = 0;
            int quoted = 0, pending = 0;
            for (size_t i = 0; i < n; i++) {
                unsigned c = p[i];
                if (c == 39) { quoted = !quoted; continue; }
                if (c == 92) {
                    if (++i == n) return -(int32_t)(i + 1);
                    c = p[i];
                } else if (!quoted && (c == ' ' || c == 9)) {
                    pending = w != 0; continue;
                } else if (!quoted && c >= 'A' && c <= 'Z' && (x & 1)) {
                    c += 32;
                }
                if (pending) p[w++] = (x & 2) ? '-' : ' ';
                pending = 0;
                p[w++] = (uint8_t)c;
            }
            return quoted ? -(int32_t)(n + 2) : (int32_t)w;
            """,
            write_cases(
                (0, b""),
                (0, b"  A\t B  "),
                (1, b"A  'B  C' D"),
                (3, b"A\t'' \tB"),
                (2, rb" A\ B"),
                (1, b"abc  \\"),
                (3, b"  A 'foo"),
                (3, b"'\\'' XYZ"),
                (1, b"\xff'A'X"),
                (3, b"   "),
                (0, b"'hello' world"),
            ),
            b"ABxyz  '\\\t",
            stage=3,
            skills=("state-machine", "buffer-writes", "error-contract"),
        ),
        Item(
            "h15",
            "interval_normalization",
            "records",
            "write",
            """
            size_t w = 0;
            unsigned lo = 0, hi = 0, active = 0;
            for (size_t i = 0; i < n; i += 2) {
                if (i + 1 == n) return -(int32_t)(i + 1);
                unsigned a = p[i], b = p[i + 1];
                if (a > b || (active && a < lo)) return -(int32_t)(100 + i);
                if (active && a <= hi + (x & 7)) {
                    if (b > hi) hi = b;
                } else {
                    if (active) { p[w++] = (uint8_t)lo; p[w++] = (uint8_t)hi; }
                    lo = a; hi = b; active = 1;
                }
            }
            if (active) { p[w++] = (uint8_t)lo; p[w++] = (uint8_t)hi; }
            return (int32_t)(w / 2);
            """,
            write_cases(
                (0, b""),
                (0, bytes([0, 1, 1, 3, 3, 3, 6, 8])),
                (2, bytes([1, 4, 6, 9, 10, 12])),
                (1, bytes([0, 4, 3, 3, 6, 7, 9, 12, 3, 6])),
                (0, bytes([0, 4, 7, 9, 50])),
                (0, bytes([9, 8])),
                (7, bytes([245, 255, 254, 255])),
                (0, bytes([0, 0, 2, 2, 4, 4])),
            ),
            stage=3,
            skills=("ordering", "buffer-writes", "error-contract"),
        ),
        Item(
            "h16",
            "row_dictionary",
            "records",
            "write",
            """
            uint8_t slot[4];
            unsigned valid = 0;
            size_t w = 0, i = 0;
            while (i < n) {
                unsigned header = p[i++], k = header & 3u, mode = header >> 6;
                if (mode == 0) {
                    if (i == n) return -(int32_t)(i + 1);
                    slot[k] = p[i++]; valid |= 1u << k;
                } else if (mode == 1) {
                    valid &= ~(1u << k);
                } else {
                    if (!(valid & (1u << k))) return -(int32_t)(100 + i);
                    unsigned delta = (header >> 2) & 15;
                    unsigned v = mode == 2 ? slot[k] + delta : slot[k] - delta;
                    slot[k] = (uint8_t)v;
                    p[w++] = (uint8_t)(v ^ x);
                }
            }
            return (int32_t)((valid << 8) | w);
            """,
            write_cases(
                (0, b""),
                (0, bytes([0, 255, 132, 196, 64])),
                (0xA5, bytes([1, 5, 2, 9, 137, 194, 65, 130])),
                (7, bytes([0, 20, 128, 64, 128])),
                (0, bytes([1, 1, 129, 0])),
                (0, bytes([0, 1, 0, 7, 188])),
                (0xFF, bytes([3, 0, 255, 131, 67, 67])),
                (5, bytes([64, 65, 66, 67])),
                (2, bytes([129])),
            ),
            stage=3,
            skills=("indirect-indexing", "state-machine", "buffer-writes"),
        ),
    ]
