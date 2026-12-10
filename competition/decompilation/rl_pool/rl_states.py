"""Stage 3-5 state-machine decompilation training functions (r157-r181)."""

from corpus import Item, read_cases, scalar_cases, write_cases


def items() -> list[Item]:
    rows: list[Item] = []

    def add(
        number: int, stage: int, name: str, kind: str, skills: str, body: str, cases, alphabet: bytes = b""
    ) -> None:
        rows.append(
            Item(
                f"r{number:03d}",
                name,
                "state-machines",
                kind,
                body,
                cases,
                alphabet=alphabet,
                stage=stage,
                skills=tuple(skills.split()),
            )
        )

    # --- Stage 3 (8 functions: r157-r164) ---

    add(
        157,
        3,
        "slip_frame_payload_len",
        "read",
        "state-machine bounds error-contract early-exit",
        """
        size_t i = 0;
        while (i < n && p[i] == 0xC0u) i++;
        if (i == n) return -1;
        int escaped = 0;
        int32_t decoded = 0;
        for (; i < n; i++) {
            uint8_t b = p[i];
            if (escaped) {
                if (b != 0xDCu && b != 0xDDu) return -3;
                decoded++;
                escaped = 0;
            } else if (b == 0xC0u) {
                return decoded;
            } else if (b == 0xDBu) {
                escaped = 1;
            } else {
                decoded++;
            }
        }
        return escaped ? -2 : -4;
        """,
        read_cases(
            b"",
            b"\xc0\xc0",
            b"\xc0abc\xc0",
            b"\xc0a\xdb\xdc\xdb\xddz\xc0",
            b"xy\xdb\x01\xc0",
            b"\xc0abc\xdb",
            b"\xc0abc",
            b"hi\xc0ignored",
        ),
        bytes([0xC0, 0xDB, 0xDC, 0xDD, 0x41, 0x42, 0x00]),
    )

    add(
        158,
        3,
        "debounce_button_trace",
        "write",
        "state-machine buffer-writes loop-state bounds",
        """
        uint32_t need = (x & 7u) + 2u;
        uint8_t stable = 0;
        uint32_t streak = 0;
        int32_t flips = 0;
        for (size_t i = 0; i < n; i++) {
            uint8_t raw = p[i] != 0 ? 1u : 0u;
            if (raw != stable) {
                streak++;
                if (streak >= need) {
                    stable = raw;
                    streak = 0;
                    flips++;
                }
            } else {
                streak = 0;
            }
            p[i] = stable;
        }
        return flips;
        """,
        write_cases(
            (0, b""),
            (0, b"\x01\x01\x00\x00"),
            (1, b"\x01\x01\x00\x01\x01\x01\x00\x00\x00"),
            (0, b"\x01\x00\x01\x00\x01\x01\x00\x00\x05\x09"),
            (3, b"\xff\xff\xff\xff\xff\x00\x00\x00\x00\x00"),
            (2, b"\x00\x00\x01\x01\x01\x01\x00\x01\x00\x00\x00\x00"),
        ),
        b"\x00\x01\x02",
    )

    add(
        159,
        3,
        "quoted_ini_kv_fsm",
        "read",
        "state-machine bounds error-contract packed-output",
        """
        int st = 0;
        uint32_t klen = 0u;
        uint32_t vlen = 0u;
        int esc = 0;
        for (size_t i = 0u; i < n; i++) {
            uint8_t c = p[i];
            if (st == 0) {
                if (c == ' ' || c == '\\t') continue;
                int ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
                if (!ok) return -1;
                klen = 1u;
                st = 1;
            } else if (st == 1) {
                int ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
                if (ok) klen++;
                else if (c == '=') st = 3;
                else if (c == ' ' || c == '\\t') st = 2;
                else return -2;
            } else if (st == 2) {
                if (c == ' ' || c == '\\t') continue;
                if (c == '=') st = 3;
                else return -3;
            } else if (st == 3) {
                if (c == ' ' || c == '\\t') continue;
                if (c == '"') st = 5;
                else if (c == '#' || c == ';') { st = 6; break; }
                else { vlen = 1u; st = 4; }
            } else if (st == 4) {
                if (c == '#' || c == ';') { st = 6; break; }
                if (c != ' ' && c != '\\t') vlen++;
            } else if (st == 5) {
                if (esc) { esc = 0; vlen++; }
                else if (c == '\\\\') esc = 1;
                else if (c == '"') st = 6;
                else vlen++;
            } else {
                if (c == '#' || c == ';') break;
                if (c != ' ' && c != '\\t') return -4;
            }
        }
        if (st == 0) return -1;
        if (st == 1 || st == 2) return -3;
        if (st == 5) return -4;
        return (int32_t)((klen << 8) | (vlen & 0xFFu));
        """,
        read_cases(
            b"",
            b"   ",
            b"host = 127.0.0.1 # local",
            b'key="hello \\"world\\"" ; ok',
            b"bad-key=1",
            b"nokey",
            b'k="unclosed',
            b'k="a" trailing',
            b"empty_val = ; comment",
        ),
        b'ab0_= "#;\\ ',
    )

    add(
        160,
        3,
        "strip_slash_comments_inplace",
        "write",
        "state-machine buffer-writes loop-state error-contract",
        """
        int stop_hash = (x & 1u) != 0;
        int st = 0;
        size_t out = 0;
        for (size_t i = 0; i < n; i++) {
            uint8_t c = p[i];
            if (st == 0) {
                if (stop_hash && c == '#') break;
                if (c == '/') st = 1;
                else p[out++] = c;
            } else if (st == 1) {
                if (c == '*') st = 2;
                else if (c == '/') st = 4;
                else if (stop_hash && c == '#') {
                    p[out++] = '/';
                    st = 0;
                    break;
                } else {
                    p[out++] = '/';
                    if (c == '/') st = 1;
                    else {
                        p[out++] = c;
                        st = 0;
                    }
                }
            } else if (st == 2) {
                if (c == '*') st = 3;
            } else if (st == 3) {
                if (c == '/') st = 0;
                else if (c != '*') st = 2;
            } else {
                if (c == '\\n') {
                    p[out++] = c;
                    st = 0;
                }
            }
        }
        if (st == 1) p[out++] = '/';
        if (st == 2 || st == 3) return -1;
        return (int32_t)out;
        """,
        write_cases(
            (0, b""),
            (0, b"a/*bc*/d"),
            (0, b"x//note\ny"),
            (0, b"a/*unclosed"),
            (0, b"a/***/b/"),
            (1, b"ab#cd/*ef*/"),
            (0, b"ab#cd/*ef*/"),
            (1, b"x/#y"),
        ),
        b"ab/*#\n/",
    )

    add(
        161,
        3,
        "csv_quoted_field_counter",
        "read",
        "state-machine bounds error-contract loop-state",
        """
        if (n == 0) return 0;
        int st = 0;
        int32_t fields = 1;
        for (size_t i = 0; i < n; i++) {
            uint8_t c = p[i];
            if (st == 0) {
                if (c == '"') st = 2;
                else if (c == ',') fields++;
                else st = 1;
            } else if (st == 1) {
                if (c == ',') {
                    fields++;
                    st = 0;
                } else if (c == '"') {
                    return -1;
                }
            } else if (st == 2) {
                if (c == '"') st = 3;
            } else {
                if (c == '"') st = 2;
                else if (c == ',') {
                    fields++;
                    st = 0;
                } else {
                    return -2;
                }
            }
        }
        if (st == 2) return -3;
        return fields;
        """,
        read_cases(
            b"",
            b"a,b,c",
            b'"a,b","c""d",e',
            b'a"b,c',
            b'"ab"x,c',
            b'"unclosed,field',
            b",,,",
            b'""',
        ),
        b'ab," ',
    )

    add(
        162,
        3,
        "leaky_bucket_admit_mask",
        "write",
        "state-machine buffer-writes saturation bit-fields",
        """
        uint32_t cap = (x & 63u) + 16u;
        uint32_t drain = ((x >> 6) & 15u) + 1u;
        uint32_t level = 0;
        int32_t admitted = 0;
        for (size_t i = 0; i < n; i++) {
            level = level > drain ? level - drain : 0u;
            uint32_t cost = p[i];
            if (level + cost <= cap) {
                level += cost;
                p[i] = 1u;
                admitted++;
            } else {
                p[i] = 0u;
            }
        }
        return admitted;
        """,
        write_cases(
            (0, b""),
            (0, bytes([10, 10, 10, 10])),
            (0x40, bytes([8, 8, 8, 8, 8])),
            (0x0F, bytes([30, 5, 5, 30, 1])),
            (0x1FF, bytes([255, 20, 20, 15, 15])),
            (0, bytes([16, 1, 1, 1, 16])),
        ),
        bytes([1, 4, 8, 12, 16, 24, 40]),
    )

    add(
        163,
        3,
        "combo_lock_fsm_steps",
        "scalar",
        "state-machine bit-fields loop-state early-exit",
        """
        uint32_t max_err = ((y >> 8) & 3u) + 1u;
        uint32_t st = 0;
        uint32_t errs = 0;
        for (uint32_t step = 0; step < 16u; step++) {
            uint32_t sym = (x >> (step * 2u)) & 3u;
            uint32_t expect = (y >> (st * 2u)) & 3u;
            if (sym == expect) {
                st++;
                errs = 0;
                if (st == 4u) return (int32_t)(step + 1u);
            } else {
                errs++;
                if (errs >= max_err) return -(int32_t)(step + 1u);
                st = (sym == (y & 3u)) ? 1u : 0u;
            }
        }
        return 0;
        """,
        scalar_cases(
            (0x000000E4, 0x000000E4),
            (0x0000E400, 0x000003E4),
            (0xFFFFFFFF, 0x00000000),
            (0x55555555, 0x00000100),
            (0x00000390, 0x000002E4),
            (0x12345678, 0x00000321),
        ),
    )

    add(
        164,
        3,
        "cooldown_trigger_gate",
        "write",
        "state-machine buffer-writes packed-output bounds",
        """
        uint8_t hi = (uint8_t)(x & 255u);
        uint32_t cool = ((x >> 8) & 7u) + 1u;
        uint8_t rearm = (uint8_t)((x >> 11) & 255u);
        if (rearm > hi) rearm = hi;
        uint32_t timer = 0u;
        int ready = 1;
        uint32_t fired = 0u;
        uint32_t blocked = 0u;
        for (size_t i = 0; i < n; i++) {
            uint8_t v = p[i];
            if (timer > 0u) {
                timer--;
                if (v >= hi) blocked++;
                p[i] = 0u;
            } else if (!ready) {
                if (v <= rearm) {
                    ready = 1;
                    p[i] = 1u;
                } else {
                    if (v >= hi) blocked++;
                    p[i] = 3u;
                }
            } else if (v >= hi) {
                fired++;
                timer = cool;
                ready = 0;
                p[i] = 2u;
            } else {
                p[i] = 1u;
            }
        }
        return (int32_t)((fired << 8) | (blocked & 0xFFu));
        """,
        write_cases(
            (10, b""),
            (0x00280A, bytes([5, 10, 20, 20, 4, 10, 5])),
            (0x00020A, bytes([10, 10, 0, 10, 10, 0, 10])),
            (0x03FAFF, bytes([0, 254, 255, 255, 1, 255])),
            (0x000700, bytes([0, 0, 0, 0, 0, 0, 0, 0, 0, 0])),
            (0x014132, bytes([49, 50, 51, 30, 52, 20, 50])),
        ),
        bytes([0, 4, 10, 25, 50, 100, 255]),
    )

    # --- Stage 4 (10 functions: r165-r174) ---

    add(
        165,
        4,
        "slip_unstuff_inplace",
        "write",
        "state-machine buffer-writes error-contract packed-output",
        """
        int req_lead = (x & 1u) != 0;
        int want_csum = (x & 2u) != 0;
        size_t i = 0;
        if (req_lead) {
            if (n == 0 || p[0] != 0xC0u) return -1;
            while (i < n && p[i] == 0xC0u) i++;
        } else {
            while (i < n && p[i] == 0xC0u) i++;
        }
        if (i == n) return -1;
        size_t out = 0;
        uint8_t csum = 0;
        int esc = 0;
        for (; i < n; i++) {
            uint8_t b = p[i];
            if (esc) {
                uint8_t val;
                if (b == 0xDCu) val = 0xC0u;
                else if (b == 0xDDu) val = 0xDBu;
                else return -2;
                p[out++] = val;
                csum ^= val;
                esc = 0;
            } else if (b == 0xC0u) {
                if (want_csum) return (int32_t)(((uint32_t)out << 8) | csum);
                return (int32_t)out;
            } else if (b == 0xDBu) {
                esc = 1;
            } else {
                p[out++] = b;
                csum ^= b;
            }
        }
        return esc ? -3 : -4;
        """,
        write_cases(
            (0, b""),
            (1, b"abc\xc0"),
            (1, b"\xc0ab\xdb\xdc\xdb\xdd\xc0"),
            (2, b"\xc0\x01\x02\xdb\xdc\xc0"),
            (3, b"\xc0\xc0\x55\xdb\xdd\xc0tail"),
            (0, b"a\xdb\x05\xc0"),
            (0, b"a\xdb"),
            (0, b"ab"),
        ),
        bytes([0xC0, 0xDB, 0xDC, 0xDD, 0x01, 0x55, 0xAA]),
    )

    add(
        166,
        4,
        "cobs_decode_inplace",
        "write",
        "state-machine buffer-writes bounds error-contract",
        """
        int stop_zero = (x & 1u) != 0;
        if (n == 0) return 0;
        size_t pos = 0;
        size_t out = 0;
        while (pos < n) {
            uint8_t code = p[pos++];
            if (code == 0u) {
                if (stop_zero) break;
                return -1;
            }
            size_t count = (size_t)code - 1u;
            if (count > n - pos) return -2;
            for (size_t k = 0; k < count; k++) {
                uint8_t b = p[pos++];
                if (b == 0u) return -3;
                p[out++] = b;
            }
            if (code < 0xFFu && pos < n && !(stop_zero && p[pos] == 0u)) {
                p[out++] = 0u;
            }
        }
        return (int32_t)out;
        """,
        write_cases(
            (0, b""),
            (0, bytes([1, 1])),
            (1, bytes([3, 11, 22, 2, 33, 0, 99])),
            (0, bytes([3, 11, 22, 0])),
            (0, bytes([4, 11, 22])),
            (0, bytes([3, 11, 0, 22])),
            (1, bytes([2, 65, 1, 2, 66, 0])),
            (0, bytes([1, 2, 7, 1, 3, 8, 9])),
        ),
        bytes([0, 1, 2, 3, 4, 11, 22, 33]),
    )

    add(
        167,
        4,
        "hdlc_frame_validator",
        "read",
        "state-machine bit-fields error-contract loop-state",
        """
        int in_frame = 0;
        int esc = 0;
        uint32_t flen = 0;
        uint32_t sum = 0;
        uint8_t last = 0;
        int32_t total_payload = 0;
        for (size_t i = 0; i < n; i++) {
            uint8_t b = p[i];
            if (b == 0x7Eu) {
                if (esc) return -2;
                if (in_frame && flen > 0u) {
                    if (flen < 2u) return -4;
                    uint8_t expect = (uint8_t)((sum - last) & 0xFFu);
                    if (expect != last) return -5;
                    total_payload += (int32_t)(flen - 1u);
                }
                in_frame = 1;
                flen = 0;
                sum = 0;
                last = 0;
            } else if (in_frame) {
                if (esc) {
                    b ^= 0x20u;
                    esc = 0;
                } else if (b == 0x7Du) {
                    esc = 1;
                    continue;
                }
                sum += b;
                last = b;
                flen++;
            }
        }
        if (esc) return -3;
        if (in_frame && flen > 0u) return -1;
        return total_payload;
        """,
        read_cases(
            b"",
            b"\x7e\x7e",
            bytes([0x7E, 0x10, 0x20, 0x30, 0x7E]),
            bytes([0x7E, 0x7D, 0x5E, 0x01, 0x7F, 0x7E, 0x05, 0x05, 0x7E]),
            bytes([0x7E, 0x10, 0x7E]),
            bytes([0x7E, 0x10, 0x20, 0x31, 0x7E]),
            bytes([0x7E, 0x7D, 0x7E]),
            bytes([0x7E, 0x10, 0x10]),
            bytes([0x7E, 0x10, 0x7D]),
        ),
        bytes([0x7E, 0x7D, 0x5E, 0x5D, 0x01, 0x02, 0x03]),
    )

    add(
        168,
        4,
        "bracket_match_typed",
        "read",
        "state-machine bounds error-contract indirect-indexing",
        """
        uint8_t stk[16];
        size_t sp = 0;
        uint32_t max_d = 0;
        uint32_t pairs = 0;
        int in_sq = 0;
        int esc = 0;
        for (size_t i = 0; i < n; i++) {
            uint8_t c = p[i];
            if (in_sq) {
                if (esc) esc = 0;
                else if (c == '\\\\') esc = 1;
                else if (c == '\\'') in_sq = 0;
                continue;
            }
            if (c == '\\'') {
                in_sq = 1;
            } else if (c == '(' || c == '[' || c == '{') {
                if (sp >= 16u) return -4;
                stk[sp++] = c;
                if (sp > max_d) max_d = (uint32_t)sp;
            } else if (c == ')' || c == ']' || c == '}') {
                if (sp == 0u) return -1;
                uint8_t top = stk[--sp];
                int ok = (top == '(' && c == ')') || (top == '[' && c == ']') || (top == '{' && c == '}');
                if (!ok) return -2;
                pairs++;
            }
        }
        if (in_sq) return -5;
        if (sp != 0u) return -3;
        return (int32_t)((max_d << 8) | pairs);
        """,
        read_cases(
            b"",
            b"([{}])",
            b"('])'[{a}])",
            b"('a\\'b')",
            b")",
            b"([)]",
            b"(((",
            b"(((((((((((((((((",
            b"('unclosed",
        ),
        b"()[]{}'\\a",
    )

    add(
        169,
        4,
        "token_bucket_shaper_trace",
        "write",
        "state-machine buffer-writes saturation packed-output",
        """
        uint32_t cap = (x & 31u) + 8u;
        uint32_t refill = ((x >> 5) & 7u) + 1u;
        uint32_t tokens = (x >> 8) & 31u;
        if (tokens > cap) tokens = cap;
        uint32_t ok = 0;
        uint32_t streak = 0;
        uint32_t max_streak = 0;
        for (size_t i = 0; i < n; i++) {
            tokens += refill;
            if (tokens > cap) tokens = cap;
            uint32_t cost = p[i];
            if (tokens >= cost) {
                tokens -= cost;
                ok++;
                streak = 0;
                p[i] = (uint8_t)tokens;
            } else {
                streak++;
                if (streak > max_streak) max_streak = streak;
                p[i] = 0xFFu;
            }
        }
        return (int32_t)((ok << 8) | max_streak);
        """,
        write_cases(
            (0, b""),
            (0x0420, bytes([5, 5, 5, 5])),
            (0x0000, bytes([2, 20, 20, 2, 1])),
            (0x0A45, bytes([10, 10, 10, 10, 10])),
            (0x00E8, bytes([8, 8, 8, 8, 8])),
            (0x0100, bytes([50, 50, 50, 1])),
        ),
        bytes([1, 2, 4, 8, 12, 20, 40]),
    )

    add(
        170,
        4,
        "tcp_handshake_trace_fsm",
        "write",
        "state-machine buffer-writes error-contract packed-output",
        """
        uint32_t st = (x & 1u) ? 1u : 0u;
        uint32_t est = 0;
        for (size_t i = 0; i < n; i++) {
            uint8_t ev = p[i];
            uint32_t next = 99u;
            if (st == 0u) {
                if (ev == 1u) next = 2u;
                else if (ev == 2u) next = 1u;
            } else if (st == 1u) {
                if (ev == 3u) next = 3u;
                else if (ev == 6u) next = 0u;
            } else if (st == 2u) {
                if (ev == 4u) next = 4u;
                else if (ev == 3u) next = 3u;
                else if (ev == 6u) next = 0u;
            } else if (st == 3u) {
                if (ev == 5u) next = 4u;
                else if (ev == 6u) next = 5u;
            } else if (st == 4u) {
                if (ev == 6u) next = 5u;
                else if (ev == 7u) next = 6u;
            } else if (st == 5u) {
                if (ev == 7u) next = 7u;
                else if (ev == 5u) next = 5u;
            } else if (st == 6u) {
                if (ev == 6u) next = 7u;
            } else if (st == 7u) {
                if (ev == 8u) next = 0u;
            }
            if (next == 99u) {
                p[i] = 0xEEu;
                return -(int32_t)(i + 1u);
            }
            if (next == 4u && st != 4u) est++;
            st = next;
            p[i] = (uint8_t)st;
        }
        return (int32_t)((st << 8) | est);
        """,
        write_cases(
            (0, b""),
            (0, bytes([1, 4, 6, 7, 8])),
            (1, bytes([3, 5, 7, 6, 8, 1, 4])),
            (0, bytes([2, 3, 5, 6, 5, 7, 8])),
            (0, bytes([5])),
            (1, bytes([3, 4])),
            (0, bytes([1, 3, 6, 7, 8])),
        ),
        bytes([1, 2, 3, 4, 5, 6, 7, 8]),
    )

    add(
        171,
        4,
        "utf8_sequence_validator",
        "read",
        "state-machine bit-fields error-contract bounds",
        """
        int need = 0;
        uint8_t lo = 0x80u;
        uint8_t hi = 0xBFu;
        int32_t cps = 0;
        for (size_t i = 0; i < n; i++) {
            uint8_t b = p[i];
            if (need == 0) {
                if (b < 0x80u) {
                    cps++;
                } else if (b >= 0xC2u && b <= 0xDFu) {
                    need = 1;
                    lo = 0x80u;
                    hi = 0xBFu;
                } else if (b >= 0xE0u && b <= 0xEFu) {
                    need = 2;
                    lo = (b == 0xE0u) ? 0xA0u : 0x80u;
                    hi = (b == 0xEDu) ? 0x9Fu : 0xBFu;
                } else if (b >= 0xF0u && b <= 0xF4u) {
                    need = 3;
                    lo = (b == 0xF0u) ? 0x90u : 0x80u;
                    hi = (b == 0xF4u) ? 0x8Fu : 0xBFu;
                } else {
                    return -1;
                }
            } else {
                if (b < lo || b > hi) return -2;
                lo = 0x80u;
                hi = 0xBFu;
                need--;
                if (need == 0) cps++;
            }
        }
        return need != 0 ? -3 : cps;
        """,
        read_cases(
            b"",
            b"hello",
            bytes([0xC2, 0xA2, 0xE2, 0x82, 0xAC, 0xF0, 0x9F, 0x98, 0x80]),
            bytes([0xC0, 0xAF]),
            bytes([0xE0, 0x80, 0xAF]),
            bytes([0xED, 0xA0, 0x80]),
            bytes([0xF4, 0x90, 0x80, 0x80]),
            bytes([0xE2, 0x82]),
            bytes([0x80]),
        ),
        bytes([0x41, 0x7A, 0x80, 0x95, 0xA5, 0xBF, 0xC2, 0xE0, 0xE2, 0xED, 0xF0, 0xF4]),
    )

    add(
        172,
        4,
        "ansi_escape_visible_len",
        "read",
        "state-machine bounds error-contract packed-output",
        """
        int st = 0;
        uint32_t vis = 0;
        uint32_t csi = 0;
        for (size_t i = 0; i < n; i++) {
            uint8_t c = p[i];
            if (st == 0) {
                if (c == 0x1Bu) st = 1;
                else if (c >= 0x20u && c <= 0x7Eu) vis++;
            } else if (st == 1) {
                if (c == '[') st = 2;
                else if (c >= 0x40u && c <= 0x5Fu) st = 0;
                else return -2;
            } else if (st == 2) {
                if (c >= 0x30u && c <= 0x3Fu) {
                    st = 2;
                } else if (c >= 0x20u && c <= 0x2Fu) {
                    st = 3;
                } else if (c >= 0x40u && c <= 0x7Eu) {
                    csi++;
                    st = 0;
                } else {
                    return -2;
                }
            } else {
                if (c >= 0x20u && c <= 0x2Fu) {
                    st = 3;
                } else if (c >= 0x40u && c <= 0x7Eu) {
                    csi++;
                    st = 0;
                } else {
                    return -2;
                }
            }
        }
        if (st != 0) return -1;
        return (int32_t)((vis << 8) | csi);
        """,
        read_cases(
            b"",
            b"plain text",
            b"\x1b[31;1mhi\x1b[0m",
            b"\x1b[12 !qok",
            b"\x1bMab\x1b[2J",
            b"\x1b[12 3m",
            b"\x1b[31",
            b"\x1b!",
        ),
        b"\x1b[0123; !mJqAabc",
    )

    add(
        173,
        4,
        "vending_coin_controller",
        "read",
        "state-machine bounds saturation error-contract",
        """
        if (n == 0 || p[0] < 10u || p[0] > 200u) return -1;
        uint32_t price = p[0];
        uint32_t credit = 0;
        int jammed = 0;
        uint32_t vended = 0;
        uint32_t change = 0;
        uint32_t shorts = 0;
        for (size_t i = 1; i < n; i++) {
            uint8_t ev = p[i];
            if (ev == 0u || ev > 7u) return -2;
            if (jammed) {
                if (ev == 7u) {
                    jammed = 0;
                    credit = 0;
                }
                continue;
            }
            if (ev == 1u || ev == 2u || ev == 3u) {
                uint32_t add_c = (ev == 1u) ? 5u : ((ev == 2u) ? 10u : 25u);
                if (credit + add_c <= 250u) credit += add_c;
            } else if (ev == 4u) {
                if (credit >= price) {
                    vended++;
                    change += credit - price;
                    credit = 0;
                } else {
                    shorts++;
                }
            } else if (ev == 5u) {
                credit = 0;
            } else if (ev == 6u) {
                jammed = 1;
            }
        }
        return (int32_t)((vended << 12) | ((change & 0x3Fu) << 6) | (shorts & 0x3Fu));
        """,
        read_cases(
            b"",
            bytes([5, 1, 4]),
            bytes([201, 3, 4]),
            bytes([30, 3, 2, 4, 1, 4]),
            bytes([15, 3, 4, 6, 3, 4, 7, 2, 1, 4]),
            bytes([20, 2, 5, 4, 3, 4]),
            bytes([25, 3, 8]),
        ),
        bytes([1, 2, 3, 4, 5, 6, 7, 15, 25, 30]),
    )

    add(
        174,
        4,
        "traffic_light_cycle_sim",
        "scalar",
        "state-machine bit-fields loop-state packed-output",
        """
        uint32_t steps = (y & 31u) + 1u;
        uint32_t min_g = ((y >> 5) & 3u) + 2u;
        uint32_t ylen = ((y >> 7) & 1u) + 1u;
        uint32_t phase = 0;
        uint32_t held = 0;
        uint32_t mg = 0, sg = 0, changes = 0;
        for (uint32_t t = 0; t < steps; t++) {
            uint32_t sens = (x >> t) & 1u;
            held++;
            if (phase == 0u) {
                mg++;
                if (held >= min_g && sens) {
                    phase = 1u;
                    held = 0;
                    changes++;
                }
            } else if (phase == 1u) {
                if (held >= ylen) {
                    phase = 2u;
                    held = 0;
                    changes++;
                }
            } else if (phase == 2u) {
                sg++;
                if ((held >= 2u && !sens) || held >= min_g + 2u) {
                    phase = 3u;
                    held = 0;
                    changes++;
                }
            } else {
                if (held >= ylen) {
                    phase = 0u;
                    held = 0;
                    changes++;
                }
            }
        }
        return (int32_t)((changes << 12) | (mg << 6) | sg);
        """,
        scalar_cases(
            (0x00000000, 0x0000000F),
            (0xFFFFFFFF, 0x0000001F),
            (0xAAAAAAAA, 0x0000009F),
            (0x0000FF00, 0x00000055),
            (0x0F0F0F0F, 0x000000FF),
            (0x00000001, 0x00000000),
        ),
    )

    # --- Stage 5 (7 functions: r175-r181) ---

    add(
        175,
        5,
        "stack_vm_arith_eval",
        "read",
        "state-machine bounds error-contract indirect-indexing",
        """
        int32_t stk[16];
        size_t sp = 0;
        size_t pc = 0;
        uint32_t fuel = 64u;
        while (pc < n) {
            if (fuel-- == 0u) return -7;
            uint8_t op = p[pc++];
            if (op == 0x01u) {
                if (pc >= n) return -2;
                if (sp >= 16u) return -3;
                uint8_t raw = p[pc++];
                stk[sp++] = raw >= 128u ? (int32_t)raw - 256 : (int32_t)raw;
            } else if (op == 0x02u) {
                if (sp < 1u) return -4;
                if (sp >= 16u) return -3;
                stk[sp] = stk[sp - 1u];
                sp++;
            } else if (op == 0x03u) {
                if (sp < 2u) return -4;
                int32_t tmp = stk[sp - 1u];
                stk[sp - 1u] = stk[sp - 2u];
                stk[sp - 2u] = tmp;
            } else if (op == 0x04u) {
                if (sp < 1u) return -4;
                sp--;
            } else if (op >= 0x10u && op <= 0x13u) {
                if (sp < 2u) return -4;
                int32_t b = stk[--sp];
                int32_t a = stk[--sp];
                int32_t r;
                if (op == 0x10u) r = (int32_t)((uint32_t)a + (uint32_t)b);
                else if (op == 0x11u) r = (int32_t)((uint32_t)a - (uint32_t)b);
                else if (op == 0x12u) r = (int32_t)((uint32_t)a * (uint32_t)b);
                else {
                    if (b == 0 || (a == (-2147483647 - 1) && b == -1)) return -5;
                    r = a / b;
                }
                stk[sp++] = r;
            } else if (op == 0x20u) {
                if (pc >= n) return -2;
                if (sp < 1u) return -4;
                uint8_t raw = p[pc++];
                int32_t rel = raw >= 128u ? (int32_t)raw - 256 : (int32_t)raw;
                int32_t cond = stk[--sp];
                if (cond == 0) {
                    int32_t target = (int32_t)pc + rel;
                    if (target < 0 || (size_t)target >= n) return -6;
                    pc = (size_t)target;
                }
            } else if (op == 0x21u) {
                if (sp < 1u) return -4;
                return stk[sp - 1u];
            } else {
                return -1;
            }
        }
        return sp > 0u ? stk[sp - 1u] : 0;
        """,
        read_cases(
            b"",
            bytes([0x01, 10, 0x01, 25, 0x10, 0x21]),
            bytes([0x01, 7, 0x02, 0x12, 0x01, 3, 0x13, 0x21]),
            bytes([0x01, 0, 0x20, 2, 0x01, 99, 0x01, 42, 0x21]),
            bytes([0x01, 0, 0x20, 0xFC]),
            bytes([0x01, 5, 0x01, 0, 0x13]),
            bytes([0x01]),
            bytes([0x10]),
            bytes([0x99]),
            bytes([0x01, 250, 0x01, 10, 0x03, 0x11, 0x21]),
        ),
        bytes([0x01, 0x02, 0x03, 0x04, 0x10, 0x11, 0x12, 0x13, 0x20, 0x21, 0x00, 0x05, 0xFC]),
    )

    add(
        176,
        5,
        "reg_vm_patch_mem",
        "write",
        "state-machine buffer-writes indirect-indexing error-contract",
        """
        size_t code_len = (size_t)(x & 31u);
        if (code_len == 0u || code_len > n) return -1;
        uint8_t reg[4];
        reg[0] = (uint8_t)((x >> 8) & 0xFFu);
        reg[1] = (uint8_t)((x >> 16) & 0xFFu);
        reg[2] = (uint8_t)((x >> 24) & 0xFFu);
        reg[3] = 0u;
        size_t pc = 0;
        uint32_t fuel = 64u;
        while (pc < code_len) {
            if (fuel-- == 0u) return -6;
            uint8_t ins = p[pc++];
            uint32_t op = (uint32_t)(ins >> 4);
            uint32_t rd = (uint32_t)((ins >> 2) & 3u);
            uint32_t rs = (uint32_t)(ins & 3u);
            if (op == 0u) {
                break;
            } else if (op == 1u) {
                reg[rd] = (uint8_t)(reg[rd] + rs + 1u);
            } else if (op == 2u) {
                reg[rd] = (uint8_t)(reg[rd] + reg[rs]);
            } else if (op == 3u) {
                reg[rd] ^= reg[rs];
            } else if (op == 4u) {
                size_t idx = code_len + (size_t)reg[rs];
                if (idx >= n) return -2;
                reg[rd] = p[idx];
            } else if (op == 5u) {
                size_t idx = code_len + (size_t)reg[rd];
                if (idx >= n) return -3;
                p[idx] = reg[rs];
            } else if (op == 6u) {
                if (reg[rd] != 0u) {
                    if (rs >= code_len) return -4;
                    pc = rs;
                }
            } else if (op == 7u) {
                reg[rd] = (uint8_t)(reg[rd] - 1u);
            } else {
                return -5;
            }
        }
        return (int32_t)(((uint32_t)reg[0] << 8) | reg[1]);
        """,
        write_cases(
            (0, b""),
            (5, bytes([0x10, 0x15, 0x21, 0x5C, 0x00, 99, 88])),
            (0x00020104, bytes([0x40, 0x20, 0x5C, 0x00, 10, 20, 30])),
            (0x00000304, bytes([0x70, 0x15, 0x60, 0x00, 0])),
            (0x00000102, bytes([0x60, 0x00])),
            (2, bytes([0x43, 0x00])),
            (2, bytes([0x80, 0x00])),
            (0x00000102, bytes([0x63, 0x00])),
        ),
        bytes([0x00, 0x10, 0x15, 0x20, 0x21, 0x31, 0x40, 0x43, 0x5C, 0x60, 0x70]),
    )

    add(
        177,
        5,
        "elevator_dispatch_trace",
        "write",
        "state-machine buffer-writes ordering bounds",
        """
        int32_t cur = (int32_t)(x & 7u);
        int32_t dir = (x & 8u) ? 1 : -1;
        uint32_t req = 0u;
        uint32_t served = 0u;
        uint32_t reversals = 0u;
        uint32_t moves = 0u;
        for (size_t i = 0; i < n; i++) {
            uint8_t cmd = p[i];
            if (cmd < 8u) {
                req |= (1u << cmd);
            } else if (cmd == 0xFFu) {
                req = 0u;
            }
            if (cmd != 0xFEu) {
                if (req & (1u << (uint32_t)cur)) {
                    req &= ~(1u << (uint32_t)cur);
                    served++;
                } else if (req != 0u) {
                    uint32_t above = req & (~((1u << ((uint32_t)cur + 1u)) - 1u) & 0xFFu);
                    uint32_t below = req & ((1u << (uint32_t)cur) - 1u);
                    if (dir > 0 && above == 0u) {
                        dir = -1;
                        reversals++;
                    } else if (dir < 0 && below == 0u) {
                        dir = 1;
                        reversals++;
                    }
                    cur += dir;
                    moves++;
                }
            }
            p[i] = (uint8_t)(((uint32_t)cur & 7u) | ((dir > 0 ? 1u : 0u) << 4));
        }
        return (int32_t)((served << 12) | ((reversals & 63u) << 6) | (moves & 63u));
        """,
        write_cases(
            (0, b""),
            (8, bytes([3, 10, 10, 10, 10, 0, 10, 10, 10, 10])),
            (4, bytes([1, 6, 10, 10, 10, 10, 10, 10, 10, 10, 10])),
            (9, bytes([2, 0xFE, 10, 10, 0xFF, 10])),
            (15, bytes([7, 0, 10, 10, 10, 10, 10, 10, 10, 10])),
            (0, bytes([0, 1, 2, 10, 10, 10])),
        ),
        bytes([0, 1, 2, 3, 4, 5, 6, 7, 10, 0xFE, 0xFF]),
    )

    add(
        178,
        5,
        "json_flat_object_validate",
        "read",
        "state-machine bounds error-contract early-exit",
        """
        int st = 0;
        int32_t pairs = 0;
        size_t i = 0;
        while (i < n) {
            uint8_t c = p[i];
            if (st == 0 || st == 1 || st == 4 || st == 5 || st == 9 || st == 10) {
                if (c == ' ' || c == '\\t') {
                    i++;
                    continue;
                }
            }
            if (st == 0) {
                if (c != '{') return -1;
                st = 1;
                i++;
            } else if (st == 1) {
                if (c == '}') {
                    st = 10;
                    i++;
                } else if (c == '"') {
                    st = 2;
                    i++;
                } else {
                    return -1;
                }
            } else if (st == 2) {
                if (c == '\\\\') st = 3;
                else if (c == '"') st = 4;
                else if (c < 0x20u) return -1;
                i++;
            } else if (st == 3) {
                if (c != '"' && c != '\\\\') return -3;
                st = 2;
                i++;
            } else if (st == 4) {
                if (c != ':') return -1;
                st = 5;
                i++;
            } else if (st == 5) {
                if (c == '"') {
                    st = 6;
                    i++;
                } else if (c == '0') {
                    i++;
                    if (i < n && p[i] >= '0' && p[i] <= '9') return -4;
                    pairs++;
                    st = 9;
                } else if (c >= '1' && c <= '9') {
                    st = 8;
                    i++;
                } else if (c == 't') {
                    if (n - i < 4u || p[i + 1] != 'r' || p[i + 2] != 'u' || p[i + 3] != 'e') return -5;
                    i += 4u;
                    pairs++;
                    st = 9;
                } else if (c == 'f') {
                    if (n - i < 5u || p[i + 1] != 'a' || p[i + 2] != 'l' || p[i + 3] != 's' || p[i + 4] != 'e') return -5;
                    i += 5u;
                    pairs++;
                    st = 9;
                } else {
                    return -1;
                }
            } else if (st == 6) {
                if (c == '\\\\') st = 7;
                else if (c == '"') {
                    pairs++;
                    st = 9;
                } else if (c < 0x20u) return -1;
                i++;
            } else if (st == 7) {
                if (c != '"' && c != '\\\\') return -3;
                st = 6;
                i++;
            } else if (st == 8) {
                if (c >= '0' && c <= '9') {
                    i++;
                } else {
                    pairs++;
                    st = 9;
                }
            } else if (st == 9) {
                if (c == ',') {
                    st = 11;
                    i++;
                } else if (c == '}') {
                    st = 10;
                    i++;
                } else {
                    return -1;
                }
            } else if (st == 11) {
                if (c == ' ' || c == '\\t') {
                    i++;
                } else if (c == '"') {
                    st = 2;
                    i++;
                } else {
                    return -1;
                }
            } else {
                return -6;
            }
        }
        return st == 10 ? pairs : -2;
        """,
        read_cases(
            b"",
            b"{}",
            b'{"a":0,"b":123,"c":true,"d":false,"e":"x\\"y"}',
            b'{"k":01}',
            b'{"k":"\\n"}',
            b'{"k":tru}',
            b'{"k":1} x',
            b'{"k":1,}',
            b'{"k":1',
        ),
        b'{}:,"012a truefals\\ ',
    )

    add(
        179,
        5,
        "auth_lockout_session_fsm",
        "write",
        "state-machine buffer-writes error-contract packed-output",
        """
        uint32_t pin = x & 15u;
        uint32_t max_fail = ((x >> 4) & 3u) + 2u;
        uint32_t lock_ticks = ((x >> 6) & 7u) + 2u;
        uint32_t st = 0u;
        uint32_t fails = 0u;
        uint32_t lock_rem = 0u;
        uint32_t idle = 0u;
        uint32_t logins = 0u;
        uint32_t lockouts = 0u;
        uint32_t actions = 0u;
        for (size_t i = 0; i < n; i++) {
            uint8_t cmd = p[i];
            if (cmd == 0x00u) {
                if (st == 3u) {
                    if (lock_rem > 0u) lock_rem--;
                    if (lock_rem == 0u) st = 0u;
                } else if (st == 2u) {
                    idle++;
                    if (idle >= 4u) {
                        st = 0u;
                        idle = 0u;
                    }
                }
            } else if (cmd == 0x01u) {
                if (st == 0u) st = 1u;
            } else if (cmd >= 0x10u && cmd <= 0x1Fu) {
                if (st == 1u) {
                    if ((uint32_t)(cmd & 15u) == pin) {
                        st = 2u;
                        fails = 0u;
                        idle = 0u;
                        logins++;
                    } else {
                        fails++;
                        if (fails >= max_fail) {
                            st = 3u;
                            lock_rem = lock_ticks;
                            fails = 0u;
                            lockouts++;
                        } else {
                            st = 0u;
                        }
                    }
                }
            } else if (cmd == 0x02u) {
                if (st == 2u) {
                    idle = 0u;
                    actions++;
                }
            } else if (cmd == 0x03u) {
                if (st == 1u || st == 2u) {
                    st = 0u;
                    idle = 0u;
                }
            } else if (cmd == 0xFFu) {
                if (st == 3u) {
                    st = 0u;
                    lock_rem = 0u;
                    fails = 0u;
                }
            } else {
                p[i] = 0xEEu;
                return -1;
            }
            p[i] = (uint8_t)st;
        }
        return (int32_t)((logins << 12) | ((lockouts & 63u) << 6) | (actions & 63u));
        """,
        write_cases(
            (5, b""),
            (5, bytes([1, 0x15, 2, 0, 0, 2, 3])),
            (5, bytes([1, 0x10, 1, 0x11, 0, 0, 1, 0x15, 2])),
            (0x0045, bytes([1, 0x12, 1, 0x13, 0xFF, 1, 0x15, 0, 0, 0, 0, 2])),
            (5, bytes([1, 0x15, 0x42])),
            (0x0013, bytes([1, 0x10, 1, 0x10, 1, 0x10, 0, 0, 0])),
        ),
        bytes([0x00, 0x01, 0x02, 0x03, 0x10, 0x11, 0x15, 0xFF]),
    )

    add(
        180,
        5,
        "modem_at_frame_extractor",
        "write",
        "state-machine buffer-writes error-contract packed-output",
        """
        uint8_t esc_ch = (uint8_t)(x & 0x7Fu);
        if (esc_ch == 0u) esc_ch = '+';
        int mode = 0;
        int cmd_st = 0;
        uint8_t cmd_op = 0;
        uint8_t inv = 0;
        uint32_t esc_run = 0;
        uint32_t sessions = 0;
        size_t out = 0;
        for (size_t i = 0; i < n; i++) {
            uint8_t c = p[i];
            if (mode == 0) {
                if (cmd_st == 0) {
                    if (c == '\\r' || c == '\\n') continue;
                    if (c != 'A') return -1;
                    cmd_st = 1;
                } else if (cmd_st == 1) {
                    if (c != 'T') return -1;
                    cmd_st = 2;
                } else if (cmd_st == 2) {
                    if (c != 'D' && c != 'I' && c != 'C') return -1;
                    cmd_op = c;
                    cmd_st = 3;
                } else {
                    if (c != '\\r' && c != '\\n') return -1;
                    cmd_st = 0;
                    if (cmd_op == 'D') {
                        mode = 1;
                        esc_run = 0;
                        sessions++;
                    } else if (cmd_op == 'I') {
                        inv = 1u;
                    } else {
                        inv = 0u;
                    }
                }
            } else {
                if (c == esc_ch) {
                    esc_run++;
                    if (esc_run == 3u) {
                        mode = 0;
                        cmd_st = 0;
                        esc_run = 0;
                    }
                } else {
                    while (esc_run > 0u) {
                        p[out++] = esc_ch ^ inv;
                        esc_run--;
                    }
                    p[out++] = c ^ inv;
                }
            }
        }
        if (mode == 0 && cmd_st != 0) return -2;
        while (esc_run > 0u) {
            p[out++] = esc_ch ^ inv;
            esc_run--;
        }
        return (int32_t)((sessions << 8) | (out & 0xFFu));
        """,
        write_cases(
            (0, b""),
            (0, b"ATD\rhello+++ATI\rATD\nab+c"),
            (0, b"ATI\rATD\r++x+++ATC\rATD\r+"),
            (0x2A, b"ATD\ra*b***ATD\rxy"),
            (0, b"ATZ\r"),
            (0, b"ATD"),
            (0, b"BX\r"),
        ),
        b"ATDIC\r\n+ab",
    )

    add(
        181,
        5,
        "chunked_transfer_fsm",
        "read",
        "state-machine bounds error-contract packed-output",
        """
        int st = 0;
        uint32_t csz = 0;
        uint32_t rem = 0;
        uint32_t total = 0;
        uint32_t chunks = 0;
        for (size_t i = 0; i < n; i++) {
            uint8_t c = p[i];
            if (st == 0 || st == 1) {
                uint32_t d = 16u;
                if (c >= '0' && c <= '9') d = (uint32_t)(c - '0');
                else if (c >= 'a' && c <= 'f') d = (uint32_t)(c - 'a' + 10);
                else if (c >= 'A' && c <= 'F') d = (uint32_t)(c - 'A' + 10);
                if (d < 16u) {
                    csz = csz * 16u + d;
                    if (csz > 64u) return -2;
                    st = 1;
                } else if (st == 1 && c == ';') {
                    st = 2;
                } else if (st == 1 && c == '\\r') {
                    st = 3;
                } else {
                    return -1;
                }
            } else if (st == 2) {
                if (c == '\\r') st = 3;
                else if (c == '\\n') return -3;
            } else if (st == 3) {
                if (c != '\\n') return -3;
                if (csz == 0u) {
                    st = 7;
                } else {
                    rem = csz;
                    total += csz;
                    chunks++;
                    st = 4;
                }
            } else if (st == 4) {
                rem--;
                if (rem == 0u) st = 5;
            } else if (st == 5) {
                if (c != '\\r') return -3;
                st = 6;
            } else if (st == 6) {
                if (c != '\\n') return -3;
                csz = 0u;
                st = 0;
            } else if (st == 7) {
                if (c != '\\r') return -3;
                st = 8;
            } else if (st == 8) {
                if (c != '\\n') return -3;
                st = 9;
            } else {
                return -5;
            }
        }
        return st == 9 ? (int32_t)((chunks << 8) | total) : -4;
        """,
        read_cases(
            b"",
            b"0\r\n\r\n",
            b"4\r\nWiki\r\n5;ext=1\r\npedia\r\n0\r\n\r\n",
            b"a\r\n0123456789\r\n0\r\n\r\n",
            b"41\r\n",
            b"3\nfoo\r\n0\r\n\r\n",
            b"2\r\nab\r\n0\r\n\r\nX",
            b"3\r\nab",
            b"g\r\n",
        ),
        b"01234aA;\r\nxy",
    )

    return rows
