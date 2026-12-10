"""Stage 3-5 C11 representation training functions for the online RL decompilation pool."""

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
                "representation",
                kind,
                body,
                cases,
                alphabet=alphabet,
                stage=stage,
                skills=tuple(skills.split()),
            )
        )

    # --- Stage 3 (6 functions: r225-r230) ---

    add(
        225,
        3,
        "morton2d_codec",
        "scalar",
        "bit-fields packed-output bounds",
        """
        if ((y & 1u) == 0u) {
            uint32_t u = x & 0xFFFFu;
            uint32_t v = (y >> 1) & 0xFFFFu;
            u = (u | (u << 8)) & 0x00FF00FFu;
            u = (u | (u << 4)) & 0x0F0F0F0Fu;
            u = (u | (u << 2)) & 0x33333333u;
            u = (u | (u << 1)) & 0x55555555u;
            v = (v | (v << 8)) & 0x00FF00FFu;
            v = (v | (v << 4)) & 0x0F0F0F0Fu;
            v = (v | (v << 2)) & 0x33333333u;
            v = (v | (v << 1)) & 0x55555555u;
            return (int32_t)(u | (v << 1));
        } else {
            uint32_t u = x & 0x55555555u;
            uint32_t v = (x >> 1) & 0x55555555u;
            u = (u | (u >> 1)) & 0x33333333u;
            u = (u | (u >> 2)) & 0x0F0F0F0Fu;
            u = (u | (u >> 4)) & 0x00FF00FFu;
            u = (u | (u >> 8)) & 0x0000FFFFu;
            v = (v | (v >> 1)) & 0x33333333u;
            v = (v | (v >> 2)) & 0x0F0F0F0Fu;
            v = (v | (v >> 4)) & 0x00FF00FFu;
            v = (v | (v >> 8)) & 0x0000FFFFu;
            if (y & 2u) {
                uint32_t t = u;
                u = v;
                v = t;
            }
            return (int32_t)((u << 16) | v);
        }
        """,
        scalar_cases(
            (0, 0),
            (0xFFFF, 0),
            (0, 0x1FFFE),
            (0x00F0, 0x001E),
            (0x55555555, 1),
            (0xAAAAAAAA, 1),
            (0xAAAAAAAA, 3),
            (0x12345678, 1),
            (0x12345678, 3),
        ),
    )

    add(
        226,
        3,
        "gray_ring_delta",
        "scalar",
        "bit-fields signedness bounds",
        """
        uint32_t bits = (((x >> 16) ^ (y >> 16)) & 7u) + 9u;
        uint32_t mask = (1u << bits) - 1u;
        uint32_t a = x & mask;
        uint32_t b = y & mask;
        a ^= a >> 8;
        a ^= a >> 4;
        a ^= a >> 2;
        a ^= a >> 1;
        b ^= b >> 8;
        b ^= b >> 4;
        b ^= b >> 2;
        b ^= b >> 1;
        int32_t span = (int32_t)(1u << bits);
        int32_t half = span >> 1;
        int32_t diff = (int32_t)b - (int32_t)a;
        if (diff >= half) diff -= span;
        if (diff < -half) diff += span;
        return diff;
        """,
        scalar_cases(
            (0, 0),
            (0, 1),
            (1, 0),
            (0x0100, 0x0000),
            (0x0000, 0x0100),
            (0x00070000, 0x00008000),
            (0x00078000, 0x00000001),
            (0x00030180, 0x00000003),
        ),
    )

    add(
        227,
        3,
        "packed_bcd_add_u16",
        "scalar",
        "bit-fields bounds error-contract packed-output",
        """
        uint32_t a = x & 0xFFFFu;
        uint32_t b = y & 0xFFFFu;
        uint32_t carry = (x >> 16) & 1u;
        uint32_t out = 0;
        for (uint32_t i = 0; i < 4u; i++) {
            uint32_t da = (a >> (4u * i)) & 0x0Fu;
            uint32_t db = (b >> (4u * i)) & 0x0Fu;
            if (da > 9u || db > 9u) return -1;
            uint32_t sum = da + db + carry;
            if (sum >= 10u) {
                sum -= 10u;
                carry = 1u;
            } else {
                carry = 0u;
            }
            out |= sum << (4u * i);
        }
        return (int32_t)(out | (carry << 16));
        """,
        scalar_cases(
            (0x0000, 0x0000),
            (0x1234, 0x4321),
            (0x9999, 0x0001),
            (0x00019999, 0x0000),
            (0x000A, 0x0001),
            (0x1234, 0x0F00),
            (0x4567, 0x5433),
            (0x00015999, 0x4000),
        ),
    )

    add(
        228,
        3,
        "uleb128_canonical_decode",
        "read",
        "bit-fields loop-state early-exit error-contract",
        """
        if (n == 0) return -1;
        uint32_t val = 0;
        for (size_t i = 0; i < n; i++) {
            if (i >= 5u) return -3;
            uint8_t b = p[i];
            uint32_t chunk = (uint32_t)(b & 0x7Fu);
            if (i == 4u && chunk > 0x07u) return -3;
            val |= chunk << (7u * (uint32_t)i);
            if ((b & 0x80u) == 0u) {
                if (i > 0u && chunk == 0u) return -4;
                return (int32_t)val;
            }
        }
        return -2;
        """,
        read_cases(
            b"",
            b"\x00",
            b"\x7f",
            b"\x80",
            b"\x80\x00",
            b"\x80\x01",
            b"\xe5\x8e\x26",
            b"\xff\xff\xff\xff\x07",
            b"\xff\xff\xff\xff\x08",
            b"\x81\x82\x83\x84\x85\x01",
        ),
        bytes([0x00, 0x01, 0x07, 0x08, 0x7F, 0x80, 0x81, 0x85, 0xFF]),
    )

    add(
        229,
        3,
        "fletcher16_mode_check",
        "read",
        "loop-state byte-order packed-output error-contract",
        """
        if (n == 0) return -1;
        uint32_t mode = p[0] & 3u;
        size_t stop = n;
        if (mode == 2u) {
            if (n < 3) return -2;
            stop = n - 2u;
        }
        uint32_t mod = (mode == 1u) ? 251u : 255u;
        uint32_t s1 = (mode == 1u) ? 1u : 0u;
        uint32_t s2 = 0u;
        for (size_t i = 1; i < stop; i++) {
            s1 = (s1 + (uint32_t)p[i]) % mod;
            s2 = (s2 + s1) % mod;
        }
        if (mode == 2u) {
            uint32_t got = ((uint32_t)p[n - 2u] << 8) | p[n - 1u];
            uint32_t want = (s2 << 8) | s1;
            return got == want ? 1 : 0;
        }
        if (mode == 3u) {
            uint32_t c0 = (255u - ((s1 + s2) % 255u)) % 255u;
            uint32_t c1 = (255u - ((s1 + c0) % 255u)) % 255u;
            return (int32_t)((c0 << 8) | c1);
        }
        return (int32_t)((s2 << 8) | s1);
        """,
        read_cases(
            b"",
            b"\x00",
            b"\x00abcde",
            b"\x01abcde",
            b"\x02a",
            b"\x02ab\x04\xc3",
            b"\x02ab\x00\x00",
            b"\x03abcde",
            b"\x00\xff\xff\xff",
        ),
    )

    add(
        230,
        3,
        "zigzag_varint_encode",
        "write",
        "bit-fields signedness buffer-writes error-contract",
        """
        uint32_t mask = (x & 0x80000000u) ? 0xFFFFFFFFu : 0u;
        uint32_t zz = (x << 1) ^ mask;
        size_t need = 1u;
        uint32_t probe = zz;
        while (probe >= 0x80u) {
            probe >>= 7;
            need++;
        }
        if (n < need) return -1;
        for (size_t i = 0; i < need; i++) {
            uint8_t byte_out = (uint8_t)(zz & 0x7Fu);
            zz >>= 7;
            if (i + 1u < need) byte_out |= 0x80u;
            p[i] = byte_out;
        }
        return (int32_t)need;
        """,
        write_cases(
            (0, b""),
            (0, b"\xaa"),
            (0xFFFFFFFF, b"\xaa\xbb"),
            (64, b"\x00"),
            (64, b"\x00\x00"),
            (0xFFFFFFC0, b"\x00\x00"),
            (0x7FFFFFFF, b"\x00\x00\x00\x00"),
            (0x7FFFFFFF, b"\x00\x00\x00\x00\x00"),
            (0x80000000, b"\x00\x00\x00\x00\x00\x00"),
        ),
    )

    # --- Stage 4 (6 functions: r231-r236) ---

    add(
        231,
        4,
        "hamming84_scrub_stream",
        "write",
        "bit-fields buffer-writes error-contract loop-state",
        """
        if ((x & 1u) == 0u) {
            uint32_t acc = 0;
            for (size_t i = 0; i < n; i++) {
                uint32_t d = p[i] & 0x0Fu;
                uint32_t d0 = d & 1u;
                uint32_t d1 = (d >> 1) & 1u;
                uint32_t d2 = (d >> 2) & 1u;
                uint32_t d3 = (d >> 3) & 1u;
                uint32_t p1 = d0 ^ d1 ^ d3;
                uint32_t p2 = d0 ^ d2 ^ d3;
                uint32_t p4 = d1 ^ d2 ^ d3;
                uint32_t p0 = p1 ^ p2 ^ d0 ^ p4 ^ d1 ^ d2 ^ d3;
                uint32_t cw = p0 | (p1 << 1) | (p2 << 2) | (d0 << 3) | (p4 << 4) | (d1 << 5) | (d2 << 6) | (d3 << 7);
                p[i] = (uint8_t)cw;
                acc = (acc * 31u + cw) & 0xFFFFu;
            }
            return (int32_t)acc;
        }
        uint32_t stop_err = (x >> 1) & 1u;
        uint32_t repaired = 0;
        uint32_t uncorr = 0;
        for (size_t i = 0; i < n; i++) {
            uint32_t cw = p[i];
            uint32_t s1 = ((cw >> 1) ^ (cw >> 3) ^ (cw >> 5) ^ (cw >> 7)) & 1u;
            uint32_t s2 = ((cw >> 2) ^ (cw >> 3) ^ (cw >> 6) ^ (cw >> 7)) & 1u;
            uint32_t s4 = ((cw >> 4) ^ (cw >> 5) ^ (cw >> 6) ^ (cw >> 7)) & 1u;
            uint32_t syn = s1 | (s2 << 1) | (s4 << 2);
            uint32_t par = cw ^ (cw >> 4);
            par ^= par >> 2;
            par ^= par >> 1;
            par &= 1u;
            if (syn == 0u && par == 1u) {
                p[i] = (uint8_t)(cw ^ 1u);
                repaired++;
            } else if (syn != 0u && par == 1u) {
                p[i] = (uint8_t)(cw ^ (1u << syn));
                repaired++;
            } else if (syn != 0u && par == 0u) {
                uncorr++;
                if (stop_err) return -1 - (int32_t)i;
            }
        }
        return (int32_t)((uncorr << 8) | repaired);
        """,
        write_cases(
            (0, b""),
            (0, bytes(range(16))),
            (1, b"\x00\xaa\xff"),
            (1, b"\x01\xab\x8a\xfe"),
            (1, b"\x00\x88\xaa"),
            (3, b"\xaa\x8a\x88\x00"),
            (1, b"\x1f\x2b\x4d\x8e"),
        ),
    )

    add(
        232,
        4,
        "fp8_e4m3_add_codec",
        "scalar",
        "bit-fields signedness rounding saturation",
        """
        uint32_t a = x & 0xFFu;
        uint32_t b = y & 0xFFu;
        uint32_t ea = (a >> 3) & 0x0Fu;
        uint32_t eb = (b >> 3) & 0x0Fu;
        if (ea == 15u || eb == 15u) return -2147483647 - 1;
        uint32_t ma = a & 7u;
        uint32_t mb = b & 7u;
        int32_t va = (int32_t)(ea == 0u ? ma : ((8u | ma) << (ea - 1u)));
        int32_t vb = (int32_t)(eb == 0u ? mb : ((8u | mb) << (eb - 1u)));
        if (a & 0x80u) va = -va;
        if (b & 0x80u) vb = -vb;
        int32_t sum = va + vb;
        if (((x >> 8) & 1u) == 0u) return sum;
        if (sum == 0) return 0;
        uint32_t sign = sum < 0 ? 0x80u : 0u;
        uint32_t mag = sum < 0 ? (uint32_t)(-sum) : (uint32_t)sum;
        if (mag < 8u) return (int32_t)(sign | mag);
        uint32_t msb = 3u;
        while ((mag >> (msb + 1u)) != 0u) msb++;
        uint32_t exp = msb - 2u;
        uint32_t sh = msb - 3u;
        uint32_t frac = mag >> sh;
        if (sh > 0u) {
            uint32_t rem = mag & ((1u << sh) - 1u);
            uint32_t half = 1u << (sh - 1u);
            if (rem > half || (rem == half && (frac & 1u))) {
                frac++;
                if (frac == 16u) {
                    frac = 8u;
                    exp++;
                }
            }
        }
        if (exp >= 15u) return (int32_t)(sign | 0x7Eu);
        return (int32_t)(sign | (exp << 3) | (frac & 7u));
        """,
        scalar_cases(
            (0x00, 0x00),
            (0x78, 0x00),
            (0x00, 0xF8),
            (0x38, 0x38),
            (0x138, 0x38),
            (0x101, 0x07),
            (0x138, 0xB8),
            (0x177, 0x77),
            (0x1F7, 0xF7),
            (0x140, 0x04),
        ),
    )

    add(
        233,
        4,
        "crc16_ccitt_variants",
        "read",
        "bit-fields loop-state byte-order error-contract",
        """
        if (n < 2) return -1;
        uint8_t fl = p[0];
        uint32_t verify = (fl >> 3) & 1u;
        size_t end = n;
        if (verify) {
            if (n < 4) return -2;
            end = n - 2u;
        }
        uint32_t crc = (fl & 1u) ? 0xFFFFu : 0x0000u;
        if ((fl & 2u) == 0u) {
            for (size_t i = 1; i < end; i++) {
                crc ^= (uint32_t)p[i] << 8;
                for (uint32_t b = 0; b < 8u; b++) {
                    if (crc & 0x8000u) crc = ((crc << 1) ^ 0x1021u) & 0xFFFFu;
                    else crc = (crc << 1) & 0xFFFFu;
                }
            }
        } else {
            for (size_t i = 1; i < end; i++) {
                crc ^= (uint32_t)p[i];
                for (uint32_t b = 0; b < 8u; b++) {
                    if (crc & 1u) crc = (crc >> 1) ^ 0x8408u;
                    else crc >>= 1;
                }
            }
        }
        if (fl & 4u) crc ^= 0xFFFFu;
        if (verify) {
            uint32_t expected = ((uint32_t)p[n - 2u] << 8) | p[n - 1u];
            return crc == expected ? 1 : 0;
        }
        return (int32_t)crc;
        """,
        read_cases(
            b"",
            b"\x00",
            b"\x08ab",
            b"\x00123456789",
            b"\x01123456789",
            b"\x02123456789",
            b"\x07123456789",
            b"\x09123456789\x29\xb1",
            b"\x09123456789\x00\x00",
        ),
    )

    add(
        234,
        4,
        "utf8_validate_max_cp",
        "read",
        "bit-fields bounds early-exit error-contract",
        """
        size_t i = 0;
        uint32_t count = 0;
        uint32_t max_cp = 0;
        while (i < n) {
            uint8_t b0 = p[i];
            uint32_t cp = 0;
            size_t step = 0;
            if (b0 < 0x80u) {
                cp = b0;
                step = 1u;
            } else if ((b0 & 0xE0u) == 0xC0u) {
                if (i + 2u > n) return -1;
                if ((p[i + 1u] & 0xC0u) != 0x80u) return -2;
                cp = ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(p[i + 1u] & 0x3Fu);
                if (cp < 0x80u) return -3;
                step = 2u;
            } else if ((b0 & 0xF0u) == 0xE0u) {
                if (i + 3u > n) return -1;
                if ((p[i + 1u] & 0xC0u) != 0x80u || (p[i + 2u] & 0xC0u) != 0x80u) return -2;
                cp = ((uint32_t)(b0 & 0x0Fu) << 12) | ((uint32_t)(p[i + 1u] & 0x3Fu) << 6) | (uint32_t)(p[i + 2u] & 0x3Fu);
                if (cp < 0x800u) return -3;
                if (cp >= 0xD800u && cp <= 0xDFFFu) return -4;
                step = 3u;
            } else if ((b0 & 0xF8u) == 0xF0u) {
                if (i + 4u > n) return -1;
                if ((p[i + 1u] & 0xC0u) != 0x80u || (p[i + 2u] & 0xC0u) != 0x80u || (p[i + 3u] & 0xC0u) != 0x80u) {
                    return -2;
                }
                cp = ((uint32_t)(b0 & 0x07u) << 18) | ((uint32_t)(p[i + 1u] & 0x3Fu) << 12) |
                     ((uint32_t)(p[i + 2u] & 0x3Fu) << 6) | (uint32_t)(p[i + 3u] & 0x3Fu);
                if (cp < 0x10000u) return -3;
                if (cp > 0x10FFFFu) return -5;
                step = 4u;
            } else {
                return -2;
            }
            if (cp > max_cp) max_cp = cp;
            count++;
            i += step;
        }
        return (int32_t)((count << 21) | max_cp);
        """,
        read_cases(
            b"",
            b"Hello",
            b"\xc3\xa9\xe2\x82\xac\xf0\x9f\x98\x80",
            b"\xc0\xaf",
            b"\xe0\x80\xaf",
            b"\xed\xa0\x80",
            b"\xf4\x90\x80\x80",
            b"\xe2\x82",
            b"\x80abc",
            b"\xf4\x8f\xbf\xbf",
        ),
        bytes([0x41, 0x7A, 0x80, 0x9F, 0xBF, 0xC2, 0xC3, 0xE0, 0xE2, 0xED, 0xF0, 0xF4, 0xF5]),
    )

    add(
        235,
        4,
        "pack_5bit_stream_inplace",
        "write",
        "bit-fields buffer-writes bounds loop-state",
        """
        if (n == 0) return 0;
        uint32_t strict = x & 1u;
        uint32_t msb_first = (x >> 1) & 1u;
        if (strict) {
            for (size_t i = 0; i < n; i++) {
                if (p[i] >= 32u) return -1;
            }
        }
        size_t out = 0;
        uint32_t buf = 0;
        uint32_t bits = 0;
        if (!msb_first) {
            for (size_t i = 0; i < n; i++) {
                uint32_t v = p[i] & 0x1Fu;
                buf |= v << bits;
                bits += 5u;
                if (bits >= 8u) {
                    p[out++] = (uint8_t)(buf & 0xFFu);
                    buf >>= 8;
                    bits -= 8u;
                }
            }
            if (bits > 0u) p[out++] = (uint8_t)(buf & 0xFFu);
        } else {
            for (size_t i = 0; i < n; i++) {
                uint32_t v = p[i] & 0x1Fu;
                buf = (buf << 5) | v;
                bits += 5u;
                if (bits >= 8u) {
                    bits -= 8u;
                    p[out++] = (uint8_t)((buf >> bits) & 0xFFu);
                    buf &= (1u << bits) - 1u;
                }
            }
            if (bits > 0u) p[out++] = (uint8_t)((buf << (8u - bits)) & 0xFFu);
        }
        return (int32_t)out;
        """,
        write_cases(
            (0, b""),
            (0, b"\x01\x02\x03\x04\x05\x06\x07\x08"),
            (2, b"\x01\x02\x03\x04\x05\x06\x07\x08"),
            (1, b"\x1f\x00\x20"),
            (3, b"\x1f\x15\x0a\x03\x1c"),
            (0, b"\x1f"),
            (2, b"\x1f\x01\x02"),
        ),
        bytes(range(36)),
    )

    add(
        236,
        4,
        "repack_12bit_lanes",
        "write",
        "bit-fields byte-order buffer-writes saturation",
        """
        if (n == 0 || (n % 3u) != 0u) return -1;
        uint32_t bias = x & 0xFFFu;
        uint32_t sat_mode = (x >> 12) & 1u;
        uint32_t sub_mode = (x >> 13) & 1u;
        uint32_t le_out = (x >> 14) & 1u;
        uint32_t events = 0;
        uint32_t max_v = 0;
        for (size_t i = 0; i < n; i += 3) {
            uint32_t lanes[2];
            lanes[0] = ((uint32_t)p[i] << 4) | ((uint32_t)p[i + 1u] >> 4);
            lanes[1] = (((uint32_t)p[i + 1u] & 0x0Fu) << 8) | (uint32_t)p[i + 2u];
            for (uint32_t j = 0; j < 2u; j++) {
                uint32_t v = lanes[j];
                if (sat_mode) {
                    if (sub_mode) {
                        if (v < bias) {
                            v = 0u;
                            events++;
                        } else {
                            v -= bias;
                        }
                    } else {
                        if (v + bias > 4095u) {
                            v = 4095u;
                            events++;
                        } else {
                            v += bias;
                        }
                    }
                } else {
                    uint32_t nv = sub_mode ? (v - bias) : (v + bias);
                    if ((nv >> 12) != 0u) events++;
                    v = nv & 0xFFFu;
                }
                lanes[j] = v;
                if (v > max_v) max_v = v;
            }
            if (le_out) {
                p[i] = (uint8_t)(lanes[0] & 0xFFu);
                p[i + 1u] = (uint8_t)((lanes[0] >> 8) | ((lanes[1] & 0x0Fu) << 4));
                p[i + 2u] = (uint8_t)(lanes[1] >> 4);
            } else {
                p[i] = (uint8_t)(lanes[0] >> 4);
                p[i + 1u] = (uint8_t)(((lanes[0] & 0x0Fu) << 4) | (lanes[1] >> 8));
                p[i + 2u] = (uint8_t)(lanes[1] & 0xFFu);
            }
        }
        return (int32_t)((events << 12) | max_v);
        """,
        write_cases(
            (0, b""),
            (0, b"\x01\x02"),
            (0x0010, b"\x00\x10\x02\xff\xf0\x05"),
            (0x1010, b"\xff\xef\xff"),
            (0x3020, b"\x00\x10\x10\x05\x00\x50"),
            (0x4005, b"\x12\x34\x56\x78\x9a\xbc"),
            (0x7100, b"\x08\x00\x80\xff\xff\xff"),
        ),
    )

    # --- Stage 5 (4 functions: r237-r240) ---

    add(
        237,
        5,
        "ieee_fp16_mul_soft",
        "scalar",
        "bit-fields signedness rounding saturation",
        """
        uint32_t a = x & 0xFFFFu;
        uint32_t b = y & 0xFFFFu;
        uint32_t sa = a >> 15;
        uint32_t ea = (a >> 10) & 31u;
        uint32_t ma = a & 1023u;
        uint32_t sb = b >> 15;
        uint32_t eb = (b >> 10) & 31u;
        uint32_t mb = b & 1023u;
        uint32_t s = (sa ^ sb) << 15;
        if ((ea == 31u && ma != 0u) || (eb == 31u && mb != 0u)) return 0x7E00;
        if (ea == 31u || eb == 31u) {
            if ((ea == 0u && ma == 0u) || (eb == 0u && mb == 0u)) return 0x7E00;
            return (int32_t)(s | 0x7C00u);
        }
        if ((ea == 0u && ma == 0u) || (eb == 0u && mb == 0u)) return (int32_t)s;
        int32_t e1, e2;
        if (ea == 0u) {
            e1 = -14;
            while ((ma & 1024u) == 0u) {
                ma <<= 1;
                e1--;
            }
        } else {
            e1 = (int32_t)ea - 15;
            ma |= 1024u;
        }
        if (eb == 0u) {
            e2 = -14;
            while ((mb & 1024u) == 0u) {
                mb <<= 1;
                e2--;
            }
        } else {
            e2 = (int32_t)eb - 15;
            mb |= 1024u;
        }
        uint32_t prod = ma * mb;
        int32_t exp = e1 + e2;
        if (prod & (1u << 21)) {
            exp++;
        } else {
            prod <<= 1;
        }
        if (exp > 15) return (int32_t)(s | 0x7C00u);
        if (exp >= -14) {
            uint32_t sig = prod >> 11;
            uint32_t rem = prod & 0x7FFu;
            if (rem > 0x400u || (rem == 0x400u && (sig & 1u))) {
                sig++;
                if (sig == 2048u) {
                    sig = 1024u;
                    exp++;
                }
            }
            if (exp > 15) return (int32_t)(s | 0x7C00u);
            return (int32_t)(s | ((uint32_t)(exp + 15) << 10) | (sig & 1023u));
        }
        uint32_t sh = (uint32_t)(-3 - exp);
        if (sh >= 23u) return (int32_t)s;
        uint32_t sig = prod >> sh;
        uint32_t rem = prod & ((1u << sh) - 1u);
        uint32_t half = 1u << (sh - 1u);
        if (rem > half || (rem == half && (sig & 1u))) sig++;
        if (sig == 1024u) return (int32_t)(s | 0x0400u);
        return (int32_t)(s | sig);
        """,
        scalar_cases(
            (0x3C00, 0x3C00),
            (0x3C00, 0xC000),
            (0x7C00, 0x0000),
            (0x7E01, 0x3C00),
            (0x7BFF, 0x4000),
            (0x0400, 0x3800),
            (0x0001, 0x3800),
            (0x0001, 0x3801),
            (0x0003, 0x3800),
            (0x03FF, 0x3C01),
            (0x0001, 0x0001),
            (0xBC00, 0x0000),
        ),
    )

    add(
        238,
        5,
        "varwidth_bitstream_range",
        "read",
        "bit-fields loop-state bounds error-contract",
        """
        if (n < 3) return -1;
        uint32_t w = p[0] & 0x0Fu;
        if (w < 3u || w > 12u) return -2;
        uint32_t is_signed = (p[0] >> 4) & 1u;
        uint32_t msb_first = (p[0] >> 5) & 1u;
        uint32_t cnt = p[1];
        if (cnt == 0u || cnt > 64u) return -3;
        uint32_t bit_pos = p[2] & 7u;
        size_t total_bits = (size_t)bit_pos + (size_t)cnt * (size_t)w;
        if ((total_bits + 7u) / 8u > n - 3u) return -4;
        int32_t lo = 32767;
        int32_t hi = -32768;
        int32_t sum = 0;
        uint32_t sign_bit = 1u << (w - 1u);
        uint32_t full_span = 1u << w;
        for (uint32_t k = 0; k < cnt; k++) {
            uint32_t val = 0;
            for (uint32_t b = 0; b < w; b++) {
                uint32_t abs_bit = bit_pos + b;
                uint8_t byte_val = p[3u + (abs_bit >> 3)];
                uint32_t bit_in_byte = abs_bit & 7u;
                uint32_t bit = msb_first ? ((byte_val >> (7u - bit_in_byte)) & 1u) : ((byte_val >> bit_in_byte) & 1u);
                if (msb_first) val = (val << 1) | bit;
                else val |= bit << b;
            }
            bit_pos += w;
            int32_t sv = (int32_t)val;
            if (is_signed && (val & sign_bit)) sv -= (int32_t)full_span;
            if (sv < lo) lo = sv;
            if (sv > hi) hi = sv;
            sum += sv;
        }
        uint32_t span = (uint32_t)(hi - lo) & 0x1FFFu;
        return (int32_t)((span << 16) | ((uint32_t)sum & 0xFFFFu));
        """,
        read_cases(
            b"",
            b"\x02\x02\x00\xff",
            b"\x05\x00\x00\xff",
            b"\x05\x04\x00\xff\xff",
            b"\x05\x03\x00\x21\x84",
            b"\x15\x03\x02\xff\xaa\x55",
            b"\x26\x04\x01\xde\xad\xbe\xef",
            b"\x3c\x02\x00\x80\x07\xff",
            b"\x09\x04\x03\x12\x34\x56\x78\x9a",
        ),
    )

    add(
        239,
        5,
        "bcd_stream_evaluator",
        "read",
        "bit-fields state-machine error-contract saturation",
        """
        if (n == 0) return -200000;
        int32_t acc = 0;
        size_t i = 0;
        while (i < n) {
            uint8_t tag = p[i++];
            uint32_t op = tag >> 4;
            uint32_t low = tag & 0x0Fu;
            if (op == 0u) {
                if (i >= n) return -200001;
                uint8_t b = p[i++];
                uint32_t d1 = b >> 4;
                uint32_t d0 = b & 0x0Fu;
                if (d1 > 9u || d0 > 9u) return -200002;
                int32_t val = (int32_t)(d1 * 10u + d0);
                if (low & 2u) acc = 0;
                acc = (low & 1u) ? (acc - val) : (acc + val);
            } else if (op == 1u) {
                if (i + 2u > n) return -200001;
                uint8_t b0 = p[i++];
                uint8_t b1 = p[i++];
                uint32_t d3 = b0 >> 4;
                uint32_t d2 = b0 & 0x0Fu;
                uint32_t d1 = b1 >> 4;
                uint32_t d0 = b1 & 0x0Fu;
                if (d3 > 9u || d2 > 9u || d1 > 9u || d0 > 9u) return -200002;
                int32_t val = (int32_t)(d3 * 1000u + d2 * 100u + d1 * 10u + d0);
                acc = (low & 1u) ? (acc - val) : (acc + val);
            } else if (op == 2u) {
                if (low == 0u || low > 9u) return -200003;
                acc = acc * (int32_t)low;
            } else if (op == 3u) {
                uint32_t mode = low & 3u;
                int32_t q = acc / 10;
                int32_t r = acc % 10;
                if (mode == 1u) {
                    if (r < 0) q -= 1;
                } else if (mode == 2u) {
                    if (r >= 5) q += 1;
                    else if (r <= -5) q -= 1;
                } else if (mode == 3u) {
                    if (r > 5 || (r == 5 && (q & 1) != 0)) q += 1;
                    else if (r < -5 || (r == -5 && (q & 1) != 0)) q -= 1;
                }
                acc = q;
            } else if (op == 4u) {
                break;
            } else {
                return -200004;
            }
            if (acc > 99999) acc = 99999;
            if (acc < -99999) acc = -99999;
        }
        return acc;
        """,
        read_cases(
            b"",
            b"\x00",
            b"\x00\x9a",
            b"\x00\x45\x23\x32",
            b"\x00\x25\x33\x01\x15\x31",
            b"\x10\x99\x99\x29\x29",
            b"\x11\x12\x34\x33\x40\xff",
            b"\x20",
            b"\x50",
            b"\x00\x15\x02\x30\x10\x01\x05\x30",
        ),
        bytes(
            [
                0x00,
                0x01,
                0x02,
                0x10,
                0x11,
                0x22,
                0x25,
                0x30,
                0x31,
                0x32,
                0x33,
                0x40,
                0x12,
                0x34,
                0x56,
                0x78,
                0x99,
                0x9A,
            ]
        ),
    )

    add(
        240,
        5,
        "base64_decode_crc8",
        "write",
        "bit-fields buffer-writes error-contract loop-state",
        """
        if (n == 0) return 0;
        if ((n & 3u) != 0u) return -1;
        uint32_t urlsafe = x & 1u;
        uint32_t strict_pad = (x >> 1) & 1u;
        uint32_t poly = ((x >> 2) & 1u) ? 0xD5u : 0x07u;
        uint8_t c62 = urlsafe ? (uint8_t)'-' : (uint8_t)'+';
        uint8_t c63 = urlsafe ? (uint8_t)'_' : (uint8_t)'/';
        for (size_t i = 0; i < n; i += 4) {
            uint32_t v[4];
            for (size_t j = 0; j < 4u; j++) {
                uint8_t c = p[i + j];
                if (c >= 'A' && c <= 'Z') v[j] = (uint32_t)(c - 'A');
                else if (c >= 'a' && c <= 'z') v[j] = (uint32_t)(c - 'a' + 26);
                else if (c >= '0' && c <= '9') v[j] = (uint32_t)(c - '0' + 52);
                else if (c == c62) v[j] = 62u;
                else if (c == c63) v[j] = 63u;
                else if (c == '=') v[j] = 64u;
                else return -2;
            }
            if (v[0] == 64u || v[1] == 64u) return -2;
            if (v[2] == 64u && v[3] != 64u) return -2;
            if ((v[2] == 64u || v[3] == 64u) && (i + 4u < n)) return -2;
            if (strict_pad) {
                if (v[2] == 64u && (v[1] & 0x0Fu) != 0u) return -3;
                if (v[2] != 64u && v[3] == 64u && (v[2] & 0x03u) != 0u) return -3;
            }
        }
        size_t out = 0;
        uint32_t crc = 0;
        for (size_t i = 0; i < n; i += 4) {
            uint32_t v[4];
            for (size_t j = 0; j < 4u; j++) {
                uint8_t c = p[i + j];
                if (c >= 'A' && c <= 'Z') v[j] = (uint32_t)(c - 'A');
                else if (c >= 'a' && c <= 'z') v[j] = (uint32_t)(c - 'a' + 26);
                else if (c >= '0' && c <= '9') v[j] = (uint32_t)(c - '0' + 52);
                else if (c == c62) v[j] = 62u;
                else if (c == c63) v[j] = 63u;
                else v[j] = 64u;
            }
            uint8_t chunk[3];
            size_t cnt = 1u;
            chunk[0] = (uint8_t)((v[0] << 2) | (v[1] >> 4));
            if (v[2] != 64u) {
                chunk[cnt++] = (uint8_t)(((v[1] & 0x0Fu) << 4) | (v[2] >> 2));
            }
            if (v[3] != 64u) {
                chunk[cnt++] = (uint8_t)(((v[2] & 0x03u) << 6) | v[3]);
            }
            for (size_t k = 0; k < cnt; k++) {
                uint8_t b = chunk[k];
                p[out++] = b;
                crc ^= (uint32_t)b;
                for (uint32_t bit = 0; bit < 8u; bit++) {
                    if (crc & 0x80u) crc = ((crc << 1) ^ poly) & 0xFFu;
                    else crc = (crc << 1) & 0xFFu;
                }
            }
        }
        return (int32_t)(((uint32_t)out << 8) | crc);
        """,
        write_cases(
            (0, b""),
            (0, b"ABC"),
            (0, b"SGVsbG8="),
            (4, b"SGVsbG8h"),
            (0, b"Zg=="),
            (2, b"Zh=="),
            (1, b"---_"),
            (0, b"---_"),
            (2, b"SGVsbG8=AAAA"),
            (6, b"TWFu"),
        ),
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=-_!",
    )

    return rows
