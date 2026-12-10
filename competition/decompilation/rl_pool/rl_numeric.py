"""Stage 3-5 C11 numeric training functions for the online RL decompilation pool."""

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
                "numeric",
                kind,
                body,
                cases,
                alphabet=alphabet,
                stage=stage,
                skills=tuple(skills.split()),
            )
        )

    # --- Stage 3 (6 functions: r207-r212) ---

    add(
        207,
        3,
        "q12_signed_mul_even",
        "scalar",
        "signedness rounding tie-breaking saturation",
        """
        int32_t a = (int16_t)(x & 0xFFFFu);
        int32_t b = (int16_t)(y & 0xFFFFu);
        int32_t bias = (int16_t)(x >> 16);
        uint32_t away = (y >> 16) & 1u;
        int64_t prod = (int64_t)a * (int64_t)b;
        uint64_t mag = prod < 0 ? (uint64_t)(-prod) : (uint64_t)prod;
        uint64_t q = mag >> 12;
        uint64_t rem = mag & 0xFFFu;
        if (rem > 2048u || (rem == 2048u && (away || (q & 1u)))) q++;
        int64_t res = (prod < 0 ? -(int64_t)q : (int64_t)q) + (int64_t)bias;
        if (res > 32767) res = 32767;
        if (res < -32768) res = -32768;
        return (int32_t)res;
        """,
        scalar_cases(
            (0, 0),
            (2048, 1),
            (6144, 1),
            (2048, 0x10001),
            (0xFFFFF800, 1),
            (0xFFFFE800, 1),
            (0x7FFF7FFF, 0x7FFF),
            (0x80008000, 0x7FFF),
            (0x00018000, 0x8000),
        ),
    )

    add(
        208,
        3,
        "floor_euclid_div_pack",
        "scalar",
        "signedness rounding error-contract packed-output",
        """
        int32_t a = (int16_t)(x & 0xFFFFu);
        int32_t b = (int16_t)(y & 0xFFFFu);
        if (b == 0) return -2147483647 - 1;
        uint32_t euclid = (y >> 16) & 1u;
        int32_t q = a / b;
        int32_t r = a % b;
        if (!euclid) {
            if (r != 0 && ((r < 0) != (b < 0))) {
                q -= 1;
                r += b;
            }
        } else {
            if (r < 0) {
                if (b > 0) {
                    q -= 1;
                    r += b;
                } else {
                    q += 1;
                    r -= b;
                }
            }
        }
        if (q > 32767) q = 32767;
        if (q < -32768) q = -32768;
        return (int32_t)(((uint32_t)(uint16_t)q << 16) | (uint32_t)(uint16_t)r);
        """,
        scalar_cases(
            (7, 0),
            (7, 3),
            (0xFFF9, 3),
            (7, 0xFFFD),
            (0xFFF9, 0xFFFD),
            (0xFFF9, 0x1FFFD),
            (7, 0x1FFFD),
            (0x8000, 0xFFFF),
            (0x8000, 0x1FFFF),
        ),
    )

    add(
        209,
        3,
        "integer_cbrt_rounded",
        "scalar",
        "loop-state rounding tie-breaking bounds",
        """
        uint32_t root = 0;
        for (int shift = 30; shift >= 0; shift -= 3) {
            root <<= 1;
            uint64_t cand = (uint64_t)root + 1u;
            if (cand * cand * cand <= ((uint64_t)x >> shift)) root = (uint32_t)cand;
        }
        uint64_t lo3 = (uint64_t)root * root * root;
        uint64_t hi3 = (uint64_t)(root + 1u) * (root + 1u) * (root + 1u);
        uint64_t dl = (uint64_t)x - lo3;
        uint64_t dh = hi3 - (uint64_t)x;
        uint32_t mode = y & 3u;
        if (mode == 1u) {
            if (dl != 0u) root++;
        } else if (mode == 2u) {
            if (dh < dl) root++;
        } else if (mode == 3u) {
            if (dh <= dl) root++;
        }
        return (int32_t)root;
        """,
        scalar_cases(
            (0, 0),
            (0, 1),
            (1, 1),
            (2, 1),
            (4, 2),
            (4, 3),
            (27, 0),
            (26, 2),
            (1000000, 0),
            (0xFFFFFFFF, 0),
            (0xFFFFFFFF, 1),
            (0xFFFFFFFF, 3),
        ),
    )

    add(
        210,
        3,
        "horner_poly_mod_m",
        "read",
        "byte-order loop-state bounds error-contract",
        """
        if (n < 6 || (n & 1u) != 0u) return -1;
        uint32_t mod = ((uint32_t)p[0] << 8) | p[1];
        if (mod < 2u) return -2;
        uint32_t t = (((uint32_t)p[2] << 8) | p[3]) % mod;
        uint32_t acc = 0;
        for (size_t i = 4; i < n; i += 2) {
            int32_t coeff = (int16_t)(((uint32_t)p[i] << 8) | p[i + 1]);
            int32_t cmod = coeff % (int32_t)mod;
            if (cmod < 0) cmod += (int32_t)mod;
            acc = (uint32_t)(((uint64_t)acc * (uint64_t)t + (uint64_t)(uint32_t)cmod) % (uint64_t)mod);
        }
        return (int32_t)acc;
        """,
        read_cases(
            b"",
            b"\x00\x07\x00\x02",
            b"\x00\x07\x00\x02\x00",
            b"\x00\x01\x00\x02\x00\x03",
            b"\x00\x00\x00\x02\x00\x03",
            b"\x00\x0d\x00\x03\x00\x02\xff\xfd\x00\x05",
            b"\x00\x61\x00\x0a\x00\x01\x00\x02\x00\x03\x00\x04",
            b"\xff\xf1\x12\x34\x80\x00\x7f\xff\x00\x01",
        ),
    )

    add(
        211,
        3,
        "q6_affine_rescale_i8",
        "write",
        "signedness saturation rounding buffer-writes",
        """
        int32_t scale = (int8_t)(x & 0xFFu);
        int32_t bias = (int8_t)((x >> 8) & 0xFFu);
        int32_t sat = 0;
        int32_t sum = 0;
        for (size_t i = 0; i < n; i++) {
            int32_t raw = (int32_t)(int8_t)p[i] * scale + bias * 32;
            uint32_t mag = raw < 0 ? (uint32_t)(-raw) : (uint32_t)raw;
            uint32_t q = mag >> 6;
            uint32_t rem = mag & 63u;
            if (rem > 32u || (rem == 32u && (q & 1u))) q++;
            int32_t out = raw < 0 ? -(int32_t)q : (int32_t)q;
            if (out > 127) {
                out = 127;
                sat++;
            } else if (out < -128) {
                out = -128;
                sat++;
            }
            p[i] = (uint8_t)(int8_t)out;
            sum += out;
        }
        return (int32_t)(((uint32_t)sat << 16) | ((uint32_t)sum & 0xFFFFu));
        """,
        write_cases(
            (64, b""),
            (32, b"\x01\x02\x03\xff\xfe\xfd"),
            (0x0240, b"\x00\x7f\x80\x40\xc0"),
            (0x7F7F, b"\x7f\x80\x01\xff"),
            (0x8080, b"\x7f\x80\x01\xff"),
            (0x0010, bytes([0, 2, 6, 10, 254, 250, 127, 128])),
        ),
    )

    add(
        212,
        3,
        "bigint_add_u32_le",
        "write",
        "buffer-writes loop-state bounds byte-order",
        """
        if (n == 0) return -1;
        uint64_t carry = (uint64_t)x;
        uint32_t changed = 0;
        for (size_t i = 0; i < n; i++) {
            uint64_t total = (uint64_t)p[i] + (carry & 0xFFu);
            carry = (carry >> 8) + (total >> 8);
            uint8_t next = (uint8_t)(total & 0xFFu);
            if (next != p[i]) {
                p[i] = next;
                changed++;
            }
        }
        uint32_t overflow = carry != 0u ? 1u : 0u;
        return (int32_t)((overflow << 15) | ((uint32_t)(carry & 0x7Fu) << 8) | (changed & 0xFFu));
        """,
        write_cases(
            (1, b""),
            (0, b"\x01\x02\x03"),
            (1, b"\xff\xff\xff"),
            (0x12345678, b"\x01\x02"),
            (0xFFFFFFFF, b"\x01\x00\x00\x00\x00"),
            (256, b"\x10\xff\xff\x00"),
            (0x01020304, b"\xfc\xfd\xfe\xff\x00\x00"),
        ),
    )

    # --- Stage 4 (7 functions: r213-r219) ---

    add(
        213,
        4,
        "mod_pow_u32_checked",
        "scalar",
        "loop-state bounds error-contract early-exit",
        """
        uint32_t mod = y >> 16;
        if (mod == 0u) mod = 65521u;
        if (mod == 1u) return 0;
        uint32_t exp = y & 0xFFFFu;
        uint64_t base = (uint64_t)(x % mod);
        if (exp == 0u) return 1;
        if (base == 0u) return 0;
        uint64_t acc = 1u;
        while (exp != 0u) {
            if (exp & 1u) acc = (acc * base) % mod;
            base = (base * base) % mod;
            exp >>= 1;
        }
        return (int32_t)acc;
        """,
        scalar_cases(
            (0, 0),
            (0, 5),
            (7, 0x00010005),
            (2, 10),
            (3, 0x000D0007),
            (123456789, 0xFFF1FFFF),
            (65521, 0x00000003),
            (5, 0x03E50123),
        ),
    )

    add(
        214,
        4,
        "ext_gcd_mod_inverse",
        "scalar",
        "loop-state signedness error-contract early-exit",
        """
        uint32_t m = y & 0xFFFFu;
        if (m < 2u) return -1;
        uint32_t a = x % m;
        if (a == 0u) return -1;
        int64_t t = 0, new_t = 1;
        int64_t r = (int64_t)m, new_r = (int64_t)a;
        while (new_r != 0) {
            int64_t q = r / new_r;
            int64_t tmp_r = r - q * new_r;
            r = new_r;
            new_r = tmp_r;
            int64_t tmp_t = t - q * new_t;
            t = new_t;
            new_t = tmp_t;
        }
        if (r != 1) return -1;
        if (t < 0) t += (int64_t)m;
        return (int32_t)t;
        """,
        scalar_cases(
            (3, 0),
            (3, 1),
            (6, 9),
            (1, 17),
            (3, 11),
            (17, 3120),
            (65520, 65521),
            (1000003, 997),
            (12, 18),
        ),
    )

    add(
        215,
        4,
        "crt_general_pair",
        "scalar",
        "loop-state signedness error-contract bounds",
        """
        uint32_t m1 = x & 0xFFu;
        uint32_t r1 = (x >> 8) & 0xFFu;
        uint32_t m2 = y & 0xFFu;
        uint32_t r2 = (y >> 8) & 0xFFu;
        if (m1 == 0u || m2 == 0u) return -1;
        r1 %= m1;
        r2 %= m2;
        int32_t old_r = (int32_t)m1, cur_r = (int32_t)m2;
        int32_t old_s = 1, cur_s = 0;
        while (cur_r != 0) {
            int32_t q = old_r / cur_r;
            int32_t nr = old_r - q * cur_r;
            old_r = cur_r;
            cur_r = nr;
            int32_t ns = old_s - q * cur_s;
            old_s = cur_s;
            cur_s = ns;
        }
        int32_t g = old_r;
        int32_t diff = (int32_t)r2 - (int32_t)r1;
        if (diff % g != 0) return -2;
        int32_t m2g = (int32_t)m2 / g;
        int64_t k = ((int64_t)(diff / g) * (int64_t)old_s) % m2g;
        if (k < 0) k += m2g;
        int64_t ans = (int64_t)r1 + (int64_t)m1 * k;
        return (int32_t)ans;
        """,
        scalar_cases(
            (0x0100, 0x0105),
            (0x0203, 0x0305),
            (0x0106, 0x0409),
            (0x0206, 0x0509),
            (0x0001, 0x0001),
            (0xFEFF, 0xFDFE),
            (0x050C, 0x0910),
            (0x070C, 0x0810),
        ),
    )

    add(
        216,
        4,
        "civil_date_to_ordinal",
        "scalar",
        "signedness rounding bounds error-contract",
        """
        static const uint8_t MDAYS[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
        uint32_t year = x & 0x1FFFu;
        uint32_t month = y & 0x0Fu;
        uint32_t day = (y >> 4) & 0x1Fu;
        if (month < 1u || month > 12u || day < 1u) return -2147483647 - 1;
        uint32_t leap = ((year % 4u == 0u && year % 100u != 0u) || (year % 400u == 0u)) ? 1u : 0u;
        uint32_t maxd = (uint32_t)MDAYS[month - 1u] + (month == 2u ? leap : 0u);
        if (day > maxd) return -2147483647 - 1;
        int32_t y_adj = (int32_t)year - (month <= 2u ? 1 : 0);
        int32_t era = (y_adj >= 0 ? y_adj : y_adj - 399) / 400;
        uint32_t yoe = (uint32_t)(y_adj - era * 400);
        uint32_t mp = month > 2u ? month - 3u : month + 9u;
        uint32_t doy = (153u * mp + 2u) / 5u + day - 1u;
        uint32_t doe = yoe * 365u + yoe / 4u - yoe / 100u + doy;
        return era * 146097 + (int32_t)doe - 719468;
        """,
        scalar_cases(
            (1970, (1 << 4) | 1),
            (2000, (29 << 4) | 2),
            (1900, (29 << 4) | 2),
            (2024, (31 << 4) | 12),
            (2023, (31 << 4) | 4),
            (0, (1 << 4) | 1),
            (2400, (1 << 4) | 3),
            (1969, (31 << 4) | 12),
            (2025, 0),
        ),
    )

    add(
        217,
        4,
        "bilinear_q4_sample",
        "read",
        "bit-fields rounding bounds indirect-indexing",
        """
        if (n < 6) return -1;
        uint32_t w = p[0];
        uint32_t h = p[1];
        if (w == 0u || h == 0u || w > 8u || h > 8u) return -1;
        if ((size_t)w * (size_t)h > n - 6u) return -2;
        uint32_t fx = ((uint32_t)p[2] << 8) | p[3];
        uint32_t fy = ((uint32_t)p[4] << 8) | p[5];
        uint32_t x0 = fx >> 4;
        uint32_t wx = fx & 15u;
        uint32_t y0 = fy >> 4;
        uint32_t wy = fy & 15u;
        uint32_t x1 = (x0 + 1u < w) ? (x0 + 1u) : (w - 1u);
        if (x0 >= w) {
            x0 = w - 1u;
            x1 = x0;
            wx = 0u;
        }
        uint32_t y1 = (y0 + 1u < h) ? (y0 + 1u) : (h - 1u);
        if (y0 >= h) {
            y0 = h - 1u;
            y1 = y0;
            wy = 0u;
        }
        const uint8_t *grid = p + 6;
        uint32_t c00 = grid[y0 * w + x0];
        uint32_t c10 = grid[y0 * w + x1];
        uint32_t c01 = grid[y1 * w + x0];
        uint32_t c11 = grid[y1 * w + x1];
        uint32_t top = c00 * (16u - wx) + c10 * wx;
        uint32_t bot = c01 * (16u - wx) + c11 * wx;
        uint32_t blend = top * (16u - wy) + bot * wy;
        return (int32_t)((blend + 128u) >> 8);
        """,
        read_cases(
            b"",
            b"\x00\x02\x00\x00\x00\x00",
            b"\x02\x02\x00\x08\x00\x08\x00\x10\x20",
            b"\x02\x02\x00\x08\x00\x08\x00\x10\x20\x30",
            b"\x02\x02\x00\x00\x00\x00\x0a\x14\x1e\x28",
            b"\x02\x02\x00\x50\x00\x50\x0a\x14\x1e\x28",
            b"\x03\x02\x00\x14\x00\x0c\x00\x40\x80\x20\x60\xff",
            b"\x01\x01\x00\x07\x00\x09\xab",
        ),
    )

    add(
        218,
        4,
        "bigint_sub_abs_le",
        "write",
        "buffer-writes loop-state bounds signedness",
        """
        if (n < 2 || (n & 1u) != 0u) return -1000;
        size_t k = n / 2u;
        int swap_dir = 0;
        if (x & 1u) {
            for (size_t i = k; i > 0; i--) {
                if (p[i - 1] != p[k + i - 1]) {
                    if (p[i - 1] < p[k + i - 1]) swap_dir = 1;
                    break;
                }
            }
        }
        uint32_t borrow = 0;
        int32_t nonzero = 0;
        for (size_t i = 0; i < k; i++) {
            uint32_t lhs = swap_dir ? p[k + i] : p[i];
            uint32_t rhs = swap_dir ? p[i] : p[k + i];
            int32_t diff = (int32_t)lhs - (int32_t)rhs - (int32_t)borrow;
            if (diff < 0) {
                diff += 256;
                borrow = 1u;
            } else {
                borrow = 0u;
            }
            p[i] = (uint8_t)diff;
            if (diff != 0) nonzero++;
        }
        if (swap_dir || borrow) return -nonzero - 1;
        return nonzero;
        """,
        write_cases(
            (0, b""),
            (0, b"\x01\x02\x03"),
            (0, b"\x05\x00\x05\x00"),
            (0, b"\x00\x01\x01\x00"),
            (0, b"\x01\x00\x02\x00"),
            (1, b"\x01\x00\x02\x00"),
            (1, b"\x00\x00\x01\xff\xff\x00"),
            (0, b"\x00\x00\x00\x01\x00\x00"),
        ),
    )

    add(
        219,
        4,
        "multiradix_mul_add_le",
        "write",
        "buffer-writes loop-state bounds error-contract",
        """
        static const uint16_t BASES[4] = {10, 16, 100, 256};
        if (n == 0) return -1;
        uint32_t base = BASES[(x >> 24) & 3u];
        for (size_t i = 0; i < n; i++) {
            if ((uint32_t)p[i] >= base) return -2;
        }
        uint32_t mul = x & 0xFFu;
        uint32_t carry = (x >> 8) & 0xFFu;
        for (size_t i = 0; i < n; i++) {
            uint32_t acc = (uint32_t)p[i] * mul + carry;
            p[i] = (uint8_t)(acc % base);
            carry = acc / base;
        }
        return (int32_t)carry;
        """,
        write_cases(
            (3, b""),
            (0x00000103, b"\x09\x09\x09"),
            (0x00000002, b"\x05\x0a\x01"),
            (0x01000507, b"\x0f\x0e\x0d"),
            (0x02000309, b"\x63\x32\x01"),
            (0x02000101, b"\x64\x00"),
            (0x030001FF, b"\xff\xff\x01"),
        ),
        bytes(range(12)),
    )

    # --- Stage 5 (5 functions: r220-r224) ---

    add(
        220,
        5,
        "stern_brocot_approx",
        "scalar",
        "loop-state bounds rounding tie-breaking",
        """
        uint32_t num = x & 0x3FFu;
        uint32_t max_den = y & 0x3Fu;
        uint32_t den = (y >> 6) & 0x3FFu;
        if (max_den == 0u || den == 0u) return -1;
        uint32_t whole = num / den;
        uint32_t rem = num % den;
        if (rem == 0u) return (int32_t)((whole << 16) | 1u);
        uint32_t ga = rem, gb = den;
        while (gb != 0u) {
            uint32_t gt = ga % gb;
            ga = gb;
            gb = gt;
        }
        rem /= ga;
        den /= ga;
        uint32_t lo_p = 0, lo_q = 1;
        uint32_t hi_p = 1, hi_q = 1;
        uint32_t best_p = 0, best_q = 1;
        int exact = 0;
        while (lo_q + hi_q <= max_den) {
            uint32_t mp = lo_p + hi_p;
            uint32_t mq = lo_q + hi_q;
            uint64_t lhs = (uint64_t)rem * (uint64_t)mq;
            uint64_t rhs = (uint64_t)mp * (uint64_t)den;
            if (lhs == rhs) {
                best_p = mp;
                best_q = mq;
                exact = 1;
                break;
            }
            if (lhs < rhs) {
                uint64_t d_hi = (uint64_t)hi_p * den - (uint64_t)rem * hi_q;
                uint64_t d_lo = (uint64_t)rem * lo_q - (uint64_t)lo_p * den;
                uint64_t k = d_hi / d_lo;
                uint64_t kcap = (uint64_t)(max_den - hi_q) / lo_q;
                if (k > kcap) k = kcap;
                hi_p += (uint32_t)k * lo_p;
                hi_q += (uint32_t)k * lo_q;
                if ((uint64_t)hi_p * den == (uint64_t)rem * hi_q) {
                    best_p = hi_p;
                    best_q = hi_q;
                    exact = 1;
                    break;
                }
            } else {
                uint64_t d_hi = (uint64_t)hi_p * den - (uint64_t)rem * hi_q;
                uint64_t d_lo = (uint64_t)rem * lo_q - (uint64_t)lo_p * den;
                uint64_t k = d_lo / d_hi;
                uint64_t kcap = (uint64_t)(max_den - lo_q) / hi_q;
                if (k > kcap) k = kcap;
                lo_p += (uint32_t)k * hi_p;
                lo_q += (uint32_t)k * hi_q;
                if ((uint64_t)lo_p * den == (uint64_t)rem * lo_q) {
                    best_p = lo_p;
                    best_q = lo_q;
                    exact = 1;
                    break;
                }
            }
        }
        if (!exact) {
            uint64_t err_lo = ((uint64_t)rem * lo_q - (uint64_t)lo_p * den) * hi_q;
            uint64_t err_hi = ((uint64_t)hi_p * den - (uint64_t)rem * hi_q) * lo_q;
            if (err_lo < err_hi || (err_lo == err_hi && lo_q <= hi_q)) {
                best_p = lo_p;
                best_q = lo_q;
            } else {
                best_p = hi_p;
                best_q = hi_q;
            }
        }
        uint32_t final_p = whole * best_q + best_p;
        return (int32_t)((final_p << 16) | best_q);
        """,
        scalar_cases(
            (1, 0),
            (1, 10),
            (314, (100 << 6) | 7),
            (355, (113 << 6) | 60),
            (1, (2 << 6) | 1),
            (2, (3 << 6) | 1),
            (13, (21 << 6) | 8),
            (707, (1000 << 6) | 12),
            (600, (200 << 6) | 5),
        ),
    )

    add(
        221,
        5,
        "matrix_det_gf_prime",
        "read",
        "nested-loops indirect-indexing error-contract bounds",
        """
        static const uint16_t PRIMES[8] = {3, 5, 7, 11, 13, 17, 29, 251};
        if (n < 3) return -1;
        uint32_t m = p[0];
        if (m < 1u || m > 5u) return -1;
        if ((size_t)2u + (size_t)m * (size_t)m > n) return -2;
        uint32_t mod = PRIMES[p[1] & 7u];
        uint32_t a[5][5];
        for (uint32_t r = 0; r < m; r++) {
            for (uint32_t c = 0; c < m; c++) {
                a[r][c] = (uint32_t)p[2u + r * m + c] % mod;
            }
        }
        uint32_t det = 1u;
        for (uint32_t col = 0; col < m; col++) {
            uint32_t piv = col;
            while (piv < m && a[piv][col] == 0u) piv++;
            if (piv == m) return 0;
            if (piv != col) {
                for (uint32_t k = col; k < m; k++) {
                    uint32_t tmp = a[col][k];
                    a[col][k] = a[piv][k];
                    a[piv][k] = tmp;
                }
                det = (mod - det) % mod;
            }
            uint32_t pv = a[col][col];
            det = (det * pv) % mod;
            uint32_t inv = 1u, base = pv, e = mod - 2u;
            while (e != 0u) {
                if (e & 1u) inv = (inv * base) % mod;
                base = (base * base) % mod;
                e >>= 1;
            }
            for (uint32_t row = col + 1u; row < m; row++) {
                uint32_t factor = (a[row][col] * inv) % mod;
                if (factor == 0u) continue;
                for (uint32_t k = col + 1u; k < m; k++) {
                    uint32_t sub = (factor * a[col][k]) % mod;
                    a[row][k] = (a[row][k] + mod - sub) % mod;
                }
            }
        }
        return (int32_t)det;
        """,
        read_cases(
            b"",
            b"\x00\x00\x01",
            b"\x06\x00\x01\x02",
            b"\x02\x02\x01\x02\x03",
            b"\x01\x03\x0f",
            b"\x02\x04\x02\x03\x05\x07",
            b"\x02\x01\x02\x04\x01\x02",
            b"\x03\x07\x00\x02\x03\x01\x04\x05\x02\x01\x06",
            bytes([4, 6, 1, 2, 0, 1, 0, 1, 3, 2, 2, 0, 1, 4, 1, 3, 2, 0]),
        ),
    )

    add(
        222,
        5,
        "poly_gcd_gf_prime",
        "read",
        "nested-loops loop-state error-contract bounds",
        """
        if (n < 4) return -1;
        uint32_t mod = p[0];
        if (mod < 2u) return -2;
        for (uint32_t d = 2u; d * d <= mod; d++) {
            if (mod % d == 0u) return -2;
        }
        uint32_t lens[2];
        lens[0] = p[1];
        lens[1] = p[2];
        if (lens[0] == 0u || lens[1] == 0u || lens[0] > 8u || lens[1] > 8u || (size_t)3u + lens[0] + lens[1] > n) {
            return -3;
        }
        uint8_t buf[2][8];
        int32_t deg[2];
        size_t off = 3u;
        for (uint32_t s = 0; s < 2u; s++) {
            for (uint32_t i = 0; i < lens[s]; i++) {
                buf[s][i] = (uint8_t)((uint32_t)p[off + i] % mod);
            }
            off += lens[s];
            int32_t d = (int32_t)lens[s] - 1;
            while (d >= 0 && buf[s][d] == 0u) d--;
            deg[s] = d;
        }
        uint32_t a = 0u, b = 1u;
        while (deg[b] >= 0) {
            uint32_t lead = buf[b][deg[b]];
            uint32_t inv = 1u;
            while ((lead * inv) % mod != 1u) inv++;
            while (deg[a] >= deg[b]) {
                int32_t sh = deg[a] - deg[b];
                uint32_t scale = ((uint32_t)buf[a][deg[a]] * inv) % mod;
                for (int32_t j = 0; j <= deg[b]; j++) {
                    uint32_t sub = (scale * (uint32_t)buf[b][j]) % mod;
                    int32_t diff = (int32_t)buf[a][j + sh] - (int32_t)sub;
                    if (diff < 0) diff += (int32_t)mod;
                    buf[a][j + sh] = (uint8_t)diff;
                }
                while (deg[a] >= 0 && buf[a][deg[a]] == 0u) deg[a]--;
            }
            uint32_t tmp = a;
            a = b;
            b = tmp;
        }
        if (deg[a] < 0) return 0;
        uint32_t inv_m = 1u;
        while (((uint32_t)buf[a][deg[a]] * inv_m) % mod != 1u) inv_m++;
        uint32_t hash = 0;
        for (int32_t i = deg[a]; i >= 0; i--) {
            uint32_t c = ((uint32_t)buf[a][i] * inv_m) % mod;
            hash = (hash * 257u + c) & 0xFFFFFFu;
        }
        return (int32_t)(((uint32_t)deg[a] << 24) | hash);
        """,
        read_cases(
            b"",
            b"\x04\x02\x02\x01\x01\x01\x01",
            b"\x01\x02\x02\x01\x01\x01\x01",
            b"\x05\x00\x02\x01\x01",
            b"\x05\x03\x02\x04\x00\x01\x04\x01",
            b"\x07\x03\x03\x01\x02\x01\x06\x00\x01",
            b"\x0b\x02\x02\x00\x00\x00\x00",
            b"\x0d\x04\x03\x02\x05\x03\x01\x02\x03\x01",
        ),
        bytes([5, 7, 11, 2, 3, 4, 0, 1, 2, 3, 4, 6]),
    )

    add(
        223,
        5,
        "piecewise_linear_interp",
        "read",
        "byte-order ordering rounding error-contract",
        """
        if (n < 11 || ((n - 3u) & 3u) != 0u) return -2147483647 - 1;
        uint32_t q = ((uint32_t)p[0] << 8) | p[1];
        uint32_t extrap = p[2] & 1u;
        size_t k = (n - 3u) / 4u;
        uint32_t prev_x = ((uint32_t)p[3] << 8) | p[4];
        for (size_t i = 1; i < k; i++) {
            uint32_t cur_x = ((uint32_t)p[3u + 4u * i] << 8) | p[4u + 4u * i];
            if (cur_x <= prev_x) return -2147483646;
            prev_x = cur_x;
        }
        uint32_t x_first = ((uint32_t)p[3] << 8) | p[4];
        int32_t y_first = (int16_t)(((uint32_t)p[5] << 8) | p[6]);
        uint32_t x_last = ((uint32_t)p[3u + 4u * (k - 1u)] << 8) | p[4u + 4u * (k - 1u)];
        int32_t y_last = (int16_t)(((uint32_t)p[5u + 4u * (k - 1u)] << 8) | p[6u + 4u * (k - 1u)]);
        size_t seg = 0;
        if (q <= x_first) {
            if (!extrap) return y_first;
            seg = 0;
        } else if (q >= x_last) {
            if (!extrap) return y_last;
            seg = k - 2u;
        } else {
            size_t lo = 0, hi = k - 1u;
            while (lo + 1u < hi) {
                size_t mid = lo + (hi - lo) / 2u;
                uint32_t mx = ((uint32_t)p[3u + 4u * mid] << 8) | p[4u + 4u * mid];
                if (mx <= q) lo = mid;
                else hi = mid;
            }
            seg = lo;
        }
        uint32_t x0 = ((uint32_t)p[3u + 4u * seg] << 8) | p[4u + 4u * seg];
        int32_t y0 = (int16_t)(((uint32_t)p[5u + 4u * seg] << 8) | p[6u + 4u * seg]);
        uint32_t x1 = ((uint32_t)p[7u + 4u * seg] << 8) | p[8u + 4u * seg];
        int32_t y1 = (int16_t)(((uint32_t)p[9u + 4u * seg] << 8) | p[10u + 4u * seg]);
        uint64_t dx = (uint64_t)(x1 - x0);
        int64_t num = ((int64_t)y1 - (int64_t)y0) * ((int64_t)q - (int64_t)x0);
        uint64_t mag = num < 0 ? (uint64_t)(-num) : (uint64_t)num;
        uint64_t quo = mag / dx;
        uint64_t rem = mag % dx;
        if (rem * 2u > dx || (rem * 2u == dx && (quo & 1u))) quo++;
        int64_t delta = num < 0 ? -(int64_t)quo : (int64_t)quo;
        int64_t res = (int64_t)y0 + delta;
        if (res > 32767) res = 32767;
        if (res < -32768) res = -32768;
        return (int32_t)res;
        """,
        read_cases(
            b"",
            b"\x00\x05\x00\x00\x00\x00\x00",
            b"\x00\x05\x00\x00\x0a\x00\x00\x00\x0a\x00\x10",
            b"\x00\x05\x00\x00\x00\x00\x00\x00\x0a\x00\x03",
            b"\x00\x05\x00\x00\x00\x00\x00\x00\x0a\x00\x05",
            b"\x00\x01\x00\x00\x0a\x00\x14\x00\x14\x00\x28",
            b"\x00\x01\x01\x00\x0a\x00\x14\x00\x14\x00\x28",
            b"\x00\x19\x01\x00\x00\xff\xf6\x00\x0a\x00\x0a\x00\x14\x00\x00",
            b"\xff\xff\x01\x00\x00\x00\x00\x00\x01\x7f\xff",
        ),
    )

    add(
        224,
        5,
        "bigint_divmod_round_be",
        "write",
        "buffer-writes loop-state rounding error-contract",
        """
        uint32_t d = x & 0xFFFFu;
        uint32_t rmode = (x >> 16) & 3u;
        if (n == 0 || d == 0u) return -1;
        uint32_t rem = 0;
        for (size_t i = 0; i < n; i++) {
            uint32_t cur = (rem << 8) | p[i];
            p[i] = (uint8_t)(cur / d);
            rem = cur % d;
        }
        int inc = 0;
        if (rmode == 1u) {
            inc = (rem != 0u);
        } else if (rmode == 2u) {
            inc = (2u * rem > d) || (2u * rem == d && (p[n - 1u] & 1u) != 0u);
        } else if (rmode == 3u) {
            inc = (2u * rem >= d);
        }
        if (inc) {
            uint32_t carry = 1u;
            for (size_t i = n; i > 0 && carry != 0u; i--) {
                uint32_t sum = (uint32_t)p[i - 1u] + carry;
                p[i - 1u] = (uint8_t)(sum & 0xFFu);
                carry = sum >> 8;
            }
            if (carry != 0u) return -2;
        }
        return (int32_t)rem;
        """,
        write_cases(
            (3, b""),
            (0, b"\x01\x02"),
            (10, b"\x01\x00"),
            (0x00010004, b"\x00\x05"),
            (0x00020004, b"\x00\x06"),
            (0x00020004, b"\x00\x0a"),
            (0x00030004, b"\x00\x0a"),
            (0x00010001, b"\xff\xff"),
            (0x00020002, b"\xff\xff\xff"),
            (0x0002FFFF, b"\x12\x34\x56\x78"),
        ),
    )

    return rows
