"""Training sources and hand-checked witnesses for representation."""

from corpus import Item, read_cases, scalar_cases, write_cases


def items() -> list[tuple[Item, int, bytes]]:
    return [
        (
            Item(
                "s183",
                "excess_three_digit",
                "representation",
                "scalar",
                """
                uint32_t digit = (x >> (4u * (y & 7u))) & 15u;
                if (digit < 3u || digit > 12u) return -1;
                return (int32_t)(digit - 3u);
                """,
                scalar_cases(
                    (192, 1),
                    (2, 0),
                    (13, 0),
                    (3, 0),
                    (1610612736, 15),
                ),
                stage=1,
                skills=("bit-fields", "bounds", "error-contract"),
            ),
            9,
            b"",
        ),
        (
            Item(
                "s184",
                "quarter_hour_slot",
                "representation",
                "scalar",
                """
                uint32_t hour = (x >> 2) & 31u;
                if (hour >= 24u) return -1;
                return (int32_t)(hour * 60u + (x & 3u) * 15u);
                """,
                scalar_cases(
                    (74, 0),
                    (95, 2),
                    (96, 0),
                    (127, 0),
                ),
                stage=1,
                skills=("bit-fields", "bounds"),
            ),
            1110,
            b"",
        ),
        (
            Item(
                "s185",
                "joined_low_lanes",
                "representation",
                "scalar",
                """
                return (int32_t)(((x & 31u) << 6) | (y & 63u));
                """,
                scalar_cases(
                    (35, 69),
                    (31, 63),
                    (32, 64),
                    (4294967295, 0),
                ),
                stage=1,
                skills=("bit-fields", "packed-output"),
            ),
            197,
            b"",
        ),
        (
            Item(
                "s186",
                "packed_ruler_delta",
                "representation",
                "scalar",
                """
                int32_t coarse = (int32_t)((x >> 8) & 255u) - (int32_t)((y >> 8) & 255u);
                int32_t fine = (int32_t)(x & 15u) - (int32_t)(y & 15u);
                return coarse * 16 + fine;
                """,
                scalar_cases(
                    (531, 1036),
                    (256, 15),
                    (65295, 0),
                    (0, 65295),
                ),
                stage=2,
                skills=("signedness", "bit-fields"),
            ),
            -41,
            b"",
        ),
        (
            Item(
                "s187",
                "read_word_change_markers",
                "representation",
                "read",
                """
                if (n < 2) return -1;
                uint32_t changed = p[0] ^ p[1];
                return (int32_t)((changed & 15u) | ((changed >> 4) << 8));
                """,
                read_cases(
                    [83, 248],
                    b"",
                    [42],
                    [15, 15],
                ),
                stage=2,
                skills=("byte-order", "bit-fields", "bounds"),
            ),
            2571,
            bytes([83, 248]),
        ),
        (
            Item(
                "s188",
                "spaced_triplet",
                "representation",
                "scalar",
                """
                uint32_t lane = (y & 1u) * 4u;
                return (int32_t)((((x >> lane) & 1u) << 10)
                               | (((x >> (lane + 1u)) & 1u) << 5)
                               | ((x >> (lane + 2u)) & 1u));
                """,
                scalar_cases(
                    (99, 1),
                    (3, 0),
                    (0, 1),
                    (255, 0),
                ),
                stage=2,
                skills=("bit-fields", "packed-output"),
            ),
            33,
            b"",
        ),
        (
            Item(
                "s189",
                "biquinary_digit",
                "representation",
                "read",
                """
                if (n != 1) return -1;
                uint32_t low = p[0] & 31u, group = p[0] >> 5;
                if (!low || (low & (low - 1u)) || (group != 1u && group != 2u)) return -1;
                int32_t digit = group == 2u ? 5 : 0;
                while (low > 1u) { low >>= 1; ++digit; }
                return digit;
                """,
                read_cases(
                    [72],
                    [33],
                    [96],
                    [67],
                    [136],
                    [32, 0],
                    b"",
                ),
                stage=3,
                skills=("bit-fields", "bounds", "error-contract", "loop-state"),
            ),
            8,
            bytes([72]),
        ),
        (
            Item(
                "s190",
                "unpack_balanced_quads",
                "representation",
                "write",
                """
                size_t count = n < 8 ? n : 8;
                int32_t balance = 0;
                for (size_t i = 0; i < count; ++i) {
                    uint32_t digit = (x >> (4u * i)) & 15u;
                    p[i] = (uint8_t)(digit + 48u);
                    balance += (i & 1u) ? -(int32_t)digit : (int32_t)digit;
                }
                return balance;
                """,
                write_cases(
                    (1443, b"..."),
                    (0, b""),
                    (4294967295, b"0123456789"),
                ),
                stage=3,
                skills=("bit-fields", "buffer-writes", "loop-state"),
            ),
            -2,
            bytes([51, 58, 53]),
        ),
        (
            Item(
                "s191",
                "bitplane_disagreement",
                "representation",
                "read",
                """
                if (n < 2) return 0;
                uint32_t changed = 0, same = 255;
                for (size_t i = 1; i < n; ++i) {
                    changed |= p[i] ^ p[i - 1];
                    same &= p[i];
                }
                return (int32_t)((same & p[0]) * 256u + changed);
                """,
                read_cases(
                    [112, 113, 119],
                    [255],
                    [255, 255],
                    b"",
                ),
                stage=3,
                skills=("bit-fields", "loop-state", "bounds"),
            ),
            28679,
            bytes([112, 113, 119]),
        ),
        (
            Item(
                "s192",
                "alternating_lane_words",
                "representation",
                "read",
                """
                uint32_t even = 0, odd = 0;
                for (size_t i = 1; i < n; i += 2) {
                    uint32_t word = (uint32_t)p[i - 1] * 256u + p[i];
                    even ^= word & 0x5555u;
                    odd |= word & 0xaaaau;
                }
                return (int32_t)(even | odd);
                """,
                read_cases(
                    [16, 35, 17, 3, 255],
                    [1],
                    [255, 255, 255, 255],
                    b"",
                ),
                stage=4,
                skills=("byte-order", "bit-fields", "loop-state", "packed-output"),
            ),
            290,
            bytes([16, 35, 17, 3, 255]),
        ),
    ]
