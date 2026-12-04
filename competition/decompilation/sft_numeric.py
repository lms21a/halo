"""Training sources and hand-checked witnesses for numeric."""

from corpus import Item, read_cases, scalar_cases, write_cases


def items() -> list[tuple[Item, int, bytes]]:
    return [
        (
            Item(
                "s167",
                "billable_half_hours",
                "numeric",
                "scalar",
                """
                uint32_t minutes = x & 65535u;
                return (int32_t)(minutes / 30u + (minutes % 30u != 0u));
                """,
                scalar_cases(
                    (61, 0),
                    (60, 0),
                    (0, 0),
                    (65535, 0),
                ),
                stage=1,
                skills=("rounding", "bounds"),
            ),
            3,
            b"",
        ),
        (
            Item(
                "s168",
                "headroom_after_reserve",
                "numeric",
                "scalar",
                """
                uint32_t capacity = x & 65535u, reserved = y & 65535u;
                return capacity > reserved ? (int32_t)(capacity - reserved) : 0;
                """,
                scalar_cases(
                    (80, 13),
                    (3, 5),
                    (9, 9),
                    (65535, 0),
                ),
                stage=1,
                skills=("bounds", "saturation"),
            ),
            67,
            b"",
        ),
        (
            Item(
                "s169",
                "rectangular_frame_tiles",
                "numeric",
                "scalar",
                """
                uint32_t width = x & 65535u, height = y & 65535u;
                if (!width || !height) return 0;
                if (width == 1u) return (int32_t)height;
                if (height == 1u) return (int32_t)width;
                return (int32_t)(2u * (width + height) - 4u);
                """,
                scalar_cases(
                    (7, 4),
                    (0, 9),
                    (4, 0),
                    (1, 13),
                    (9, 1),
                    (2, 2),
                ),
                stage=2,
                skills=("bounds", "early-exit"),
            ),
            18,
            b"",
        ),
        (
            Item(
                "s170",
                "connecting_platforms",
                "numeric",
                "scalar",
                """
                int32_t from = (int32_t)(x & 63u), to = (int32_t)(y & 63u);
                int32_t clockwise = (to - from + 64) % 64;
                return clockwise <= 32 ? clockwise : clockwise - 64;
                """,
                scalar_cases(
                    (3, 61),
                    (0, 32),
                    (63, 0),
                    (7, 7),
                ),
                stage=2,
                skills=("ordering", "signedness"),
            ),
            -6,
            b"",
        ),
        (
            Item(
                "s171",
                "tray_overhang",
                "numeric",
                "scalar",
                """
                uint32_t length = x & 4095u;
                uint32_t pitch = y & 255u;
                if (pitch == 0) return -1;
                uint32_t slots = (length + 1u) / (pitch + 1u);
                return (int32_t)(length - slots * pitch);
                """,
                scalar_cases(
                    (23, 5),
                    (0, 4),
                    (6, 0),
                    (5, 5),
                ),
                stage=2,
                skills=("signedness", "bounds", "rounding"),
            ),
            3,
            b"",
        ),
        (
            Item(
                "s172",
                "coupled_paint_mix",
                "numeric",
                "scalar",
                """
                uint32_t white = x & 255u, black = (x >> 8) & 255u;
                uint32_t loads = (y & 15u) + 1u;
                uint32_t total = loads * white + black;
                return (int32_t)((total + (loads + 1u) / 2u) / (loads + 1u));
                """,
                scalar_cases(
                    (20500, 2),
                    (0, 15),
                    (65535, 0),
                    (1, 0),
                ),
                stage=3,
                skills=("bit-fields", "rounding"),
            ),
            35,
            b"",
        ),
        (
            Item(
                "s173",
                "wrapped_meter_usage",
                "numeric",
                "read",
                """
                uint32_t usage = 0;
                for (size_t i = 1; i < n; ++i) {
                    uint32_t now = p[i] % 100u, last = p[i - 1] % 100u;
                    usage += (now + 100u - last) % 100u;
                }
                return (int32_t)usage;
                """,
                read_cases(
                    [96, 4, 15, 12],
                    b"",
                    [100],
                    [99, 0],
                ),
                stage=3,
                skills=("bounds", "loop-state", "ordering"),
            ),
            116,
            bytes([96, 4, 15, 12]),
        ),
        (
            Item(
                "s174",
                "rounded_tenths_spread",
                "numeric",
                "read",
                """
                if (!n) return -1;
                uint32_t low = 26, high = 0;
                for (size_t i = 0; i < n; ++i) {
                    uint32_t tick = ((uint32_t)p[i] + 5u) / 10u;
                    if (tick < low) low = tick;
                    if (tick > high) high = tick;
                }
                return (int32_t)(high - low);
                """,
                read_cases(
                    [14, 15, 35, 34],
                    b"",
                    [255],
                    [4, 5],
                ),
                stage=3,
                skills=("rounding", "ordering", "loop-state"),
            ),
            3,
            bytes([14, 15, 35, 34]),
        ),
        (
            Item(
                "s175",
                "fraction_of_tray",
                "numeric",
                "scalar",
                """
                uint32_t part = x & 65535u, whole = y & 65535u;
                if (!whole || part > whole) return -1;
                uint32_t q = 100u * part / whole, rem = 100u * part % whole;
                return (int32_t)(q + (2u * rem > whole || (2u * rem == whole && (q & 1u))));
                """,
                scalar_cases(
                    (3, 8),
                    (1, 8),
                    (9, 8),
                    (0, 0),
                    (1, 3),
                ),
                stage=3,
                skills=("rounding", "bounds", "early-exit"),
            ),
            38,
            b"",
        ),
        (
            Item(
                "s176",
                "daylight_overlap",
                "numeric",
                "scalar",
                """
                uint32_t a = x & 255u, b = (x >> 8) & 255u;
                uint32_t c = y & 255u, d = (y >> 8) & 255u;
                if (a > b || c > d) return -1;
                uint32_t first = a > c ? a : c, last = b < d ? b : d;
                return last > first ? (int32_t)(last - first) : 0;
                """,
                scalar_cases(
                    (5128, 6413),
                    (521, 1),
                    (2053, 3080),
                    (1025, 2566),
                ),
                stage=3,
                skills=("bit-fields", "ordering", "bounds"),
            ),
            7,
            b"",
        ),
        (
            Item(
                "s177",
                "capped_fare_budget",
                "numeric",
                "read",
                """
                uint32_t spent = 0, trips = 0;
                for (size_t i = 0; i < n; ++i) {
                    if (!p[i]) { spent = 0; continue; }
                    uint32_t charge = p[i] > 12 ? 12u : p[i];
                    if (spent + charge <= 25u) {
                        spent += charge;
                        ++trips;
                    }
                }
                return (int32_t)(trips * 32u + spent);
                """,
                read_cases(
                    [18, 11, 4, 1, 0, 19, 10],
                    [0],
                    [25, 25, 25],
                    b"",
                ),
                stage=4,
                skills=("loop-state", "saturation", "bounds"),
            ),
            182,
            bytes([18, 11, 4, 1, 0, 19, 10]),
        ),
        (
            Item(
                "s178",
                "squared_step_energy",
                "numeric",
                "read",
                """
                uint32_t energy = 0;
                for (size_t i = 1; i < n; ++i) {
                    int32_t d = (int32_t)p[i] - p[i - 1];
                    energy += (uint32_t)(d * d);
                    if (energy >= 4095u) return 4095;
                }
                return (int32_t)energy;
                """,
                read_cases(
                    [10, 15, 13, 23],
                    [0, 255],
                    [1, 1],
                    b"",
                ),
                stage=4,
                skills=("signedness", "loop-state", "saturation"),
            ),
            129,
            bytes([10, 15, 13, 23]),
        ),
        (
            Item(
                "s179",
                "bucketed_purchase_change",
                "numeric",
                "scalar",
                """
                uint32_t price = x & 65535u, tender = y & 65535u;
                if (price > tender) return -1;
                uint32_t change = tender - price;
                uint32_t coins = change / 25u;
                change %= 25u;
                coins += change / 10u;
                change %= 10u;
                return (int32_t)(coins + change / 5u + change % 5u);
                """,
                scalar_cases(
                    (22, 64),
                    (15, 14),
                    (13, 13),
                    (0, 24),
                ),
                stage=4,
                skills=("loop-state", "rounding", "bounds"),
            ),
            5,
            b"",
        ),
        (
            Item(
                "s180",
                "spring_settling_distance",
                "numeric",
                "read",
                """
                if (!n) return 0;
                int32_t position = p[0], distance = 0;
                for (size_t i = 1; i < n; ++i) {
                    int32_t delta = ((int32_t)p[i] - position) / 2;
                    position += delta;
                    distance += delta < 0 ? -delta : delta;
                }
                return distance;
                """,
                read_cases(
                    [10, 21, 0, 8],
                    [7],
                    [10, 9, 11],
                    b"",
                ),
                stage=4,
                skills=("recurrence", "rounding", "signedness"),
            ),
            12,
            bytes([10, 21, 0, 8]),
        ),
        (
            Item(
                "s181",
                "redistribute_rounding_dust",
                "numeric",
                "write",
                """
                uint32_t divisor = (x & 15u) + 1u, remainder = 0;
                for (size_t i = 0; i < n; ++i) {
                    remainder += p[i] % divisor;
                    p[i] = (uint8_t)(p[i] / divisor);
                }
                for (size_t i = n; i > 0 && remainder >= divisor; --i) {
                    ++p[i - 1];
                    remainder -= divisor;
                }
                return (int32_t)remainder;
                """,
                write_cases(
                    (3, [7, 2, 9, 6]),
                    (0, [255]),
                    (15, b""),
                    (2, [1, 1, 1]),
                ),
                stage=5,
                skills=("buffer-writes", "rounding", "loop-state", "bounds"),
            ),
            0,
            bytes([1, 0, 3, 2]),
        ),
        (
            Item(
                "s182",
                "project_clipped_curvature",
                "numeric",
                "read",
                """
                if (n < 3) return -1;
                int32_t bends = 0;
                for (size_t i = 2; i < n; ++i) {
                    int32_t bend = p[i] - 2 * (int32_t)p[i - 1] + p[i - 2];
                    if (bend < -12) bend = -12;
                    if (bend > 12) bend = 12;
                    bends += bend;
                }
                int32_t count = (int32_t)n - 2;
                int32_t curve = (bends + (bends < 0 ? -count / 2 : count / 2)) / count;
                int32_t level = p[n - 1], slope = level - p[n - 2], clipped = 0;
                for (int step = 0; step < 4; ++step) {
                    slope += curve;
                    level += slope;
                    if (level < 0) { clipped -= level; level = 0; }
                    if (level > 255) { clipped += level - 255; level = 255; }
                }
                return clipped * 256 + level;
                """,
                read_cases(
                    [243, 228, 241, 247, 250],
                    [12, 27, 14, 8, 5],
                    [20, 21, 22, 24],
                    [7, 7, 7],
                    [10, 11],
                    b"",
                ),
                stage=5,
                skills=("loop-state", "recurrence", "rounding", "saturation"),
            ),
            4607,
            bytes([243, 228, 241, 247, 250]),
        ),
    ]
