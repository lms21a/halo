"""C sources and differential test inputs for the assembly recovery pilot."""

import random
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from textwrap import dedent, indent

Case = tuple[int, int, bytes]
_SIGNATURES = {
    "scalar": "int32_t f(uint32_t x, uint32_t y)",
    "read": "int32_t f(const uint8_t *p, size_t n)",
    "write": "int32_t f(uint8_t *p, size_t n, uint32_t x)",
}


@dataclass(frozen=True)
class Item:
    id: str
    name: str
    category: str
    kind: str
    body: str
    boundaries: tuple[Case, ...]
    alphabet: bytes = b""
    stage: int = field(kw_only=True)
    skills: tuple[str, ...] = field(kw_only=True)

    @property
    def signature(self) -> str:
        return _SIGNATURES[self.kind]

    @property
    def source(self) -> str:
        body = indent(dedent(self.body).strip(), "    ")
        return f"{self.signature} {{\n{body}\n}}\n"


def scalar_cases(*pairs: tuple[int, int]) -> tuple[Case, ...]:
    return tuple((x, y, b"") for x, y in pairs)


def read_cases(*inputs: Sequence[int]) -> tuple[Case, ...]:
    return tuple((0, 0, bytes(payload)) for payload in inputs)


def write_cases(*pairs: tuple[int, Sequence[int]]) -> tuple[Case, ...]:
    return tuple((x, 0, bytes(payload)) for x, payload in pairs)


def items() -> list[Item]:
    """Each source uses one ABI and only data visible in the disassembly."""
    return [
        Item(
            "f01",
            "signed_sensor",
            "integer",
            "read",
            """
            if (n < 2) return -4096;
            int v = p[0] | ((p[1] & 15) << 8);
            return v >= 2048 ? v - 4096 : v;
        """,
            read_cases(b"", b"\xff", b"\0\0", b"\xff\x07", b"\0\x08", b"\xff\xff", b"\0\xf8!", b"\x01\xf0"),
            stage=1,
            skills=("signedness", "bit-fields", "bounds"),
        ),
        Item(
            "f02",
            "interleave_nibbles",
            "integer",
            "scalar",
            """
            unsigned int v = 0;
            for (unsigned int i = 0; i < 4; i++) {
                v |= ((x >> i) & 1u) << (2 * i);
                v |= ((y >> i) & 1u) << (2 * i + 1);
            }
            return (int32_t)v;
        """,
            scalar_cases((0, 0), (1, 0), (0, 1), (8, 8), (15, 0), (0, 15), (16, 16)),
            stage=2,
            skills=("bit-fields", "loop-state"),
        ),
        Item(
            "f03",
            "rotate_word",
            "integer",
            "scalar",
            """
            uint32_t v = x & 65535u;
            uint32_t k = y & 15u;
            return (int32_t)(((v << k) | (v >> ((16u - k) & 15u))) & 65535u);
        """,
            scalar_cases((1, 0), (1, 15), (1, 16), (1, 17), (0x8000, 1), (0xFFFF0001, 0xFFFFFFFF), (0x55AA, 8)),
            stage=1,
            skills=("bit-fields", "bounds"),
        ),
        Item(
            "f04",
            "round_fixed_point",
            "integer",
            "scalar",
            """
            uint32_t product = (x & 65535u) * (y & 255u);
            uint32_t whole = product >> 8;
            uint32_t rest = product & 255u;
            if (rest > 128 || (rest == 128 && (whole & 1u))) whole++;
            return (int32_t)whole;
        """,
            scalar_cases(
                (0, 255), (127, 1), (128, 1), (129, 1), (383, 1), (384, 1), (385, 1), (65535, 255), (65537, 257)
            ),
            stage=2,
            skills=("rounding", "bit-fields", "tie-breaking"),
        ),
        Item(
            "f05",
            "measurement_band",
            "branch",
            "scalar",
            """
            uint32_t v = x & 65535u;
            uint32_t threshold = (y & 255u) + 10u;
            if (v < threshold) return 0;
            if (v <= threshold * 2u) return 1;
            if (v < threshold * 4u) return 2;
            return 3;
        """,
            scalar_cases(
                (9, 0), (10, 0), (19, 0), (20, 0), (21, 0), (39, 0), (40, 0), (41, 0), (265, 255), (264, 255)
            ),
            stage=1,
            skills=("bounds", "bit-fields"),
        ),
        Item(
            "f06",
            "circular_interval",
            "branch",
            "scalar",
            """
            uint32_t value = x & 255u;
            uint32_t lo = y & 255u;
            uint32_t hi = (y >> 8) & 255u;
            if (lo <= hi) return value >= lo && value <= hi;
            return value >= lo || value <= hi;
        """,
            scalar_cases(
                (9, 0x140A),
                (10, 0x140A),
                (20, 0x140A),
                (21, 0x140A),
                (50, 0x0A14),
                (15, 0x0A14),
                (0, 0x0A14),
                (5, 0x0505),
                (6, 0x0505),
            ),
            stage=1,
            skills=("bounds", "bit-fields"),
        ),
        Item(
            "f07",
            "calendar_length",
            "branch",
            "scalar",
            """
            if (x == 2) {
                int leap = (y % 4u == 0 && y % 100u != 0) || y % 400u == 0;
                return 28 + leap;
            }
            if (x == 0 || x > 12) return -1;
            if (x == 4 || x == 6 || x == 9 || x == 11) return 30;
            return 31;
        """,
            scalar_cases(
                *[(month, 2024) for month in range(14)], (2, 1900), (2, 2000), (2, 2023), (2, 2100), (2, 2400)
            ),
            stage=2,
            skills=("bounds", "error-contract"),
        ),
        Item(
            "f08",
            "nearest_grid_line",
            "branch",
            "scalar",
            """
            uint32_t v = x & 65535u;
            uint32_t step = (y & 255u) + 1u;
            uint32_t lo = v - v % step;
            return (int32_t)(2u * (v - lo) <= step ? lo : lo + step);
        """,
            scalar_cases((0, 5), (2, 5), (3, 5), (4, 5), (6, 5), (9, 5), (65535, 255), (65535, 0), (4, 4)),
            stage=2,
            skills=("rounding", "tie-breaking"),
        ),
        Item(
            "f09",
            "first_decrease",
            "loop",
            "read",
            """
            for (size_t i = 1; i < n; i++) {
                if (p[i] < p[i - 1]) return (int32_t)i;
            }
            return -1;
        """,
            read_cases(b"", b"a", b"aa", b"ba", b"abcdc", b"bbab", b"\x7f\x80", b"abc"),
            stage=2,
            skills=("loop-state", "early-exit", "ordering"),
        ),
        Item(
            "f10",
            "longest_plateau",
            "loop",
            "read",
            """
            size_t best = 0, run = 0;
            for (size_t i = 0; i < n; i++) {
                run = (i && p[i] == p[i - 1]) ? run + 1 : 1;
                if (run > best) best = run;
            }
            return (int32_t)best;
        """,
            read_cases(b"", b"a", b"ab", b"abbbb", b"aaabb", b"abbcccaa", b"x" * 64),
            b"abc",
            stage=2,
            skills=("loop-state", "bounds"),
        ),
        Item(
            "f11",
            "last_local_peak",
            "loop",
            "read",
            """
            int32_t last = -1;
            for (size_t i = 1; i + 1 < n; i++) {
                if (p[i] > p[i - 1] && p[i] > p[i + 1]) last = (int32_t)i;
            }
            return last;
        """,
            read_cases(b"", b"a", b"az", b"aza", b"azza", b"azaya", b"zyx", b"\0\xff\x80"),
            stage=2,
            skills=("ordering", "loop-state"),
        ),
        Item(
            "f12",
            "weighted_digit_sum",
            "loop",
            "read",
            """
            int32_t sum = 0;
            for (size_t i = 0; i < n; i++) {
                if (p[i] < '0' || p[i] > '9') break;
                sum += (p[i] - '0') * ((i & 1) ? 1 : 3);
            }
            return sum;
        """,
            read_cases(b"", b"x9", b"1", b"12", b"21", b"123x9", b"0/9", b"9:2"),
            b"01239/:",
            stage=2,
            skills=("early-exit", "loop-state"),
        ),
        Item(
            "f13",
            "record_length",
            "layout",
            "read",
            """
            if (n < 3) return -1;
            if (p[0] != 0xa5) return -2;
            unsigned int length = p[1] | ((unsigned int)p[2] << 8);
            return length > n - 3 ? -3 : (int32_t)length;
        """,
            read_cases(
                b"",
                b"\xa5",
                b"\xa5\0",
                b"\0\0\0",
                b"\xa5\0\0",
                b"\xa5\x02\0ab",
                b"\xa5\x02\0a",
                b"\xa5\0\x01ab",
                b"\xa5\x01\0abc",
            ),
            stage=2,
            skills=("byte-order", "bounds", "error-contract"),
        ),
        Item(
            "f14",
            "packed_clock",
            "layout",
            "read",
            """
            if (n < 2) return -1;
            uint32_t word = ((uint32_t)p[0] << 8) | p[1];
            uint32_t h = word >> 11, m = (word >> 5) & 63u, s = (word & 31u) * 2u;
            if (h >= 24 || m >= 60 || s >= 60) return -2;
            return (int32_t)(3600u * h + 60u * m + s);
        """,
            read_cases(
                b"",
                b"\0",
                *[w.to_bytes(2, "big") for w in (0, 1, 32, 2048, (23 << 11) | (59 << 5) | 29, 24 << 11, 60 << 5, 30)],
            ),
            stage=2,
            skills=("byte-order", "bit-fields", "bounds"),
        ),
        Item(
            "f15",
            "count_records",
            "layout",
            "read",
            """
            size_t pos = 0;
            int32_t count = 0;
            while (pos < n) {
                uint8_t len = p[pos++];
                if (len > n - pos) return -1;
                pos += len;
                count++;
            }
            return count;
        """,
            read_cases(b"", b"\0", b"\0\0", b"\x02xy", b"\x02x", b"\x01x\x02yz", b"\x01x\x02y", b"\xff"),
            bytes(range(5)),
            stage=2,
            skills=("bounds", "early-exit", "error-contract"),
        ),
        Item(
            "f16",
            "signed_offset",
            "layout",
            "read",
            """
            if (n < 3) return -1;
            int value = ((int)p[0] << 8) | p[1];
            if (p[2] & 1) value -= (value & 32768) ? 65536 : 0;
            return value;
        """,
            read_cases(b"", b"ab", b"\x12\x34\0", b"\x7f\xff\x01", b"\x80\0\x01", b"\x80\0\xfe", b"\xff\xff\xff"),
            stage=1,
            skills=("byte-order", "signedness"),
        ),
        Item(
            "f17",
            "compact_repeats",
            "writes",
            "write",
            """
            (void)x;
            size_t used = 0;
            for (size_t i = 0; i < n; i++) {
                if (used == 0 || p[i] != p[used - 1]) p[used++] = p[i];
            }
            return (int32_t)used;
        """,
            write_cases(
                (0, b""), (0, b"a"), (0, b"aaaa"), (0, b"aabcccca"), (0, b"abcd"), (0, b"bbaa"), (0, b"\0\0\xff")
            ),
            b"abc",
            stage=2,
            skills=("buffer-writes", "loop-state"),
        ),
        Item(
            "f18",
            "reverse_prefix",
            "writes",
            "write",
            """
            size_t count = x;
            if (count > n) count = n;
            for (size_t i = 0; i < count / 2; i++) {
                uint8_t v = p[i];
                p[i] = p[count - i - 1];
                p[count - i - 1] = v;
            }
            return (int32_t)count;
        """,
            write_cases(
                (2, b""), (0, b"abc"), (1, b"abc"), (2, b"abc"), (3, b"abc"), (4, b"abcd!"), (0xFFFFFFFF, b"xyz")
            ),
            stage=2,
            skills=("buffer-writes", "bounds"),
        ),
        Item(
            "f19",
            "clip_samples",
            "writes",
            "write",
            """
            uint8_t limit = (uint8_t)x;
            int32_t changed = 0;
            for (size_t i = 0; i < n; i++) {
                if (p[i] > limit) {
                    p[i] = limit;
                    changed++;
                }
            }
            return changed;
        """,
            write_cases((4, b""), (0, b"\0\xff"), (255, b"\0\xff"), (128, b"\x7f\x80\x81"), (257, b"\0\x01\x02")),
            stage=2,
            skills=("saturation", "buffer-writes"),
        ),
        Item(
            "f20",
            "decode_deltas",
            "writes",
            "write",
            """
            uint8_t value = (uint8_t)x;
            for (size_t i = 0; i < n; i++) {
                value = (uint8_t)(value + p[i]);
                p[i] = value;
            }
            return value;
        """,
            write_cases((511, b""), (255, b"\x01"), (0, b"\x01\x02\x03"), (10, b"\xff\0\x03"), (0, bytes(range(64)))),
            stage=2,
            skills=("recurrence", "buffer-writes"),
        ),
        Item(
            "f21",
            "completed_quotes",
            "state",
            "read",
            r"""
            int quoted = 0, escaped = 0, completed = 0;
            for (size_t i = 0; i < n; i++) {
                if (escaped) escaped = 0;
                else if (quoted && p[i] == '\\') escaped = 1;
                else if (p[i] == '"') {
                    if (quoted) completed++;
                    quoted = !quoted;
                }
            }
            return completed;
        """,
            read_cases(b"", b'"', b'""', b'"a" "b"', rb'"a\"b"', rb'"a\\"', rb'\"x"', rb'"a\"'),
            b'aa"\\',
            stage=3,
            skills=("state-machine", "loop-state"),
        ),
        Item(
            "f22",
            "nesting_depth",
            "state",
            "read",
            """
            int depth = 0, maximum = 0;
            for (size_t i = 0; i < n; i++) {
                if (p[i] == '(') {
                    depth++;
                    if (depth > maximum) maximum = depth;
                } else if (p[i] == ')') {
                    if (!depth) return -1;
                    depth--;
                }
            }
            return depth ? -2 : maximum;
        """,
            read_cases(b"", b"abc", b"(", b")", b")(", b"(a())", b"()()", b"(())("),
            b"abc()",
            stage=3,
            skills=("state-machine", "early-exit", "error-contract"),
        ),
        Item(
            "f23",
            "count_word_starts",
            "state",
            "read",
            """
            int in_word = 0, count = 0;
            for (size_t i = 0; i < n; i++) {
                uint8_t c = p[i];
                int letter = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
                if (letter && !in_word) count++;
                in_word = letter || (in_word && c >= '0' && c <= '9');
            }
            return count;
        """,
            read_cases(b"", b"123", b"9abc", b"abc9x", b"ab_1c", b"9Z0z-4a", b"@A[Z`a{z", b"\x80a\xff9b"),
            b"aAz09 _",
            stage=2,
            skills=("state-machine", "bounds"),
        ),
        Item(
            "f24",
            "decimal_with_separators",
            "state",
            "read",
            """
            int value = 0, need_digit = 1;
            for (size_t i = 0; i < n; i++) {
                if (p[i] >= '0' && p[i] <= '9') {
                    value = value * 10 + (p[i] - '0');
                    if (value > 9999) return -2;
                    need_digit = 0;
                } else if (p[i] == '_' && !need_digit) {
                    need_digit = 1;
                } else return -1;
            }
            return need_digit ? -1 : value;
        """,
            read_cases(
                b"", b"0", b"_0", b"0_", b"1_2", b"1__2", b"01", b"9999", b"10_000", b"9a", b"000_000", b"99999?"
            ),
            b"019_?",
            stage=3,
            skills=("state-machine", "bounds", "error-contract"),
        ),
    ]


def cases(item: Item, seed: int) -> Iterator[Case]:
    """Yield boundaries and 64 random inputs, paired across optimization levels."""
    yield from item.boundaries
    rng = random.Random(f"{seed}/{item.id}")
    for index in range(64):
        x = rng.getrandbits(32) if index % 2 else rng.randrange(65)
        y = rng.getrandbits(32) if index % 2 else rng.randrange(257)
        size = rng.randrange(65)
        if item.kind == "scalar":
            payload = b""
        elif item.alphabet and index % 2:
            payload = bytes(rng.choice(item.alphabet) for _ in range(size))
        else:
            payload = rng.randbytes(size)
        yield x, y, payload
