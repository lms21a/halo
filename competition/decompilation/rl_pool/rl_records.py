"""Stage 3-5 structured record, packet, and table C11 functions for RL decompilation."""

from corpus import Item, read_cases, write_cases


def _xor_frame(payload: bytes) -> bytes:
    acc = 0x5A ^ len(payload)
    for b in payload:
        acc ^= b
    return bytes([len(payload), *payload, acc])


def _crc8_step(crc: int, data: bytes) -> int:
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = ((crc << 1) ^ 0x07) & 0xFF if (crc & 0x80) else (crc << 1) & 0xFF
    return crc


def _crc8_chain_stream(*packets: tuple[int, bytes]) -> bytes:
    out = bytearray()
    crc = 0x3C
    for tag, payload in packets:
        hdr = bytes([tag, len(payload), *payload])
        crc = _crc8_step(crc, hdr)
        out.extend(hdr)
        out.append(crc)
    return bytes(out)


def _crc16_ccitt(data: bytes) -> int:
    crc = 0xFFFF
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if (crc & 0x8000) else (crc << 1) & 0xFFFF
    return crc


def _frag_packet(msg_id: int, idx: int, total: int, is_last: int, payload: bytes) -> bytes:
    meta = ((is_last & 1) << 7) | (((total - 1) & 7) << 4) | (idx & 0x0F)
    hdr = bytes([msg_id, meta, len(payload), *payload])
    crc = _crc16_ccitt(hdr)
    return hdr + bytes([crc >> 8, crc & 0xFF])


def _telem_frame(seq: int, payload: bytes) -> bytes:
    chk = (seq + len(payload) + sum(payload)) & 0xFF
    return bytes([0xAA, seq, len(payload), *payload, chk])


def _rle_packet(flags: int, tokens: bytes, decoded: bytes) -> bytes:
    return bytes([0xD3, flags, *tokens, sum(decoded) & 0xFF])


def items() -> list[Item]:
    rows: list[Item] = []

    def add(
        number: int, stage: int, name: str, kind: str, skills: str, body: str, cases, alphabet: bytes = b""
    ) -> None:
        rows.append(
            Item(
                f"r{number:03d}",
                name,
                "records",
                kind,
                body,
                cases,
                alphabet=alphabet,
                stage=stage,
                skills=tuple(skills.split()),
            )
        )

    # --- Stage 3 (9 functions: r109..r117) ---

    add(
        109,
        3,
        "be16_sensor_alarm_count",
        "read",
        "byte-order bit-fields signedness error-contract",
        """
        if (n % 3u != 0u) return -1;
        int32_t alarms = 0;
        int32_t weight = 0;
        for (size_t i = 0; i < n; i += 3u) {
            uint8_t fl = p[i];
            if ((fl & 0x20u) != 0u) return -2;
            if ((fl & 0x80u) == 0u) continue;
            uint32_t raw = ((uint32_t)p[i + 1u] << 8) | (uint32_t)p[i + 2u];
            int32_t thr = (int32_t)(fl & 0x1Fu) * 16;
            if ((fl & 0x40u) != 0u) {
                int32_t s = (raw >= 32768u) ? ((int32_t)raw - 65536) : (int32_t)raw;
                if (s > thr || s < -thr) {
                    alarms++;
                    weight += (s < 0) ? 2 : 1;
                }
            } else {
                if (raw > (uint32_t)thr * 4u) {
                    alarms++;
                    weight += 1;
                }
            }
        }
        return (alarms << 8) | (weight & 0xFF);
        """,
        read_cases(
            b"",
            b"\x80\x00",
            b"\xa0\x00\x01",
            b"\x00\xff\xff\x81\x00\x40",
            b"\x81\x00\x41\xc1\xff\xef\xc1\x00\x11",
            b"\xc2\xfe\x00\x82\x00\x81\x40\x12\x34",
            b"\xc0\x00\x00\xc0\x00\x01\xc0\xff\xff",
        ),
        bytes([0x00, 0x80, 0x81, 0x84, 0xC0, 0xC1, 0xC4, 0xFF, 0x01, 0x40, 0x7F]),
    )

    add(
        110,
        3,
        "le16_clamp_tagged_records",
        "write",
        "byte-order bit-fields buffer-writes packed-output",
        """
        uint8_t want = (uint8_t)(x & 0xFFu);
        uint32_t cap = (x >> 8) & 0xFFFFu;
        int32_t clamped = 0;
        int32_t locked = 0;
        for (size_t i = 0; i + 4u <= n; i += 4u) {
            if (p[i] != want) continue;
            uint32_t val = (uint32_t)p[i + 2u] | ((uint32_t)p[i + 3u] << 8);
            if (val > cap) {
                if ((p[i + 1u] & 1u) != 0u) {
                    locked++;
                } else {
                    p[i + 2u] = (uint8_t)(cap & 0xFFu);
                    p[i + 3u] = (uint8_t)(cap >> 8);
                    p[i + 1u] = (uint8_t)(p[i + 1u] | 2u);
                    clamped++;
                }
            }
        }
        return (clamped << 8) | locked;
        """,
        write_cases(
            (0x001001, b""),
            (0x001001, b"\x01\x00\x20"),
            (0x001001, b"\x01\x00\x20\x00\x01\x01\x20\x00\x02\x00\xff\xff"),
            (0x000005, b"\x05\x00\x01\x00\x05\x00\x00\x00\x05\x01\x01\x00"),
            (0x020003, b"\x03\x04\x00\x02\x03\x04\x01\x02\x03\x05\xff\x03\x99"),
            (0xFFFF01, b"\x01\x00\xff\xff\x01\x01\xff\xff"),
        ),
        bytes([0, 1, 2, 3, 4, 5, 16, 32, 64, 128, 255]),
    )

    add(
        111,
        3,
        "varframe_xor_verify_total",
        "read",
        "bounds loop-state early-exit error-contract",
        """
        size_t pos = 0;
        int32_t total = 0;
        int32_t frames = 0;
        while (pos < n) {
            uint32_t len = p[pos];
            if (len == 0u) return -2;
            if (n - pos < (size_t)len + 2u) return -1;
            uint8_t acc = (uint8_t)(0x5Au ^ len);
            for (uint32_t k = 0; k < len; k++) {
                acc = (uint8_t)(acc ^ p[pos + 1u + k]);
            }
            if (acc != p[pos + 1u + len]) return -3;
            total += (int32_t)len;
            frames++;
            pos += (size_t)len + 2u;
        }
        return (frames << 8) | total;
        """,
        read_cases(
            b"",
            b"\x00\x5a",
            b"\x02ab",
            _xor_frame(b"A"),
            _xor_frame(b"hi") + _xor_frame(b"1234"),
            _xor_frame(b"ok") + b"\x02xy\x00",
            _xor_frame(b"\x00\xff\x5a") + _xor_frame(b"z") + _xor_frame(b"pq"),
        ),
        bytes([1, 2, 3, 0x5A, 0x5B, 0x00, 0x01, 0x02]),
    )

    add(
        112,
        3,
        "strip_expired_ttl_entries",
        "write",
        "buffer-writes bounds error-contract loop-state",
        """
        if ((n & 3u) != 0u) return -1;
        uint8_t step = (uint8_t)(x & 0xFFu);
        if (step == 0u) step = 1u;
        size_t w = 0;
        for (size_t r = 0; r < n; r += 4u) {
            uint8_t ttl = p[r + 1u];
            if (ttl > step) {
                p[w] = p[r];
                p[w + 1u] = (uint8_t)(ttl - step);
                p[w + 2u] = p[r + 2u];
                p[w + 3u] = p[r + 3u];
                w += 4u;
            }
        }
        return (int32_t)(w >> 2);
        """,
        write_cases(
            (1, b""),
            (1, b"\x01\x05\x00"),
            (0, b"\x0a\x01\x11\x22\x0b\x02\x33\x44"),
            (5, b"\x01\x05\xaa\xbb\x02\x06\xcc\xdd\x03\x02\xee\xff\x04\x10\x12\x34"),
            (255, b"\x01\xff\x00\x01\x02\xfe\x00\x02"),
            (3, b"\x11\x0a\x01\x02\x22\x04\x03\x04\x33\x03\x05\x06"),
        ),
        bytes([0, 1, 2, 3, 4, 5, 10, 20, 50, 100]),
    )

    add(
        113,
        3,
        "tlv_weighted_class_score",
        "read",
        "bit-fields bounds saturation loop-state",
        """
        size_t pos = 0;
        int32_t score = 0;
        while (pos < n) {
            if (n - pos < 2u) return -1;
            uint8_t tag = p[pos];
            uint32_t len = p[pos + 1u];
            pos += 2u;
            if (len > n - pos) return -2;
            uint32_t cls = (uint32_t)(tag >> 6);
            if (cls == 1u) {
                for (uint32_t k = 0; k < len; k++) score += (int32_t)p[pos + k];
            } else if (cls == 2u) {
                int32_t mx = 0;
                for (uint32_t k = 0; k < len; k++) {
                    if ((int32_t)p[pos + k] > mx) mx = (int32_t)p[pos + k];
                }
                score += mx * 2;
            } else if (cls == 3u) {
                int32_t pen = (int32_t)len * 3 + (int32_t)(tag & 7u);
                score = (score > pen) ? (score - pen) : 0;
            }
            pos += len;
        }
        return score;
        """,
        read_cases(
            b"",
            b"\x40",
            b"\x40\x03ab",
            b"\x00\x02\xff\xff",
            b"\x41\x03\x05\x06\x07\x82\x02\x03\x0a\xc3\x02\x00\x00",
            b"\xc7\x04abcd\x40\x01\x09",
            b"\x80\x00\x40\x02\x10\x20\xc1\x01\x00",
        ),
        bytes([0x00, 0x01, 0x02, 0x41, 0x42, 0x81, 0x82, 0xC1, 0xC5, 0x03, 0x04, 0x10]),
    )

    add(
        114,
        3,
        "stamp_frame_checksums_be16",
        "write",
        "byte-order buffer-writes error-contract loop-state",
        """
        size_t pos = 0;
        int32_t count = 0;
        while (pos < n) {
            uint32_t len = p[pos];
            if (len == 0u) return -2;
            if (n - pos < (size_t)len + 3u) return -1;
            pos += (size_t)len + 3u;
            count++;
        }
        pos = 0;
        while (pos < n) {
            uint32_t len = p[pos];
            uint32_t s1 = (x & 0xFFu) % 251u;
            uint32_t s2 = (len + 1u) % 251u;
            for (uint32_t k = 0; k <= len; k++) {
                s1 = (s1 + (uint32_t)p[pos + k]) % 251u;
                s2 = (s2 + s1) % 251u;
            }
            p[pos + 1u + len] = (uint8_t)s2;
            p[pos + 2u + len] = (uint8_t)s1;
            pos += (size_t)len + 3u;
        }
        return count;
        """,
        write_cases(
            (0, b""),
            (1, b"\x00\x00\x00"),
            (1, b"\x02ab\x00"),
            (7, b"\x02ab\x00\x00\x01c\x00\x00"),
            (255, b"\x03xyz\xaa\xbb\x02\xff\xfe\xcc\xdd"),
            (42, b"\x01\x10\x00\x00\x02\x20\x30\x00"),
        ),
        bytes([1, 2, 3, 4, 5, 10, 20, 30]),
    )

    add(
        115,
        3,
        "delta_packet_max_excursion",
        "read",
        "byte-order signedness bounds loop-state",
        """
        if (n < 2u) return -1;
        if (((n - 2u) & 1u) != 0u) return -2;
        uint32_t raw0 = ((uint32_t)p[0] << 8) | (uint32_t)p[1];
        int32_t init_alt = (raw0 >= 32768u) ? ((int32_t)raw0 - 65536) : (int32_t)raw0;
        int32_t alt = init_alt;
        int32_t best = 0;
        for (size_t i = 2u; i < n; i += 2u) {
            uint32_t op = p[i] & 3u;
            int32_t mag = (int32_t)p[i + 1u];
            if (op == 0u) {
                alt += mag;
            } else if (op == 1u) {
                alt -= mag;
            } else if (op == 2u) {
                alt += mag * 2;
            } else {
                alt = mag - 128;
            }
            int32_t diff = alt - init_alt;
            if (diff < 0) diff = -diff;
            if (diff > best) best = diff;
        }
        return best;
        """,
        read_cases(
            b"",
            b"\x01",
            b"\x00\x10\x00",
            b"\x00\x00",
            b"\x00\x64\x00\x10\x01\x40\x02\x30",
            b"\xff\xf6\x01\x20\x03\x00\x00\x05",
            b"\x80\x00\x03\xff\x01\x10",
        ),
    )

    add(
        116,
        3,
        "swap_record_endian_and_mask",
        "write",
        "byte-order bit-fields buffer-writes error-contract",
        """
        if (n % 5u != 0u) return -1;
        uint8_t mask = (uint8_t)(x & 0xFFu);
        uint8_t target = (uint8_t)(mask & 0x0Fu);
        int32_t swapped = 0;
        for (size_t i = 0; i < n; i += 5u) {
            if ((uint8_t)(p[i] & mask) == target) {
                uint8_t ta = p[i + 1u];
                p[i + 1u] = p[i + 2u];
                p[i + 2u] = ta;
                uint8_t tb = p[i + 3u];
                p[i + 3u] = p[i + 4u];
                p[i + 4u] = tb;
                p[i] = (uint8_t)(p[i] ^ 0x80u);
                swapped++;
            }
        }
        return swapped;
        """,
        write_cases(
            (0x0F, b""),
            (0x0F, b"\x01\x02\x03\x04"),
            (0x0F, b"\x0f\x11\x22\x33\x44\x01\x55\x66\x77\x88"),
            (0x03, b"\x03\xaa\xbb\xcc\xdd\x83\x10\x20\x30\x40\x02\x01\x02\x03\x04"),
            (0x00, b"\x12\x01\x02\x03\x04\x99\x05\x06\x07\x08"),
            (0xFF, b"\x05\xde\xad\xbe\xef\x15\xca\xfe\xba\xbe"),
        ),
    )

    add(
        117,
        3,
        "find_best_sensor_slot",
        "read",
        "byte-order bit-fields tie-breaking loop-state",
        """
        int found = 0;
        int32_t best_score = 0;
        int32_t best_slot = -1;
        for (size_t i = 0; i + 4u <= n; i += 4u) {
            uint8_t st = p[i + 1u];
            if ((st & 0x80u) == 0u || (st & 0x03u) != 0u) continue;
            int32_t val = (int32_t)((uint32_t)p[i + 2u] | ((uint32_t)p[i + 3u] << 8));
            int32_t penalty = (int32_t)((st >> 2) & 0x1Fu) * 8;
            int32_t sc = val - penalty;
            int32_t slot = (int32_t)p[i];
            if (!found || sc > best_score || (sc == best_score && slot < best_slot)) {
                found = 1;
                best_score = sc;
                best_slot = slot;
            }
        }
        return best_slot;
        """,
        read_cases(
            b"",
            b"\x01\x80\x10",
            b"\x01\x00\xff\xff\x02\x81\xff\xff",
            b"\x09\x80\x20\x00\x03\x80\x20\x00",
            b"\x05\x84\x30\x00\x02\x80\x27\x00\x07\x80\x28\x00",
            b"\x0a\xfc\x00\x00\x04\xfc\x00\x00",
        ),
        bytes([0x01, 0x02, 0x03, 0x04, 0x80, 0x84, 0x88, 0x81, 0x00, 0x10, 0x20, 0x40]),
    )

    # --- Stage 4 (12 functions: r118..r129) ---

    add(
        118,
        4,
        "ledger_account_min_headroom",
        "read",
        "byte-order bit-fields indirect-indexing error-contract",
        """
        if ((n & 3u) != 0u) return -1;
        if (n == 0u) return 1000;
        int32_t bal[16];
        for (int i = 0; i < 16; i++) bal[i] = 1000;
        uint32_t touched = 0u;
        uint32_t frozen = 0u;
        for (size_t i = 0; i < n; i += 4u) {
            uint8_t m = p[i];
            uint32_t acct = m & 0x0Fu;
            uint32_t op = (m >> 4) & 3u;
            int32_t amt = (int32_t)(((uint32_t)p[i + 1u] << 8) | (uint32_t)p[i + 2u]);
            int32_t fee = (int32_t)p[i + 3u];
            if (op == 3u) {
                frozen |= (1u << acct);
                touched |= (1u << acct);
                continue;
            }
            if ((frozen & (1u << acct)) != 0u) return -2;
            touched |= (1u << acct);
            if (op == 0u) {
                bal[acct] += amt - fee;
            } else if (op == 1u) {
                bal[acct] -= amt + fee;
                if (bal[acct] < -500) return -3;
            } else {
                uint32_t dst = (acct + ((m >> 6) & 3u) + 1u) & 0x0Fu;
                bal[acct] -= amt + fee;
                if (bal[acct] < -500) return -3;
                bal[dst] += amt;
                touched |= (1u << dst);
            }
        }
        int has_min = 0;
        int32_t best = 0;
        for (uint32_t a = 0; a < 16u; a++) {
            if ((touched & (1u << a)) != 0u) {
                if (!has_min || bal[a] < best) {
                    has_min = 1;
                    best = bal[a];
                }
            }
        }
        return best;
        """,
        read_cases(
            b"",
            b"\x00\x01\x00",
            b"\x01\x01\x00\x05\x11\x02\x00\x0a",
            b"\x32\x00\x00\x00\x02\x00\x10\x00",
            b"\x10\x06\x00\x00",
            b"\x20\x03\xe8\x05\x01\x00\x50\x02\x11\x01\x00\x01",
            b"\x63\x01\xf4\x0a\x33\x00\x00\x00\x05\x00\x20\x01",
        ),
        bytes([0x00, 0x01, 0x02, 0x10, 0x11, 0x20, 0x61, 0x30, 0x00, 0x01, 0x02, 0x05, 0x10, 0x20]),
    )

    add(
        119,
        4,
        "merge_adjacent_same_key_records",
        "write",
        "byte-order saturation buffer-writes loop-state",
        """
        if ((n & 3u) != 0u) return -1;
        uint32_t cap = x & 0xFFFFu;
        if (cap == 0u) cap = 65535u;
        size_t out = 0;
        for (size_t i = 0; i < n; i += 4u) {
            uint8_t k = p[i];
            uint8_t fl = p[i + 1u];
            uint32_t q = (uint32_t)p[i + 2u] | ((uint32_t)p[i + 3u] << 8);
            if (q > cap) q = cap;
            if (out > 0u && p[out - 4u] == k && ((p[out - 3u] ^ fl) & 3u) == 0u) {
                uint32_t prev = (uint32_t)p[out - 2u] | ((uint32_t)p[out - 1u] << 8);
                uint32_t sum = prev + q;
                if (sum > cap) sum = cap;
                p[out - 3u] = (uint8_t)(p[out - 3u] | (fl & 0xFCu));
                p[out - 2u] = (uint8_t)(sum & 0xFFu);
                p[out - 1u] = (uint8_t)(sum >> 8);
            } else {
                p[out] = k;
                p[out + 1u] = fl;
                p[out + 2u] = (uint8_t)(q & 0xFFu);
                p[out + 3u] = (uint8_t)(q >> 8);
                out += 4u;
            }
        }
        return (int32_t)(out >> 2);
        """,
        write_cases(
            (100, b""),
            (100, b"\x01\x00\x05"),
            (100, b"\x01\x04\x20\x00\x01\x08\x30\x00\x01\x01\x10\x00"),
            (50, b"\x02\x00\x28\x00\x02\x10\x28\x00\x03\x00\x64\x00"),
            (0, b"\x07\x02\xff\xff\x07\x06\x05\x00\x08\x02\x01\x00"),
            (1000, b"\x01\x00\x01\x00\x02\x00\x02\x00\x01\x00\x03\x00"),
        ),
        bytes([1, 2, 3, 0, 4, 8, 10, 20, 50]),
    )

    add(
        120,
        4,
        "interval_record_max_overlap",
        "read",
        "byte-order nested-loops tie-breaking packed-output",
        """
        if ((n & 3u) != 0u) return -1;
        size_t cnt = n >> 2;
        if (cnt == 0u) return 0;
        for (size_t i = 0; i < cnt; i++) {
            uint32_t d = (uint32_t)p[4u * i + 2u] | ((uint32_t)p[4u * i + 3u] << 8);
            if (d == 0u) return -2;
        }
        uint32_t best_ov = 0u;
        uint32_t best_t = 0u;
        for (size_t i = 0; i < cnt; i++) {
            uint32_t t = (uint32_t)p[4u * i] | ((uint32_t)p[4u * i + 1u] << 8);
            uint32_t ov = 0u;
            for (size_t j = 0; j < cnt; j++) {
                uint32_t s = (uint32_t)p[4u * j] | ((uint32_t)p[4u * j + 1u] << 8);
                uint32_t d = (uint32_t)p[4u * j + 2u] | ((uint32_t)p[4u * j + 3u] << 8);
                if (s <= t && t < s + d) ov++;
            }
            if (ov > best_ov || (ov == best_ov && t < best_t)) {
                best_ov = ov;
                best_t = t;
            }
        }
        return ((int32_t)best_ov << 16) | (int32_t)(best_t & 0xFFFFu);
        """,
        read_cases(
            b"",
            b"\x01\x00\x05",
            b"\x05\x00\x00\x00",
            b"\x0a\x00\x05\x00\x02\x00\x03\x00",
            b"\x05\x00\x0a\x00\x08\x00\x05\x00\x09\x00\x02\x00",
            b"\x10\x00\x04\x00\x12\x00\x04\x00\x02\x00\x04\x00\x04\x00\x04\x00",
            b"\xff\xff\x05\x00\xfe\xff\x05\x00",
        ),
        bytes([0, 1, 2, 3, 4, 5, 8, 10]),
    )

    add(
        121,
        4,
        "dedup_records_keep_highest_ver",
        "write",
        "buffer-writes nested-loops ordering tie-breaking",
        """
        if ((n & 3u) != 0u) return -1;
        uint8_t min_ver = (uint8_t)(x & 0xFFu);
        size_t out = 0;
        for (size_t i = 0; i < n; i += 4u) {
            uint8_t id = p[i];
            uint8_t ver = p[i + 1u];
            uint8_t hi = p[i + 2u];
            uint8_t lo = p[i + 3u];
            if (ver < min_ver) continue;
            uint32_t val = ((uint32_t)hi << 8) | (uint32_t)lo;
            size_t slot = out;
            for (size_t j = 0; j < out; j += 4u) {
                if (p[j] == id) {
                    slot = j;
                    break;
                }
            }
            if (slot == out) {
                p[out] = id;
                p[out + 1u] = ver;
                p[out + 2u] = hi;
                p[out + 3u] = lo;
                out += 4u;
            } else {
                uint32_t cur_val = ((uint32_t)p[slot + 2u] << 8) | (uint32_t)p[slot + 3u];
                if (ver > p[slot + 1u] || (ver == p[slot + 1u] && val > cur_val)) {
                    p[slot + 1u] = ver;
                    p[slot + 2u] = hi;
                    p[slot + 3u] = lo;
                }
            }
        }
        return (int32_t)(out >> 2);
        """,
        write_cases(
            (2, b""),
            (2, b"\x01\x03\x00"),
            (3, b"\x01\x02\x00\x99\x01\x04\x00\x10\x01\x04\x00\x20\x01\x03\xff\xff"),
            (0, b"\x02\x01\x00\x05\x03\x01\x00\x01\x02\x02\x00\x01\x03\x01\x00\x09"),
            (10, b"\x01\x05\x10\x20\x02\x09\x30\x40"),
            (1, b"\x05\x01\x01\x00\x05\x01\x00\xff\x06\x02\x00\x01"),
        ),
        bytes([1, 2, 3, 4, 5, 10, 20, 40, 80]),
    )

    add(
        122,
        4,
        "tlv_crc8_strict_chain",
        "read",
        "bounds loop-state recurrence error-contract",
        """
        size_t pos = 0;
        uint8_t chain = 0x3Cu;
        int has_prev = 0;
        uint8_t prev_tag = 0;
        int32_t cnt = 0;
        uint32_t acc = 0u;
        while (pos < n) {
            if (n - pos < 3u) return -1;
            uint8_t tag = p[pos];
            uint32_t len = p[pos + 1u];
            if ((size_t)len > n - pos - 3u) return -2;
            if (has_prev && tag == prev_tag) return -4;
            uint8_t crc = chain;
            for (size_t k = 0; k < (size_t)len + 2u; k++) {
                crc = (uint8_t)(crc ^ p[pos + k]);
                for (int b = 0; b < 8; b++) {
                    if ((crc & 0x80u) != 0u) {
                        crc = (uint8_t)((crc << 1) ^ 0x07u);
                    } else {
                        crc = (uint8_t)(crc << 1);
                    }
                }
            }
            if (crc != p[pos + 2u + len]) return -3;
            chain = crc;
            prev_tag = tag;
            has_prev = 1;
            cnt++;
            acc = (acc + (uint32_t)(tag ^ (uint8_t)len) * (uint32_t)cnt) & 0xFFFu;
            pos += (size_t)len + 3u;
        }
        return (cnt << 12) | (int32_t)acc;
        """,
        read_cases(
            b"",
            b"\x01\x00",
            b"\x01\x03ab\x00",
            _crc8_chain_stream((1, b"ab")),
            _crc8_chain_stream((1, b"ab"), (2, b""), (3, b"xyz")),
            _crc8_chain_stream((4, b"a"), (4, b"b")),
            _crc8_chain_stream((5, b"12"))[:-1] + b"\x00",
        ),
    )

    add(
        123,
        4,
        "sort_fixed3_records_by_key",
        "write",
        "buffer-writes nested-loops ordering tie-breaking",
        """
        if (n % 3u != 0u) return -1;
        size_t cnt = n / 3u;
        uint32_t mode = x & 1u;
        int32_t shifts = 0;
        for (size_t i = 1u; i < cnt; i++) {
            uint8_t kp = p[3u * i];
            uint8_t ki = p[3u * i + 1u];
            uint8_t km = p[3u * i + 2u];
            size_t j = i;
            while (j > 0u) {
                uint8_t ap = p[3u * (j - 1u)];
                uint8_t ai = p[3u * (j - 1u) + 1u];
                uint8_t am = p[3u * (j - 1u) + 2u];
                int after;
                if (mode == 0u) {
                    after = (ap > kp) || (ap == kp && (am < km || (am == km && ai > ki)));
                } else {
                    after = (am < km) || (am == km && (ap > kp || (ap == kp && ai > ki)));
                }
                if (!after) break;
                p[3u * j] = ap;
                p[3u * j + 1u] = ai;
                p[3u * j + 2u] = am;
                shifts++;
                j--;
            }
            p[3u * j] = kp;
            p[3u * j + 1u] = ki;
            p[3u * j + 2u] = km;
        }
        return shifts;
        """,
        write_cases(
            (0, b""),
            (0, b"\x01\x02"),
            (0, b"\x03\x01\x10\x01\x02\x05\x01\x03\x20\x01\x00\x20"),
            (1, b"\x03\x01\x10\x01\x02\x05\x02\x03\x20\x01\x04\x20"),
            (0, b"\x01\x01\x50\x02\x02\x40\x03\x03\x30"),
            (1, b"\x05\x09\x01\x05\x02\x01\x04\x08\x01"),
        ),
    )

    add(
        124,
        4,
        "inventory_bin_reconcile",
        "read",
        "bit-fields indirect-indexing saturation packed-output",
        """
        if (n < 2u || p[0] == 0u || p[0] > 16u || p[1] == 0u) return -1;
        if ((n - 2u) % 3u != 0u) return -2;
        uint32_t num_bins = p[0];
        uint32_t max_cap = p[1];
        uint32_t stock[16];
        for (int i = 0; i < 16; i++) stock[i] = 0u;
        int32_t overflow = 0;
        int32_t shortage = 0;
        int32_t mismatches = 0;
        for (size_t i = 2u; i < n; i += 3u) {
            uint32_t bin = p[i] & 0x0Fu;
            uint32_t op = (p[i] >> 4) & 3u;
            uint32_t qty = p[i + 1u];
            uint32_t tag = p[i + 2u];
            if (bin >= num_bins) return -3;
            if (op == 0u) {
                uint32_t next = stock[bin] + qty;
                if (next > max_cap) {
                    overflow += (int32_t)(next - max_cap);
                    stock[bin] = max_cap;
                } else {
                    stock[bin] = next;
                }
            } else if (op == 1u) {
                if (qty > stock[bin]) {
                    shortage += (int32_t)(qty - stock[bin]);
                    stock[bin] = 0u;
                } else {
                    stock[bin] -= qty;
                }
            } else if (op == 2u) {
                if (stock[bin] != qty) mismatches++;
            } else {
                uint32_t dst = (tag & 0x0Fu) % num_bins;
                uint32_t mv = (qty < stock[bin]) ? qty : stock[bin];
                if (dst != bin) {
                    stock[bin] -= mv;
                    uint32_t next = stock[dst] + mv;
                    if (next > max_cap) {
                        overflow += (int32_t)(next - max_cap);
                        stock[dst] = max_cap;
                    } else {
                        stock[dst] = next;
                    }
                }
            }
        }
        return (mismatches << 16) | ((overflow & 0xFF) << 8) | (shortage & 0xFF);
        """,
        read_cases(
            b"",
            b"\x00\x10",
            b"\x04\x10\x00\x05",
            b"\x03\x0a\x03\x05\x00",
            b"\x03\x0a\x00\x0c\x00\x10\x0f\x00\x20\x01\x00",
            b"\x04\x08\x00\x06\x00\x01\x06\x00\x30\x05\x01\x21\x08\x00\x20\x01\x00",
            b"\x02\x05\x00\x04\x00\x30\x03\x01\x11\x05\x00\x21\x00\x00",
        ),
        bytes([0x00, 0x01, 0x02, 0x03, 0x04, 0x10, 0x11, 0x20, 0x21, 0x30, 0x31, 0x05, 0x08, 0x0A]),
    )

    add(
        125,
        4,
        "patch_tlv_matching_tag_in_place",
        "write",
        "bounds buffer-writes error-contract loop-state",
        """
        size_t pos = 0;
        while (pos < n) {
            if (n - pos < 2u) return -1;
            uint32_t len = p[pos + 1u];
            if ((size_t)len > n - pos - 2u) return -1;
            pos += (size_t)len + 2u;
        }
        uint8_t want = (uint8_t)(x & 0xFFu);
        uint8_t xkey = (uint8_t)((x >> 8) & 0xFFu);
        uint8_t delta = (uint8_t)((x >> 16) & 0xFFu);
        int32_t patched = 0;
        pos = 0;
        while (pos < n) {
            uint8_t tag = p[pos];
            uint32_t len = p[pos + 1u];
            if (tag == want) {
                uint32_t s = 0u;
                for (uint32_t k = 0; k < len; k++) {
                    uint8_t v = (uint8_t)((p[pos + 2u + k] ^ xkey) + delta);
                    p[pos + 2u + k] = v;
                    s += v;
                }
                if ((s & 1u) != 0u) p[pos] = (uint8_t)(tag ^ 0x80u);
                patched += (int32_t)len;
            }
            pos += (size_t)len + 2u;
        }
        return patched;
        """,
        write_cases(
            (0x010203, b""),
            (0x010203, b"\x03\x02a"),
            (0x010203, b"\x03\x02\x10\x20\x04\x01\xff\x03\x01\x05"),
            (0x00FF01, b"\x01\x03abc\x01\x00\x02\x02xy"),
            (0x050002, b"\x02\x02\x01\x02\x09\x04bad"),
            (0x000004, b"\x04\x02\x01\x01\x04\x01\x03"),
        ),
        bytes([0, 1, 2, 3, 4, 5, 8, 12, 16]),
    )

    add(
        126,
        4,
        "sparse_table_lookup_chain",
        "read",
        "byte-order signedness indirect-indexing error-contract",
        """
        if (n == 0u) return -1;
        if ((n & 3u) != 0u) return -2;
        uint32_t cnt = (uint32_t)(n >> 2);
        uint32_t cur = 0u;
        uint32_t vis = 0u;
        int32_t total = 0;
        while (1) {
            if ((vis & (1u << cur)) != 0u) return -4;
            vis |= (1u << cur);
            size_t off = (size_t)cur * 4u;
            uint32_t raw = (uint32_t)p[off + 2u] | ((uint32_t)p[off + 3u] << 8);
            int32_t val = (raw >= 32768u) ? ((int32_t)raw - 65536) : (int32_t)raw;
            total += val * (int32_t)((p[off] & 3u) + 1u);
            uint32_t nxt = p[off + 1u];
            if (nxt == 0xFFu) break;
            if (nxt >= cnt) return -3;
            cur = nxt;
        }
        return total;
        """,
        read_cases(
            b"",
            b"\x00\xff\x01",
            b"\x01\xff\x0a\x00",
            b"\x00\x02\x05\x00\x03\xff\xf6\xff\x01\x01\x10\x00",
            b"\x00\x01\x01\x00\x00\x00\x02\x00",
            b"\x00\x05\x01\x00\x00\xff\x02\x00",
            b"\x02\x01\xfe\xff\x03\xff\x04\x00",
        ),
        bytes([0, 1, 2, 3, 4, 5, 0xFF, 0x0A, 0x80]),
    )

    add(
        127,
        4,
        "split_overflow_records_redistribute",
        "write",
        "byte-order saturation buffer-writes loop-state",
        """
        if (n < 4u || (n & 3u) != 0u) return -1;
        uint32_t cap = x & 0xFFFFu;
        if (cap == 0u) return -2;
        uint32_t carry = 0u;
        for (size_t i = 0; i < n; i += 4u) {
            uint8_t fl = p[i + 1u];
            if ((fl & 1u) != 0u) continue;
            uint32_t load = ((uint32_t)p[i + 2u] << 8) | (uint32_t)p[i + 3u];
            uint32_t tot = load + carry;
            if (tot > cap) {
                carry = tot - cap;
                load = cap;
                fl = (uint8_t)(fl | 4u);
            } else {
                load = tot;
                carry = 0u;
            }
            p[i + 1u] = fl;
            p[i + 2u] = (uint8_t)(load >> 8);
            p[i + 3u] = (uint8_t)(load & 0xFFu);
        }
        return (int32_t)carry;
        """,
        write_cases(
            (10, b""),
            (0, b"\x01\x00\x00\x05"),
            (10, b"\x01\x00\x00\x14\x02\x00\x00\x03\x03\x00\x00\x05"),
            (10, b"\x01\x00\x00\x19\x02\x01\x00\x00\x03\x00\x00\x02"),
            (100, b"\x01\x00\x00\x50\x02\x00\x00\x64\x03\x00\x00\x80"),
            (5, b"\x01\x01\x00\x20\x02\x00\x00\x0a\x03\x00\x00\x04"),
        ),
    )

    add(
        128,
        4,
        "framed_telemetry_seq_gap_audit",
        "read",
        "state-machine bounds loop-state packed-output",
        """
        size_t pos = 0;
        int32_t valid = 0;
        int32_t missing = 0;
        int32_t dups = 0;
        int32_t false_sync = 0;
        uint8_t prev_seq = 0;
        while (pos < n) {
            if (p[pos] != 0xAAu) {
                pos++;
                continue;
            }
            int ok = 0;
            uint32_t len = 0u;
            if (n - pos >= 4u) {
                len = p[pos + 2u];
                if (len <= n - pos - 4u) {
                    uint32_t sum = (uint32_t)p[pos + 1u] + len;
                    for (uint32_t k = 0; k < len; k++) sum += p[pos + 3u + k];
                    if ((sum & 0xFFu) == p[pos + 3u + len]) ok = 1;
                }
            }
            if (!ok) {
                false_sync++;
                pos++;
                continue;
            }
            uint8_t seq = p[pos + 1u];
            if (valid > 0) {
                if (seq == prev_seq) {
                    dups++;
                } else {
                    uint32_t gap = (uint32_t)(uint8_t)(seq - prev_seq - 1u);
                    missing += (int32_t)gap;
                }
            }
            prev_seq = seq;
            valid++;
            pos += (size_t)len + 4u;
        }
        return (valid << 16) | ((missing & 0xFF) << 8) | ((dups + false_sync) & 0xFF);
        """,
        read_cases(
            b"",
            b"noise",
            b"\xaa\x01\x05ab",
            _telem_frame(1, b"ab") + _telem_frame(2, b"c"),
            b"\xaa\x00" + _telem_frame(10, b"x") + _telem_frame(10, b"y") + _telem_frame(13, b""),
            _telem_frame(255, b"\x01\x02") + b"\x00\xaa\xff" + _telem_frame(1, b"\x03"),
            b"\xaa\x01\x01\x05\x00" + _telem_frame(0, b"ok"),
        ),
        bytes([0xAA, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07]),
    )

    add(
        129,
        4,
        "rotate_ring_records_and_stamp",
        "write",
        "byte-order buffer-writes nested-loops loop-state",
        """
        if (n < 4u || (n & 3u) != 0u) return -1;
        size_t cnt = n >> 2;
        size_t k = (size_t)(x % (uint32_t)cnt);
        if (k > 0u) {
            size_t starts[3];
            size_t ends[3];
            starts[0] = 0u; ends[0] = k;
            starts[1] = k; ends[1] = cnt;
            starts[2] = 0u; ends[2] = cnt;
            for (int pass = 0; pass < 3; pass++) {
                size_t lo = starts[pass];
                size_t hi = ends[pass];
                while (lo + 1u < hi) {
                    hi--;
                    for (size_t b = 0; b < 4u; b++) {
                        uint8_t tmp = p[4u * lo + b];
                        p[4u * lo + b] = p[4u * hi + b];
                        p[4u * hi + b] = tmp;
                    }
                    lo++;
                }
            }
        }
        uint32_t chk = 0u;
        for (size_t i = 0; i < cnt; i++) {
            uint8_t old_seq = p[4u * i];
            p[4u * i] = (uint8_t)i;
            p[4u * i + 3u] = (uint8_t)(p[4u * i + 3u] ^ old_seq ^ (uint8_t)i);
            uint32_t v = (uint32_t)p[4u * i + 2u] | ((uint32_t)p[4u * i + 3u] << 8);
            chk = (chk + (uint32_t)(i + 1u) * v) & 0xFFFFu;
        }
        return (int32_t)chk;
        """,
        write_cases(
            (1, b""),
            (1, b"\x01\x02\x03"),
            (0, b"\x05\x01\x10\x00\x06\x02\x20\x00"),
            (1, b"\x0a\x01\x01\x00\x0b\x02\x02\x00\x0c\x03\x03\x00"),
            (5, b"\x01\x00\x11\x22\x02\x00\x33\x44\x03\x00\x55\x66\x04\x00\x77\x88"),
            (3, b"\x09\x07\xab\xcd"),
        ),
    )

    # --- Stage 5 (9 functions: r130..r138) ---

    add(
        130,
        5,
        "packet_stream_crc16_fragment_reassemble",
        "read",
        "byte-order bit-fields indirect-indexing error-contract",
        """
        uint8_t mid[8];
        uint8_t mtot[8];
        uint8_t mlast[8];
        uint16_t mmask[8];
        uint16_t mbytes[8];
        for (int i = 0; i < 8; i++) {
            mid[i] = 0u;
            mtot[i] = 0u;
            mlast[i] = 0u;
            mmask[i] = 0u;
            mbytes[i] = 0u;
        }
        size_t mcnt = 0;
        size_t pos = 0;
        while (pos < n) {
            if (n - pos < 5u) return -1;
            uint8_t id = p[pos];
            uint8_t meta = p[pos + 1u];
            uint32_t len = p[pos + 2u];
            if ((size_t)len > n - pos - 5u) return -2;
            uint32_t crc = 0xFFFFu;
            for (size_t k = 0; k < (size_t)len + 3u; k++) {
                crc ^= (uint32_t)p[pos + k] << 8;
                for (int b = 0; b < 8; b++) {
                    if ((crc & 0x8000u) != 0u) {
                        crc = ((crc << 1) ^ 0x1021u) & 0xFFFFu;
                    } else {
                        crc = (crc << 1) & 0xFFFFu;
                    }
                }
            }
            uint32_t exp_crc = ((uint32_t)p[pos + 3u + len] << 8) | (uint32_t)p[pos + 4u + len];
            if (crc != exp_crc) return -3;
            uint32_t fidx = meta & 0x0Fu;
            uint32_t ftot = ((meta >> 4) & 7u) + 1u;
            uint32_t flast = (meta >> 7) & 1u;
            if (fidx >= ftot) return -4;
            size_t slot = mcnt;
            for (size_t s = 0; s < mcnt; s++) {
                if (mid[s] == id) {
                    slot = s;
                    break;
                }
            }
            if (slot == mcnt) {
                if (mcnt >= 8u) return -5;
                mid[slot] = id;
                mtot[slot] = (uint8_t)ftot;
                mcnt++;
            } else if (mtot[slot] != (uint8_t)ftot) {
                return -5;
            }
            uint16_t bit = (uint16_t)(1u << fidx);
            if ((mmask[slot] & bit) != 0u) return -4;
            mmask[slot] = (uint16_t)(mmask[slot] | bit);
            if (flast != 0u && fidx + 1u == ftot) mlast[slot] = 1u;
            mbytes[slot] = (uint16_t)(mbytes[slot] + (uint16_t)len);
            pos += (size_t)len + 5u;
        }
        int32_t complete = 0;
        int32_t bytes_ok = 0;
        for (size_t s = 0; s < mcnt; s++) {
            uint16_t full = (uint16_t)((1u << mtot[s]) - 1u);
            if (mmask[s] == full && mlast[s] == 1u) {
                complete++;
                bytes_ok += (int32_t)mbytes[s];
            }
        }
        return (complete << 16) | (bytes_ok & 0xFFFF);
        """,
        read_cases(
            b"",
            b"\x01\x80\x00\x00",
            b"\x01\x80\x05ab\x00\x00",
            _frag_packet(1, 0, 1, 1, b"hi"),
            _frag_packet(2, 1, 2, 1, b"cd") + _frag_packet(2, 0, 2, 0, b"ab"),
            _frag_packet(3, 0, 2, 0, b"x") + _frag_packet(3, 0, 2, 0, b"y"),
            _frag_packet(4, 0, 2, 0, b"a") + _frag_packet(4, 1, 3, 0, b"b"),
            _frag_packet(5, 0, 1, 1, b"ok")[:-1] + b"\x00",
            _frag_packet(6, 0, 2, 0, b"only0") + _frag_packet(7, 0, 1, 1, b"done"),
        ),
    )

    add(
        131,
        5,
        "compact_and_merge_interval_records",
        "write",
        "byte-order ordering buffer-writes packed-output",
        """
        if ((n & 3u) != 0u) return -1;
        size_t cnt = n >> 2;
        if (cnt == 0u) return 0;
        for (size_t i = 0; i < cnt; i++) {
            uint32_t s = ((uint32_t)p[4u * i] << 8) | (uint32_t)p[4u * i + 1u];
            uint32_t e = ((uint32_t)p[4u * i + 2u] << 8) | (uint32_t)p[4u * i + 3u];
            if (e <= s) return -2;
        }
        for (size_t i = 1u; i < cnt; i++) {
            uint8_t k0 = p[4u * i];
            uint8_t k1 = p[4u * i + 1u];
            uint8_t k2 = p[4u * i + 2u];
            uint8_t k3 = p[4u * i + 3u];
            uint32_t ks = ((uint32_t)k0 << 8) | (uint32_t)k1;
            uint32_t ke = ((uint32_t)k2 << 8) | (uint32_t)k3;
            size_t j = i;
            while (j > 0u) {
                uint32_t ps = ((uint32_t)p[4u * (j - 1u)] << 8) | (uint32_t)p[4u * (j - 1u) + 1u];
                uint32_t pe = ((uint32_t)p[4u * (j - 1u) + 2u] << 8) | (uint32_t)p[4u * (j - 1u) + 3u];
                if (ps < ks || (ps == ks && pe <= ke)) break;
                p[4u * j] = p[4u * (j - 1u)];
                p[4u * j + 1u] = p[4u * (j - 1u) + 1u];
                p[4u * j + 2u] = p[4u * (j - 1u) + 2u];
                p[4u * j + 3u] = p[4u * (j - 1u) + 3u];
                j--;
            }
            p[4u * j] = k0;
            p[4u * j + 1u] = k1;
            p[4u * j + 2u] = k2;
            p[4u * j + 3u] = k3;
        }
        uint32_t gap = x & 0xFFu;
        size_t out = 0;
        uint32_t cur_s = ((uint32_t)p[0] << 8) | (uint32_t)p[1];
        uint32_t cur_e = ((uint32_t)p[2] << 8) | (uint32_t)p[3];
        uint32_t cov = 0u;
        for (size_t i = 1u; i < cnt; i++) {
            uint32_t ns = ((uint32_t)p[4u * i] << 8) | (uint32_t)p[4u * i + 1u];
            uint32_t ne = ((uint32_t)p[4u * i + 2u] << 8) | (uint32_t)p[4u * i + 3u];
            if (ns <= cur_e + gap) {
                if (ne > cur_e) cur_e = ne;
            } else {
                p[4u * out] = (uint8_t)(cur_s >> 8);
                p[4u * out + 1u] = (uint8_t)(cur_s & 0xFFu);
                p[4u * out + 2u] = (uint8_t)(cur_e >> 8);
                p[4u * out + 3u] = (uint8_t)(cur_e & 0xFFu);
                cov += cur_e - cur_s;
                out++;
                cur_s = ns;
                cur_e = ne;
            }
        }
        p[4u * out] = (uint8_t)(cur_s >> 8);
        p[4u * out + 1u] = (uint8_t)(cur_s & 0xFFu);
        p[4u * out + 2u] = (uint8_t)(cur_e >> 8);
        p[4u * out + 3u] = (uint8_t)(cur_e & 0xFFu);
        cov += cur_e - cur_s;
        out++;
        return ((int32_t)out << 16) | (int32_t)(cov & 0xFFFFu);
        """,
        write_cases(
            (0, b""),
            (0, b"\x00\x01\x00"),
            (0, b"\x00\x05\x00\x05"),
            (0, b"\x00\x0a\x00\x14\x00\x02\x00\x0c\x00\x1e\x00\x28"),
            (2, b"\x00\x01\x00\x04\x00\x06\x00\x0a\x00\x0e\x00\x10"),
            (0, b"\x00\x05\x00\x0f\x00\x05\x00\x08\x00\x06\x00\x12"),
        ),
        bytes([0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]),
    )

    add(
        132,
        5,
        "orderbook_record_match_engine",
        "read",
        "nested-loops tie-breaking ordering packed-output",
        """
        if ((n & 3u) != 0u) return -1;
        uint8_t r_side[16];
        uint8_t r_price[16];
        uint8_t r_qty[16];
        size_t r_cnt = 0;
        int32_t vol = 0;
        int32_t notional = 0;
        for (size_t i = 0; i < n; i += 4u) {
            uint8_t side = (uint8_t)(p[i] >> 7);
            uint8_t price = p[i + 1u];
            uint8_t qty = p[i + 2u];
            uint8_t ioc = (uint8_t)(p[i + 3u] & 1u);
            if (price == 0u || qty == 0u) return -2;
            while (qty > 0u) {
                size_t best = 16u;
                for (size_t j = 0; j < r_cnt; j++) {
                    if (r_qty[j] == 0u || r_side[j] == side) continue;
                    if (side == 0u) {
                        if (r_price[j] <= price) {
                            if (best == 16u || r_price[j] < r_price[best]) best = j;
                        }
                    } else {
                        if (r_price[j] >= price) {
                            if (best == 16u || r_price[j] > r_price[best]) best = j;
                        }
                    }
                }
                if (best == 16u) break;
                uint8_t fill = (qty < r_qty[best]) ? qty : r_qty[best];
                qty = (uint8_t)(qty - fill);
                r_qty[best] = (uint8_t)(r_qty[best] - fill);
                vol += (int32_t)fill;
                notional += (int32_t)fill * (int32_t)r_price[best];
            }
            if (qty > 0u && ioc == 0u && r_cnt < 16u) {
                r_side[r_cnt] = side;
                r_price[r_cnt] = price;
                r_qty[r_cnt] = qty;
                r_cnt++;
            }
        }
        return (vol << 16) | (notional & 0xFFFF);
        """,
        read_cases(
            b"",
            b"\x01\x0a\x02",
            b"\x01\x00\x05\x00",
            b"\x81\x0c\x05\x00\x82\x0a\x03\x00\x01\x0c\x06\x00",
            b"\x01\x14\x04\x00\x02\x12\x05\x00\x81\x10\x06\x01\x82\x12\x04\x00",
            b"\x01\x0a\x05\x01\x81\x0a\x05\x00",
            b"\x81\x05\x02\x00\x82\x05\x03\x00\x01\x06\x04\x00",
        ),
        bytes([0x01, 0x02, 0x81, 0x82, 10, 11, 12, 13, 1, 2, 3, 0]),
    )

    add(
        133,
        5,
        "tlv_normalize_dedup_sort_inplace",
        "write",
        "bounds ordering buffer-writes indirect-indexing",
        """
        size_t pos = 0;
        while (pos < n) {
            if (n - pos < 2u) return -1;
            uint32_t len = p[pos + 1u];
            if (len > 6u) return -2;
            if ((size_t)len > n - pos - 2u) return -3;
            pos += (size_t)len + 2u;
        }
        uint8_t min_tag = (uint8_t)(x & 0xFFu);
        uint8_t tags[32];
        uint8_t lens[32];
        uint8_t pay[32][6];
        size_t cnt = 0;
        pos = 0;
        while (pos < n) {
            uint8_t tag = p[pos];
            uint8_t len = p[pos + 1u];
            if (tag >= min_tag) {
                size_t slot = cnt;
                for (size_t s = 0; s < cnt; s++) {
                    if (tags[s] == tag) {
                        slot = s;
                        break;
                    }
                }
                if (slot == cnt) cnt++;
                tags[slot] = tag;
                lens[slot] = len;
                uint8_t mix = (uint8_t)(tag ^ len);
                for (uint8_t k = 0; k < len; k++) {
                    pay[slot][k] = (uint8_t)(p[pos + 2u + k] ^ mix);
                }
            }
            pos += (size_t)len + 2u;
        }
        uint8_t ord[32];
        for (size_t i = 0; i < cnt; i++) ord[i] = (uint8_t)i;
        for (size_t i = 1u; i < cnt; i++) {
            uint8_t cur = ord[i];
            size_t j = i;
            while (j > 0u && tags[ord[j - 1u]] > tags[cur]) {
                ord[j] = ord[j - 1u];
                j--;
            }
            ord[j] = cur;
        }
        size_t w = 0;
        for (size_t i = 0; i < cnt; i++) {
            uint8_t s = ord[i];
            uint8_t tag = tags[s];
            uint8_t len = lens[s];
            uint8_t mix = (uint8_t)(tag ^ len);
            p[w++] = tag;
            p[w++] = len;
            for (uint8_t k = 0; k < len; k++) {
                p[w++] = (uint8_t)(pay[s][k] ^ mix);
            }
        }
        return ((int32_t)w << 8) | (int32_t)cnt;
        """,
        write_cases(
            (0, b""),
            (0, b"\x05"),
            (0, b"\x05\x07abcdefg"),
            (0, b"\x05\x03ab"),
            (3, b"\x09\x02hi\x02\x01x\x05\x01a\x09\x01z\x03\x00"),
            (0, b"\x04\x0212\x01\x03abc\x04\x019\x02\x01q"),
        ),
        bytes([0, 1, 2, 3, 4, 5, 6, 10, 20, 30]),
    )

    add(
        134,
        5,
        "hierarchical_tlv_nested_depth_eval",
        "read",
        "state-machine bounds error-contract packed-output",
        """
        size_t end_stk[10];
        end_stk[0] = n;
        int32_t depth = 0;
        int32_t max_depth = 0;
        int32_t leaves = 0;
        int32_t total = 0;
        size_t pos = 0;
        while (pos < n || depth > 0) {
            while (depth > 0 && pos == end_stk[depth]) depth--;
            if (pos == n) break;
            size_t lim = end_stk[depth];
            if (lim - pos < 2u) return -1;
            uint8_t tag = p[pos];
            uint32_t len = p[pos + 1u];
            pos += 2u;
            if ((size_t)len > lim - pos) return -2;
            if ((tag & 0x80u) != 0u) {
                if (depth >= 8) return -4;
                depth++;
                end_stk[depth] = pos + (size_t)len;
                if (depth > max_depth) max_depth = depth;
            } else {
                if (len == 0u) return -3;
                int32_t s = 0;
                for (uint32_t k = 0; k < len; k++) s += (int32_t)p[pos + k];
                total += s * (depth + 1) * (int32_t)((tag & 7u) + 1u);
                leaves++;
                pos += (size_t)len;
            }
        }
        return (max_depth << 20) | (leaves << 12) | (total & 0xFFF);
        """,
        read_cases(
            b"",
            b"\x01",
            b"\x01\x00",
            b"\x81\x03\x01\x02a",
            b"\x02\x02\x03\x04\x81\x04\x01\x02\x05\x06",
            b"\x80\x07\x81\x05\x03\x03\x01\x02\x03",
            b"\x80\x00\x01\x01\x0a",
            b"\x80\x10\x80\x0e\x80\x0c\x80\x0a\x80\x08\x80\x06\x80\x04\x80\x02\x80\x00",
        ),
        bytes([0x01, 0x02, 0x03, 0x81, 0x82, 0x00, 0x04, 0x06, 0x08]),
    )

    add(
        135,
        5,
        "journal_apply_commit_or_rollback",
        "write",
        "byte-order state-machine buffer-writes error-contract",
        """
        uint32_t k = (x & 7u) + 2u;
        size_t tbytes = (size_t)k * 2u;
        if (n < tbytes) return -1;
        if ((n - tbytes) % 3u != 0u) return -2;
        uint16_t committed[10];
        uint16_t work[10];
        for (uint32_t i = 0; i < k; i++) {
            uint16_t v = (uint16_t)(((uint32_t)p[2u * i] << 8) | (uint32_t)p[2u * i + 1u]);
            committed[i] = v;
            work[i] = v;
        }
        int32_t commits = 0;
        int32_t rollbacks = 0;
        int err = 0;
        for (size_t pos = tbytes; pos < n; pos += 3u) {
            uint32_t op = (uint32_t)(p[pos] >> 5);
            uint32_t reg = (uint32_t)(p[pos] & 0x1Fu);
            uint32_t arg = ((uint32_t)p[pos + 1u] << 8) | (uint32_t)p[pos + 2u];
            if (op == 0u) {
                if (reg >= k) { err = 1; break; }
                uint32_t s = (uint32_t)work[reg] + arg;
                work[reg] = (uint16_t)(s > 65535u ? 65535u : s);
            } else if (op == 1u) {
                if (reg >= k) { err = 1; break; }
                work[reg] = (work[reg] > arg) ? (uint16_t)(work[reg] - arg) : 0u;
            } else if (op == 2u) {
                if (reg >= k) { err = 1; break; }
                work[reg] = (uint16_t)(work[reg] ^ arg);
            } else if (op == 3u) {
                if (arg != 0x5A5Au) { err = 1; break; }
                for (uint32_t i = 0; i < k; i++) committed[i] = work[i];
                commits++;
            } else if (op == 4u) {
                for (uint32_t i = 0; i < k; i++) work[i] = committed[i];
                rollbacks++;
            } else {
                err = 1;
                break;
            }
        }
        for (uint32_t i = 0; i < k; i++) {
            p[2u * i] = (uint8_t)(committed[i] >> 8);
            p[2u * i + 1u] = (uint8_t)(committed[i] & 0xFFu);
        }
        if (err) return -(10 + commits);
        return (commits << 8) | rollbacks;
        """,
        write_cases(
            (0, b"\x00\x01\x00"),
            (0, b"\x00\x01\x00\x02\x00\x00"),
            (0, b"\x00\x10\x00\x20\x00\x00\x05\x60\x5a\x5a\x21\x00\x08"),
            (0, b"\x00\x10\x00\x20\x00\x00\x05\x80\x00\x00\x41\x00\x0f\x60\x5a\x5a"),
            (0, b"\x00\x10\x00\x20\x00\x00\x05\x60\x5a\x5a\x02\x00\x01"),
            (1, b"\x00\x05\x00\x06\x00\x07\x02\x00\x03\x60\x00\x00"),
        ),
        bytes([0x00, 0x01, 0x20, 0x21, 0x40, 0x60, 0x80, 0x5A, 0x05, 0x10]),
    )

    add(
        136,
        5,
        "multi_stream_priority_merge_checksum",
        "read",
        "bounds nested-loops ordering packed-output",
        """
        if (n < 3u) return -1;
        uint32_t k = p[0];
        if (k != 2u && k != 3u) return -1;
        if (n < 1u + (size_t)k) return -2;
        size_t cur[3];
        size_t end[3];
        size_t off = 1u + (size_t)k;
        for (uint32_t s = 0; s < k; s++) {
            uint32_t len = p[1u + s];
            if ((len & 1u) != 0u || (size_t)len > n - off) return -2;
            cur[s] = off;
            end[s] = off + (size_t)len;
            off += (size_t)len;
        }
        if (off != n) return -2;
        for (uint32_t s = 0; s < k; s++) {
            for (size_t j = cur[s] + 2u; j < end[s]; j += 2u) {
                if (p[j] <= p[j - 2u]) return -3;
            }
        }
        uint32_t h = 17u;
        int32_t uniq = 0;
        while (1) {
            uint32_t min_k = 256u;
            for (uint32_t s = 0; s < k; s++) {
                if (cur[s] < end[s] && p[cur[s]] < min_k) min_k = p[cur[s]];
            }
            if (min_k == 256u) break;
            uint32_t merged_val = 0u;
            uint32_t first_s = 4u;
            for (uint32_t s = 0; s < k; s++) {
                if (cur[s] < end[s] && p[cur[s]] == min_k) {
                    if (first_s == 4u) first_s = s;
                    merged_val += p[cur[s] + 1u];
                    cur[s] += 2u;
                }
            }
            h = (h * 31u + min_k * 7u + merged_val + first_s) & 0xFFFFu;
            uniq++;
        }
        return (uniq << 16) | (int32_t)h;
        """,
        read_cases(
            b"",
            b"\x01\x00",
            b"\x02\x03\x00abc",
            b"\x02\x04\x02\x05\x01\x03\x02\x01\x09",
            b"\x02\x04\x04\x01\x0a\x05\x0b\x02\x0c\x05\x0d",
            b"\x03\x02\x04\x02\x02\x01\x01\x05\x02\x06\x02\x09",
            b"\x02\x00\x00",
        ),
        bytes([2, 3, 0, 2, 4, 6, 8, 1, 5, 7, 9, 10]),
    )

    add(
        137,
        5,
        "rle_packet_decode_verified_inplace",
        "write",
        "bit-fields bounds buffer-writes error-contract",
        """
        if (n < 3u || p[0] != 0xD3u) return -1;
        uint8_t flags = p[1];
        uint8_t out[64];
        size_t pos = 2u;
        size_t lim = n - 1u;
        size_t out_len = 0;
        uint32_t sum = 0u;
        while (pos < lim) {
            uint8_t tok = p[pos++];
            if ((tok & 0x80u) != 0u) {
                uint32_t run = (uint32_t)(tok & 0x7Fu) + 2u;
                if (pos >= lim) return -2;
                if (run > n - out_len) return -4;
                uint8_t v = p[pos++];
                for (uint32_t k = 0; k < run; k++) out[out_len++] = v;
                sum += (uint32_t)v * run;
            } else {
                uint32_t run = (uint32_t)(tok & 0x7Fu) + 1u;
                if (run > lim - pos) return -2;
                if (run > n - out_len) return -4;
                for (uint32_t k = 0; k < run; k++) {
                    uint8_t v = p[pos++];
                    out[out_len++] = v;
                    sum += v;
                }
            }
        }
        if ((sum & 0xFFu) != p[lim]) return -3;
        uint8_t mask = ((flags & 1u) != 0u) ? (uint8_t)(x & 0xFFu) : 0u;
        for (size_t i = 0; i < out_len; i++) {
            p[i] = (uint8_t)(out[i] ^ mask);
        }
        return (int32_t)out_len;
        """,
        write_cases(
            (0x55, b""),
            (0x55, b"\x00\x00\x00"),
            (0x55, _rle_packet(0, b"\x81A\x01BC", b"AAABC")),
            (0x20, _rle_packet(1, b"\x82x\x00y", b"xxxxy")),
            (0x00, _rle_packet(0, b"\x81A", b"AAA")[:-1] + b"\x00"),
            (0x00, b"\xd3\x00\x85A\x00"),
            (0x00, b"\xd3\x00\x02A\x00"),
        ),
        bytes([0xD3, 0x00, 0x01, 0x02, 0x80, 0x81, 0x05, 0x0A]),
    )

    add(
        138,
        5,
        "schedule_record_greedy_profit_window",
        "read",
        "byte-order ordering recurrence nested-loops",
        """
        if ((n & 3u) != 0u) return -1;
        size_t cnt = n >> 2;
        if (cnt == 0u) return 0;
        for (size_t i = 0; i < cnt; i++) {
            if (p[4u * i] >= p[4u * i + 1u]) return -2;
        }
        uint8_t ord[16];
        for (size_t i = 0; i < cnt; i++) ord[i] = (uint8_t)i;
        for (size_t i = 1u; i < cnt; i++) {
            uint8_t cur = ord[i];
            uint8_t ce = p[4u * cur + 1u];
            uint8_t cs = p[4u * cur];
            size_t j = i;
            while (j > 0u) {
                uint8_t prev = ord[j - 1u];
                uint8_t pe = p[4u * prev + 1u];
                uint8_t ps = p[4u * prev];
                if (pe < ce || (pe == ce && ps <= cs)) break;
                ord[j] = prev;
                j--;
            }
            ord[j] = cur;
        }
        int32_t dp[17];
        dp[0] = 0;
        for (size_t i = 1u; i <= cnt; i++) {
            uint8_t id = ord[i - 1u];
            uint8_t st = p[4u * id];
            int32_t prof = (int32_t)((uint32_t)p[4u * id + 2u] | ((uint32_t)p[4u * id + 3u] << 8));
            size_t prev = 0;
            for (size_t j = i - 1u; j > 0u; j--) {
                if (p[4u * ord[j - 1u] + 1u] <= st) {
                    prev = j;
                    break;
                }
            }
            int32_t take = dp[prev] + prof;
            dp[i] = (take > dp[i - 1u]) ? take : dp[i - 1u];
        }
        return dp[cnt];
        """,
        read_cases(
            b"",
            b"\x01\x05\x0a",
            b"\x05\x05\x10\x00",
            b"\x01\x04\x14\x00\x03\x05\x1e\x00\x04\x07\x19\x00",
            b"\x00\x06\x32\x00\x00\x02\x14\x00\x02\x04\x14\x00\x04\x06\x14\x00",
            b"\x05\x0a\x64\x00\x01\x06\x50\x00\x00\x03\x28\x00\x03\x05\x28\x00",
        ),
        bytes([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20, 50]),
    )

    return rows
