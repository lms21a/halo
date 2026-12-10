"""Fresh Stage 3-5 2D grid and cellular-automaton training functions for RL decompilation."""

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
                "grids",
                kind,
                body,
                cases,
                alphabet=alphabet,
                stage=stage,
                skills=tuple(skills.split()),
            )
        )

    # ---- Stage 3 (9 functions: r061 - r069) ----

    add(
        61,
        3,
        "grid_checkerboard_border_balance",
        "read",
        "nested-loops bounds signedness loop-state",
        """
        if (n < 2) return -1;
        size_t w = p[0];
        if (w == 0 || w > 16) return -1;
        size_t rem = n - 1;
        size_t rows = (rem + w - 1) / w;
        int32_t balance = 0;
        for (size_t r = 0; r < rows; r++) {
            for (size_t c = 0; c < w; c++) {
                size_t pos = r * w + c;
                if (pos >= rem) break;
                int32_t val = (int32_t)p[1 + pos];
                int32_t edge = (r == 0 || c == 0 || r + 1 == rows || c + 1 == w) ? 2 : 1;
                if (((r + c) & 1u) == 0) balance += val * edge;
                else balance -= val * edge;
            }
        }
        return balance;
        """,
        read_cases(
            b"",
            b"\x03",
            b"\x00\x05\x06",
            b"\x11\x01\x02",
            b"\x02\x0a\x03\x04\x09",
            b"\x03\x01\x02\x03\x04\x05\x06\x07\x08\x09",
            b"\x03\x05\x01\x02\x08\x03",
            b"\x04" + bytes(range(1, 17)),
        ),
        bytes(range(1, 20)),
    )

    add(
        62,
        3,
        "grid_four_neighbor_peaks",
        "read",
        "nested-loops bounds ordering packed-output",
        """
        if (n < 2) return -1;
        size_t w = p[0] & 15u;
        if (w < 2) return -1;
        size_t h = (n - 1) / w;
        if (h == 0) return 0;
        int32_t peaks = 0;
        int32_t best = 0;
        for (size_t r = 0; r < h; r++) {
            for (size_t c = 0; c < w; c++) {
                uint8_t cur = p[1 + r * w + c];
                if (r > 0 && cur <= p[1 + (r - 1) * w + c]) continue;
                if (r + 1 < h && cur <= p[1 + (r + 1) * w + c]) continue;
                if (c > 0 && cur <= p[1 + r * w + (c - 1)]) continue;
                if (c + 1 < w && cur <= p[1 + r * w + (c + 1)]) continue;
                peaks++;
                if ((int32_t)cur > best) best = (int32_t)cur;
            }
        }
        return (peaks << 8) | best;
        """,
        read_cases(
            b"",
            b"\x01\x09\x08",
            b"\x03\x05\x02",
            b"\x03\x01\x09\x01\x02\x03\x02\x07\x01\x08",
            b"\x04\x05\x05\x05\x05\x05\x05\x05\x05",
            b"\x02\x09\x01\x02\x08\x01",
            b"\x03\x01\x02\x03\x04\x09\x04\x03\x02\x01",
        ),
        bytes([1, 2, 3, 4, 5, 8, 12, 20]),
    )

    add(
        63,
        3,
        "grid_box_blur_3x3_inplace",
        "write",
        "nested-loops rounding bounds buffer-writes",
        """
        size_t w = (size_t)(x & 7u) + 2u;
        size_t h = n / w;
        if (h == 0) return 0;
        int32_t delta_min = (int32_t)((x >> 8) & 15u) + 1;
        int32_t blurred[64];
        for (size_t r = 0; r < h; r++) {
            for (size_t c = 0; c < w; c++) {
                int32_t acc = 0;
                int32_t cnt = 0;
                size_t r0 = r > 0 ? r - 1 : 0;
                size_t r1 = r + 1 < h ? r + 1 : h - 1;
                size_t c0 = c > 0 ? c - 1 : 0;
                size_t c1 = c + 1 < w ? c + 1 : w - 1;
                for (size_t rr = r0; rr <= r1; rr++) {
                    for (size_t cc = c0; cc <= c1; cc++) {
                        acc += (int32_t)p[rr * w + cc];
                        cnt++;
                    }
                }
                blurred[r * w + c] = (acc + cnt / 2) / cnt;
            }
        }
        int32_t moved = 0;
        for (size_t i = 0; i < h * w; i++) {
            int32_t diff = blurred[i] - (int32_t)p[i];
            if (diff < 0) diff = -diff;
            if (diff >= delta_min) moved++;
            p[i] = (uint8_t)blurred[i];
        }
        return moved;
        """,
        write_cases(
            (0, b""),
            (1, b"\x10\x20"),
            (1, bytes([0, 90, 0, 90, 240, 90, 0, 90, 0])),
            (0x0502, bytes([10, 20, 30, 40, 200, 10, 20, 30, 50, 60, 70, 80, 99])),
            (0x0200, bytes([100, 100, 100, 100])),
            (0x0103, bytes([0, 255, 0, 255, 0, 255, 0, 255, 0, 255])),
        ),
        bytes([0, 16, 48, 96, 160, 224, 255]),
    )

    add(
        64,
        3,
        "grid_square_diagonal_dominance",
        "read",
        "nested-loops signedness bounds packed-output",
        """
        if (n == 0) return -1;
        size_t s = 1;
        while ((s + 1) * (s + 1) <= n) s++;
        int32_t strict_rows = 0;
        int32_t weak_rows = 0;
        for (size_t r = 0; r < s; r++) {
            int32_t diag = (int32_t)p[r * s + r] - 128;
            if (diag < 0) diag = -diag;
            int32_t off = 0;
            for (size_t c = 0; c < s; c++) {
                if (c == r) continue;
                int32_t v = (int32_t)p[r * s + c] - 128;
                if (v < 0) v = -v;
                off += v;
            }
            if (diag > off) strict_rows++;
            if (diag >= off) weak_rows++;
        }
        return (strict_rows << 4) | weak_rows;
        """,
        read_cases(
            b"",
            b"\x80",
            b"\x90",
            bytes([200, 130, 126, 20]),
            bytes([180, 130, 130, 128, 220, 129, 130, 128, 132]),
            bytes([128] * 16),
            bytes([255, 0, 255, 0, 255, 0, 255, 0, 255]),
        ),
        bytes([80, 118, 126, 128, 130, 138, 180, 220]),
    )

    add(
        65,
        3,
        "grid_cross_erosion_inplace",
        "write",
        "nested-loops bounds bit-fields buffer-writes",
        """
        size_t w = (size_t)(x & 7u) + 2u;
        size_t h = n / w;
        if (h == 0) return 0;
        uint8_t thr = (uint8_t)((x >> 8) & 255u);
        int32_t pad_one = (int32_t)((x >> 16) & 1u);
        int32_t next_cells[64];
        int32_t kept = 0;
        for (size_t r = 0; r < h; r++) {
            for (size_t c = 0; c < w; c++) {
                int32_t ok = (p[r * w + c] >= thr) ? 1 : 0;
                if (ok) {
                    int32_t up = r > 0 ? (p[(r - 1) * w + c] >= thr) : pad_one;
                    int32_t dn = r + 1 < h ? (p[(r + 1) * w + c] >= thr) : pad_one;
                    int32_t lt = c > 0 ? (p[r * w + (c - 1)] >= thr) : pad_one;
                    int32_t rt = c + 1 < w ? (p[r * w + (c + 1)] >= thr) : pad_one;
                    ok = up && dn && lt && rt;
                }
                next_cells[r * w + c] = ok ? 255 : 0;
                kept += ok;
            }
        }
        for (size_t i = 0; i < h * w; i++) {
            p[i] = (uint8_t)next_cells[i];
        }
        return kept;
        """,
        write_cases(
            (0x008001, b""),
            (0x008001, bytes([200, 200, 200, 200, 200, 200, 200, 200, 200])),
            (0x018001, bytes([200, 200, 200, 200, 200, 200, 200, 200, 200])),
            (0x004002, bytes([0, 90, 0, 0, 90, 90, 90, 0, 0, 90, 0, 0])),
            (0x014002, bytes([90, 90, 0, 90, 90, 90, 90, 0, 90, 90, 90, 90])),
        ),
        bytes([0, 32, 64, 128, 192, 255]),
    )

    add(
        66,
        3,
        "grid_square_orient_inplace",
        "write",
        "nested-loops bounds buffer-writes bit-fields",
        """
        if (n == 0) return -1;
        size_t s = 1;
        while ((s + 1) * (s + 1) <= n) s++;
        uint32_t mode = x & 3u;
        int32_t dst[64];
        for (size_t r = 0; r < s; r++) {
            for (size_t c = 0; c < s; c++) {
                size_t nr = r, nc = c;
                if (mode == 0u) {
                    nr = c;
                    nc = r;
                } else if (mode == 1u) {
                    nr = c;
                    nc = s - 1u - r;
                } else if (mode == 2u) {
                    nr = s - 1u - r;
                    nc = s - 1u - c;
                } else {
                    nr = s - 1u - c;
                    nc = r;
                }
                dst[nr * s + nc] = (int32_t)p[r * s + c];
            }
        }
        for (size_t i = 0; i < s * s; i++) {
            p[i] = (uint8_t)dst[i];
        }
        int32_t trace = 0;
        for (size_t d = 0; d < s; d++) {
            trace += (int32_t)p[d * s + d];
        }
        return trace;
        """,
        write_cases(
            (0, b""),
            (0, b"\x07"),
            (0, bytes([1, 2, 3, 4, 5, 6, 7, 8, 9])),
            (1, bytes([1, 2, 3, 4, 5, 6, 7, 8, 9, 99])),
            (2, bytes([10, 20, 30, 40])),
            (3, bytes(range(1, 18))),
        ),
    )

    add(
        67,
        3,
        "grid_island_perimeter_4conn",
        "read",
        "nested-loops bounds loop-state error-contract",
        """
        if (n < 2) return -1;
        size_t w = p[0];
        if (w == 0 || w > 16) return -1;
        uint8_t thr = p[1];
        size_t rem = n - 2;
        size_t rows = (rem + w - 1) / w;
        int32_t perim = 0;
        for (size_t r = 0; r < rows; r++) {
            for (size_t c = 0; c < w; c++) {
                size_t idx = r * w + c;
                if (idx >= rem) break;
                if (p[2 + idx] <= thr) continue;
                int32_t edges = 4;
                if (r > 0 && p[2 + (r - 1) * w + c] > thr) edges--;
                if (r + 1 < rows && (r + 1) * w + c < rem && p[2 + (r + 1) * w + c] > thr) edges--;
                if (c > 0 && p[2 + idx - 1] > thr) edges--;
                if (c + 1 < w && idx + 1 < rem && p[2 + idx + 1] > thr) edges--;
                perim += edges;
            }
        }
        return perim;
        """,
        read_cases(
            b"",
            b"\x03",
            b"\x00\x00\x05",
            b"\x03\x00\x01\x00\x01\x01\x01\x00\x00\x01",
            b"\x04\x0a\x0b\x0b\x00\x00\x0b\x0b\x00\x0c",
            b"\x02\x05\x01\x02\x03\x04",
            b"\x03\x01\x05\x05\x05\x05\x05\x05\x05\x05\x05",
        ),
        bytes([0, 0, 1, 2, 3, 5, 10]),
    )

    add(
        68,
        3,
        "grid_bitboard_life_rule",
        "scalar",
        "bit-fields nested-loops bounds loop-state",
        """
        uint32_t wrap_x = y & 1u;
        uint32_t lo_nb = (y >> 1) & 7u;
        uint32_t hi_nb = (y >> 4) & 7u;
        if (lo_nb > hi_nb) {
            uint32_t t = lo_nb;
            lo_nb = hi_nb;
            hi_nb = t;
        }
        uint32_t out = 0;
        for (int32_t r = 0; r < 4; r++) {
            for (int32_t c = 0; c < 8; c++) {
                uint32_t nb = 0;
                for (int32_t dr = -1; dr <= 1; dr++) {
                    int32_t nr = r + dr;
                    if (nr < 0 || nr >= 4) continue;
                    for (int32_t dc = -1; dc <= 1; dc++) {
                        if (dr == 0 && dc == 0) continue;
                        int32_t nc = c + dc;
                        if (wrap_x) nc &= 7;
                        else if (nc < 0 || nc >= 8) continue;
                        nb += (x >> (uint32_t)(nr * 8 + nc)) & 1u;
                    }
                }
                if (nb >= lo_nb && nb <= hi_nb) {
                    out |= 1u << (uint32_t)(r * 8 + c);
                }
            }
        }
        return (int32_t)out;
        """,
        scalar_cases(
            (0x00000000, 0x34),
            (0x00070000, 0x36),
            (0x00070000, 0x37),
            (0x81818181, 0x25),
            (0x81818181, 0x24),
            (0xFFFFFFFF, 0x56),
            (0x0F0F0F0F, 0x42),
        ),
    )

    add(
        69,
        3,
        "grid_saddle_point_best",
        "read",
        "nested-loops tie-breaking error-contract packed-output",
        """
        if (n < 2) return -1;
        size_t w = p[0];
        size_t h = p[1];
        if (w == 0 || h == 0 || w > 16 || h > 16) return -1;
        if (w * h > n - 2) return -1;
        int32_t best_val = -1;
        int32_t best_packed = -2;
        for (size_t r = 0; r < h; r++) {
            uint8_t row_min = 255;
            for (size_t c = 0; c < w; c++) {
                uint8_t v = p[2 + r * w + c];
                if (v < row_min) row_min = v;
            }
            for (size_t c = 0; c < w; c++) {
                uint8_t v = p[2 + r * w + c];
                if (v != row_min) continue;
                int32_t is_col_max = 1;
                for (size_t rr = 0; rr < h; rr++) {
                    if (p[2 + rr * w + c] > v) {
                        is_col_max = 0;
                        break;
                    }
                }
                if (is_col_max && (int32_t)v > best_val) {
                    best_val = (int32_t)v;
                    best_packed = ((int32_t)r << 12) | ((int32_t)c << 8) | (int32_t)v;
                }
            }
        }
        return best_packed;
        """,
        read_cases(
            b"",
            b"\x03\x03\x01\x02",
            b"\x03\x03\x03\x07\x08\x09\x0b\x0d\x0f\x10\x11",
            b"\x02\x02\x01\x04\x04\x01",
            b"\x03\x02\x05\x05\x05\x05\x05\x05",
            b"\x01\x04\x02\x09\x04\x09",
            b"\x03\x03\x01\x02\x03\x04\x05\x06\x01\x02\x03",
        ),
        bytes([1, 2, 3, 4, 5, 6, 7, 8, 9]),
    )

    # ---- Stage 4 (12 functions: r070 - r081) ----

    add(
        70,
        4,
        "grid_life_step_packed_inplace",
        "write",
        "nested-loops bounds bit-fields buffer-writes",
        """
        size_t w = (size_t)(x & 7u) + 3u;
        size_t h = n / w;
        if (h < 2) return -1;
        uint32_t torus = (x >> 3) & 1u;
        int32_t next_state[64];
        int32_t flipped = 0;
        for (size_t r = 0; r < h; r++) {
            for (size_t c = 0; c < w; c++) {
                int32_t nb = 0;
                for (int32_t dr = -1; dr <= 1; dr++) {
                    int32_t nr = (int32_t)r + dr;
                    if (torus) {
                        if (nr < 0) nr = (int32_t)h - 1;
                        else if (nr >= (int32_t)h) nr = 0;
                    } else if (nr < 0 || nr >= (int32_t)h) {
                        continue;
                    }
                    for (int32_t dc = -1; dc <= 1; dc++) {
                        if (dr == 0 && dc == 0) continue;
                        int32_t nc = (int32_t)c + dc;
                        if (torus) {
                            if (nc < 0) nc = (int32_t)w - 1;
                            else if (nc >= (int32_t)w) nc = 0;
                        } else if (nc < 0 || nc >= (int32_t)w) {
                            continue;
                        }
                        nb += (int32_t)(p[(size_t)nr * w + (size_t)nc] & 1u);
                    }
                }
                int32_t cur = (int32_t)(p[r * w + c] & 1u);
                int32_t nxt = cur ? (nb == 2 || nb == 3) : (nb == 3);
                if (nxt != cur) flipped++;
                next_state[r * w + c] = nxt | (nb << 4);
            }
        }
        for (size_t i = 0; i < h * w; i++) {
            p[i] = (uint8_t)next_state[i];
        }
        return flipped;
        """,
        write_cases(
            (0, b"\x01\x00\x01"),
            (0, bytes([0, 1, 0, 0, 1, 0, 0, 1, 0])),
            (8, bytes([0, 1, 0, 0, 1, 0, 0, 1, 0])),
            (1, bytes([1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1])),
            (9, bytes([1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0])),
        ),
        bytes([0, 1, 0, 1, 2, 3]),
    )

    add(
        71,
        4,
        "grid_diag_weighted_min_path",
        "read",
        "nested-loops recurrence bounds ordering",
        """
        if (n < 2) return -1;
        size_t w = p[0];
        size_t h = p[1];
        if (w == 0 || h == 0 || w > 12 || h > 12) return -1;
        if (w * h > n - 2) return -1;
        int32_t dp[64];
        for (size_t r = 0; r < h; r++) {
            for (size_t c = 0; c < w; c++) {
                int32_t v = (int32_t)p[2 + r * w + c];
                if (r == 0 && c == 0) {
                    dp[0] = v;
                    continue;
                }
                int32_t best = 0x3fffffff;
                if (r > 0) {
                    int32_t cand = dp[(r - 1) * w + c] + v;
                    if (cand < best) best = cand;
                }
                if (c > 0) {
                    int32_t cand = dp[r * w + (c - 1)] + v;
                    if (cand < best) best = cand;
                }
                if (r > 0 && c > 0) {
                    int32_t diag_cost = v + (v >> 1);
                    int32_t cand = dp[(r - 1) * w + (c - 1)] + diag_cost;
                    if (cand < best) best = cand;
                }
                dp[r * w + c] = best;
            }
        }
        return dp[h * w - 1];
        """,
        read_cases(
            b"",
            b"\x03\x03\x01\x02",
            b"\x01\x01\x07",
            b"\x03\x03\x01\x09\x09\x09\x02\x09\x09\x09\x01",
            b"\x03\x03\x02\x01\x01\x09\x09\x01\x09\x09\x02",
            b"\x04\x03\x05\x02\x08\x01\x04\x03\x02\x07\x09\x01\x04\x02",
        ),
        bytes([1, 2, 3, 5, 8, 13, 21, 34]),
    )

    add(
        72,
        4,
        "grid_max_path_mark_inplace",
        "write",
        "nested-loops recurrence tie-breaking buffer-writes",
        """
        size_t w = (size_t)(x & 7u) + 2u;
        size_t h = n / w;
        if (h < 2) return -1;
        int32_t dp[64];
        int32_t from_dir[64];
        for (size_t r = 0; r < h; r++) {
            for (size_t c = 0; c < w; c++) {
                size_t idx = r * w + c;
                int32_t v = (int32_t)p[idx];
                if (r == 0 && c == 0) {
                    dp[idx] = v;
                    from_dir[idx] = 0;
                } else if (r == 0) {
                    dp[idx] = dp[idx - 1] + v;
                    from_dir[idx] = 2;
                } else if (c == 0) {
                    dp[idx] = dp[idx - w] + v;
                    from_dir[idx] = 1;
                } else {
                    int32_t up = dp[idx - w];
                    int32_t lt = dp[idx - 1];
                    if (up >= lt) {
                        dp[idx] = up + v;
                        from_dir[idx] = 1;
                    } else {
                        dp[idx] = lt + v;
                        from_dir[idx] = 2;
                    }
                }
            }
        }
        int32_t total = dp[h * w - 1];
        size_t cr = h - 1;
        size_t cc = w - 1;
        while (1) {
            size_t idx = cr * w + cc;
            p[idx] ^= 0xffu;
            int32_t d = from_dir[idx];
            if (d == 0) break;
            if (d == 1) cr--;
            else cc--;
        }
        return total;
        """,
        write_cases(
            (0, b"\x05\x06"),
            (1, bytes([1, 2, 3, 4, 5, 6, 7, 8, 9])),
            (1, bytes([5, 5, 5, 5, 5, 5, 5, 5, 5])),
            (2, bytes([1, 9, 1, 1, 1, 1, 9, 1, 1, 1, 1, 9])),
            (0, bytes([10, 2, 3, 20, 4, 30])),
        ),
        bytes([1, 2, 4, 8, 12, 20, 30]),
    )

    add(
        73,
        4,
        "grid_sobel_magnitude_inplace",
        "write",
        "nested-loops signedness saturation buffer-writes",
        """
        size_t w = (size_t)(x & 7u) + 3u;
        size_t h = n / w;
        if (h < 3) return -1;
        int32_t edge_thr = (int32_t)((x >> 8) & 255u);
        int32_t out[64];
        int32_t strong = 0;
        for (size_t r = 0; r < h; r++) {
            for (size_t c = 0; c < w; c++) {
                size_t idx = r * w + c;
                if (r == 0 || c == 0 || r + 1 == h || c + 1 == w) {
                    out[idx] = 0;
                    continue;
                }
                int32_t tl = p[(r - 1) * w + (c - 1)];
                int32_t tc = p[(r - 1) * w + c];
                int32_t tr = p[(r - 1) * w + (c + 1)];
                int32_t ml = p[r * w + (c - 1)];
                int32_t mr = p[r * w + (c + 1)];
                int32_t bl = p[(r + 1) * w + (c - 1)];
                int32_t bc = p[(r + 1) * w + c];
                int32_t br = p[(r + 1) * w + (c + 1)];
                int32_t gx = -tl + tr - 2 * ml + 2 * mr - bl + br;
                int32_t gy = -tl - 2 * tc - tr + bl + 2 * bc + br;
                if (gx < 0) gx = -gx;
                if (gy < 0) gy = -gy;
                int32_t mag = (gx + gy) >> 2;
                if (mag > 255) mag = 255;
                out[idx] = mag;
                if (mag >= edge_thr) strong++;
            }
        }
        for (size_t i = 0; i < h * w; i++) {
            p[i] = (uint8_t)out[i];
        }
        return strong;
        """,
        write_cases(
            (0x1000, b"\x01\x02\x03\x04\x05"),
            (0x2000, bytes([0, 0, 255, 0, 0, 255, 0, 0, 255])),
            (0x1001, bytes([10, 10, 10, 10, 10, 240, 240, 10, 10, 240, 240, 10, 10, 10, 10, 10])),
            (0x0502, bytes([50] * 20)),
            (0x4001, bytes(range(0, 256, 16))),
        ),
        bytes([0, 32, 96, 160, 224, 255]),
    )

    add(
        74,
        4,
        "grid_components_count_and_max",
        "read",
        "nested-loops indirect-indexing loop-state packed-output",
        """
        if (n < 3) return -1;
        size_t w = p[0];
        if (w == 0 || w > 16) return -1;
        uint8_t thr = p[1];
        size_t h = (n - 2) / w;
        if (h == 0) return -1;
        size_t total = h * w;
        int32_t seen[64];
        for (size_t i = 0; i < total; i++) seen[i] = 2;
        uint8_t stk[64];
        int32_t comps = 0;
        int32_t best_sz = 0;
        for (size_t i = 0; i < total; i++) {
            if (seen[i] == 3 || p[2 + i] < thr) continue;
            comps++;
            size_t top = 0;
            stk[top++] = (uint8_t)i;
            seen[i] = 3;
            int32_t sz = 0;
            while (top > 0) {
                size_t cur = stk[--top];
                sz++;
                size_t r = cur / w;
                size_t c = cur % w;
                if (r > 0 && seen[cur - w] == 2 && p[2 + cur - w] >= thr) {
                    seen[cur - w] = 3;
                    stk[top++] = (uint8_t)(cur - w);
                }
                if (r + 1 < h && seen[cur + w] == 2 && p[2 + cur + w] >= thr) {
                    seen[cur + w] = 3;
                    stk[top++] = (uint8_t)(cur + w);
                }
                if (c > 0 && seen[cur - 1] == 2 && p[2 + cur - 1] >= thr) {
                    seen[cur - 1] = 3;
                    stk[top++] = (uint8_t)(cur - 1);
                }
                if (c + 1 < w && seen[cur + 1] == 2 && p[2 + cur + 1] >= thr) {
                    seen[cur + 1] = 3;
                    stk[top++] = (uint8_t)(cur + 1);
                }
            }
            if (sz > best_sz) best_sz = sz;
        }
        return (comps << 8) | best_sz;
        """,
        read_cases(
            b"",
            b"\x03\x05\x01",
            b"\x00\x01\x09\x09",
            b"\x04\x05\x09\x09\x00\x09\x09\x00\x00\x09\x00\x09\x09\x09",
            b"\x03\x08\x01\x02\x03\x04\x05\x06",
            b"\x03\x01\x05\x00\x05\x00\x05\x00\x05\x00\x05",
            b"\x02\x02\x05\x05\x05\x05\x05\x05",
        ),
        bytes([0, 0, 1, 2, 6, 9, 12]),
    )

    add(
        75,
        4,
        "grid_tolerant_flood_recolor",
        "write",
        "nested-loops indirect-indexing bounds buffer-writes",
        """
        size_t w = (size_t)(x & 7u) + 2u;
        size_t h = n / w;
        if (h == 0) return -1;
        size_t total = h * w;
        size_t sr = (size_t)((x >> 4) & 7u) % h;
        size_t sc = (size_t)((x >> 8) & 7u) % w;
        uint8_t paint = (uint8_t)((x >> 16) & 255u);
        int32_t tol = (int32_t)((x >> 24) & 31u);
        size_t start = sr * w + sc;
        int32_t base = (int32_t)p[start];
        int32_t mark[64];
        for (size_t i = 0; i < total; i++) mark[i] = 2;
        uint8_t q[64];
        size_t head = 0, tail = 0;
        mark[start] = 3;
        q[tail++] = (uint8_t)start;
        while (head < tail) {
            size_t cur = q[head++];
            size_t r = cur / w;
            size_t c = cur % w;
            size_t nbrs[4];
            size_t nc = 0;
            if (r > 0) nbrs[nc++] = cur - w;
            if (r + 1 < h) nbrs[nc++] = cur + w;
            if (c > 0) nbrs[nc++] = cur - 1;
            if (c + 1 < w) nbrs[nc++] = cur + 1;
            for (size_t k = 0; k < nc; k++) {
                size_t nxt = nbrs[k];
                if (mark[nxt] == 3) continue;
                int32_t diff = (int32_t)p[nxt] - base;
                if (diff < 0) diff = -diff;
                if (diff <= tol) {
                    mark[nxt] = 3;
                    q[tail++] = (uint8_t)nxt;
                }
            }
        }
        for (size_t i = 0; i < tail; i++) {
            p[q[i]] = paint;
        }
        return (int32_t)tail;
        """,
        write_cases(
            (0x05FF0001, b""),
            (0x05FF0001, bytes([10, 12, 50, 14, 15, 50, 11, 50, 50])),
            (0x00AA0112, bytes([20, 20, 20, 20, 20, 21, 20, 20, 20, 20, 20, 20])),
            (0x1F000000, bytes([100, 120, 130, 110, 90, 200])),
            (0x02770201, bytes([10, 10, 10, 90, 90, 90, 10, 10, 10])),
        ),
        bytes([10, 12, 15, 20, 50, 90, 120]),
    )

    add(
        76,
        4,
        "grid_spiral_signed_checksum",
        "read",
        "nested-loops bounds state-machine signedness",
        """
        if (n < 2) return -1;
        size_t w = p[0];
        size_t h = p[1];
        if (w == 0 || h == 0 || w > 16 || h > 16) return -1;
        size_t total = w * h;
        if (total > n - 2) return -1;
        size_t top = 0, bot = h - 1;
        size_t lt = 0, rt = w - 1;
        size_t r = 0, c = 0;
        int32_t dir = 0;
        int32_t acc = 0;
        for (size_t step = 1; step <= total; step++) {
            int32_t v = (int32_t)p[2 + r * w + c];
            int32_t term = v * (int32_t)step;
            acc += (step & 1u) ? term : -term;
            if (step == total) break;
            if (dir == 0) {
                if (c < rt) c++;
                else { top++; dir = 1; r++; }
            } else if (dir == 1) {
                if (r < bot) r++;
                else { rt--; dir = 2; c--; }
            } else if (dir == 2) {
                if (c > lt) c--;
                else { bot--; dir = 3; r--; }
            } else {
                if (r > top) r--;
                else { lt++; dir = 0; c++; }
            }
        }
        return acc;
        """,
        read_cases(
            b"",
            b"\x03\x02\x01\x02",
            b"\x01\x01\x0a",
            b"\x03\x01\x01\x02\x03",
            b"\x01\x03\x04\x05\x06",
            b"\x03\x03\x01\x02\x03\x04\x05\x06\x07\x08\x09",
            b"\x04\x03" + bytes(range(1, 13)),
        ),
        bytes(range(1, 16)),
    )

    add(
        77,
        4,
        "grid_ccw_spiral_mutate",
        "write",
        "nested-loops bounds state-machine buffer-writes",
        """
        size_t w = (size_t)(x & 7u) + 2u;
        size_t h = n / w;
        if (h == 0) return -1;
        uint32_t mult = ((x >> 8) & 7u) + 1u;
        int32_t top = 0, bot = (int32_t)h - 1;
        int32_t lt = 0, rt = (int32_t)w - 1;
        uint32_t step = 1u;
        while (top <= bot && lt <= rt) {
            for (int32_t r = top; r <= bot; r++) {
                size_t idx = (size_t)r * w + (size_t)lt;
                p[idx] = (uint8_t)((p[idx] + step * mult) & 255u);
                step++;
            }
            lt++;
            for (int32_t c = lt; c <= rt; c++) {
                size_t idx = (size_t)bot * w + (size_t)c;
                p[idx] = (uint8_t)((p[idx] + step * mult) & 255u);
                step++;
            }
            bot--;
            if (lt <= rt) {
                for (int32_t r = bot; r >= top; r--) {
                    size_t idx = (size_t)r * w + (size_t)rt;
                    p[idx] = (uint8_t)((p[idx] + step * mult) & 255u);
                    step++;
                }
                rt--;
            }
            if (top <= bot) {
                for (int32_t c = rt; c >= lt; c--) {
                    size_t idx = (size_t)top * w + (size_t)c;
                    p[idx] = (uint8_t)((p[idx] + step * mult) & 255u);
                    step++;
                }
                top++;
            }
        }
        int32_t corners = (int32_t)p[0] + (int32_t)p[w - 1]
            + (int32_t)p[(h - 1) * w] + (int32_t)p[h * w - 1];
        return corners;
        """,
        write_cases(
            (0x0100, b"\x01"),
            (0x0101, bytes(range(9))),
            (0x0302, bytes([10] * 12)),
            (0x0000, bytes([1, 2, 3, 4])),
            (0x0501, bytes([250, 251, 252, 253, 254, 255, 0, 1, 2, 3, 4, 5])),
        ),
    )

    add(
        78,
        4,
        "grid_largest_masked_square",
        "read",
        "nested-loops recurrence tie-breaking packed-output",
        """
        if (n < 3) return -1;
        size_t w = p[0];
        if (w == 0 || w > 16) return -1;
        uint8_t mask = p[1] ? p[1] : 1u;
        size_t h = (n - 2) / w;
        if (h == 0) return -1;
        int32_t dp[64];
        int32_t best_side = 0;
        int32_t best_r = 0;
        int32_t best_c = 0;
        for (size_t r = 0; r < h; r++) {
            for (size_t c = 0; c < w; c++) {
                size_t idx = r * w + c;
                if ((p[2 + idx] & mask) == 0) {
                    dp[idx] = 0;
                    continue;
                }
                int32_t side = 1;
                if (r > 0 && c > 0) {
                    int32_t m = dp[idx - w];
                    if (dp[idx - 1] < m) m = dp[idx - 1];
                    if (dp[idx - w - 1] < m) m = dp[idx - w - 1];
                    side = m + 1;
                }
                dp[idx] = side;
                if (side > best_side) {
                    best_side = side;
                    best_r = (int32_t)r;
                    best_c = (int32_t)c;
                }
            }
        }
        if (best_side == 0) return 0;
        return (best_side << 12) | (best_r << 6) | best_c;
        """,
        read_cases(
            b"",
            b"\x03\x01\x01",
            b"\x04\x01\x01\x01\x01\x00\x01\x01\x01\x01\x01\x01\x01\x01\x00\x01\x01\x01",
            b"\x03\x02\x01\x01\x01\x01\x01\x01",
            b"\x03\x00\x03\x03\x00\x03\x03\x03\x00\x03\x03",
            b"\x02\x04\x04\x04\x04\x04\x04\x04",
        ),
        bytes([0, 1, 2, 3, 5, 7]),
    )

    add(
        79,
        4,
        "grid_prefix_best_kxk_window",
        "read",
        "nested-loops recurrence bounds packed-output",
        """
        if (n < 3) return -1;
        size_t w = p[0];
        size_t k = p[1];
        if (w < 2 || w > 12 || k == 0 || k > 4 || k > w) return -1;
        size_t h = (n - 2) / w;
        if (h < k) return -1;
        int32_t ps[64];
        for (size_t r = 0; r < h; r++) {
            int32_t row_sum = 0;
            for (size_t c = 0; c < w; c++) {
                row_sum += (int32_t)p[2 + r * w + c];
                int32_t above = r > 0 ? ps[(r - 1) * w + c] : 0;
                ps[r * w + c] = above + row_sum;
            }
        }
        int32_t best_sum = -1;
        int32_t best_r = 0;
        int32_t best_c = 0;
        for (size_t r = 0; r + k <= h; r++) {
            for (size_t c = 0; c + k <= w; c++) {
                size_t r2 = r + k - 1;
                size_t c2 = c + k - 1;
                int32_t s = ps[r2 * w + c2];
                if (r > 0) s -= ps[(r - 1) * w + c2];
                if (c > 0) s -= ps[r2 * w + (c - 1)];
                if (r > 0 && c > 0) s += ps[(r - 1) * w + (c - 1)];
                if (s > best_sum) {
                    best_sum = s;
                    best_r = (int32_t)r;
                    best_c = (int32_t)c;
                }
            }
        }
        return (best_sum << 12) | (best_r << 6) | best_c;
        """,
        read_cases(
            b"",
            b"\x03\x02\x01\x02\x03",
            b"\x04\x02\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\x0c",
            b"\x03\x03\x01\x01\x01\x01\x09\x01\x01\x01\x01",
            b"\x04\x01\x00\x05\x02\x09\x01\x09\x03\x04",
            b"\x05\x02" + bytes([1, 2, 9, 9, 1, 2, 3, 9, 9, 2, 1, 1, 1, 1, 1]),
        ),
        bytes([0, 1, 2, 3, 4, 5, 9, 12]),
    )

    add(
        80,
        4,
        "grid_morph_gradient_inplace",
        "write",
        "nested-loops bounds ordering buffer-writes",
        """
        size_t w = (size_t)(x & 7u) + 2u;
        size_t h = n / w;
        if (h == 0) return -1;
        size_t rx = (size_t)((x >> 4) & 1u) + 1u;
        size_t ry = (size_t)((x >> 5) & 1u) + 1u;
        int32_t grad[64];
        int32_t total = 0;
        for (size_t r = 0; r < h; r++) {
            size_t r0 = r > ry ? r - ry : 0;
            size_t r1 = r + ry < h ? r + ry : h - 1;
            for (size_t c = 0; c < w; c++) {
                size_t c0 = c > rx ? c - rx : 0;
                size_t c1 = c + rx < w ? c + rx : w - 1;
                uint8_t lo = 255;
                uint8_t hi = 0;
                for (size_t rr = r0; rr <= r1; rr++) {
                    for (size_t cc = c0; cc <= c1; cc++) {
                        uint8_t v = p[rr * w + cc];
                        if (v < lo) lo = v;
                        if (v > hi) hi = v;
                    }
                }
                int32_t g = (int32_t)hi - (int32_t)lo;
                grad[r * w + c] = g;
                total += g;
            }
        }
        for (size_t i = 0; i < h * w; i++) {
            p[i] = (uint8_t)grad[i];
        }
        return total;
        """,
        write_cases(
            (0, b"\x01"),
            (0x00, bytes([10, 10, 10, 50, 50, 50])),
            (0x11, bytes([0, 20, 40, 60, 80, 100, 120, 140, 160])),
            (0x32, bytes([5, 5, 5, 5, 5, 250, 5, 5, 5, 5, 5, 5])),
            (0x21, bytes([12, 80, 12, 80, 12, 80, 12, 80, 12])),
        ),
    )

    add(
        81,
        4,
        "grid_rook_ray_coverage",
        "write",
        "nested-loops state-machine bounds buffer-writes",
        """
        size_t w = (size_t)(x & 7u) + 2u;
        size_t h = n / w;
        if (h == 0) return -1;
        size_t total = h * w;
        int32_t hit[64];
        for (size_t i = 0; i < total; i++) hit[i] = 2;
        for (size_t r = 0; r < h; r++) {
            for (size_t c = 0; c < w; c++) {
                if ((p[r * w + c] & 3u) != 1u) continue;
                for (int32_t rr = (int32_t)r - 1; rr >= 0; rr--) {
                    size_t idx = (size_t)rr * w + c;
                    uint8_t kind = p[idx] & 3u;
                    if (kind == 1u || kind == 2u) break;
                    hit[idx] = 3;
                }
                for (size_t rr = r + 1; rr < h; rr++) {
                    size_t idx = rr * w + c;
                    uint8_t kind = p[idx] & 3u;
                    if (kind == 1u || kind == 2u) break;
                    hit[idx] = 3;
                }
                for (int32_t cc = (int32_t)c - 1; cc >= 0; cc--) {
                    size_t idx = r * w + (size_t)cc;
                    uint8_t kind = p[idx] & 3u;
                    if (kind == 1u || kind == 2u) break;
                    hit[idx] = 3;
                }
                for (size_t cc = c + 1; cc < w; cc++) {
                    size_t idx = r * w + cc;
                    uint8_t kind = p[idx] & 3u;
                    if (kind == 1u || kind == 2u) break;
                    hit[idx] = 3;
                }
            }
        }
        int32_t covered = 0;
        for (size_t i = 0; i < total; i++) {
            if (hit[i] == 3) {
                p[i] = 255;
                covered++;
            }
        }
        return covered;
        """,
        write_cases(
            (0, b"\x01"),
            (1, bytes([1, 0, 2, 0, 0, 0, 0, 0, 1])),
            (2, bytes([0, 0, 2, 0, 0, 1, 0, 0, 2, 0, 0, 0])),
            (1, bytes([2, 2, 2, 2, 1, 2, 2, 2, 2])),
            (0, bytes([0, 0, 0, 0, 0, 0])),
        ),
        bytes([0, 0, 0, 0, 1, 2, 3]),
    )

    # ---- Stage 5 (9 functions: r082 - r090) ----

    add(
        82,
        5,
        "grid_bfs_maze_shortest",
        "read",
        "nested-loops indirect-indexing early-exit error-contract",
        """
        if (n < 4) return -1;
        size_t w = p[0];
        if (w < 2 || w > 12) return -1;
        uint8_t thr = p[1];
        size_t h = (n - 2) / w;
        if (h < 2) return -1;
        size_t total = h * w;
        if (p[2] > thr || p[2 + total - 1] > thr) return -2;
        static const int8_t STEP_R[4] = {-1, 1, 0, 0};
        static const int8_t STEP_C[4] = {0, 0, -1, 1};
        int32_t dist[64];
        for (size_t i = 0; i < total; i++) dist[i] = 0x10000;
        uint8_t q[64];
        size_t head = 0, tail = 0;
        dist[0] = 0;
        q[tail++] = 0;
        while (head < tail) {
            size_t cur = q[head++];
            if (cur == total - 1) return dist[cur];
            int32_t nd = dist[cur] + 1;
            int32_t r = (int32_t)(cur / w);
            int32_t c = (int32_t)(cur % w);
            for (int32_t d = 0; d < 4; d++) {
                int32_t nr = r + (int32_t)STEP_R[d];
                int32_t nc = c + (int32_t)STEP_C[d];
                if (nr < 0 || nr >= (int32_t)h || nc < 0 || nc >= (int32_t)w) continue;
                size_t nxt = (size_t)nr * w + (size_t)nc;
                if (p[2 + nxt] <= thr && dist[nxt] == 0x10000) {
                    dist[nxt] = nd;
                    q[tail++] = (uint8_t)nxt;
                }
            }
        }
        return -3;
        """,
        read_cases(
            b"",
            b"\x03\x05\x01\x01\x01",
            b"\x03\x02\x05\x00\x00\x00\x00\x00",
            b"\x04\x03\x01\x01\x09\x01\x09\x01\x09\x01\x01\x01\x01\x01",
            b"\x03\x03\x01\x09\x01\x09\x09\x01\x01\x01\x01",
            b"\x04\x05\x01\x01\x01\x09\x09\x09\x01\x09\x01\x01\x01\x09\x01\x09\x01\x01",
        ),
        bytes([0, 1, 2, 3, 4, 8, 9]),
    )

    add(
        83,
        5,
        "grid_dijkstra_min_effort",
        "read",
        "nested-loops indirect-indexing ordering early-exit",
        """
        if (n < 5) return -1;
        size_t w = p[0];
        if (w < 2 || w > 10) return -1;
        size_t h = (n - 1) / w;
        if (h < 2) return -1;
        size_t total = h * w;
        int32_t effort[64];
        int32_t settled[64];
        for (size_t i = 0; i < total; i++) {
            effort[i] = 1000;
            settled[i] = 2;
        }
        effort[0] = 0;
        for (size_t iter = 0; iter < total; iter++) {
            size_t u = total;
            int32_t best = 1000;
            for (size_t i = 0; i < total; i++) {
                if (settled[i] == 2 && effort[i] < best) {
                    best = effort[i];
                    u = i;
                }
            }
            if (u == total) break;
            settled[u] = 3;
            if (u == total - 1) return effort[u];
            size_t r = u / w;
            size_t c = u % w;
            int32_t hu = (int32_t)p[1 + u];
            size_t nbrs[4];
            size_t nc = 0;
            if (r > 0) nbrs[nc++] = u - w;
            if (r + 1 < h) nbrs[nc++] = u + w;
            if (c > 0) nbrs[nc++] = u - 1;
            if (c + 1 < w) nbrs[nc++] = u + 1;
            for (size_t k = 0; k < nc; k++) {
                size_t v = nbrs[k];
                if (settled[v] == 3) continue;
                int32_t step = (int32_t)p[1 + v] - hu;
                if (step < 0) step = -step;
                int32_t cand = effort[u] > step ? effort[u] : step;
                if (cand < effort[v]) effort[v] = cand;
            }
        }
        return effort[total - 1];
        """,
        read_cases(
            b"",
            b"\x03\x01\x02\x03",
            b"\x03\x01\x02\x02\x03\x08\x02\x05\x03\x05",
            b"\x03\x01\x02\x03\x03\x08\x04\x05\x03\x05",
            b"\x04\x0a\x0a\x0a\x50\x50\x50\x0c\x50\x0e\x0d\x0c\x0f",
            b"\x02\x00\xff\x01\xfe\x02\x03",
        ),
        bytes([1, 2, 3, 5, 8, 12, 20, 40]),
    )

    add(
        84,
        5,
        "grid_max_binary_rectangle",
        "read",
        "nested-loops loop-state indirect-indexing ordering",
        """
        if (n < 3) return -1;
        size_t w = p[0];
        if (w == 0 || w > 16) return -1;
        uint8_t thr = p[1];
        size_t h = (n - 2) / w;
        if (h == 0) return -1;
        int32_t ht[17];
        int32_t stk[18];
        int32_t best = 0;
        for (size_t r = 0; r < h; r++) {
            for (size_t c = 0; c < w; c++) {
                int32_t on = (p[2 + r * w + c] >= thr) ? 1 : 0;
                ht[c] = (r == 0) ? on : (on ? ht[c] + 1 : 0);
            }
            ht[w] = 0;
            size_t top = 0;
            for (size_t c = 0; c <= w; c++) {
                while (top > 0 && ht[stk[top - 1]] > ht[c]) {
                    int32_t height = ht[stk[--top]];
                    int32_t width = top == 0 ? (int32_t)c : (int32_t)c - stk[top - 1] - 1;
                    int32_t area = height * width;
                    if (area > best) best = area;
                }
                stk[top++] = (int32_t)c;
            }
        }
        return best;
        """,
        read_cases(
            b"",
            b"\x04\x05\x01",
            b"\x05\x05\x05\x00\x05\x00\x00\x05\x00\x05\x05\x05\x05\x05\x05\x05\x05\x05\x00\x00\x05\x00",
            b"\x03\x0a\x01\x02\x03\x04\x05\x06",
            b"\x04\x01\x02\x02\x02\x02\x02\x02\x02\x02\x02\x02\x02\x02",
            b"\x04\x03\x00\x05\x05\x00\x05\x05\x05\x05\x00\x05\x05\x00",
        ),
        bytes([0, 1, 2, 3, 5, 8]),
    )

    add(
        85,
        5,
        "grid_sandpile_topple_inplace",
        "write",
        "nested-loops loop-state early-exit buffer-writes",
        """
        size_t w = (size_t)(x & 7u) + 2u;
        size_t h = n / w;
        if (h == 0) return -1;
        size_t total = h * w;
        uint32_t max_rounds = ((x >> 4) & 15u) + 1u;
        int32_t g[2][64];
        for (size_t i = 0; i < total; i++) g[0][i] = (int32_t)(p[i] & 7u);
        uint32_t active = 0;
        int32_t topples = 0;
        for (uint32_t rnd = 0; rnd < max_rounds; rnd++) {
            uint32_t dst = active ^ 1u;
            int32_t round_events = 0;
            for (size_t r = 0; r < h; r++) {
                for (size_t c = 0; c < w; c++) {
                    size_t idx = r * w + c;
                    int32_t val = g[active][idx];
                    if (val >= 4) {
                        val -= 4;
                        round_events++;
                    }
                    if (r > 0 && g[active][idx - w] >= 4) val++;
                    if (r + 1 < h && g[active][idx + w] >= 4) val++;
                    if (c > 0 && g[active][idx - 1] >= 4) val++;
                    if (c + 1 < w && g[active][idx + 1] >= 4) val++;
                    g[dst][idx] = val;
                }
            }
            active = dst;
            topples += round_events;
            if (round_events == 0) break;
        }
        for (size_t i = 0; i < total; i++) {
            int32_t v = g[active][i];
            p[i] = (uint8_t)(v > 255 ? 255 : v);
        }
        return topples;
        """,
        write_cases(
            (0x30, b"\x05"),
            (0x51, bytes([3, 3, 3, 3, 7, 3, 3, 3, 3])),
            (0xF0, bytes([7, 7, 7, 7])),
            (0x22, bytes([1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3])),
            (0xA1, bytes([6, 4, 6, 4, 7, 4, 6, 4, 6])),
        ),
        bytes([0, 1, 2, 3, 4, 5, 6, 7]),
    )

    add(
        86,
        5,
        "grid_label_8conn_inplace",
        "write",
        "nested-loops indirect-indexing loop-state buffer-writes",
        """
        size_t w = (size_t)(x & 7u) + 2u;
        size_t h = n / w;
        if (h == 0) return -1;
        uint8_t thr = (uint8_t)((x >> 8) & 255u);
        size_t total = h * w;
        int32_t lbl[64];
        for (size_t i = 0; i < total; i++) lbl[i] = -2;
        uint8_t stk[64];
        int32_t comp_id = 0;
        for (size_t i = 0; i < total; i++) {
            if (lbl[i] != -2) continue;
            if (p[i] < thr) {
                lbl[i] = 0;
                continue;
            }
            comp_id++;
            size_t top = 0;
            lbl[i] = comp_id;
            stk[top++] = (uint8_t)i;
            while (top > 0) {
                size_t cur = stk[--top];
                int32_t r = (int32_t)(cur / w);
                int32_t c = (int32_t)(cur % w);
                for (int32_t dr = -1; dr <= 1; dr++) {
                    int32_t nr = r + dr;
                    if (nr < 0 || nr >= (int32_t)h) continue;
                    for (int32_t dc = -1; dc <= 1; dc++) {
                        if (dr == 0 && dc == 0) continue;
                        int32_t nc = c + dc;
                        if (nc < 0 || nc >= (int32_t)w) continue;
                        size_t nxt = (size_t)nr * w + (size_t)nc;
                        if (lbl[nxt] == -2 && p[nxt] >= thr) {
                            lbl[nxt] = comp_id;
                            stk[top++] = (uint8_t)nxt;
                        }
                    }
                }
            }
        }
        for (size_t i = 0; i < total; i++) {
            p[i] = (uint8_t)lbl[i];
        }
        return comp_id;
        """,
        write_cases(
            (0x0501, b"\x09"),
            (0x0501, bytes([9, 0, 9, 0, 9, 0, 9, 0, 9])),
            (0x0502, bytes([9, 0, 0, 9, 0, 0, 0, 0, 9, 0, 9, 0])),
            (0x2001, bytes([1, 2, 3, 4, 5, 6, 7, 8, 9])),
            (0x0102, bytes([2, 0, 2, 0, 0, 2, 0, 2, 2, 0, 0, 2])),
        ),
        bytes([0, 0, 1, 2, 5, 9, 20]),
    )

    add(
        87,
        5,
        "grid_match3_gravity_step",
        "write",
        "nested-loops state-machine bounds buffer-writes",
        """
        size_t w = (size_t)(x & 7u) + 2u;
        size_t h = n / w;
        if (h < 2) return -1;
        size_t total = h * w;
        int32_t kill[64];
        for (size_t i = 0; i < total; i++) kill[i] = 2;
        for (size_t r = 0; r < h; r++) {
            size_t c = 0;
            while (c < w) {
                uint8_t v = p[r * w + c];
                size_t end = c + 1;
                while (end < w && p[r * w + end] == v) end++;
                if (v != 0 && end - c >= 3) {
                    for (size_t k = c; k < end; k++) kill[r * w + k] = 3;
                }
                c = end;
            }
        }
        for (size_t c = 0; c < w; c++) {
            size_t r = 0;
            while (r < h) {
                uint8_t v = p[r * w + c];
                size_t end = r + 1;
                while (end < h && p[end * w + c] == v) end++;
                if (v != 0 && end - r >= 3) {
                    for (size_t k = r; k < end; k++) kill[k * w + c] = 3;
                }
                r = end;
            }
        }
        int32_t cleared = 0;
        for (size_t i = 0; i < total; i++) {
            if (kill[i] == 3) {
                p[i] = 0;
                cleared++;
            }
        }
        for (size_t c = 0; c < w; c++) {
            int32_t wr = (int32_t)h - 1;
            for (int32_t r = (int32_t)h - 1; r >= 0; r--) {
                uint8_t v = p[(size_t)r * w + c];
                if (v != 0) {
                    p[(size_t)wr * w + c] = v;
                    wr--;
                }
            }
            while (wr >= 0) {
                p[(size_t)wr * w + c] = 0;
                wr--;
            }
        }
        return cleared;
        """,
        write_cases(
            (1, b"\x01\x01\x01"),
            (1, bytes([1, 2, 3, 4, 4, 4, 5, 6, 7])),
            (2, bytes([1, 2, 3, 4, 1, 5, 5, 5, 1, 6, 7, 8, 9, 0, 2, 3])),
            (1, bytes([0, 0, 0, 1, 2, 3, 4, 5, 6])),
            (2, bytes([2, 2, 2, 2, 2, 3, 4, 2, 2, 5, 6, 2])),
        ),
        bytes([0, 1, 2, 3, 4]),
    )

    add(
        88,
        5,
        "grid_chamfer_obstacle_dist",
        "write",
        "nested-loops recurrence bounds buffer-writes",
        """
        size_t w = (size_t)(x & 7u) + 2u;
        size_t h = n / w;
        if (h == 0) return -1;
        size_t total = h * w;
        uint8_t src_tag = (uint8_t)((x >> 8) & 15u);
        uint8_t wall_tag = (uint8_t)((src_tag + 1u) & 15u);
        int32_t dist[64];
        int32_t seeds = 0;
        for (size_t i = 0; i < total; i++) {
            uint8_t tag = p[i] & 15u;
            if (tag == src_tag) {
                dist[i] = 0;
                seeds++;
            } else if (tag == wall_tag) {
                dist[i] = 255;
            } else {
                dist[i] = 254;
            }
        }
        static const int8_t OFF_R[4] = {1, 0, 1, 1};
        static const int8_t OFF_C[4] = {0, 1, 1, -1};
        static const int8_t WEIGHT[4] = {3, 3, 4, 4};
        if (seeds > 0) {
            for (int32_t sweep = 0; sweep < 16; sweep++) {
                int32_t rev = sweep & 1;
                int32_t sd = rev ? 1 : -1;
                int32_t changed = 0;
                for (size_t k = 0; k < total; k++) {
                    size_t idx = rev ? (total - 1u - k) : k;
                    int32_t best = dist[idx];
                    if (best == 255 || best == 0) continue;
                    int32_t r = (int32_t)(idx / w);
                    int32_t c = (int32_t)(idx % w);
                    for (int32_t d = 0; d < 4; d++) {
                        int32_t nr = r + sd * (int32_t)OFF_R[d];
                        int32_t nc = c + sd * (int32_t)OFF_C[d];
                        if (nr < 0 || nr >= (int32_t)h || nc < 0 || nc >= (int32_t)w) continue;
                        int32_t cand = dist[(size_t)nr * w + (size_t)nc] + (int32_t)WEIGHT[d];
                        if (cand < best) best = cand;
                    }
                    if (best < dist[idx]) {
                        dist[idx] = best;
                        changed = 1;
                    }
                }
                if (!changed && rev) break;
            }
        }
        int32_t max_d = 0;
        for (size_t i = 0; i < total; i++) {
            if (dist[i] < 254 && dist[i] > max_d) max_d = dist[i];
            p[i] = (uint8_t)dist[i];
        }
        return seeds == 0 ? -2 : max_d;
        """,
        write_cases(
            (0x0101, b"\x01"),
            (0x0102, bytes([1, 0, 2, 0, 0, 0, 2, 0, 0, 0, 0, 1])),
            (0x0301, bytes([0, 0, 0, 0, 0, 0, 0, 0, 0])),
            (0x0002, bytes([0, 1, 5, 5, 1, 1, 5, 5, 5, 5, 5, 0])),
            (0x0201, bytes([2, 4, 4, 3, 3, 4, 4, 4, 4])),
        ),
        bytes([0, 1, 2, 3, 4, 5, 6]),
    )

    add(
        89,
        5,
        "grid_knight_wave_reach",
        "read",
        "nested-loops bit-fields error-contract packed-output",
        """
        if (n < 5) return -1;
        size_t w = p[0];
        size_t h = p[1];
        int32_t max_k = (int32_t)p[2];
        size_t start = p[3];
        if (w < 3 || w > 8 || h < 3 || h > 8 || max_k == 0 || max_k > 8) return -1;
        size_t total = w * h;
        if (total > n - 4 || start >= total) return -1;
        if (p[4 + start] != 0) return -2;
        uint64_t blocked = 0;
        for (size_t i = 0; i < total; i++) {
            if (p[4 + i] != 0) blocked |= 1ULL << i;
        }
        static const int8_t JUMPS[16] = {
            -2, -1, -2, 1, -1, -2, -1, 2, 1, -2, 1, 2, 2, -1, 2, 1
        };
        uint64_t frontier = 1ULL << start;
        uint64_t seen = frontier;
        int32_t furthest = 0;
        for (int32_t step = 1; step <= max_k; step++) {
            uint64_t nxt = 0;
            for (size_t u = 0; u < total; u++) {
                if (((frontier >> u) & 1ULL) == 0) continue;
                int32_t r = (int32_t)(u / w);
                int32_t c = (int32_t)(u % w);
                for (int32_t k = 0; k < 8; k++) {
                    int32_t nr = r + (int32_t)JUMPS[k * 2];
                    int32_t nc = c + (int32_t)JUMPS[k * 2 + 1];
                    if (nr < 0 || nr >= (int32_t)h || nc < 0 || nc >= (int32_t)w) continue;
                    size_t v = (size_t)nr * w + (size_t)nc;
                    uint64_t bit = 1ULL << v;
                    if ((blocked & bit) == 0 && (seen & bit) == 0) nxt |= bit;
                }
            }
            if (nxt == 0) break;
            seen |= nxt;
            frontier = nxt;
            furthest = step;
        }
        int32_t count = 0;
        for (uint64_t m = seen; m != 0; m &= m - 1ULL) count++;
        return (count << 8) | furthest;
        """,
        read_cases(
            b"",
            b"\x03\x03\x02\x00\x00\x00",
            b"\x03\x03\x02\x00\x01" + bytes(8),
            b"\x03\x03\x04\x04" + bytes(9),
            b"\x04\x04\x02\x00" + bytes(16),
            b"\x05\x04\x03\x00" + bytes([0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0]),
        ),
        bytes([0, 0, 0, 0, 0, 1, 2, 3, 4]),
    )

    add(
        90,
        5,
        "grid_bitboard_bridge_islands",
        "scalar",
        "bit-fields loop-state recurrence packed-output",
        """
        uint32_t bridge = 0;
        for (uint32_t bit = 0; bit < 32u; bit++) {
            if (((y >> bit) & 1u) == 0 || ((x >> bit) & 1u) != 0) continue;
            uint32_t r = bit >> 3;
            uint32_t c = bit & 7u;
            uint32_t nb = 0;
            if (r > 0) nb += (x >> (bit - 8u)) & 1u;
            if (r < 3) nb += (x >> (bit + 8u)) & 1u;
            if (c > 0) nb += (x >> (bit - 1u)) & 1u;
            if (c < 7) nb += (x >> (bit + 1u)) & 1u;
            if (nb >= 2u) bridge |= 1u << bit;
        }
        uint32_t rem = x | bridge;
        int32_t islands = 0;
        int32_t max_pop = 0;
        while (rem != 0) {
            uint32_t comp = rem & (0u - rem);
            while (1) {
                uint32_t grow = comp;
                grow |= ((comp & 0x7f7f7f7fu) << 1);
                grow |= ((comp & 0xfefefefeu) >> 1);
                grow |= (comp << 8);
                grow |= (comp >> 8);
                grow &= rem;
                if (grow == comp) break;
                comp = grow;
            }
            rem &= ~comp;
            islands++;
            int32_t pop = 0;
            uint32_t tmp = comp;
            while (tmp) {
                tmp &= tmp - 1u;
                pop++;
            }
            if (pop > max_pop) max_pop = pop;
        }
        return (islands << 8) | max_pop;
        """,
        scalar_cases(
            (0x00000000, 0xFFFFFFFF),
            (0x00000005, 0x00000002),
            (0x00000005, 0x00000000),
            (0x80010180, 0x01808001),
            (0x55AA55AA, 0xAA55AA55),
            (0x00FF00FF, 0x0000FF00),
            (0x0303C0C0, 0x00000000),
        ),
    )

    return rows
