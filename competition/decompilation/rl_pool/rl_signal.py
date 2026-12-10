"""Fresh Stage 3-5 1D DSP and integer signal-processing training functions for RL decompilation."""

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
                "signal",
                kind,
                body,
                cases,
                alphabet=alphabet,
                stage=stage,
                skills=tuple(skills.split()),
            )
        )

    # ---- Stage 3 (6 functions: r091 - r096) ----

    add(
        91,
        3,
        "sig_slew_rate_limiter",
        "write",
        "recurrence saturation buffer-writes bounds",
        """
        if (n == 0) return 0;
        int32_t max_rise = (int32_t)(x & 15u) + 1;
        int32_t max_fall = (int32_t)((x >> 4) & 15u) + 1;
        int32_t cur = (int32_t)p[0];
        int32_t clamped = 0;
        for (size_t i = 1; i < n; i++) {
            int32_t target = (int32_t)p[i];
            if (target > cur + max_rise) {
                cur += max_rise;
                clamped++;
            } else if (target < cur - max_fall) {
                cur -= max_fall;
                clamped++;
            } else {
                cur = target;
            }
            p[i] = (uint8_t)cur;
        }
        return clamped;
        """,
        write_cases(
            (0x23, b""),
            (0x23, b"\x50"),
            (0x13, bytes([10, 50, 50, 50, 5, 5, 5])),
            (0x00, bytes([100, 101, 102, 101, 100])),
            (0x42, bytes([0, 255, 0, 255, 128, 128])),
            (0xFF, bytes([10, 20, 30, 25, 15, 5])),
        ),
        bytes([0, 20, 60, 120, 180, 240]),
    )

    add(
        92,
        3,
        "sig_schmitt_trigger_edges",
        "read",
        "state-machine bounds loop-state packed-output",
        """
        if (n < 3) return -1;
        uint8_t lo = p[0];
        uint8_t hi = p[1];
        if (lo >= hi) return -1;
        int32_t state = p[2] >= hi ? 1 : 0;
        int32_t edges = 0;
        int32_t run = state;
        int32_t best_run = state;
        for (size_t i = 3; i < n; i++) {
            uint8_t v = p[i];
            if (state == 0) {
                if (v >= hi) {
                    state = 1;
                    edges++;
                    run = 1;
                }
            } else {
                if (v <= lo) {
                    state = 0;
                    edges++;
                    run = 0;
                } else {
                    run++;
                }
            }
            if (run > best_run) best_run = run;
        }
        return (edges << 8) | best_run;
        """,
        read_cases(
            b"",
            b"\x10\x20",
            b"\x30\x20\x25\x25",
            b"\x20\x60\x10\x40\x60\x50\x30\x20\x25\x70\x70\x70\x10",
            b"\x10\x50\x60\x60\x60\x60",
            b"\x10\x50\x05\x06\x07\x08",
        ),
        bytes([5, 15, 30, 50, 75, 100, 150]),
    )

    add(
        93,
        3,
        "sig_triangular_fir_smooth",
        "write",
        "nested-loops rounding bounds buffer-writes",
        """
        if (n == 0) return 0;
        int32_t rad = (int32_t)(x & 3u) + 1;
        int32_t smoothed[64];
        for (size_t i = 0; i < n; i++) {
            int32_t num = 0;
            int32_t den = 0;
            for (int32_t d = -rad; d <= rad; d++) {
                int32_t idx = (int32_t)i + d;
                if (idx < 0) idx = 0;
                else if (idx >= (int32_t)n) idx = (int32_t)n - 1;
                int32_t ad = d < 0 ? -d : d;
                int32_t wt = rad + 1 - ad;
                num += wt * (int32_t)p[idx];
                den += wt;
            }
            smoothed[i] = (num + den / 2) / den;
        }
        int32_t total_delta = 0;
        for (size_t i = 0; i < n; i++) {
            int32_t diff = smoothed[i] - (int32_t)p[i];
            if (diff < 0) diff = -diff;
            total_delta += diff;
            p[i] = (uint8_t)smoothed[i];
        }
        return total_delta;
        """,
        write_cases(
            (0, b""),
            (0, b"\x40"),
            (0, bytes([0, 0, 240, 0, 0])),
            (2, bytes([10, 200, 10, 200, 10, 200, 10])),
            (3, bytes([50, 50, 50, 50, 50, 50])),
            (1, bytes([0, 40, 80, 120, 160, 200, 240])),
        ),
    )

    add(
        94,
        3,
        "sig_deadband_zero_crossings",
        "read",
        "signedness state-machine bounds packed-output",
        """
        if (n < 3) return -1;
        int32_t dc = (int32_t)p[0];
        int32_t db = (int32_t)(p[1] & 31u);
        int32_t last_sign = 0;
        int32_t flips = 0;
        int32_t active = 0;
        for (size_t i = 2; i < n; i++) {
            int32_t s = (int32_t)p[i] - dc;
            int32_t sign = 0;
            if (s > db) sign = 1;
            else if (s < -db) sign = -1;
            if (sign != 0) {
                active++;
                if (last_sign != 0 && sign != last_sign) flips++;
                last_sign = sign;
            }
        }
        return (flips << 8) | active;
        """,
        read_cases(
            b"",
            b"\x80\x05",
            bytes([128, 5, 128, 130, 126, 128]),
            bytes([100, 10, 120, 105, 80, 95, 130, 70, 140]),
            bytes([50, 0, 51, 49, 51, 49, 50, 51]),
            bytes([200, 15, 250, 240, 230, 220]),
        ),
        bytes([60, 90, 115, 128, 140, 170, 200]),
    )

    add(
        95,
        3,
        "sig_median_3tap_multipass",
        "write",
        "ordering loop-state bounds buffer-writes",
        """
        if (n < 3) return 0;
        uint32_t passes = (x & 3u) + 1u;
        int32_t orig[64];
        int32_t buf[64];
        for (size_t i = 0; i < n; i++) orig[i] = (int32_t)p[i];
        for (uint32_t pass = 0; pass < passes; pass++) {
            for (size_t i = 0; i < n; i++) {
                int32_t a = (int32_t)p[i > 0 ? i - 1 : 0];
                int32_t b = (int32_t)p[i];
                int32_t c = (int32_t)p[i + 1 < n ? i + 1 : n - 1];
                if (a > b) { int32_t t = a; a = b; b = t; }
                if (b > c) { int32_t t = b; b = c; c = t; }
                if (a > b) { int32_t t = a; a = b; b = t; }
                buf[i] = b;
            }
            for (size_t i = 0; i < n; i++) {
                p[i] = (uint8_t)buf[i];
            }
        }
        int32_t changed = 0;
        for (size_t i = 0; i < n; i++) {
            if ((int32_t)p[i] != orig[i]) changed++;
        }
        return changed;
        """,
        write_cases(
            (0, b""),
            (0, b"\x01\x02"),
            (0, bytes([10, 250, 10, 10, 240, 10])),
            (2, bytes([10, 200, 190, 15, 20, 210, 25])),
            (3, bytes([5, 10, 15, 20, 25, 30])),
            (1, bytes([255, 0, 255, 0, 255, 0, 255])),
        ),
    )

    add(
        96,
        3,
        "sig_deadband_quantizer",
        "write",
        "signedness rounding saturation buffer-writes",
        """
        if (n == 0) return 0;
        int32_t center = (int32_t)(x & 255u);
        int32_t dead = (int32_t)((x >> 8) & 15u);
        int32_t step = (int32_t)(((x >> 12) & 15u) + 1u);
        int32_t zeroed = 0;
        int32_t err_sum = 0;
        for (size_t i = 0; i < n; i++) {
            int32_t orig = (int32_t)p[i];
            int32_t d = orig - center;
            int32_t ad = d < 0 ? -d : d;
            int32_t q = center;
            if (ad <= dead) {
                zeroed++;
            } else {
                int32_t excess = ad - dead;
                int32_t qmag = ((excess + step / 2) / step) * step + dead;
                q = d > 0 ? center + qmag : center - qmag;
                if (q < 0) q = 0;
                else if (q > 255) q = 255;
            }
            int32_t err = q - orig;
            if (err < 0) err = -err;
            err_sum += err;
            p[i] = (uint8_t)q;
        }
        return (zeroed << 16) | (err_sum & 0xffff);
        """,
        write_cases(
            (0x3580, b""),
            (0x9580, bytes([120, 125, 128, 131, 145, 160, 90, 10])),
            (0x7000, bytes([0, 5, 12, 240, 255])),
            (0x43FF, bytes([255, 250, 240, 200, 100, 0])),
            (0x0080, bytes([128, 129, 127, 255, 0])),
        ),
    )

    # ---- Stage 4 (7 functions: r097 - r103) ----

    add(
        97,
        4,
        "sig_attack_release_envelope",
        "write",
        "recurrence rounding bit-fields buffer-writes",
        """
        if (n == 0) return 0;
        uint32_t atk = (x & 3u) + 1u;
        uint32_t rel = ((x >> 2) & 3u) + 1u;
        int32_t floor_v = (int32_t)((x >> 8) & 127u);
        int32_t first = (int32_t)p[0];
        if (first < floor_v) first = floor_v;
        int32_t env = first << 8;
        int32_t peak = 0;
        for (size_t i = 0; i < n; i++) {
            int32_t raw = (int32_t)p[i];
            if (raw < floor_v) raw = floor_v;
            int32_t target = raw << 8;
            if (target > env) {
                int32_t step = (target - env) >> atk;
                if (step == 0) step = 1;
                env += step;
            } else if (target < env) {
                int32_t step = (env - target) >> rel;
                if (step == 0) step = 1;
                env -= step;
            }
            int32_t out = (env + 128) >> 8;
            if (out < 0) out = 0;
            else if (out > 255) out = 255;
            p[i] = (uint8_t)out;
            if (out > peak) peak = out;
        }
        return peak;
        """,
        write_cases(
            (0x1005, b""),
            (0x1004, bytes([10, 200, 200, 200, 5, 5, 5, 5])),
            (0x000D, bytes([0, 255, 0, 255, 0, 255])),
            (0x3000, bytes([10, 20, 30, 40, 20, 10])),
            (0x0502, bytes([240, 100, 50, 20, 10, 5, 2, 1])),
        ),
    )

    add(
        98,
        4,
        "sig_autocorr_peak_lag",
        "read",
        "nested-loops signedness tie-breaking error-contract",
        """
        if (n < 4) return -1;
        size_t min_lag = p[0];
        size_t max_lag = p[1];
        size_t m = n - 2;
        if (min_lag == 0 || max_lag < min_lag || max_lag >= m) return -1;
        int32_t sum = 0;
        for (size_t i = 0; i < m; i++) sum += (int32_t)p[2 + i];
        int32_t mean = (sum + (int32_t)(m / 2)) / (int32_t)m;
        int32_t best_num = 0;
        int32_t best_den = 1;
        size_t best_lag = min_lag;
        int32_t have_best = 0;
        for (size_t lag = min_lag; lag <= max_lag; lag++) {
            size_t cnt = m - lag;
            int32_t num = 0;
            for (size_t i = 0; i < cnt; i++) {
                int32_t a = (int32_t)p[2 + i] - mean;
                int32_t b = (int32_t)p[2 + i + lag] - mean;
                num += a * b;
            }
            if (!have_best || num * best_den > best_num * (int32_t)cnt) {
                best_num = num;
                best_den = (int32_t)cnt;
                best_lag = lag;
                have_best = 1;
            }
        }
        return (int32_t)best_lag;
        """,
        read_cases(
            b"",
            b"\x01\x03\x05\x06",
            b"\x00\x02\x01\x02\x03\x04",
            bytes([2, 6, 10, 90, 20, 10, 90, 20, 10, 90, 20, 10, 90, 20]),
            bytes([1, 5, 10, 20, 80, 20, 10, 20, 80, 20, 10, 20, 80, 20]),
            bytes([1, 4, 50, 50, 50, 50, 50, 50]),
            bytes([2, 8, 5, 15, 25, 35, 45, 5, 15, 25, 35, 45, 5, 15]),
        ),
        bytes([1, 2, 3, 4, 5, 10, 40, 80]),
    )

    add(
        99,
        4,
        "sig_peak_prominence_max",
        "read",
        "nested-loops ordering tie-breaking packed-output",
        """
        if (n < 3) return -1;
        int32_t found = 0;
        int32_t best_prom = -1;
        int32_t best_val = -1;
        int32_t best_idx = 0;
        for (size_t i = 1; i + 1 < n; i++) {
            int32_t v = (int32_t)p[i];
            if (v <= (int32_t)p[i - 1] || v <= (int32_t)p[i + 1]) continue;
            int32_t lmin = v;
            for (int32_t j = (int32_t)i - 1; j >= 0; j--) {
                int32_t s = (int32_t)p[j];
                if (s > v) break;
                if (s < lmin) lmin = s;
            }
            int32_t rmin = v;
            for (size_t j = i + 1; j < n; j++) {
                int32_t s = (int32_t)p[j];
                if (s > v) break;
                if (s < rmin) rmin = s;
            }
            int32_t col = lmin > rmin ? lmin : rmin;
            int32_t prom = v - col;
            if (!found || prom > best_prom || (prom == best_prom && v > best_val)) {
                found = 1;
                best_prom = prom;
                best_val = v;
                best_idx = (int32_t)i;
            }
        }
        return found ? ((best_prom << 8) | best_idx) : -2;
        """,
        read_cases(
            b"",
            b"\x01\x02",
            bytes([10, 20, 30, 40, 50]),
            bytes([10, 80, 60, 90, 20, 100, 15]),
            bytes([50, 90, 40, 90, 50]),
            bytes([0, 120, 110, 150, 10, 140, 130, 145, 0]),
            bytes([10, 30, 20, 40, 35, 38, 30, 5]),
        ),
        bytes([10, 20, 40, 70, 100, 140, 200]),
    )

    add(
        100,
        4,
        "sig_delta_sigma_modulate",
        "write",
        "recurrence rounding saturation buffer-writes",
        """
        if (n == 0) return 0;
        int32_t levels = (int32_t)(x & 7u) + 2;
        uint32_t leak = (x >> 4) & 3u;
        int32_t err = 0;
        int32_t idx_sum = 0;
        for (size_t i = 0; i < n; i++) {
            int32_t u = (int32_t)p[i] + err;
            if (u < 0) u = 0;
            else if (u > 255) u = 255;
            int32_t best_k = 0;
            int32_t best_q = 0;
            int32_t best_dist = 1000;
            for (int32_t k = 0; k < levels; k++) {
                int32_t qv = (k * 255) / (levels - 1);
                int32_t d = u - qv;
                if (d < 0) d = -d;
                if (d < best_dist) {
                    best_dist = d;
                    best_k = k;
                    best_q = qv;
                }
            }
            p[i] = (uint8_t)best_q;
            err = u - best_q;
            if (leak > 0u) {
                uint32_t sh = leak + 1u;
                if (err >= 0) err -= err >> sh;
                else err += (-err) >> sh;
            }
            if (err < -255) err = -255;
            else if (err > 255) err = 255;
            idx_sum += best_k;
        }
        return idx_sum;
        """,
        write_cases(
            (0x00, b""),
            (0x00, bytes([128] * 10)),
            (0x12, bytes([20, 60, 100, 140, 180, 220, 250])),
            (0x35, bytes([0, 127, 255, 127, 0, 127, 255])),
            (0x21, bytes([40, 42, 44, 46, 48, 50, 52, 54])),
        ),
    )

    add(
        101,
        4,
        "sig_sliding_rms_window",
        "read",
        "loop-state recurrence tie-breaking packed-output",
        """
        if (n < 4) return -1;
        size_t w = p[0];
        int32_t bias = (int32_t)p[1];
        size_t m = n - 2;
        if (w < 2 || w > 16 || w > m) return -1;
        uint32_t energy = 0;
        for (size_t i = 0; i < w; i++) {
            int32_t d = (int32_t)p[2 + i] - bias;
            energy += (uint32_t)(d * d);
        }
        uint32_t best_e = energy;
        size_t best_idx = 0;
        for (size_t i = 1; i + w <= m; i++) {
            int32_t out_d = (int32_t)p[2 + i - 1] - bias;
            int32_t in_d = (int32_t)p[2 + i + w - 1] - bias;
            energy -= (uint32_t)(out_d * out_d);
            energy += (uint32_t)(in_d * in_d);
            if (energy > best_e) {
                best_e = energy;
                best_idx = i;
            }
        }
        uint32_t mean_sq = best_e / (uint32_t)w;
        return (int32_t)((mean_sq << 6) | (uint32_t)best_idx);
        """,
        read_cases(
            b"",
            b"\x03\x80\x80\x80",
            b"\x01\x80\x00\xff\x00",
            bytes([3, 128, 128, 128, 128, 255, 0, 255, 128, 128]),
            bytes([4, 100, 110, 90, 110, 90, 100, 100, 100, 100]),
            bytes([2, 0, 10, 20, 200, 210, 5, 5]),
        ),
        bytes([0, 40, 100, 128, 160, 210, 255]),
    )

    add(
        102,
        4,
        "sig_median_5tap_border_mode",
        "write",
        "nested-loops ordering bounds buffer-writes",
        """
        if (n < 2) return 0;
        uint32_t mirror = x & 1u;
        int32_t out[64];
        for (size_t i = 0; i < n; i++) {
            int32_t tap[5];
            for (int32_t k = 0; k < 5; k++) {
                int32_t idx = (int32_t)i + k - 2;
                if (mirror) {
                    while (idx < 0 || idx >= (int32_t)n) {
                        if (idx < 0) idx = -idx;
                        else idx = 2 * ((int32_t)n - 1) - idx;
                    }
                } else {
                    if (idx < 0) idx = 0;
                    else if (idx >= (int32_t)n) idx = (int32_t)n - 1;
                }
                tap[k] = (int32_t)p[idx];
            }
            for (int32_t a = 1; a < 5; a++) {
                int32_t key = tap[a];
                int32_t b = a - 1;
                while (b >= 0 && tap[b] > key) {
                    tap[b + 1] = tap[b];
                    b--;
                }
                tap[b + 1] = key;
            }
            out[i] = tap[2];
        }
        int32_t total_diff = 0;
        for (size_t i = 0; i < n; i++) {
            int32_t d = out[i] - (int32_t)p[i];
            if (d < 0) d = -d;
            total_diff += d;
            p[i] = (uint8_t)out[i];
        }
        return total_diff;
        """,
        write_cases(
            (0, b""),
            (1, b"\x55"),
            (0, bytes([250, 10, 10, 10, 250, 10, 10])),
            (1, bytes([250, 10, 10, 10, 250, 10, 10])),
            (1, bytes([10, 200])),
            (0, bytes([5, 250, 240, 10, 15, 230, 20, 25])),
        ),
    )

    add(
        103,
        4,
        "sig_biquad_resonator_step",
        "scalar",
        "recurrence bit-fields signedness saturation",
        """
        int32_t a1 = (int32_t)(int8_t)(x & 0xffu);
        int32_t a2 = (int32_t)(int8_t)((x >> 8) & 0xffu);
        int32_t drive = (int32_t)((x >> 16) & 255u) + 1;
        uint32_t steps = ((x >> 24) & 31u) + 4u;
        int32_t y1 = 0;
        int32_t y2 = 0;
        int32_t peak = 0;
        int32_t crossings = 0;
        for (uint32_t t = 0; t < steps; t++) {
            int32_t excite = ((y >> (t & 31u)) & 1u) ? drive : -drive;
            int32_t acc = a1 * y1 + a2 * y2;
            int32_t fb = acc >= 0 ? (acc + 64) / 128 : -((-acc + 64) / 128);
            int32_t cur = fb + excite;
            if (cur > 32767) cur = 32767;
            else if (cur < -32768) cur = -32768;
            if ((cur > 0 && y1 < 0) || (cur < 0 && y1 > 0)) crossings++;
            int32_t mag = cur < 0 ? -cur : cur;
            if (mag > peak) peak = mag;
            y2 = y1;
            y1 = cur;
        }
        return (peak << 6) | (crossings & 63);
        """,
        scalar_cases(
            (0x0410C060, 0xAAAAAAAA),
            (0x0820E070, 0x0000FFFF),
            (0x1040807F, 0x0F0F0F0F),
            (0x02050040, 0xFFFFFFFF),
            (0x1F808180, 0x12345678),
            (0x06010000, 0x00000000),
        ),
    )

    # ---- Stage 5 (5 functions: r104 - r108) ----

    add(
        104,
        5,
        "sig_savitzky_golay_5tap",
        "write",
        "signedness rounding saturation buffer-writes",
        """
        if (n < 5) return -1;
        uint32_t deriv = (x >> 2) & 1u;
        uint32_t passes = deriv ? 1u : ((x & 3u) + 1u);
        int32_t c0 = deriv ? -2 : -3;
        int32_t c1 = deriv ? -1 : 12;
        int32_t c2 = deriv ? 0 : 17;
        int32_t c3 = deriv ? 1 : 12;
        int32_t c4 = deriv ? 2 : -3;
        int32_t den = deriv ? 10 : 35;
        int32_t half = den / 2;
        int32_t bias = deriv ? 128 : 0;
        int32_t tmp[64];
        int32_t max_delta = 0;
        for (uint32_t pass = 0; pass < passes; pass++) {
            for (size_t i = 0; i < n; i++) {
                size_t i0 = i >= 2 ? i - 2 : 0;
                size_t i1 = i >= 1 ? i - 1 : 0;
                size_t i3 = i + 1 < n ? i + 1 : n - 1;
                size_t i4 = i + 2 < n ? i + 2 : n - 1;
                int32_t num = c0 * (int32_t)p[i0] + c1 * (int32_t)p[i1]
                    + c2 * (int32_t)p[i] + c3 * (int32_t)p[i3] + c4 * (int32_t)p[i4];
                int32_t val = bias + (num >= 0 ? (num + half) / den : -((-num + half) / den));
                if (val < 0) val = 0;
                else if (val > 255) val = 255;
                tmp[i] = val;
            }
            for (size_t i = 0; i < n; i++) {
                int32_t d = tmp[i] - (int32_t)p[i];
                if (d < 0) d = -d;
                if (d > max_delta) max_delta = d;
                p[i] = (uint8_t)tmp[i];
            }
        }
        return max_delta;
        """,
        write_cases(
            (0, b"\x01\x02\x03\x04"),
            (0, bytes([10, 10, 200, 10, 10, 10])),
            (2, bytes([0, 40, 120, 220, 120, 40, 0])),
            (4, bytes([10, 30, 50, 70, 90, 110, 130])),
            (5, bytes([255, 200, 150, 100, 50, 0])),
            (1, bytes([100, 100, 100, 100, 100])),
        ),
    )

    add(
        105,
        5,
        "sig_adaptive_dpcm_codec",
        "write",
        "recurrence indirect-indexing saturation buffer-writes",
        """
        if (n == 0) return 0;
        static const uint8_t STEP_TBL[16] = {
            1, 2, 3, 4, 6, 8, 11, 16, 22, 31, 43, 60, 84, 118, 165, 230
        };
        static const int8_t IDX_ADJ[8] = {-1, -1, -1, -1, 1, 2, 3, 4};
        int32_t pred = (int32_t)(x & 255u);
        int32_t sidx = (int32_t)((x >> 8) & 15u);
        int32_t total_err = 0;
        for (size_t i = 0; i < n; i++) {
            int32_t orig = (int32_t)p[i];
            int32_t diff = orig - pred;
            int32_t neg = diff < 0 ? 1 : 0;
            int32_t adiff = neg ? -diff : diff;
            int32_t step = (int32_t)STEP_TBL[sidx];
            int32_t mag = 0;
            int32_t recon = step >> 3;
            if (adiff >= step) {
                mag |= 4;
                adiff -= step;
                recon += step;
            }
            if (adiff >= (step >> 1)) {
                mag |= 2;
                adiff -= (step >> 1);
                recon += (step >> 1);
            }
            if (adiff >= (step >> 2)) {
                mag |= 1;
                recon += (step >> 2);
            }
            pred += neg ? -recon : recon;
            if (pred < 0) pred = 0;
            else if (pred > 255) pred = 255;
            sidx += (int32_t)IDX_ADJ[mag];
            if (sidx < 0) sidx = 0;
            else if (sidx > 15) sidx = 15;
            p[i] = (uint8_t)pred;
            int32_t err = orig - pred;
            if (err < 0) err = -err;
            total_err += err;
        }
        return total_err;
        """,
        write_cases(
            (0x0480, b""),
            (0x0480, bytes([128, 130, 135, 150, 200, 240, 180, 90, 20])),
            (0x0000, bytes([0, 255, 0, 255, 0, 255, 0, 255])),
            (0x0F7F, bytes([127, 127, 127, 127, 127, 127])),
            (0x0640, bytes([64, 70, 76, 82, 88, 94, 100, 106])),
        ),
    )

    add(
        106,
        5,
        "sig_viterbi_binary_denoise",
        "write",
        "recurrence state-machine tie-breaking buffer-writes",
        """
        if (n == 0) return -1;
        int32_t mu0 = (int32_t)(x & 127u);
        int32_t mu1 = (int32_t)(((x >> 8) & 127u) + 128u);
        int32_t pen = (int32_t)(((x >> 16) & 63u) + 1u);
        int32_t bt0[64];
        int32_t bt1[64];
        int32_t d0 = (int32_t)p[0] - mu0;
        if (d0 < 0) d0 = -d0;
        int32_t d1 = (int32_t)p[0] - mu1;
        if (d1 < 0) d1 = -d1;
        int32_t dp0 = d0;
        int32_t dp1 = d1;
        bt0[0] = 0;
        bt1[0] = 1;
        for (size_t i = 1; i < n; i++) {
            int32_t c0 = (int32_t)p[i] - mu0;
            if (c0 < 0) c0 = -c0;
            int32_t c1 = (int32_t)p[i] - mu1;
            if (c1 < 0) c1 = -c1;
            int32_t n0, n1;
            if (dp0 <= dp1 + pen) {
                n0 = dp0 + c0;
                bt0[i] = 0;
            } else {
                n0 = dp1 + pen + c0;
                bt0[i] = 1;
            }
            if (dp1 <= dp0 + pen) {
                n1 = dp1 + c1;
                bt1[i] = 1;
            } else {
                n1 = dp0 + pen + c1;
                bt1[i] = 0;
            }
            dp0 = n0;
            dp1 = n1;
        }
        int32_t st = dp0 <= dp1 ? 0 : 1;
        int32_t total = st ? dp1 : dp0;
        for (size_t i = n; i > 0; i--) {
            size_t idx = i - 1;
            p[idx] = (uint8_t)(st ? mu1 : mu0);
            if (idx > 0) st = st ? bt1[idx] : bt0[idx];
        }
        return total;
        """,
        write_cases(
            (0x1E4020, b""),
            (0x1E4020, bytes([30, 35, 200, 32, 28, 190, 195, 205])),
            (0x024020, bytes([30, 200, 30, 200, 30, 200])),
            (0x3F4020, bytes([100, 150, 100, 150, 100])),
            (0x10007F, bytes([127, 128, 127, 128])),
        ),
        bytes([20, 40, 80, 120, 160, 200, 230]),
    )

    add(
        107,
        5,
        "sig_dtw_warping_distance",
        "read",
        "nested-loops recurrence bounds error-contract",
        """
        if (n < 3) return -1;
        size_t la = p[0];
        if (la == 0 || la > 31 || la + 1 >= n) return -1;
        size_t lb = n - 1 - la;
        if (lb > 31) return -1;
        int32_t dp[2][32];
        for (size_t i = 0; i < la; i++) {
            size_t rcur = i & 1u;
            size_t rprev = rcur ^ 1u;
            int32_t av = (int32_t)p[1 + i];
            for (size_t j = 0; j < lb; j++) {
                int32_t diff = av - (int32_t)p[1 + la + j];
                if (diff < 0) diff = -diff;
                if (i == 0 && j == 0) {
                    dp[rcur][0] = diff;
                    continue;
                }
                int32_t best = 0x3fffffff;
                if (i > 0 && j > 0 && dp[rprev][j - 1] < best) best = dp[rprev][j - 1];
                if (i > 0 && dp[rprev][j] + 1 < best) best = dp[rprev][j] + 1;
                if (j > 0 && dp[rcur][j - 1] + 1 < best) best = dp[rcur][j - 1] + 1;
                dp[rcur][j] = diff + best;
            }
        }
        return dp[(la - 1) & 1u][lb - 1];
        """,
        read_cases(
            b"",
            b"\x00\x01\x02",
            b"\x04\x01\x02\x03",
            bytes([4, 10, 20, 30, 40, 10, 20, 30, 40]),
            bytes([4, 10, 10, 50, 10, 10, 50, 50, 10]),
            bytes([3, 0, 100, 200, 10, 20, 105, 195, 200]),
            bytes([5, 5, 5, 5, 5, 5, 15, 15, 15]),
        ),
        bytes([2, 3, 4, 5, 10, 20, 40, 80, 120]),
    )

    add(
        108,
        5,
        "sig_dft_dominant_harmonic",
        "read",
        "nested-loops indirect-indexing signedness packed-output",
        """
        if (n < 8) return -1;
        static const int8_t COS32[32] = {
            127, 125, 117, 106, 90, 71, 49, 25,
            0, -25, -49, -71, -90, -106, -117, -125,
            -127, -125, -117, -106, -90, -71, -49, -25,
            0, 25, 49, 71, 90, 106, 117, 125
        };
        int64_t best_pow = -1;
        int32_t best_k = 1;
        for (int32_t k = 1; k <= 7; k++) {
            int32_t re = 0;
            int32_t im = 0;
            for (size_t t = 0; t < n; t++) {
                int32_t s = (int32_t)p[t] - 128;
                size_t ang = (t * (size_t)k * 32u / n) & 31u;
                re += s * (int32_t)COS32[ang];
                im += s * (int32_t)COS32[(ang + 24u) & 31u];
            }
            int64_t pw = (int64_t)re * (int64_t)re + (int64_t)im * (int64_t)im;
            if (pw > best_pow) {
                best_pow = pw;
                best_k = k;
            }
        }
        int64_t scaled = best_pow >> 16;
        if (scaled > 65535) scaled = 65535;
        return (best_k << 16) | (int32_t)scaled;
        """,
        read_cases(
            b"",
            b"\x80\x80\x80\x80\x80\x80\x80",
            bytes([128] * 16),
            bytes([200, 180, 128, 76, 56, 76, 128, 180] * 2),
            bytes([200, 128, 56, 128] * 4),
            bytes([220, 40] * 8),
            bytes([128 + (int(80 * ((i % 3) - 1))) for i in range(24)]),
        ),
    )

    return rows
