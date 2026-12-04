"""Optimization problems and their first-case witnesses for supervised recovery."""

from corpus import Item, read_cases, scalar_cases, write_cases


def items():
    rows = []

    def add(number, stage, name, kind, skills, body, cases, result, output=None):
        item = Item(
            f"s{number:03}", name, "optimization", kind, body, cases, stage=stage, skills=tuple(skills.split())
        )
        rows.append((item, result, cases[0][2] if output is None else bytes(output)))

    add(
        1,
        2,
        "smallest_sufficient_spool",
        "read",
        "loop-state bounds",
        """
        if (n == 0) return -1;
        unsigned spare = 256;
        for (size_t i = 1; i < n; ++i)
            if (p[i] >= p[0] && p[i] - p[0] < (int)spare)
                spare = p[i] - p[0];
        return spare == 256 ? -1 : (int)spare;
    """,
        read_cases([11, 5, 19, 13, 10], [], [255, 255], [7, 6]),
        2,
    )

    add(
        2,
        3,
        "ticket_book_quote",
        "scalar",
        "rounding bounds",
        """
        unsigned rides = x & 65535u, unit = (y & 255u) + 1;
        unsigned book = ((y >> 8) & 255u) + 1;
        unsigned groups = rides / 6, rem = rides % 6;
        unsigned tail = rem * unit < book ? rem * unit : book;
        unsigned six = 6 * unit < book ? 6 * unit : book;
        return groups * six + tail;
    """,
        scalar_cases((11, 0x1304), (0, 0), (6, 0xFFFF), (5, 0)),
        40,
    )

    add(
        3,
        3,
        "earliest_dry_delivery",
        "read",
        "loop-state tie-breaking packed-output",
        """
        if (n < 2) return -1;
        unsigned best = 1024, at = 0;
        for (size_t i = 0; i + 1 < n; i += 2) {
            unsigned ready = p[i] < i / 2 ? (unsigned)(i / 2) : p[i];
            unsigned end = ready + p[i + 1];
            if (end < best) { best = end; at = (unsigned)i / 2; }
        }
        return (at << 16) | best;
    """,
        read_cases([8, 3, 0, 2, 1, 1], [], [3], [1, 255, 0]),
        65539,
    )

    add(
        4,
        3,
        "largest_mat_tile",
        "scalar",
        "early-exit bounds",
        """
        unsigned w = x & 255u, h = y & 255u;
        for (unsigned side = w < h ? w : h; side; --side)
            if (w % side == 0 && h % side == 0 &&
                (w / side) * (h / side) >= 4) return side;
        return 0;
    """,
        scalar_cases((30, 18), (0, 15), (2, 2), (1, 1)),
        6,
    )

    add(
        5,
        3,
        "largest_removable_bend",
        "read",
        "bounds loop-state",
        """
        unsigned saved = 0;
        for (size_t i = 1; i + 1 < n; ++i) {
            int a = p[i - 1], b = p[i], c = p[i + 1];
            int left = a > c ? a : c, right = a < c ? a : c;
            unsigned gain = b > left ? 2 * (b - left) :
                            b < right ? 2 * (right - b) : 0;
            if (gain > saved) saved = gain;
        }
        return saved;
    """,
        read_cases([4, 20, 9, 5], [], [0, 1], [255, 0, 255]),
        22,
    )

    add(
        6,
        3,
        "stripe_roll_count",
        "read",
        "bounds loop-state early-exit",
        """
        if (!n) return 0;
        unsigned rolls = 0, left = 0;
        for (size_t i = 1; i < n; ++i) {
            if (p[i] > p[0]) return -1;
            if (p[i] > left) { ++rolls; left = p[0]; }
            left -= p[i];
        }
        return rolls;
    """,
        read_cases([8, 3, 3, 4, 4, 1], [], [0, 0], [2, 3]),
        3,
    )

    add(
        7,
        4,
        "plank_length_with_kerf",
        "read",
        "bounds rounding nested-loops",
        """
        if (!n || !p[0]) return 0;
        unsigned lo = 0, hi = 255;
        while (lo < hi) {
            unsigned width = (lo+hi+1)/2, pieces = 0;
            for (size_t i = 1; i < n; ++i)
                pieces += (p[i]+1u)/(width+1u);
            if (pieces >= p[0]) lo = width;
            else hi = width-1;
        }
        return lo;
    """,
        read_cases([6, 10, 10, 4], [], [0, 255], [1, 255], [2, 1]),
        2,
    )

    add(
        8,
        4,
        "fair_two_cart_cut",
        "read",
        "tie-breaking packed-output loop-state",
        """
        if (n < 2) return -1;
        unsigned total = 0, left = 0, worst = 65535, cut = 0;
        for (size_t i = 0; i < n; ++i) total += p[i];
        for (size_t i = 0; i + 1 < n; ++i) {
            left += p[i];
            unsigned right = total - left, load = left > right ? left : right;
            if (load <= worst) { worst = load; cut = (unsigned)i + 1; }
        }
        return (cut << 16) | worst;
    """,
        read_cases([6, 0, 1, 6], [], [8], [0, 0, 0]),
        (3 << 16) | 7,
    )

    add(
        9,
        4,
        "exact_meter_fittings",
        "read",
        "recurrence indirect-indexing error-contract",
        """
        if (!n) return -1;
        unsigned target = p[0], steps[256];
        steps[0] = 0;
        for (unsigned d = 1; d <= target; ++d) {
            unsigned best = 300;
            for (size_t j = 1; j < n; ++j)
                if (p[j] && p[j] <= d && steps[d - p[j]] + 1 < best)
                    best = steps[d - p[j]] + 1;
            steps[d] = best;
        }
        return steps[target] == 300 ? -1 : (int)steps[target];
    """,
        read_cases([14, 6, 4, 7, 0], [], [0], [5, 2]),
        2,
    )

    add(
        10,
        4,
        "choose_two_inspection_probes",
        "read",
        "bit-fields nested-loops tie-breaking packed-output",
        """
        unsigned best = 0, probes = 1;
        for (unsigned a = 0; a < 7; ++a)
            for (unsigned b = a+1; b < 8; ++b) {
                unsigned bins[4] = {0, 0, 0, 0}, distinguish = 0;
                for (unsigned i = 0; i < n; ++i) {
                    unsigned bin = ((p[i]>>a) & 1u) | (((p[i]>>b) & 1u) << 1);
                    distinguish += i-bins[bin];
                    ++bins[bin];
                }
                if (distinguish > best) {
                    best = distinguish;
                    probes = (a << 4) | b;
                }
            }
        return (best << 8) | probes;
    """,
        read_cases([0, 1, 2, 3, 7], [], [0, 0], [0, 128]),
        (9 << 8) | 1,
    )

    add(
        11,
        4,
        "compress_plateau_labels",
        "read",
        "nested-loops recurrence bounds",
        """
        unsigned cost[65];
        cost[0] = 0;
        for (unsigned i = 1; i <= n && i <= 64; ++i) {
            unsigned lo = p[i-1], hi = lo, best = cost[i-1] + 3;
            for (unsigned j = i; j; --j) {
                unsigned v = p[j-1];
                if (v < lo) lo = v;
                if (v > hi) hi = v;
                unsigned candidate = cost[j-1] + 3 + (hi - lo) * (i-j+1);
                if (candidate < best) best = candidate;
            }
            cost[i] = best;
        }
        return cost[n < 64 ? n : 64];
    """,
        read_cases([6, 6, 7, 30, 30], [], [255], [0, 255]),
        9,
    )

    add(
        12,
        4,
        "smallest_rectangular_crate",
        "scalar",
        "nested-loops rounding tie-breaking",
        """
        unsigned volume = (x & 4095u) + 1, limit = (y & 31u) + 1;
        unsigned best = 0xffffffffu;
        for (unsigned w = 1; w <= limit; ++w)
            for (unsigned d = w; d <= limit; ++d) {
                unsigned base = w*d, h = (volume + base - 1) / base;
                if (h > limit) continue;
                unsigned area = base + w*h + d*h;
                if (area < best) best = area;
            }
        return best == 0xffffffffu ? -1 : (int)(2 * best);
    """,
        scalar_cases((23, 4), (0, 0), (4095, 0), (7, 1)),
        52,
    )

    add(
        13,
        4,
        "two_lane_boarding",
        "read",
        "bit-fields nested-loops bounds",
        """
        if (!n) return 0;
        unsigned cap = p[0], best = 0;
        for (size_t i = 1; i < n; ++i) {
            unsigned lanes[2] = {0, 0}, count = 0;
            for (size_t j = i; j < n; ++j) {
                unsigned lane = p[j] >> 7, load = p[j] & 127;
                if (lanes[lane] + load > cap) break;
                lanes[lane] += load;
                ++count;
            }
            if (count > best) best = count;
        }
        return best;
    """,
        read_cases([5, 5, 1, 132, 2, 129], [], [0, 128, 0], [1, 255]),
        4,
    )

    add(
        14,
        4,
        "best_airflow_setting",
        "read",
        "tie-breaking nested-loops loop-state",
        """
        unsigned best = 0, knob = 0;
        for (unsigned t = 0; t < 16; ++t) {
            unsigned score = 0;
            for (size_t i = 0; i < n; ++i) {
                unsigned a = p[i] >> 4, b = p[i] & 15;
                if (a <= t && t <= b) score += 1 + b - a;
            }
            if (score > best) { knob = t; best = score; }
        }
        return (best << 4) | knob;
    """,
        read_cases([0x14, 0x36, 0x44], [], [0xF0], [0xFF]),
        (9 << 4) | 4,
    )

    add(
        15,
        4,
        "minimum_inspection_stops",
        "read",
        "early-exit loop-state error-contract",
        """
        if (!n) return 0;
        unsigned reach = 0, frontier = 0, rounds = 0;
        for (unsigned i = 0; i + 1 < n; ++i) {
            if (i > reach) return -1;
            unsigned end = i + p[i];
            if (end > frontier) frontier = end;
            if (i == reach) {
                if (frontier == i) return -1;
                reach = frontier; ++rounds;
            }
        }
        return rounds;
    """,
        read_cases([2, 1, 3, 0, 0, 1], [], [0], [1, 0, 3]),
        2,
    )

    add(
        16,
        4,
        "pair_bookshelf_height",
        "read",
        "recurrence bit-fields bounds",
        """
        unsigned before = 0, current = 0;
        for (size_t i = 0; i < n; ++i) {
            unsigned h = (p[i] >> 4) + 1, next = current + h;
            if (i && (p[i] & 15) + (p[i-1] & 15) <= 12) {
                unsigned prior = (p[i-1] >> 4) + 1;
                unsigned paired = before + (h > prior ? h : prior);
                if (paired < next) next = paired;
            }
            before = current; current = next;
        }
        return current;
    """,
        read_cases([0x54, 0x34, 0x66], [], [0], [0xFF, 0xEF]),
        13,
    )

    add(
        17,
        4,
        "minimax_sensor_radius",
        "read",
        "ordering bounds nested-loops",
        """
        unsigned low = 0, high = 255;
        while (low < high) {
            unsigned radius = (low + high) / 2, lo = 0, hi = 255;
            for (size_t i = 0; i < n; ++i) {
                unsigned margin = radius * ((i & 1) + 1);
                unsigned l = p[i] > margin ? p[i] - margin : 0;
                unsigned r = p[i] + margin;
                if (l > lo) lo = l;
                if (r < hi) hi = r;
            }
            if (lo <= hi) high = radius; else low = radius + 1;
        }
        return low;
    """,
        read_cases([0, 18, 6], [], [255], [0, 255]),
        6,
    )

    add(
        18,
        4,
        "skip_one_bead_volume",
        "read",
        "bounds loop-state packed-output",
        """
        if (!n) return -1;
        unsigned left = 0, right = 0, peak = 65535, at = 0;
        for (unsigned i = 0; i < n; ++i) right += p[i];
        for (unsigned i = 0; i < n; ++i) {
            right -= p[i];
            unsigned d = left > right ? left - right : right - left;
            if (d < peak) { peak = d; at = i; }
            left += p[i];
        }
        return (at << 16) | peak;
    """,
        read_cases([7, 1, 9, 4, 2], [], [8], [0, 0]),
        (2 << 16) | 2,
    )

    add(
        19,
        4,
        "rebate_envelope",
        "read",
        "bit-fields recurrence loop-state",
        """
        unsigned plain = 0, token = 0;
        for (size_t i = 0; i < n; ++i) {
            unsigned price = p[i] & 63, eligible = p[i] >> 6;
            unsigned spend = token + price / 2, keep = plain + price;
            unsigned next_plain = eligible && spend < keep ? spend : keep;
            unsigned hold = token + price;
            unsigned earn = eligible >= 2 ? keep : hold;
            token = earn < hold ? earn : hold;
            plain = next_plain;
        }
        return plain < token ? plain : token;
    """,
        read_cases([0x4A, 0x84, 0x54], [], [0], [0xFF]),
        19,
    )

    add(
        20,
        4,
        "roller_change_cost",
        "read",
        "loop-state recurrence nested-loops",
        """
        unsigned cost[4] = {0, 0, 0, 0};
        for (size_t i = 0; i < n; ++i) {
            unsigned next[4];
            for (unsigned r = 0; r < 4; ++r) {
                unsigned best = 65535;
                for (unsigned s = 0; s < 4; ++s) {
                    unsigned v = cost[s] + ((r + 4 - s) & 3);
                    if (v < best) best = v;
                }
                next[r] = best + ((p[i] >> (2*r)) & 3);
            }
            for (unsigned r = 0; r < 4; ++r) cost[r] = next[r];
        }
        unsigned best = cost[0];
        for (unsigned r = 1; r < 4; ++r) if (cost[r] < best) best = cost[r];
        return best;
    """,
        read_cases([0xFC, 0xF3, 0xCF], [], [0xFF], [0, 0]),
        2,
    )

    add(
        21,
        5,
        "mark_curing_jobs",
        "write",
        "recurrence indirect-indexing buffer-writes tie-breaking",
        """
        unsigned len = n < 64 ? (unsigned)n : 64;
        unsigned score[65], back[64], take[64];
        score[0] = 0;
        for (unsigned i = 0; i < len; ++i) {
            unsigned delay = (p[i] >> 5) + (x & 1u);
            unsigned prev = i > delay ? i - delay : 0;
            unsigned value = score[prev] + (p[i] & 31);
            take[i] = value > score[i];
            back[i] = prev;
            score[i+1] = take[i] ? value : score[i];
            p[i] = 0;
        }
        for (unsigned i = len; i;) {
            --i;
            if (take[i]) { p[i] = 1; i = back[i]; }
        }
        return score[len];
    """,
        write_cases((0, [5, 0x29, 4, 0x2A]), (1, []), (1, [0]), (0, [31, 63])),
        19,
        [0, 1, 0, 1],
    )

    add(
        22,
        5,
        "calibrate_two_dyes",
        "write",
        "nested-loops tie-breaking buffer-writes",
        """
        unsigned best = 65535, dark = 0, light = 0;
        for (unsigned a = 0; a < 16; ++a)
            for (unsigned b = a; b < 16; ++b) {
                unsigned err = (b-a) * (x & 3u);
                for (size_t i = 0; i < n; ++i) {
                    int v = p[i] & 15, da = v - (int)a, db = v - (int)b;
                    unsigned q = da*da, r = db*db;
                    err += q < r ? q : r;
                }
                if (err < best) { best = err; dark = a; light = b; }
            }
        for (size_t i = 0; i < n; ++i)
            p[i] = 2u * (p[i] & 15) <= dark + light ? dark : light;
        return best;
    """,
        write_cases((1, [2, 2, 8, 8]), (0, []), (3, [255]), (0, [0, 1, 2])),
        6,
        [2, 2, 8, 8],
    )

    add(
        23,
        5,
        "tile_receipt_segments",
        "write",
        "nested-loops recurrence buffer-writes tie-breaking",
        """
        unsigned len = n < 64 ? (unsigned)n : 64, cost[65], first[64];
        cost[len] = 0;
        for (unsigned i = len; i--;) {
            unsigned best = 65535, ink = 0;
            for (unsigned j = i; j < len && j-i <= (x & 7u); ++j) {
                ink |= p[j];
                unsigned bits = 0;
                for (unsigned m = ink; m; m &= m-1) ++bits;
                unsigned price = 2 + bits * (j-i+1) + cost[j+1];
                if (price <= best) { best = price; first[i] = j+1; }
            }
            cost[i] = best;
        }
        for (unsigned i = 0; i < len;) {
            unsigned end = first[i];
            p[i] = end-i; ++i;
            while (i < end) p[i++] = 0;
        }
        return cost[0];
    """,
        write_cases((3, [1, 1, 1, 240]), (0, []), (0, [0, 0]), (7, [255])),
        11,
        [3, 0, 0, 1],
    )

    add(
        24,
        5,
        "choose_rotary_feed_start",
        "write",
        "nested-loops loop-state buffer-writes tie-breaking",
        """
        unsigned len = n < 64 ? (unsigned)n : 64, at = 0, best = ~0u;
        if (!len) return 0;
        for (unsigned i = 0; i < len; ++i) {
            unsigned wait = 0, total = 0;
            for (unsigned j = 0; j < len; ++j) {
                unsigned t = p[(i+j)%len];
                wait += t;
                total += wait;
                unsigned service = (x & 15u) + 1;
                wait = wait > service ? wait - service : 0;
            }
            if (total < best) { best = total; at = i; }
        }
        uint8_t rotated[64];
        for (unsigned i = 0; i < len; ++i) rotated[i] = p[(at+i)%len];
        for (unsigned i = 0; i < len; ++i) p[i] = rotated[i];
        return best;
    """,
        write_cases((1, [6, 0, 1]), (0, []), (15, [255]), (3, [4, 4])),
        7,
        [0, 1, 6],
    )

    add(
        25,
        5,
        "balance_circular_counters",
        "read",
        "recurrence ordering nested-loops error-contract",
        """
        if (!n) return 0;
        unsigned len = n < 64 ? (unsigned)n : 64, total = 0;
        for (unsigned i = 0; i < len; ++i) total += p[i];
        if (total % len) return -1;
        int flow[64], sum = 0, target = (int)(total / len);
        for (unsigned i = 0; i < len; ++i) {
            sum += (int)p[i] - target;
            flow[i] = sum;
        }
        unsigned best = ~0u;
        for (unsigned i = 0; i < len; ++i) {
            unsigned cost = 0;
            for (unsigned j = 0; j < len; ++j) {
                int d = flow[i] - flow[j];
                cost += d < 0 ? -d : d;
            }
            if (cost < best) best = cost;
        }
        return best;
    """,
        read_cases([0, 0, 6, 2], [], [1, 2], [255]),
        6,
    )

    add(
        26,
        5,
        "rescue_competing_parcels",
        "write",
        "ordering bit-fields tie-breaking buffer-writes",
        """
        unsigned len = n < 64 ? (unsigned)n : 64, order[64];
        for (unsigned i = 0; i < len; ++i) {
            unsigned j = i;
            while (j && (p[order[j-1]] & 15) < (p[i] & 15)) {
                order[j] = order[j-1]; --j;
            }
            order[j] = i;
        }
        unsigned occupied = 0, reward = 0;
        for (unsigned i = 0; i < len; ++i) {
            unsigned j = order[i], due = (p[j] >> 4) + 1;
            unsigned limit = (x & 15u) + 1;
            unsigned slot = due < limit ? due : limit;
            while (slot && (occupied & (1u << (slot-1)))) --slot;
            if (slot) { occupied |= 1u << (slot-1); reward += p[j] & 15; }
            p[j] = slot;
        }
        return reward;
    """,
        write_cases((2, [0x15, 0x0A, 0x29, 0x07]), (0, []), (0, [0, 15]), (15, [255])),
        24,
        [2, 1, 3, 0],
    )

    add(
        27,
        5,
        "balanced_sample_bags",
        "read",
        "bit-fields loop-state recurrence tie-breaking",
        """
        unsigned reach = 1, total = 0;
        for (size_t i = 0; i < n; ++i) {
            unsigned weight = p[i] & 15;
            total += weight;
            reach |= reach << weight;
        }
        unsigned best = ~0u, fill = 0;
        for (unsigned i = 0; i < 32; ++i) {
            if (!(reach & (1u << i))) continue;
            unsigned other = total - i;
            unsigned fee = i > other ? 3*(i-other) : other-i;
            if (fee < best) { best = fee; fill = i; }
        }
        return (best << 8) | fill;
    """,
        read_cases([5, 7, 2, 3], [], [15, 15, 15], [0]),
        (1 << 8) | 8,
    )

    add(
        28,
        5,
        "erase_weariest_coupons",
        "write",
        "nested-loops ordering tie-breaking buffer-writes",
        """
        unsigned len = n < 64 ? (unsigned)n : 64, remain = x & 7u, used = 0;
        for (unsigned i = 0; i < len; ++i) {
            unsigned v = p[i];
            while (remain && used && p[used-1] > v) { --used; --remain; }
            p[used++] = v;
        }
        used -= remain < used ? remain : used;
        unsigned sum = 0;
        for (unsigned i = 0; i < used; ++i) sum += (i+1)*p[i];
        for (unsigned i = used; i < len; ++i) p[i] = (uint8_t)(x >> 8);
        return sum;
    """,
        write_cases((0x5502, [3, 1, 4, 2, 7]), (0, []), (7, [2]), (1, [3, 3, 2])),
        26,
        [1, 2, 7, 85, 85],
    )

    add(
        29,
        5,
        "longest_nested_pipe_match",
        "read",
        "nested-loops recurrence indirect-indexing",
        """
        unsigned len = n < 24 ? (unsigned)n : 24, value[25][25];
        for (unsigned i = 0; i <= len; ++i) value[i][i] = 0;
        for (unsigned gap = 1; gap <= len; ++gap)
            for (unsigned i = 0; i+gap <= len; ++i) {
                unsigned end = i+gap, best = value[i+1][end];
                for (unsigned j = i+1; j < end; ++j) {
                    if ((p[i] ^ p[j]) != 128 || (p[i] & 128)) continue;
                    unsigned v = 1 + (p[i] & 7) + value[i+1][j] + value[j+1][end];
                    if (v > best) best = v;
                }
                value[i][end] = best;
            }
        return value[0][len];
    """,
        read_cases([2, 5, 133, 130, 1, 129], [], [128, 0], [0, 1, 128, 129]),
        11,
    )

    add(
        30,
        5,
        "mark_quiet_antenna_band",
        "write",
        "loop-state tie-breaking buffer-writes packed-output",
        """
        unsigned len = n < 64 ? (unsigned)n : 64, allowed = x & 255u;
        unsigned left = 0, sum = 0, span = 0, start = 0, saved = 0;
        for (unsigned right = 0; right < len; ++right) {
            sum += p[right];
            while (left <= right && sum > allowed) sum -= p[left++];
            unsigned width = right + 1 - left;
            if (width > span || (width == span && sum < saved)) {
                span = width; start = left; saved = sum;
            }
        }
        for (unsigned i = 0; i < len; ++i)
            if (i < start || i >= start+span) p[i] = 255;
            else p[i] = (uint8_t)(p[i] + allowed - saved);
        return (span << 16) | saved;
    """,
        write_cases((6, [2, 4, 2, 2, 5]), (0, []), (0, [3, 1]), (255, [255])),
        (2 << 16) | 4,
        [255, 255, 4, 4, 255],
    )

    add(
        31,
        5,
        "valve_bid_prices",
        "write",
        "nested-loops bit-fields buffer-writes ordering",
        """
        unsigned len = n < 64 ? (unsigned)n : 64, fee[64];
        for (unsigned i = 0; i < len; ++i) {
            unsigned ahead = 0, next = 0, bid = p[i] & 31;
            for (unsigned j = 0; j < len; ++j) {
                if ((p[j] >> 5) != (p[i] >> 5) || i == j) continue;
                unsigned v = p[j] & 31;
                if (v > bid || (v == bid && j < i)) ++ahead;
                if (v > next) next = v;
            }
            unsigned reserve = x & 31u;
            fee[i] = !ahead && bid >= reserve ? 1 + (next > reserve ? next : reserve) : 0;
        }
        unsigned proceeds = 0;
        for (unsigned i = 0; i < len; ++i) {
            p[i] = fee[i];
            if (fee[i]) proceeds += fee[i]-1;
        }
        return proceeds;
    """,
        write_cases((3, [8, 5, 0x29, 0x29, 0x42]), (0, []), (31, [0]), (0, [0])),
        14,
        [6, 0, 10, 0, 0],
    )

    add(
        32,
        5,
        "retire_meter_reading",
        "read",
        "recurrence nested-loops loop-state packed-output",
        """
        unsigned len = n < 64 ? (unsigned)n : 64;
        if (!len) return -1;
        unsigned dist[64], best = ~0u, skip = 0;
        for (unsigned j = 0; j < len; ++j) {
            unsigned top = 0;
            for (unsigned i = 0; i < len; ++i) {
                if (i == j) continue;
                unsigned d = 1;
                for (unsigned k = 0; k < i; ++k)
                    if (k != j && p[k] < p[i] && dist[k] + 1 > d)
                        d = dist[k] + 1;
                dist[i] = d;
                if (d > top) top = d;
            }
            if (top < best) { best = top; skip = j; }
        }
        return (best << 8) | skip;
    """,
        read_cases([5, 1, 3, 2, 6], [], [0], [1, 1, 1]),
        (2 << 8) | 1,
    )

    add(
        33,
        5,
        "roof_under_ceiling",
        "write",
        "recurrence buffer-writes bounds loop-state",
        """
        unsigned len = n < 64 ? (unsigned)n : 64, step = (x & 7u)+1;
        if (!len) return 0;
        unsigned loss = 0, old = p[0];
        for (unsigned i = 1; i < len; ++i) {
            unsigned v = p[i];
            if (v > old + step) { loss += v-old-step; v = old+step; }
            p[i] = v; old = v;
        }
        for (unsigned i = len-1; i; --i) {
            unsigned v = p[i-1], bound = p[i] + step;
            if (v > bound) { loss += v-bound; p[i-1] = bound; }
        }
        return loss;
    """,
        write_cases((1, [8, 9, 1, 20, 20]), (0, []), (7, [0, 255]), (2, [8])),
        41,
        [5, 3, 1, 3, 5],
    )

    add(
        34,
        5,
        "minimum_drill_bits_cover",
        "read",
        "bit-fields nested-loops recurrence indirect-indexing",
        """
        if (!n) return -1;
        unsigned cost[16];
        for (unsigned m = 0; m < 16; ++m) cost[m] = m ? 9999 : 0;
        for (unsigned i = 1; i < n; ++i) {
            unsigned mask = p[i] & 15, fee = 1 + (p[i] >> 4);
            for (unsigned j = 16; j--;) {
                unsigned v = cost[j] + fee;
                if (v < cost[j|mask]) cost[j|mask] = v;
            }
        }
        unsigned wanted = p[0] & 15, fine = (p[0] >> 4) + 1, best = 9999;
        for (unsigned m = 0; m < 16; ++m) {
            unsigned v = cost[m];
            for (unsigned b = wanted & ~m; b; b &= b-1) v += fine;
            if (v < best) best = v;
        }
        return best;
    """,
        read_cases([0x4F, 0x13, 0x28, 0xB4], [], [0], [0xFF]),
        10,
    )

    return rows
