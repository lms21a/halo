"""Packed record streams and table transformations for compiler recovery."""

from corpus import Item, read_cases, scalar_cases, write_cases


def items():
    rows = []

    def add(number, name, kind, stage, skills, body, cases, value, output=None):
        item = Item(f"s{number:03}", name, "records", kind, body, cases, stage=stage, skills=skills)
        rows.append((item, value, cases[0][2] if output is None else bytes(output)))

    add(
        83,
        "receipt_decade_field",
        "scalar",
        1,
        ("bit-fields", "packed-output"),
        """
        unsigned year = (x>>11)&127u;
        unsigned slot = (x>>5)&63u;
        return (int)((year/10)*256+slot);
    """,
        scalar_cases((0xA960, 7), (0, 0), (0xFFFFFFFF, 0)),
        523,
    )

    add(
        84,
        "first_overdue_invoice",
        "read",
        2,
        ("early-exit", "bounds", "signedness"),
        """
        for (size_t i = 0; i+2 < n; i += 3)
            if (p[i] && (p[i+1]&128u) && p[i+2] != 255) return (int)(i/3);
        return -1;
    """,
        read_cases([0, 128, 2, 4, 128, 9, 7], [], [2, 128, 255], [1, 128]),
        1,
    )

    add(
        85,
        "count_wide_fields",
        "read",
        2,
        ("bit-fields", "loop-state"),
        """
        unsigned bytes = 0;
        for (size_t i = 0; i < n; ++i)
            bytes += 1u << (p[i]>>6);
        return bytes;
    """,
        read_cases([0, 64, 191, 255], [], [63, 64], [128]),
        15,
    )

    add(
        86,
        "endian_flag_reading",
        "read",
        3,
        ("byte-order", "bounds", "saturation"),
        """
        unsigned total = 0;
        for (size_t i = 0; i+2 < n; i += 3) {
            unsigned value = (p[i]&1) ? (p[i+1]*256u+p[i+2]) : (p[i+2]*256u+p[i+1]);
            if (p[i]&2) value = value > 1000 ? 1000 : value;
            total += value;
        }
        return total;
    """,
        read_cases([1, 1, 2, 2, 255, 255, 4], [], [0, 255, 0], [3, 3, 232]),
        1258,
    )

    add(
        87,
        "commit_prefix_lengths",
        "write",
        3,
        ("bounds", "buffer-writes", "early-exit"),
        """
        unsigned offset = x&255u;
        for (size_t i = 0; i+1 < n; i += 2) {
            unsigned size = p[i+1];
            if (!size || offset+size > 255) return -(int)(i/2+1);
            p[i] = offset;
            offset += size;
        }
        return offset;
    """,
        write_cases((3, [8, 2, 9, 4, 7, 0]), (255, [1, 1]), (4, []), (0, [3, 255, 4])),
        -3,
        [3, 2, 5, 4, 7, 0],
    )

    add(
        88,
        "first_bad_date",
        "read",
        3,
        ("bounds", "early-exit", "error-contract"),
        """
        for (size_t i = 0; i+2 < n; i += 3) {
            unsigned month = p[i+1], day = p[i+2];
            if (!month || month > 12 || !day) return (int)i;
            unsigned limit = month == 2 ? 28+(p[i]%4 == 0) :
                (month == 4 || month == 6 || month == 9 || month == 11 ? 30 : 31);
            if (day > limit) return (int)(i+2);
        }
        return n%3 ? -2 : -1;
    """,
        read_cases([4, 2, 29, 3, 2, 29], [], [1, 4, 31], [8, 1], [9, 13, 1]),
        5,
    )

    add(
        89,
        "apportion_baggage_fees",
        "read",
        3,
        ("bit-fields", "rounding", "saturation"),
        """
        unsigned bill = 0;
        for (size_t i = 0; i+1 < n; i += 2) {
            unsigned allowance = 8+(p[i]&31u), weight = p[i+1];
            if (weight <= allowance) continue;
            unsigned blocks = (weight-allowance+3)/4;
            unsigned fee = blocks*(1+(p[i]>>5));
            bill += fee < 30 ? fee : 30;
        }
        return bill;
    """,
        read_cases([32, 13, 255, 255, 5], [], [0, 8], [0, 9], [255]),
        34,
    )

    add(
        90,
        "stamp_carry_minutes",
        "write",
        3,
        ("bounds", "buffer-writes", "error-contract", "rounding"),
        """
        unsigned days = 0;
        for (size_t i = 0; i+1 < n; i += 2) {
            if (p[i] >= 24 || p[i+1] >= 60) return -(int)(i+1);
            unsigned t = 60u*p[i]+p[i+1]+(x&65535u);
            days += t/1440;
            t %= 1440;
            p[i] = t/60; p[i+1] = t%60;
        }
        return days;
    """,
        write_cases((3, [23, 58, 0, 8, 99]), (0, [0, 0, 24, 5]), (0, [])),
        1,
        [0, 1, 0, 11, 99],
    )

    add(
        91,
        "serial_gap_count",
        "read",
        3,
        ("bit-fields", "loop-state", "error-contract"),
        """
        unsigned lost = 0, previous = 0, seen = 0;
        for (size_t i = 0; i+1 < n; i += 2) {
            if (!(p[i]&128)) continue;
            unsigned serial = ((p[i]&3u)<<8)|p[i+1];
            if (seen) {
                unsigned step = (serial-previous)&1023u;
                if (!step || step > 512) return -1;
                lost += step-1;
            }
            previous = serial; seen = 1;
        }
        return lost;
    """,
        read_cases([131, 254, 7, 9, 128, 1], [128, 4, 128, 4], [], [128, 0, 130, 0]),
        2,
    )

    add(
        92,
        "discount_remainders",
        "write",
        3,
        ("rounding", "buffer-writes", "loop-state"),
        """
        unsigned carry = 0, total = 0;
        for (size_t i = 0; i+1 < n; i += 2) {
            unsigned rate = p[i+1] < 100 ? p[i+1] : 100;
            unsigned raw = p[i]*rate+carry;
            p[i] -= raw/100;
            carry = raw%100;
            total += p[i];
        }
        return total;
    """,
        write_cases((0, [1, 50, 1, 50, 9]), (1, [255, 255]), (2, [])),
        1,
        [1, 50, 0, 50, 9],
    )

    add(
        93,
        "last_active_quote",
        "read",
        4,
        ("ordering", "nested-loops", "tie-breaking", "packed-output"),
        """
        int best = -1;
        for (size_t i = 0; i+2 < n; i += 3) {
            unsigned live = 1;
            for (size_t j = i+3; j+2 < n; j += 3)
                if (p[i] == p[j]) { live = 0; break; }
            if (!live || p[i+1] == 255) continue;
            int value = 256*p[i+1]+p[i+2];
            if (value > best) best = value;
        }
        return best;
    """,
        read_cases([1, 8, 2, 2, 7, 9, 1, 255, 0], [], [1, 255, 0], [2, 1, 9, 2, 1, 4]),
        1801,
    )

    add(
        94,
        "tally_duplicate_tickets",
        "write",
        4,
        ("nested-loops", "buffer-writes", "ordering"),
        """
        unsigned pairs = 0;
        for (size_t i = 0; i+2 < n; i += 3) {
            unsigned prior = 0;
            for (size_t j = 0; j < i; j += 3)
                prior += p[j] == p[i] && p[j+1] == p[i+1];
            p[i+2] = (uint8_t)((x&255u)+prior);
            pairs += prior;
        }
        return pairs;
    """,
        write_cases((8, [1, 2, 0, 1, 2, 0, 1, 4, 0, 1, 2, 7]), (255, [3, 2, 1, 3, 2, 0]), (0, [])),
        3,
        [1, 2, 8, 1, 2, 9, 1, 4, 8, 1, 2, 10],
    )

    add(
        95,
        "walk_catalog_links",
        "read",
        4,
        ("indirect-indexing", "early-exit", "error-contract", "bit-fields"),
        """
        unsigned count = n/2;
        if (!count || count > 32) return -1;
        unsigned id = 0, sum = 0;
        uint32_t seen = 0;
        while (id < count) {
            uint32_t bit = 1u << id;
            if (seen & bit) return -2;
            seen |= bit;
            sum += p[2*id];
            id = p[2*id+1];
            if (id == 255) return sum;
        }
        return -3;
    """,
        read_cases([8, 2, 9, 0, 4, 255], [], [1, 0], [1, 8]),
        12,
    )

    add(
        96,
        "coalesce_adjacent_spans",
        "write",
        4,
        ("ordering", "buffer-writes", "bounds", "loop-state"),
        """
        size_t out = 0;
        for (size_t i = 0; i+1 < n; i += 2) {
            unsigned lo = p[i], hi = p[i+1];
            if (lo > hi) return -(int)(i/2+1);
            if (out && lo >= p[out-2] && lo <= (unsigned)p[out-1]+1) {
                if (hi > p[out-1]) p[out-1] = hi;
            } else { p[out++] = lo; p[out++] = hi; }
        }
        return (int)(out/2);
    """,
        write_cases((0, [1, 3, 4, 8, 12, 13, 7]), (0, [2, 5, 7, 1]), (0, [4, 9, 3, 4]), (1, [])),
        2,
        [1, 8, 12, 13, 12, 13, 7],
    )

    add(
        97,
        "charge_tiered_meter",
        "read",
        4,
        ("bounds", "recurrence", "ordering"),
        """
        if (!n) return -1;
        unsigned usage = p[0], last = 0, bill = 0;
        for (size_t i = 1; i+1 < n; i += 2) {
            unsigned ceiling = p[i], rate = p[i+1];
            if (ceiling <= last) return -2;
            if (usage > last) bill += ((usage < ceiling ? usage : ceiling)-last)*rate;
            last = ceiling;
        }
        if (usage > last) return -3;
        return bill;
    """,
        read_cases([8, 5, 3, 10, 2], [], [1, 0, 0], [6, 3, 4]),
        21,
    )

    add(
        98,
        "assign_first_free_dock",
        "write",
        4,
        ("indirect-indexing", "tie-breaking", "buffer-writes", "early-exit"),
        """
        unsigned available[4] = {0};
        unsigned docks = 1+(x&3u), accepted = 0;
        for (size_t i = 0; i+2 < n; i += 3) {
            unsigned arrival = p[i], duration = p[i+1], k = 0;
            while (k < docks && available[k] > arrival) ++k;
            p[i+2] = k < docks ? k : 255;
            if (k < docks) { available[k] = arrival+duration; ++accepted; }
        }
        return accepted;
    """,
        write_cases((1, [0, 3, 8, 1, 3, 8, 2, 3, 8, 3, 1, 8]), (0, []), (0, [4, 0, 1, 4, 0, 2])),
        3,
        [0, 3, 0, 1, 3, 1, 2, 3, 255, 3, 1, 0],
    )

    add(
        99,
        "paired_cancellation_total",
        "read",
        4,
        ("nested-loops", "ordering", "bit-fields", "state-machine"),
        """
        uint32_t claimed = 0;
        unsigned sum = 0, count = n/2;
        if (count > 32) return -1;
        for (unsigned r = 0; r < count; ++r) {
            if (!(p[2*r]&128u)) continue;
            for (unsigned j = r; j-- > 0;) {
                if ((claimed & (1u<<j)) || (p[2*j]&128u)) continue;
                if (p[2*j] == (p[2*r]&127u) && p[2*j+1] <= p[2*r+1]) {
                    claimed |= 1u<<j; sum += p[2*j+1]; break;
                }
            }
        }
        return sum;
    """,
        read_cases([3, 5, 3, 9, 131, 7, 131, 8], [], [128, 9], [3, 2, 3, 1, 131, 4]),
        5,
    )

    add(
        100,
        "directory_prefix_lookup",
        "read",
        4,
        ("bounds", "indirect-indexing", "ordering", "tie-breaking"),
        """
        if (!n) return -1;
        unsigned key = p[0], longest = 0;
        int value = -1;
        for (size_t i = 1; i+2 < n; i += 3) {
            unsigned bits = p[i];
            if (bits > 8) return -2;
            unsigned mask = (255u << (8-bits)) & 255u;
            if (bits >= longest && ((key^p[i+1])&mask) == 0) {
                longest = bits; value = p[i+2];
            }
        }
        return value;
    """,
        read_cases([165, 0, 0, 1, 4, 160, 8, 4, 167, 9], [], [1, 9, 0, 1], [224, 1, 0, 5]),
        9,
    )

    add(
        101,
        "scatter_register_mask",
        "write",
        4,
        ("bit-fields", "indirect-indexing", "buffer-writes", "error-contract"),
        """
        if (n < 4) return -1;
        unsigned flips = 0;
        for (size_t i = 4; i+2 < n; i += 3) {
            unsigned slot = p[i], mask = p[i+1], bits = p[i+2];
            if (slot >= 4) return -(int)i;
            unsigned next = (p[slot] & ~mask) | (bits & mask);
            flips += next != p[slot];
            p[slot] = next;
        }
        return flips;
    """,
        write_cases((0, [7, 8, 2, 1, 1, 15, 5, 0, 3, 0]), (0, [1, 2, 3]), (8, [0, 0, 0, 0, 4, 0, 1])),
        2,
        [4, 5, 2, 1, 1, 15, 5, 0, 3, 0],
    )

    add(
        102,
        "fit_aligned_sections",
        "read",
        4,
        ("bit-fields", "rounding", "recurrence", "error-contract"),
        """
        if (!n) return -1;
        unsigned pos = 0, padding = 0;
        for (size_t i = 1; i+1 < n; i += 2) {
            unsigned align = 1u << (p[i]&7u);
            unsigned skip = (0u-pos)&(align-1);
            pos += skip+p[i+1]; padding += skip;
            if (pos > p[0]) return -(int)(i+1);
        }
        return (int)(256*padding+pos);
    """,
        read_cases([20, 0, 3, 2, 5], [], [2, 1, 3], [0]),
        265,
    )

    add(
        103,
        "spiral_read_spools",
        "write",
        5,
        ("bounds", "indirect-indexing", "buffer-writes", "error-contract"),
        """
        if (n > 64) return -1;
        uint8_t start[64], size[64], result[64];
        unsigned records = 0, longest = 0;
        for (size_t i = 0; i < n;) {
            unsigned width = p[i++];
            if (width > n-i) return -2;
            start[records] = i; size[records++] = width;
            if (width > longest) longest = width;
            i += width;
        }
        unsigned used = 0;
        for (unsigned layer = 0; layer < longest; ++layer) {
            unsigned rec = ((x%records)+layer)%records;
            for (unsigned j = 0; j < records; ++j) {
                if (layer < size[rec]) result[used++] = p[start[rec]+layer];
                if (++rec == records) rec = 0;
            }
        }
        for (unsigned i = 0; i < used; ++i) p[i] = result[i];
        return used;
    """,
        write_cases((0, [2, 7, 8, 1, 9, 3, 6, 5, 4]), (4, [0, 0]), (2, [1, 5, 2, 4]), (7, [])),
        6,
        [7, 9, 6, 5, 8, 4, 6, 5, 4],
    )

    add(
        104,
        "repair_parent_depths",
        "write",
        5,
        ("indirect-indexing", "state-machine", "buffer-writes", "error-contract"),
        """
        size_t count = n/2;
        if (count > 32) return -1;
        uint8_t depth[32], path[32];
        unsigned highest = 0;
        for (size_t r = 0; r < count; ++r) depth[r] = 255;
        for (unsigned r = 0; r < count; ++r) {
            unsigned j = r, length = 0;
            uint32_t seen = 0;
            while (j != 255) {
                if (j >= count || (seen & (1u<<j))) return -(int)(r+1);
                if (depth[j] != 255) break;
                seen |= 1u<<j; path[length++] = j;
                j = p[2*j];
            }
            unsigned level = j == 255 ? 0 : (unsigned)depth[j]+1;
            while (length) depth[path[--length]] = level++;
            if (depth[r] > highest) highest = depth[r];
        }
        for (size_t r = 0; r < count; ++r) p[2*r+1] = depth[r];
        return highest;
    """,
        write_cases((0, [2, 8, 255, 8, 1, 8]), (0, [1, 9, 0, 8]), (0, [255, 8, 7, 3]), (0, [])),
        2,
        [2, 2, 255, 0, 1, 1],
    )

    add(
        105,
        "net_winning_account",
        "read",
        5,
        ("nested-loops", "ordering", "signedness", "tie-breaking"),
        """
        if (!n || n > 64) return -1;
        uint8_t ids[22];
        int net[22];
        unsigned used = 0;
        for (size_t i = 0; i+2 < n; i += 3) {
            unsigned k = 0;
            while (k < used && ids[k] != p[i]) ++k;
            if (k == used) { ids[k] = p[i]; net[k] = 0; ++used; }
            net[k] += (int)p[i+1]-(int)p[i+2];
        }
        if (!used) return -1;
        unsigned b = 0;
        for (unsigned k = 1; k < used; ++k)
            if (net[k] > net[b] || (net[k] == net[b] && ids[k] < ids[b])) b = k;
        unsigned first_positive = 255;
        int running = 0;
        for (size_t i = 0; i+2 < n; i += 3) {
            if (p[i] != ids[b]) continue;
            running += (int)p[i+1]-(int)p[i+2];
            if (running > 0) { first_positive = i/3; break; }
        }
        return (int)(256*ids[b]+first_positive);
    """,
        read_cases([4, 0, 5, 7, 3, 0, 4, 9, 0], [], [2, 1, 1, 1, 0, 0], [1, 2]),
        1026,
    )

    add(
        106,
        "compact_approved_orders",
        "write",
        5,
        ("indirect-indexing", "buffer-writes", "ordering", "error-contract"),
        """
        if (n > 64) return -1;
        unsigned spent[8] = {0}, rejected = 0;
        for (size_t i = 0; i+1 < n; i += 2) {
            unsigned id = p[i];
            if (id >= 8) return -2;
            spent[id] += p[i+1];
        }
        for (unsigned k = 0; k < 8; ++k)
            if (spent[k] > (x&255u)) rejected |= 1u<<k;
        unsigned out = 0;
        for (size_t i = 0; i+1 < n; i += 2) {
            if (rejected & (1u<<p[i])) continue;
            p[out++] = p[i]; p[out++] = p[i+1];
        }
        return (int)(256*rejected+out/2);
    """,
        write_cases((8, [1, 5, 2, 8, 1, 4, 3, 1]), (0, [8, 0]), (0, []), (255, [7, 255])),
        514,
        [2, 8, 3, 1, 1, 4, 3, 1],
    )

    add(
        107,
        "unpack_nested_case_orders",
        "write",
        5,
        ("state-machine", "indirect-indexing", "saturation", "buffer-writes"),
        """
        if (n < 8 || n > 64) return -1;
        unsigned bins[8] = {0}, factor = 1+(x&7u), depth = 0;
        uint8_t saved[64];
        for (size_t i = 0; i < n;) {
            unsigned op = p[i++];
            if (op < 8) {
                if (i == n) return -2;
                bins[op] += factor*p[i++];
            } else if ((op>>6) == 1) {
                saved[depth++] = factor;
                factor *= 1+(op&63u);
                if (factor > 255) factor = 255;
            } else if (op == 128 && depth) factor = saved[--depth];
            else return -3;
        }
        if (depth) return -4;
        unsigned total = 0;
        for (unsigned k = 0; k < 8; ++k) {
            total += bins[k];
            p[k] = bins[k] > 255 ? 255 : bins[k];
        }
        return total;
    """,
        write_cases((0, [65, 0, 3, 66, 1, 4, 128, 128]), (7, [0, 255] * 4), (1, [64] * 8), (0, [128] * 8), (0, [])),
        30,
        [6, 24, 0, 0, 0, 0, 0, 0],
    )

    add(
        108,
        "spool_minimum_batches",
        "write",
        5,
        ("recurrence", "bounds", "tie-breaking", "buffer-writes"),
        """
        unsigned count = n/2, cap = x&255u;
        if (count > 32) return -1;
        uint16_t cost[33];
        uint8_t prev[33];
        cost[0] = 0;
        for (unsigned end = 1; end <= count; ++end) {
            unsigned length = 0, peak = 0, best = 65535;
            for (unsigned j = end; j-- > 0;) {
                length += p[2*j];
                if (length > cap) break;
                if (p[2*j+1] > peak) peak = p[2*j+1];
                unsigned value = cost[j]+peak+1;
                if (value <= best) { best = value; prev[end] = j; }
            }
            if (best == 65535) return -2;
            cost[end] = best;
        }
        unsigned end = count;
        while (end) {
            unsigned start = prev[end];
            for (unsigned j = start; j < end; ++j) p[2*j+1] = (j == start);
            end = start;
        }
        return cost[count];
    """,
        write_cases((5, [2, 4, 3, 8, 1, 1]), (1, [2, 1]), (0, []), (3, [1, 0, 1, 0, 1, 0])),
        11,
        [2, 1, 3, 0, 1, 1],
    )

    add(
        109,
        "merge_change_streams",
        "write",
        5,
        ("ordering", "state-machine", "buffer-writes", "bounds"),
        """
        if (!n || n > 64) return -1;
        unsigned split = p[0], records = (n-1)/2;
        if (split > records) return -2;
        for (unsigned i = 1; i < records; ++i)
            if (i != split && p[1+2*i] < p[2*i-1]) return -3;
        uint8_t merged[64];
        unsigned a = 0, b = split, out = 0, va = 0, vb = 0;
        while (a < split || b < records) {
            unsigned t = a < split ? p[1+2*a] : 256;
            if (b < records && p[1+2*b] < t) t = p[1+2*b];
            while (a < split && p[1+2*a] == t) { va = p[2+2*a]; ++a; }
            while (b < records && p[1+2*b] == t) { vb = p[2+2*b]; ++b; }
            merged[out++] = t;
            merged[out++] = va ^ vb;
        }
        for (unsigned j = 0; j < out; ++j) p[1+j] = merged[j];
        p[0] = out/2;
        return out/2;
    """,
        write_cases((0, [2, 1, 4, 3, 8, 2, 3, 3, 1]), (0, [2, 2, 0]), (0, [2, 3, 1, 2, 0]), (0, [])),
        3,
        [3, 1, 4, 2, 7, 3, 9, 3, 1],
    )

    add(
        110,
        "select_tight_quorum",
        "write",
        5,
        ("nested-loops", "ordering", "tie-breaking", "buffer-writes"),
        """
        unsigned need = 1+(x&15u), best = 256, left = 0, right = 0;
        for (size_t i = 0; i+1 < n; i += 2) {
            for (size_t j = 0; j+1 < n; j += 2) {
                unsigned a = p[i], b = p[j];
                if (a > b || b-a > best) continue;
                unsigned mass = 0;
                for (size_t k = 0; k+1 < n; k += 2)
                    if (a <= p[k] && p[k] <= b) mass += p[k+1];
                if (mass >= need && (b-a < best || a < left)) {
                    best = b-a; left = a; right = b;
                }
            }
        }
        if (best == 256) return -1;
        for (size_t i = 0; i+1 < n; i += 2)
            p[i+1] = (left <= p[i] && p[i] <= right) ? 255 : 0;
        return (int)(256*left+right);
    """,
        write_cases((4, [1, 2, 4, 3, 5, 2, 7, 3]), (15, [4, 1]), (2, [4, 3, 2, 3]), (0, [])),
        1029,
        [1, 0, 4, 255, 5, 255, 7, 0],
    )

    return rows
