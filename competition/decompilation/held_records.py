"""Fresh held-out tasks on event histories, records and text."""

from corpus import Item, read_cases, write_cases


def items() -> list[Item]:
    return [
        Item(
            "t28",
            "serpentine_seat_label",
            "records",
            "read",
            r"""
            if (n < 2 || p[0] < 'A' || p[0] > 'H' || p[1] < '1' || p[1] > '8') return -1;
            unsigned row = p[0] - 'A', col = p[1] - '1';
            return (int)(8 * row + ((row & 1) ? 7 - col : col));
            """,
            read_cases(b"", b"A", b"A1", b"B1", b"B8", b"H8", b"I2", b"A9", b"C3x"),
            alphabet=b"ABCH129",
            stage=1,
            skills=("bounds", "error-contract", "ordering"),
        ),
        Item(
            "t29",
            "trailing_rehearsal_take",
            "text",
            "read",
            r"""
            unsigned value = 0, place = 1;
            while (n && p[n-1] >= '0' && p[n-1] <= '9') {
                value += (p[--n] - '0') * place;
                if (value > 999) return 999;
                if (place < 1000) place *= 10;
            }
            return (int)value;
            """,
            read_cases(b"", b"Take", b"0013", b"999", b"0001000", b"07A2", b"45-"),
            alphabet=b"T02979",
            stage=2,
            skills=("loop-state", "bounds", "saturation"),
        ),
        Item(
            "t30",
            "simultaneous_button_edges",
            "state-machines",
            "read",
            r"""
            unsigned previous = 0, count = 0;
            for (size_t i = 0; i < n; ++i) {
                unsigned down = p[i] & 3u;
                if ((down & ~previous) == 3u) ++count;
                previous = down;
            }
            return (int)count;
            """,
            read_cases(b"", [3], [1, 3], [0, 3, 3, 0, 7], [3, 1, 3, 2, 3], [252, 255]),
            alphabet=b"",
            stage=2,
            skills=("bit-fields", "loop-state", "state-machine"),
        ),
        Item(
            "t31",
            "ditto_field_fill",
            "text",
            "write",
            r"""
            uint8_t last = (uint8_t)x;
            unsigned copies = 0;
            for (size_t i = 0; i < n; ++i) {
                if (p[i] == '|') last = (uint8_t)x;
                else if (p[i] == '~') { p[i] = last; ++copies; }
                else last = p[i];
            }
            return (int)copies;
            """,
            write_cases((0, b""), (65, b"~~B~|~"), (0, b"~|"), (126, b"a~~"), (97, b"||")),
            alphabet=b"Aq~|",
            stage=2,
            skills=("state-machine", "buffer-writes"),
        ),
        Item(
            "t32",
            "drying_rack_events",
            "state-machines",
            "read",
            r"""
            unsigned occupied = 0, on = 0, peak = 0;
            for (size_t i = 0; i < n; ++i) {
                unsigned pin = 1u << (p[i] & 7);
                if (p[i] & 8) {
                    if (!(occupied & pin)) return -(int)i - 1;
                    occupied ^= pin; --on;
                } else {
                    if (occupied & pin) return -(int)i - 101;
                    occupied |= pin;
                    if (++on > peak) peak = on;
                }
            }
            return (int)(occupied + 256 * peak);
            """,
            read_cases(b"", [8], [7, 7], [0, 1, 8, 9], [15], [1, 2, 9, 3, 10], [0, 1, 2, 3, 4, 5, 6, 7]),
            alphabet=b"",
            stage=3,
            skills=("bit-fields", "state-machine", "error-contract", "packed-output"),
        ),
        Item(
            "t33",
            "soft_hyphen_word_extent",
            "text",
            "read",
            r"""
            unsigned run = 0, best = 0;
            for (size_t i = 0; i < n; ++i) {
                unsigned c = p[i] | 32u;
                if (c >= 'a' && c <= 'z') {
                    if (++run > best) best = run;
                } else if (run && p[i] == '-' && i+2 < n && p[i+1] == '\n' &&
                           (p[i+2] | 32u) >= 'a' && (p[i+2] | 32u) <= 'z') {
                    ++i;
                } else run = 0;
            }
            return (int)best;
            """,
            read_cases(b"", b"a-\nbc!", b"ab-\n", b"---", b"-\naa-\nB-\nc", b"abc 22"),
            alphabet=b"ABq-\n 2",
            stage=3,
            skills=("bounds", "loop-state", "early-exit"),
        ),
        Item(
            "t34",
            "jury_ballot_window",
            "records",
            "read",
            r"""
            unsigned marks[4] = {0}, closed = 0, discarded = 0;
            for (size_t i = 0; i < n; ++i) {
                unsigned lane = p[i] & 3u, op = (p[i] >> 2) & 3;
                if (op == 3) closed |= 1u << lane;
                else if (closed & (1u << lane)) ++discarded;
                else if (op == 2) marks[lane] = 0;
                else marks[lane] += 1 + op;
            }
            unsigned win = 0;
            for (unsigned j = 1; j < 4; ++j)
                if (marks[j] >= marks[win]) win = j;
            return (int)(win + 4 * marks[win] + 1024 * discarded);
            """,
            read_cases(b"", [0, 1, 2], [0, 4, 12, 0], [1, 5, 9], [3, 15, 7, 7], [12, 13, 14, 15, 3]),
            alphabet=b"",
            stage=3,
            skills=("state-machine", "indirect-indexing", "packed-output"),
        ),
        Item(
            "t35",
            "winding_carriage",
            "state-machines",
            "read",
            r"""
            int pos = 4, dir = 1, hits = 0, brake = 0;
            for (size_t i = 0; i < n; ++i) {
                unsigned c = p[i] & 15u;
                if (c == 15) brake = !brake;
                else if (c == 14) dir = -dir;
                else if (!brake) {
                    int next = pos + dir * (int)(c + 1);
                    if (next > 15 || next < 0) {
                        ++hits; dir = -dir; next = next < 0 ? 0 : 15;
                    }
                    pos = next;
                }
            }
            return pos + hits * 16 + brake * 2048 + (dir < 0 ? 4096 : 0);
            """,
            read_cases(b"", [14, 4], [15, 13, 15, 10], [13, 13, 13], [10, 0, 0], [15, 14, 15, 3]),
            alphabet=b"",
            stage=3,
            skills=("state-machine", "saturation", "packed-output"),
        ),
        Item(
            "t36",
            "outline_auto_numbers",
            "text",
            "write",
            r"""
            unsigned line = 1, ordinal = x % 10, changes = 0;
            for (size_t i = 0; i < n; ++i) {
                if (p[i] == '\n') line = 1;
                else if (line && (p[i] == ' ' || p[i] == '\t')) continue;
                else {
                    if (line && p[i] == '#') {
                        p[i] = (uint8_t)('0' + ordinal);
                        ordinal = (ordinal + 1) % 10; ++changes;
                    } else if (line && p[i] == '!') ordinal = 0;
                    line = 0;
                }
            }
            return (int)changes;
            """,
            write_cases((0, b""), (9, b" #a\n##\n\t!\n #"), (0, b"\n # #"), (3, b"!#"), (22, b"\t\t")),
            alphabet=b"# !\ta\n",
            stage=3,
            skills=("state-machine", "bounds", "buffer-writes"),
        ),
        Item(
            "t37",
            "recent_tool_ribbon",
            "state-machines",
            "write",
            r"""
            uint8_t order[8];
            for (unsigned j = 0; j < 8; ++j) order[j] = (uint8_t)((j+x) & 7u);
            int cost = 0;
            for (size_t i = 0; i < n; ++i) {
                unsigned tool = p[i] & 7u, rank = 0;
                while (order[rank] != tool) ++rank;
                cost += (int)rank;
                p[i] = (uint8_t)rank;
                for (unsigned j = rank; j; --j) order[j] = order[j-1];
                order[0] = (uint8_t)tool;
            }
            return cost;
            """,
            write_cases((0, b""), (0, [7, 7, 0, 7]), (3, [3, 2, 3]), (255, [7, 0, 7]), (0, [0, 1, 2, 3, 4, 5, 6, 7])),
            alphabet=b"",
            stage=4,
            skills=("indirect-indexing", "nested-loops", "buffer-writes", "loop-state"),
        ),
        Item(
            "t38",
            "rarest_caption_word",
            "text",
            "read",
            r"""
            size_t best = n, width = n+1;
            for (size_t i = 0; i < n;) {
                if (p[i] == ' ') { ++i; continue; }
                size_t a = i;
                while (i < n && p[i] != ' ') ++i;
                size_t len = i-a;
                if (len > width) continue;
                int unique = 1;
                for (size_t j = 0; j < n;) {
                    if (p[j] == ' ') { ++j; continue; }
                    size_t b = j;
                    while (j < n && p[j] != ' ') ++j;
                    if (b == a || j-b != len) continue;
                    size_t k = 0;
                    while (k < len && p[a+k] == p[b+k]) ++k;
                    if (k == len) { unique = 0; break; }
                }
                if (unique) { best = a; width = len; }
            }
            return best == n ? -1 : (int)(best + 128 * width);
            """,
            read_cases(b"", b"a a", b" a bb c ", b"xx a xx", b"AA aa", b"   ", b"abc"),
            alphabet=b"aab c ",
            stage=4,
            skills=("nested-loops", "ordering", "tie-breaking", "packed-output"),
        ),
        Item(
            "t39",
            "three_frame_pin_score",
            "records",
            "read",
            r"""
            size_t at = 0;
            int total = 0;
            for (unsigned frame = 0; frame < 3; ++frame) {
                if (at >= n || p[at] > 10) return -(int)at - 1;
                unsigned first = p[at++];
                if (first == 10) {
                    if (n-at < 2 || p[at] > 10 || p[at+1] > 10) return -(int)at - 101;
                    total += (int)(10+p[at]+p[at+1]);
                } else {
                    if (at >= n || first+p[at] > 10u) return -(int)at - 1;
                    unsigned pins = first + p[at++];
                    total += (int)pins;
                    if (pins == 10) {
                        if (at >= n || p[at] > 10) return -(int)at - 101;
                        total += p[at];
                    }
                }
            }
            return total;
            """,
            read_cases(
                b"", [10, 10, 10, 10, 10], [0, 0, 0, 0, 0, 0], [4, 6, 2, 3, 8, 2, 9], [10], [8, 3], [1, 2, 3, 4, 10, 0]
            ),
            alphabet=b"\x00\x01\x02\x03\x04\x05\x06\x07\x08\t\n",
            stage=4,
            skills=("bounds", "error-contract", "indirect-indexing", "loop-state"),
        ),
        Item(
            "t40",
            "shift_overlap_clock",
            "records",
            "read",
            r"""
            if (n % 3) return -1;
            unsigned best = 0, earliest = 0, area = 0;
            for (unsigned time = 0; time < 32; ++time) {
                unsigned people = 0;
                for (size_t i = 0; i < n; i += 3) {
                    unsigned start = p[i] & 31u, end = p[i+1] & 31u;
                    int active = start > end ? (time >= start || time < end)
                                             : (time >= start && time < end);
                    if (active) people |= 1u << (p[i+2] & 7u);
                }
                unsigned count = 0;
                while (people) { people &= people-1; ++count; }
                area += count;
                if (count > best) { best = count; earliest = time; }
            }
            return (int)(best + 16 * earliest + 512 * area);
            """,
            read_cases(b"", [2], [31, 1, 0], [0, 2, 1, 1, 3, 2], [2, 2, 0], [1, 5, 3, 3, 6, 3]),
            alphabet=b"",
            stage=4,
            skills=("ordering", "indirect-indexing", "tie-breaking", "nested-loops"),
        ),
        Item(
            "t41",
            "last_revision_archive",
            "records",
            "write",
            r"""
            if (n % 2) return -1;
            size_t w = 0;
            unsigned ignored = 0;
            for (size_t i = 0; i < n; i += 2) {
                size_t later = i+2;
                while (later < n && p[later] != p[i]) later += 2;
                if (later < n || p[i+1] == 255) { ++ignored; continue; }
                p[w++] = p[i];
                p[w++] = (uint8_t)(p[i+1] ^ (x & 255));
            }
            return (int)(w + 128 * ignored);
            """,
            write_cases((0, b""), (0, [1, 2, 2, 4, 1, 3]), (1, [1, 9, 1, 255]), (0, [1]), (255, [1, 255, 2, 4, 3, 7])),
            alphabet=b"",
            stage=4,
            skills=("nested-loops", "buffer-writes", "ordering", "packed-output"),
        ),
        Item(
            "t42",
            "bidirectional_tape_mix",
            "state-machines",
            "read",
            r"""
            uint8_t bands[8] = {0};
            unsigned head = 0, cursor = 4, energy = 0;
            for (size_t i = 0; i < n; ++i) {
                unsigned op = p[i] >> 6, v = p[i] & 63u;
                if (!op) head = (head + v) & 7;
                else if (op == 1) cursor = (cursor - v) & 7;
                else if (op == 2) {
                    uint8_t old = bands[head];
                    bands[head] = (uint8_t)(bands[cursor]+v);
                    bands[cursor] = old;
                } else {
                    bands[head] ^= (uint8_t)v;
                    energy += bands[head] ^ bands[cursor];
                }
            }
            return (int)(energy + 65536u * bands[head]);
            """,
            read_cases(b"", [192, 255], [132, 192], [68, 129, 194], [4, 129, 193, 68, 200], [2, 63, 128, 66]),
            alphabet=b"",
            stage=4,
            skills=("state-machine", "indirect-indexing", "recurrence", "packed-output"),
        ),
        Item(
            "t43",
            "column_consensus",
            "text",
            "read",
            r"""
            unsigned count[8][4] = {{0}};
            unsigned col = 0;
            for (size_t i = 0; i < n; ++i) {
                if (p[i] == '\n') { col = 0; continue; }
                if (col < 8 && p[i] >= 'a' && p[i] <= 'd') ++count[col][p[i]-'a'];
                ++col;
            }
            unsigned code = 0;
            for (unsigned j = 0; j < 8; ++j) {
                unsigned best = 0;
                for (unsigned v = 1; v < 4; ++v) if (count[j][v] > count[j][best]) best = v;
                code |= best << (j*2);
            }
            return (int)code;
            """,
            read_cases(b"", b"cd\nab", b"bb\na\nb", b"ddddddddX\n", b"  a\n  d", b"x"),
            alphabet=b"abcdx\n",
            stage=4,
            skills=("indirect-indexing", "nested-loops", "tie-breaking", "packed-output"),
        ),
        Item(
            "t44",
            "lighting_history_fork",
            "state-machines",
            "read",
            r"""
            uint8_t history[65];
            unsigned end = 0, pos = 0, lost = 0;
            history[0] = 0;
            for (size_t i = 0; i < n && i < 64; ++i) {
                unsigned op = p[i] >> 6, v = (p[i] & 63u) + 1;
                if (op == 0 || op == 1) {
                    lost += end-pos;
                    unsigned prior = history[pos];
                    history[++pos] = (uint8_t)(op ? (prior ^ v) : (prior + v));
                    end = pos;
                } else if (op == 2) pos = v > pos ? 0 : pos-v;
                else pos = v > end-pos ? end : pos+v;
            }
            return (int)(history[pos] + 256 * pos + 32768 * lost);
            """,
            read_cases(b"", [0, 0, 128, 64, 192], [128, 192], [1, 2, 129, 192], [63, 63, 63, 63, 128, 0]),
            alphabet=b"",
            stage=4,
            skills=("state-machine", "recurrence", "indirect-indexing", "bounds"),
        ),
        Item(
            "t45",
            "rhyme_gap_pair",
            "text",
            "read",
            r"""
            size_t matches = 0, first = 0, second = 0;
            for (size_t a = 0; a < n;) {
                if (p[a] == '/') { ++a; continue; }
                size_t ea = a;
                while (ea < n && p[ea] != '/') ++ea;
                for (size_t b = ea; b < n;) {
                    if (p[b] == '/') { ++b; continue; }
                    size_t eb = b;
                    while (eb < n && p[eb] != '/') ++eb;
                    size_t k = 0;
                    while (k < ea-a && k < eb-b && p[ea-1-k] == p[eb-1-k]) ++k;
                    if (k > matches || (k && k == matches && b-a < second-first)) {
                        matches = k; first = a; second = b;
                    }
                    b = eb;
                }
                a = ea;
            }
            return matches ? (int)(matches + 128*first + 16384*second) : -1;
            """,
            read_cases(b"", b"a/ba/ca", b"a/b/c", b"/aaa/aaa/", b"at/cat/mat", b"x/yx/x"),
            alphabet=b"abc///",
            stage=4,
            skills=("nested-loops", "tie-breaking", "bounds", "packed-output"),
        ),
        Item(
            "t46",
            "deferred_ledger_clearing",
            "records",
            "read",
            r"""
            if (n > 64 || n % 2) return -1;
            uint8_t settled[32] = {0};
            unsigned balance[4] = {12, 5, 3, 0}, pending = (unsigned)n/2;
            for (;;) {
                unsigned old = pending;
                for (unsigned i = 0; i < n/2; ++i) {
                    unsigned from = p[2*i] & 3, to = (p[2*i] >> 2) & 3;
                    unsigned amount = 1 + (p[2*i+1] & 15);
                    if (!settled[i] && balance[from] >= amount) {
                        balance[from] -= amount; balance[to] += amount;
                        settled[i] = 1; --pending;
                    }
                }
                if (old == pending) break;
            }
            unsigned richest = 0;
            for (unsigned i = 1; i < 4; ++i) if (balance[i] >= balance[richest]) richest = i;
            return (int)(richest + 4 * balance[richest] + 128 * pending);
            """,
            read_cases(b"", [9, 8, 4, 8], [3, 15, 7, 15], [0, 11], [1], [12, 9, 7, 7, 14, 5], [4, 4, 9, 4]),
            alphabet=b"",
            stage=5,
            skills=("recurrence", "indirect-indexing", "nested-loops", "tie-breaking"),
        ),
        Item(
            "t47",
            "caption_line_break_marks",
            "text",
            "write",
            r"""
            if (n > 64) return -1;
            unsigned offset[64], length[64], words = 0, width = 3+(x & 15u);
            for (unsigned i = 0; i < n;) {
                if (p[i] == ' ') { ++i; continue; }
                unsigned start = i;
                while (i < n && p[i] != ' ') ++i;
                if (i-start > width) return -(int)start - 1;
                offset[words] = start; length[words++] = i-start;
            }
            unsigned penalty[65], next[64];
            penalty[words] = 0;
            for (unsigned i = words; i-- > 0;) {
                unsigned used = 0, best = 0x7fffffffu;
                for (unsigned j = i; j < words; ++j) {
                    used += length[j] + (j != i);
                    if (used > width) break;
                    unsigned slack = width-used;
                    unsigned cost = (j+1 == words ? 0 : slack*slack) + penalty[j+1];
                    if (cost <= best) { best = cost; next[i] = j+1; }
                }
                penalty[i] = best;
            }
            for (unsigned i = 0; i < words; i = next[i]) p[offset[i]] |= 128;
            return (int)penalty[0];
            """,
            write_cases(
                (0, b""), (0, b"a b cc d"), (1, b"a  b cd e"), (0, b"  wide"), (2, b"     "), (3, b"AA BB C D EEE")
            ),
            alphabet=b"aB  c",
            stage=5,
            skills=("recurrence", "nested-loops", "tie-breaking", "buffer-writes"),
        ),
        Item(
            "t48",
            "dance_card_proposals",
            "records",
            "read",
            r"""
            if (n < 8) return -1;
            unsigned roster[4] = {4,4,4,4}, tries[4] = {0}, matched = 0;
            for (;;) {
                unsigned d = 0;
                while (d < 4 && ((matched & (1u << d)) || tries[d] == 4)) ++d;
                if (d == 4) break;
                unsigned step = (p[d] & 4) ? 3 : 1;
                unsigned host = (p[d] + step * tries[d]++) & 3;
                unsigned old = roster[host];
                unsigned priority = p[4+host] & 3u;
                if (old == 4 || ((d-priority) & 3) < ((old-priority) & 3)) {
                    if (old < 4) matched &= ~(1u << old);
                    roster[host] = d; matched |= 1u << d;
                }
            }
            unsigned packed = 0, offers = 0;
            for (unsigned j = 0; j < 4; ++j) {
                packed |= roster[j] << (2*j); offers += tries[j];
            }
            return (int)(packed + 256*offers);
            """,
            read_cases(
                b"",
                [0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0],
                [0, 1, 2, 3, 0, 0, 0, 0],
                [4, 0, 4, 0, 3, 2, 1, 0],
                [3, 3, 3, 3, 2, 3, 0, 1],
            ),
            alphabet=b"",
            stage=5,
            skills=("indirect-indexing", "recurrence", "tie-breaking", "nested-loops"),
        ),
        Item(
            "t49",
            "tour_route_mutual_group",
            "records",
            "read",
            r"""
            unsigned reach[8], weight[8] = {0};
            for (unsigned j = 0; j < 8; ++j) reach[j] = 1u << j;
            for (size_t i = 0; i < n; ++i) {
                unsigned a = p[i] & 7u, b = (p[i] >> 3) & 7u;
                reach[a] |= 1u << b; weight[b] += 1 + (p[i] >> 6);
            }
            for (unsigned k = 0; k < 8; ++k)
                for (unsigned i = 0; i < 8; ++i)
                    if (reach[i] & (1u << k)) reach[i] |= reach[k];
            unsigned winner = 0, high = 0, members = 0;
            for (unsigned i = 0; i < 8; ++i) {
                unsigned score = 0, mask = 0;
                for (unsigned j = 0; j < 8; ++j)
                    if ((reach[i] & (1u << j)) && (reach[j] & (1u << i))) {
                        score += weight[j]; mask |= 1u << j;
                    }
                if (i == 0 || score > high) { high = score; winner = i; members = mask; }
            }
            return (int)(winner + 8 * members + 2048 * high);
            """,
            read_cases(b"", [8, 17, 2], [8, 17], [200, 1, 7], [9, 18, 27], [7, 56, 7, 7, 56]),
            alphabet=b"",
            stage=5,
            skills=("nested-loops", "indirect-indexing", "tie-breaking", "bit-fields"),
        ),
        Item(
            "t50",
            "reseeded_club_knockout",
            "state-machines",
            "read",
            r"""
            if (n < 8) return -1;
            unsigned score[8], id[8];
            for (unsigned i = 0; i < 8; ++i) { score[i] = p[i]; id[i] = i; }
            unsigned runner = 0;
            for (unsigned left = 8; left > 1; left /= 2) {
                for (unsigned i = 1; i < left; ++i) {
                    unsigned j = i, v = id[i];
                    while (j && (score[id[j-1]] < score[v] ||
                                 (score[id[j-1]] == score[v] && id[j-1] > v))) {
                        id[j] = id[j-1]; --j;
                    }
                    id[j] = v;
                }
                for (unsigned i = 0; i < left/2; ++i) {
                    unsigned a = id[i], b = id[left-1-i];
                    unsigned bonus = n > 8 ? p[8+(a+b+left)%(n-8)] & 31u : 0;
                    unsigned win = score[a] >= score[b]+bonus ? a : b;
                    runner = win == a ? b : a;
                    score[win] = (score[win] + score[runner]) / 2 + 1;
                    id[i] = win;
                }
            }
            return (int)(id[0] + 8 * runner + 64 * score[id[0]]);
            """,
            read_cases(
                b"",
                [3, 3, 3, 3, 3, 3, 3],
                [0, 0, 0, 0, 0, 0, 0, 0],
                [0, 1, 2, 3, 4, 5, 6, 7],
                [12, 19, 5, 7, 3, 22, 1, 4, 31],
                [8, 8, 8, 8, 8, 8, 8, 8, 1, 2, 3, 4],
            ),
            alphabet=b"",
            stage=5,
            skills=("ordering", "nested-loops", "recurrence", "tie-breaking"),
        ),
        Item(
            "t51",
            "mirrored_chorus_window",
            "text",
            "read",
            r"""
            if (n > 64) return -1;
            uint8_t letter[64], source[64];
            unsigned used = 0;
            for (unsigned i = 0; i < n; ++i) {
                unsigned c = p[i] | 32u;
                if (c >= 'a' && c <= 'z') { letter[used] = (uint8_t)c; source[used++] = (uint8_t)i; }
            }
            unsigned best = 0, at = 0, span = 0;
            for (unsigned i = 0; i < used; ++i) {
                for (unsigned j = i+1; j < used; ++j) {
                    unsigned mismatch = 0, len = j-i+1;
                    for (unsigned k = 0; k < len/2 && mismatch <= 1; ++k)
                        mismatch += letter[i+k] != letter[j-k];
                    if (mismatch != 1) continue;
                    unsigned physical = source[j]-source[i]+1;
                    if (len > best || (len == best && physical < span)) {
                        best = len; span = physical; at = source[i];
                    }
                }
            }
            return best ? (int)(at + 128 * best + 16384 * span) : -1;
            """,
            read_cases(b"", b"---", b"A!!b", b"aa", b"aba", b"A-b-c-D-c-a", b"aaab  BA"),
            alphabet=b"aAbc  -",
            stage=5,
            skills=("nested-loops", "indirect-indexing", "tie-breaking", "packed-output"),
        ),
        Item(
            "t52",
            "lamp_feedback_orbit",
            "state-machines",
            "read",
            r"""
            if (n < 5) return -1;
            uint8_t seen[16] = {0};
            unsigned state = p[0] & 15u, elapsed = 0;
            while (!seen[state]) {
                seen[state] = (uint8_t)(++elapsed);
                unsigned next = 0;
                for (unsigned j = 0; j < 4; ++j) {
                    unsigned taps = p[j+1], bits = state & taps & 15u;
                    unsigned parity = (taps >> 4) & 1u;
                    while (bits) { parity ^= 1; bits &= bits-1; }
                    next |= parity << j;
                }
                state = next;
            }
            unsigned start = seen[state] - 1u, period = elapsed-start;
            unsigned visited = 0;
            for (unsigned j = 0; j < 16; ++j)
                if (seen[j] > start) visited |= 1u << j;
            return (int)(start + 32*period + 1024*visited);
            """,
            read_cases(b"", [5, 1, 2, 4, 8], [15, 0, 0, 0, 0], [0, 17, 2, 4, 8], [10, 3, 6, 12, 9], [0, 0, 0, 0]),
            alphabet=b"",
            stage=5,
            skills=("recurrence", "indirect-indexing", "loop-state", "bit-fields"),
        ),
        Item(
            "t53",
            "dress_rehearsal_merge",
            "records",
            "write",
            r"""
            if (!n || n > 64) return -1;
            unsigned k = 1 + (p[0] & 7u);
            if (n < 1+k) return -2;
            unsigned cost[8][8] = {{0}}, split[8][8] = {{0}}, prefix[9] = {0};
            for (unsigned i = 0; i < k; ++i) prefix[i+1] = prefix[i] + p[1+i];
            for (unsigned len = 2; len <= k; ++len) {
                for (unsigned a = 0; a+len <= k; ++a) {
                    unsigned b = a+len-1, best = 0x7fffffffu;
                    for (unsigned m = a; m < b; ++m) {
                        unsigned total = cost[a][m]+cost[m+1][b]+prefix[b+1]-prefix[a];
                        if (total <= best) { best = total; split[a][b] = m; }
                    }
                    cost[a][b] = best;
                }
            }
            unsigned lo[8], hi[8], depth[8], top = 1;
            lo[0] = 0; hi[0] = k-1; depth[0] = x & 15;
            while (top) {
                --top;
                unsigned a = lo[top], b = hi[top], d = depth[top];
                if (a == b) p[1+a] = (uint8_t)d;
                else {
                    unsigned m = split[a][b];
                    lo[top] = a; hi[top] = m; depth[top++] = d+1;
                    lo[top] = m+1; hi[top] = b; depth[top++] = d+1;
                }
            }
            return (int)cost[0][k-1];
            """,
            write_cases(
                (0, b""), (0, [2, 1, 1, 1]), (7, [0, 43]), (15, [3, 0, 0, 0, 0]), (0, [7, 1, 2]), (4, [2, 8, 1, 4, 77])
            ),
            alphabet=b"",
            stage=5,
            skills=("nested-loops", "recurrence", "indirect-indexing", "buffer-writes"),
        ),
        Item(
            "t54",
            "understudy_rotation",
            "state-machines",
            "read",
            r"""
            unsigned served[4] = {0}, blocked[4] = {0}, last = 3, missed = 0;
            for (size_t i = 0; i < n; ++i) {
                unsigned mask = p[i] & 15, cooldown = 1+(p[i] >> 4);
                unsigned best = 4;
                for (unsigned step = 1; step <= 4; ++step) {
                    unsigned j = (last+step)&3;
                    if ((mask & (1u << j)) && !blocked[j] &&
                        (best == 4 || served[j] < served[best])) best = j;
                }
                for (unsigned j = 0; j < 4; ++j) if (blocked[j]) --blocked[j];
                if (best == 4) ++missed;
                else { ++served[best]; blocked[best] = cooldown; last = best; }
            }
            unsigned winner = 0, imbalance = 0;
            for (unsigned j = 1; j < 4; ++j) if (served[j] > served[winner]) winner = j;
            for (unsigned j = 0; j < 4; ++j) imbalance += served[winner]-served[j];
            return (int)(winner + 4 * imbalance + 1024 * missed);
            """,
            read_cases(
                b"", [15, 15, 15, 15], [17, 17, 1, 1], [0], [1, 2, 3, 4, 8, 8, 8], [255, 255, 255, 255, 255, 255]
            ),
            alphabet=b"",
            stage=5,
            skills=("state-machine", "indirect-indexing", "nested-loops", "tie-breaking"),
        ),
    ]
