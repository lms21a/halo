"""Training sources and hand-checked witnesses for state-machines."""

from corpus import Item, read_cases, scalar_cases, write_cases


def items() -> list[tuple[Item, int, bytes]]:
    return [
        (
            Item(
                "s147",
                "lamp_next_mode",
                "state-machines",
                "scalar",
                """
                uint32_t mode = x & 3u;
                if (y & 2u) return 0;
                if (!(y & 1u)) return (int32_t)mode;
                return mode == 2 ? 0 : (int32_t)((mode + 1u) & 3u);
                """,
                scalar_cases(
                    (1, 1),
                    (2, 1),
                    (1, 3),
                    (3, 0),
                ),
                stage=1,
                skills=("state-machine", "bounds"),
            ),
            2,
            b"",
        ),
        (
            Item(
                "s148",
                "muted_beats",
                "state-machines",
                "read",
                """
                int muted = 0;
                uint32_t heard = 0;
                for (size_t i = 0; i < n; ++i) {
                    if (p[i] == '!') muted = !muted;
                    else if (p[i] == '.' && !muted) ++heard;
                }
                return (int32_t)heard;
                """,
                read_cases(
                    b"..!....!.",
                    b"!.",
                    b".!",
                    b"",
                ),
                stage=2,
                skills=("state-machine", "loop-state"),
            ),
            3,
            b"..!....!.",
        ),
        (
            Item(
                "s149",
                "cumulative_unlocks",
                "state-machines",
                "read",
                """
                int locked = 1;
                uint32_t openings = 0;
                for (size_t i = 0; i < n; ++i) {
                    if (p[i] == 3) locked = 1;
                    if (p[i] == 7 && locked) { locked = 0; ++openings; }
                }
                return (int32_t)openings;
                """,
                read_cases(
                    [7, 7, 3, 0, 7, 3],
                    [3, 3],
                    [7],
                    b"",
                ),
                stage=2,
                skills=("state-machine", "loop-state", "bounds"),
            ),
            2,
            bytes([7, 7, 3, 0, 7, 3]),
        ),
        (
            Item(
                "s150",
                "candle_relits",
                "state-machines",
                "read",
                """
                uint32_t flame = 0, burned = 0;
                for (size_t i = 0; i < n; ++i) {
                    uint32_t event = p[i];
                    if (event == 0) flame = 0;
                    else if (event >= 128) flame = event - 127u;
                    else if (flame) { --flame; ++burned; }
                }
                return (int32_t)(burned * 256u + flame);
                """,
                read_cases(
                    [130, 1, 1, 0, 3, 129, 4],
                    [0, 1],
                    [128, 1, 1],
                    b"",
                ),
                stage=3,
                skills=("state-machine", "loop-state", "packed-output"),
            ),
            769,
            bytes([130, 1, 1, 0, 3, 129, 4]),
        ),
        (
            Item(
                "s151",
                "double_tap_outputs",
                "state-machines",
                "write",
                """
                int pending = 0;
                uint32_t pulses = 0;
                for (size_t i = 0; i < n; ++i) {
                    uint8_t event = p[i];
                    p[i] = 0;
                    if (event == (uint8_t)x) {
                        if (pending) { p[i] = 1; ++pulses; }
                        pending = !pending;
                    } else pending = 0;
                }
                return (int32_t)pulses;
                """,
                write_cases(
                    (5, [5, 5, 5, 3, 5, 5, 5, 5]),
                    (0, b""),
                    (3, [3]),
                    (255, [0, 255, 255]),
                ),
                stage=3,
                skills=("state-machine", "buffer-writes", "loop-state"),
            ),
            3,
            bytes([0, 1, 0, 0, 0, 1, 0, 1]),
        ),
        (
            Item(
                "s152",
                "two_level_queue",
                "state-machines",
                "read",
                """
                uint32_t waiting = 0, served = 0, missed = 0;
                for (size_t i = 0; i < n; ++i) {
                    if (p[i] == '+') { if (waiting < 2) ++waiting; else ++missed; }
                    if (p[i] == '-' && waiting) { --waiting; ++served; }
                }
                return (int32_t)(missed * 4096u + served * 4u + waiting);
                """,
                read_cases(
                    b"+++-+-+",
                    b"---",
                    b"++",
                    b"+",
                    b"",
                ),
                stage=3,
                skills=("state-machine", "bounds", "packed-output"),
            ),
            4106,
            b"+++-+-+",
        ),
        (
            Item(
                "s153",
                "striped_paint_cursor",
                "state-machines",
                "write",
                """
                uint8_t paint = (uint8_t)x;
                int active = 0;
                for (size_t i = 0; i < n; ++i) {
                    uint8_t event = p[i];
                    if (event == 255) active = !active;
                    else if (active) { p[i] = paint; ++paint; }
                }
                return (int32_t)paint;
                """,
                write_cases(
                    (254, [255, 4, 0, 255, 8, 255, 2]),
                    (0, b""),
                    (0, [255, 255]),
                    (255, [1]),
                ),
                stage=3,
                skills=("state-machine", "buffer-writes", "recurrence"),
            ),
            1,
            bytes([255, 254, 255, 255, 8, 255, 0]),
        ),
        (
            Item(
                "s154",
                "occupied_desk_days",
                "state-machines",
                "read",
                """
                uint32_t occupied = 0, desk_days = 0;
                for (size_t i = 0; i < n; ++i) {
                    uint32_t bit = 1u << (p[i] & 3u);
                    if (p[i] & 128u) occupied &= ~bit;
                    else occupied |= bit;
                    desk_days += (occupied & 1u) + ((occupied >> 1) & 1u)
                              + ((occupied >> 2) & 1u) + ((occupied >> 3) & 1u);
                }
                return (int32_t)desk_days;
                """,
                read_cases(
                    [0, 1, 1, 128, 2, 129],
                    [128],
                    [3, 3],
                    b"",
                ),
                stage=3,
                skills=("state-machine", "bit-fields", "loop-state"),
            ),
            9,
            bytes([0, 1, 1, 128, 2, 129]),
        ),
        (
            Item(
                "s155",
                "accordion_steps",
                "state-machines",
                "read",
                """
                int32_t position = 0, direction = 1, contacts = 0;
                for (size_t i = 0; i < n; ++i) {
                    for (uint32_t j = 0; j < (p[i] & 7u); ++j) {
                        position += direction;
                        if (position == 0 || position == 5) { direction = -direction; ++contacts; }
                    }
                    if (p[i] & 128u && position != 0 && position != 5) direction = -direction;
                }
                return contacts * 16 + position;
                """,
                read_cases(
                    [3, 129, 3, 4],
                    [0],
                    [5, 5],
                    [133, 7],
                    b"",
                ),
                stage=4,
                skills=("state-machine", "bounds", "signedness", "packed-output"),
            ),
            19,
            bytes([3, 129, 3, 4]),
        ),
        (
            Item(
                "s156",
                "page_turn_debt",
                "state-machines",
                "read",
                """
                uint32_t page = 0, bookmark = 0, rereads = 0;
                for (size_t i = 0; i < n; ++i) {
                    switch (p[i] & 3u) {
                    case 0: bookmark = page; break;
                    case 1: ++page; break;
                    case 2: rereads += page - bookmark; page = bookmark; break;
                    default: if (bookmark) --bookmark; break;
                    }
                }
                return (int32_t)(rereads * 128u + page);
                """,
                read_cases(
                    [1, 1, 0, 1, 1, 2, 3, 2],
                    [2],
                    [3, 3],
                    [0, 1],
                    b"",
                ),
                stage=4,
                skills=("state-machine", "saturation", "loop-state"),
            ),
            385,
            bytes([1, 1, 0, 1, 1, 2, 3, 2]),
        ),
        (
            Item(
                "s157",
                "last_completed_shift",
                "state-machines",
                "read",
                """
                int active = 0;
                uint32_t shift = 0, last = 0;
                for (size_t i = 0; i < n; ++i) {
                    uint8_t c = p[i];
                    if (c == '[') { active = 1; shift = 0; }
                    else if (c == ']') { if (active) last = shift; active = 0; }
                    else if (active && c >= '0' && c <= '9') shift += c - '0';
                }
                return (int32_t)last;
                """,
                read_cases(
                    b"[13][8[51][9",
                    b"[]]",
                    b"[2",
                    b"",
                    b"[9]",
                ),
                stage=4,
                skills=("state-machine", "loop-state", "error-contract"),
            ),
            6,
            b"[13][8[51][9",
        ),
        (
            Item(
                "s158",
                "pairwise_semaphore",
                "state-machines",
                "read",
                """
                int held = 0, paused = 0;
                for (size_t i = 0; i < n; ++i) {
                    uint8_t c = p[i];
                    if (c == 'A' && !held) held = 1;
                    else if (c == 'P' && held && !paused) paused = 1;
                    else if (c == 'C' && paused) paused = 0;
                    else if (c == 'R' && held && !paused) held = 0;
                    else return (int32_t)i;
                }
                return held ? (int32_t)n : -1;
                """,
                read_cases(
                    b"APCRARAPRR",
                    b"AR",
                    b"A",
                    b"C",
                    b"",
                ),
                stage=4,
                skills=("state-machine", "error-contract", "early-exit"),
            ),
            8,
            b"APCRARAPRR",
        ),
        (
            Item(
                "s159",
                "traffic_meter_cycles",
                "state-machines",
                "read",
                """
                uint32_t bank = 0, passes = 0;
                int open = 0;
                for (size_t i = 0; i < n; ++i) {
                    uint8_t event = p[i];
                    if (event == 0) { open = 0; bank = 0; }
                    else if (event == 1) { if (bank < 3) ++bank; }
                    else if (event == 2 && !open && bank >= 2) { open = 1; bank -= 2; }
                    else if (event == 3 && open) { ++passes; open = 0; }
                }
                return (int32_t)(passes * 8u + 4u * (uint32_t)open + bank);
                """,
                read_cases(
                    [1, 1, 1, 2, 1, 3, 2, 3, 1],
                    [3, 2],
                    [1, 1, 2],
                    [1, 0, 2],
                    b"",
                ),
                stage=4,
                skills=("state-machine", "bounds", "loop-state"),
            ),
            17,
            bytes([1, 1, 1, 2, 1, 3, 2, 3, 1]),
        ),
        (
            Item(
                "s160",
                "nested_paint_strokes",
                "state-machines",
                "write",
                """
                uint32_t level = 0, max_level = 0;
                for (size_t i = 0; i < n; ++i) {
                    uint8_t c = p[i];
                    if (c == '(') {
                        ++level;
                        if (level > max_level) max_level = level;
                    } else if (c == ')') {
                        if (level) --level;
                    } else if (level) p[i] = (uint8_t)(level + x);
                }
                return (int32_t)(max_level * 128u + level);
                """,
                write_cases(
                    (7, b"(a(b)c)d("),
                    (0, b"))"),
                    (0, b""),
                    (254, b"((z"),
                ),
                stage=4,
                skills=("state-machine", "buffer-writes", "bounds", "packed-output"),
            ),
            257,
            bytes([40, 8, 40, 9, 41, 8, 41, 100, 40]),
        ),
        (
            Item(
                "s161",
                "elapsed_checkpoint_ticks",
                "state-machines",
                "read",
                """
                uint32_t ticks = 0, saved = 0, rollback = 0;
                for (size_t i = 0; i < n; ++i) {
                    uint8_t c = p[i];
                    if (c == 254) saved = ticks;
                    else if (c == 255) { rollback += ticks - saved; ticks = saved; }
                    else ticks += c & 7u;
                }
                return (int32_t)(rollback * 512u + ticks);
                """,
                read_cases(
                    [4, 254, 7, 1, 255, 2, 254, 3, 255],
                    [255, 255],
                    [254, 4],
                    [7],
                    b"",
                ),
                stage=4,
                skills=("state-machine", "loop-state", "packed-output"),
            ),
            5638,
            bytes([4, 254, 7, 1, 255, 2, 254, 3, 255]),
        ),
        (
            Item(
                "s162",
                "rasterize_latched_intervals",
                "state-machines",
                "write",
                """
                size_t out = 0, start = n;
                for (size_t i = 0; i < n; ++i) {
                    if (p[i] == '+' && start == n) start = i;
                    else if (p[i] == '-' && start != n) {
                        p[out++] = (uint8_t)(i - start);
                        start = n;
                    }
                }
                uint32_t total = 0;
                for (size_t i = 0; i < out; ++i) {
                    total += p[i];
                    p[i] = (uint8_t)(total + (x & 255u));
                }
                return (int32_t)out;
                """,
                write_cases(
                    (2, b"+a-++bc-+"),
                    (1, b"+"),
                    (1, b"--"),
                    (0, b""),
                ),
                stage=5,
                skills=("state-machine", "buffer-writes", "loop-state", "bounds"),
            ),
            2,
            bytes([4, 8, 45, 43, 43, 98, 99, 45, 43]),
        ),
        (
            Item(
                "s163",
                "resolve_deferred_moves",
                "state-machines",
                "write",
                """
                int32_t active = 0, delta = 0;
                size_t start = 0;
                uint32_t completed = 0;
                for (size_t i = 0; i < n; ++i) {
                    uint8_t c = p[i];
                    if (c == '[') { active = 1; delta = 0; start = i; }
                    else if (active && c == ']') {
                        for (size_t j = start + 1; j < i; ++j)
                            p[j] = (uint8_t)((int32_t)p[j] + delta);
                        active = 0;
                        ++completed;
                    } else if (active) delta += (c == '+') - (c == '-');
                }
                return (int32_t)completed;
                """,
                write_cases(
                    (0, b"[+a+][-b][z"),
                    (0, b"[[-x]"),
                    (4, b""),
                    (0, b"[]"),
                ),
                stage=5,
                skills=("state-machine", "buffer-writes", "early-exit", "signedness"),
            ),
            2,
            bytes([91, 45, 99, 45, 93, 91, 44, 97, 93, 91, 122]),
        ),
        (
            Item(
                "s164",
                "longest_clean_session",
                "state-machines",
                "read",
                """
                size_t active = n, best = n, length = 0;
                int dirty = 0;
                for (size_t i = 0; i < n; ++i) {
                    if (p[i] == '(') { active = i; dirty = 0; }
                    else if (p[i] == '!') dirty = 1;
                    else if (p[i] == ')' && active != n) {
                        size_t span = i - active - 1;
                        if (!dirty && (best == n || span >= length)) { best = active; length = span; }
                        active = n;
                    }
                }
                if (best == n) return -1;
                uint32_t weight = 0;
                for (size_t i = best + 1; i <= best + length; ++i) weight += p[i] & 7u;
                return (int32_t)(best * 1024u + weight);
                """,
                read_cases(
                    b"(ab)(d!e)(cd)",
                    b"()",
                    b"(x!)",
                    b"(",
                    b"",
                ),
                stage=5,
                skills=("state-machine", "loop-state", "tie-breaking", "packed-output"),
            ),
            9223,
            b"(ab)(d!e)(cd)",
        ),
        (
            Item(
                "s165",
                "two_pass_command_vote",
                "state-machines",
                "read",
                """
                uint32_t counts[3];
                counts[0] = counts[1] = counts[2] = 0;
                uint32_t track = 0;
                for (size_t i = 0; i < n; ++i) {
                    if (p[i] == '>') track = (track + 1u) % 3u;
                    else if (p[i] == '<') track = (track + 2u) % 3u;
                    else if (p[i] == '+') ++counts[track];
                }
                uint32_t winner = 0;
                for (uint32_t t = 1; t < 3; ++t) if (counts[t] > counts[winner]) winner = t;
                track = 0;
                uint32_t streak = 0, best = 0;
                for (size_t i = 0; i < n; ++i) {
                    if (p[i] == '>') track = (track + 1u) % 3u;
                    else if (p[i] == '<') track = (track + 2u) % 3u;
                    if (track == winner) { if (++streak > best) best = streak; }
                    else streak = 0;
                }
                return (int32_t)(winner * 128u + best);
                """,
                read_cases(
                    b"+>++>+<++",
                    b"<<+",
                    b"+",
                    b"",
                ),
                stage=5,
                skills=("state-machine", "loop-state", "recurrence", "bounds"),
            ),
            131,
            b"+>++>+<++",
        ),
        (
            Item(
                "s166",
                "committed_undo_tape",
                "state-machines",
                "write",
                """
                size_t out = 0, saved = 0;
                for (size_t i = 0; i < n; ++i) {
                    uint8_t c = p[i];
                    if (c == '|') saved = out;
                    else if (c == '~') out = saved;
                    else p[out++] = c;
                }
                uint32_t changed = 0;
                for (size_t i = saved; i < out; ++i)
                    if (p[i] >= 'a' && p[i] <= 'z') { p[i] -= 32; ++changed; }
                return (int32_t)(out * 128u + changed);
                """,
                write_cases(
                    (0, b"ab|de~x!"),
                    (0, b"~~~"),
                    (0, b"xy|"),
                    (0, b""),
                ),
                stage=5,
                skills=("state-machine", "buffer-writes", "loop-state", "bounds"),
            ),
            513,
            b"abX!e~x!",
        ),
    ]
