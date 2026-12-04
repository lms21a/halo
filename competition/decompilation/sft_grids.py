"""Small raster and board functions for compiler-supervised recovery."""

from corpus import Item, read_cases, write_cases


def items():
    rows = []

    def add(number, name, stage, skills, body, cases, value, output=None):
        kind = "read" if output is None else "write"
        item = Item(f"s{number:03}", name, "grids", kind, body, cases, stage=stage, skills=skills)
        rows.append((item, value, cases[0][2] if output is None else bytes(output)))

    add(
        55,
        "four_column_display_moment",
        2,
        ("signedness", "loop-state"),
        """
        int moment = 0;
        for (size_t i = 0; i < n; ++i) {
            int arm = 2*(int)(i%4)-3;
            moment += arm*p[i];
        }
        return moment;
    """,
        read_cases([2, 4, 3, 5, 1], [], [7], [3] * 4),
        5,
    )

    add(
        56,
        "row_parity_stripes",
        2,
        ("bit-fields", "buffer-writes"),
        """
        unsigned changed = 0;
        for (size_t i = 0; i < n; ++i) {
            unsigned mask = ((i / 3) & 1) ? (x >> 8) & 255u : x & 255u;
            p[i] ^= mask;
            changed += mask != 0;
        }
        return changed;
    """,
        write_cases((0x0201, [1, 2, 3, 4, 5]), (0, []), (0xFF00, [1, 2, 3])),
        5,
        [0, 3, 2, 6, 7],
    )

    add(
        57,
        "exposed_tile_edges",
        3,
        ("bounds", "loop-state"),
        """
        unsigned edges = 0;
        for (size_t i = 0; i < n; ++i) {
            if (!p[i]) continue;
            edges += i < 3 || !p[i-3];
            edges += i + 3 >= n || !p[i+3];
            edges += i % 3 == 0 || !p[i-1];
            edges += i % 3 == 2 || i+1 == n || !p[i+1];
        }
        return edges;
    """,
        read_cases([1, 1, 0, 1], [], [1, 1, 1, 1, 1, 1], [0]),
        8,
    )

    add(
        58,
        "column_spread",
        3,
        ("bounds", "ordering", "nested-loops"),
        """
        unsigned total = 0;
        for (size_t c = 0; c < 4 && c < n; ++c) {
            unsigned low = p[c], high = low;
            for (size_t i = c+4; i < n; i += 4) {
                if (p[i] < low) low = p[i];
                if (p[i] > high) high = p[i];
            }
            total += high-low;
        }
        return total;
    """,
        read_cases([8, 1, 3, 5, 2, 4], [], [1, 2], [4] * 9),
        9,
    )

    add(
        59,
        "knight_itinerary_fault",
        3,
        ("bounds", "early-exit", "bit-fields"),
        """
        for (size_t i = 0; i < n; ++i) {
            if (p[i] >= 64) return -(int)(i+2);
            if (!i) continue;
            int dx = (int)(p[i]&7)-(int)(p[i-1]&7);
            int dy = (int)(p[i]>>3)-(int)(p[i-1]>>3);
            if (dx*dx+dy*dy != 5) return (int)i;
        }
        return -1;
    """,
        read_cases([0, 17, 34, 35], [], [63, 64], [16, 1, 11]),
        3,
    )

    add(
        60,
        "bilinear_quarter_sample",
        3,
        ("rounding", "bounds", "indirect-indexing"),
        """
        if (n < 5) return -1;
        unsigned u = p[4] & 3u, v = (p[4] >> 2) & 3u;
        unsigned a = (4-u)*p[0] + u*p[1];
        unsigned b = (4-u)*p[2] + u*p[3];
        return ((4-v)*a + v*b + 8)/16;
    """,
        read_cases([0, 4, 8, 12, 5], [255] * 4, [255] * 5, [0, 2, 0, 2, 1]),
        3,
    )

    add(
        61,
        "equal_tile_quads",
        3,
        ("bounds", "loop-state"),
        """
        unsigned count = 0;
        for (size_t i = 5; i < n; ++i) {
            if (i % 4 && p[i] == p[i-1] && p[i] == p[i-4] && p[i] == p[i-5])
                ++count;
        }
        return count;
    """,
        read_cases([2, 2, 2, 8, 2, 2, 2], [], [9] * 9, [1, 2, 3, 4]),
        2,
    )

    add(
        62,
        "southward_drop_stop",
        3,
        ("indirect-indexing", "early-exit", "bounds"),
        """
        if (n < 2 || p[0] >= 4 || 1u+p[0] >= n) return -1;
        size_t i = 1u+p[0];
        if (p[i]) return -2;
        while (i+4 < n && !p[i+4]) i += 4;
        return (int)(i-1);
    """,
        read_cases([1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 5], [4, 0], [0, 8], []),
        5,
    )

    add(
        63,
        "mirror_gallery_exit",
        4,
        ("state-machine", "indirect-indexing", "bounds", "early-exit"),
        """
        if (!n || n > 64) return -2;
        size_t pos = 0;
        unsigned dir = 0;
        for (unsigned ticks = 1; ticks <= 4*n; ++ticks) {
            unsigned tile = p[pos]&3u;
            if (tile == 1) dir ^= 3;
            else if (tile == 2) dir ^= 1;
            else if (tile == 3) dir ^= 2;
            if (dir == 0 && (pos%4 == 3 || pos+1 == n)) return (int)(8*ticks);
            if (dir == 1 && pos+4 >= n) return (int)(8*ticks+1);
            if (dir == 2 && pos%4 == 0) return (int)(8*ticks+2);
            if (dir == 3 && pos < 4) return (int)(8*ticks+3);
            if (dir == 0) ++pos;
            else if (dir == 1) pos += 4;
            else if (dir == 2) --pos;
            else pos -= 4;
        }
        return -1;
    """,
        read_cases([0, 2, 0, 0, 0, 2], [], [3], [1], [0, 3, 3, 0]),
        24,
    )

    add(
        64,
        "domino_fall_left",
        4,
        ("nested-loops", "buffer-writes", "state-machine"),
        """
        size_t width = 2+(x & 3u);
        unsigned moved = 0;
        for (size_t row = 0; row < n; row += width) {
            size_t next = row;
            for (size_t i = row; i < n && i < row+width; ++i) {
                if (p[i] == 255) next = i+1;
                else if (p[i]) {
                    if (i != next) { p[next] = p[i]; p[i] = 0; ++moved; }
                    ++next;
                }
            }
        }
        return moved;
    """,
        write_cases((3, [0, 2, 255, 0, 5, 0, 3]), (0, []), (2, [1, 0, 0, 255])),
        3,
        [2, 0, 255, 5, 0, 3, 0],
    )

    add(
        65,
        "annular_sum",
        4,
        ("bounds", "loop-state", "signedness"),
        """
        if (n < 3) return -1;
        int cx = p[0] & 7, cy = p[1] & 7;
        unsigned radius = p[2] & 7u, sum = 0;
        for (size_t j = 3; j < n; ++j) {
            int dx = (int)((j-3)%8)-cx, dy = (int)((j-3)/8)-cy;
            unsigned d = (unsigned)(dx*dx+dy*dy);
            if (radius*radius <= d && d < (radius+1)*(radius+1))
                sum += p[j];
        }
        return sum;
    """,
        read_cases([1, 0, 1, 4, 9, 7, 8], [1, 0], [0, 0, 0, 18]),
        11,
    )

    add(
        66,
        "binary_tile_life",
        4,
        ("bounds", "buffer-writes", "nested-loops"),
        """
        uint8_t next[64];
        if (n > 64) return -1;
        unsigned changed = 0;
        for (size_t i = 0; i < n; ++i) {
            unsigned count = 0;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    int col = (int)(i%4)+dx, j = (int)i+dy*4+dx;
                    if ((dx || dy) && col >= 0 && col < 4 && j >= 0 && (size_t)j < n)
                        count += p[j] != 0;
                }
            }
            next[i] = count == (x & 7u) || (p[i] && count == 2);
        }
        for (size_t i = 0; i < n; ++i) { changed += next[i] != p[i]; p[i] = next[i]; }
        return changed;
    """,
        write_cases((3, [1, 1, 1, 0]), (1, []), (0, [0, 0, 0])),
        2,
        [0, 1, 0, 0],
    )

    add(
        67,
        "corner_threshold_fill",
        4,
        ("recurrence", "buffer-writes", "bounds"),
        """
        unsigned filled = 0;
        for (size_t i = 0; i < n; ++i) {
            if (p[i] > (x & 127u)) continue;
            if (!i || (i%5 && p[i-1] == 255) || (i >= 5 && p[i-5] == 255)) {
                p[i] = 255;
                ++filled;
            }
        }
        return filled;
    """,
        write_cases((3, [1, 8, 1, 1, 1, 2, 3, 0]), (0, []), (1, [255, 0])),
        4,
        [255, 8, 1, 1, 1, 255, 255, 255],
    )

    add(
        68,
        "match_quilt_offset",
        4,
        ("nested-loops", "ordering", "tie-breaking"),
        """
        size_t w = n/2;
        if (!w) return -1;
        unsigned best = 0;
        size_t best_shift = 0;
        for (size_t shift = 0; shift < w; ++shift) {
            unsigned score = 0;
            for (size_t c = 0; c < w; ++c)
                score += p[c] == p[w+(c+shift)%w];
            if (score >= best) { best = score; best_shift = shift; }
        }
        return (int)(best*256+best_shift);
    """,
        read_cases([1, 2, 3, 3, 1, 2], [], [3, 3, 3, 3], [4, 3, 2]),
        769,
    )

    add(
        69,
        "strike_illuminated_tiles",
        4,
        ("state-machine", "nested-loops", "buffer-writes"),
        """
        size_t w = 2+(x & 3u);
        unsigned hits = 0;
        for (size_t c = 0; c < w; ++c) {
            unsigned light = 0;
            for (size_t i = c; i < n; i += w) {
                if (p[i] == 255) light ^= 1;
                else if (!p[i]) light = 0;
                else if (light) { p[i] |= 128; ++hits; }
            }
        }
        return hits;
    """,
        write_cases((0, [255, 1, 4, 255, 0, 5, 6, 255]), (1, []), (2, [255, 255])),
        2,
        [255, 1, 132, 255, 0, 133, 6, 255],
    )

    add(
        70,
        "alternating_row_path",
        4,
        ("recurrence", "bounds", "ordering"),
        """
        if (n < 2) return -1;
        unsigned a = p[0], b = p[1];
        for (size_t i = 2; i+1 < n; i += 2) {
            unsigned na = p[i] + (a < b+3 ? a : b+3);
            unsigned nb = p[i+1] + (b < a+3 ? b : a+3);
            a = na; b = nb;
        }
        return a < b ? a : b;
    """,
        read_cases([0, 8, 9, 1, 8, 1], [3], [7, 7], [4, 8, 9]),
        5,
    )

    add(
        71,
        "packed_tile_staircase",
        4,
        ("bit-fields", "recurrence", "nested-loops"),
        """
        unsigned prior = 0, total = 0;
        for (size_t i = 0; i < n; ++i) {
            unsigned row = p[i], new_mask = 0;
            for (unsigned c = 0; c < 8; ++c) {
                unsigned bit = 1u << c;
                if ((row & bit) && (!i || ((prior | (prior << 1)) & bit))) {
                    new_mask |= bit;
                    ++total;
                }
            }
            prior = new_mask;
        }
        return total;
    """,
        read_cases([1, 3, 6], [], [0, 255], [128, 128]),
        5,
    )

    add(
        72,
        "row_cut_symmetry",
        4,
        ("nested-loops", "early-exit", "tie-breaking"),
        """
        size_t rows = n/3;
        for (size_t cut = 1; cut < rows; ++cut) {
            unsigned mismatches = 0;
            for (size_t d = 0; d < cut && cut+d < rows; ++d)
                for (size_t c = 0; c < 3; ++c)
                    mismatches += p[3*(cut-1-d)+c] != p[3*(cut+d)+c];
            if (mismatches == 1) return (int)cut;
        }
        return -1;
    """,
        read_cases([1, 2, 3, 1, 4, 3, 6], [], [2] * 9, [0, 0, 0, 1, 1, 1]),
        1,
    )

    add(
        73,
        "recolor_heaviest_patch",
        5,
        ("indirect-indexing", "ordering", "tie-breaking", "buffer-writes"),
        """
        if (n > 64) return -1;
        uint8_t label[64], queue[64];
        uint64_t visited = 0;
        unsigned best = 0, winner = 0;
        for (unsigned i = 0; i < n; ++i) {
            if (!p[i] || (visited & ((uint64_t)1 << i))) continue;
            unsigned front = 0, end = 1, mass = 0;
            queue[0] = i; label[i] = i+1; visited |= (uint64_t)1 << i;
            while (front < end) {
                unsigned j = queue[front++];
                mass += p[j];
                for (unsigned k = 0; k < 4; ++k) {
                    int h = (int)j + (k == 0 ? -4 : k == 1 ? 4 : k == 2 ? -1 : 1);
                    if ((k == 2 && j%4 == 0) || (k == 3 && j%4 == 3)) continue;
                    if (h >= 0 && (size_t)h < n && p[h] && !(visited & ((uint64_t)1 << h))) {
                        visited |= (uint64_t)1 << h;
                        label[h] = i+1;
                        queue[end++] = h;
                    }
                }
            }
            if (mass > best) { best = mass; winner = i+1; }
        }
        for (size_t j = 0; winner && j < n; ++j)
            if (p[j] && label[j] == winner) p[j] = (uint8_t)x;
        return best;
    """,
        write_cases((9, [2, 0, 1, 3, 0, 0, 0, 0]), (7, [2, 0, 2]), (8, [0, 0]), (0, [])),
        4,
        [2, 0, 9, 9, 0, 0, 0, 0],
    )

    add(
        74,
        "project_mass_medians",
        5,
        ("nested-loops", "ordering", "buffer-writes", "tie-breaking"),
        """
        unsigned sum = 0, col[4] = {0};
        for (size_t i = 0; i < n; ++i) { sum += p[i]; col[i%4] += p[i]; }
        if (!sum) return -1;
        unsigned goal = (sum+1)/2, a = 0, b = 0;
        size_t c = 0, j = 0;
        while (a+col[c] < goal) a += col[c++];
        while (b+p[j] < goal) b += p[j++];
        for (size_t i = 0; i < n; ++i)
            if (i/4 == j/4 || i%4 == c) p[i] = (uint8_t)x;
        return (int)((j/4)*4+c);
    """,
        write_cases((9, [1, 0, 0, 0, 0, 0, 6, 0]), (0, [0] * 4), (5, [4, 0, 4]), (3, [])),
        6,
        [1, 0, 9, 0, 9, 9, 9, 9],
    )

    add(
        75,
        "ink_crossword_starts",
        5,
        ("recurrence", "ordering", "tie-breaking", "buffer-writes"),
        """
        if (n > 64) return -1;
        uint8_t across[64], down[64];
        for (size_t i = n; i-- > 0;) {
            across[i] = p[i] ? 1+(i%4 < 3 && i+1 < n ? across[i+1] : 0) : 0;
            down[i] = p[i] ? 1+(i+4 < n ? down[i+4] : 0) : 0;
        }
        unsigned best = 0;
        size_t start = 0;
        for (size_t i = 0; i < n; ++i) {
            if (across[i] < 2 || down[i] < 2) continue;
            if ((i%4 && p[i-1]) || (i >= 4 && p[i-4])) continue;
            unsigned area = across[i]*down[i];
            if (area > best) { best = area; start = i; }
        }
        if (!best) return -1;
        for (unsigned j = 0; j < across[start]; ++j) p[start+j] = (uint8_t)x;
        for (unsigned j = 1; j < down[start]; ++j) p[start+4*j] = (uint8_t)x;
        return best;
    """,
        write_cases((7, [1, 2, 3, 0, 1, 0, 0, 0, 4]), (0, []), (2, [1, 0, 1, 1]), (2, [0, 0, 1, 1, 0, 0, 1])),
        9,
        [7, 7, 7, 0, 7, 0, 0, 0, 7],
    )

    add(
        76,
        "trimmed_frame_deficit",
        5,
        ("bounds", "nested-loops", "loop-state"),
        """
        if (!n) return -1;
        size_t top = n, left = 5, bottom = 0, right = 0;
        for (size_t i = 0; i < n; ++i) {
            if (!p[i]) continue;
            size_t c = i%5, r = i/5;
            if (r < top) top = r;
            if (c < left) left = c;
            if (c > right) right = c;
            bottom = r;
        }
        if (left == 5) return -1;
        unsigned absent = 0, inside = 0;
        for (size_t r = top; r <= bottom; ++r) {
            for (size_t c = left; c <= right; ++c) {
                size_t i = 5*r+c;
                if (r == top || r == bottom || c == left || c == right)
                    absent += i >= n || !p[i];
                else inside += i < n && p[i] != 0;
            }
        }
        return (int)(absent*256+inside);
    """,
        read_cases([0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1], [], [0] * 5, [0, 2, 0]),
        1025,
    )

    add(
        77,
        "furthest_road_square",
        5,
        ("indirect-indexing", "recurrence", "ordering", "tie-breaking"),
        """
        if (!n || n > 64 || p[0] == 255) return -1;
        uint8_t distance[64], queue[64];
        for (size_t i = 0; i < n; ++i) distance[i] = 255;
        unsigned take = 0, put = 1;
        queue[0] = 0; distance[0] = 0;
        while (take < put) {
            unsigned i = queue[take++];
            for (unsigned k = 0; k < 4; ++k) {
                int j = (int)i + (k == 0 ? -3 : k == 1 ? 3 : k == 2 ? -1 : 1);
                if ((k == 2 && i%3 == 0) || (k == 3 && i%3 == 2)) continue;
                if (j >= 0 && (size_t)j < n && distance[j] == 255 && p[j] != 255) {
                    distance[j] = distance[i]+1;
                    queue[put++] = j;
                }
            }
        }
        unsigned best = 0;
        for (unsigned i = 1; i < n; ++i)
            if (distance[i] != 255 && (distance[i] > distance[best] ||
                (distance[i] == distance[best] && p[i] > p[best]))) best = i;
        return (int)(256*distance[best]+best);
    """,
        read_cases([1, 0, 4, 3, 255, 255, 8], [255], [], [0, 0, 9, 0, 2]),
        518,
    )

    add(
        78,
        "darkest_rook_squares",
        5,
        ("state-machine", "nested-loops", "buffer-writes", "ordering"),
        """
        if (n > 64) return -1;
        uint8_t beams[64];
        for (size_t i = 0; i < n; ++i) beams[i] = p[i] >= 254 ? 255 : 0;
        size_t w = 2+(x&3u);
        for (size_t start = 0; start < n; ++start) {
            if (p[start] != 254) continue;
            for (int d = 0; d < 4; ++d) {
                int j = (int)start;
                for (;;) {
                    if ((d == 0 && (unsigned)j%w == 0) ||
                        (d == 1 && (unsigned)j%w == w-1)) break;
                    j += d == 0 ? -1 : d == 1 ? 1 : d == 2 ? -(int)w : (int)w;
                    if (j < 0 || (size_t)j >= n || p[j] >= 254) break;
                    ++beams[j];
                }
            }
        }
        unsigned min = 5, marked = 0;
        for (size_t i = 0; i < n; ++i)
            if (p[i] < 254 && beams[i] < min) min = beams[i];
        for (size_t i = 0; i < n; ++i)
            if (p[i] < 254 && beams[i] == min) { p[i] = (uint8_t)(x>>8); ++marked; }
        return marked;
    """,
        write_cases((0x0901, [254, 1, 255, 2, 3, 4]), (0, [254, 255]), (7, [])),
        2,
        [254, 1, 255, 2, 9, 9],
    )

    add(
        79,
        "longest_painted_diagonal",
        5,
        ("bit-fields", "recurrence", "bounds", "ordering"),
        """
        uint8_t cells[64], run[64];
        size_t used = 0;
        for (size_t j = 0; j < n; ++j) {
            unsigned count = 1+(p[j]&7u), color = p[j] >> 3;
            if (used+count > 64) return -1;
            for (unsigned k = 0; k < count; ++k) cells[used++] = color;
        }
        unsigned best = 0, end = 0;
        for (size_t i = 0; i < used; ++i) {
            run[i] = (i >= 5 && i%4 && cells[i] == cells[i-5]) ? run[i-5]+1 : 1;
            if (run[i] > best) { best = run[i]; end = i; }
        }
        return (int)(256*best+end);
    """,
        read_cases([13], [], [7] * 9, [0, 8]),
        517,
    )

    add(
        80,
        "largest_drainage_outlet",
        5,
        ("indirect-indexing", "recurrence", "tie-breaking", "ordering"),
        """
        if (!n || n > 64) return -1;
        uint8_t sink[64], volume[64];
        for (unsigned i = 0; i < n; ++i) {
            unsigned pos = i;
            for (;;) {
                unsigned b = pos;
                if (pos%4 && p[pos-1] < p[b]) b = pos-1;
                if (pos >= 4 && p[pos-4] < p[b]) b = pos-4;
                if (pos%4 < 3 && pos+1 < n && p[pos+1] < p[b]) b = pos+1;
                if (pos+4 < n && p[pos+4] < p[b]) b = pos+4;
                if (pos == b) break;
                pos = b;
            }
            sink[i] = pos;
            volume[i] = 0;
        }
        for (unsigned i = 0; i < n; ++i) ++volume[sink[i]];
        unsigned win = 0;
        for (unsigned i = 1; i < n; ++i) if (volume[i] > volume[win]) win = i;
        unsigned depth = 0;
        for (unsigned i = 0; i < n; ++i) if (sink[i] == win) depth += p[i]-p[win];
        return (int)(win*65536+depth);
    """,
        read_cases([4, 2, 0, 3, 1, 1], [], [3] * 8, [1, 3, 1]),
        131077,
    )

    add(
        81,
        "paint_best_uniform_rectangle",
        5,
        ("nested-loops", "tie-breaking", "buffer-writes", "bounds"),
        """
        unsigned best = 0;
        size_t at = 0, height = 0, width = 0;
        for (size_t i = 0; i < n; ++i) {
            size_t w = 4-i%4;
            for (size_t r = i; r < n; r += 4) {
                size_t equal = 0;
                while (equal < w && r+equal < n && p[r+equal] == p[i]) ++equal;
                w = equal;
                if (!w) break;
                size_t h = (r-i)/4+1;
                if (w*h > best) { best = w*h; at = i; width = w; height = h; }
            }
        }
        for (size_t r = 0; r < height; ++r)
            for (size_t c = 0; c < width; ++c) p[at+4*r+c] ^= (uint8_t)x;
        return best;
    """,
        write_cases((1, [2, 2, 7, 8, 2, 2, 5, 6]), (3, [1, 1, 2, 2]), (0, [])),
        4,
        [3, 3, 7, 8, 3, 3, 5, 6],
    )

    add(
        82,
        "collapse_matching_columns",
        5,
        ("nested-loops", "ordering", "buffer-writes", "bounds"),
        """
        size_t w = 2+(x&3u), h = n/w;
        if (!h) return 0;
        uint8_t keep[5];
        unsigned used = 0;
        for (unsigned c = 0; c < w; ++c) {
            unsigned distinct = 1;
            for (unsigned k = 0; k < used; ++k) {
                size_t r = 0;
                while (r < h && p[r*w+c] == p[r*w+keep[k]]) ++r;
                if (r == h) { distinct = 0; break; }
            }
            if (distinct) keep[used++] = c;
        }
        size_t out = 0;
        for (size_t r = 0; r < h; ++r)
            for (unsigned k = 0; k < used; ++k) p[out++] = p[r*w+keep[k]];
        return (int)out;
    """,
        write_cases((2, [1, 2, 1, 2, 4, 5, 4, 7, 99]), (0, []), (1, [1, 1, 1])),
        6,
        [1, 2, 2, 4, 5, 7, 4, 7, 99],
    )

    return rows
