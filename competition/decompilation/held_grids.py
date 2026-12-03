"""Fresh functions on integer signals, geometry and rectangular grids."""

from corpus import Item, read_cases, scalar_cases, write_cases


def items() -> list[Item]:
    return [
        Item(
            "t01",
            "axis_quadrant",
            "representation",
            "scalar",
            """
            unsigned a = x & 255u, b = y & 255u;
            if (a == 128u || b == 128u) return 0;
            return 1 + (int)(a < 128u) + 2 * (int)(b < 128u);
        """,
            scalar_cases((128, 0), (127, 128), (129, 132), (384, 257), (126, 4), (17, 190)),
            stage=1,
            skills=("bounds", "bit-fields"),
        ),
        Item(
            "t02",
            "bipolar_sample_energy",
            "signal",
            "read",
            """
            unsigned energy = 0;
            for (size_t i = 0; i < n; ++i) {
                int centered = (int)p[i] - 128;
                energy += (unsigned)(centered * centered);
            }
            return (int32_t)energy;
        """,
            read_cases([], [128], [127, 129], [0, 255], [0, 128, 255, 1] * 16),
            stage=2,
            skills=("signedness", "loop-state"),
        ),
        Item(
            "t03",
            "column_parity_mask",
            "grids",
            "read",
            """
            unsigned parity = 0;
            for (size_t i = 0; i < n; ++i)
                if (p[i] & 1u) parity ^= 1u << (i % 5u);
            return (int32_t)parity;
        """,
            read_cases([], [1], [2, 1, 0, 1], [1, 1, 1, 1, 1, 1], [255] * 64),
            stage=2,
            skills=("bit-fields", "loop-state"),
        ),
        Item(
            "t04",
            "binary_error_diffusion",
            "signal",
            "write",
            """
            int error = (int)(x & 255u) - 128;
            unsigned on = 0;
            for (size_t i = 0; i < n; ++i) {
                int value = p[i] + error;
                p[i] = value >= 128 ? 255 : 0;
                error = value - p[i];
                on += p[i] != 0;
            }
            return (int32_t)(on * 256 + error + 128);
        """,
            write_cases((0, []), (128, [127, 1, 127, 1]), (255, [1, 1, 0, 255]), (127, [128] * 64)),
            stage=3,
            skills=("signedness", "recurrence", "buffer-writes"),
        ),
        Item(
            "t05",
            "checkerboard_squares",
            "grids",
            "read",
            """
            unsigned count = 0, first = 64;
            for (size_t i = 0; i + 5 < n; ++i) {
                if (i % 4 == 3) continue;
                unsigned a = p[i] & 3u, b = p[i+1] & 3u;
                if (a != b && a == (p[i+5] & 3u) && b == (p[i+4] & 3u)) {
                    if (!count) first = (unsigned)i;
                    ++count;
                }
            }
            return (int32_t)(128 * count + first);
        """,
            read_cases([], [0, 1, 0, 1, 1], [0, 1, 0, 1, 1, 0, 1, 0], [4, 1, 8, 1, 1, 4], [0] * 64),
            stage=3,
            skills=("bit-fields", "bounds", "packed-output"),
        ),
        Item(
            "t06",
            "smooth_axis_turns",
            "signal",
            "read",
            """
            int previous = 0, count = 0;
            for (size_t i = 0; i + 1 < n; i += 2) {
                int a = (int)p[i] - 128, b = (int)p[i+1] - 128;
                int aa = a < 0 ? -a : a, bb = b < 0 ? -b : b;
                if (aa + bb < 12) continue;
                int dir = aa >= bb ? (a > 0 ? 1 : 3) : (b > 0 ? 2 : 4);
                if (previous && (dir - previous == 1 || previous - dir == 3)) ++count;
                previous = dir;
            }
            return count * 8 + previous;
        """,
            read_cases(
                [], [128, 128, 255], [140, 140, 128, 145, 115, 128, 128, 115, 148, 128], [143, 128, 127, 127, 145, 128]
            ),
            stage=3,
            skills=("signedness", "state-machine", "tie-breaking"),
        ),
        Item(
            "t07",
            "raster_snake_reorder",
            "grids",
            "write",
            """
            size_t width = 2 + (x & 7u);
            unsigned swaps = 0;
            for (size_t base = width; base < n; base += 2*width) {
                size_t len = n-base < width ? n-base : width;
                for (size_t j = 0; j < len/2; ++j) {
                    size_t left = base+j, right = base+len-1-j;
                    uint8_t t = p[left]; p[left] = p[right]; p[right] = t;
                    swaps += p[left] != p[right];
                }
            }
            return (int32_t)swaps;
        """,
            write_cases((0, []), (1, range(8)), (3, range(9)), (7, [4] * 64)),
            stage=3,
            skills=("indirect-indexing", "nested-loops", "buffer-writes"),
        ),
        Item(
            "t08",
            "walking_rectangle",
            "grids",
            "read",
            """
            int x = 0, y = 0, lo = 0, hi = 0, bottom = 0, top = 0;
            for (size_t i = 0; i < n; ++i) {
                int step = 1 + (p[i] & 7);
                if (p[i] & 8) step = -step;
                if (p[i] & 16) y += step; else x += step;
                if (x < lo) lo = x;
                if (x > hi) hi = x;
                if (y < bottom) bottom = y;
                if (y > top) top = y;
            }
            return (hi-lo+1)*(top-bottom+1);
        """,
            read_cases([], [0, 8], [7, 31, 15, 23], [255] * 64, [8, 0, 16]),
            stage=3,
            skills=("bit-fields", "loop-state", "bounds"),
        ),
        Item(
            "t09",
            "minimum_echo_lag",
            "signal",
            "read",
            """
            if (n < 3) return -1;
            unsigned best = 0, chosen = 0;
            for (unsigned lag = 1; lag <= n/2 && lag <= 9; ++lag) {
                unsigned loss = 0;
                for (size_t i = lag; i < n; ++i) {
                    int d = (int)p[i] - p[i-lag];
                    loss += (unsigned)(d < 0 ? -d : d);
                }
                unsigned cost = (loss*16 + (unsigned)(n-lag)/2)/(unsigned)(n-lag);
                if (!chosen || cost < best || (cost == best && !(lag & 1) && (chosen & 1))) {
                    best = cost; chosen = lag;
                }
            }
            return (int32_t)(best*16 + chosen);
        """,
            read_cases([], [7, 7], [0, 4, 0, 4], [10] * 12, [1, 7, 7, 1, 7, 7, 1]),
            stage=4,
            skills=("nested-loops", "rounding", "tie-breaking", "packed-output"),
        ),
        Item(
            "t10",
            "row_column_saddles",
            "grids",
            "read",
            """
            size_t rows = n/4;
            unsigned count = 0, last = 64;
            for (size_t i = 0; i < rows*4; ++i) {
                unsigned v = p[i], ok = 1, smaller = 0, bigger = 0;
                for (size_t j = i-i%4; j < i-i%4+4; ++j) {
                    if (p[j] < v) ok = 0;
                    bigger |= p[j] > v;
                }
                for (size_t j = i%4; j < rows*4; j += 4) {
                    if (p[j] > v) ok = 0;
                    smaller |= p[j] < v;
                }
                if (ok && bigger && smaller) { ++count; last = (unsigned)i; }
            }
            return (int32_t)(count*128 + last);
        """,
            read_cases([], [2, 3, 3, 4, 1, 4, 3, 2], [0] * 64, [2, 2, 3, 4, 1, 1, 2, 3, 255]),
            stage=4,
            skills=("nested-loops", "indirect-indexing", "ordering"),
        ),
        Item(
            "t11",
            "interpolate_raster_gaps",
            "grids",
            "write",
            """
            size_t width = 2 + (x & 7);
            unsigned filled = 0;
            for (size_t start = 0; start < n; start += width) {
                size_t end = start + width < n ? start + width : n, left = end;
                for (size_t j = start; j < end; ++j) {
                    if (p[j] == 255) continue;
                    if (left != end) for (size_t k = left+1; k < j; ++k) {
                        size_t d = j-left;
                        p[k] = (uint8_t)((p[left]*(j-k) + p[j]*(k-left) + d/2)/d);
                        ++filled;
                    }
                    left = j;
                }
            }
            return (int32_t)filled;
        """,
            write_cases((7, []), (4, [255, 2, 255, 255, 7, 255, 1, 255, 8]), (1, [0, 255, 1] * 3), (5, [255] * 64)),
            alphabet=bytes([0, 4, 253, 255, 255]),
            stage=4,
            skills=("nested-loops", "rounding", "indirect-indexing", "buffer-writes"),
        ),
        Item(
            "t12",
            "circular_weighted_median",
            "numeric",
            "read",
            """
            if (!n) return -1;
            int best = -1, chosen = 0;
            for (int c = 0; c < 16; ++c) {
                int cost = 0;
                for (size_t i = 0; i < n; ++i) {
                    int d = (int)(p[i]&15)-c;
                    if (d < 0) d = -d;
                    if (d > 8) d = 16-d;
                    cost += d*(1+(p[i]>>4));
                }
                if (best < 0 || cost <= best) { best = cost; chosen = c; }
            }
            return best*16 + chosen;
        """,
            read_cases([], [0], [0, 8], [15, 0, 1], [0x88, 0], [0, 8] * 32),
            stage=4,
            skills=("nested-loops", "bit-fields", "tie-breaking", "packed-output"),
        ),
        Item(
            "t13",
            "polygon_lattice_interior",
            "numeric",
            "read",
            """
            size_t points = n/2;
            if (points < 3) return -1;
            int area = 0, boundary = 0;
            for (size_t i = 0; i < points; ++i) {
                size_t j = (i+1)%points;
                int a = p[2*i], b = p[2*i+1], c = p[2*j], d = p[2*j+1];
                area += a*d - b*c;
                unsigned u = (unsigned)(a > c ? a-c : c-a), v = (unsigned)(b > d ? b-d : d-b);
                while (v) { unsigned r = u%v; u = v; v = r; }
                boundary += (int)u;
            }
            if (area < 0) area = -area;
            return (area-boundary)/2+1;
        """,
            read_cases([], [0, 0, 2, 0, 0, 2], [0, 0, 0, 3, 3, 3, 3, 0, 3, 0], [1, 1] * 3),
            stage=4,
            skills=("nested-loops", "signedness", "indirect-indexing"),
        ),
        Item(
            "t14",
            "peak_preserving_decimator",
            "signal",
            "write",
            """
            size_t width = 2+(x & 7), out = 0;
            int previous = (int)((x >> 8) & 255);
            for (size_t i = 0; i < n; i += width) {
                size_t end = i+width < n ? i+width : n;
                int winner = 0, distance = -1;
                for (size_t j = i; j < end; ++j) {
                    int d = (int)p[j] - previous;
                    if (d < 0) d = -d;
                    if (d > distance || (d == distance && p[j] > winner)) {
                        distance = d; winner = p[j];
                    }
                }
                p[out++] = (uint8_t)winner; previous = winner;
            }
            return (int32_t)out;
        """,
            write_cases((0, []), (128 << 8, [127, 129, 133, 128, 1]), (7, [1, 2, 3] * 4), (0, [9] * 64)),
            stage=4,
            skills=("nested-loops", "tie-breaking", "recurrence", "buffer-writes"),
        ),
        Item(
            "t15",
            "origin_rectangle_union",
            "grids",
            "read",
            """
            unsigned area = 0, x = 0;
            for (;;) {
                unsigned next = 256, height = 0;
                for (size_t i = 0; i+1 < n; i += 2) {
                    if (p[i] <= x) continue;
                    if (p[i] < next) next = p[i];
                    if (p[i+1] > height) height = p[i+1];
                }
                if (next == 256) break;
                area += (next-x)*height;
                x = next;
            }
            return (int32_t)area;
        """,
            read_cases([], [255, 255], [2, 4, 4, 2, 3, 1], [0, 99, 3, 4, 3, 5, 255]),
            stage=4,
            skills=("nested-loops", "loop-state", "ordering"),
        ),
        Item(
            "t16",
            "iterated_ring_smoother",
            "signal",
            "write",
            """
            if (!n || n > 64) return 0;
            uint8_t next[64];
            unsigned total = 0;
            for (unsigned pass = 0; pass <= (x & 3); ++pass) {
                for (size_t j = 0; j < n; ++j) {
                    int v = p[j ? j-1 : n-1] + 2*p[j] + p[j+1 == n ? 0 : j+1];
                    next[j] = (uint8_t)((v + 2) / 4);
                }
                for (size_t j = 0; j < n; ++j) {
                    total += p[j] != next[j]; p[j] = next[j];
                }
            }
            return (int32_t)total;
        """,
            write_cases((0, []), (3, [12]), (1, [0, 255]), (3, [1, 0, 0, 0]), (2, [0, 27, 255] * 20)),
            stage=4,
            skills=("recurrence", "indirect-indexing", "rounding", "buffer-writes"),
        ),
        Item(
            "t17",
            "row_contrast_ranks",
            "grids",
            "write",
            """
            size_t width = 2 + (x & 7), changed = 0;
            for (size_t i = 0; i < n; i += width) {
                size_t len = n-i < width ? n-i : width;
                uint8_t rank[9];
                for (size_t j = 0; j < len; ++j) {
                    unsigned less = 0, equal = 0;
                    for (size_t k = 0; k < len; ++k) {
                        less += p[i+k] < p[i+j]; equal += p[i+k] == p[i+j];
                    }
                    rank[j] = len == 1 ? 128 : (uint8_t)(255*(2*less+equal-1)/(2*(len-1)));
                }
                for (size_t j = 0; j < len; ++j) {
                    changed += p[i+j] != rank[j]; p[i+j] = rank[j];
                }
            }
            return (int32_t)changed;
        """,
            write_cases((0, []), (2, [77, 77, 2, 255, 3]), (7, [128] * 10), (0, [255, 0] * 32)),
            stage=4,
            skills=("nested-loops", "ordering", "rounding", "buffer-writes"),
        ),
        Item(
            "t18",
            "ink_vertical_seam",
            "grids",
            "write",
            """
            size_t w = 2+(x & 3), h = n/w;
            if (!h || n > 64) return -1;
            unsigned cost[64];
            uint8_t parent[64];
            for (size_t i = 0; i < h*w; ++i) {
                unsigned best = 0;
                size_t from = i;
                if (i >= w) {
                    from = i-w; best = cost[from];
                    if (i%w && cost[i-w-1] <= best) { from = i-w-1; best = cost[from]; }
                    if (i%w+1 < w && cost[i-w+1] < best) { from = i-w+1; best = cost[from]; }
                }
                cost[i] = best + (p[i]&127); parent[i] = (uint8_t)from;
            }
            size_t end = (h-1)*w;
            for (size_t i = end+1; i < h*w; ++i) if (cost[i] <= cost[end]) end = i;
            int result = (int)cost[end];
            for (size_t i = 0; i < h*w; ++i) p[i] &= 127;
            for (;;) {
                p[end] |= 128;
                if (end < w) break;
                end = parent[end];
            }
            return result;
        """,
            write_cases((2, []), (0, [1, 1, 0, 0, 3, 3, 255]), (1, [128] * 9), (3, [2, 9, 1, 4, 7] * 12)),
            stage=5,
            skills=("recurrence", "tie-breaking", "indirect-indexing", "buffer-writes"),
        ),
        Item(
            "t19",
            "enclosed_ink_sum",
            "grids",
            "read",
            """
            size_t cells = n - n%4;
            if (cells > 64) return -1;
            uint8_t seen[64];
            for (size_t i = 0; i < cells; ++i)
                seen[i] = (p[i] < 128 && (i < 4 || i+4 >= cells || i%4 == 0 || i%4 == 3));
            unsigned change;
            do {
                change = 0;
                for (size_t i = 4; i+4 < cells; ++i) {
                    if (i%4 == 0 || i%4 == 3 || p[i] >= 128 || seen[i]) continue;
                    if (seen[i-4] || seen[i+4] || seen[i-1] || seen[i+1]) {
                        seen[i] = 1; ++change;
                    }
                }
            } while (change);
            int sum = 0, holes = 0;
            for (size_t i = 0; i < cells; ++i) if (!seen[i] && p[i] < 128) {
                sum += p[i]; ++holes;
            }
            return sum*128 + holes;
        """,
            read_cases(
                [],
                [255] * 4 + [255, 7, 3, 255] + [255] * 4,
                [255] * 4 + [255, 1, 2, 255] + [255, 255, 3, 255] + [255, 255, 4, 255],
                [127] * 64,
            ),
            stage=5,
            skills=("nested-loops", "indirect-indexing", "recurrence", "packed-output"),
        ),
        Item(
            "t20",
            "phase_locked_rows",
            "signal",
            "read",
            """
            size_t h = n/4;
            if (!h) return -1;
            unsigned dist[4] = {0, 3, 6, 3};
            for (size_t r = 1; r < h; ++r) {
                unsigned next[4];
                for (unsigned j = 0; j < 4; ++j) {
                    unsigned best = 1000000;
                    for (unsigned k = 0; k < 4; ++k) {
                        unsigned delta = (j-k)&3, c = dist[k] + (delta == 2 ? 6 : delta ? 3 : 0);
                        for (unsigned col = 0; col < 4; ++col) {
                            int d = (int)p[r*4+((col+j)&3)] - p[(r-1)*4+((col+k)&3)];
                            c += (unsigned)(d < 0 ? -d : d);
                        }
                        if (c < best) best = c;
                    }
                    next[j] = best;
                }
                for (unsigned j = 0; j < 4; ++j) dist[j] = next[j];
            }
            unsigned best = 0;
            for (unsigned j = 1; j < 4; ++j) if (dist[j] <= dist[best]) best = j;
            return (int32_t)(dist[best]*4 + best);
        """,
            read_cases([], [7] * 4, [1, 8, 30, 91, 91, 1, 8, 30], [7] * 64, [4, 2, 1, 8, 2, 1, 8, 4, 1, 8, 4, 2, 92]),
            stage=5,
            skills=("nested-loops", "recurrence", "indirect-indexing", "tie-breaking"),
        ),
        Item(
            "t21",
            "projection_peel",
            "grids",
            "write",
            """
            size_t cells = n - n%4;
            if (!cells || cells > 64) return 0;
            unsigned row[16], col[4] = {0}, marked[64], steps = 0;
            for (size_t i = 0; i < cells; ++i) {
                if (!(i%4)) row[i/4] = 0;
                unsigned v = p[i] & 7;
                row[i/4] += v; col[i%4] += v; marked[i] = 0;
            }
            for (; steps < 1+(x&7u); ++steps) {
                unsigned best = 0; size_t win = cells;
                for (size_t i = 0; i < cells; ++i) {
                    unsigned v = p[i]&7u;
                    if (!marked[i] && v) {
                        unsigned weight = v*(row[i/4]+col[i%4]);
                        if (weight >= best) { win = i; best = weight; }
                    }
                }
                if (win == cells) break;
                marked[win] = 1; row[win/4] -= p[win]&7u; col[win%4] -= p[win]&7u;
            }
            for (size_t i = 0; i < cells; ++i) p[i] = (uint8_t)((p[i]&127u) | (marked[i]<<7));
            return (int32_t)steps;
        """,
            write_cases((2, []), (1, [1] * 8), (7, [0, 0, 0, 1, 0, 0, 0, 0]), (3, [129, 2, 2, 9, 3, 2, 1, 7, 255])),
            stage=5,
            skills=("nested-loops", "recurrence", "tie-breaking", "buffer-writes"),
        ),
        Item(
            "t22",
            "trimmed_line_witness",
            "numeric",
            "read",
            """
            size_t m = n/2;
            int best = -1, witness = -1;
            for (size_t i = 0; i < m; ++i) for (size_t j = i+1; j < m; ++j) {
                int dx = (int)(p[2*j]&31)-(int)(p[2*i]&31);
                int dy = (int)(p[2*j+1]&31)-(int)(p[2*i+1]&31);
                int norm = (dx<0 ? -dx : dx)+(dy<0 ? -dy : dy);
                if (!norm) continue;
                int total = 0, largest = 0;
                for (size_t k = 0; k < m; ++k) {
                    int a = (int)(p[2*k]&31)-(int)(p[2*i]&31);
                    int b = (int)(p[2*k+1]&31)-(int)(p[2*i+1]&31);
                    int r = dx*b-dy*a; if (r < 0) r = -r;
                    total += r; if (r > largest) largest = r;
                }
                int loss = (16*(total-largest)+norm/2)/norm;
                if (best < 0 || loss < best) { best = loss; witness = (int)(32*i+j); }
            }
            return witness;
        """,
            read_cases([], [3, 3] * 4, [0, 0, 1, 2, 2, 4, 3, 6, 0, 7], [1, 2, 2, 2, 1, 2, 3, 4, 4, 3, 3]),
            stage=5,
            skills=("nested-loops", "rounding", "tie-breaking", "indirect-indexing"),
        ),
        Item(
            "t23",
            "thin_polyline",
            "grids",
            "write",
            """
            size_t m = n/2;
            if (m > 32) return -1;
            uint8_t alive[32];
            for (size_t k = 0; k < m; ++k) alive[k] = 1;
            size_t remain = m, target = 2+(x&15u);
            while (remain > target) {
                size_t prev = 0, mid = 1;
                while (!alive[mid]) ++mid;
                int best = 200000; size_t chosen = mid;
                for (size_t next = mid+1; next < m; ++next) if (alive[next]) {
                    int a = (int)p[2*mid]-p[2*prev], b = (int)p[2*mid+1]-p[2*prev+1];
                    int c = (int)p[2*next]-p[2*prev], d = (int)p[2*next+1]-p[2*prev+1];
                    int area = a*d-b*c; if (area < 0) area = -area;
                    if (area <= best) { best = area; chosen = mid; }
                    prev = mid; mid = next;
                }
                alive[chosen] = 0; --remain;
            }
            size_t out = 0;
            for (size_t k = 0; k < m; ++k) if (alive[k]) {
                p[out++] = p[2*k]; p[out++] = p[2*k+1];
            }
            return (int32_t)remain;
        """,
            write_cases(
                (0, []), (1, [0, 0, 1, 0, 2, 0, 3, 0, 4, 0, 255]), (0, [0, 0, 3, 3, 2, 1, 7, 2]), (2, range(64))
            ),
            stage=5,
            skills=("nested-loops", "indirect-indexing", "tie-breaking", "buffer-writes"),
        ),
        Item(
            "t24",
            "periodic_gate_alignment",
            "signal",
            "read",
            """
            if (!n) return -1;
            unsigned best = 1000000, answer = 0;
            for (unsigned phase = 0; phase < 5; ++phase) {
                unsigned clean = 0, slipped = 65535;
                for (size_t i = 0; i < n; ++i) {
                    unsigned pos = (unsigned)(i+phase)%5;
                    unsigned normal = pos < 2 ? 192 : 32, shifted = (pos+1)%5 < 2 ? 192 : 32;
                    unsigned e = p[i] < normal ? normal-p[i] : p[i]-normal;
                    unsigned f = p[i] < shifted ? shifted-p[i] : p[i]-shifted;
                    slipped = (slipped < clean+40 ? slipped : clean+40) + f;
                    clean += e;
                }
                unsigned s = slipped < clean, cost = s ? slipped : clean;
                if (cost < best) { best = cost; answer = 2*phase+s; }
            }
            return (int32_t)(best*16+answer);
        """,
            read_cases([], [112], [192, 192, 32, 32, 32] * 8, [192, 192, 32, 32, 192, 192, 32, 32, 32], [32] * 64),
            stage=5,
            skills=("recurrence", "nested-loops", "tie-breaking", "packed-output"),
        ),
        Item(
            "t25",
            "flood_arrival_levels",
            "grids",
            "read",
            """
            size_t cells = n-n%4;
            if (!cells || cells > 64) return -1;
            unsigned height[64];
            for (size_t i = 0; i < cells; ++i) height[i] = 256;
            height[0] = p[0];
            int changed;
            do {
                changed = 0;
                for (size_t i = 1; i < cells; ++i) {
                    unsigned low = 256;
                    if (i%4 && height[i-1] < low) low = height[i-1];
                    if (i%4 < 3 && height[i+1] < low) low = height[i+1];
                    if (i >= 4 && height[i-4] < low) low = height[i-4];
                    if (i+4 < cells && height[i+4] < low) low = height[i+4];
                    if (low < p[i]) low = p[i];
                    if (low < height[i]) { changed = 1; height[i] = low; }
                }
            } while (changed);
            unsigned largest = 0, witness = 0;
            for (size_t i = 0; i < cells; ++i) {
                unsigned delay = height[i]-p[i];
                if (delay >= largest) { largest = delay; witness = (unsigned)i; }
            }
            return (int32_t)(128*largest+witness);
        """,
            read_cases([], [1, 4, 1, 2], [2, 250, 1, 3, 1, 4, 4, 1, 2, 2, 2, 2], [0] * 64, [255, 128, 64, 0]),
            stage=5,
            skills=("recurrence", "indirect-indexing", "nested-loops", "tie-breaking"),
        ),
        Item(
            "t26",
            "segment_range_tariff",
            "optimization",
            "write",
            """
            if (n > 64) return -1;
            unsigned cost[65], width[65];
            cost[0] = 0;
            unsigned overhead = 1+(x&31u);
            for (size_t end = 1; end <= n; ++end) {
                unsigned low = 127, high = 0, best = 1000000;
                for (size_t len = 1; len <= end && len <= 8; ++len) {
                    unsigned v = p[end-len]&127u;
                    if (v < low) low = v;
                    if (v > high) high = v;
                    unsigned c = cost[end-len] + overhead + (unsigned)len*(high-low);
                    if (c <= best) { best = c; width[end] = (unsigned)len; }
                }
                cost[end] = best;
            }
            for (size_t i = 0; i < n; ++i) p[i] &= 127;
            for (size_t end = n; end; ) { end -= width[end]; p[end] |= 128; }
            return (int32_t)cost[n];
        """,
            write_cases((0, []), (2, [1, 2, 1, 99, 99]), (0, [128] * 10), (31, [0, 127] * 32)),
            stage=5,
            skills=("recurrence", "nested-loops", "tie-breaking", "buffer-writes"),
        ),
        Item(
            "t27",
            "two_depot_assignment",
            "optimization",
            "read",
            """
            size_t m = n/2;
            if (m < 2) return -1;
            int best = -1, selected = 0;
            for (size_t a = 0; a < m; ++a) for (size_t b = a+1; b < m; ++b) {
                int cost = 0, left = 0;
                for (size_t j = 0; j < m; ++j) {
                    int x = p[2*j], y = p[2*j+1];
                    int u = x-p[2*a], v = y-p[2*a+1], w = x-p[2*b], z = y-p[2*b+1];
                    int da = (u<0?-u:u)+(v<0?-v:v), db = (w<0?-w:w)+(z<0?-z:z);
                    if (da <= db) { cost += da; ++left; } else cost += db;
                }
                int imbalance = 2*left-(int)m;
                cost += 3*(imbalance < 0 ? -imbalance : imbalance);
                if (best < 0 || cost <= best) { best = cost; selected = (int)(32*a+b); }
            }
            return selected + best*1024;
        """,
            read_cases(
                [], [7, 7, 7, 7], [0, 0, 2, 0, 4, 0], [0, 0, 0, 0, 0, 0, 7, 7, 8, 8, 9, 9], [255, 255, 0, 0] * 16
            ),
            stage=5,
            skills=("nested-loops", "indirect-indexing", "tie-breaking", "packed-output"),
        ),
    ]
