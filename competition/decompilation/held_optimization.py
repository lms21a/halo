"""Fresh ordering, sequence and optimization problems for the held-out split."""

from corpus import Item, read_cases, scalar_cases, write_cases


def items() -> list[Item]:
    return [
        Item(
            "t55",
            "domino_catalog_rank",
            "ordering",
            "scalar",
            """
            unsigned a = x & 31, b = y & 31;
            unsigned hi = a > b ? a : b;
            return (int)(hi * (hi + 1) / 2 + (a + b - hi));
        """,
            scalar_cases((0, 0), (0, 3), (3, 0), (8, 8), (31, 31), (32, 33)),
            stage=1,
            skills=("ordering", "bit-fields"),
        ),
        Item(
            "t56",
            "compare_mirrored_ends",
            "ordering",
            "read",
            """
            for (size_t i = 0; i < n / 2; ++i) {
                if (p[i] < p[n-1-i]) return -(int)(i+1);
                if (p[i] > p[n-1-i]) return (int)(i+1);
            }
            return 0;
        """,
            read_cases([], [0], [1, 3, 1], [1, 2, 3, 1], [2, 1], [7] * 64),
            stage=2,
            skills=("early-exit", "ordering", "bounds"),
        ),
        Item(
            "t57",
            "distance_since_beacon",
            "sequences",
            "write",
            """
            unsigned last=0, longest=0;
            for (size_t i=0; i<n; ++i) {
                unsigned distance=(unsigned)i+1-last;
                if ((p[i] & (x&255)) != 0) { last=(unsigned)i+1; distance=0; }
                if (distance>longest) longest=distance;
                p[i]=(uint8_t)distance;
            }
            return (int)longest;
        """,
            write_cases((0, []), (1, [2, 1, 4, 4, 3]), (0, [255] * 64), (255, [0, 1, 0, 0])),
            stage=2,
            skills=("loop-state", "buffer-writes", "bit-fields"),
        ),
        Item(
            "t58",
            "discounted_prefix_budget",
            "optimization",
            "read",
            """
            if (!n) return 0;
            unsigned total = 0, top = 0, top_at = 0;
            for (size_t i = 1; i < n; ++i) {
                total += p[i];
                if (p[i] >= top) { top = p[i]; top_at = (unsigned)i; }
                if (total - top / 2 > p[0]) return -(int)i;
            }
            return (int)((total - top / 2) * 128 + top_at);
        """,
            read_cases([], [0], [5, 10], [5, 11], [4, 10], [9, 4, 4, 4], [255, 255, 255]),
            stage=3,
            skills=("rounding", "early-exit", "tie-breaking", "packed-output"),
        ),
        Item(
            "t59",
            "first_absent_pair_sum",
            "sequences",
            "read",
            """
            uint32_t singles = 0, pairs = 0;
            for (size_t i = 0; i < n; ++i) {
                unsigned v = p[i] & 31;
                pairs |= singles << v;
                singles |= 1u << v;
            }
            for (unsigned k = 0; k < 32; ++k)
                if (!(pairs & (1u << k))) return (int)k;
            return 32;
        """,
            read_cases([], [0], [0, 0], [0, 0, 1, 2], [31, 0, 32, 33], list(range(32)) + [0]),
            stage=3,
            skills=("bit-fields", "loop-state", "early-exit"),
        ),
        Item(
            "t60",
            "interleave_three_piles",
            "ordering",
            "write",
            """
            if (n > 64) return -1;
            uint8_t old[64];
            for (size_t i = 0; i < n; ++i) old[i] = p[i];
            size_t w = 0;
            for (unsigned k = 0; k < 3; ++k) {
                unsigned pile = ((x % 3) + k) % 3;
                for (size_t i = pile; i < n; i += 3) p[w++] = old[i];
            }
            int changes = 0;
            for (size_t i = 0; i < n; ++i) changes += old[i] != p[i];
            return changes;
        """,
            write_cases((0, []), (1, [9]), (2, list(range(8))), (4, [1, 2, 1, 2]), (9, list(range(64)))),
            stage=3,
            skills=("buffer-writes", "indirect-indexing", "nested-loops"),
        ),
        Item(
            "t61",
            "single_removal_order",
            "ordering",
            "read",
            """
            size_t fault = n;
            for (size_t i = 1; i < n; ++i)
                if (p[i-1] >= p[i]) { fault = i; break; }
            if (fault == n) return -1;
            for (size_t cut = fault - 1; cut <= fault; ++cut) {
                int prev = -1, valid = 1;
                for (size_t i = 0; i < n; ++i) if (i != cut) {
                    if (prev >= p[i]) valid = 0;
                    prev = p[i];
                }
                if (valid) return (int)cut;
            }
            return -2;
        """,
            read_cases([], [0, 1], [1, 1], [1, 4, 2, 3], [1, 2, 0, 3], [3, 2, 1]),
            stage=3,
            skills=("ordering", "tie-breaking", "nested-loops"),
        ),
        Item(
            "t62",
            "weighted_dock_location",
            "optimization",
            "read",
            """
            if (n < 2) return -1;
            int best = 0x7fffffff, at = 0;
            for (size_t i = 0; i+1 < n; i+=2) {
                int cost = 0;
                for (size_t j = 0; j+1 < n; j+=2) {
                    int d = (int)p[i] - p[j];
                    cost += (d < 0 ? -d : d) * (p[j+1] & 15);
                }
                if (cost < best || (cost == best && p[i] < at)) { best = cost; at = p[i]; }
            }
            return best * 256 + at;
        """,
            read_cases([], [1], [7, 0, 2, 0], [9, 1, 0, 1], [2, 4, 9, 1, 0, 5, 99]),
            stage=4,
            skills=("tie-breaking", "nested-loops", "packed-output"),
        ),
        Item(
            "t63",
            "least_suffix_cycle",
            "ordering",
            "read",
            """
            if (!n) return -1;
            size_t best = 0;
            for (size_t i = 1; i < n; ++i) {
                size_t k = 0;
                while (k < n && p[(i+k)%n] == p[(best+k)%n]) ++k;
                if (k == n || p[(i+k)%n] < p[(best+k)%n]) best = i;
            }
            return (int)best;
        """,
            read_cases([], [7], [2, 1, 2, 1], [1, 2, 1, 1], [3] * 64),
            stage=4,
            skills=("ordering", "tie-breaking", "nested-loops", "indirect-indexing"),
        ),
        Item(
            "t64",
            "divisor_chain_links",
            "sequences",
            "write",
            """
            if (n > 64) return -1;
            unsigned lengths[64], parent[64], leader = 0;
            for (size_t i = 0; i < n; ++i) {
                lengths[i] = 1; parent[i] = 255;
                for (size_t j = 0; j < i; ++j)
                    if (p[j] && p[j] < p[i] && p[i] % p[j] == 0 && lengths[j]+1 >= lengths[i]) {
                        lengths[i] = lengths[j]+1; parent[i] = (unsigned)j;
                    }
                if (lengths[i] > lengths[leader]) leader = (unsigned)i;
            }
            for (size_t i = 0; i < n; ++i) p[i] = (uint8_t)parent[i];
            return n ? (int)(lengths[leader] * 64 + leader) : -1;
        """,
            write_cases((0, []), (0, [0, 0]), (0, [1, 2, 3, 6]), (0, [1, 1, 2, 4, 8]), (0, list(range(64)))),
            stage=4,
            skills=("recurrence", "tie-breaking", "buffer-writes", "nested-loops"),
        ),
        Item(
            "t65",
            "interval_coverage_islands",
            "sequences",
            "read",
            """
            int delta[33] = {0};
            for (size_t i = 0; i+1 < n; i+=2) {
                unsigned a = p[i]&31, b = p[i+1]&31;
                if (a > b) { unsigned t=a; a=b; b=t; }
                ++delta[a]; --delta[b+1];
            }
            int count=0, top=0, groups=0, last=-1;
            for (int i=0; i<32; ++i) {
                int old=count; count+=delta[i];
                if (count>top) { top=count; groups=1; last=i; }
                else if (top && count==top && old!=top) { ++groups; last=i; }
            }
            return top ? top*2048 + groups*32 + last : -1;
        """,
            read_cases([], [9], [2, 3, 6, 5], [0, 3, 3, 1], [31, 0, 0, 0, 31, 31]),
            stage=4,
            skills=("indirect-indexing", "recurrence", "bounds", "packed-output"),
        ),
        Item(
            "t66",
            "balanced_ring_arc",
            "optimization",
            "read",
            """
            if (!n) return -1;
            int best=100000, len=0, start=0;
            for (size_t i=0; i<n; ++i) {
                int sum=0;
                for (size_t k=1; k<=n; ++k) {
                    sum += (int)(p[(i+k-1)%n] & 31)-16;
                    int d=sum<0?-sum:sum;
                    if (d<best || (d==best && (int)k>len)) { best=d; len=(int)k; start=(int)i; }
                }
            }
            return (best*65 + len)*64 + start;
        """,
            read_cases([], [16], [15, 18, 15], [19, 17, 13], [16] * 64),
            stage=4,
            skills=("nested-loops", "tie-breaking", "signedness", "packed-output"),
        ),
        Item(
            "t67",
            "shelf_pile_labels",
            "ordering",
            "write",
            """
            if (n>64) return -1;
            unsigned top[64], piles=0;
            for (size_t i=0; i<n; ++i) {
                unsigned v=p[i], chosen=piles;
                for (unsigned j=0; j<piles; ++j)
                    if (top[j]>=v && (chosen==piles || top[j]<top[chosen])) chosen=j;
                if (chosen==piles) ++piles;
                top[chosen]=v; p[i]=(uint8_t)chosen;
            }
            return (int)piles;
        """,
            write_cases((0, []), (0, [3, 4, 3, 1, 4]), (0, [8] * 8), (0, list(range(64)))),
            stage=4,
            skills=("ordering", "indirect-indexing", "nested-loops", "buffer-writes"),
        ),
        Item(
            "t68",
            "least_cost_splices",
            "optimization",
            "read",
            """
            if (n>64) return -1;
            unsigned pool[64];
            for (size_t i=0; i<n; ++i) pool[i]=p[i];
            unsigned expense=0;
            while (n>1) {
                unsigned sum=0;
                for (int pick=0; pick<2; ++pick) {
                    size_t low=0;
                    for (size_t i=1; i<n; ++i) if (pool[i]<pool[low]) low=i;
                    sum+=pool[low]; pool[low]=pool[--n];
                }
                expense+=sum; pool[n++]=sum;
            }
            return (int)expense;
        """,
            read_cases([], [4], [8, 1, 3], [0, 0, 2, 2], [255] * 64),
            stage=4,
            skills=("ordering", "nested-loops", "indirect-indexing", "recurrence"),
        ),
        Item(
            "t69",
            "shared_alphabet_boundaries",
            "sequences",
            "read",
            """
            if (n>64 || !n) return 0;
            unsigned labels=1+(p[0]&7), full=(1u<<labels)-1, seen=0, epochs=0;
            uint8_t boundary[64]={0};
            for (size_t i=1; i<n; ++i) {
                unsigned key=p[i]&7;
                if (key<labels) seen |= 1u<<key;
                if (seen==full) { ++epochs; boundary[i]=1; seen=0; }
            }
            unsigned shared=0, last=0;
            seen=0;
            for (size_t i=n; i>1; --i) {
                unsigned key=p[i-1]&7;
                if (key<labels) seen|=1u<<key;
                if (seen==full) {
                    if (boundary[i-2]) { ++shared; last=(unsigned)i-2; }
                    seen=0;
                }
            }
            return (int)((epochs*64+shared)*64+last);
        """,
            read_cases([], [0], [1, 1, 0, 3, 1], [0, 7, 0, 0], [2, 2, 1, 0, 1, 2]),
            stage=4,
            skills=("bit-fields", "state-machine", "packed-output"),
        ),
        Item(
            "t70",
            "linked_trail_rendezvous",
            "sequences",
            "read",
            """
            if (n<3 || n>64) return -1;
            unsigned count=(unsigned)n-2, at=p[0]%count;
            int steps[64];
            for (unsigned i=0; i<count; ++i) steps[i]=-1;
            for (int k=0; steps[at]<0; ++k) { steps[at]=k; at=p[at+2]%count; }
            at=p[1]%count;
            int best=1000, result=-1;
            for (unsigned k=0; k<count; ++k) {
                if (steps[at]>=0 && steps[at]+(int)k<best) { best=steps[at]+(int)k; result=(int)at; }
                at=p[at+2]%count;
            }
            return result<0 ? -1 : best*64 + result;
        """,
            read_cases([], [0, 0], [0, 1, 0, 1], [0, 1, 1, 2, 2], [0, 2, 1, 2, 0]),
            stage=4,
            skills=("indirect-indexing", "loop-state", "tie-breaking", "packed-output"),
        ),
        Item(
            "t71",
            "two_depot_partition",
            "optimization",
            "write",
            """
            if (!n || n>64) return -1;
            uint8_t sorted[64];
            for (size_t i=0; i<n; ++i) {
                size_t j=i;
                while (j && sorted[j-1]>p[i]) { sorted[j]=sorted[j-1]; --j; }
                sorted[j]=p[i];
            }
            int best=20000, left=0, right=0;
            for (size_t cut=1; cut<=n; ++cut) {
                int a=sorted[(cut-1)/2], b=cut<n?sorted[(cut+n-1)/2]:a, cost=0;
                for (size_t j=0; j<n; ++j) {
                    int diff=(int)sorted[j]-(j<cut?a:b);
                    cost+=diff<0?-diff:diff;
                }
                if (cost<best || (cost==best && b-a>right-left)) { best=cost; left=a; right=b; }
            }
            for (size_t i=0; i<n; ++i) {
                int da=(int)p[i]-left, db=(int)p[i]-right;
                p[i]=(uint8_t)((da<0?-da:da)<=(db<0?-db:db)?left:right);
            }
            return best;
        """,
            write_cases((0, []), (0, [13]), (0, [0, 5, 10]), (0, [0, 8, 8, 12, 16]), (0, [255, 0] * 32)),
            stage=5,
            skills=("ordering", "tie-breaking", "nested-loops", "buffer-writes"),
        ),
        Item(
            "t72",
            "cable_tree_hub",
            "optimization",
            "read",
            """
            unsigned m=(unsigned)(n/2);
            if (!m || m>32) return -1;
            unsigned distance[32], parent[32], degree[32]={0}, used=0, weight=0;
            for (unsigned i=0; i<m; ++i) distance[i]=1024;
            distance[0]=0;
            for (unsigned k=0; k<m; ++k) {
                unsigned at=m;
                for (unsigned j=0; j<m; ++j)
                    if (!(used&(1u<<j)) && (at==m || distance[j]<distance[at])) at=j;
                used |= 1u<<at;
                if (k) { ++degree[parent[at]]; ++degree[at]; weight+=distance[at]; }
                for (unsigned j=0; j<m; ++j) if (!(used&(1u<<j))) {
                    int dx=(int)p[2*at]-p[2*j], dy=(int)p[2*at+1]-p[2*j+1];
                    unsigned d=(unsigned)((dx<0?-dx:dx)+(dy<0?-dy:dy));
                    if (d<=distance[j]) { distance[j]=d; parent[j]=at; }
                }
            }
            unsigned winner=0;
            for (unsigned j=1; j<m; ++j) if (degree[j]>degree[winner]) winner=j;
            return (int)((weight*32 + degree[winner])*32 + winner);
        """,
            read_cases([], [9], [1, 1], [0, 0, 1, 0, 0, 1, 1, 1], [0, 0] * 32, [0, 0, 255, 255]),
            stage=5,
            skills=("indirect-indexing", "nested-loops", "tie-breaking", "packed-output"),
        ),
        Item(
            "t73",
            "cyclic_preference_matching",
            "ordering",
            "write",
            """
            unsigned m=(unsigned)(n/2);
            if (!m || m>32) return -1;
            unsigned holder[32], attempts[32]={0}, proposals=0;
            for (unsigned i=0; i<m; ++i) holder[i]=m;
            for (unsigned newcomer=0; newcomer<m; ++newcomer) {
                unsigned person=newcomer;
                while (person<m) {
                    unsigned slot=((unsigned)p[person]+attempts[person]++)%m;
                    unsigned old=holder[slot], favorite=p[m+slot]%m;
                    ++proposals;
                    if (old==m || (person+m-favorite)%m < (old+m-favorite)%m) {
                        holder[slot]=person; person=old;
                    }
                }
            }
            for (unsigned i=0; i<m; ++i) {
                p[m+i]=(uint8_t)holder[i]; p[holder[i]]=(uint8_t)i;
            }
            return (int)proposals;
        """,
            write_cases((0, []), (0, [1]), (0, [1, 0]), (0, [0, 0, 0, 1, 2, 2]), (0, [9, 2, 1, 4, 8]), (0, [0] * 64)),
            stage=5,
            skills=("ordering", "indirect-indexing", "nested-loops", "buffer-writes"),
        ),
        Item(
            "t74",
            "prerequisite_waves",
            "ordering",
            "write",
            """
            unsigned m=n<8?(unsigned)n:8, full=(1u<<m)-1, done=0, waves=0, peak=0;
            uint8_t when[8];
            while (done!=full) {
                unsigned next=0, ready=0;
                for (unsigned j=0; j<m; ++j) {
                    if ((done&(1u<<j)) || ((p[j]&full)&~done)) continue;
                    next|=1u<<j; ++ready; when[j]=(uint8_t)waves;
                }
                if (!ready) break;
                if (ready>peak) peak=ready;
                ++waves; done|=next;
            }
            for (unsigned j=0; j<m; ++j) p[j]=(done&(1u<<j))?when[j]:255;
            return (int)((waves*16+peak)*256 + (full^done));
        """,
            write_cases(
                (0, []),
                (0, [0, 1, 1, 6]),
                (0, [2, 1, 0]),
                (0, [1]),
                (0, [0] * 10),
                (0, [0, 1, 2, 4, 8, 16, 32, 64]),
                (0, [6, 4, 2, 0, 8, 16]),
            ),
            alphabet=bytes([0, 0, 0, 1, 2, 4, 8, 16, 32, 64]),
            stage=5,
            skills=("recurrence", "bit-fields", "nested-loops", "buffer-writes"),
        ),
        Item(
            "t75",
            "weighted_search_tree",
            "optimization",
            "read",
            """
            unsigned m=n<12?(unsigned)n:12;
            if (!m) return -1;
            unsigned prefix[13]={0}, cost[13][13], root=0;
            for (unsigned i=0; i<m; ++i) prefix[i+1]=prefix[i]+p[i];
            for (unsigned i=0; i<=m; ++i) cost[i][i]=0;
            for (unsigned len=1; len<=m; ++len) for (unsigned a=0; a+len<=m; ++a) {
                unsigned b=a+len, best=100000, chosen=a;
                for (unsigned j=a; j<b; ++j) {
                    unsigned candidate=cost[a][j]+cost[j+1][b]+prefix[b]-prefix[a];
                    if (candidate<=best) { best=candidate; chosen=j; }
                }
                cost[a][b]=best;
                if (len==m) root=chosen;
            }
            return (int)(cost[0][m]*16+root);
        """,
            read_cases([], [5], [1, 1], [2, 8, 2], [0] * 12, [255] * 13),
            stage=5,
            skills=("recurrence", "nested-loops", "tie-breaking", "packed-output"),
        ),
        Item(
            "t76",
            "end_game_draft",
            "optimization",
            "write",
            """
            unsigned m=n<16?(unsigned)n:16;
            if (!m) return 0;
            int score[16][16];
            unsigned take_left[16]={0};
            for (unsigned a=0; a<m; ++a) score[a][a]=p[a]&63;
            for (unsigned span=2; span<=m; ++span) for (unsigned a=0; a+span<=m; ++a) {
                unsigned b=a+span-1;
                int left=(int)(p[a]&63)-score[a+1][b], right=(int)(p[b]&63)-score[a][b-1];
                if (left>right || (left==right && (x&1))) { score[a][b]=left; take_left[a]|=1u<<b; }
                else score[a][b]=right;
            }
            unsigned a=0, b=m-1;
            for (unsigned turn=0; turn<m; ++turn) {
                unsigned pos=(a==b || (take_left[a]&(1u<<b)))?a++:b--;
                p[pos]=(uint8_t)((p[pos]&63) | ((turn&1)?128:64));
            }
            return score[0][m-1];
        """,
            write_cases((0, []), (0, [200]), (0, [5, 5]), (1, [5, 5]), (0, [8, 15, 3, 7]), (0, list(range(20)))),
            stage=5,
            skills=("recurrence", "tie-breaking", "indirect-indexing", "buffer-writes"),
        ),
        Item(
            "t77",
            "duplicate_token_transport",
            "ordering",
            "read",
            """
            if ((n&1u) || n>64) return -1;
            unsigned m=(unsigned)n/2, taken=0, perm[32], inversions=0;
            for (unsigned i=0; i<m; ++i) {
                unsigned j=0;
                while (j<m && ((taken&(1u<<j)) || p[i]!=p[m+j])) ++j;
                if (j==m) return -(int)(i+2);
                perm[i]=j; taken|=1u<<j;
                for (unsigned k=0; k<i; ++k) inversions+=perm[k]>j;
            }
            unsigned seen=0, cycles=0;
            for (unsigned i=0; i<m; ++i) if (!(seen&(1u<<i))) {
                unsigned at=i;
                do { seen|=1u<<at; at=perm[at]; } while (at!=i);
                ++cycles;
            }
            return (int)(inversions*64 + m-cycles);
        """,
            read_cases(
                [],
                [1],
                [1, 2, 3, 3, 1, 2],
                [1, 1, 2, 1, 2, 1],
                [2, 1],
                [1] * 64,
                list(range(32)) + list(range(31, -1, -1)),
                [0, 1] * 16 + [1, 0] * 16,
            ),
            alphabet=bytes([0, 1]),
            stage=5,
            skills=("ordering", "indirect-indexing", "nested-loops", "error-contract"),
        ),
        Item(
            "t78",
            "deadline_admission",
            "optimization",
            "write",
            """
            unsigned m=(unsigned)(n/2);
            if (m>32) return -1;
            unsigned order[32], kept=0, elapsed=0;
            for (unsigned i=0; i<m; ++i) {
                unsigned j=i;
                while (j && p[2*order[j-1]+1]>p[2*i+1]) { order[j]=order[j-1]; --j; }
                order[j]=i;
            }
            for (unsigned k=0; k<m; ++k) {
                unsigned i=order[k]; kept|=1u<<i; elapsed+=p[2*i];
                if (elapsed>p[2*i+1]) {
                    unsigned loser=i;
                    for (unsigned j=0; j<m; ++j) if (kept&(1u<<j))
                        if (p[2*j]>p[2*loser] || (p[2*j]==p[2*loser] && j>loser)) loser=j;
                    kept^=1u<<loser; elapsed-=p[2*loser];
                }
            }
            unsigned finish=0, accepted=0;
            for (unsigned k=0; k<m; ++k) {
                unsigned i=order[k];
                if (kept&(1u<<i)) { ++accepted; finish+=p[2*i]; p[2*i+1]=(uint8_t)finish; }
                else p[2*i+1]=255;
            }
            return (int)(accepted*256+elapsed);
        """,
            write_cases((0, []), (0, [2, 1]), (0, [4, 4, 2, 5, 2, 5]), (0, [2, 2, 2, 2, 1]), (0, [0, 0] * 32)),
            stage=5,
            skills=("ordering", "tie-breaking", "indirect-indexing", "buffer-writes"),
        ),
        Item(
            "t79",
            "palindrome_partition_marks",
            "sequences",
            "write",
            """
            unsigned m=n<32?(unsigned)n:32, end[33], parts[33]={0}, masks[32];
            for (unsigned k=m; k>0; --k) {
                unsigned a=k-1; masks[a]=0;
                for (unsigned b=a; b<m; ++b)
                    if ((p[a]&127)==(p[b]&127) && (b-a<2 || (masks[a+1]&(1u<<(b-1)))))
                        masks[a]|=1u<<b;
            }
            for (unsigned b=1; b<=m; ++b) {
                parts[b]=33;
                for (unsigned a=0; a<b; ++a)
                    if ((masks[a]&(1u<<(b-1))) && parts[a]+1<parts[b]) {
                        parts[b]=parts[a]+1; end[b]=a;
                    }
            }
            for (unsigned i=0; i<m; ++i) p[i]&=127;
            for (unsigned b=m; b; b=end[b]) p[b-1]|=128;
            return (int)parts[m];
        """,
            write_cases((0, []), (0, [255]), (0, [1, 2, 1, 2]), (0, [1, 1, 2, 1]), (0, [1] * 33)),
            stage=5,
            skills=("recurrence", "indirect-indexing", "tie-breaking", "buffer-writes"),
        ),
        Item(
            "t80",
            "minimax_page_breaks",
            "optimization",
            "write",
            """
            unsigned m=n<24?(unsigned)n:24;
            if (!m) return 0;
            unsigned pages=1+(x%4);
            if (pages>m) pages=m;
            unsigned pref[25]={0}, dp[5][25], choice[5][25];
            for (unsigned i=0; i<m; ++i) { pref[i+1]=pref[i]+(p[i]&127); dp[1][i+1]=pref[i+1]; }
            for (unsigned k=2; k<=pages; ++k) for (unsigned b=k; b<=m; ++b) {
                unsigned best=10000;
                for (unsigned a=k-1; a<b; ++a) {
                    unsigned tail=pref[b]-pref[a];
                    unsigned value=dp[k-1][a]>tail?dp[k-1][a]:tail;
                    if (value<=best) { best=value; choice[k][b]=a; }
                }
                dp[k][b]=best;
            }
            for (unsigned i=0; i<m; ++i) p[i]&=127;
            for (unsigned k=pages,b=m; k>1; --k) { b=choice[k][b]; p[b]|=128; }
            p[0]|=128;
            return (int)dp[pages][m];
        """,
            write_cases(
                (1, []), (3, [250]), (1, [1, 1, 1]), (2, [0, 0, 0, 0]), (1, [9, 1, 1, 1]), (3, list(range(30)))
            ),
            stage=5,
            skills=("recurrence", "nested-loops", "tie-breaking", "buffer-writes"),
        ),
    ]
