"""Stage 3-5 ASCII text parsing, rewriting, and matching C11 functions for RL decompilation."""

from corpus import Item, read_cases, write_cases


def items() -> list[Item]:
    rows: list[Item] = []

    def add(
        number: int, stage: int, name: str, kind: str, skills: str, body: str, cases, alphabet: bytes = b""
    ) -> None:
        rows.append(
            Item(
                f"r{number:03d}",
                name,
                "text",
                kind,
                body,
                cases,
                alphabet=alphabet,
                stage=stage,
                skills=tuple(skills.split()),
            )
        )

    # --- Stage 3 (6 functions: r139..r144) ---

    add(
        139,
        3,
        "collapse_ws_trim_edges",
        "write",
        "state-machine buffer-writes loop-state bit-fields",
        """
        uint8_t sep = ((x & 1u) != 0u) ? (uint8_t)'_' : (uint8_t)' ';
        int fold = ((x & 2u) != 0u);
        size_t w = 0;
        int need_sep = 0;
        for (size_t i = 0; i < n; i++) {
            uint8_t c = p[i];
            int ws = (c == ' ' || c == '\\t' || c == '\\r' || c == '\\n');
            if (ws) {
                if (w > 0u) need_sep = 1;
            } else {
                if (need_sep) {
                    p[w++] = sep;
                    need_sep = 0;
                }
                if (fold && c >= 'A' && c <= 'Z') c = (uint8_t)(c + 32u);
                p[w++] = c;
            }
        }
        return (int32_t)w;
        """,
        write_cases(
            (0, b""),
            (0, b"   \t\r\n  "),
            (0, b"  Hello   \t World  "),
            (1, b"\tAlpha\n\nBeta\r\nGamma "),
            (3, b"  Foo   BAR\tBaz  "),
            (2, b"NoSpacesXYZ"),
        ),
        b"abcXYZ012 \t\n\r_-",
    )

    add(
        140,
        3,
        "parse_signed_base_literal",
        "read",
        "state-machine signedness bounds error-contract",
        """
        size_t i = 0;
        while (i < n && (p[i] == ' ' || p[i] == '\\t')) i++;
        if (i >= n) return -100001;
        int neg = 0;
        if (p[i] == '-') {
            neg = 1;
            i++;
        } else if (p[i] == '+') {
            i++;
        }
        int base = 10;
        if (i + 1u < n && p[i] == '0') {
            if (p[i + 1u] == 'x' || p[i + 1u] == 'X') {
                base = 16;
                i += 2u;
            } else if (p[i + 1u] == 'o' || p[i + 1u] == 'O') {
                base = 8;
                i += 2u;
            }
        }
        int64_t val = 0;
        int digits = 0;
        while (i < n) {
            uint8_t c = p[i];
            int d = -1;
            if (c >= '0' && c <= '9') d = (int)(c - '0');
            else if (c >= 'a' && c <= 'f') d = (int)(c - 'a') + 10;
            else if (c >= 'A' && c <= 'F') d = (int)(c - 'A') + 10;
            if (d < 0 || d >= base) break;
            val = val * (int64_t)base + (int64_t)d;
            digits = 1;
            if (neg) {
                if (-val < -32768) return -100002;
            } else {
                if (val > 32767) return -100002;
            }
            i++;
        }
        if (!digits) return -100001;
        while (i < n && (p[i] == ' ' || p[i] == '\\t')) i++;
        if (i < n) return -100003;
        return (int32_t)(neg ? -val : val);
        """,
        read_cases(
            b"",
            b"   ",
            b"  -0x8000 ",
            b"0x7FFF",
            b"0x8000",
            b"+0o77",
            b"0o88",
            b"-0x",
            b"  1234x",
            b"0",
        ),
        b" +-0123789aAfFxXoO\t\n",
    )

    add(
        141,
        3,
        "strip_line_comments_hash_or_slash",
        "write",
        "state-machine buffer-writes loop-state",
        """
        uint32_t mode = x & 1u;
        size_t w = 0;
        int in_q = 0;
        int in_c = 0;
        for (size_t i = 0; i < n; i++) {
            uint8_t c = p[i];
            if (in_c) {
                if (c == '\\n') {
                    in_c = 0;
                    p[w++] = c;
                }
                continue;
            }
            if (c == '\\n') {
                in_q = 0;
                p[w++] = c;
                continue;
            }
            if (!in_q) {
                if (mode == 0u && c == '#') {
                    in_c = 1;
                    continue;
                }
                if (mode == 1u && c == '/' && i + 1u < n && p[i + 1u] == '/') {
                    in_c = 1;
                    i++;
                    continue;
                }
            }
            if (c == '"') in_q = !in_q;
            p[w++] = c;
        }
        return (int32_t)w;
        """,
        write_cases(
            (0, b""),
            (0, b'a=1 # drop me\nb="#keep" # drop\n'),
            (1, b'x=a/b // note\ny="//stay"//gone'),
            (0, b"# full line\nok"),
            (1, b"/// triple\n/single/"),
            (1, b'"unclosed // stay\n// gone'),
        ),
        b'ab01 #/"\n\t',
    )

    add(
        142,
        3,
        "count_valid_c_identifiers",
        "read",
        "state-machine loop-state packed-output",
        """
        int32_t valid = 0;
        int32_t invalid = 0;
        size_t i = 0;
        while (i < n) {
            while (i < n && (p[i] == ' ' || p[i] == '\\t' || p[i] == '\\n' || p[i] == ',' || p[i] == ';')) i++;
            if (i >= n) break;
            size_t start = i;
            int ok = 1;
            while (i < n && !(p[i] == ' ' || p[i] == '\\t' || p[i] == '\\n' || p[i] == ',' || p[i] == ';')) {
                uint8_t c = p[i];
                int alpha = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
                int digit = (c >= '0' && c <= '9');
                if (i == start) {
                    if (!alpha) ok = 0;
                } else {
                    if (!alpha && !digit) ok = 0;
                }
                i++;
            }
            if (ok) valid++;
            else invalid++;
        }
        return (valid << 8) | (invalid & 0xFF);
        """,
        read_cases(
            b"",
            b" ,;\t\n ",
            b"_foo bar123 Z_9",
            b"9abc -bad a-b ok_1",
            b"a,1b;c_2;_",
            b"x!y _0 0_",
        ),
        b"aAzZ09_ -!,\t\n;",
    )

    add(
        143,
        3,
        "trim_common_line_indent",
        "write",
        "bounds buffer-writes loop-state packed-output",
        """
        uint32_t min_ind = 255u;
        int has_nonblank = 0;
        size_t i = 0;
        while (i < n) {
            uint32_t sp = 0u;
            while (i < n && p[i] == ' ') {
                sp++;
                i++;
            }
            int nonblank = 0;
            while (i < n && p[i] != '\\n') {
                if (p[i] != ' ' && p[i] != '\\t') nonblank = 1;
                i++;
            }
            if (nonblank) {
                if (!has_nonblank || sp < min_ind) min_ind = sp;
                has_nonblank = 1;
            }
            if (i < n && p[i] == '\\n') i++;
        }
        uint32_t dedent = has_nonblank ? min_ind : 0u;
        uint32_t cap = x & 0x1Fu;
        if (cap > 0u && dedent > cap) dedent = cap;
        size_t w = 0;
        i = 0;
        while (i < n) {
            uint32_t skipped = 0u;
            while (i < n && p[i] == ' ' && skipped < dedent) {
                skipped++;
                i++;
            }
            while (i < n && p[i] != '\\n') p[w++] = p[i++];
            if (i < n && p[i] == '\\n') p[w++] = p[i++];
        }
        return ((int32_t)dedent << 8) | (int32_t)(w & 0xFFu);
        """,
        write_cases(
            (0, b""),
            (0, b"   \n  \t\n"),
            (0, b"    a\n      b\n  \n    c"),
            (2, b"    a\n      b\n    c"),
            (0, b"  x\ny\n  z"),
            (5, b"   one\n     two\n"),
        ),
        b"   abc01\n\t",
    )

    add(
        144,
        3,
        "longest_balanced_paren_span",
        "read",
        "nested-loops state-machine early-exit loop-state",
        """
        int32_t best = 0;
        int32_t balanced = 0;
        for (size_t i = 0; i < n; i++) {
            if (p[i] != '(') continue;
            int32_t depth = 0;
            int32_t local_best = 0;
            for (size_t j = i; j < n; j++) {
                if (p[j] == '(') {
                    depth++;
                } else if (p[j] == ')') {
                    depth--;
                    if (depth < 0) break;
                    if (depth == 0) {
                        local_best = (int32_t)(j - i + 1u);
                        balanced++;
                    }
                }
            }
            if (local_best > best) best = local_best;
        }
        return (best << 8) | (balanced & 0xFF);
        """,
        read_cases(
            b"",
            b"abc",
            b"(((",
            b")))",
            b")((a)b)(",
            b"(a)(b(c))",
            b"((()))()",
        ),
        b"()a0 ",
    )

    # --- Stage 4 (7 functions: r145..r151) ---

    add(
        145,
        4,
        "csv_quoted_field_metrics",
        "read",
        "state-machine error-contract bounds packed-output",
        """
        if (n == 0u) return 0;
        int32_t fields = 0;
        int32_t max_len = 0;
        int32_t total = 0;
        size_t i = 0;
        while (1) {
            fields++;
            int32_t cur = 0;
            if (i < n && p[i] == '"') {
                i++;
                int closed = 0;
                while (i < n) {
                    if (p[i] == '"') {
                        if (i + 1u < n && p[i + 1u] == '"') {
                            cur++;
                            i += 2u;
                        } else {
                            closed = 1;
                            i++;
                            break;
                        }
                    } else {
                        cur++;
                        i++;
                    }
                }
                if (!closed) return -3;
                if (i < n && p[i] != ',') return -2;
            } else {
                while (i < n && p[i] != ',') {
                    if (p[i] == '"') return -1;
                    cur++;
                    i++;
                }
            }
            total += cur;
            if (cur > max_len) max_len = cur;
            if (i >= n) break;
            i++;
        }
        return (fields << 16) | ((max_len & 0xFF) << 8) | (total & 0xFF);
        """,
        read_cases(
            b"",
            b"a,bb,ccc",
            b",",
            b'"a,b","c""d",e',
            b'a"b,c',
            b'"ok"bad,x',
            b'"unclosed',
            b'"",',
        ),
        b'abc01," ',
    )

    add(
        146,
        4,
        "camel_to_snake_inplace",
        "write",
        "state-machine bounds buffer-writes error-contract",
        """
        uint8_t tmp[128];
        size_t need = 0;
        for (size_t i = 0; i < n; i++) {
            uint8_t c = p[i];
            int is_up = (c >= 'A' && c <= 'Z');
            if (is_up && i > 0u) {
                uint8_t prev = p[i - 1u];
                int prev_ld = (prev >= 'a' && prev <= 'z') || (prev >= '0' && prev <= '9');
                int prev_up = (prev >= 'A' && prev <= 'Z');
                int next_lo = (i + 1u < n && p[i + 1u] >= 'a' && p[i + 1u] <= 'z');
                if (prev_ld || (prev_up && next_lo)) {
                    tmp[need++] = '_';
                }
            }
            tmp[need++] = c;
        }
        if (need > n && (x & 1u) != 0u) return -1;
        size_t out_len = (need <= n) ? need : n;
        for (size_t k = 0; k < out_len; k++) {
            uint8_t c = tmp[k];
            if (c >= 'A' && c <= 'Z') c = (uint8_t)(c + 32u);
            p[k] = c;
        }
        return (int32_t)out_len;
        """,
        write_cases(
            (0, b""),
            (1, b"camelCase"),
            (0, b"camelCase"),
            (1, b"HTTPServer"),
            (0, b"getHTTP2Url"),
            (1, b"already_snake"),
            (0, b"A1B2C"),
        ),
        b"abcXYZ012_- ",
    )

    add(
        147,
        4,
        "xml_tag_balance_depth_score",
        "read",
        "state-machine bit-fields indirect-indexing error-contract",
        """
        uint32_t stk[16];
        size_t top = 0;
        int32_t max_d = 0;
        int32_t elems = 0;
        int32_t text_chars = 0;
        size_t i = 0;
        while (i < n) {
            if (p[i] == '>') return -1;
            if (p[i] != '<') {
                text_chars++;
                i++;
                continue;
            }
            i++;
            if (i >= n) return -1;
            int closing = 0;
            if (p[i] == '/') {
                closing = 1;
                i++;
            }
            uint32_t name = 0u;
            int nlen = 0;
            while (i < n && p[i] >= 'a' && p[i] <= 'z') {
                if (nlen >= 4) return -1;
                name = (name << 8) | (uint32_t)p[i];
                nlen++;
                i++;
            }
            if (nlen == 0 || i >= n) return -1;
            int self_close = 0;
            if (!closing && p[i] == '/') {
                self_close = 1;
                i++;
            }
            if (i >= n || p[i] != '>') return -1;
            i++;
            if (self_close) {
                elems++;
                if ((int32_t)top + 1 > max_d) max_d = (int32_t)top + 1;
            } else if (closing) {
                if (top == 0u) return -2;
                if (stk[top - 1u] != name) return -3;
                top--;
                elems++;
            } else {
                if (top >= 16u) return -4;
                stk[top++] = name;
                if ((int32_t)top > max_d) max_d = (int32_t)top;
            }
        }
        if (top > 0u) return -4;
        return (max_d << 12) | ((elems & 0x3F) << 6) | (text_chars & 0x3F);
        """,
        read_cases(
            b"",
            b"plain text",
            b"<a><b>hi</b><br/></a>",
            b"<a></b>",
            b"</a>",
            b"<a><b></a>",
            b"<abcde></abcde>",
            b"<a>unclosed",
            b"bad>text",
        ),
        b"ab<>/ ",
    )

    add(
        148,
        4,
        "strip_c_block_comments_strict",
        "write",
        "state-machine buffer-writes error-contract bounds",
        """
        for (int pass = 0; pass < 2; pass++) {
            int state = 0;
            int esc = 0;
            size_t w = 0;
            size_t i = 0;
            while (i < n) {
                uint8_t c = p[i];
                if (state == 0) {
                    if (c == '/' && i + 1u < n && p[i + 1u] == '*') {
                        state = 1;
                        i += 2u;
                        continue;
                    }
                    if (c == '"') state = 2;
                    else if (c == '\\'') state = 3;
                    if (pass == 1) p[w] = c;
                    w++;
                    i++;
                } else if (state == 1) {
                    if (c == '*' && i + 1u < n && p[i + 1u] == '/') {
                        state = 0;
                        i += 2u;
                        if (pass == 1 && (x & 1u) != 0u) {
                            p[w] = ' ';
                            w++;
                        }
                    } else {
                        i++;
                    }
                } else {
                    if (pass == 1) p[w] = c;
                    w++;
                    if (esc) {
                        esc = 0;
                    } else if (c == '\\\\') {
                        esc = 1;
                    } else if ((state == 2 && c == '"') || (state == 3 && c == '\\'')) {
                        state = 0;
                    }
                    i++;
                }
            }
            if (pass == 0) {
                if (state == 1) return -1;
                if (state == 2 || state == 3) return -2;
            } else {
                return (int32_t)w;
            }
        }
        return 0;
        """,
        write_cases(
            (0, b""),
            (0, b"a/*b*/c"),
            (1, b"int/*c*/x=1;"),
            (0, b"\"/*not*/\"/*yes*/'/*no*/'"),
            (0, b"a/*unclosed"),
            (0, b'a"unclosed'),
            (1, b'/*a*//*b*/"x\\"/*y*/"'),
        ),
        b"ab/*\"'\\ \n",
    )

    add(
        149,
        4,
        "kv_pair_lookup_checksum",
        "read",
        "state-machine nested-loops error-contract packed-output",
        """
        uint8_t k_s[16];
        uint8_t k_l[16];
        uint8_t v_s[16];
        uint8_t v_l[16];
        size_t cnt = 0;
        size_t i = 0;
        while (i < n) {
            size_t seg_s = i;
            while (i < n && p[i] != ';' && p[i] != '\\n') i++;
            size_t seg_e = i;
            if (i < n) i++;
            while (seg_s < seg_e && (p[seg_s] == ' ' || p[seg_s] == '\\t')) seg_s++;
            while (seg_e > seg_s && (p[seg_e - 1u] == ' ' || p[seg_e - 1u] == '\\t')) seg_e--;
            if (seg_s == seg_e) continue;
            size_t eq = seg_s;
            while (eq < seg_e && p[eq] != '=') eq++;
            if (eq == seg_e) return -1;
            size_t ks = seg_s;
            size_t ke = eq;
            while (ke > ks && (p[ke - 1u] == ' ' || p[ke - 1u] == '\\t')) ke--;
            if (ks == ke) return -1;
            size_t vs = eq + 1u;
            size_t ve = seg_e;
            while (vs < ve && (p[vs] == ' ' || p[vs] == '\\t')) vs++;
            size_t kl = ke - ks;
            size_t vl = ve - vs;
            size_t slot = cnt;
            for (size_t s = 0; s < cnt; s++) {
                if (k_l[s] == kl) {
                    int same = 1;
                    for (size_t m = 0; m < kl; m++) {
                        if (p[k_s[s] + m] != p[ks + m]) {
                            same = 0;
                            break;
                        }
                    }
                    if (same) {
                        slot = s;
                        break;
                    }
                }
            }
            if (slot == cnt) {
                if (cnt >= 16u) return -2;
                k_s[slot] = (uint8_t)ks;
                k_l[slot] = (uint8_t)kl;
                cnt++;
            }
            v_s[slot] = (uint8_t)vs;
            v_l[slot] = (uint8_t)vl;
        }
        uint32_t score = 0u;
        for (size_t s = 0; s < cnt; s++) {
            uint32_t kh = 0u;
            for (size_t m = 0; m < k_l[s]; m++) kh = (kh * 5u + p[k_s[s] + m]) & 0xFFu;
            uint32_t vh = 0u;
            for (size_t m = 0; m < v_l[s]; m++) vh += p[v_s[s] + m];
            score = (score + (kh + 1u) * ((uint32_t)v_l[s] + 1u) + vh) & 0xFFFFu;
        }
        return ((int32_t)cnt << 16) | (int32_t)score;
        """,
        read_cases(
            b"",
            b" ; \n ; ",
            b"a=1;b=22;a=333",
            b" k1 = v1 \n k2 =  \n",
            b"no_equals",
            b"=missing_key",
            b"a=;b=;c=;d=;e=;f=;g=;h=;i=;j=;k=;l=;m=;n=;o=;p=;q=",
        ),
        b"ab01=; \n",
    )

    add(
        150,
        4,
        "bracket_quote_stack_validator",
        "read",
        "state-machine indirect-indexing error-contract packed-output",
        """
        uint8_t stk[64];
        size_t top = 0;
        int in_q = 0;
        int esc = 0;
        int32_t max_d = 0;
        int32_t pairs = 0;
        for (size_t i = 0; i < n; i++) {
            uint8_t c = p[i];
            if (in_q) {
                if (esc) esc = 0;
                else if (c == '\\\\') esc = 1;
                else if (c == '"') in_q = 0;
                continue;
            }
            if (c == '"') {
                in_q = 1;
            } else if (c == '(' || c == '[' || c == '{') {
                stk[top++] = (c == '(') ? (uint8_t)')' : ((c == '[') ? (uint8_t)']' : (uint8_t)'}');
                if ((int32_t)top > max_d) max_d = (int32_t)top;
            } else if (c == ')' || c == ']' || c == '}') {
                if (top == 0u) return -2;
                if (stk[top - 1u] != c) return -3;
                top--;
                pairs++;
            }
        }
        if (in_q) return -1;
        if (top > 0u) return -4;
        return (max_d << 8) | (pairs & 0xFF);
        """,
        read_cases(
            b"",
            b'([{"}]\\")"}])',
            b"({[]})",
            b"([)]",
            b")(",
            b"({}",
            b'("unclosed',
            b'"{[("}[]',
        ),
        b'()[]{}"\\a ',
    )

    add(
        151,
        4,
        "unescape_c_string_literal_inplace",
        "write",
        "state-machine bit-fields buffer-writes error-contract",
        """
        int forbid_nul = ((x & 1u) != 0u);
        for (int pass = 0; pass < 2; pass++) {
            size_t w = 0;
            size_t i = 0;
            while (i < n) {
                uint8_t c = p[i];
                if (c != '\\\\') {
                    if (forbid_nul && c == 0u) return -4;
                    if (pass == 1) p[w] = c;
                    w++;
                    i++;
                    continue;
                }
                if (i + 1u >= n) return -1;
                uint8_t e = p[i + 1u];
                uint8_t out_b = 0u;
                if (e == 'n') { out_b = '\\n'; i += 2u; }
                else if (e == 't') { out_b = '\\t'; i += 2u; }
                else if (e == 'r') { out_b = '\\r'; i += 2u; }
                else if (e == '\\\\') { out_b = '\\\\'; i += 2u; }
                else if (e == '"') { out_b = '"'; i += 2u; }
                else if (e == '\\'') { out_b = '\\''; i += 2u; }
                else if (e == 'x') {
                    if (i + 3u >= n) return -3;
                    int hi = -1;
                    int lo = -1;
                    uint8_t c1 = p[i + 2u];
                    uint8_t c2 = p[i + 3u];
                    if (c1 >= '0' && c1 <= '9') hi = (int)(c1 - '0');
                    else if (c1 >= 'a' && c1 <= 'f') hi = (int)(c1 - 'a') + 10;
                    else if (c1 >= 'A' && c1 <= 'F') hi = (int)(c1 - 'A') + 10;
                    if (c2 >= '0' && c2 <= '9') lo = (int)(c2 - '0');
                    else if (c2 >= 'a' && c2 <= 'f') lo = (int)(c2 - 'a') + 10;
                    else if (c2 >= 'A' && c2 <= 'F') lo = (int)(c2 - 'A') + 10;
                    if (hi < 0 || lo < 0) return -3;
                    out_b = (uint8_t)((hi << 4) | lo);
                    i += 4u;
                } else {
                    return -2;
                }
                if (forbid_nul && out_b == 0u) return -4;
                if (pass == 1) p[w] = out_b;
                w++;
            }
            if (pass == 1) return (int32_t)w;
        }
        return 0;
        """,
        write_cases(
            (0, b""),
            (0, rb"hi\n\t\\\"\x41"),
            (1, rb"ok\x00no"),
            (0, rb"ok\x00yes"),
            (0, b"bad\\"),
            (0, rb"bad\q"),
            (0, rb"bad\x1g"),
            (1, b"raw\x00nul"),
        ),
        b"abc09aAfFxnt\\\"' ",
    )

    # --- Stage 5 (5 functions: r152..r156) ---

    add(
        152,
        5,
        "glob_wildcard_pattern_match",
        "read",
        "state-machine recurrence nested-loops error-contract",
        """
        size_t sep = n;
        for (size_t i = 0; i < n; i++) {
            if (p[i] == '|') {
                sep = i;
                break;
            }
        }
        if (sep == n) return -1;
        uint8_t tkind[64];
        uint8_t tstart[64];
        uint8_t tlen[64];
        size_t tcnt = 0;
        size_t pi = 0;
        while (pi < sep) {
            uint8_t c = p[pi];
            if (c == '*') {
                tkind[tcnt] = 1u;
                tstart[tcnt] = (uint8_t)pi;
                tlen[tcnt] = 1u;
                tcnt++;
                pi++;
            } else if (c == '?') {
                tkind[tcnt] = 2u;
                tstart[tcnt] = (uint8_t)pi;
                tlen[tcnt] = 1u;
                tcnt++;
                pi++;
            } else if (c == '[') {
                size_t close = pi + 1u;
                if (close < sep && p[close] == '!') close++;
                size_t body_start = close;
                while (close < sep && p[close] != ']') close++;
                if (close >= sep || close == body_start) return -2;
                tkind[tcnt] = 3u;
                tstart[tcnt] = (uint8_t)(pi + 1u);
                tlen[tcnt] = (uint8_t)(close - (pi + 1u));
                tcnt++;
                pi = close + 1u;
            } else {
                tkind[tcnt] = 0u;
                tstart[tcnt] = (uint8_t)pi;
                tlen[tcnt] = 1u;
                tcnt++;
                pi++;
            }
        }
        size_t txt_off = sep + 1u;
        size_t txt_len = n - txt_off;
        uint8_t prev[65];
        uint8_t cur[65];
        prev[0] = 1u;
        for (size_t j = 1u; j <= txt_len; j++) prev[j] = 0u;
        for (size_t ti = 0; ti < tcnt; ti++) {
            uint8_t kind = tkind[ti];
            if (kind == 1u) {
                cur[0] = prev[0];
                for (size_t j = 1u; j <= txt_len; j++) {
                    cur[j] = (prev[j] != 0u || cur[j - 1u] != 0u) ? 1u : 0u;
                }
            } else {
                cur[0] = 0u;
                for (size_t j = 1u; j <= txt_len; j++) {
                    if (prev[j - 1u] == 0u) {
                        cur[j] = 0u;
                        continue;
                    }
                    uint8_t tc = p[txt_off + j - 1u];
                    int m = 0;
                    if (kind == 2u) {
                        m = 1;
                    } else if (kind == 0u) {
                        m = (tc == p[tstart[ti]]);
                    } else {
                        size_t s = tstart[ti];
                        size_t e = s + tlen[ti];
                        int neg = 0;
                        if (p[s] == '!') {
                            neg = 1;
                            s++;
                        }
                        int hit = 0;
                        for (size_t k = s; k < e; k++) {
                            if (k + 2u < e && p[k + 1u] == '-') {
                                if (tc >= p[k] && tc <= p[k + 2u]) hit = 1;
                                k += 2u;
                            } else if (tc == p[k]) {
                                hit = 1;
                            }
                        }
                        m = neg ? !hit : hit;
                    }
                    cur[j] = m ? 1u : 0u;
                }
            }
            for (size_t j = 0; j <= txt_len; j++) prev[j] = (uint8_t)(cur[j] & 1u);
        }
        int32_t best = 0;
        for (size_t j = 0; j <= txt_len; j++) {
            if (prev[j] != 0u) best = (int32_t)j;
        }
        return (prev[txt_len] != 0u ? 1000 : 0) + best;
        """,
        read_cases(
            b"",
            b"abc",
            b"[a-c|b",
            b"[]|a",
            b"a*c|abbbc",
            b"[a-c]?[!0-9]|b9x",
            b"[!a-b]*c|czzcc",
            b"*|hello",
            b"ab|abcd",
        ),
        b"abc*?[!]-|",
    )

    add(
        153,
        5,
        "wrap_words_to_column_width",
        "write",
        "state-machine bounds buffer-writes packed-output",
        """
        uint32_t width = (x & 0x1Fu) + 4u;
        int title_line = ((x & 0x20u) != 0u);
        size_t i = 0;
        size_t w = 0;
        uint32_t col = 0u;
        int32_t lines = 0;
        while (i < n) {
            while (i < n && (p[i] == ' ' || p[i] == '\\t' || p[i] == '\\n' || p[i] == '\\r')) i++;
            if (i >= n) break;
            size_t ws = i;
            while (i < n && !(p[i] == ' ' || p[i] == '\\t' || p[i] == '\\n' || p[i] == '\\r')) i++;
            uint32_t wlen = (uint32_t)(i - ws);
            int line_start = 0;
            if (lines == 0) {
                lines = 1;
                col = 0u;
                line_start = 1;
            } else if (col + 1u + wlen <= width) {
                p[w++] = ' ';
                col++;
            } else {
                p[w++] = '\\n';
                lines++;
                col = 0u;
                line_start = 1;
            }
            for (size_t k = ws; k < i; k++) {
                uint8_t c = p[k];
                if (title_line && line_start && k == ws && c >= 'a' && c <= 'z') {
                    c = (uint8_t)(c - 32u);
                }
                p[w++] = c;
            }
            col += wlen;
        }
        return (lines << 8) | (int32_t)(w & 0xFFu);
        """,
        write_cases(
            (4, b""),
            (4, b"  \t \n "),
            (4, b"alpha beta gamma delta"),
            (0x24, b"  one   two\tthree four  "),
            (0, b"superlongword ab cd"),
            (2, b"aa bb cc dd ee"),
        ),
        b"abcd01 \t\n",
    )

    add(
        154,
        5,
        "two_pattern_delimited_search_score",
        "read",
        "recurrence indirect-indexing state-machine packed-output",
        """
        size_t sep = n;
        for (size_t i = 0; i < n; i++) {
            if (p[i] == ':') {
                sep = i;
                break;
            }
        }
        if (sep == n) return -1;
        int ci = 0;
        size_t ns = 0;
        if (sep > 0u && p[0] == '~') {
            ci = 1;
            ns = 1u;
        }
        size_t mlen = sep - ns;
        if (mlen == 0u) return -1;
        uint8_t lps[64];
        lps[0] = 0u;
        size_t k = 0;
        for (size_t i = 1u; i < mlen; i++) {
            uint8_t ci_b = p[ns + i];
            if (ci && ci_b >= 'A' && ci_b <= 'Z') ci_b = (uint8_t)(ci_b + 32u);
            while (k > 0u) {
                uint8_t ck = p[ns + k];
                if (ci && ck >= 'A' && ck <= 'Z') ck = (uint8_t)(ck + 32u);
                if (ci_b == ck) break;
                k = lps[k - 1u];
            }
            uint8_t ck = p[ns + k];
            if (ci && ck >= 'A' && ck <= 'Z') ck = (uint8_t)(ck + 32u);
            if (ci_b == ck) k++;
            lps[i] = (uint8_t)k;
        }
        size_t q = 0;
        int32_t overlap = 0;
        int32_t non_overlap = 0;
        size_t last_end = 0;
        int32_t first_pos1 = 0;
        size_t h_off = sep + 1u;
        size_t h_len = n - h_off;
        for (size_t i = 0; i < h_len; i++) {
            uint8_t ch = p[h_off + i];
            if (ci && ch >= 'A' && ch <= 'Z') ch = (uint8_t)(ch + 32u);
            while (q > 0u) {
                uint8_t cq = p[ns + q];
                if (ci && cq >= 'A' && cq <= 'Z') cq = (uint8_t)(cq + 32u);
                if (ch == cq) break;
                q = lps[q - 1u];
            }
            uint8_t cq = p[ns + q];
            if (ci && cq >= 'A' && cq <= 'Z') cq = (uint8_t)(cq + 32u);
            if (ch == cq) q++;
            if (q == mlen) {
                overlap++;
                size_t mstart = i + 1u - mlen;
                if (first_pos1 == 0) first_pos1 = (int32_t)(mstart + 1u);
                if (mstart >= last_end) {
                    non_overlap++;
                    last_end = i + 1u;
                }
                q = lps[q - 1u];
            }
        }
        return (non_overlap << 16) | ((overlap & 0xFF) << 8) | (first_pos1 & 0xFF);
        """,
        read_cases(
            b"",
            b"nosep",
            b":abc",
            b"~:abc",
            b"aba:ababa",
            b"~AbA:xabABaBAb",
            b"aa:aaaaa",
            b"xyz:abc",
        ),
        b"abAB~:",
    )

    add(
        155,
        5,
        "normalize_posix_path_inplace",
        "write",
        "state-machine indirect-indexing buffer-writes error-contract",
        """
        if (n == 0u) return 0;
        int abs_path = (p[0] == '/');
        int strict_root = ((x & 1u) != 0u);
        int lower_seg = ((x & 2u) != 0u);
        uint8_t seg_s[32];
        uint8_t seg_l[32];
        size_t scnt = 0;
        size_t i = 0;
        while (i < n) {
            while (i < n && p[i] == '/') i++;
            if (i >= n) break;
            size_t st = i;
            while (i < n && p[i] != '/') i++;
            size_t sl = i - st;
            if (sl == 1u && p[st] == '.') {
                continue;
            }
            if (sl == 2u && p[st] == '.' && p[st + 1u] == '.') {
                int top_is_dotdot = (scnt > 0u && seg_l[scnt - 1u] == 2u
                    && p[seg_s[scnt - 1u]] == '.' && p[seg_s[scnt - 1u] + 1u] == '.');
                if (scnt > 0u && !top_is_dotdot) {
                    scnt--;
                } else if (abs_path) {
                    if (strict_root) return -1;
                } else {
                    if (strict_root) return -1;
                    seg_s[scnt] = (uint8_t)st;
                    seg_l[scnt] = (uint8_t)sl;
                    scnt++;
                }
            } else {
                seg_s[scnt] = (uint8_t)st;
                seg_l[scnt] = (uint8_t)sl;
                scnt++;
            }
        }
        if (scnt == 0u) {
            p[0] = abs_path ? (uint8_t)'/' : (uint8_t)'.';
            return 1;
        }
        size_t w = 0;
        if (abs_path) p[w++] = '/';
        for (size_t s = 0; s < scnt; s++) {
            if (s > 0u) p[w++] = '/';
            size_t base = seg_s[s];
            size_t len = seg_l[s];
            for (size_t k = 0; k < len; k++) {
                uint8_t c = p[base + k];
                if (lower_seg && c >= 'A' && c <= 'Z') c = (uint8_t)(c + 32u);
                p[w++] = c;
            }
        }
        return (int32_t)w;
        """,
        write_cases(
            (0, b""),
            (0, b"///a/./b/../c//"),
            (1, b"/a/../../b"),
            (0, b"/a/../../b"),
            (0, b"a/../../b/./c"),
            (1, b"a/../.."),
            (2, b"./Foo//Bar/../Baz/"),
            (0, b"././"),
        ),
        b"abAB/.._",
    )

    add(
        156,
        5,
        "mini_arithmetic_expr_eval",
        "read",
        "state-machine indirect-indexing error-contract ordering",
        """
        int64_t vals[32];
        uint8_t ops[32];
        size_t vtop = 0;
        size_t otop = 0;
        int expect_val = 1;
        size_t i = 0;
        while (1) {
            while (i < n && (p[i] == ' ' || p[i] == '\\t')) i++;
            int at_end = (i >= n);
            if (at_end) {
                if (expect_val) return -1000001;
            } else {
                uint8_t c = p[i];
                if (c >= '0' && c <= '9') {
                    if (!expect_val || vtop >= 32u) return -1000001;
                    int64_t num = 0;
                    while (i < n && p[i] >= '0' && p[i] <= '9') {
                        num = num * 10 + (int64_t)(p[i] - '0');
                        if (num > 100000) return -1000003;
                        i++;
                    }
                    vals[vtop++] = num;
                    expect_val = 0;
                    continue;
                }
                if (c == '(') {
                    if (!expect_val || otop >= 32u) return -1000001;
                    ops[otop++] = '(';
                    i++;
                    continue;
                }
                if (c != ')' && c != '+' && c != '-' && c != '*' && c != '/') {
                    return -1000001;
                }
                if (expect_val) return -1000001;
            }
            int cur_prec = 0;
            if (!at_end) {
                if (p[i] == '+' || p[i] == '-') cur_prec = 1;
                else if (p[i] == '*' || p[i] == '/') cur_prec = 2;
                else cur_prec = 0;
            }
            while (otop > 0u) {
                uint8_t top_op = ops[otop - 1u];
                if (top_op == '(') break;
                int top_prec = (top_op == '*' || top_op == '/') ? 2 : 1;
                if (!at_end && p[i] != ')' && top_prec < cur_prec) break;
                otop--;
                if (vtop < 2u) return -1000001;
                int64_t rhs = vals[--vtop];
                int64_t lhs = vals[--vtop];
                int64_t res = 0;
                if (top_op == '+') res = lhs + rhs;
                else if (top_op == '-') res = lhs - rhs;
                else if (top_op == '*') res = lhs * rhs;
                else {
                    if (rhs == 0) return -1000002;
                    res = lhs / rhs;
                }
                if (res < -100000 || res > 100000) return -1000003;
                vals[vtop++] = res;
            }
            if (at_end) {
                if (otop != 0u || vtop != 1u) return -1000001;
                return (int32_t)vals[0];
            }
            if (p[i] == ')') {
                if (otop == 0u || ops[otop - 1u] != '(') return -1000001;
                otop--;
                i++;
                expect_val = 0;
            } else {
                if (otop >= 32u) return -1000001;
                ops[otop++] = p[i];
                i++;
                expect_val = 1;
            }
        }
        """,
        read_cases(
            b"",
            b"1 + 2 * 3",
            b"(1 + 2) * (10 - 4) / 3",
            b"100 / (5 - 5)",
            b"500 * 500",
            b"(1 + 2",
            b"1 + * 2",
            b"20 - 7 - 3",
            b"((42))",
        ),
        b"01239+-*/() ",
    )

    return rows
