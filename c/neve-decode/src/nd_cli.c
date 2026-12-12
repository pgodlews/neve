/* neve-decode-c: command-line front end of the C decoder. */
#define _POSIX_C_SOURCE 200809L
#define _DARWIN_C_SOURCE /* sysconf(_SC_NPROCESSORS_ONLN) on macOS */

#include "neve_decode.h"
#include "nd_hash.h"
#include "nd_json.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

/* days decoded per batch by decode and bench: enough tiles to keep many threads busy,
 * at about 100 MB of output per day */
#define CHUNK_DAYS 4

static const char *USAGE =
    "neve-decode-c " ND_VERSION " - clean-room C decoder for Neve ERA5 files\n"
    "\n"
    "usage:\n"
    "  neve-decode-c info FILE                       header of a pack or blob (+ census of a pack)\n"
    "  neve-decode-c decode FILE -o OUT [--days A:B | --hours A:B] [--format f32|npy]\n"
    "                                                pack -> (hours, 721, 1440); blob -> (T, Y, X)\n"
    "  neve-decode-c tile FILE --tile T --day D -o OUT [--format f32|npy]\n"
    "  neve-decode-c verify FILE [--manifest M]      structure, digests; with M file and day SHA-256s\n"
    "  neve-decode-c bench FILE [--days A:B] [--repeat N]\n"
    "\n"
    "options: --threads N (default: online CPUs), --no-digest (skip the decoded-value check)\n"
    "output format follows the extension (.npy -> npy, else raw little-endian float32)\n";

typedef struct {
    const char *cmd, *file, *out, *format, *manifest;
    int days0, days1, hours0, hours1, has_days, has_hours;
    int tile, day, threads, repeat, no_digest;
} args_t;

static int parse_range(const char *s, int *a, int *b)
{
    char *end;
    long x = strtol(s, &end, 10), y;
    if (*end != ':') return -1;
    y = strtol(end + 1, &end, 10);
    if (*end || x < 0 || y <= x || y > 1000000) return -1;
    *a = (int)x;
    *b = (int)y;
    return 0;
}

static int parse_int(const char *s, int *v)
{
    char *end;
    long x = strtol(s, &end, 10);
    if (!*s || *end || x < 0 || x > 1000000000) return -1;
    *v = (int)x;
    return 0;
}

static int default_threads(void)
{
#ifdef _SC_NPROCESSORS_ONLN
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n > 0 && n < 1024) return (int)n;
#endif
    return 1;
}

static int read_file(const char *path, uint8_t **buf, size_t *n)
{
    FILE *f = fopen(path, "rb");
    size_t cap = 1 << 16, len = 0;
    uint8_t *b;
    if (!f) return -1;
    b = (uint8_t *)malloc(cap);
    while (b) {
        size_t r;
        if (len == cap) {
            uint8_t *nb = (uint8_t *)realloc(b, cap * 2);
            if (!nb) { free(b); b = NULL; break; }
            b = nb;
            cap *= 2;
        }
        r = fread(b + len, 1, cap - len, f);
        len += r;
        if (r == 0) break;
    }
    if (!b || ferror(f)) { fclose(f); free(b); return -1; }
    fclose(f);
    *buf = b;
    *n = len;
    return 0;
}

static int file_magic(const char *path, char magic[4])
{
    FILE *f = fopen(path, "rb");
    size_t r;
    if (!f) return -1;
    r = fread(magic, 1, 4, f);
    fclose(f);
    return r == 4 ? 0 : -1;
}

/* ------------------------------------------------------------------ output */

static int want_npy(const args_t *a)
{
    size_t n;
    if (a->format) return strcmp(a->format, "npy") == 0;
    n = strlen(a->out);
    return n >= 4 && strcmp(a->out + n - 4, ".npy") == 0;
}

static int write_npy_header(FILE *f, const size_t *shape, int ndim)
{
    char dict[256];
    unsigned char pre[10];
    int len = sprintf(dict, "{'descr': '<f4', 'fortran_order': False, 'shape': (");
    int i, total, pad;
    for (i = 0; i < ndim; i++) len += sprintf(dict + len, i ? ", %lu" : "%lu", (unsigned long)shape[i]);
    len += sprintf(dict + len, ndim == 1 ? ",), }" : "), }");
    total = 10 + len + 1;
    pad = (64 - total % 64) % 64;
    memcpy(pre, "\x93NUMPY\x01\x00", 8);
    pre[8] = (unsigned char)((len + 1 + pad) & 0xFF);
    pre[9] = (unsigned char)((len + 1 + pad) >> 8);
    if (fwrite(pre, 1, 10, f) != 10 || fwrite(dict, 1, (size_t)len, f) != (size_t)len) return -1;
    for (i = 0; i < pad; i++) fputc(' ', f);
    fputc('\n', f);
    return ferror(f) ? -1 : 0;
}

static int write_f32(FILE *f, const float *v, size_t n)
{
    const unsigned one = 1;
    if (*(const unsigned char *)&one == 1) return fwrite(v, 4, n, f) == n ? 0 : -1;
    {
        size_t i;
        for (i = 0; i < n; i++) {
            uint32_t u;
            unsigned char b[4];
            memcpy(&u, &v[i], 4);
            b[0] = (unsigned char)u; b[1] = (unsigned char)(u >> 8); b[2] = (unsigned char)(u >> 16); b[3] = (unsigned char)(u >> 24);
            if (fwrite(b, 1, 4, f) != 4) return -1;
        }
    }
    return 0;
}

static FILE *open_out(const args_t *a, const size_t *shape, int ndim)
{
    FILE *f = fopen(a->out, "wb");
    if (!f) { fprintf(stderr, "error: cannot write %s\n", a->out); return NULL; }
    if (want_npy(a) && write_npy_header(f, shape, ndim)) {
        fclose(f);
        fprintf(stderr, "error: cannot write %s\n", a->out);
        return NULL;
    }
    return f;
}

static int close_out(FILE *f, const char *path)
{
    if (fclose(f) != 0) { fprintf(stderr, "error: cannot write %s\n", path); return 1; }
    return 0;
}

static int report(const char *what, const nd_error *e, int rc)
{
    fprintf(stderr, "error: %s: %s (%s)\n", what, e->msg[0] ? e->msg : nd_status_str(rc), nd_status_str(rc));
    return 1;
}

static double now(void)
{
#if defined(CLOCK_MONOTONIC)
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
#else
    return (double)clock() / CLOCKS_PER_SEC;
#endif
}

/* ------------------------------------------------------------------ blobs */

static void print_blob_header(const nd_blob_header *h)
{
    unsigned k;
    char dg[17];
    printf("kind: %s\n", h->kind == ND_KIND_EWD1 ? "EWD1 (rain wet/dry wrapper)" : "E5C1");
    if (h->kind == ND_KIND_EWD1) printf("wetdry c: %.9g\nwetdry dry_below: %.9g\n", h->wd_c, h->wd_dry_below);
    printf("method: %s\nshape: (%u, %u, %u)\neb: %.17g\nlo: %.17g\nhi: %.17g\nrules: %u\n", nd_method_name(h->method),
           h->T, h->Y, h->X, h->eb, h->lo, h->hi, h->n_rules);
    for (k = 0; k < h->n_rules; k++) {
        double r[3];
        memcpy(r, h->rules + 24 * k, 24);
        printf("  rule %u: [%.17g, %.17g] eb %.17g\n", k, r[0], r[1], r[2]);
    }
    nd_hex(h->digest, 8, dg);
    printf("digest: %s\nsections: payload %lu, mask %lu (%s), exceptions %lu, ebmap %lu\n", dg,
           (unsigned long)h->payload_len, (unsigned long)h->mask_len, nd_mask_name(h->mask_kind),
           (unsigned long)h->outliers_len, (unsigned long)h->ebmap_len);
}

static int blob_info(const args_t *a)
{
    uint8_t *buf;
    size_t n, nout;
    nd_blob_header h;
    nd_error e;
    int rc;
    if (read_file(a->file, &buf, &n)) { fprintf(stderr, "error: cannot read %s\n", a->file); return 1; }
    rc = nd_blob_parse(buf, n, &h, &e);
    if (rc) { free(buf); return report(a->file, &e, rc); }
    print_blob_header(&h);
    rc = nd_blob_count_outliers(&h, &nout, &e);
    if (rc) { free(buf); return report("exceptions", &e, rc); }
    printf("exceptions: %lu\n", (unsigned long)nout);
    free(buf);
    return 0;
}

static int blob_decode(const args_t *a, const nd_options *opt)
{
    uint8_t *buf;
    size_t n, shape[3];
    nd_blob_header h;
    nd_error e;
    float *v;
    FILE *f;
    int rc;
    if (read_file(a->file, &buf, &n)) { fprintf(stderr, "error: cannot read %s\n", a->file); return 1; }
    rc = nd_blob_decode(buf, n, opt, &v, &h, &e);
    free(buf);
    if (rc) return report(a->file, &e, rc);
    shape[0] = h.T; shape[1] = h.Y; shape[2] = h.X;
    f = open_out(a, shape, 3);
    if (!f) { free(v); return 1; }
    if (write_f32(f, v, shape[0] * shape[1] * shape[2])) { fclose(f); free(v); fprintf(stderr, "error: write failed\n"); return 1; }
    free(v);
    return close_out(f, a->out);
}

/* ------------------------------------------------------------------ packs */

static int pack_info(const args_t *a)
{
    nd_pack *p;
    nd_error e;
    int rc, t, d, k;
    size_t hl;
    long methods[8] = {0}, masks[4] = {0}, ewd = 0, with_out = 0, ebmaps = 0, rules = 0;
    unsigned long long nout_total = 0, bytes = 0;
    if ((rc = nd_pack_open(a->file, &p, &e))) return report(a->file, &e, rc);
    printf("header: %s\n", nd_pack_header_json(p, &hl));
    printf("var: %s\ntier: %d\ndays: %d (%s .. %s)\nhours_per_day: %d\nfile bytes: %llu\n", nd_pack_var(p),
           nd_pack_tier(p), nd_pack_n_days(p), nd_pack_date(p, 0), nd_pack_date(p, nd_pack_n_days(p) - 1),
           nd_pack_hours_per_day(p), (unsigned long long)nd_pack_file_size(p));
    /* products: "era5 (all N days)", or the counts and the ERA5T dates */
    for (k = 0, d = 0; d < nd_pack_n_days(p); d++) k += !strcmp(nd_pack_product(p, d), "era5t");
    if (!k) printf("products: era5 (all %d days)\n", nd_pack_n_days(p));
    else {
        printf("products: %d era5, %d era5t (era5t:", nd_pack_n_days(p) - k, k);
        for (d = 0; d < nd_pack_n_days(p); d++)
            if (!strcmp(nd_pack_product(p, d), "era5t")) printf(" %s", nd_pack_date(p, d));
        printf(")\n");
    }
    for (t = 0; t < ND_TILES; t++)
        for (d = 0; d < nd_pack_n_days(p); d++) {
            uint8_t *b;
            size_t n, no;
            nd_blob_header h;
            if ((rc = nd_pack_read_blob(p, t, d, &b, &n, &e)) || (rc = nd_blob_parse(b, n, &h, &e)) ||
                (rc = nd_blob_count_outliers(&h, &no, &e))) {
                char tmp[64];
                snprintf(tmp, sizeof tmp, "tile %d day %d", t, d);
                nd_pack_close(p);
                return report(tmp, &e, rc);
            }
            bytes += n;
            methods[h.method]++;
            masks[h.mask_kind]++;
            if (h.kind == ND_KIND_EWD1) ewd++;
            if (no) with_out++;
            nout_total += no;
            if (h.ebmap_len) ebmaps++;
            if (h.n_rules) rules++;
            free(b);
        }
    printf("blobs: %d, %llu bytes\nmethods:", ND_TILES * nd_pack_n_days(p), bytes);
    for (k = 1; k < 8; k++) if (methods[k]) printf(" %s %ld", nd_method_name(k), methods[k]);
    printf("\nmasks:");
    for (k = 0; k < 4; k++) if (masks[k]) printf(" %s %ld", nd_mask_name(k), masks[k]);
    printf("\nEWD1 (wet/dry): %ld\nblobs with exceptions: %ld (%llu exceptions)\nbound maps: %ld\nvalue rules: %ld\n",
           ewd, with_out, nout_total, ebmaps, rules);
    nd_pack_close(p);
    return 0;
}

static int pack_decode(const args_t *a, const nd_options *opt)
{
    nd_pack *p;
    nd_error e;
    int rc, h0, h1, hpd, h;
    size_t shape[3], plane = (size_t)ND_GRID_Y * ND_GRID_X;
    float *buf;
    FILE *f;
    if ((rc = nd_pack_open(a->file, &p, &e))) return report(a->file, &e, rc);
    hpd = nd_pack_hours_per_day(p);
    h0 = 0;
    h1 = nd_pack_n_days(p) * hpd;
    if (a->has_hours) { h0 = a->hours0; h1 = a->hours1; }
    else if (a->has_days) { h0 = a->days0 * hpd; h1 = a->days1 * hpd; }
    if (h1 > nd_pack_n_days(p) * hpd || h0 >= h1) {
        fprintf(stderr, "error: range outside the %d days of the pack\n", nd_pack_n_days(p));
        nd_pack_close(p);
        return 1;
    }
    shape[0] = (size_t)(h1 - h0); shape[1] = ND_GRID_Y; shape[2] = ND_GRID_X;
    buf = (float *)malloc((size_t)CHUNK_DAYS * hpd * plane * sizeof(float));
    if (!buf) { nd_pack_close(p); fprintf(stderr, "error: out of memory\n"); return 1; }
    f = open_out(a, shape, 3);
    if (!f) { free(buf); nd_pack_close(p); return 1; }
    /* CHUNK_DAYS days (or the part of them in range) at a time */
    for (h = h0; h < h1;) {
        int he = (h / hpd + CHUNK_DAYS) * hpd;
        if (he > h1) he = h1;
        rc = nd_pack_decode_hours(p, h, he, opt, a->threads, buf, &e);
        if (rc) { fclose(f); free(buf); nd_pack_close(p); return report(a->file, &e, rc); }
        if (write_f32(f, buf, (size_t)(he - h) * plane)) {
            fclose(f); free(buf); nd_pack_close(p);
            fprintf(stderr, "error: write failed\n");
            return 1;
        }
        h = he;
    }
    free(buf);
    nd_pack_close(p);
    return close_out(f, a->out);
}

static int pack_tile(const args_t *a, const nd_options *opt)
{
    nd_pack *p;
    nd_error e;
    int rc, y0, y1, x0, x1;
    size_t shape[3];
    float *buf;
    FILE *f;
    if ((rc = nd_pack_open(a->file, &p, &e))) return report(a->file, &e, rc);
    if (a->tile < 0 || a->tile >= ND_TILES || a->day < 0 || a->day >= nd_pack_n_days(p)) {
        fprintf(stderr, "error: --tile must be 0..255 and --day 0..%d\n", nd_pack_n_days(p) - 1);
        nd_pack_close(p);
        return 1;
    }
    nd_tile_bounds(a->tile, &y0, &y1, &x0, &x1);
    shape[0] = (size_t)nd_pack_hours_per_day(p); shape[1] = (size_t)(y1 - y0); shape[2] = (size_t)(x1 - x0);
    buf = (float *)malloc(shape[0] * shape[1] * shape[2] * sizeof(float));
    if (!buf) { nd_pack_close(p); return 1; }
    rc = nd_pack_decode_tile(p, a->tile, a->day, opt, buf, &e);
    if (rc) { free(buf); nd_pack_close(p); return report(a->file, &e, rc); }
    f = open_out(a, shape, 3);
    if (!f || write_f32(f, buf, shape[0] * shape[1] * shape[2])) {
        if (f) fclose(f);
        free(buf); nd_pack_close(p);
        return 1;
    }
    free(buf);
    nd_pack_close(p);
    return close_out(f, a->out);
}

static int month_of(const nd_pack *p, char out[8])
{
    const char *d = nd_pack_date(p, 0);
    if (!d || strlen(d) < 7) return -1;
    memcpy(out, d, 7);
    out[7] = 0;
    return 0;
}

/* manifest content_sha256: SHA-256 of json.dumps(sorted((var, tier, date, source_sha256,
 * encoded_sha256, decoded_sha256) for each row)) */
typedef struct {
    const char *var, *date, *s1, *s2, *s3;
    long long tier;
} mrow;

static int mrow_cmp(const void *pa, const void *pb)
{
    const mrow *a = (const mrow *)pa, *b = (const mrow *)pb;
    int c = strcmp(a->var, b->var);
    if (c) return c;
    if (a->tier != b->tier) return a->tier < b->tier ? -1 : 1;
    if ((c = strcmp(a->date, b->date))) return c;
    if ((c = strcmp(a->s1, b->s1))) return c;
    if ((c = strcmp(a->s2, b->s2))) return c;
    return strcmp(a->s3, b->s3);
}

/* printable ASCII without quote or backslash: json.dumps writes it unchanged */
static int plain(const char *s)
{
    for (; *s; s++)
        if (*s < 0x20 || *s > 0x7e || *s == '"' || *s == '\\') return 0;
    return 1;
}

/* returns 1 ok, 0 mismatch, -1 not checkable */
static int manifest_content_check(const nd_json *man)
{
    const nd_json *days = nd_json_get(man, "days");
    const char *want = nd_json_get_str(man, "content_sha256");
    mrow *rows;
    size_t i, n;
    nd_sha256_ctx c;
    uint8_t d[32];
    char hex[65];
    if (!days || days->type != NDJ_ARRAY || !want) return -1;
    n = days->n;
    rows = (mrow *)calloc(n ? n : 1, sizeof *rows);
    if (!rows) return -1;
    for (i = 0; i < n; i++) {
        const nd_json *r = days->items[i];
        rows[i].var = nd_json_get_str(r, "var");
        rows[i].date = nd_json_get_str(r, "date");
        rows[i].s1 = nd_json_get_str(r, "source_sha256");
        rows[i].s2 = nd_json_get_str(r, "encoded_sha256");
        rows[i].s3 = nd_json_get_str(r, "decoded_sha256");
        if (!rows[i].var || !rows[i].date || !rows[i].s1 || !rows[i].s2 || !rows[i].s3 ||
            nd_json_get_int(r, "tier", &rows[i].tier) || !plain(rows[i].var) || !plain(rows[i].date) ||
            !plain(rows[i].s1) || !plain(rows[i].s2) || !plain(rows[i].s3)) {
            free(rows);
            return -1;
        }
    }
    qsort(rows, n, sizeof *rows, mrow_cmp);
    nd_sha256_init(&c);
    nd_sha256_update(&c, "[", 1);
    for (i = 0; i < n; i++) {
        char buf[1024];
        int len = snprintf(buf, sizeof buf, "%s[\"%s\", %lld, \"%s\", \"%s\", \"%s\", \"%s\"]", i ? ", " : "",
                           rows[i].var, rows[i].tier, rows[i].date, rows[i].s1, rows[i].s2, rows[i].s3);
        if (len < 0 || (size_t)len >= sizeof buf) { free(rows); return -1; }
        nd_sha256_update(&c, buf, (size_t)len);
    }
    nd_sha256_update(&c, "]", 1);
    nd_sha256_final(&c, d);
    nd_hex(d, 32, hex);
    free(rows);
    return strcmp(hex, want) == 0;
}

static int pack_verify(const args_t *a, const nd_options *opt)
{
    nd_pack *p;
    nd_error e;
    int rc, d, hpd, fails = 0, checked = 0, enc_checked = 0;
    nd_json *man = NULL;
    float *buf = NULL;
    size_t plane = (size_t)ND_GRID_Y * ND_GRID_X;

    if ((rc = nd_pack_open(a->file, &p, &e))) return report(a->file, &e, rc);
    printf("%s: %s tier %d, %d days\n", a->file, nd_pack_var(p), nd_pack_tier(p), nd_pack_n_days(p));
    rc = nd_pack_verify_structure(p, 1, &e);
    if (rc) { nd_pack_close(p); return report("structure", &e, rc); }
    printf("structure: ok (header SHA-256, contiguous offsets, file length, %d index digests)\n",
           ND_TILES * nd_pack_n_days(p));
    if (!a->manifest) { nd_pack_close(p); return 0; }

    {
        uint8_t *mtxt;
        size_t mlen;
        char jerr[160], rel[256], month[8], hex[65];
        const nd_json *files, *days;
        size_t i;
        int found = 0;
        uint8_t sha[32];
        if (read_file(a->manifest, &mtxt, &mlen)) {
            fprintf(stderr, "error: cannot read %s\n", a->manifest);
            nd_pack_close(p);
            return 1;
        }
        man = nd_json_parse((const char *)mtxt, mlen, jerr, sizeof jerr);
        free(mtxt);
        if (!man) { fprintf(stderr, "error: manifest: %s\n", jerr); nd_pack_close(p); return 1; }
        if (month_of(p, month)) { fprintf(stderr, "error: no dates\n"); goto fail; }
        snprintf(rel, sizeof rel, "tier%d/%s/%.4s/%s.e5c", nd_pack_tier(p), nd_pack_var(p), month, month);
        files = nd_json_get(man, "files");
        if ((rc = nd_pack_sha256(p, sha, &e))) { report("sha256", &e, rc); goto fail; }
        nd_hex(sha, 32, hex);
        for (i = 0; files && files->type == NDJ_ARRAY && i < files->n; i++) {
            const char *path = nd_json_get_str(files->items[i], "path");
            const char *want = nd_json_get_str(files->items[i], "sha256");
            long long bytes;
            if (!path || strcmp(path, rel) != 0) continue;
            found = 1;
            if (!want || strcmp(want, hex) != 0) {
                printf("file sha256: MISMATCH (manifest %s, file %s)\n", want ? want : "-", hex);
                fails++;
            } else printf("file sha256: ok (%s)\n", hex);
            if (!nd_json_get_int(files->items[i], "bytes", &bytes) && (unsigned long long)bytes != nd_pack_file_size(p)) {
                printf("file bytes: MISMATCH (manifest %lld, file %llu)\n", bytes, (unsigned long long)nd_pack_file_size(p));
                fails++;
            }
        }
        if (!found) printf("file sha256: %s not listed in the manifest (sha256 %s)\n", rel, hex);
        switch (manifest_content_check(man)) {
        case 1: printf("manifest content_sha256: ok\n"); break;
        case 0: printf("manifest content_sha256: MISMATCH\n"); fails++; break;
        default: printf("manifest content_sha256: not checkable\n");
        }

        days = nd_json_get(man, "days");
        hpd = nd_pack_hours_per_day(p);
        buf = (float *)malloc((size_t)hpd * plane * sizeof(float));
        if (!buf) { fprintf(stderr, "error: out of memory\n"); goto fail; }
        for (d = 0; d < nd_pack_n_days(p); d++) {
            const char *want = NULL, *want_enc = NULL;
            uint8_t dsha[32];
            char dhex[65];
            int t;
            nd_sha256_ctx ec;
            for (i = 0; days && days->type == NDJ_ARRAY && i < days->n; i++) {
                const nd_json *row = days->items[i];
                const char *var = nd_json_get_str(row, "var"), *date = nd_json_get_str(row, "date");
                long long tier;
                if (var && date && !nd_json_get_int(row, "tier", &tier) && strcmp(var, nd_pack_var(p)) == 0 &&
                    tier == nd_pack_tier(p) && strcmp(date, nd_pack_date(p, d)) == 0) {
                    want = nd_json_get_str(row, "decoded_sha256");
                    want_enc = nd_json_get_str(row, "encoded_sha256");
                    break;
                }
            }
            /* encoded_sha256: the day's 256 blobs concatenated in tile order */
            nd_sha256_init(&ec);
            for (t = 0; t < ND_TILES; t++) {
                uint8_t *b;
                size_t bn;
                if ((rc = nd_pack_read_blob(p, t, d, &b, &bn, &e))) { report("blob", &e, rc); goto fail; }
                nd_sha256_update(&ec, b, bn);
                free(b);
            }
            nd_sha256_final(&ec, dsha);
            nd_hex(dsha, 32, dhex);
            if (want_enc) {
                enc_checked++;
                if (strcmp(want_enc, dhex) != 0) {
                    printf("day %s: encoded_sha256 MISMATCH (manifest %s, blobs %s)\n", nd_pack_date(p, d), want_enc, dhex);
                    fails++;
                }
            }
            rc = nd_pack_decode_hours(p, d * hpd, (d + 1) * hpd, opt, a->threads, buf, &e);
            if (rc) {
                printf("day %s: DECODE ERROR %s\n", nd_pack_date(p, d), e.msg);
                fails++;
                continue;
            }
            {
                const unsigned one = 1;
                if (*(const unsigned char *)&one != 1) {
                    fprintf(stderr, "error: big-endian hosts: day hashing not implemented\n");
                    goto fail;
                }
            }
            nd_sha256(buf, (size_t)hpd * plane * sizeof(float), dsha);
            nd_hex(dsha, 32, dhex);
            if (!want) { printf("day %s: not in the manifest (decoded sha256 %s)\n", nd_pack_date(p, d), dhex); continue; }
            checked++;
            if (strcmp(want, dhex) != 0) {
                printf("day %s: MISMATCH (manifest %s, decoded %s)\n", nd_pack_date(p, d), want, dhex);
                fails++;
            }
        }
        printf("encoded days: %d of %d checked against encoded_sha256\n", enc_checked, nd_pack_n_days(p));
        printf("decoded days: %d of %d checked against decoded_sha256, %d mismatches\n", checked,
               nd_pack_n_days(p), fails);
    }
    free(buf);
    nd_json_free(man);
    nd_pack_close(p);
    printf("%s\n", fails ? "verify: FAILED" : "verify: ok");
    return fails ? 1 : 0;
fail:
    free(buf);
    nd_json_free(man);
    nd_pack_close(p);
    return 1;
}

static int pack_bench(const args_t *a, const nd_options *opt)
{
    nd_pack *p;
    nd_error e;
    int rc, hpd, d0, d1, r, d;
    float *buf;
    double best = 1e30;
    size_t plane = (size_t)ND_GRID_Y * ND_GRID_X;
    if ((rc = nd_pack_open(a->file, &p, &e))) return report(a->file, &e, rc);
    hpd = nd_pack_hours_per_day(p);
    d0 = a->has_days ? a->days0 : 0;
    d1 = a->has_days ? a->days1 : nd_pack_n_days(p);
    if (d1 > nd_pack_n_days(p)) { fprintf(stderr, "error: --days past the end\n"); nd_pack_close(p); return 1; }
    buf = (float *)malloc((size_t)CHUNK_DAYS * hpd * plane * sizeof(float));
    if (!buf) { nd_pack_close(p); return 1; }
    for (r = 0; r < (a->repeat > 0 ? a->repeat : 1); r++) {
        double t0 = now(), dt;
        for (d = d0; d < d1; d += CHUNK_DAYS) {
            int de = d + CHUNK_DAYS < d1 ? d + CHUNK_DAYS : d1;
            rc = nd_pack_decode_hours(p, d * hpd, de * hpd, opt, a->threads, buf, &e);
            if (rc) { free(buf); nd_pack_close(p); return report(a->file, &e, rc); }
        }
        dt = now() - t0;
        if (dt < best) best = dt;
    }
    {
        double mb = (double)(d1 - d0) * hpd * plane * 4 / 1e6;
        printf("%s: %d days, %d threads, digest %s: %.3f s, %.1f MB/s of float32\n", a->file, d1 - d0, a->threads,
               opt->check_digest ? "on" : "off", best, mb / best);
    }
    free(buf);
    nd_pack_close(p);
    return 0;
}

/* ------------------------------------------------------------------ main */

int main(int argc, char **argv)
{
    args_t a;
    nd_options opt;
    char magic[4];
    int i, is_pack;

    memset(&a, 0, sizeof a);
    a.tile = a.day = -1;
    a.threads = default_threads();
    a.repeat = 1;
    if (argc < 2 || strcmp(argv[1], "-h") == 0 || strcmp(argv[1], "--help") == 0) {
        fputs(USAGE, argc < 2 ? stderr : stdout);
        return argc < 2 ? 2 : 0;
    }
    if (strcmp(argv[1], "--version") == 0) { puts(ND_VERSION); return 0; }
    a.cmd = argv[1];
    for (i = 2; i < argc; i++) {
        const char *s = argv[i];
        const char *v = i + 1 < argc ? argv[i + 1] : NULL;
#define NEED_VAL() do { if (!v) { fprintf(stderr, "error: %s needs a value\n", s); return 2; } i++; } while (0)
        if (!strcmp(s, "-o") || !strcmp(s, "--out")) { NEED_VAL(); a.out = v; }
        else if (!strcmp(s, "--format")) { NEED_VAL(); a.format = v; if (strcmp(v, "f32") && strcmp(v, "npy")) { fprintf(stderr, "error: --format f32|npy\n"); return 2; } }
        else if (!strcmp(s, "--manifest")) { NEED_VAL(); a.manifest = v; }
        else if (!strcmp(s, "--days")) { NEED_VAL(); if (parse_range(v, &a.days0, &a.days1)) { fprintf(stderr, "error: --days A:B\n"); return 2; } a.has_days = 1; }
        else if (!strcmp(s, "--hours")) { NEED_VAL(); if (parse_range(v, &a.hours0, &a.hours1)) { fprintf(stderr, "error: --hours A:B\n"); return 2; } a.has_hours = 1; }
        else if (!strcmp(s, "--tile")) { NEED_VAL(); if (parse_int(v, &a.tile)) { fprintf(stderr, "error: --tile N\n"); return 2; } }
        else if (!strcmp(s, "--day")) { NEED_VAL(); if (parse_int(v, &a.day)) { fprintf(stderr, "error: --day N\n"); return 2; } }
        else if (!strcmp(s, "--threads")) { NEED_VAL(); if (parse_int(v, &a.threads) || a.threads < 1) { fprintf(stderr, "error: --threads N\n"); return 2; } }
        else if (!strcmp(s, "--repeat")) { NEED_VAL(); if (parse_int(v, &a.repeat)) { fprintf(stderr, "error: --repeat N\n"); return 2; } }
        else if (!strcmp(s, "--no-digest")) a.no_digest = 1;
        else if (s[0] == '-' && s[1]) { fprintf(stderr, "error: unknown option %s\n", s); return 2; }
        else if (!a.file) a.file = s;
        else { fprintf(stderr, "error: unexpected argument %s\n", s); return 2; }
#undef NEED_VAL
    }
#ifndef ND_THREADS
    a.threads = 1;
#endif
    if (!a.file) { fputs(USAGE, stderr); return 2; }
    nd_options_init(&opt);
    if (a.no_digest) opt.check_digest = 0;
    if (file_magic(a.file, magic)) { fprintf(stderr, "error: cannot read %s\n", a.file); return 1; }
    is_pack = memcmp(magic, "E5CM", 4) == 0;

    if (!strcmp(a.cmd, "info")) return is_pack ? pack_info(&a) : blob_info(&a);
    if (!strcmp(a.cmd, "decode")) {
        if (!a.out) { fprintf(stderr, "error: decode needs -o OUT\n"); return 2; }
        return is_pack ? pack_decode(&a, &opt) : blob_decode(&a, &opt);
    }
    if (!strcmp(a.cmd, "tile")) {
        if (!a.out || a.tile < 0 || a.day < 0) { fprintf(stderr, "error: tile needs --tile, --day and -o\n"); return 2; }
        if (!is_pack) { fprintf(stderr, "error: %s is not a month pack\n", a.file); return 1; }
        return pack_tile(&a, &opt);
    }
    if (!strcmp(a.cmd, "verify")) {
        if (!is_pack) { fprintf(stderr, "error: %s is not a month pack\n", a.file); return 1; }
        return pack_verify(&a, &opt);
    }
    if (!strcmp(a.cmd, "bench")) {
        if (!is_pack) { fprintf(stderr, "error: %s is not a month pack\n", a.file); return 1; }
        return pack_bench(&a, &opt);
    }
    fprintf(stderr, "error: unknown command %s\n\n%s", a.cmd, USAGE);
    return 2;
}
