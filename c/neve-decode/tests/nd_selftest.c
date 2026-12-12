/* Self-tests: hash vectors, JSON reader, tile edges; with a fixture directory also
 * decodes every *.blob listed in expected.txt and compares the SHA-256 of the output,
 * refuses the malformed reproductions in malformed/ and crafted ones (short payloads,
 * bad EWD1 corrections), checks the mixed float32 limit case, and fuzzes truncated and
 * corrupted fixture and real-pack blobs (run under `make asan` to catch memory errors),
 * and reads the optional `products` header key (products/mixed.e5c and edited copies).
 *
 *   nd_selftest [FIXTURE_DIR [PACK]]
 *
 * With PACK, also checks that a pack read from memory decodes like the same file. */
#include "../src/neve_decode.h"
#include "../src/nd_hash.h"
#include "../src/nd_json.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dirent.h>

static int fails = 0, checks = 0;

static void expect_hex(const char *what, const uint8_t *d, size_t n, const char *hex)
{
    char got[129];
    nd_hex(d, n, got);
    checks++;
    if (strcmp(got, hex) != 0) {
        fails++;
        printf("FAIL %s: got %s, want %s\n", what, got, hex);
    }
}

static void sha_vec(const char *msg, size_t n, const char *hex)
{
    uint8_t d[32];
    nd_sha256(msg, n, d);
    expect_hex("sha256", d, 32, hex);
}

static void b2_vec(const void *msg, size_t n, size_t outlen, const char *hex)
{
    uint8_t d[64];
    nd_blake2b_ctx c;
    size_t i;
    nd_blake2b_init(&c, outlen);
    /* feed in uneven pieces to exercise buffering */
    for (i = 0; i < n;) {
        size_t k = (i % 7) * 31 + 1;
        if (k > n - i) k = n - i;
        nd_blake2b_update(&c, (const uint8_t *)msg + i, k);
        i += k;
    }
    nd_blake2b_final(&c, d);
    expect_hex("blake2b", d, outlen, hex);
}

static void test_hashes(void)
{
    static uint8_t big[1280];
    char *a = (char *)malloc(1000000);
    nd_sha256_ctx sc;
    uint8_t d[32];
    size_t i;
    uint32_t crc;

    sha_vec("", 0, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    sha_vec("abc", 3, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    sha_vec("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq", 56,
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    memset(a, 'a', 1000000);
    nd_sha256_init(&sc);
    for (i = 0; i < 1000000; i += 997) nd_sha256_update(&sc, a + i, 1000000 - i < 997 ? 1000000 - i : 997);
    nd_sha256_final(&sc, d);
    expect_hex("sha256 1M a", d, 32, "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");

    b2_vec("", 0, 64,
           "786a02f742015903c6c6fd852552d272912f4740e15847618a86e217f71f5419d25e1031afee585313896444934eb04b903a685b1448b755d56f701afe9be2ce");
    b2_vec("abc", 3, 64,
           "ba80a53f981c4d0d6a2797b69f12f6e94c212f14685ac4b74b12bb6fdbffa2d17d87c5392aab792dc252d5de4533cc9518d38aa8dbf1925ab92386edd4009923");
    b2_vec("", 0, 8, "e4a6a0577479b2b4");
    b2_vec("abc", 3, 8, "d8bb14d833d59559");
    b2_vec("abc", 3, 32, "bddd813c634239723171ef3fee98579b94964e3bb1cb3e427262c8c068d52319");
    for (i = 0; i < sizeof big; i++) big[i] = (uint8_t)i;
    b2_vec(big, sizeof big, 8, "19970c06661db846");
    b2_vec(big, sizeof big, 32, "82628cbfc9689e234b0923a531f4578fe2e7138a03e2f81ed6cde97517336650");
    b2_vec(a, 1000000, 8, "ea1c7e2f2d12daf0");
    b2_vec(big, 128, 8, "c2d13df1b6617e82"); /* exactly one block */
    b2_vec(big, 256, 8, "2b2cedfed655ad3f"); /* exactly two blocks */
    free(a);

    crc = nd_crc32(0, "123456789", 9);
    checks++;
    if (crc != 0xCBF43926u) { fails++; printf("FAIL crc32: %08x\n", crc); }
    crc = nd_crc32(nd_crc32(0, "1234", 4), "56789", 5);
    checks++;
    if (crc != 0xCBF43926u) { fails++; printf("FAIL crc32 incremental: %08x\n", crc); }
}

static void test_json(void)
{
    const char *txt = "{\"a\": [1, 2.5, -3e2], \"s\": \"x\\u00e9\\ud83d\\ude00\\n\", \"t\": true, \"n\": null}";
    char err[160];
    nd_json *j = nd_json_parse(txt, strlen(txt), err, sizeof err);
    const nd_json *a;
    long long v;
    checks++;
    if (!j) { fails++; printf("FAIL json parse: %s\n", err); return; }
    a = nd_json_get(j, "a");
    checks++;
    if (!a || a->n != 3 || a->items[2]->num != -300.0 || nd_json_get_int(j, "a", &v) == 0) { fails++; printf("FAIL json array\n"); }
    checks++;
    if (strcmp(nd_json_get_str(j, "s"), "x\xc3\xa9\xf0\x9f\x98\x80\n") != 0) { fails++; printf("FAIL json string\n"); }
    nd_json_free(j);
    {
        const char *bad[] = {"{", "[1,]", "{\"a\" 1}", "\"\\ud800\"", "01", "[1] x", "\"a\x01\""};
        size_t i;
        for (i = 0; i < sizeof bad / sizeof *bad; i++) {
            nd_json *b = nd_json_parse(bad[i], strlen(bad[i]), err, sizeof err);
            checks++;
            if (b) { fails++; printf("FAIL json accepted %s\n", bad[i]); nd_json_free(b); }
        }
    }
}

static void test_tiles(void)
{
    static const int ye[17] = {0, 45, 90, 135, 180, 225, 270, 315, 360, 406, 451, 496, 541, 586, 631, 676, 721};
    int r, y0, y1, x0, x1;
    for (r = 0; r < 16; r++) {
        nd_tile_bounds(16 * r + r, &y0, &y1, &x0, &x1);
        checks++;
        if (y0 != ye[r] || y1 != ye[r + 1] || x0 != 90 * r || x1 != 90 * (r + 1)) {
            fails++;
            printf("FAIL tile edges row %d: %d %d %d %d\n", r, y0, y1, x0, x1);
        }
    }
}

static int read_all(const char *path, uint8_t **buf, size_t *n)
{
    FILE *f = fopen(path, "rb");
    long len;
    if (!f) return -1;
    if (fseek(f, 0, SEEK_END) || (len = ftell(f)) < 0 || fseek(f, 0, SEEK_SET)) { fclose(f); return -1; }
    *buf = (uint8_t *)malloc(len ? (size_t)len : 1);
    if (!*buf || fread(*buf, 1, (size_t)len, f) != (size_t)len) { fclose(f); free(*buf); return -1; }
    fclose(f);
    *n = (size_t)len;
    return 0;
}

static void test_fixtures(const char *dir)
{
    char path[4096], line[512];
    FILE *ex;
    int nfix = 0, nok = 0;
    snprintf(path, sizeof path, "%s/expected.txt", dir);
    ex = fopen(path, "r");
    if (!ex) { fails++; printf("FAIL cannot open %s\n", path); return; }
    while (fgets(line, sizeof line, ex)) {
        char name[256], want[80], got[65];
        uint8_t *blob, d[32];
        size_t n;
        float *v;
        nd_blob_header h;
        nd_error e;
        int rc;
        if (line[0] == '#' || sscanf(line, "%255s %79s", name, want) != 2) continue;
        snprintf(path, sizeof path, "%s/%s.blob", dir, name);
        nfix++;
        checks++;
        if (read_all(path, &blob, &n)) { fails++; printf("FAIL cannot read %s\n", path); continue; }
        rc = nd_blob_decode(blob, n, NULL, &v, &h, &e);
        free(blob);
        if (rc) { fails++; printf("FAIL %s: %s\n", name, e.msg); continue; }
        nd_sha256(v, (size_t)h.T * h.Y * h.X * 4, d);
        free(v);
        nd_hex(d, 32, got);
        if (strcmp(got, want) != 0) { fails++; printf("FAIL %s (%s): sha256 %s, want %s\n", name, nd_method_name(h.method), got, want); }
        else nok++;
    }
    fclose(ex);
    printf("fixtures: %d of %d bit-exact\n", nok, nfix);
}

static void test_pack_mem(const char *path)
{
    uint8_t *data;
    size_t n;
    nd_pack *pf, *pm;
    nd_error e;
    float *a, *b;
    size_t cnt = (size_t)24 * 46 * 90;
    int t;
    checks++;
    if (read_all(path, &data, &n) || nd_pack_open(path, &pf, &e) || nd_pack_open_mem(data, n, &pm, &e)) {
        fails++;
        printf("FAIL pack %s: cannot open\n", path);
        return;
    }
    a = (float *)malloc(cnt * 4);
    b = (float *)malloc(cnt * 4);
    for (t = 0; t < ND_TILES; t += 45) {
        int last = nd_pack_n_days(pf) - 1;
        checks++;
        memset(a, 0, cnt * 4);
        memset(b, 0, cnt * 4);
        if (nd_pack_decode_tile(pf, t, last, NULL, a, &e) || nd_pack_decode_tile(pm, t, last, NULL, b, &e) ||
            memcmp(a, b, cnt * 4) != 0) {
            fails++;
            printf("FAIL pack from memory, tile %d\n", t);
        }
    }
    printf("pack from memory: %s, %d days\n", nd_pack_var(pm), nd_pack_n_days(pm));
    free(a); free(b);
    nd_pack_close(pf);
    nd_pack_close(pm);
    free(data);
}

/* ------------------------------------------------------------------ products (ERA5T) */

/* data (a pack) with its header's products value replaced by repl (NULL: key removed),
 * the SHA-256 resealed; opened from memory. Returns nd_pack_open_mem's status. */
static int open_with_products(const uint8_t *data, size_t n, const char *repl, uint8_t **out, nd_pack **p,
                              nd_error *e)
{
    static const char key[] = "\"products\":[\"era5\",\"era5\",\"era5t\"]";
    uint32_t L = (uint32_t)data[6] | (uint32_t)data[7] << 8 | (uint32_t)data[8] << 16 | (uint32_t)data[9] << 24;
    const char *h = (const char *)data + 42, *at = NULL;
    size_t i, kl = strlen(key), pre, rl, L2, rest;
    nd_sha256_ctx sc;
    uint8_t *b;
    for (i = 0; i + kl <= L; i++) if (!memcmp(h + i, key, kl)) { at = h + i; break; }
    if (!at) return -100;
    pre = (size_t)(at - h);
    if (repl) rl = strlen(repl) + 11;                       /* "products": + value */
    else { rl = 0; if (h[pre + kl] == ',') kl++; }          /* drop the key and its comma */
    L2 = L - kl + rl;
    rest = n - 42 - L;
    b = (uint8_t *)malloc(42 + L2 + rest);
    memcpy(b, data, 42);
    memcpy(b + 42, h, pre);
    if (repl) { memcpy(b + 42 + pre, "\"products\":", 11); memcpy(b + 42 + pre + 11, repl, rl - 11); }
    memcpy(b + 42 + pre + rl, h + pre + kl, L - pre - kl);
    memcpy(b + 42 + L2, data + 42 + L, rest);
    b[6] = (uint8_t)L2; b[7] = (uint8_t)(L2 >> 8); b[8] = (uint8_t)(L2 >> 16); b[9] = (uint8_t)(L2 >> 24);
    nd_sha256_init(&sc);
    nd_sha256_update(&sc, b + 42, L2 + 256 * 3 * 24);
    nd_sha256_final(&sc, b + 10);
    *out = b;
    return nd_pack_open_mem(b, 42 + L2 + rest, p, e);
}

static void test_products(const char *dir)
{
    static const char *bad[] = {"[\"era5\",\"era5t\"]", "[\"era5\",\"era5\",\"era5t\",\"era5\"]", "[]",
                                "[\"era5\",\"era5\",\"final\"]", "[\"era5\",\"era5\",\"ERA5T\"]",
                                "[\"era5\",\"era5\",1]", "[\"era5\",\"era5\",null]", "[\"era5\",\"era5\",\"era5\\u0000t\"]",
                                "[\"era5\",\"era5\",\"era5t\\u0000\"]", "\"era5t\"", "{\"0\":\"era5\"}", "true"};
    char path[4096];
    uint8_t *data, *b;
    size_t n, i;
    nd_pack *p;
    nd_error e;
    float *v = (float *)malloc(46 * 90 * sizeof(float));
    int rc, d, k;
    snprintf(path, sizeof path, "%s/products/mixed.e5c", dir);
    checks++;
    if (read_all(path, &data, &n) || nd_pack_open(path, &p, &e)) { fails++; printf("FAIL cannot open %s\n", path); free(v); return; }
    /* written by neve.pack.write: days 0-1 era5, day 2 era5t; tile t of day d is 280 + d */
    if (nd_pack_n_days(p) != 3 || strcmp(nd_pack_product(p, 0), "era5") || strcmp(nd_pack_product(p, 1), "era5") ||
        strcmp(nd_pack_product(p, 2), "era5t") || nd_pack_product(p, 3) || nd_pack_product(p, -1)) {
        fails++;
        printf("FAIL products of mixed.e5c\n");
    }
    for (d = 0; d < 3; d++) {
        checks++;
        if (nd_pack_decode_tile(p, 0, d, NULL, v, &e)) { fails++; printf("FAIL mixed.e5c day %d: %s\n", d, e.msg); continue; }
        for (k = 0; k < 45 * 90; k++) if (v[k] != 280.0f + (float)d) break;
        if (k < 45 * 90) { fails++; printf("FAIL mixed.e5c day %d: value %g\n", d, v[k]); }
    }
    nd_pack_close(p);
    free(v);
    /* key absent or null: all era5 */
    for (i = 0; i < 2; i++) {
        checks++;
        rc = open_with_products(data, n, i ? "null" : NULL, &b, &p, &e);
        if (rc) { fails++; printf("FAIL products %s: %d %s\n", i ? "null" : "absent", rc, rc == -100 ? "" : e.msg); }
        else {
            for (d = 0; d < 3; d++) if (strcmp(nd_pack_product(p, d), "era5")) break;
            if (d < 3) { fails++; printf("FAIL products %s: day %d not era5\n", i ? "null" : "absent", d); }
            nd_pack_close(p);
        }
        if (rc != -100) free(b);
    }
    /* the resealed copy itself opens (so the refusals below are the products check) */
    checks++;
    rc = open_with_products(data, n, "[\"era5t\",\"era5\",\"era5t\"]", &b, &p, &e);
    if (rc || strcmp(nd_pack_product(p, 0), "era5t") || strcmp(nd_pack_product(p, 1), "era5")) {
        fails++;
        printf("FAIL products resealed copy\n");
    }
    if (!rc) nd_pack_close(p);
    if (rc != -100) free(b);
    for (i = 0; i < sizeof bad / sizeof *bad; i++) {
        checks++;
        rc = open_with_products(data, n, bad[i], &b, &p, &e);
        if (rc == ND_OK) { fails++; printf("FAIL products %s: accepted\n", bad[i]); nd_pack_close(p); }
        /* (strings with NUL are refused by the JSON reader already) */
        else if (rc != ND_ERR_FORMAT || (!strstr(e.msg, "products") && !strstr(bad[i], "\\u0000"))) { fails++; printf("FAIL products %s: %d %s\n", bad[i], rc, e.msg); }
        if (rc != -100) free(b);
    }
    free(data);
    printf("products: mixed pack, absent, null and %d bad lists checked\n", (int)(sizeof bad / sizeof *bad));
}

/* ------------------------------------------------------------------ malformed input */

static void put16(uint8_t *p, unsigned v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); }
static void put32(uint8_t *p, uint32_t v) { int i; for (i = 0; i < 4; i++) p[i] = (uint8_t)(v >> (8 * i)); }
static void putf64(uint8_t *p, double v) { uint64_t u; int i; memcpy(&u, &v, 8); for (i = 0; i < 8; i++) p[i] = (uint8_t)(u >> (8 * i)); }

/* recompute the CRC of an E5C1 blob (or the one inside an EWD1 wrapper) */
static void reseal(uint8_t *b, size_t n)
{
    size_t o = (n >= 4 && memcmp(b, "EWD1", 4) == 0) ? 12 : 0;
    if (n >= o + 10) put32(b + o + 6, nd_crc32(0, b + o + 10, n - o - 10));
}

/* an E5C1 v3 blob, no rules, sections payload/mask/outliers/ebmap; returns its length */
static size_t make_e5c1(uint8_t *b, int method, unsigned T, unsigned Y, unsigned X, double lo, double hi,
                        const uint8_t dig[8], const uint8_t *payload, size_t plen)
{
    size_t i = 10;
    int k;
    memcpy(b, "E5C1", 4);
    put16(b + 4, 3);
    b[i++] = (uint8_t)method;
    put16(b + i, T); put16(b + i + 2, Y); put16(b + i + 4, X); i += 6;
    putf64(b + i, 0.1); putf64(b + i + 8, lo); putf64(b + i + 16, hi); i += 24;
    b[i++] = 0;
    memcpy(b + i, dig, 8); i += 8;
    put32(b + i, (uint32_t)plen); i += 4;
    memcpy(b + i, payload, plen); i += plen;
    for (k = 0; k < 3; k++) { put32(b + i, 0); i += 4; }
    reseal(b, i);
    return i;
}

static int decode_rc(const uint8_t *b, size_t n, int check_digest, float **v)
{
    nd_options o;
    nd_blob_header h;
    nd_error e;
    nd_options_init(&o);
    o.check_digest = check_digest;
    *v = NULL;
    return nd_blob_decode(b, n, &o, v, &h, &e);
}

/* refused with the digest check on and (so a digest mismatch cannot hide it) off */
static void refused(const char *what, const uint8_t *b, size_t n)
{
    float *v;
    int cd;
    for (cd = 1; cd >= 0; cd--) {
        checks++;
        if (decode_rc(b, n, cd, &v) == ND_OK) { fails++; printf("FAIL %s: accepted (digest check %s)\n", what, cd ? "on" : "off"); }
        free(v);
    }
}

static void test_malformed(const char *dir)
{
    static const char *files[] = {"ctx.bin", "length.bin", "wrap.bin", "wrap-hier.bin", "zero.bin"};
    static const int methods[] = {ND_METHOD_CTX, ND_METHOD_CTX3, ND_METHOD_HIER, ND_METHOD_HIER2, ND_METHOD_VARBOUND};
    char path[4096];
    uint8_t *b, blob[256], zero8[8] = {0}, dig[8];
    size_t n, i, m;
    float *v, one = 1.0f;
    nd_pack *p;
    nd_error e;
    nd_blake2b_ctx bc;
    for (i = 0; i < sizeof files / sizeof *files; i++) {
        snprintf(path, sizeof path, "%s/malformed/%s", dir, files[i]);
        checks++;
        if (read_all(path, &b, &n)) { fails++; printf("FAIL cannot read %s\n", path); continue; }
        refused(files[i], b, n);
        free(b);
    }
    snprintf(path, sizeof path, "%s/malformed/empty.e5c", dir);
    checks++;
    if (nd_pack_open(path, &p, &e) == ND_OK) { fails++; printf("FAIL empty.e5c: opened\n"); nd_pack_close(p); }
    /* range-coded payloads shorter than the 5 priming bytes */
    for (i = 0; i < sizeof methods / sizeof *methods; i++)
        for (m = 0; m < 5; m++) {
            n = make_e5c1(blob, methods[i], 1, 1, 1, -INFINITY, INFINITY, zero8, zero8, m);
            refused("short payload", blob, n);
        }
    {   /* ctx-2d with one 3-byte frame */
        uint8_t fr[7] = {3, 0, 0, 0, 0, 0, 0};
        n = make_e5c1(blob, ND_METHOD_CTX2D, 1, 1, 1, -INFINITY, INFINITY, zero8, fr, 7);
        refused("short ctx-2d frame", blob, n);
    }
    /* mixed limits: const 0.0, lo = 1e300 (float32 +inf), hi = 1: the clip gives 1.0,
     * as the Python and Rust decoders do (spec_probe.py) */
    {
        uint8_t pl[8];
        int rc;
        putf64(pl, 0.0);
        nd_blake2b_init(&bc, 8);
        nd_blake2b_update(&bc, &one, 4);
        nd_blake2b_final(&bc, dig);
        n = make_e5c1(blob, ND_METHOD_CONST, 1, 1, 1, 1e300, 1.0, dig, pl, 8);
        checks++;
        rc = decode_rc(blob, n, 1, &v);
        if (rc != ND_OK || v[0] != 1.0f) { fails++; printf("FAIL mixed limits: rc %d\n", rc); }
        free(v);
    }
    /* EWD1 corrections that are negative, -0.0 or not finite */
    snprintf(path, sizeof path, "%s/wd-drizzle.blob", dir);
    checks++;
    if (read_all(path, &b, &n)) { fails++; printf("FAIL cannot read %s\n", path); return; }
    {
        float bad[] = {-5e-5f, -0.0f, NAN, INFINITY, -INFINITY};
        uint8_t *q = (uint8_t *)malloc(n);
        for (i = 0; i < 5; i++) {
            uint32_t u;
            memcpy(q, b, n);
            memcpy(&u, &bad[i], 4);
            put32(q + 4, u);
            refused("EWD1 correction", q, n);
        }
        free(q);
    }
    free(b);
}

static uint64_t rng_state = 0x9E3779B97F4A7C15ull;
static uint64_t rnd(void)
{
    rng_state ^= rng_state >> 12;
    rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27;
    return rng_state * 0x2545F4914F6CDD1Dull;
}

/* truncations and single-byte corruptions (CRC re-sealed so they reach the payload
 * decoders); nothing may crash; most must be refused */
static void fuzz_dir(const char *dir, long *tried, long *ok_count)
{
    DIR *d = opendir(dir);
    struct dirent *de;
    char path[4096];
    if (!d) return;
    while ((de = readdir(d))) {
        uint8_t *b, *q;
        size_t n, i, k, o;
        float *v;
        size_t L = strlen(de->d_name);
        if (L < 6 || strcmp(de->d_name + L - 5, ".blob") != 0) continue;
        snprintf(path, sizeof path, "%s/%s", dir, de->d_name);
        if (read_all(path, &b, &n)) continue;
        q = (uint8_t *)malloc(n + 1);
        o = (n >= 4 && memcmp(b, "EWD1", 4) == 0) ? 12 : 0;
        for (k = 0; k < 120; k++) {
            size_t len = k < 80 ? (k < n ? k : n - 1) : (size_t)(rnd() % n);
            memcpy(q, b, len);
            (*tried)++;
            if (decode_rc(q, len, 1, &v) == ND_OK) (*ok_count)++;
            free(v);
            reseal(q, len);
            (*tried)++;
            if (decode_rc(q, len, 0, &v) == ND_OK) (*ok_count)++;
            free(v);
        }
        for (k = 0; k < 60 && n > o + 10; k++) {
            memcpy(q, b, n);
            i = o + 10 + (size_t)(rnd() % (n - o - 10));
            if (k % 2) q[i] = (uint8_t)rnd();
            else q[i] ^= (uint8_t)(1u << (rnd() % 8));
            reseal(q, n);
            (*tried)++;
            if (decode_rc(q, n, 1, &v) == ND_OK) (*ok_count)++;
            free(v);
            (*tried)++;
            if (decode_rc(q, n, 0, &v) == ND_OK) (*ok_count)++;
            free(v);
        }
        free(q);
        free(b);
    }
    closedir(d);
}

static void test_fuzz(const char *dir)
{
    char path[4096];
    long tried = 0, ok_count = 0;
    fuzz_dir(dir, &tried, &ok_count);
    snprintf(path, sizeof path, "%s/real", dir);
    fuzz_dir(path, &tried, &ok_count);
    checks++;
    if (tried < 10000 || ok_count * 2 > tried) { fails++; printf("FAIL fuzz: %ld accepted of %ld\n", ok_count, tried); }
    printf("fuzz: %ld mutated blobs, %ld refused, no crash\n", tried, tried - ok_count);
}

int main(int argc, char **argv)
{
    test_hashes();
    test_json();
    test_tiles();
    if (argc > 1) test_fixtures(argv[1]);
    if (argc > 1) test_malformed(argv[1]);
    if (argc > 1) test_products(argv[1]);
    if (argc > 1) test_fuzz(argv[1]);
    if (argc > 2) test_pack_mem(argv[2]);
    printf("%d checks, %d failures\n", checks, fails);
    return fails ? 1 : 0;
}
