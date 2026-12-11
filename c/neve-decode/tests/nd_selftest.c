/* Self-tests: hash vectors, JSON reader, tile edges; with a fixture directory also
 * decodes every *.blob listed in expected.txt and compares the SHA-256 of the output.
 *
 *   nd_selftest [FIXTURE_DIR [PACK]]
 *
 * With PACK, also checks that a pack read from memory decodes like the same file. */
#include "../src/neve_decode.h"
#include "../src/nd_hash.h"
#include "../src/nd_json.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

int main(int argc, char **argv)
{
    test_hashes();
    test_json();
    test_tiles();
    if (argc > 1) test_fixtures(argv[1]);
    if (argc > 2) test_pack_mem(argv[2]);
    printf("%d checks, %d failures\n", checks, fails);
    return fails ? 1 : 0;
}
