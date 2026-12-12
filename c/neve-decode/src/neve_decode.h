/* neve_decode: a clean-room C99 decoder for the Névé compressed ERA5 format
 * (format "e5cm-4": month pack E5CM v2, tile blob E5C1 v3, rain wrapper EWD1),
 * written from FORMAT.md only.
 *
 * Decoding only. Depends on libzstd, the C standard library and libm; reading packs
 * from files uses POSIX open/pread (packs can also be read from memory). Optional
 * multi-threading with pthreads (build with -DND_THREADS).
 *
 * All functions return ND_OK (0) on success or a negative nd_status; when an
 * nd_error pointer is given it receives a message. Decoded arrays are float32,
 * C order (hours, latitude, longitude); missing values are NaN with the bit pattern
 * 0x7FC00000. */
#ifndef NEVE_DECODE_H
#define NEVE_DECODE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ND_VERSION "0.2.0"

typedef enum {
    ND_OK = 0,
    ND_ERR_IO = -1,          /* could not read a file */
    ND_ERR_NOMEM = -2,       /* allocation failed */
    ND_ERR_FORMAT = -3,      /* malformed input (bad magic, lengths, sections, ...) */
    ND_ERR_CHECKSUM = -4,    /* CRC-32, header SHA-256 or index BLAKE2b mismatch */
    ND_ERR_DIGEST = -5,      /* decoded values do not match the blob's digest */
    ND_ERR_UNSUPPORTED = -6, /* valid but not handled (version, tiling) */
    ND_ERR_ARG = -7,         /* bad argument (tile, day, hour range) */
    ND_ERR_LIMIT = -8        /* blob larger than nd_options.max_values */
} nd_status;

typedef struct {
    int code;
    char msg[256];
} nd_error;

const char *nd_status_str(int code);

typedef struct {
    int check_digest;        /* compare the decoded values with the blob digest (default 1) */
    uint64_t max_values;     /* refuse blobs with more than this many values (default 2^28) */
} nd_options;

void nd_options_init(nd_options *o);

/* ------------------------------------------------------------------ blobs */

enum { ND_KIND_E5C1 = 1, ND_KIND_EWD1 = 2 };
enum { ND_MASK_NONE = 0, ND_MASK_ALL = 1, ND_MASK_CTX = 2, ND_MASK_ZSTD = 3 };
enum {
    ND_METHOD_CTX = 1, ND_METHOD_CTX2D = 2, ND_METHOD_CTX3 = 3, ND_METHOD_HIER = 4,
    ND_METHOD_HIER2 = 5, ND_METHOD_VARBOUND = 6, ND_METHOD_CONST = 7
};
const char *nd_method_name(int method);
const char *nd_mask_name(int mask_kind);

typedef struct {
    int kind;                /* ND_KIND_E5C1 or ND_KIND_EWD1 */
    float wd_c;              /* EWD1: value for wet cells that decode to 0 */
    float wd_dry_below;      /* EWD1: informational */
    /* the (inner) E5C1 blob */
    int method;              /* ND_METHOD_* */
    unsigned T, Y, X;
    double eb, lo, hi;
    unsigned n_rules;
    const uint8_t *rules;    /* n_rules x (f64 lo, f64 hi, f64 eb), points into the blob */
    uint8_t digest[8];
    int mask_kind;           /* ND_MASK_* */
    const uint8_t *payload, *mask, *outliers, *ebmap; /* sections, point into the blob */
    size_t payload_len, mask_len, outliers_len, ebmap_len;
} nd_blob_header;

/* Parses and checks the container (magic, version, CRC-32, section layout) of an
 * E5C1 or EWD1 blob without decoding values. */
int nd_blob_parse(const uint8_t *blob, size_t n, nd_blob_header *h, nd_error *err);

/* Number of exceptions stored in a parsed blob (decompresses that section). */
int nd_blob_count_outliers(const nd_blob_header *h, size_t *count, nd_error *err);

/* Decodes a blob into out (T*Y*X floats, allocated by the caller after
 * nd_blob_parse). If expect_T/Y/X are non-zero the blob's shape must equal them
 * (checked before decoding). */
int nd_blob_decode_into(const uint8_t *blob, size_t n, const nd_options *opt,
                        unsigned expect_T, unsigned expect_Y, unsigned expect_X,
                        float *out, size_t out_count, nd_blob_header *h, nd_error *err);

/* Same, allocating the result with malloc (free with free()). */
int nd_blob_decode(const uint8_t *blob, size_t n, const nd_options *opt, float **out,
                   nd_blob_header *h, nd_error *err);

/* ------------------------------------------------------------------ month packs */

#define ND_GRID_Y 721
#define ND_GRID_X 1440
#define ND_TILES 256

typedef struct nd_pack nd_pack;

int nd_pack_open(const char *path, nd_pack **out, nd_error *err);
/* A pack held in memory (not copied; must outlive the nd_pack). */
int nd_pack_open_mem(const uint8_t *data, size_t n, nd_pack **out, nd_error *err);
void nd_pack_close(nd_pack *p);

const char *nd_pack_var(const nd_pack *p);
int nd_pack_tier(const nd_pack *p);
int nd_pack_n_days(const nd_pack *p);
int nd_pack_hours_per_day(const nd_pack *p);
const char *nd_pack_date(const nd_pack *p, int day);
/* "era5" (final) or "era5t" (provisional ERA5T) for a day, from the optional header key
 * `products` ("era5" for every day when it is absent); NULL if day is out of range. */
const char *nd_pack_product(const nd_pack *p, int day);
const char *nd_pack_header_json(const nd_pack *p, size_t *len);
uint64_t nd_pack_file_size(const nd_pack *p);

/* Tile t covers rows [y0, y1) and columns [x0, x1) of the 721 x 1440 grid. */
void nd_tile_bounds(int t, int *y0, int *y1, int *x0, int *x1);

/* Index entry of tile t, day d (offset from the start of the data area). */
int nd_pack_index(const nd_pack *p, int t, int d, int64_t *offset, int64_t *length,
                  uint8_t digest[8]);

/* Reads the blob of tile t, day d into a malloc'd buffer and checks its index
 * digest. */
int nd_pack_read_blob(const nd_pack *p, int t, int d, uint8_t **blob, size_t *n, nd_error *err);

/* One tile of one day: out has hours_per_day * rows * cols floats. */
int nd_pack_decode_tile(const nd_pack *p, int t, int d, const nd_options *opt, float *out,
                        nd_error *err);

/* Whole globe, month hours [h0, h1): out has (h1-h0) * 721 * 1440 floats.
 * nthreads <= 1 decodes on the calling thread. */
int nd_pack_decode_hours(const nd_pack *p, int h0, int h1, const nd_options *opt, int nthreads,
                         float *out, nd_error *err);

/* Structure checks (Pack.verify): offsets contiguous from 0, lengths > 0, file
 * length; then reads every blob and checks its index digest. */
int nd_pack_verify_structure(const nd_pack *p, int check_blob_digests, nd_error *err);

/* SHA-256 of the whole pack file. */
int nd_pack_sha256(const nd_pack *p, uint8_t out[32], nd_error *err);

#ifdef __cplusplus
}
#endif

#endif
