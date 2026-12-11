/* SHA-256, BLAKE2b (variable digest length, unkeyed) and CRC-32 (zlib).
 * Self-contained, no dependencies. */
#ifndef ND_HASH_H
#define ND_HASH_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint32_t h[8];
    uint64_t len;          /* bytes hashed so far */
    uint8_t buf[64];
    size_t nbuf;
} nd_sha256_ctx;

void nd_sha256_init(nd_sha256_ctx *c);
void nd_sha256_update(nd_sha256_ctx *c, const void *data, size_t n);
void nd_sha256_final(nd_sha256_ctx *c, uint8_t out[32]);
void nd_sha256(const void *data, size_t n, uint8_t out[32]);

typedef struct {
    uint64_t h[8];
    uint64_t t[2];
    uint8_t buf[128];
    size_t nbuf;
    size_t outlen;
} nd_blake2b_ctx;

/* outlen 1..64 is the BLAKE2b digest-length parameter (not a truncation). */
int nd_blake2b_init(nd_blake2b_ctx *c, size_t outlen);
void nd_blake2b_update(nd_blake2b_ctx *c, const void *data, size_t n);
void nd_blake2b_final(nd_blake2b_ctx *c, uint8_t *out);

uint32_t nd_crc32(uint32_t crc, const void *data, size_t n); /* start with crc = 0 */

/* lower-case hex of n bytes into out (2n+1 bytes) */
void nd_hex(const uint8_t *b, size_t n, char *out);

#endif
