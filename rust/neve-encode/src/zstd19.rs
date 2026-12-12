//! zstd at level 19, as `pyzstd.compress(data, 19)` (CPython 3.14 `compression.zstd`):
//! one frame, compressed in a single `ZSTD_e_end` call, so the frame header carries
//! the content size and no checksum. The bytes depend on the libzstd version; this
//! crate pins zstd 1.5.7 (`zstd-sys` 2.0.16), the version CPython 3.14 bundles.

use zstd_safe::{CCtx, CParameter};

pub fn compress(src: &[u8]) -> Vec<u8> {
    let mut cctx = CCtx::create();
    cctx.set_parameter(CParameter::CompressionLevel(19))
        .expect("zstd: set level");
    let mut out: Vec<u8> = Vec::with_capacity(zstd_safe::compress_bound(src.len()));
    cctx.compress2(&mut out, src).expect("zstd: compress2");
    out
}

/// The linked libzstd version, e.g. "1.5.7" (compare with `pyzstd.zstd_version`).
pub fn version() -> String {
    let v = zstd_safe::version_number();
    format!("{}.{}.{}", v / 10000, (v / 100) % 100, v % 100)
}
