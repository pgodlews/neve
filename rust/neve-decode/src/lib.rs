//! Independent decoder for the Névé compressed ERA5 format.
//!
//! Layers (see FORMAT.md at the repository root):
//! * [`pack`]: month packs (`E5CM`, one variable, tier and month; 256 tiles x days).
//! * [`blob`]: one tile-day (`E5C1` blob v3, the "safe" container) and the rain
//!   wrapper (`EWD1`, [`blob::decode_any`]).
//! * payload codecs: [`hier`] (hier, hier2, varbound), [`ctx`] (ctx, ctx3), plus
//!   [`ctxmask`] for context-coded missing-value masks.
//!
//! Decoding is bit-exact with the Python reference decoder (`neve.safe.decompress`,
//! `neve.wetdry.decompress`, `neve.pack.Pack`): every blob carries a 64-bit digest
//! of its decoded float32 values, and [`blob::decode`] checks it by default.

pub mod blob;
pub mod cloudpack;
pub mod ctx;
pub mod ctxmask;
pub mod hash;
pub mod hier;
pub mod npy;
pub mod pack;
pub mod progressive;
pub mod rc;

use std::fmt;

#[derive(Debug)]
pub enum Error {
    /// The bytes do not follow the format (bad magic, version, lengths, ...).
    Format(String),
    /// A checksum or digest does not match (corruption, or a decoder mismatch).
    Integrity(String),
    Io(std::io::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Format(s) => write!(f, "format error: {s}"),
            Error::Integrity(s) => write!(f, "integrity error: {s}"),
            Error::Io(e) => write!(f, "I/O error: {e}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

pub type Result<T> = std::result::Result<T, Error>;
