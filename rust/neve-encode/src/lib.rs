//! Encoder for the Névé compressed ERA5 format, byte-identical to the Python/numba
//! reference encoder (`neve.safe.compress`, `neve.wetdry.compress`,
//! `neve.build.encode_day`).
//!
//! The payload codec is not written twice: the hierarchical traversal of
//! `neve-decode` ([`neve_decode::hier`]) is generic over the range coder's direction, so
//! the encoder here runs the very code the decoder runs, with
//! [`neve_decode::rc::Encoder`] in place of the decoder. This crate adds what only an
//! encoder needs: the float32 margin, physical limits and exceptions of the safe
//! container ([`safe`]), the rain wet/dry wrapper ([`wetdry`]), the context-coded
//! mask encoder ([`ctxmask`]), zstd at level 19 ([`zstd19`]) and a whole
//! variable-day over the 256 tiles with decode-and-verify ([`day`]).
//!
//! Scope: everything `neve.build.encode_day` produces (methods `hier2` and `const`,
//! zstd and context-coded masks, exceptions, the self-check patch list, `EWD1` rain
//! blobs), plus `hier`. Value rules, bound maps (`varbound`) and the `ctx`/`ctx3`
//! codecs are not implemented: `neve.rust_encode` sends those to the Python encoder.

pub mod ctxmask;
pub mod day;
pub mod progressive;
pub mod safe;
pub mod wetdry;
pub mod zstd19;

use std::fmt;

#[derive(Debug)]
pub enum Error {
    /// The input is refused, as the Python encoder refuses it (ValueError there).
    Refused(String),
    /// A check after encoding failed: bound broken, mask changed, decoder mismatch
    /// (RuntimeError in the Python encoder). Should never happen; please report.
    Broken(String),
    /// Not implemented in Rust (the caller falls back to the Python encoder).
    Unsupported(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Refused(s) => write!(f, "{s}"),
            Error::Broken(s) => write!(f, "{s}"),
            Error::Unsupported(s) => write!(f, "not supported by the Rust encoder: {s}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<neve_decode::Error> for Error {
    fn from(e: neve_decode::Error) -> Self {
        Error::Broken(format!("decoding the new blob failed: {e}"))
    }
}

pub type Result<T> = std::result::Result<T, Error>;
