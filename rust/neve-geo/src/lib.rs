//! `neve-geo`: the hot loops of `neve.geo` in Rust.
//!
//! * [`crs`]: conversions between WGS84 longitude/latitude and the British National Grid
//!   (OS Helmert datum shift), Irish Transverse Mercator, UTM and web Mercator. The same
//!   formulas as `neve.geo`'s NumPy code (Krüger series to sixth order, Karney 2011), point
//!   by point, so results agree with it to rounding (well under a micrometre).
//! * [`bng`]: British National Grid references: write, parse, and name tiles.
//! * [`tiles`]: which tile of a catalogue holds each point, for regular tile grids (a table
//!   lookup) and irregular ones (a bucket grid).
//!
//! Every array function splits its input over threads ([`par`]); there are no
//! dependencies, so the crate builds for WebAssembly as it is (one thread there).

pub mod bng;
pub mod crs;
pub mod par;
pub mod tiles;

/// What went wrong, as a message for the caller (Python raises it as ValueError).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(pub String);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

pub(crate) fn err<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error(msg.into()))
}
