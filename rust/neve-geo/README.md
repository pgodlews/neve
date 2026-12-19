# neve-geo

The hot loops of `neve.geo` in Rust, with no dependencies: conversions between WGS84
longitude/latitude and the British National Grid (OS Helmert datum shift), Irish
Transverse Mercator, UTM and web Mercator (Krüger series to sixth order, Karney 2011);
British National Grid references (write, parse, name 5 km quadrants and other tiles); and
which tile of a catalogue holds each point. Array functions split their points over
threads (`std::thread::scope`; one thread on WebAssembly).

The arithmetic follows the NumPy code in `src/neve/geo.py` step by step, so the two agree
to rounding; `tests/test_geo_rust.py` checks that, and `cargo test` checks the Ordnance
Survey worked example, round trips and grid references. Python reaches it through
`neve-rs` (`rust/neve-py`, functions `geo_*` and `GeoTileIndex`).
