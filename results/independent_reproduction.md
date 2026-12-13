# Reproduce the independent grid study

The [plan](independent_protocol.md) predates these results. The
[runner](../exp/independent.py) pins SHA-256 for seven downloads
(220,467,742 bytes). The spacing test also uses one previously cached
[Well mixing file](grids.md#data-and-attribution). The CSV files record
SHA-256 for each uncompressed float32 chunk in C order.

NOAA OI SST V2 and NCEP/NCAR Reanalysis 1 data provided by NOAA PSL,
Boulder, Colorado, USA, from [their website](https://psl.noaa.gov).
The [OI SST monthly field](https://psl.noaa.gov/thredds/dodsC/Datasets/noaa.oisst.v2/sst.mnmean.nc.html)
uses hundredths of a degree. The [daily air field](https://psl.noaa.gov/data/gridded/data.ncep.reanalysis.html)
uses kelvin at pressure index 5 (500 hPa). Both requests use DAP2 binary
arrays. Changes to the upstream bytes, including headers, will stop the
runner. The [NCAR WRF examples](https://www.ncl.ucar.edu/Applications/Data/)
supply perturbation potential temperature and staggered U. The [Athena++
dataset](https://huggingface.co/datasets/pedrota2000/NS_simulation/tree/fc78213176fc8096ee4ac8527edecec7e1f999e4)
supplies big-endian VTK cell data for the isothermal turbulence simulation.

## Build

Use a fresh working directory for dependencies. From the repository
root in an activated Python environment use the [original grid benchmark
environment and HPEZ build](grids.md#reproduction) and
[release Rust extension](../rust/neve-py/README.md#build). We used
Python 3.14.3, NumPy 2.5.5, SciPy 1.18.1, Numba 0.68.1, pyzstd 0.20.1,
pysz 1.1.0, zfpy 1.0.1, hdf5plugin 7.1.0, h5py 3.16.0 and numcodecs
0.17.1. External programs used Apple Clang, CMake, pkg-config and
libzstd 1.6.0. Set `work` to the same absolute directory as for HPEZ.

Build [MGARD-X](https://github.com/CODARcode/MGARD/tree/024ccc2b8ca4a787cfc6f227a6d14e7fd9cb76cb)
with the default serial backend, using a private Protobuf install.

```sh
git clone --branch v21.12 --depth 1 https://github.com/protocolbuffers/protobuf.git "$work/pb"
cmake -S "$work/pb" -B "$work/pbb" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$work/local" -Dprotobuf_BUILD_TESTS=OFF \
    -Dprotobuf_BUILD_SHARED_LIBS=ON -DCMAKE_POLICY_VERSION_MINIMUM=3.5
cmake --build "$work/pbb" --target install -j 6
export PATH="$work/local/bin:$PATH" PKG_CONFIG_PATH="$work/local/lib/pkgconfig"
git clone --branch 1.6.0 --depth 1 https://github.com/CODARcode/MGARD.git "$work/mgard"
cmake -S "$work/mgard" -B "$work/mgb" -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_TESTING=OFF -DCMAKE_POLICY_VERSION_MINIMUM=3.5
cmake --build "$work/mgb" --target mgard-x -j 6
```

Build [CliZ v2](https://github.com/szcompressor/CliZ_v2/tree/cee5c61bf8571a05d3ba25139741c819abdeba18)
from source. Rebuild the bundled FFTW archive separately and use
system libzstd. The generated source steps match the upstream starter.

```sh
git clone https://github.com/szcompressor/CliZ_v2.git "$work/cliz"
git -C "$work/cliz" checkout --detach cee5c61bf8571a05d3ba25139741c819abdeba18
mkdir -p "$work/bin"
(
    set -e
    cd "$work"
    tar -xzf cliz/fftw-3.3.10.tar.gz
    (cd fftw-3.3.10 && ./configure --enable-float --prefix="$work/fft" && make -j 6 && make install)
    cd cliz
    for d in choose_method DC transform; do (cd "$d" && python code_generation.py); done
    for exe in cliz_compress cliz_decompress; do
        clang++ -O3 -std=c++17 -I"$work/fft/include" "$exe.cpp" -o "$work/bin/$exe" \
            -L"$work/fft/lib" -lfftw3f $(pkg-config --cflags --libs libzstd)
    done
)
```

## Run

The first invocation produces the four families in order. The recorded
size experiment ran one process per family with `--family` and concatenated
their CSVs in the same order. CliZ runs separately. The two secondary
runs use adjusted internal tolerances or an alternate lossless stage.
Run the timing experiment separately from other workloads.

```sh
cache="$HOME/.cache/neve/grids"
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mg="$work/mgb/bin/mgard-x"
python exp/independent.py "$cache" "$work/independent.csv" --mgard "$mg" --qoz "$work/build/test/qoz"
python exp/independent.py "$cache" "$work/independent_cliz.csv" --cliz "$work/bin"
python exp/independent.py "$cache" "$work/continuity.csv" --continuity
python exp/independent.py "$cache" "$work/mgard_huffman.csv" --mgard "$mg" --huffman
python exp/independent.py "$cache" "$work/independent_guard.csv" --cliz "$work/bin" --guard
python exp/independent_speed.py "$cache" "$work/independent_speed.csv"
python -m pytest -q tests/test_independent.py
python exp/independent_summary.py
```

The final two commands check and summarise the **checked-in** records.
For local outputs, set the module's results directory explicitly.

```sh
PYTHONPATH="$PWD/exp" python -c 'import independent_summary as s, sys; s.RESULTS=s.Path(sys.argv[1]); s.main()' "$work"
```
