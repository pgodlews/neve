# Névé: error-bounded ERA5 that a laptop and a home connection can use

The paper (`neve-paper.pdf`, 17 December 2026, [doi:10.5281/zenodo.25320664](https://doi.org/10.5281/zenodo.25320664)),
its source and everything needed to rebuild it. It leads with access: precision the reader chooses, files a home connection
can read, a short path from an idea to a result. Compression results are reported as a
consequence, with the wins and the losses.

## Build

    ../.venv/bin/python make.py     # tables, figures and numbers -> gen/
    tectonic -X compile main.tex --outdir build

`main.tex` contains no measured number typed by hand except the benchmark's bounds in one
table header: every other figure is a macro from `gen/numbers.tex` or a row of a generated
table. `make.py` lists its sources at the top.

## Experiments that belong to the paper

| File | What | How to rerun |
|---|---|---|
| `spacing.py`, `spacing.csv` | ERA5 at 1, 3, 6, 12, 24 h spacing, coded together and frame by frame | `../.venv/bin/python spacing.py` (reads ARCO-ERA5) |
| `sperr_check.py`, `sperr_check.csv` | Névé against the SPERR build ClimateBenchPress ships, one day of hourly ERA5 | see the file's docstring (needs a ClimateBenchPress compressor checkout) |
| `sperr_builds.csv` | the ERA5 sample's SPERR, SZ3 and ZFP setups on the benchmark's IFS fields | `sperr_check.py builds` |
| `land.py`, `land_sizes.csv`, `land_reads.csv`, `land_packs.csv` | published sizes of Névé ERA5-Land and timed reads of it over a home connection | `../.venv/bin/python land.py sizes`, then `reads` (reads Hugging Face) |
| `land_totals.py`, `land_totals.csv`, `land_totals_chunks.csv` | whether the published profiles of ERA5-Land agree on a day's land total of rain and runoff | `../.venv/bin/python land_totals.py` (reads Hugging Face, about 2 GB of memory) |
| `../exp/era5land_validate.py`, `../results/era5land_sample/` | a 1 % sample of the published ERA5-Land files (20 variables from ECMWF's ARCO store, 2,231 variable-days) checked against the source, and the same days encoded again with the 0.6.1 writer | `../.venv/bin/python ../exp/era5land_validate.py run OUT`, then `summary OUT` (needs a CDS API token for the ARCO store; about 40 core-hours next to the store; `sample.csv` in the results folder fixes the days) |
| `../exp/era5land_rivals.py`, `../results/era5land_rivals/` | Névé against SZ3, ZFP, SPERR, Blosc-LZ4 and pcodec on every tenth day of that sample, as shipped and with the sea filled two ways for the codecs that need a full grid; `../exp/zfp_missing_values.py` shows ZFP's machine-dependent result on missing values | `../exp/era5land_rivals.py run OUT --sample ../results/era5land_sample/sample.csv`, then `summary OUT` (same token; `numcodecs-wasm-sperr` 0.2.0 for SPERR) |
| `../exp/era5land_total_tolerance.py` | whether a tighter total tolerance in the writer changes the area-weighted totals of rain and snowfall (it does not) | see the file's docstring |
| `../results/era5land_totals_check/` | why the pilot's fine rain total was 0.7 % high, and the runoff surplus it led to | record of an investigation; see its README |
| `other_data.py`, `other_data_study.csv`, `other_data_cases.csv` | totals of the hier2 study on other data, recomputed from the result files on the branch `research/hier2` (commit pinned in the script) | `../.venv/bin/python other_data.py study` (needs that branch in the local clone) |
| `other_data_repro.csv` | the released writer on the study's 48 frozen cases, against the sizes the study recorded | `other_data.py repro` (needs the study's cached inputs in `~/.cache/neve/grids` and scipy for the WRF files) |
| `other_data_sperr.csv` | the same 48 cases with the SPERR build ClimateBenchPress ships | `other_data.py export WORKDIR`, then `sperr WORKDIR` in the benchmark's environment |
| `other_data_recipe.csv` | profile, write, check and read on four arrays from other fields | `other_data.py recipe` |
| `../results/climatebenchpress/` | ClimateBenchPress IFS pressure and wind task | `../exp/climatebenchpress_neve.py` |
| `../results/profile_ablation/` | one forecaster trained on each of the three profiles | its README |

## Known limits of the evidence

* `results/card_sample.csv.gz` ran SPERR through the HDF5 filter in `hdf5plugin`, which
  gives files 1.9 to 3.3 times larger than a current SPERR. The paper leaves SPERR out of
  the sample tables and uses `sperr_check.csv` instead. The dataset card and
  `results/card_tables.md` still carry the old SPERR numbers.
* The ClimateBenchPress table has no TTHRESH row: the benchmark's build of it fails at
  decode at all three bounds (`../results/climatebenchpress/ifs-uncompressed_failures.csv`).
* The branch `research/hier2` has to stay in the repository: reference 16 of the paper
  points at it (commit `a6dce27`), and `other_data.py study` reads the study's result files
  from that commit.
* Section 8 quotes a study on the branch `research/hier2`. Only its first four sources (48
  cases) were rerun with a current SPERR; the other rows of its table still rest on the
  `hdf5plugin` SPERR build and are marked so. The arrays are small (at most 4 million
  values). The read costs in the recipe table are counted from the pack's index, not timed
  over a network.
* The training timings of the Colab recipes are quoted from the recipes, not re-measured.
* The ERA5-Land comparison (Section 7.4) covers the 20 variables from the ARCO store, not
  the ten from the Climate Data Store, and leaves out EBCC. ZFP's different result on
  missing values on two machines is observed and reproduced on a small piece, not explained.
* The published size and coverage of Névé ERA5-Land in Section 5 are a snapshot of
  17 December 2026; the dataset is still being filled. `land.py sizes` and `make.py`
  refresh them.
