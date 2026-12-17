import sys, pathlib, numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from decompose import run
from chunk_consistency import chunk_totals, analyse
from neve import era5land
D = sys.argv[1]
for v in ("ro",):
    a = np.load(f"{D}/cds_{v}_2023-05-01.npy")
    tots = {p: chunk_totals(run(a, era5land.VARIABLES[v]["eb"][p])[0]) for p in ("standard", "compact")}
    print(f"simulated {v} 2023-05-01 (source known):"); analyse(tots, truth=chunk_totals(a))
a = np.load(f"{D}/eodc_tp_2022-01-01.npy")
tots = {p: chunk_totals(run(a, era5land.VARIABLES["tp"]["eb"][p])[0]) for p in ("fine", "standard", "compact")}
print("simulated tp from EODC 2022-01-01 (source known):"); analyse(tots, truth=chunk_totals(a))
