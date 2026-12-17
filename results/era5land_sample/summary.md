# ERA5-Land sample check

2231 variable-days, 5020 published day-profiles, 0 with an error. Code: 88012e4 (fix branch).

## Published files against the source

| Variable | Profile | Days | Worst error / bound | Points over the bound | Mask differences | Outside limits | Dry made wet | Wet made dry |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| d2m | compact | 111 | 0.999969 | 0 | 0 | 0 | 0 | 0 |
| d2m | standard | 111 | 0.999908 | 0 | 0 | 0 | 0 | 0 |
| d2m | fine | 111 | 0.999451 | 0 | 0 | 0 | 0 | 0 |
| sde | compact | 111 | 1.000000 | 0 | 0 | 0 | 0 | 213162852 |
| sde | standard | 111 | 1.000000 | 0 | 0 | 0 | 0 | 113559591 |
| sf | compact | 111 | 1.000000 | 0 | 0 | 0 | 0 | 0 |
| sf | standard | 111 | 1.000000 | 0 | 0 | 0 | 0 | 0 |
| skt | compact | 111 | 0.999969 | 0 | 0 | 0 | 0 | 0 |
| skt | standard | 111 | 0.999908 | 0 | 0 | 0 | 0 | 0 |
| snowc | compact | 111 | 1.000000 | 0 | 0 | 0 | 0 | 0 |
| snowc | standard | 111 | 1.000000 | 0 | 0 | 0 | 0 | 0 |
| sp | compact | 111 | 0.999980 | 0 | 0 | 0 | 0 | 0 |
| sp | standard | 111 | 0.999922 | 0 | 0 | 0 | 0 | 0 |
| ssrd | compact | 111 | 1.000000 | 0 | 0 | 0 | 0 | 252421986 |
| ssrd | standard | 111 | 1.000000 | 0 | 0 | 0 | 0 | 129688541 |
| stl1 | compact | 111 | 0.999969 | 0 | 0 | 0 | 0 | 0 |
| stl1 | standard | 111 | 0.999908 | 0 | 0 | 0 | 0 | 0 |
| stl1 | fine | 111 | 0.999451 | 0 | 0 | 0 | 0 | 0 |
| stl2 | compact | 111 | 0.999969 | 0 | 0 | 0 | 0 | 0 |
| stl2 | standard | 111 | 0.999908 | 0 | 0 | 0 | 0 | 0 |
| stl3 | compact | 112 | 0.999969 | 0 | 0 | 0 | 0 | 0 |
| stl3 | standard | 112 | 0.999908 | 0 | 0 | 0 | 0 | 0 |
| stl4 | compact | 112 | 0.999969 | 0 | 0 | 0 | 0 | 0 |
| stl4 | standard | 112 | 0.999908 | 0 | 0 | 0 | 0 | 0 |
| strd | compact | 112 | 1.000000 | 0 | 0 | 0 | 0 | 0 |
| strd | standard | 112 | 0.999998 | 0 | 0 | 0 | 0 | 0 |
| swvl1 | compact | 112 | 1.000000 | 0 | 0 | 0 | 0 | 0 |
| swvl1 | standard | 112 | 1.000000 | 0 | 0 | 0 | 0 | 0 |
| swvl1 | fine | 112 | 0.999999 | 0 | 0 | 0 | 0 | 0 |
| swvl2 | compact | 112 | 1.000000 | 0 | 0 | 0 | 0 | 0 |
| swvl2 | standard | 112 | 0.999998 | 0 | 0 | 0 | 0 | 0 |
| swvl3 | compact | 112 | 0.999999 | 0 | 0 | 0 | 0 | 0 |
| swvl3 | standard | 112 | 0.999996 | 0 | 0 | 0 | 0 | 0 |
| swvl4 | compact | 112 | 1.000000 | 0 | 0 | 0 | 0 | 0 |
| swvl4 | standard | 112 | 0.999998 | 0 | 0 | 0 | 0 | 0 |
| t2m | compact | 112 | 0.999969 | 0 | 0 | 0 | 0 | 0 |
| t2m | standard | 112 | 0.999908 | 0 | 0 | 0 | 0 | 0 |
| t2m | fine | 112 | 0.999451 | 0 | 0 | 0 | 0 | 0 |
| tp | compact | 112 | 1.000000 | 0 | 0 | 0 | 0 | 0 |
| tp | standard | 112 | 1.000000 | 0 | 0 | 0 | 0 | 0 |
| tp | fine | 112 | 1.000000 | 0 | 0 | 0 | 0 | 0 |
| u10 | compact | 112 | 1.000000 | 0 | 0 | 0 | 0 | 0 |
| u10 | standard | 112 | 0.999999 | 0 | 0 | 0 | 0 | 0 |
| v10 | compact | 112 | 1.000000 | 0 | 0 | 0 | 0 | 0 |
| v10 | standard | 112 | 0.999999 | 0 | 0 | 0 | 0 | 0 |

## Encoded again with this code

| Variable | Profile | Days | Days with the same values | Chunks changed | Bytes, published | Bytes, new | Change | Worst error / bound, new |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| d2m | compact | 111 | 111 | 0 | 297.4 MB | 297.4 MB | +0.00 % | as published |
| d2m | standard | 111 | 111 | 0 | 822.7 MB | 822.7 MB | +0.00 % | as published |
| d2m | fine | 111 | 111 | 0 | 2198.1 MB | 2198.1 MB | +0.00 % | as published |
| sde | compact | 111 | 111 | 0 | 56.6 MB | 56.6 MB | +0.00 % | as published |
| sde | standard | 111 | 111 | 0 | 94.5 MB | 94.5 MB | +0.00 % | as published |
| sf | compact | 111 | 92 | 19 | 31.5 MB | 31.5 MB | +0.00 % | 0.999999 |
| sf | standard | 111 | 41 | 133 | 44.2 MB | 44.3 MB | +0.17 % | 1.000000 |
| skt | compact | 111 | 111 | 0 | 380.9 MB | 380.9 MB | +0.00 % | as published |
| skt | standard | 111 | 111 | 0 | 930.3 MB | 930.3 MB | +0.00 % | as published |
| snowc | compact | 111 | 111 | 0 | 46.1 MB | 46.1 MB | +0.00 % | as published |
| snowc | standard | 111 | 111 | 0 | 75.7 MB | 75.7 MB | +0.00 % | as published |
| sp | compact | 111 | 111 | 0 | 287.8 MB | 287.8 MB | +0.00 % | as published |
| sp | standard | 111 | 111 | 0 | 552.6 MB | 552.6 MB | +0.00 % | as published |
| ssrd | compact | 111 | 111 | 0 | 219.6 MB | 219.6 MB | +0.00 % | as published |
| ssrd | standard | 111 | 111 | 0 | 428.6 MB | 428.6 MB | +0.00 % | as published |
| stl1 | compact | 111 | 111 | 0 | 273.6 MB | 273.6 MB | +0.00 % | as published |
| stl1 | standard | 111 | 111 | 0 | 659.1 MB | 659.1 MB | +0.00 % | as published |
| stl1 | fine | 111 | 111 | 0 | 1613.7 MB | 1613.7 MB | +0.00 % | as published |
| stl2 | compact | 111 | 111 | 0 | 180.5 MB | 180.5 MB | +0.00 % | as published |
| stl2 | standard | 111 | 111 | 0 | 409.7 MB | 409.7 MB | +0.00 % | as published |
| stl3 | compact | 112 | 112 | 0 | 125.4 MB | 125.4 MB | +0.00 % | as published |
| stl3 | standard | 112 | 112 | 0 | 291.0 MB | 291.0 MB | +0.00 % | as published |
| stl4 | compact | 112 | 112 | 0 | 98.8 MB | 98.8 MB | +0.00 % | as published |
| stl4 | standard | 112 | 112 | 0 | 250.9 MB | 250.9 MB | +0.00 % | as published |
| strd | compact | 112 | 112 | 0 | 126.8 MB | 126.8 MB | +0.00 % | as published |
| strd | standard | 112 | 112 | 0 | 360.3 MB | 360.3 MB | +0.00 % | as published |
| swvl1 | compact | 112 | 112 | 0 | 225.4 MB | 225.4 MB | +0.00 % | as published |
| swvl1 | standard | 112 | 112 | 0 | 432.1 MB | 432.1 MB | +0.00 % | as published |
| swvl1 | fine | 112 | 112 | 0 | 686.4 MB | 686.4 MB | +0.00 % | as published |
| swvl2 | compact | 112 | 112 | 0 | 165.3 MB | 165.3 MB | +0.00 % | as published |
| swvl2 | standard | 112 | 112 | 0 | 327.3 MB | 327.3 MB | +0.00 % | as published |
| swvl3 | compact | 112 | 112 | 0 | 126.8 MB | 126.8 MB | +0.00 % | as published |
| swvl3 | standard | 112 | 112 | 0 | 269.6 MB | 269.6 MB | +0.00 % | as published |
| swvl4 | compact | 112 | 112 | 0 | 83.8 MB | 83.8 MB | +0.00 % | as published |
| swvl4 | standard | 112 | 112 | 0 | 183.2 MB | 183.2 MB | +0.00 % | as published |
| t2m | compact | 112 | 112 | 0 | 301.1 MB | 301.1 MB | +0.00 % | as published |
| t2m | standard | 112 | 112 | 0 | 816.3 MB | 816.3 MB | +0.00 % | as published |
| t2m | fine | 112 | 112 | 0 | 2120.7 MB | 2120.7 MB | +0.00 % | as published |
| tp | compact | 112 | 68 | 60 | 95.2 MB | 95.2 MB | +0.00 % | 1.000000 |
| tp | standard | 112 | 10 | 264 | 166.4 MB | 166.5 MB | +0.06 % | 1.000000 |
| tp | fine | 112 | 0 | 1513 | 410.7 MB | 412.5 MB | +0.45 % | 1.000000 |
| u10 | compact | 112 | 112 | 0 | 144.0 MB | 144.0 MB | +0.00 % | as published |
| u10 | standard | 112 | 112 | 0 | 474.9 MB | 474.9 MB | +0.00 % | as published |
| v10 | compact | 112 | 112 | 0 | 142.0 MB | 142.0 MB | +0.00 % | as published |
| v10 | standard | 112 | 112 | 0 | 467.2 MB | 467.2 MB | +0.00 % | as published |

## Totals of the total-corrected variables

Per day, decoded against source. Area-weighted: the global total with cos(latitude) weights. Grid sum: the plain sum over grid points, which the encoder keeps per chunk. Bands: the sum over 10 degree latitude bands of the absolute difference of their grid sums, as a share of the global sum (how much is displaced north or south). New: the same day encoded with this code.

| Variable | Profile | Days | Area-weighted: mean | worst | Grid sum: mean | Bands: mean | Chunks off | New, area-weighted: mean | worst | Chunks off | mass_retries=0 gives the published values |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sf | compact | 111 | -0.9469 % | -4.3346 % | +0.0019 % | 5.192 % | 19 of 29337 | -0.9486 % | -4.3346 % | 2 | 111 of 111 |
| sf | standard | 111 | -0.0714 % | -0.9872 % | +0.0167 % | 1.218 % | 134 of 29337 | -0.0800 % | -1.0276 % | 27 | 111 of 111 |
| tp | compact | 112 | -0.1004 % | -0.2180 % | +0.0011 % | 1.383 % | 61 of 49976 | -0.1010 % | -0.2253 % | 3 | 112 of 112 |
| tp | standard | 112 | -0.0092 % | +0.0559 % | +0.0021 % | 0.286 % | 268 of 49976 | -0.0101 % | +0.0518 % | 29 | 112 of 112 |
| tp | fine | 112 | +0.0014 % | +0.0096 % | +0.0045 % | 0.019 % | 1522 of 49976 | +0.0007 % | +0.0066 % | 175 | 112 of 112 |
