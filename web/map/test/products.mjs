// openPack and the optional pack header key `products` (per day "era5" or "era5t"):
// reads the mixed-month fixture written by the Python neve.pack.write, then edited
// copies of it (key removed, null, wrong length, bad values), resealing the header
// SHA-256 so the products check is what refuses them. Local files only.
//
//   node web/map/test/products.mjs        (from the repository root)
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { createHash } from "node:crypto";
import * as N from "../neve.js";

const here = dirname(fileURLToPath(import.meta.url));
const fixture = new Uint8Array(readFileSync(join(here, "../../../rust/neve-decode/tests/fixtures/products/mixed.e5c")));
const fetcher = (bytes) => ({ range: async (_path, start, end) => bytes.slice(start, end) });

let fails = 0;
const check = (ok, what) => { if (!ok) { fails++; console.log(`FAIL ${what}`); } };
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);

/** The fixture with its header's products replaced (undefined: key removed), resealed. */
function edited(products) {
  const dv = new DataView(fixture.buffer);
  const hl = dv.getUint32(6, true);
  const h = JSON.parse(new TextDecoder().decode(fixture.subarray(42, 42 + hl)));
  if (products === undefined) delete h.products; else h.products = products;
  const hb = new TextEncoder().encode(JSON.stringify(h));
  const rest = fixture.subarray(42 + hl);
  const out = new Uint8Array(42 + hb.length + rest.length);
  out.set(fixture.subarray(0, 10));
  new DataView(out.buffer).setUint32(6, hb.length, true);
  out.set(hb, 42);
  out.set(rest, 42 + hb.length);
  const ib = out.subarray(42, 42 + hb.length + h.index_bytes);
  out.set(createHash("sha256").update(ib).digest(), 10);
  return out;
}

const pk = await N.openPack(fetcher(fixture), "mixed.e5c");
check(same(pk.dates, ["2026-11-28", "2026-11-29", "2026-11-30"]), "fixture dates");
check(same(pk.products, ["era5", "era5", "era5t"]), `fixture products ${pk.products}`);
for (const [p, want] of [[undefined, ["era5", "era5", "era5"]], [null, ["era5", "era5", "era5"]],
                         [["era5t", "era5", "era5t"], ["era5t", "era5", "era5t"]]]) {
  const got = (await N.openPack(fetcher(edited(p)), "x.e5c")).products;
  check(same(got, want), `products ${JSON.stringify(p)}: ${JSON.stringify(got)}`);
}
const bad = [["era5", "era5t"], ["era5", "era5", "era5t", "era5"], [], ["era5", "era5", "final"],
             ["era5", "era5", "ERA5T"], ["era5", "era5", 1], ["era5", "era5", null], "era5t", { 0: "era5" }, true];
for (const p of bad) {
  let msg = null;
  try { await N.openPack(fetcher(edited(p)), "x.e5c"); } catch (e) { msg = e.message; }
  check(msg !== null && msg.includes("products"), `products ${JSON.stringify(p)} refused (${msg})`);
}
console.log(`products: fixture, absent, null, valid edit and ${bad.length} bad lists: ${fails ? "FAILED" : "ok"}`);
process.exit(fails ? 1 : 0);
