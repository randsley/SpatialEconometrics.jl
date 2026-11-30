"""Do Dutch districts (wijken) keep their boundaries from year to year?

Question (2026-11-30): can the CBS annual "Kerncijfers wijken en buurten" tables form a balanced
district panel for separating a spatial lag from spatially correlated errors
(see THEORY.md, "The second placebo" onwards)?

Data: CBS StatLine, one table per year (ODataCatalog, 2026-11-30):
  2017 83765NED, 2018 84286NED, 2019 84583NED, 2020 84799NED, 2021 85039NED,
  2022 85318NED, 2023 85618NED, 2024 85984NED.
  https://opendata.cbs.nl/ODataApi/odata/<id>/TypedDataSet, $filter=startswith(WijkenEnBuurten,'WK').
  Licence CC BY 4.0, credit "Centraal Bureau voor de Statistiek (CBS)". Responses are cached as
  JSON under the cache directory given on the command line, with the extraction date.

Columns are found by key prefix in each table's DataProperties (the numeric suffix changes by year):
  AantalInwoners, OppervlakteLand, GemiddeldInkomenPerInwoner, GemiddeldeWOZWaardeVanWoningen,
  plus the name (Gemeentenaam, WijkenEnBuurten title is not used).

DEFINITIONS AND DECISION RULE (written before the first run, not to be changed after):
  D1  A land district is a WK row with OppervlakteLand > 0.
  D2  A district is STABLE between two consecutive years if its code is in both years and its land
      area differs by at most max(1 ha, 1 %). The land area is a proxy for the geometry, not the
      geometry itself.
  D3  A district is stable over a WINDOW of years if D2 holds for every consecutive pair.
  D4  RECODED: a district of year t whose code is absent in t+1, matched to exactly one new code in
      t+1 with the same district name (case and spaces normalised) and land area within D2's
      tolerance. Reported separately; NOT counted in the rule below.
  RULE  The Dutch panel is USABLE for a window if (a) at least 80 % of the window's first-year land
        districts are stable over the window (D3) and (b) mean income per inhabitant is filled for at
        least 90 % of those stable districts in every year of the window.
        Windows checked: 2019-2023 (the main one), 2017-2023, 2020-2024.
  If the rule fails, the next step is matching on PDOK geometry, not a lower bar.

Run: python -I nl_panel_boundaries.py <cache_dir>
"""
import json
import os
import re
import sys
import urllib.parse
import urllib.request
from datetime import date

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

TABLES = {2017: "83765NED", 2018: "84286NED", 2019: "84583NED", 2020: "84799NED",
          2021: "85039NED", 2022: "85318NED", 2023: "85618NED", 2024: "85984NED"}
WANT = {"pop": "AantalInwoners", "land": "OppervlakteLand", "income": "GemiddeldInkomenPerInwoner",
        "wox": "GemiddeldeWOZWaardeVanWoningen", "name": "Gemeentenaam", "name_wk": "WijkenEnBuurten"}
WINDOWS = [(2019, 2023), (2017, 2023), (2020, 2024)]
BASE = "https://opendata.cbs.nl/ODataApi/odata/"


def get(url, path):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)["value"]
    with urllib.request.urlopen(url, timeout=120) as r:
        d = json.load(r)
    d["extracted"] = date.today().isoformat()
    with open(path, "w", encoding="utf-8") as f:
        json.dump(d, f)
    return d["value"]


def load(year, table, cache):
    props = get(BASE + table + "/DataProperties?$format=json", os.path.join(cache, f"{table}_props.json"))
    keys = {p["Key"] for p in props if p.get("Key")}
    cols = {}
    for k, prefix in WANT.items():
        hits = sorted(x for x in keys if x == prefix or re.fullmatch(prefix + r"_\d+", x))
        if hits:
            cols[k] = hits[0]
    missing = {"land", "income", "name_wk"} - set(cols)
    if missing:
        raise RuntimeError(f"{table} ({year}): no column for {sorted(missing)}; keys like "
                           f"{sorted(k for k in keys if 'Oppervlakte' in k or 'Inkomen' in k)}")
    # names: the district's own name is the WijkenEnBuurten dimension's title
    dim = get(BASE + table + "/WijkenEnBuurten?$format=json", os.path.join(cache, f"{table}_wk.json"))
    title = {d["Key"].strip(): d["Title"] for d in dim}
    q = urllib.parse.urlencode({"$format": "json", "$filter": "startswith(WijkenEnBuurten,'WK')",
                                "$select": ",".join(cols.values())})
    rows = get(BASE + table + "/TypedDataSet?" + q, os.path.join(cache, f"{table}_data.json"))
    out = {}
    for r in rows:
        code = r[cols["name_wk"]].strip()
        out[code] = {"land": r[cols["land"]], "income": r.get(cols["income"]),
                     "pop": r.get(cols.get("pop", ""), None),
                     "name": " ".join(title.get(code, "").lower().split())}
    return out, cols


def close(a, b):
    return a is not None and b is not None and abs(a - b) <= max(1.0, 0.01 * max(a, b))


def main(cache):
    os.makedirs(cache, exist_ok=True)
    data = {}
    for y, t in TABLES.items():
        data[y], cols = load(y, t, cache)
        land = [c for c, v in data[y].items() if (v["land"] or 0) > 0]
        filled = sum(data[y][c]["income"] is not None for c in land)
        print(f"{y} {t}: {len(data[y])} WK rows, {len(land)} land districts, "
              f"income filled {filled}/{len(land)} ({filled / len(land):.1%}); cols {cols}")
    print()
    years = sorted(TABLES)
    for a, b in zip(years, years[1:]):
        A = {c: v for c, v in data[a].items() if (v["land"] or 0) > 0}
        B = data[b]
        same = [c for c in A if c in B and close(A[c]["land"], B[c]["land"])]
        moved = [c for c in A if c in B and not close(A[c]["land"], B[c]["land"])]
        gone = [c for c in A if c not in B]
        newcodes = [c for c in B if c not in data[a] and (B[c]["land"] or 0) > 0]
        recoded = 0
        for c in gone:
            m = [n for n in newcodes if B[n]["name"] == A[c]["name"] and close(A[c]["land"], B[n]["land"])]
            recoded += len(m) == 1
        print(f"{a}->{b}: of {len(A)} land districts: stable {len(same)} ({len(same) / len(A):.1%}), "
              f"same code but area changed {len(moved)}, code gone {len(gone)} "
              f"(of which RECODED, D4: {recoded}); new codes in {b}: {len(newcodes)}")
    print()
    for a, b in WINDOWS:
        first = [c for c, v in data[a].items() if (v["land"] or 0) > 0]
        stable = [c for c in first if all(c in data[y] and close(data[y - 1][c]["land"], data[y][c]["land"])
                                          for y in range(a + 1, b + 1))]
        share = len(stable) / len(first)
        fills = {y: sum(data[y][c]["income"] is not None for c in stable) / max(1, len(stable))
                 for y in range(a, b + 1)}
        ok_a, ok_b = share >= 0.80, min(fills.values()) >= 0.90
        print(f"window {a}-{b}: stable {len(stable)}/{len(first)} ({share:.1%}) -> (a) "
              f"{'PASS' if ok_a else 'FAIL'}; income filled by year "
              + ", ".join(f"{y} {f:.1%}" for y, f in fills.items())
              + f" -> (b) {'PASS' if ok_b else 'FAIL'}; RULE {'USABLE' if ok_a and ok_b else 'NOT USABLE'}")


if __name__ == "__main__":
    main(sys.argv[1])
