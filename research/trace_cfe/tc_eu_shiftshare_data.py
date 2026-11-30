"""Data for tc_eu_shiftshare.jl, and its STEP 0 (the data check). Rules: tc_eu_shiftshare.jl's header
(committed a53ef12 before this code was written).

Reads Eurostat nama_10r_3empers (wstatus EMP; TOTAL and the 10 sectors A, B-E, F, G-I, J, K, L, M_N,
O-Q, R-U; thousand persons), nama_10r_3gdp (EUR_HAB), and GISCO NUTS_RG_20M_2024_4326_LEVL_3.
Writes to <out_dir>:
  eu_nuts3_shiftshare.csv      one row per region and year 2010-2019: nuts_id, country, year,
                               emp_total, emp_<sector> x 10, gdp_hab
  eu_nuts3_shiftshare_queen.gal  queen contiguity (shared vertex) on the GISCO polygons; a region with
                               no contiguous neighbour is linked to its nearest region by centroid
                               distance (both directions, so W stays symmetric before row-standardising)
  eu_nuts3_shiftshare_centroids.csv  nuts_id, lon, lat (area-weighted, in degrees)
  PROVENANCE.md                sources, codes, period, extraction date, licence credits, changes
Only regions that pass STEP 0's completeness test are written. Nothing about the outcome is computed
or printed here beyond STEP 0's completeness and sum checks.

With --four (tc_eu_shiftshare_PLAN4.md, 02d9109): the sectors are A, B-E, F and S = TOTAL - A - (B-E) - F,
and STEP 0 is: (a) A, B-E, F and TOTAL in every year 2010-2019 for >= 95 % of the regions; (b) S > 0 in
every year for >= 99 % of those regions.

Run: python -I tc_eu_shiftshare_data.py <cache_dir> <out_dir> [--four]
"""
import json
import math
import os
import sys
import urllib.request
from datetime import date

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

EU27 = set("AT BE BG CY CZ DE DK EE EL ES FI FR HR HU IE IT LT LU LV MT NL PL PT RO SE SI SK".split())
SECTORS = ["A", "B-E", "F", "G-I", "J", "K", "L", "M_N", "O-Q", "R-U"]
YEARS = [str(y) for y in range(2010, 2020)]
API = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/"
GISCO = "https://gisco-services.ec.europa.eu/distribution/v2/nuts/geojson/NUTS_RG_20M_2024_4326_LEVL_3.geojson"


def fetch(url, path):
    if not os.path.exists(path):
        with urllib.request.urlopen(url, timeout=300) as r:
            body = r.read()
        with open(path, "wb") as f:
            f.write(body)
        with open(path + ".extracted", "w") as f:
            f.write(date.today().isoformat() + " " + url + "\n")
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    with open(path + ".extracted") as f:
        return d, f.read().split()[0]


def cube(d):
    """{(category of each non-fixed dimension...): value}, keyed by a dict of dimension -> code."""
    ids, sizes = d["id"], d["size"]
    stride, s = {}, 1
    for k, n in reversed(list(zip(ids, sizes))):
        stride[k] = s
        s *= n
    idx = {k: d["dimension"][k]["category"]["index"] for k in ids}
    inv = {k: {v: c for c, v in idx[k].items()} for k in ids}
    out = {}
    for pos, val in d["value"].items():
        p, key = int(pos), {}
        for k in ids:
            key[k] = inv[k][(p // stride[k]) % len(idx[k])]
        out[(key.get("nace_r2", ""), key["geo"], key["time"])] = val
    return out


def is_nuts3(g):
    return len(g) == 5 and g[:2] in EU27 and not g.endswith("ZZZ")


def rings_of(geom):
    if geom["type"] == "Polygon":
        return [geom["coordinates"]]
    if geom["type"] == "MultiPolygon":
        return geom["coordinates"]
    raise RuntimeError(f"unexpected geometry {geom['type']}")


def centroid(geom):
    """Area-weighted centroid of the outer rings, in a local equirectangular frame."""
    A = cx = cy = 0.0
    for poly in rings_of(geom):
        ring = poly[0]
        lat0 = math.radians(sum(p[1] for p in ring) / len(ring))
        k = math.cos(lat0)
        for (x1, y1), (x2, y2) in zip(ring, ring[1:]):
            a = (x1 * k) * y2 - (x2 * k) * y1
            A += a
            cx += (x1 + x2) * a
            cy += (y1 + y2) * a
    if A == 0:
        raise RuntimeError("zero-area geometry")
    return cx / (3 * A), cy / (3 * A)


def km(a, b):
    (lo1, la1), (lo2, la2) = a, b
    p1, p2 = math.radians(la1), math.radians(la2)
    h = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lo2 - lo1) / 2) ** 2
    return 2 * 6371.0088 * math.asin(math.sqrt(h))


def main(cache, out, four=False):
    os.makedirs(cache, exist_ok=True)
    os.makedirs(out, exist_ok=True)
    nace = "".join(f"&nace_r2={s}" for s in ["TOTAL"] + SECTORS)
    emp_d, emp_date = fetch(f"{API}nama_10r_3empers?wstatus=EMP{nace}&format=JSON&lang=EN",
                            os.path.join(cache, "nama_10r_3empers_sectors.json"))
    gdp_d, gdp_date = fetch(f"{API}nama_10r_3gdp?unit=EUR_HAB&format=JSON&lang=EN",
                            os.path.join(cache, "nama_10r_3gdp.json"))
    geo_d, geo_date = fetch(GISCO, os.path.join(cache, "nuts3_2024.geojson"))
    emp, gdp = cube(emp_d), cube(gdp_d)
    feats = {f["properties"]["NUTS_ID"]: f for f in geo_d["features"] if is_nuts3(f["properties"]["NUTS_ID"])}
    regions = sorted(feats)

    if four:
        return main_four(emp, gdp, feats, regions, emp_date, gdp_date, geo_date, out)
    # STEP 0 (a): the 10 sectors and TOTAL in every year 2010-2019, in >= 95 % of the regions.
    complete = [g for g in regions if all((s, g, t) in emp for s in ["TOTAL"] + SECTORS for t in YEARS)]
    share_a = len(complete) / len(regions)
    gaps = {}
    for g in regions:
        if g not in complete:
            gaps[g[:2]] = gaps.get(g[:2], 0) + 1
    # STEP 0 (b): the sectors sum to TOTAL within 1 % in >= 95 % of region-years (of the complete regions).
    ok_sum = tot = 0
    for g in complete:
        for t in YEARS:
            tot += 1
            ssum = sum(emp[(s, g, t)] for s in SECTORS)
            ok_sum += abs(ssum - emp[("TOTAL", g, t)]) <= 0.01 * emp[("TOTAL", g, t)]
    share_b = ok_sum / tot if tot else 0.0
    pa, pb = share_a >= 0.95, share_b >= 0.95
    print(f"STEP 0 (a) complete sectors and TOTAL 2010-2019: {len(complete)} of {len(regions)} NUTS 2024 EU27 "
          f"regions ({share_a:.1%}): {'PASS' if pa else 'FAIL'}; incomplete by country: {dict(sorted(gaps.items()))}")
    print(f"STEP 0 (b) sectors sum to TOTAL within 1 %: {ok_sum} of {tot} region-years ({share_b:.1%}): "
          f"{'PASS' if pb else 'FAIL'}")
    if not (pa and pb):
        print("STEP 0: FAIL. Stop (header: do not change sectors).")
        sys.exit(1)

    write_out(complete, regions, feats, emp, gdp, SECTORS, emp_date, gdp_date, geo_date, out, "10 sectors")
    print(f"written: {len(complete)} regions x {len(YEARS)} years to {out}")


def write_out(complete, regions, feats, emp, gdp, sectors, emp_date, gdp_date, geo_date, out, label):
    def val(s, g, t):
        if s == "S":
            return emp[("TOTAL", g, t)] - emp[("A", g, t)] - emp[("B-E", g, t)] - emp[("F", g, t)]
        return emp[(s, g, t)]
    # Contiguity on the complete regions: a shared vertex (coordinates as published).
    verts = {}
    for g in complete:
        for poly in rings_of(feats[g]["geometry"]):
            for ring in poly:
                for x, y in ring:
                    verts.setdefault((x, y), set()).add(g)
    nb = {g: set() for g in complete}
    for gs in verts.values():
        for a in gs:
            nb[a] |= gs - {a}
    cen = {g: centroid(feats[g]["geometry"]) for g in complete}
    isolated = [g for g in complete if not nb[g]]
    for g in isolated:
        near = min((h for h in complete if h != g), key=lambda h: km(cen[g], cen[h]))
        nb[g].add(near)
        nb[near].add(g)
    links = []
    for g in isolated:
        near = min((h for h in complete if h != g), key=lambda h: km(cen[g], cen[h]))
        links.append((g, near))
    print(f"contiguity: {sum(len(v) for v in nb.values()) // 2} links; {len(isolated)} regions with no shared "
          f"vertex, linked to the nearest region: {' '.join(isolated)}")
    with open(os.path.join(out, "eu_nuts3_shiftshare_nearest_links.csv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("nuts_id,nearest\n")
        for a, b in links:
            f.write(f"{a},{b}\n")

    with open(os.path.join(out, "eu_nuts3_shiftshare.csv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("nuts_id,country,year,emp_total," + ",".join("emp_" + s.replace("-", "_") for s in sectors)
                + ",gdp_hab\n")
        for g in complete:
            for t in YEARS:
                gv = gdp.get(("", g, t))
                f.write(f"{g},{g[:2]},{t},{emp[('TOTAL', g, t)]},"
                        + ",".join(f"{val(s, g, t):.10g}" for s in sectors)
                        + f",{'' if gv is None else gv}\n")
    with open(os.path.join(out, "eu_nuts3_shiftshare_queen.gal"), "w", encoding="utf-8", newline="\n") as f:
        f.write(f"0 {len(complete)} eu_nuts3_shiftshare nuts_id\n")
        for g in complete:
            f.write(f"{g} {len(nb[g])}\n{' '.join(sorted(nb[g]))}\n")
    with open(os.path.join(out, "eu_nuts3_shiftshare_centroids.csv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("nuts_id,lon,lat\n")
        for g in complete:
            f.write(f"{g},{cen[g][0]:.6f},{cen[g][1]:.6f}\n")
    with open(os.path.join(out, "PROVENANCE.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(f"""# EU NUTS 3 shift-share panel: provenance

Built by `research/trace_cfe/tc_eu_shiftshare_data.py` for `tc_eu_shiftshare.jl`.

- **Employment:** Eurostat `nama_10r_3empers`, wstatus EMP, thousand persons, nace_r2 TOTAL and
  {', '.join(sectors)}; extracted {emp_date}.
- **GDP per inhabitant:** Eurostat `nama_10r_3gdp`, unit EUR_HAB (current prices); extracted {gdp_date}.
  Blank where Eurostat has no value.
- **Geometry:** GISCO NUTS 2024, `NUTS_RG_20M_2024_4326_LEVL_3.geojson`, extracted {geo_date}; used for
  contiguity and centroids only, not redistributed.
- **Period:** 2010-2019. **Regions:** the {len(complete)} EU27 NUTS 3 regions of NUTS 2024 with TOTAL and
  the sectors ({label}) in every year (of {len(regions)}).
- **Changes:** none to the published values{"; emp_S is derived as TOTAL - A - (B-E) - F" if "S" in sectors else ""}. Queen contiguity = a shared vertex in the published coordinates;
  the {len(isolated)} regions with none are linked to their nearest region by centroid distance, in
  both directions.
- **Licence credits:** "Source: Eurostat" (Eurostat reuse policy, CC BY 4.0).
  Administrative boundaries: © EuroGeographics (GISCO terms).
""")


def main_four(emp, gdp, feats, regions, emp_date, gdp_date, geo_date, out):
    base = ["TOTAL", "A", "B-E", "F"]
    complete = [g for g in regions if all((s, g, t) in emp for s in base for t in YEARS)]
    share_a = len(complete) / len(regions)
    gaps = {}
    for g in regions:
        if g not in complete:
            gaps[g[:2]] = gaps.get(g[:2], 0) + 1
    rem = lambda g, t: emp[("TOTAL", g, t)] - emp[("A", g, t)] - emp[("B-E", g, t)] - emp[("F", g, t)]
    pos = [g for g in complete if all(rem(g, t) > 0 for t in YEARS)]
    share_b = len(pos) / len(complete) if complete else 0.0
    pa, pb = share_a >= 0.95, share_b >= 0.99
    print(f"STEP 0 (PLAN4) (a) A, B-E, F and TOTAL 2010-2019: {len(complete)} of {len(regions)} NUTS 2024 EU27 "
          f"regions ({share_a:.1%}): {'PASS' if pa else 'FAIL'}; incomplete by country: {dict(sorted(gaps.items()))}")
    print(f"STEP 0 (PLAN4) (b) remainder S > 0 in every year: {len(pos)} of {len(complete)} ({share_b:.1%}): "
          f"{'PASS' if pb else 'FAIL'}; not: {sorted(set(complete) - set(pos))}")
    if not (pa and pb):
        print("STEP 0: FAIL. Stop (PLAN4: do not change the sectors again).")
        sys.exit(1)
    write_out(pos, regions, feats, emp, gdp, ["A", "B-E", "F", "S"], emp_date, gdp_date, geo_date, out,
              "A, B-E, F and the remainder S = TOTAL - A - (B-E) - F")
    print(f"written: {len(pos)} regions x {len(YEARS)} years to {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], four="--four" in sys.argv[3:])
