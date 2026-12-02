"""Regional poverty data for notebooks 21 and 22 (after Zelinsky 2014).

Zelinsky, T. (2014), "Regional poverty levels in the European Union: a spatial
econometric approach", Economy of Region 2014(2), 62-69, doi:10.17059/2014-2-6,
fits a spatial Durbin model of the at-risk-of-poverty rate on 187 EU regions
for 2007-2009. Its regional poverty rates for AT BE DE FR NL PL UK in those
years are not in Eurostat's open tables (the paper had an EU-SILC microdata
contract), so this script builds the paper's five variables from Eurostat's
current open tables for 2014-2023, and the notebooks refit the model on recent
years. The rules below were fixed on 2026-12-02 before the first run.

UNITS
  U1  NUTS 2021 level 2 regions of the 27 EU member states, at the codes
      Eurostat's tables use for 2014-2023. A code that is not a NUTS 2021
      level 2 region in GISCO's file (a legacy or aggregate code) is left out
      and listed by the build. No NUTS 1 fallback: unlike the paper, every
      country now has its poverty rate at NUTS 2.
  U1a (added 2026-12-02 after the first build, before any model run) Eurostat
      publishes some variables for NL and PT only on NUTS 2024 codes (income
      for all years; ltu and edu from 2019) and the poverty rate only on NUTS
      2021 codes. The regions whose borders changed (NUTS 2021 NL31 NL33
      PT16 PT17 PT18; NUTS 2024 NL35 NL36 PT19 PT1A-PT1D) are not converted:
      the NUTS 2021 ones are written with blanks where Eurostat has only the
      2024 code, so they drop out of every complete-case sample. NL32 NL34
      PT11 PT15 are the same territory in both versions and are kept. HR04
      (a NUTS 2016 code used for two years) is left out the same way.
  U2  Every region is written, with blanks where Eurostat has no value; which
      regions and years enter a model is a rule of the notebook, not of this
      file.

VARIABLES (all for the same year t, as in the paper)
  V1  arop: at-risk-of-poverty rate, %, ilc_li41 (unit PC). EU-SILC year t; the
      income behind it is that of year t-1 in most countries (as in the paper,
      which also used the survey year).
  V2  income: disposable income of private households (B6N, balance), PPS per
      inhabitant, EU27_2020 = PPS, nama_10r_2hhinc (unit PPS_EU27_2020_HAB).
      The paper's PPCS unit (PPS based on final consumption) is no longer
      published; this is the nearest open measure.
  V3  ltu: long-term unemployment (12 months or more), % of the active
      population aged 15-74, lfst_r_lfu2ltu (isced11 TOTAL, sex T, Y15-74,
      unit PC_ACT).
  V4  edu: % of people aged 25-64 with at most lower secondary education
      (ISCED 2011 levels 0-2), edat_lfse_04 (sex T, ED0-2, Y25-64, PC). The
      paper used ISCED-97 0-2; the series is the same category recoded.
  V5  density: persons per km2, demo_r_d3dens (PER_KM2).
  V6  Eurostat's observation flags are kept beside each value (b break, u low
      reliability, e estimated, p provisional, d definition differs). Values
      flagged confidential or without a number are blank. No value is
      imputed.

POINTS
  P1  One point per region: the centroid of its largest polygon part in
      longitude-latitude (what R's sp::coordinates() returns, the package the
      paper's R code would have used), from GISCO NUTS_RG_01M_2021_4326 level
      2. Notebook 21's 6 nearest neighbours are found from these points.

REFUSALS
  The script exits with the cause if a download changes its SHA-256 from the
  one in cache/poverty/MANIFEST.tsv, if a table returns no observations, if a
  code appears twice for one variable and year, or if a written region has no
  point.

    python -X utf8 -I notebooks/data/build/build_poverty.py

Outputs, in notebooks/data: poverty_regions.csv (long: one row per region and
year), poverty_points.csv, and poverty_PROVENANCE.md (written by hand, with
the counts this script prints).
"""
import collections
import csv
import datetime as dt
import hashlib
import os
import subprocess

import geopandas as gpd

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache", "poverty")
OUT = os.path.normpath(os.path.join(HERE, ".."))
MANIFEST = os.path.join(CACHE, "MANIFEST.tsv")
EU27 = set("AT BE BG CY CZ DE DK EE EL ES FI FR HR HU IE IT LT LU LV MT NL PL PT RO SE SI SK".split())
YEARS = range(2014, 2024)
ESTAT = "https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data/"
GISCO = "https://gisco-services.ec.europa.eu/distribution/v2/nuts/geojson/NUTS_RG_01M_2021_4326_LEVL_2.geojson"

# variable -> (table, key in DSD order, dimension order checked against the CSV header)
TABLES = dict(
    arop=("ilc_li41", "A.PC.", ["freq", "unit", "geo"]),
    income=("nama_10r_2hhinc", "A.PPS_EU27_2020_HAB.BAL.B6N.", ["freq", "unit", "direct", "na_item", "geo"]),
    ltu=("lfst_r_lfu2ltu", "A.TOTAL.T.Y15-74.PC_ACT.", ["freq", "isced11", "sex", "age", "unit", "geo"]),
    edu=("edat_lfse_04", "A.T.ED0-2.Y25-64.PC.", ["freq", "sex", "isced11", "age", "unit", "geo"]),
    density=("demo_r_d3dens", "A.PER_KM2.", ["freq", "unit", "geo"]),
)


def die(msg):
    raise SystemExit("build_poverty: " + msg)


def manifest():
    m = {}
    if os.path.exists(MANIFEST):
        with open(MANIFEST, encoding="utf-8") as f:
            for line in f:
                name, url, size, sha, day = line.rstrip("\n").split("\t")
                m[name] = dict(url=url, size=int(size), sha=sha, day=day)
    return m


def fetch(name, url):
    """Download once into the cache; afterwards check the bytes against the manifest."""
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, name)
    if not os.path.exists(path):
        tmp = path + ".part"
        r = subprocess.run(["curl", "-sSL", "--fail", "--max-time", "1200", "-o", tmp, url],
                           capture_output=True, text=True)
        if r.returncode:
            die(f"download of {name} failed: {r.stderr.strip()}")
        os.replace(tmp, path)
    sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
    m = manifest()
    if name in m:
        if m[name]["sha"] != sha:
            die(f"{name} changed since {m[name]['day']} (SHA-256 {m[name]['sha'][:12]} -> {sha[:12]})")
    else:
        with open(MANIFEST, "a", encoding="utf-8", newline="\n") as f:
            f.write(f"{name}\t{url}\t{os.path.getsize(path)}\t{sha}\t{dt.date.today().isoformat()}\n")
    return path


def eurostat(var):
    code, key, dims = TABLES[var]
    url = f"{ESTAT}{code}/{key}?format=SDMX-CSV&startPeriod={YEARS[0]}&endPeriod={YEARS[-1]}"
    path = fetch(f"estat_{code}_{hashlib.sha1(url.encode()).hexdigest()[:8]}.csv", url)
    with open(path, encoding="utf-8") as f:
        rd = csv.DictReader(f)
        head = rd.fieldnames or []
        if head[2:2 + len(dims)] != dims:
            die(f"{code}: header {head} does not follow the key order {dims}")
        out, n = {}, 0
        for r in rd:
            if not r["OBS_VALUE"]:
                continue
            n += 1
            k = (r["geo"], int(r["TIME_PERIOD"]))
            if k in out:
                die(f"{code}: {k} appears twice")
            out[k] = (float(r["OBS_VALUE"]), r["OBS_FLAG"])
    if not n:
        die(f"Eurostat {code} returned no observations for key {key}")
    return code, url, out


def points():
    path = fetch("NUTS_RG_01M_2021_4326_LEVL_2.geojson", GISCO)
    g = gpd.read_file(path)
    pts = {}
    for c, geom in zip(g["NUTS_ID"], g["geometry"]):
        parts = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
        big = max(parts, key=lambda p: p.area)
        pts[c] = (big.centroid.x, big.centroid.y)
    return pts


def main():
    pts = points()
    data = {v: eurostat(v) for v in TABLES}
    regions = sorted(c for c in pts if c[:2] in EU27)
    left = collections.Counter()
    for v, (code, _, d) in data.items():
        for g, _y in d:
            if len(g) == 4 and g[:2] in EU27 and g not in pts:
                left[(v, g)] += 1
    for (v, g), n in sorted(left.items()):
        print(f"left out (not NUTS 2021 level 2): {v} {g} ({n} years)")

    vars_ = list(TABLES)
    with open(os.path.join(OUT, "poverty_regions.csv"), "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["nuts_id", "country", "year"] + [c for v in vars_ for c in (v, v + "_flag")])
        for g in regions:
            for y in YEARS:
                row = [g, g[:2], y]
                for v in vars_:
                    val = data[v][2].get((g, y))
                    row += [repr(val[0]) if val else "", val[1].strip() if val else ""]
                w.writerow(row)
    with open(os.path.join(OUT, "poverty_points.csv"), "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["nuts_id", "country", "lon", "lat"])
        for g in regions:
            w.writerow([g, g[:2], f"{pts[g][0]:.6f}", f"{pts[g][1]:.6f}"])

    print(f"regions written: {len(regions)}; years {YEARS[0]}-{YEARS[-1]}")
    for v, (code, url, d) in data.items():
        flags = collections.Counter(fl.strip() for (g, y), (_, fl) in d.items() if g in pts and g[:2] in EU27 and fl.strip())
        print(f"{v:8s} {code:16s} values on written regions: "
              f"{sum(1 for (g, y) in d if g in pts and g[:2] in EU27 and y in YEARS)}; flags {dict(flags)}")
    for y in YEARS:
        full = [g for g in regions if all((g, y) in data[v][2] for v in vars_)]
        by = collections.Counter(g[:2] for g in full)
        print(f"{y}: complete {len(full):3d}  " + " ".join(f"{c}{n}" for c, n in sorted(by.items())))


if __name__ == "__main__":
    main()
