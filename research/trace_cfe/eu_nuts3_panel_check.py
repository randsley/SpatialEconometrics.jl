"""Is Eurostat's NUTS 3 data a usable panel for the lag-or-errors question?

Question (2026-11-30, after THEORY.md "Panel data for the lag-or-errors question: a survey"):
do Eurostat's NUTS 3 tables give a balanced EU panel on one NUTS version, with an outcome that
varies within regions over time?

Data (Eurostat dissemination API, JSON-stat, https://ec.europa.eu/eurostat/api/dissemination/
statistics/1.0/data/<code>; licence: Eurostat reuse policy, credit "Source: Eurostat"):
  nama_10r_3gdp     GDP at current market prices, unit EUR_HAB (outcome) and MIO_EUR
  nama_10r_3empers  employment, wstatus EMP, nace_r2 TOTAL (thousand persons)
  demo_r_pjanaggr3  population on 1 January, sex T, age TOTAL, unit NR
NUTS code lists and boundaries: GISCO, https://gisco-services.ec.europa.eu/distribution/v2/nuts/
  geojson/NUTS_RG_20M_<year>_4326_LEVL_3.geojson for 2016, 2021 and 2024 (EuroGeographics credit).
Responses are cached under the directory given on the command line, with the extraction date.

DEFINITIONS AND DECISION RULE (written before the first run, not to be changed after):
  D1  EU27 = the 27 member states' country codes (EL for Greece). Extra-regio codes (ending ZZZ)
      are not regions.
  D2  A table's NUTS VERSION is the GISCO version (2016, 2021, 2024) that contains the largest share
      of the table's EU27 NUTS 3 codes that have any value in 2015-2022. The version is IDENTIFIED if
      that share is at least 98 % and every code that has a value lies in that one version.
  D3  The PANEL is the EU27 NUTS 3 regions of the identified version (the outcome table's) with a
      value in every year 2015-2022 in all three of: GDP per inhabitant, employment, population.
  D4  WITHIN SHARE: the variance of log GDP per inhabitant after removing region and year means
      (two-way demeaning of the balanced panel), as a share of its total variance. The same for log
      employment, descriptive.
  RULE  The Eurostat panel is USABLE if (a) the version is identified (D2) for all three tables and
        is the same version, (b) the panel (D3) holds at least 95 % of that version's EU27 NUTS 3
        regions, and (c) the within share of log GDP per inhabitant (D4) is at least 5 %
        (the parish income series, at about 1 %, was judged too little).
  If (a) fails, the next step is a code correspondence between versions, not a lower bar.

Run: python -I eu_nuts3_panel_check.py <cache_dir>
"""
import json
import os
import statistics
import sys
import urllib.request
from datetime import date
from math import log

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

EU27 = set("AT BE BG CY CZ DE DK EE EL ES FI FR HR HU IE IT LT LU LV MT NL PL PT RO SE SI SK".split())
YEARS = [str(y) for y in range(2015, 2023)]
API = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/"
GISCO = "https://gisco-services.ec.europa.eu/distribution/v2/nuts/geojson/NUTS_RG_20M_{}_4326_LEVL_3.geojson"
TABLES = {
    "gdp_hab": ("nama_10r_3gdp", "unit=EUR_HAB"),
    "emp": ("nama_10r_3empers", "wstatus=EMP&nace_r2=TOTAL"),
    "pop": ("demo_r_pjanaggr3", "sex=T&age=TOTAL&unit=NR"),
}


def fetch(url, path):
    if not os.path.exists(path):
        with urllib.request.urlopen(url, timeout=300) as r:
            body = r.read()
        with open(path, "wb") as f:
            f.write(body)
        with open(path + ".extracted", "w") as f:
            f.write(date.today().isoformat() + " " + url + "\n")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def series(d):
    """{geo: {year: value}} from a JSON-stat dataset whose other dimensions have size 1."""
    ids, sizes = d["id"], d["size"]
    for k, s in zip(ids, sizes):
        if k not in ("geo", "time") and s != 1:
            raise RuntimeError(f"dimension {k} has {s} categories; filter it to one")
    stride, s = {}, 1
    for k, n in reversed(list(zip(ids, sizes))):
        stride[k] = s
        s *= n
    gi = d["dimension"]["geo"]["category"]["index"]
    ti = d["dimension"]["time"]["category"]["index"]
    out = {}
    for g, a in gi.items():
        row = {}
        for t, b in ti.items():
            v = d["value"].get(str(a * stride["geo"] + b * stride["time"]))
            if v is not None:
                row[t] = v
        out[g] = row
    return out


def is_nuts3(g):
    return len(g) == 5 and g[:2] in EU27 and not g.endswith("ZZZ")


def within_share(panel, data):
    """Two-way demeaned variance over total variance, of log values, for a balanced panel."""
    X = [[log(data[g][t]) for t in YEARS] for g in panel]
    n, T = len(X), len(YEARS)
    gm = [sum(r) / T for r in X]
    tm = [sum(X[i][j] for i in range(n)) / n for j in range(T)]
    m = sum(gm) / n
    R = [X[i][j] - gm[i] - tm[j] + m for i in range(n) for j in range(T)]
    allv = [v for r in X for v in r]
    return statistics.pvariance(R) / statistics.pvariance(allv)


def main(cache):
    os.makedirs(cache, exist_ok=True)
    versions = {}
    for y in (2016, 2021, 2024):
        gj = fetch(GISCO.format(y), os.path.join(cache, f"nuts3_{y}.geojson"))
        versions[y] = {f["properties"]["NUTS_ID"] for f in gj["features"] if is_nuts3(f["properties"]["NUTS_ID"])}
        print(f"GISCO NUTS {y}: {len(versions[y])} EU27 NUTS 3 regions")
    data, vers = {}, {}
    for key, (code, flt) in TABLES.items():
        d = fetch(f"{API}{code}?{flt}&format=JSON&lang=EN", os.path.join(cache, f"{code}.json"))
        s = series(d)
        data[key] = s
        live = {g for g, r in s.items() if is_nuts3(g) and any(t in r for t in YEARS)}
        nonEU = sorted({g[:2] for g in s if len(g) == 5 and g[:2] not in EU27})
        shares = {y: len(live & v) / len(live) for y, v in versions.items()}
        best = max(shares, key=shares.get)
        outside = sorted(live - versions[best])
        ident = shares[best] >= 0.98 and not outside
        vers[key] = best if ident else None
        print(f"{code} ({key}): {len(live)} EU27 NUTS 3 codes with a value in 2015-2022; non-EU27 "
              f"countries also present: {' '.join(nonEU) or 'none'}; share in NUTS 2016/2021/2024: "
              + " / ".join(f"{shares[y]:.1%}" for y in sorted(shares))
              + f"; best {best}, codes outside it: {len(outside)} {outside[:8]}; "
              + f"identified: {'yes' if ident else 'NO'}")
    print()
    va = set(vers.values())
    ok_a = None not in va and len(va) == 1
    ver = vers["gdp_hab"] or max(versions, key=lambda y: len(versions[y] & set(data["gdp_hab"])))
    regions = sorted(versions[ver])
    panel = [g for g in regions if all(g in data[k] and all(t in data[k][g] for t in YEARS) for k in TABLES)]
    share = len(panel) / len(regions)
    ok_b = share >= 0.95
    missing_by_country = {}
    for g in regions:
        if g not in panel:
            missing_by_country[g[:2]] = missing_by_country.get(g[:2], 0) + 1
    w_gdp = within_share(panel, data["gdp_hab"])
    w_emp = within_share(panel, data["emp"])
    ok_c = w_gdp >= 0.05
    print(f"(a) versions {vers}: {'PASS' if ok_a else 'FAIL'}")
    print(f"(b) panel on NUTS {ver}: {len(panel)} of {len(regions)} regions ({share:.1%}), 2015-2022, all three "
          f"tables: {'PASS' if ok_b else 'FAIL'}; regions missing by country: {dict(sorted(missing_by_country.items()))}")
    print(f"(c) within share of log GDP per inhabitant: {w_gdp:.1%}: {'PASS' if ok_c else 'FAIL'} "
          f"(log employment, descriptive: {w_emp:.1%})")
    print(f"RULE: {'USABLE' if ok_a and ok_b and ok_c else 'NOT USABLE'}")


if __name__ == "__main__":
    main(sys.argv[1])
