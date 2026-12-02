"""Open rebuild of the Szysz & Toroj (2023) COVID-19 dataset, for notebook 20.

Notebook 19 reproduces the paper from the authors' own files. This script
rebuilds every variable of the paper's Table 1 from primary open sources, on
NUTS 2024 units, so that notebook 20 can refit the models on data anyone may
redistribute. The rules below were fixed on 2026-12-02 before the first run of
this script; changing one after a run is a new rule set, recorded as such.

UNITS
  U1  NUTS 2024 level 2 regions of the paper's 19 countries (AT BE CZ DE DK EE
      EL ES FI FR HU IT LV NL PL PT RO SE SK); Germany at NUTS 1, as the paper;
      Mazowieckie as the NUTS 1 region PL9, because its 2020 case counts exist
      only for the whole voivodeship (powiat data start on 2020-11-23).
  U2  The authors' exclusions carried over: ES53 ES64 ES70 FI20 FRY1-5 PT20
      PT30. Ceuta (ES63) stays, as in the paper.

CASES AND DAY
  C1  cases = cumulative confirmed cases on 2020-12-31 per 10,000 inhabitants
      (population on 2020-01-01, Eurostat demo_r_pjangroup). Where a source
      has no figure for 2020-12-31, the last figure on or before it is used and
      its date is recorded.
  C2  day = day of the year 2020 (1 January = 1) on which cumulative cases per
      10,000 first exceed 1.
  C3  If a region's series starts above the threshold, day = the series' first
      date and day_censored = 1. No back-casting.
  C4  Cases the source does not place in a region (unknown, imported, abroad)
      are left out; the share left out is recorded per country. No scaling.
  C5  Slovakia: PCR-confirmed cases only (antigen positives are not counted).
  C6  France: city-laboratory positives 2020-03-10 to 2020-05-12, then SI-DEP
      positives from 2020-05-13 (the two series Sante publique France
      published for those periods).
  C7  Poland: voivodeship cumulative counts to 2020-11-23 (covid19-eu-zh,
      scraped from gov.pl), plus the official daily counts from 2020-11-24.
  C8  Portugal: municipal cumulative counts to 2020-10-26 (the last date DGS
      published them); the increase from 2020-10-27 to 2020-12-31 comes from
      DGS's daily health-region (ARS) totals and is split among the NUTS 2024
      regions inside each ARS by their share of that ARS's municipal count on
      2020-10-26.
  C9  The source of each country is fixed in CASE_SOURCES below.

OTHER VARIABLES (Table 1 of the paper; current Eurostat vintage)
  V1  deaths_increase: 100 * (deaths 2020 W01-W53 / mean of deaths 2016-2019
      W01-W52 - 1), demo_r_mwk2_ts.
  V1a (amended 2026-12-02, before any model run) Eurostat publishes weekly
      deaths for NL and PT only on NUTS 2021. NL35/NL36 use the NUTS 2021
      NUTS 3 regions of Utrecht/Zuid-Holland (the 2024 units differ by the
      municipality of Vijfheerenlanden); PT19, PT1C, PT1D are summed exactly
      from NUTS 2021 NUTS 3 regions; PT1A and PT1B both take the ratio of
      PT170, of which they are the two halves. See DEATHS_2021.
  V2  density 2019 (demo_r_d3dens); GDP 2019, PPS per inhabitant, EU27_2020 =
      100 (nama_10r_2gdp, unit PPS_HAB_EU27_2020); population_aged_60 = % aged 60+ on 2020-01-01
      (demo_r_pjangroup); NACE_B_E = % of employed (15-74) in NACE B-E, 2020
      (lfst_r_lfe2en2); doctors = medical doctors (OC221) per 100,000, latest
      year in 2014-2019 (hlth_rs_prsrg).
  V2a (amended 2026-12-02, before any model run) Eurostat publishes no 2019
      density and no doctors for the NUTS 2024 units NL35 NL36 PT19 PT1A-PT1D.
      Density = mean population 2019-2020 (demo_r_pjanaggr3, NUTS 2024 NUTS 3)
      over the total area of the LAU 2024 file; doctors = population-weighted
      mean of the NUTS 2021 NUTS 2 regions their NUTS 3 parts belonged to
      (PT1A and PT1B both take PT17's value).
  V2b (amended 2026-12-02, before any model run) Eurostat publishes doctors for
      Mazowieckie only under its NUTS 2013 code PL12, the same territory as
      PL9 (latest year 2016, the value the authors used for PL91 and PL92).
  V3  If a NUTS 1 unit (PL9, or a German Land) has no value of its own, it is
      computed from its NUTS 2 parts: population-weighted mean for rates and
      shares; for density, total population over total area.
  V4  Country: health_expenditure 2019, PPS per inhabitant, all providers
      (hlth_sha11_hp); diabetes, chronic lower respiratory disease, high blood
      pressure = % of people aged 65+, EHIS 2019 (hlth_ehis_cd1e); survey items
      from the European Parliament's Kantar surveys (wave 3 T3 "Net : 1-2" and
      "Net : 1-3"; wave 2 T16, health authorities and government); r1b from
      Schillaci (2020), OSF s75ca; mean_stringency = mean OxCGRT
      StringencyIndex_Average from (national day - 28 days) to 2020-12-31,
      national day from the JRC national series under C2 (amended 2026-12-02,
      before any model run: JRC has no Czech series, so Czechia's national
      series is MZCR's nakazeni-vyleceni-umrti-testy.csv).
  V5  pollution: population-weighted PM2.5, 2017, EEA (see POLLUTION below);
      not built until that source is reachable.

REFUSALS
  The script exits with the cause if a unit has no value for a variable, if a
  source name does not map to a unit, if a download changes its SHA-256 from
  the one in cache/covid/MANIFEST.tsv, or if the unit list is not as expected.

    python -X utf8 -I notebooks/data/build/build_covid_open.py

Inputs are downloaded to notebooks/data/build/cache/covid (gitignored) and
recorded in MANIFEST.tsv there (URL, bytes, SHA-256, date). Outputs, in
notebooks/data: covid_open_regions.csv, covid_open_countries.csv,
covid_open_queen.gal, covid_open_cases_sources.csv.
"""
import collections
import csv
import datetime as dt
import hashlib
import io
import json
import os
import statistics
import subprocess
import sys
import unicodedata
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache", "covid")
GEO = os.path.join(HERE, "cache")
OUT = os.path.normpath(os.path.join(HERE, ".."))
COUNTRIES = "AT BE CZ DE DK EE EL ES FI FR HU IT LV NL PL PT RO SE SK".split()
EXCLUDE = {"ES53", "ES64", "ES70", "FI20", "FRY1", "FRY2", "FRY3", "FRY4", "FRY5", "PT20", "PT30"}
D0 = dt.date(2020, 1, 1)
END = dt.date(2020, 12, 31)
ISO3 = dict(AT="AUT", BE="BEL", CZ="CZE", DE="DEU", DK="DNK", EE="EST", EL="GRC", ES="ESP", FI="FIN",
            FR="FRA", HU="HUN", IT="ITA", LV="LVA", NL="NLD", PL="POL", PT="PRT", RO="ROU", SE="SWE", SK="SVK")

ESTAT = "https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data/"
URL = dict(
    jrc="https://raw.githubusercontent.com/ec-jrc/COVID-19/master/data-by-region/jrc-covid-19-all-days-by-regions.csv",
    jrc_nat="https://raw.githubusercontent.com/ec-jrc/COVID-19/master/data-by-country/jrc-covid-19-all-days-by-country.csv",
    be="https://epistat.sciensano.be/Data/COVID19BE_CASES_AGESEX.csv",
    cz="https://onemocneni-aktualne.mzcr.cz/api/v2/covid-19/kraj-okres-nakazeni-vyleceni-umrti.csv",
    cz_nat="https://onemocneni-aktualne.mzcr.cz/api/v2/covid-19/nakazeni-vyleceni-umrti-testy.csv",
    dk="https://raw.githubusercontent.com/ktbaek/COVID-19-Danmark/master/data/SSIdata_210105/Municipality_cases_time_series.csv",
    el="https://raw.githubusercontent.com/iMEdD-Lab/open-data/master/COVID-19/greece_cases_v2.csv",
    fr_labo="https://static.data.gouv.fr/resources/donnees-relatives-aux-tests-de-depistage-de-covid-19-realises-en-laboratoire-de-ville/20200529-190031/donnees-tests-covid19-labo-quotidien-2020-05-29-19h00.csv",
    fr_sidep="https://static.data.gouv.fr/resources/donnees-de-laboratoires-pour-le-depistage-a-compter-du-18-05-2022-si-dep/20230630-142611/sp-dep-jour-2023-06-30-16h26.csv",
    hu="https://raw.githubusercontent.com/mollac/CoVid-19/master/korona_megyei.csv",
    nl="https://data.rivm.nl/covid-19/COVID-19_aantallen_gemeente_per_dag_tm_03102021.csv",
    pl_cum="https://raw.githubusercontent.com/covid19-eu-zh/covid19-eu-data/master/dataset/covid-19-pl.csv",
    pl_daily="https://raw.githubusercontent.com/piotrek124-1/zakazenia-Covid19/main/plotData/wojewodztwa_kompletne.csv",
    pt_muni="https://raw.githubusercontent.com/dssg-pt/covid19pt-data/master/data_concelhos.csv",
    pt_muni_new="https://raw.githubusercontent.com/dssg-pt/covid19pt-data/master/data_concelhos_new.csv",
    pt_ars="https://raw.githubusercontent.com/dssg-pt/covid19pt-data/master/data.csv",
    ro="https://d35p9e4fm9h3wo.cloudfront.net/latestData.json",
    sk="https://raw.githubusercontent.com/Institut-Zdravotnych-Analyz/covid19-data/main/DailyStats/OpenData_Slovakia_Covid_DailyStats_Regions.csv",
    lau="https://ec.europa.eu/eurostat/documents/345175/501971/EU-27-LAU-2024-NUTS-2024.xlsx",
    oxcgrt="https://raw.githubusercontent.com/OxCGRT/covid-policy-dataset/main/data/OxCGRT_compact_national_v1.csv",
    ep2="https://www.europarl.europa.eu/at-your-service/files/be-heard/eurobarometer/2020/public_opinion_in_the_eu_in_time_of_coronavirus_crisis_2/covid19-survey2-excel.zip",
    ep3="https://www.europarl.europa.eu/at-your-service/files/be-heard/eurobarometer/2020/public_opinion_in_the_eu_in_time_of_coronavirus_crisis_3/covid19-survey3-excel.zip",
    r1b="https://osf.io/download/r4nqe/",
)
# The OSF file's SHA-256 as OSF itself publishes it (api.osf.io/v2/nodes/s75ca/files).
PINNED = {"r1b": "90fa869ee579f4d04ab5c266930d0746f156c31b23d6477dea86b0d64d8ed051"}
CASE_SOURCES = dict(
    AT="JRC (AGES)", BE="Sciensano", CZ="MZCR", DE="JRC (RKI)", DK="SSI (via ktbaek/COVID-19-Danmark)",
    EE="JRC, national", EL="iMEdD-Lab (EODY)", ES="JRC (ISCIII/Ministerio de Sanidad)", FI="THL",
    FR="Sante publique France (city labs, SI-DEP)", HU="mollac/CoVid-19 (koronavirus.gov.hu)",
    IT="JRC (Protezione Civile)", LV="JRC, national", NL="RIVM",
    PL="covid19-eu-zh (gov.pl) to 2020-11-23; piotrek124-1 (gov.pl) after", PT="DGS (via dssg-pt)",
    RO="datelazi.ro (Government of Romania)", SE="JRC (Folkhalsomyndigheten)", SK="IZA (PCR)")


# Rule V1a: NUTS 2021 regions (NUTS 3 codes, from demo_r_mweek3) whose weekly
# deaths stand in for NUTS 2024 units that Eurostat does not publish weekly.
DEATHS_2021 = {
    "NL35": ["NL310"],                                   # Utrecht; 2024 adds Vijfheerenlanden
    "NL36": ["NL332", "NL333", "NL337", "NL33A", "NL33B", "NL33C"],   # Zuid-Holland less it
    "PT19": ["PT16D", "PT16E", "PT16F", "PT16G", "PT16H", "PT16J"],   # Centro, exactly
    "PT1C": ["PT181", "PT184", "PT186", "PT187"],        # Alentejo, exactly
    "PT1D": ["PT16B", "PT16I", "PT185"],                 # Oeste e Vale do Tejo, exactly
    "PT1A": ["PT170"],                                   # Grande Lisboa + Setubal together
    "PT1B": ["PT170"],
}


def die(msg):
    raise SystemExit("build_covid_open: " + msg)


# ---------------------------------------------------------------- downloads
MANIFEST = os.path.join(CACHE, "MANIFEST.tsv")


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
    m = manifest()
    if not os.path.exists(path):
        # curl, not urllib: europarl.europa.eu refuses urllib's requests (HTTP 403)
        tmp = path + ".part"
        r = subprocess.run(["curl", "-sSL", "--fail", "--max-time", "1200", "-o", tmp, url],
                           capture_output=True, text=True)
        if r.returncode:
            die(f"download of {name} failed: {r.stderr.strip()}")
        os.replace(tmp, path)
    sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
    key = name.split(".")[0]
    if key in PINNED and PINNED[key] != sha:
        die(f"{name}: SHA-256 {sha} is not the published {PINNED[key]}")
    if name in m:
        if m[name]["sha"] != sha:
            die(f"{name} changed since {m[name]['day']} (SHA-256 {m[name]['sha'][:12]} -> {sha[:12]})")
    else:
        with open(MANIFEST, "a", encoding="utf-8", newline="\n") as f:
            f.write(f"{name}\t{url}\t{os.path.getsize(path)}\t{sha}\t{dt.date.today().isoformat()}\n")
    return path


def eurostat(code, key, start, end):
    url = f"{ESTAT}{code}/{key}?format=SDMX-CSV&startPeriod={start}&endPeriod={end}"
    path = fetch(f"estat_{code}_{hashlib.sha1(url.encode()).hexdigest()[:8]}.csv", url)
    with open(path, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("OBS_VALUE")]
    if not rows:
        die(f"Eurostat {code} returned no observations for key {key}")
    return rows


# ---------------------------------------------------------------- units
def unit_of(code):
    if code[:2] == "DE":
        return code[:3]
    if code[:3] == "PL9":
        return "PL9"
    return code[:4]


def norm(s):
    for a, b in (("ø", "o"), ("Ø", "O"), ("æ", "ae"), ("Æ", "AE"), ("ł", "l"), ("Ł", "L"), ("ß", "ss")):
        s = s.replace(a, b)
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return "".join(ch for ch in s if ch.isalnum())


def load_units():
    import geopandas as gpd
    g2 = gpd.read_file(os.path.join(GEO, "NUTS_RG_01M_2024_3035_LEVL_2.geojson"))
    g1 = gpd.read_file(os.path.join(GEO, "NUTS_RG_01M_2024_3035_LEVL_1.geojson"))
    g3 = gpd.read_file(os.path.join(GEO, "NUTS_RG_01M_2024_3035_LEVL_3.geojson"))
    g2 = g2[g2["CNTR_CODE"].isin(COUNTRIES) & ~g2["NUTS_ID"].isin(EXCLUDE)]
    keep2 = g2[(g2["CNTR_CODE"] != "DE") & ~g2["NUTS_ID"].str.startswith("PL9")]
    keep1 = g1[(g1["CNTR_CODE"] == "DE") | (g1["NUTS_ID"] == "PL9")]
    units = gpd.GeoDataFrame(
        list(keep2[["NUTS_ID", "CNTR_CODE", "geometry"]].itertuples(index=False))
        + list(keep1[["NUTS_ID", "CNTR_CODE", "geometry"]].itertuples(index=False)),
        columns=["NUTS_ID", "CNTR_CODE", "geometry"], crs=g2.crs).set_index("NUTS_ID").sort_index()
    if units.index.duplicated().any():
        die("duplicate unit codes")
    n3 = g3[g3["CNTR_CODE"].isin(COUNTRIES)][["NUTS_ID", "NUTS_NAME", "NAME_LATN"]]
    return units, n3


# ---------------------------------------------------------------- case series
# A series is {code: {date: cumulative}}; codes are NUTS 2/3 codes or units.
def cumulate(daily):
    out = {}
    for code, d in daily.items():
        c, s = {}, 0.0
        for day in sorted(d):
            s += d[day]
            c[day] = s
        out[code] = c
    return out


def to_units(series, unknown_ok=()):
    """Sum NUTS 2/3 cumulative series into units, carrying each part forward."""
    parts = collections.defaultdict(list)
    for code, s in series.items():
        if code in unknown_ok:
            continue
        parts[unit_of(code)].append(s)
    out = {}
    for u, ss in parts.items():
        days = sorted(set().union(*ss))
        start = max(min(s) for s in ss)          # every part observed
        res, last = {}, [0.0] * len(ss)
        for day in days:
            for i, s in enumerate(ss):
                if day in s:
                    last[i] = s[day]
            if day >= start:
                res[day] = sum(last)
        out[u] = res
    return out


def date(s, fmt="%Y-%m-%d"):
    return dt.datetime.strptime(s, fmt).date()


def jrc_rows():
    with open(fetch("jrc_all_days.csv", URL["jrc"]), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["iso3"] in ISO3.values() and r["CumulativePositive"] and r["Date"] <= "2020-12-31":
                yield r


def cases_jrc():
    """Regional series for AT DE ES IT SE; national series for all 19."""
    inv = {v: k for k, v in ISO3.items()}
    reg, nat = collections.defaultdict(dict), collections.defaultdict(dict)
    for r in jrc_rows():
        c, day, v = inv[r["iso3"]], date(r["Date"]), float(r["CumulativePositive"])
        # "NOT SPECIFIED" rows (NUTS "") are cases without a region (rule C4)
        if c in ("AT", "DE", "ES", "IT", "SE") and r["NUTS"]:
            reg[r["NUTS"]][day] = v
    with open(fetch("jrc_by_country.csv", URL["jrc_nat"]), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["iso3"] in inv and r["CumulativePositive"] and r["Date"] <= "2020-12-31":
                nat[inv[r["iso3"]]][date(r["Date"])] = float(r["CumulativePositive"])
    with open(fetch("cz_national.csv", URL["cz_nat"]), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["datum"] <= "2020-12-31":
                nat["CZ"][date(r["datum"])] = float(r["kumulativni_pocet_nakazenych"])
    return dict(reg), dict(nat)


def cases_be():
    daily = collections.defaultdict(lambda: collections.defaultdict(float))
    prov = dict(Antwerpen="BE21", Limburg="BE22", OostVlaanderen="BE23", VlaamsBrabant="BE24",
                WestVlaanderen="BE25", BrabantWallon="BE31", Hainaut="BE32", Liège="BE33",
                Luxembourg="BE34", Namur="BE35", Brussels="BE10")
    left = 0.0
    with open(fetch("be_cases_agesex.csv", URL["be"]), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if not r["DATE"] or r["DATE"] > "2020-12-31":
                if not r["DATE"]:
                    left += float(r["CASES"])
                continue
            if r["PROVINCE"] == "NA":
                left += float(r["CASES"])
                continue
            if r["PROVINCE"] not in prov:
                die(f"BE province {r['PROVINCE']!r} has no NUTS code")
            daily[prov[r["PROVINCE"]]][date(r["DATE"])] += float(r["CASES"])
    return cumulate(daily), left


def cases_cz():
    s = collections.defaultdict(lambda: collections.defaultdict(float))
    with open(fetch("cz_kraj_okres.csv", URL["cz"]), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["datum"] <= "2020-12-31" and r["kraj_nuts_kod"]:
                s[r["kraj_nuts_kod"]][date(r["datum"])] += float(r["kumulativni_pocet_nakazenych"])
    return {k: dict(v) for k, v in s.items()}, 0.0


def lau_sheet(sheet):
    import openpyxl
    wb = openpyxl.load_workbook(fetch("lau2024.xlsx", URL["lau"]), read_only=True)
    rows = wb[sheet].iter_rows(values_only=True)
    h = next(rows)
    return [dict(zip(h, r)) for r in rows if r[0]]


def cases_dk():
    lau = {norm(r["LAU NAME NATIONAL"]): r["NUTS3"] for r in lau_sheet("DK")}
    alias = {"copenhagen": "kobenhavn"}
    daily = collections.defaultdict(dict)
    with open(fetch("dk_municipality_cases.csv", URL["dk"]), encoding="utf-8") as f:
        rd = csv.reader(f, delimiter=";")
        h = next(rd)
        codes = []
        for name in h[1:]:
            if name == "NA":                  # no municipality (rule C4)
                codes.append(None)
                continue
            k = alias.get(norm(name), norm(name))
            if k not in lau:
                die(f"DK municipality {name!r} not in the LAU 2024 list")
            codes.append(lau[k])
        left = 0.0
        for r in rd:
            day = date(r[0])
            if day > END:
                continue
            for code, v in zip(codes, r[1:]):
                if code is None:
                    left += float(v or 0)
                else:
                    daily[code][day] = daily[code].get(day, 0.0) + float(v or 0)
    return cumulate(daily), left


EL_REGION = {"Περιφέρεια Αττικής": "EL30", "Περιφέρεια Βορείου Αιγαίου": "EL41",
             "Περιφέρεια Νοτίου Αιγαίου": "EL42", "Περιφέρεια Κρήτης": "EL43",
             "Περιφέρεια Ανατολικής Μακεδονίας Θράκης": "EL51", "Περιφέρεια Κεντρικής Μακεδονίας": "EL52",
             "Περιφέρεια Δυτικής Μακεδονίας": "EL53", "Περιφέρεια Ηπείρου": "EL54",
             "Περιφέρεια Θεσσαλίας": "EL61", "Περιφέρεια Ιονίων Νήσων": "EL62",
             "Περιφέρεια Δυτικής Ελλάδας": "EL63", "Περιφέρεια Στερεάς Ελλάδας και Εύβοιας": "EL64",
             "Περιφέρεια Πελοποννήσου": "EL65",
             "Άγιον Όρος": "EL52"}       # Mount Athos lies in NUTS 3 EL527 Chalkidiki


def cases_el():
    with open(fetch("el_cases_v2.csv", URL["el"]), encoding="utf-8") as f:
        rows = list(csv.reader(f))
    h = rows[0]
    cols = [(i, date(c, "%m/%d/%y")) for i, c in enumerate(h) if c.count("/") == 2]
    cols = [(i, d) for i, d in cols if d <= END]
    s, left = collections.defaultdict(lambda: collections.defaultdict(float)), 0.0
    for r in rows[1:]:
        code = EL_REGION.get(r[1])
        if code is None:
            if r[1] != "Ελλάδα":
                die(f"EL region {r[1]!r} has no NUTS code")
            left += float(r[cols[-1][0]] or 0)
            continue
        for i, d in cols:
            s[code][d] += float(r[i] or 0)
    return {k: dict(v) for k, v in s.items()}, left


FI_HCD = {"Helsinki and Uusimaa": "FI1B", "Southwest Finland": "FI1C", "Kanta-Häme": "FI1C",
          "Päijät-Häme": "FI1C", "Kymenlaakso": "FI1C", "South Karelia": "FI1C",
          "Satakunta": "FI19", "Pirkanmaa": "FI19", "Central Finland": "FI19",
          "South Ostrobothnia": "FI19", "Vaasa": "FI19",
          "South Savo": "FI1D", "Itä-Savo": "FI1D", "North Karelia": "FI1D", "North Savo": "FI1D",
          "Central Ostrobothnia": "FI1D", "North Ostrobothnia": "FI1D", "Kainuu": "FI1D",
          "Länsi-Pohja": "FI1D", "Lappi": "FI1D", "Åland": "FI20"}


def cases_fi():
    dims = fetch("fi_dimensions.json",
                 "https://sampo.thl.fi/pivot/prod/en/epirapo/covid19case/fact_epirapo_covid19case.dimensions.json")
    t = open(dims, encoding="utf-8").read()
    d = json.loads(t[t.index("["):t.rindex("]") + 1])
    dim = [x for x in d if x["id"].startswith("dateweek")][0]
    sids = [dd["sid"] for w in dim["children"][0]["children"] for dd in w.get("children", [])
            if dd["label"].startswith("2020")]
    url = ("https://sampo.thl.fi/pivot/prod/en/epirapo/covid19case/fact_epirapo_covid19case.csv"
           "?row=hcdmunicipality2020-445222L&column=dateweek20200101-" + ".".join(map(str, sids)))
    daily = collections.defaultdict(lambda: collections.defaultdict(float))
    with open(fetch("fi_daily_hcd.csv", url), encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter=";"):
            if r["Area"] == "All areas":
                continue
            name = r["Area"].replace(" Hospital District", "")
            if name not in FI_HCD:
                die(f"FI hospital district {r['Area']!r} has no NUTS code")
            daily[FI_HCD[name]][date(r["Time"])] += float(r["val"] or 0)
    return cumulate(daily), 0.0


def cases_fr():
    dep3 = collections.defaultdict(collections.Counter)
    for r in lau_sheet("FR"):
        code = str(r["LAU CODE"]).strip()
        dep3[code[:3] if code[:2] == "97" else code[:2]][r["NUTS3"]] += 1
    dep = {k: v.most_common(1)[0][0] for k, v in dep3.items()}
    daily = collections.defaultdict(lambda: collections.defaultdict(float))
    left = 0.0

    def add(d, day, v):
        nonlocal left
        if d not in dep:
            left += v
        else:
            daily[dep[d]][day] += v
    with open(fetch("fr_labo_quotidien.csv", URL["fr_labo"]), encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter=";"):
            if r["clage_covid"] == "0" and r["jour"] < "2020-05-13":
                add(r["dep"], date(r["jour"]), float(r["nb_pos"] or 0))
    with open(fetch("fr_sidep_dep_jour.csv", URL["fr_sidep"]), encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter=";"):
            if r["cl_age90"] == "0" and "2020-05-13" <= r["jour"] <= "2020-12-31":
                add(r["dep"], date(r["jour"]), float(r["P"].replace(",", ".") or 0))
    return cumulate(daily), left


def cases_hu(n3):
    names = {norm(r.NUTS_NAME): r.NUTS_ID for r in n3.itertuples() if r.NUTS_ID[:2] == "HU"}
    with open(fetch("hu_megyei.csv", URL["hu"]), encoding="utf-8") as f:
        rd = csv.reader(f)
        h = next(rd)
        codes = []
        for name in h[1:]:
            if norm(name) not in names:
                die(f"HU county {name!r} not among the NUTS 3 names")
            codes.append(names[norm(name)])
        s = collections.defaultdict(dict)
        for r in rd:
            day = date(r[0], "%Y.%m.%d")
            if day > END:
                continue
            for code, v in zip(codes, r[1:]):
                if v:
                    s[code][day] = float(v)
    return dict(s), 0.0


NL_PROV = {"Groningen": "NL11", "Fryslân": "NL12", "Drenthe": "NL13", "Overijssel": "NL21",
           "Gelderland": "NL22", "Flevoland": "NL23", "Noord-Holland": "NL32", "Zeeland": "NL34",
           "Utrecht": "NL35", "Zuid-Holland": "NL36", "Noord-Brabant": "NL41", "Limburg": "NL42"}


def cases_nl():
    daily = collections.defaultdict(lambda: collections.defaultdict(float))
    left = 0.0
    with open(fetch("nl_gemeente_per_dag_tm_03102021.csv", URL["nl"]), encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter=";"):
            if r["Date_of_publication"] > "2020-12-31":
                continue
            v = float(r["Total_reported"] or 0)
            if not r["Province"]:
                left += v
                continue
            if r["Province"] not in NL_PROV:
                die(f"NL province {r['Province']!r} has no NUTS code")
            daily[NL_PROV[r["Province"]]][date(r["Date_of_publication"])] += v
    return cumulate(daily), left


PL_VOI = {"dolnośląskie": "PL51", "kujawsko-pomorskie": "PL61", "lubelskie": "PL81", "lubuskie": "PL43",
          "łódzkie": "PL71", "małopolskie": "PL21", "mazowieckie": "PL9", "opolskie": "PL52",
          "podkarpackie": "PL82", "podlaskie": "PL84", "pomorskie": "PL63", "śląskie": "PL22",
          "świętokrzyskie": "PL72", "warmińsko-mazurskie": "PL62", "wielkopolskie": "PL41",
          "zachodniopomorskie": "PL42"}
SPLICE_PL = dt.date(2020, 11, 23)


def unmojibake(s):
    try:
        return s.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return s


def cases_pl():
    s = collections.defaultdict(dict)
    with open(fetch("pl_covid19_eu_zh.csv", URL["pl_cum"]), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            name = unmojibake(r["nuts_2"])
            if name in ("", "Cały kraj") or name.startswith("http") or not r["cases"]:
                continue
            if name not in PL_VOI:
                die(f"PL voivodeship {name!r} has no NUTS code")
            day = date(r["datetime"][:10])
            if day <= SPLICE_PL:
                s[PL_VOI[name]][day] = float(r["cases"])
    if any(SPLICE_PL not in v for v in s.values()):
        die("covid19-eu-zh has no 2020-11-23 value for every voivodeship")
    with open(fetch("pl_wojewodztwa_kompletne.csv", URL["pl_daily"]), encoding="utf-8") as f:
        new = collections.defaultdict(dict)
        for r in csv.DictReader(f):
            if r["wojewodztwo"] == "Cały kraj":
                continue
            # gov.pl's record "stan_rekordu_na" D holds the count published on
            # D + 1, the date covid19-eu-zh files it under (checked at the splice).
            day = date(r["stan_rekordu_na"]) + dt.timedelta(days=1)
            if SPLICE_PL < day <= END:
                new[PL_VOI[r["wojewodztwo"]]][day] = float(r["liczba_przypadkow"])
    for u, d in new.items():
        c = s[u][SPLICE_PL]
        for day in sorted(d):
            c += d[day]
            s[u][day] = c
    return dict(s), 0.0


def cases_pt(n3):
    import openpyxl  # noqa: F401  (lau_sheet)
    dico3 = collections.defaultdict(collections.Counter)
    for r in lau_sheet("PT"):
        dico3[str(r["LAU CODE"]).zfill(6)[:4]][r["NUTS3"]] += 1
    dico = {k: v.most_common(1)[0][0] for k, v in dico3.items()}
    with open(fetch("pt_concelhos_new.csv", URL["pt_muni_new"]), encoding="utf-8") as f:
        meta = {}
        for r in csv.DictReader(f):
            meta[norm(r["concelho"])] = (str(r["dicofre"]).zfill(4), r["ars"])
    with open(fetch("pt_concelhos.csv", URL["pt_muni"]), encoding="utf-8") as f:
        rd = csv.reader(f)
        h = next(rd)
        cols = []
        for name in h[1:]:
            if norm(name) not in meta:
                die(f"PT municipality {name!r} not in data_concelhos_new")
            d4, ars = meta[norm(name)]
            if d4 not in dico:
                die(f"PT municipality {name!r} (DICO {d4}) not in the LAU 2024 list")
            cols.append((dico[d4], ars))
        s = collections.defaultdict(dict)
        for r in rd:
            day = date(r[0], "%d-%m-%Y")
            tot = collections.defaultdict(float)
            for (code, _), v in zip(cols, r[1:]):
                tot[code] += float(v or 0)
            for code, v in tot.items():
                s[code][day] = v
    cut = max(next(iter(s.values())))
    # municipal shares within each ARS at the cut date, by unit
    share = collections.defaultdict(lambda: collections.defaultdict(float))
    with open(fetch("pt_concelhos.csv", URL["pt_muni"]), encoding="utf-8") as f:
        rd = csv.reader(f)
        next(rd)
        last = None
        for r in rd:
            if date(r[0], "%d-%m-%Y") == cut:
                last = r
    for (code, ars), v in zip(cols, last[1:]):
        share[ars][unit_of(code)] += float(v or 0)
    ars_col = {"Norte": "confirmados_arsnorte", "Centro": "confirmados_arscentro",
               "Lisboa e Vale do Tejo": "confirmados_arslvt", "Alentejo": "confirmados_arsalentejo",
               "Algarve": "confirmados_arsalgarve", "Açores": "confirmados_acores", "Madeira": "confirmados_madeira"}
    ars_val = {}
    with open(fetch("pt_data.csv", URL["pt_ars"]), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            day = date(r["data"], "%d-%m-%Y")
            if day in (cut, END):
                ars_val[day] = r
    if set(ars_val) != {cut, END}:
        die("PT ARS series lacks the cut date or 2020-12-31")
    units = to_units(s)
    inc = collections.defaultdict(float)
    for ars, by in share.items():
        if ars not in ars_col:
            die(f"PT ARS {ars!r} unknown")
        tot = sum(by.values())
        d = float(ars_val[END][ars_col[ars]]) - float(ars_val[cut][ars_col[ars]])
        for u, v in by.items():
            inc[u] += d * v / tot
    for u in units:
        units[u][END] = units[u][cut] + inc[u]
    left = float(ars_val[END]["confirmados"]) - sum(units[u][END] for u in units)
    return units, left, cut


RO_PLATE = {"AB": "Alba", "AR": "Arad", "AG": "Argeș", "BC": "Bacău", "BH": "Bihor", "BN": "Bistrița-Năsăud",
            "BT": "Botoșani", "BR": "Brăila", "BV": "Brașov", "BZ": "Buzău", "CL": "Călărași",
            "CS": "Caraș-Severin", "CJ": "Cluj", "CT": "Constanța", "CV": "Covasna", "DB": "Dâmbovița",
            "DJ": "Dolj", "GL": "Galați", "GR": "Giurgiu", "GJ": "Gorj", "HR": "Harghita", "HD": "Hunedoara",
            "IL": "Ialomița", "IS": "Iași", "IF": "Ilfov", "MM": "Maramureș", "MH": "Mehedinți",
            "MS": "Mureș", "NT": "Neamț", "OT": "Olt", "PH": "Prahova", "SJ": "Sălaj", "SM": "Satu Mare",
            "SB": "Sibiu", "SV": "Suceava", "TR": "Teleorman", "TM": "Timiș", "TL": "Tulcea", "VS": "Vaslui",
            "VL": "Vâlcea", "VN": "Vrancea", "B": "Bucureşti"}


def cases_ro(n3):
    names = {norm(r.NUTS_NAME): r.NUTS_ID for r in n3.itertuples() if r.NUTS_ID[:2] == "RO"}
    plate = {}
    for p, name in RO_PLATE.items():
        if norm(name) not in names:
            die(f"RO county {name!r} not among the NUTS 3 names")
        plate[p] = names[norm(name)]
    d = json.load(open(fetch("ro_latestData.json", URL["ro"]), encoding="utf-8"))["historicalData"]
    s, left = collections.defaultdict(dict), 0.0
    for k, v in d.items():
        day = date(k)
        c = v.get("countyInfectionsNumbers")
        if day > END or not isinstance(c, dict):
            continue
        for p, x in c.items():
            if p == "-":
                if day == END:
                    left = float(x or 0)
                continue
            if p not in plate:
                die(f"RO county code {p!r} unknown")
            s[plate[p]][day] = float(x or 0)
    return dict(s), left


SK_KRAJ = {"Bratislavský kraj": "SK010", "Trnavský kraj": "SK021", "Trenčiansky kraj": "SK022",
           "Nitriansky kraj": "SK023", "Žilinský kraj": "SK031", "Banskobystrický kraj": "SK032",
           "Prešovský kraj": "SK041", "Košický kraj": "SK042"}


def cases_sk():
    daily = collections.defaultdict(lambda: collections.defaultdict(float))
    with open(fetch("sk_dailystats_regions.csv", URL["sk"]), encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter=";"):
            day = date(r["Datum"])
            if day > END:
                continue
            if r["Region"] not in SK_KRAJ:
                die(f"SK region {r['Region']!r} has no NUTS code")
            daily[SK_KRAJ[r["Region"]]][day] += float(r["PCR_Pos"] if r["PCR_Pos"] not in ("", "NA") else 0)
    return cumulate(daily), 0.0


def crossing(series, pop):
    """(day of year, censored, first date) for the first value above 1 per 10,000."""
    days = sorted(series)
    first = days[0]
    for day in days:
        if series[day] / pop * 1e4 > 1:
            return (day - D0).days + 1, int(day == first and series[day] / pop * 1e4 > 1), first
    return None, 0, first


def year_end(series):
    days = [d for d in series if d <= END]
    last = max(days)
    return series[last], last


# ---------------------------------------------------------------- main
def main():
    units, n3 = load_units()
    codes = list(units.index)
    print(f"{len(codes)} units")

    # population 2020 and the 60+ share
    ages60 = ["Y60-64", "Y65-69", "Y70-74", "Y75-79", "Y80-84", "Y_GE85"]
    pop = collections.defaultdict(dict)
    for r in eurostat("demo_r_pjangroup", "A.NR.T.TOTAL+" + "+".join(ages60) + ".", 2020, 2020):
        pop[r["geo"]][r["age"]] = float(r["OBS_VALUE"])

    def P(g):
        return pop[g]["TOTAL"] if g in pop and "TOTAL" in pop[g] else None

    for u in codes:
        if P(u) is None:
            die(f"no 2020 population for {u}")

    # cases
    reg, nat = cases_jrc()
    series, left, notes = {}, {}, {}
    jr = to_units(reg)
    for c in ("AT", "DE", "ES", "IT", "SE"):
        for u, s in jr.items():
            if u[:2] == c:
                series[u] = s
        left[c] = None
    for c, u in (("EE", "EE00"), ("LV", "LV00")):
        series[u] = nat[c]
        left[c] = 0.0
    for c, fn in (("BE", cases_be), ("CZ", cases_cz), ("DK", cases_dk), ("EL", cases_el),
                  ("FI", cases_fi), ("FR", cases_fr), ("NL", cases_nl), ("PL", cases_pl), ("SK", cases_sk)):
        s, left[c] = fn()
        series.update(to_units(s))
    for c, fn in (("HU", cases_hu), ("RO", cases_ro)):
        s, left[c] = fn(n3)
        series.update(to_units(s))
    s, left["PT"], cut = cases_pt(n3)
    series.update(s)
    notes["PT"] = f"municipal to {cut}, ARS increment after"

    missing = [u for u in codes if u not in series]
    if missing:
        die(f"no case series for {missing}")
    extra = sorted(set(series) - set(codes) - EXCLUDE)
    print("series not used:", extra)

    reg_out = {}
    src_rows = []
    for u in codes:
        s = series[u]
        v, last = year_end(s)
        day, cens, first = crossing(s, P(u))
        if day is None:
            die(f"{u} never exceeds 1 case per 10,000 in 2020")
        reg_out[u] = dict(cases=v / P(u) * 1e4, day=day, day_censored=cens)
        src_rows.append([u, u[:2], CASE_SOURCES[u[:2]], first.isoformat(), last.isoformat(), int(round(v))])

    # national day for the stringency window (JRC national series)
    natpop = {c: P(c) for c in COUNTRIES}
    nday = {}
    for c in COUNTRIES:
        d, cens, _ = crossing(nat[c], natpop[c])
        if cens:
            die(f"JRC national series for {c} starts above the threshold")
        nday[c] = d

    # located share per country
    print("cases left out (C4):")
    for c in COUNTRIES:
        tot_reg = sum(year_end(series[u])[0] for u in codes if u[:2] == c)
        natv = year_end(nat[c])[0]
        print(f"  {c}: regions {tot_reg:10.0f}  national (JRC) {natv:10.0f}  ratio {tot_reg / natv:6.3f}"
              f"  unplaced in source {left[c]}")

    # ------------------------------------------------ regional Eurostat variables
    def by_geo(rows, **flt):
        out = collections.defaultdict(dict)
        for r in rows:
            if all(r[k] == v for k, v in flt.items()):
                out[r["geo"]][r["TIME_PERIOD"]] = float(r["OBS_VALUE"])
        return out

    def parts(u):
        """NUTS 2 parts of a NUTS 1 unit (rule V3)."""
        return [g for g in pop if len(g) == len(u) + 1 and g.startswith(u) and g not in EXCLUDE]

    def value(name, table, u, combine, years):
        """Value for unit u; a NUTS 1 unit without its own figure uses rule V3."""
        def own(g):
            t = table.get(g, {})
            ys = [y for y in years if y in t]
            return (t[ys[-1]], ys[-1]) if ys else (None, None)
        v, y = own(u)
        if v is not None:
            return v, y, "own"
        if len(u) == 3:
            got = [(own(g), P(g)) for g in parts(u)]
            if got and all(x[0] is not None for x, _ in got):
                w = sum(p for _, p in got)
                if combine == "density":
                    v = w / sum(p / x[0] for x, p in got)
                else:
                    v = sum(x[0] * p for x, p in got) / w
                return v, max(x[1] for x, _ in got), "parts"
        die(f"no {name} for {u}")

    regv = {u: dict(reg_out[u]) for u in codes}
    made = collections.defaultdict(collections.Counter)
    # V1 deaths_increase
    wk = collections.defaultdict(dict)
    for r in eurostat("demo_r_mwk2_ts", "W.T.NR.", "2016-W01", "2020-W53"):
        y, w = r["TIME_PERIOD"].split("-W")
        wk[r["geo"]][(int(y), int(w))] = float(r["OBS_VALUE"])
    need = [(2020, w) for w in range(1, 54)] + [(y, w) for y in range(2016, 2020) for w in range(1, 53)]

    def deaths(g):
        d = wk.get(g, {})
        if not all(k in d for k in need):
            return None
        base = statistics.mean(sum(d[(y, w)] for w in range(1, 53)) for y in range(2016, 2020))
        return 100 * (sum(d[(2020, w)] for w in range(1, 54)) / base - 1)
    # V1a: weekly deaths for NL and PT exist only on NUTS 2021 (demo_r_mweek3 for NUTS 3)
    w3 = eurostat("demo_r_mweek3", "W.NR.T.TOTAL." + "+".join(sorted({g for v in DEATHS_2021.values() for g in v})),
                  "2016-W01", "2020-W53")
    for r in w3:
        y, w = r["TIME_PERIOD"].split("-W")
        wk["2021:" + r["geo"]][(int(y), int(w))] = float(r["OBS_VALUE"])
    for u, gs in DEATHS_2021.items():
        if u in codes and deaths(u) is None:
            for k in need:
                wk[u][k] = sum(wk["2021:" + g].get(k, float("nan")) for g in gs)
            made["deaths_increase"]["NUTS 2021"] += 1
    for u in codes:
        v = deaths(u)
        if v is None and len(u) == 3:
            ps = parts(u)
            if ps and all(deaths(g) is not None for g in ps):
                for k in need:                     # V3: sum the parts' weekly deaths
                    wk[u][k] = sum(wk[g][k] for g in ps)
                v = deaths(u)
                made["deaths_increase"]["parts"] += 1
        if v is None:
            die(f"no complete weekly deaths for {u}")
        regv[u]["deaths_increase"] = v
    # V2
    dens = by_geo(eurostat("demo_r_d3dens", "A.PER_KM2.", 2019, 2019))
    gdp = by_geo(eurostat("nama_10r_2gdp", "A.PPS_HAB_EU27_2020.", 2019, 2019))
    lfs = eurostat("lfst_r_lfe2en2", "A.B-E+TOTAL.Y15-74.T.THS_PER.", 2020, 2020)
    be_, tot_ = by_geo(lfs, nace_r2="B-E"), by_geo(lfs, nace_r2="TOTAL")
    nace = {g: {"2020": 100 * be_[g]["2020"] / tot_[g]["2020"]}
            for g in be_ if "2020" in be_[g] and "2020" in tot_.get(g, {})}
    docs = by_geo(eurostat("hlth_rs_prsrg", "A.P_HTHAB.OC221.", 2014, 2019))
    p60 = {g: {"2020": 100 * sum(a[x] for x in ages60) / a["TOTAL"]} for g, a in pop.items()
           if a.get("TOTAL") and all(x in a for x in ages60)}

    # V2a: NUTS 2024 units that Eurostat publishes no density or doctors for
    p3 = by_geo(eurostat("demo_r_pjanaggr3", "A.NR.T.TOTAL.", 2019, 2020))
    area3 = collections.Counter()
    for sheet in ("NL", "PT"):
        for r in lau_sheet(sheet):
            if r["TOTAL AREA (m2)"]:
                area3[r["NUTS3"]] += float(r["TOTAL AREA (m2)"]) / 1e6

    def dens_lau(u):
        n3s = [g for g in area3 if unit_of(g) == u]
        if not n3s or not all(g in p3 and {"2019", "2020"} <= set(p3[g]) for g in n3s):
            die(f"V2a: no NUTS 3 population or LAU area for {u}")
        popm = sum((p3[g]["2019"] + p3[g]["2020"]) / 2 for g in n3s)
        return popm / sum(area3[g] for g in n3s)
    chk = [dens_lau(u) / dens[u]["2019"] - 1 for u in codes if u[:2] in ("NL", "PT") and "2019" in dens.get(u, {})]
    print("V2a density check on published units: max |rel. diff|", f"{max(map(abs, chk)):.4f}" if chk else "none")
    for u in DEATHS_2021:
        if u in codes and "2019" not in dens.get(u, {}):
            dens[u] = {"2019": dens_lau(u)}
            made["density"]["V2a"] += 1
        if u in codes and not any(str(y) in docs.get(u, {}) for y in range(2014, 2020)):
            w = collections.Counter()
            for g in DEATHS_2021[u]:
                w[g[:4]] += p3[g]["2020"]
            got = {}
            for g2 in w:
                ys = [str(y) for y in range(2014, 2020) if str(y) in docs.get(g2, {})]
                if not ys:
                    die(f"V2a: no doctors for NUTS 2021 region {g2}")
                got[g2] = (docs[g2][ys[-1]], ys[-1])
            docs[u] = {max(y for _, y in got.values()):
                       sum(v * w[g2] for g2, (v, _) in got.items()) / sum(w.values())}
            made["doctors"]["V2a"] += 1
    # V2b: Mazowieckie's doctors are published only under its NUTS 2013 code PL12
    if "PL9" in codes and not any(str(y) in docs.get("PL9", {}) for y in range(2014, 2020)):
        if not docs.get("PL12"):
            die("V2b: no doctors under PL9 or PL12")
        docs["PL9"] = docs["PL12"]
        made["doctors"]["V2b"] += 1
    doc_year = {}
    for u in codes:
        for name, tab, comb, yrs in (("density", dens, "density", ["2019"]), ("GDP", gdp, "mean", ["2019"]),
                                     ("NACE_B_E", nace, "mean", ["2020"]),
                                     ("population_aged_60", p60, "mean", ["2020"]),
                                     ("doctors", docs, "mean", [str(y) for y in range(2014, 2020)])):
            v, y, how = value(name, tab, u, comb, yrs)
            regv[u][name] = v
            made[name][how] += 1
            if name == "doctors":
                doc_year[u] = int(y)
    print("values from NUTS 2 parts (V3):", {k: v["parts"] for k, v in made.items() if v.get("parts")})

    # ------------------------------------------------ country variables
    cv = {c: {} for c in COUNTRIES}
    he = by_geo(eurostat("hlth_sha11_hp", "A.PPS_HAB.TOTAL.", 2019, 2019))
    eh = eurostat("hlth_ehis_cd1e", "A.PC.DIAB+CHR_LW_RES+HBLPR.TOTAL.T.Y_GE65.", 2019, 2019)
    for c in COUNTRIES:
        if "2019" not in he.get(c, {}):
            die(f"no 2019 health expenditure for {c}")
        cv[c]["health_expenditure"] = he[c]["2019"]
    for pb, name in (("DIAB", "diabetes"), ("CHR_LW_RES", "chronic_lower_respiratory_disease"),
                     ("HBLPR", "high_blood_pressure")):
        t = by_geo(eh, hlth_pb=pb)
        for c in COUNTRIES:
            if "2019" not in t.get(c, {}):
                die(f"no EHIS 2019 {pb} for {c}")
            cv[c][name] = t[c]["2019"]
    import openpyxl
    cname = dict(AT=("Austria",), BE=("Belgium",), CZ=("Czechia", "Czech Republic"), DE=("Germany",),
                 DK=("Denmark",), EE=("Estonia",), EL=("Greece",), ES=("Spain",), FI=("Finland",),
                 FR=("France",), HU=("Hungary",), IT=("Italy",), LV=("Latvia",), NL=("Netherlands",),
                 PL=("Poland",), PT=("Portugal",), RO=("Romania",), SE=("Sweden",), SK=("Slovakia",))

    def ep_table(zipname, url, member_key, sheet):
        z = zipfile.ZipFile(fetch(zipname, url))
        m = [n for n in z.namelist() if os.path.basename(n).replace(" ", "") == member_key]
        if len(m) != 1:
            die(f"{zipname}: expected one '{member_key}' workbook, found {m}")
        rows = list(openpyxl.load_workbook(io.BytesIO(z.read(m[0])), read_only=True, data_only=True)[sheet]
                    .iter_rows(values_only=True))
        hdr, out = rows[8], {}
        for i, r in enumerate(rows[:-1]):
            if r[3]:
                out[str(r[3])] = {str(h): rows[i + 1][j] for j, h in enumerate(hdr) if h}
        return out

    def ep_val(t, label, c):
        lab = [k for k in t if k.startswith(label)]
        if len(lab) != 1:
            die(f"survey row {label!r}: found {lab}")
        h = [n for n in cname[c] if n in t[lab[0]]]
        if not h:
            die(f"survey has no column for {c}")
        return 100 * t[lab[0]][h[0]]
    w3 = ep_table("ep_survey3_excel.zip", URL["ep3"], "CovidCrisis_VolumeAWave3.xlsx", "T3")
    w2 = ep_table("ep_survey2_excel.zip", URL["ep2"], "COVID19_W2_VolumeA.xlsx", "T16")
    for c in COUNTRIES:
        cv[c]["economic_damage_3_2"] = ep_val(w3, "Net : 1-2", c)
        cv[c]["economic_damage_3_3"] = ep_val(w3, "Net : 1-3", c)
        cv[c]["trust_in_health_authorities"] = ep_val(w2, "The country's health", c)
        cv[c]["trust_in_government"] = ep_val(w2, "The country's gov", c)
    with open(fetch("r1b.txt", URL["r1b"]), encoding="utf-8") as f:
        hg = {r["Country"]: float(r["R1b"]) for r in csv.DictReader(f, delimiter="\t")}
    for c in COUNTRIES:
        n = [x for x in cname[c] + ("Czech Republic",) if x in hg]
        if not n:
            die(f"no R1b row for {c}")
        cv[c]["r1b"] = hg[n[0]]
    si = collections.defaultdict(dict)
    with open(fetch("oxcgrt_compact_national_v1.csv", URL["oxcgrt"]), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if (r["CountryCode"] in ISO3.values() and r["Jurisdiction"] == "NAT_TOTAL"
                    and r["Date"] <= "20201231" and r["StringencyIndex_Average"]):
                si[r["CountryCode"]][dt.datetime.strptime(r["Date"], "%Y%m%d").date()] = \
                    float(r["StringencyIndex_Average"])
    for c in COUNTRIES:
        start = D0 + dt.timedelta(days=nday[c] - 1 - 28)
        days = [d for d in si[ISO3[c]] if start <= d <= END]
        if len(days) != (END - start).days + 1:
            die(f"OxCGRT has gaps for {c} between {start} and {END}")
        cv[c]["mean_stringency"] = statistics.mean(si[ISO3[c]][d] for d in days)
        cv[c]["national_day"] = nday[c]

    # ------------------------------------------------ weights and label points
    vert = {}
    for u in codes:
        geom = units.loc[u, "geometry"]
        ps = geom.geoms if geom.geom_type == "MultiPolygon" else [geom]
        vert[u] = {xy for p in ps for ring in [p.exterior, *p.interiors] for xy in ring.coords}

    def links(nd):
        owner = collections.defaultdict(set)
        for u in codes:
            for x, y in vert[u]:
                owner[(x, y) if nd is None else (round(x, nd), round(y, nd))].add(u)
        nb = {u: set() for u in codes}
        for s_ in owner.values():
            for a in s_:
                nb[a] |= s_ - {a}
        return nb
    nb, nb1 = links(None), links(0)
    extra = sum(len(nb1[u] - nb[u]) for u in codes) // 2
    print(f"queen links {sum(map(len, nb.values())) // 2}; extra at a 1 m snap: {extra}")
    if extra:
        die(f"{extra} links appear only at a 1 m snap: the levels do not share vertices")
    ll = units.to_crs("+proj=longlat")
    lab = {}
    for u in codes:
        geom = ll.loc[u, "geometry"]
        ps = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
        big = max(ps, key=lambda p: p.area)
        lab[u] = (big.centroid.x, big.centroid.y)

    # ------------------------------------------------ write
    def fmt(x):
        return str(x) if isinstance(x, (int, str)) else f"{x:.6g}"
    rcols = ["deaths_increase", "cases", "day", "day_censored", "density", "GDP", "doctors", "doctors_year",
             "population_aged_60", "NACE_B_E"]
    with open(os.path.join(OUT, "covid_open_regions.csv"), "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["nuts_id", "country", "lon", "lat"] + rcols)
        for u in codes:
            v = dict(regv[u], doctors_year=doc_year[u])
            w.writerow([u, u[:2], f"{lab[u][0]:.6f}", f"{lab[u][1]:.6f}"] + [fmt(v[k]) for k in rcols])
    ccols = ["health_expenditure", "diabetes", "chronic_lower_respiratory_disease", "high_blood_pressure",
             "economic_damage_3_2", "economic_damage_3_3", "trust_in_health_authorities", "trust_in_government",
             "r1b", "mean_stringency", "national_day"]
    with open(os.path.join(OUT, "covid_open_countries.csv"), "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["country"] + ccols)
        for c in COUNTRIES:
            w.writerow([c] + [fmt(cv[c][k]) for k in ccols])
    with open(os.path.join(OUT, "covid_open_queen.gal"), "w", encoding="utf-8", newline="\n") as f:
        f.write(f"0 {len(codes)} covid_open nuts_id\n")
        for u in codes:
            ns = sorted(nb[u])
            f.write(f"{u} {len(ns)}\n{' '.join(ns)}\n")
    with open(os.path.join(OUT, "covid_open_cases_sources.csv"), "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["nuts_id", "country", "source", "series_start", "value_date", "cases_count"])
        w.writerows(src_rows)
    print("no neighbour:", " ".join(u for u in codes if not nb[u]))
    print("done:", len(codes), "units")


if __name__ == "__main__":
    main()
