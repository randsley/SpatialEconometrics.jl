"""Weights for notebook 19: the 189 regions of Szysz & Toroj (2023), on the
polygons their R script used.

Their `models_estimation.R` reads GISCO `NUTS_RG_01M_2021_3035`, keeps NUTS 2
outside Germany and NUTS 1 in Germany, drops FRY*, keeps the regions in their
data, and builds queen contiguity with spdep::poly2nb (a shared boundary point)
and inverse great-circle distances between sp label points. This script
rebuilds the contiguity and the label points from the same file.

Inputs (not redistributed):
  SHP   GISCO NUTS_RG_01M_2021_3035.shp, as shipped in the authors' replication
        repository github.com/matszsz/COVID_spatial (commit 984bf5b).
  CSV   that repository's region_specific_variables.csv, for the region list.

Outputs, in notebooks/data:
  covid_nuts2021_queen.gal     queen contiguity, regions sorted by code
  covid_nuts2021_regions.csv   code, country, label point (lon, lat)

    python -I notebooks/data/build/build_covid_nuts2021.py SHP CSV OUTDIR

Refuses (exits with the cause) if the region list does not have 189 codes, if
a code is missing from the shapefile, or if a code appears twice.
"""
import csv
import os
import sys

import geopandas as gpd


def main(shp, csv_path, out):
    with open(csv_path, encoding="utf-8") as f:
        codes = sorted(r["code"] for r in csv.DictReader(f))
    if len(codes) != 189 or len(set(codes)) != 189:
        raise SystemExit(f"expected 189 distinct region codes, found {len(codes)} ({len(set(codes))} distinct)")

    g = gpd.read_file(shp)
    lv = g["LEVL_CODE"].astype(int)
    de = g["NUTS_ID"].str[:2] == "DE"
    keep = ((lv == 2) & ~de) | ((lv == 1) & de)
    keep &= g["NUTS_ID"].str[:3] != "FRY"
    g = g[keep]
    dup = g["NUTS_ID"][g["NUTS_ID"].duplicated()].tolist()
    if dup:
        raise SystemExit(f"codes repeated in the shapefile: {dup}")
    missing = [c for c in codes if c not in set(g["NUTS_ID"])]
    if missing:
        raise SystemExit(f"codes in the data but not in the shapefile: {missing}")
    g = g.set_index("NUTS_ID").loc[codes]

    # Queen contiguity: two regions share at least one boundary vertex. GISCO
    # stores a shared boundary once, so shared vertices have identical
    # coordinates; poly2nb's snap (1.5e-8 degrees) adds nothing on this file,
    # which the build checks with a 1 m tolerance below.
    def vertices(geom, nd=None):
        parts = geom.geoms if geom.geom_type == "MultiPolygon" else [geom]
        pts = set()
        for p in parts:
            for ring in [p.exterior, *p.interiors]:
                for x, y in ring.coords:
                    pts.add((x, y) if nd is None else (round(x, nd), round(y, nd)))
        return pts

    def links(nd):
        owner = {}
        for c in codes:
            for v in vertices(g.loc[c, "geometry"], nd):
                owner.setdefault(v, set()).add(c)
        nb = {c: set() for c in codes}
        for s in owner.values():
            for a in s:
                nb[a] |= s - {a}
        return nb

    nb = links(None)
    nb_snap = links(0)            # EPSG:3035 metres rounded to 1 m
    extra = sum(len(nb_snap[c] - nb[c]) for c in codes) // 2
    print(f"links: {sum(len(v) for v in nb.values()) // 2}; extra links at a 1 m snap: {extra}")

    # sp's label point: the centroid of the largest polygon part, computed in
    # longitude-latitude, as coordinates() returns it after spTransform.
    ll = g.to_crs("+proj=longlat")
    rows = []
    for c in codes:
        geom = ll.loc[c, "geometry"]
        parts = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
        big = max(parts, key=lambda p: p.area)
        rows.append((c, c[:2], big.centroid.x, big.centroid.y))

    with open(os.path.join(out, "covid_nuts2021_queen.gal"), "w", encoding="utf-8", newline="\n") as f:
        f.write(f"0 {len(codes)} covid_nuts2021 nuts_id\n")
        for c in codes:
            ns = sorted(nb[c])
            f.write(f"{c} {len(ns)}\n{' '.join(ns)}\n")
    with open(os.path.join(out, "covid_nuts2021_regions.csv"), "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["nuts_id", "country", "lon", "lat"])
        for c, cc, x, y in rows:
            w.writerow([c, cc, f"{x:.6f}", f"{y:.6f}"])
    print("no neighbour:", " ".join(c for c in codes if not nb[c]))


if __name__ == "__main__":
    main(*sys.argv[1:4])
