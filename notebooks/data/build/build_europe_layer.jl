# Build SpatialAtlas.jl's Europe layer: the NUTS 2 regions as a web map.
#
#     julia --project=notebooks/data/build notebooks/data/build/build_europe_layer.jl <dir>
#
# Writes, into <dir> (SpatialAtlas.jl's site/data/europe_nuts2/):
#   europe_nuts2.topo.json   the regions, TopoJSON, longitude and latitude
#   europe_nuts2.values.json Eurostat's regional series, one value per region-year
#   europe_nuts2.links.json  queen contiguity links and centroids
#   europe_nuts2_WEBMAP.md   credits, sources, hashes, what was done to the geometry
#
# It reads what build_europe.jl caches (Eurostat's JSON-stat files, the
# Overpass responses) and OSM's simplified land polygons, which must be in
# cache/osm_land/ (see LAND below). It changes none of the notebooks' files.
#
# Regions: every NUTS 2 region of the EU27, Norway and Switzerland with a GDP
# figure in nama_10r_2gdp (258), the 11 that build_europe.jl leaves out of the
# notebooks (outermost regions, Ceuta, Melilla, Svalbard og Jan Mayen)
# included, drawn where they are.
#
# Geometry: each region's OSM relation, stitched into rings as for the
# notebooks, then clipped to OSM's land polygons, because 115 relations run
# their coastal boundary out to sea (maritime ways, about 12 nautical miles).
#
# Decision rules, fixed before the first run (2026-12-02). The script refuses,
# naming the regions, when any fails:
#   R1. Every one of the 258 regions has at least one ring after clipping.
#   R2. Clipped area (EPSG:3035, square kilometres) over Eurostat's total area
#       (reg_area3, landuse TOTAL, latest year) lies in [0.80, 1.20] for every
#       region. TOTAL, not L0008 ("Land area - total"): OSM's land polygons
#       count lakes as land, and so does TOTAL.
#   R3. The queen links among the notebooks' 247 regions are exactly those of
#       notebooks/data/europe_nuts2_queen.gal.
#   R4. None of the 11 added regions has a link. They are drawn, not linked.

include(joinpath(@__DIR__, "build_europe.jl"))   # its main() runs only as a script
using LibGEOS, Shapefile, PortugalINE, SparseArrays
import GeoInterface as GI

const LAND = joinpath(CACHE, "osm_land", "x", "simplified-land-polygons-complete-3857",
                      "simplified_land_polygons.shp")
const LAND_ZIP = joinpath(CACHE, "osm_land", "simplified-land-polygons-complete-3857.zip")
const LAND_URL = "https://osmdata.openstreetmap.de/download/simplified-land-polygons-complete-3857.zip"
const AREA_RANGE = (0.80, 1.20)
const TOLERANCE_M = 500.0     # Douglas-Peucker, for a continent on a globe

# ── land polygons ─────────────────────────────────────────────────────────────

# Web Mercator (EPSG:3857) to longitude and latitude, spherical as defined.
merc(x, y) = (rad2deg(x / 6378137.0), rad2deg(atan(sinh(y / 6378137.0))))

"""Land polygons with their bounding boxes, in longitude and latitude."""
function land_polygons(path)
    isfile(path) || error("no land polygons at $path: download $LAND_URL into " *
                          "$(dirname(LAND_ZIP)) and extract it into its x/ folder")
    out = Tuple{LibGEOS.Polygon,NTuple{4,Float64}}[]
    for s in Shapefile.shapes(Shapefile.Table(path))
        s === missing && continue
        starts = [Int.(s.parts) .+ 1; length(s.points) + 1]
        rings = [[merc(p.x, p.y) for p in s.points[starts[k]:starts[k + 1] - 1]]
                 for k in 1:length(starts) - 1]
        # Shapefile rings: outer ones clockwise, holes counter-clockwise, each
        # hole after its outer ring.
        polys = Vector{Vector{Vector{NTuple{2,Float64}}}}()
        for r in rings
            a, _, _ = shoelace(first.(r), last.(r))
            a < 0 || isempty(polys) ? push!(polys, [r]) : push!(polys[end], r)
        end
        for p in polys
            g = LibGEOS.Polygon([[[q[1], q[2]] for q in r] for r in p])
            xs = first.(p[1]); ys = last.(p[1])
            push!(out, (g, (minimum(xs), minimum(ys), maximum(xs), maximum(ys))))
        end
    end
    return out
end

# ── regions ───────────────────────────────────────────────────────────────────

ring(lon, lat) = [[x, y] for (x, y) in zip(lon, lat)]

valid(g) = LibGEOS.isValid(g) ? g : LibGEOS.makeValid(g)

"""A region's OSM rings as one valid geometry: outer rings less inner ones."""
function region_geometry(outer, inner)
    g = reduce(LibGEOS.union, [valid(LibGEOS.Polygon([ring(lon, lat)])) for (lon, lat) in outer])
    for (lon, lat) in inner
        g = LibGEOS.difference(g, valid(LibGEOS.Polygon([ring(lon, lat)])))
    end
    return g
end

polygons_of(g) = g isa LibGEOS.Polygon ? [g] :
                 g isa Union{LibGEOS.MultiPolygon,LibGEOS.GeometryCollection} ?
                 reduce(vcat, (polygons_of(LibGEOS.getGeometry(g, i)) for i in 1:LibGEOS.numGeometries(g));
                        init = LibGEOS.Polygon[]) :
                 LibGEOS.Polygon[]

"""The region's land: its geometry intersected with each land polygon it meets."""
function clip_to_land(g, land)
    x0, y0, x1, y1 = LibGEOS.getXMin(g), LibGEOS.getYMin(g), LibGEOS.getXMax(g), LibGEOS.getYMax(g)
    rings = Vector{Vector{NTuple{2,Float64}}}()
    for (l, (a, b, c, d)) in land
        (c < x0 || a > x1 || d < y0 || b > y1) && continue
        LibGEOS.intersects(g, l) || continue
        for p in polygons_of(LibGEOS.intersection(g, l))
            LibGEOS.area(p) > 0 || continue
            for r in GI.coordinates(p)
                push!(rings, [(Float64(q[1]), Float64(q[2])) for q in r])
            end
        end
    end
    return rings
end

area_km2(rings) = begin
    # Holes are told apart by orientation after GEOS (outer CCW, holes CW in
    # its output); summing signed areas of every ring subtracts them.
    s = 0.0
    for r in rings
        p = laea.(first.(r), last.(r))
        s += shoelace(first.(p), last.(p))[1] / 2
    end
    abs(s) / 1e6
end

function read_gal(path)
    # A region with no neighbour has no neighbour line (see write_gal).
    lines = readlines(path)
    n = parse(Int, split(lines[1])[2])
    nb = Dict{String,Set{String}}()
    k = 2
    for _ in 1:n
        id, m = split(lines[k]); k += 1
        nb[id] = m == "0" ? Set{String}() : Set(split(lines[k]))
        m == "0" || (k += 1)
    end
    k == length(lines) + 1 || error("$path: $(length(lines) - k + 1) lines left over")
    return nb
end

# ── build ─────────────────────────────────────────────────────────────────────

function build_layer(dir)
    series = Dict{String,Dict{Tuple{String,Int},Float64}}()
    updated = Dict{String,String}(); labels = Dict{String,String}()
    for (col, ds, fixed) in REGIONAL
        series[col], updated[ds], l = eurostat(ds, fixed)
        merge!(labels, l)
    end
    in_scope(id) = length(id) == 4 && id[1:2] in REGION_COUNTRIES && !endswith(id, "ZZ")
    ids = sort(unique(g for ((g, _), _) in series["gdp_mio_eur"] if in_scope(g)))
    notebook = [id for id in ids if !haskey(EXCLUDED, id)]
    length(ids) == 258 && length(notebook) == 247 ||
        error("expected 258 regions, 247 of them the notebooks'; got $(length(ids)), $(length(notebook))")

    tot, updated["reg_area3 TOTAL"], _ = eurostat("reg_area3",
        Dict("freq" => "A", "landuse" => "TOTAL", "unit" => "KM2"))
    total = latest(tot)
    noarea = [id for id in ids if !haskey(total, id)]
    isempty(noarea) || error("no total area for $(join(noarea, ", "))")

    @info "OSM regions (from the Overpass cache)"
    osm = osm_regions(REGION_COUNTRIES, ids)
    @info "land polygons"
    land = land_polygons(LAND)
    landsha = bytes2hex(open(sha256, LAND_ZIP))

    @info "clipping $(length(ids)) regions"
    rings = Vector{Vector{Vector{NTuple{2,Float64}}}}(undef, length(ids))
    for (i, id) in enumerate(ids)
        outer, _ = stitch([w for (w, r) in osm.members[id] if r in ("outer", "")], osm.ways)
        inner, _ = stitch([w for (w, r) in osm.members[id] if r == "inner"], osm.ways)
        rings[i] = clip_to_land(region_geometry(outer, inner), land)
    end

    # R1
    empty = [ids[i] for i in eachindex(ids) if isempty(rings[i])]
    isempty(empty) || error("R1 fails: no land left in $(join(empty, ", "))")
    # R2
    ratio = [area_km2(rings[i]) / total[ids[i]] for i in eachindex(ids)]
    bad = [@sprintf("%s %.3f", ids[i], ratio[i]) for i in eachindex(ids)
           if !(AREA_RANGE[1] <= ratio[i] <= AREA_RANGE[2])]
    isempty(bad) || error("R2 fails: clipped area / Eurostat total area outside $AREA_RANGE: $(join(bad, ", "))")
    # R3
    idx = Dict(id => i for (i, id) in enumerate(ids))
    gal = read_gal(joinpath(OUT, "europe_nuts2_queen.gal"))
    diff = String[]
    for id in notebook
        mine = Set(ids[j] for j in osm.queen[idx[id]] if !haskey(EXCLUDED, ids[j]))
        mine == gal[id] || push!(diff, id)
    end
    isempty(diff) || error("R3 fails: links differ from europe_nuts2_queen.gal for $(join(diff, ", "))")
    # R4
    linked = [id for id in keys(EXCLUDED) if !isempty(osm.queen[idx[id]])]
    isempty(linked) || error("R4 fails: added regions with links: $(join(sort(linked), ", "))")

    n = length(ids)
    I = Int[]; J = Int[]
    for i in 1:n, j in osm.queen[i]
        push!(I, i); push!(J, j)
    end
    A = sparse(I, J, ones(length(I)), n, n)

    years = sort(unique(t for s in values(series) for ((g, t), _) in s if haskey(idx, g)))
    TITLES = Dict(
        "gdp_mio_eur" => ("GDP", "million EUR"),
        "gdp_pps_per_head" => ("GDP per head", "PPS (EU27 from 2020), per inhabitant"),
        "real_gdp_index" => ("Real GDP", "index, 2020 = 100"),
        "population_ths" => ("Population", "thousand persons"),
        "employment_ths" => ("Employment, 15-64", "thousand persons"),
        "unemployment_rate" => ("Unemployment rate, 15-74", "% of the labour force"),
        "gfcf_mio_eur" => ("Gross fixed capital formation", "million EUR"))
    columns = map(REGIONAL) do (col, ds, fixed)
        M = Matrix{Union{Missing,Float64}}(missing, n, length(years))
        for (i, id) in enumerate(ids), (k, t) in enumerate(years)
            v = get(series[col], (id, t), nothing)
            v === nothing || (M[i, k] = v)
        end
        col => (title = TITLES[col][1], unit = TITLES[col][2], indicator = ds,
                filter = join(["$k=$v" for (k, v) in sort(collect(fixed))], ", "),
                updated = updated[ds], values = M)
    end

    extracted = Dates.format(Date(unix2datetime(mtime(joinpath(CACHE, "nama_10r_2gdp.json")))), "yyyy-mm-dd")
    readme = read(joinpath(dirname(LAND), "README.txt"), String)
    m = match(r"Date of the data used is (\d{4}-\d{2}-\d{2})", readme)
    m === nothing && error("no data date in the land polygons' README.txt")
    landdate = m[1]
    credits = [
        "Source: Eurostat, regional statistics ($(join(unique(r[2] for r in REGIONAL), ", ")), reg_area3), extracted $extracted.",
        "Boundaries: © OpenStreetMap contributors, available under the Open Database License (ODbL)",
    ]
    from_kids = sort([id for id in ids if startswith(osm.how[id], "union")])
    geometry = join([
        "Boundaries: each region's OpenStreetMap relation, found by its NUTS 2 code (the tags " *
        "`ref:nuts:2`, `ref:NUTS` or `ref:nuts`) in the Overpass responses `build_europe.jl` caches" *
        (isempty(from_kids) ? "" : ". OSM tags $(join(from_kids, ", ")) only at NUTS 3, so each of " *
         "these is built from the borders its NUTS 3 relations do not share") * ".",
        "The ways were stitched into rings and clipped to OSM's simplified land polygons " *
        "(`$(basename(LAND_ZIP))`, SHA-256 `$landsha`, OSM data of $landdate, from <$LAND_URL>), " *
        "because coastal relations run their boundary out to sea. Lakes are land in those polygons, " *
        "so they stay inside their regions.",
        "Longitude and latitude (WGS84).",
        "Each region's clipped area is within $(AREA_RANGE[1])-$(AREA_RANGE[2]) of Eurostat's total " *
        "area (`reg_area3`, TOTAL); the ratios run from $(@sprintf("%.3f", minimum(ratio))) " *
        "to $(@sprintf("%.3f", maximum(ratio))).",
    ], " ")
    provenance = """
        ## Regions

        $n NUTS 2 regions: every region of the EU27, Norway and Switzerland with a GDP figure in
        `nama_10r_2gdp`. They are the $(length(notebook)) regions of SpatialEconometrics.jl's
        `notebooks/data/europe_nuts2_*` files and $(length(EXCLUDED)) more, drawn where they are and
        given no links: $(join(["$k ($(EXCLUDED[k]))" for k in sort(collect(keys(EXCLUDED)))], "; ")).
        Names are Eurostat's English labels.

        ## Links

        Queen contiguity on land: two regions are neighbours when their OSM boundaries share a node,
        with links across Lake Constance added and none across the sea. Identical to
        `europe_nuts2_queen.gal` for the $(length(notebook)) regions there.

        ## Licence

        **Eurostat** data may be reused, commercially or not, provided the source is acknowledged
        (Commission Decision 2011/833/EU). The **boundaries** are a database derived from
        OpenStreetMap (<https://www.openstreetmap.org/copyright>): they are offered under the
        Open Database License 1.0 (<https://opendatacommons.org/licenses/odbl/1-0/>). Credit
        "© OpenStreetMap contributors", and offer any public adapted version under the ODbL too.

        ## Source files

        | file | SHA-256 |
        |---|---|
        $(join(["| `$(s.name)` | `$(s.sha256)` |" for s in unique(SOURCES)], "\n"))
        | `$(basename(LAND_ZIP))` | `$landsha` |

        Built $(Dates.format(Dates.today(), "yyyy-mm-dd")) by `notebooks/data/build/build_europe_layer.jl`
        in SpatialEconometrics.jl.
        """
    files = write_layer(dir, "europe_nuts2"; codes = ids, names = [labels[id] for id in ids],
                        rings = rings, adjacency = A, level = "nuts2", key = "nuts_id",
                        periods = string.(years), columns = columns, credits = credits,
                        geometry = geometry, provenance = provenance, tolerance = TOLERANCE_M)
    for f in files
        @printf("wrote %-28s %6d KB\n", basename(f), round(Int, filesize(f) / 1024))
    end
    @printf("area ratio: %.3f to %.3f; %d links\n", minimum(ratio), maximum(ratio), nnz(A) ÷ 2)
end

length(ARGS) == 1 || error("usage: build_europe_layer.jl <dir>")
build_layer(ARGS[1])
