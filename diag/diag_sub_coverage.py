"""
Role: Diagnostic that traces substation coverage through the grid pipeline.
Description: Loads substation locations at each processing stage, from the raw
    OSM extract to the final admittance CSV, and maps CONUS plus Washington and
    New York zooms. The stage-1 EHV lines are drawn underneath in gray, so lines
    that have no nearby substation (and are therefore pruned by the connectivity
    step) are visible. Per-stage counts for the WA-north and NY regions are
    logged and written to a CSV. Read only. Pairs with diag_tl_coverage.
Author: Bor
"""

import csv
import json
import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import shapely

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA = REPO_ROOT / "data"
FIG_DIR = Path(__file__).resolve().parent / "diag_figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s"
)
log = logging.getLogger("diag_sub_coverage")

CONUS = (-125.0, -66.5, 24.0, 50.0)
WA_VIEW = (-124.8, -116.9, 45.3, 49.2)
NY_VIEW = (-80.0, -71.5, 40.3, 45.2)

REGIONS = {
    "WA-north": (-124.8, -116.9, 46.6, 49.1),
    "WA-all": (-124.8, -116.9, 45.5, 49.1),
    "NY-north": (-76.5, -73.3, 43.3, 45.1),
    "NY-all": (-79.8, -71.8, 40.4, 45.1),
}


RAW_MERGED = DATA / "substation_locations" / "us_substations_full_merged.geojson"

_raw_cache = {}


def _points(geoms):
    """Representative lon/lat point per geometry, robust to points and polygons."""
    lon, lat = [], []
    for g in geoms:
        if g is None or getattr(g, "is_empty", True):
            continue
        p = g if g.geom_type == "Point" else g.representative_point()
        lon.append(p.x)
        lat.append(p.y)
    return np.array(lon), np.array(lat)


def _geojson_points(path):
    if path in _raw_cache:
        return _raw_cache[path]
    from pyogrio.raw import read

    res = read(str(path), read_geometry=True, columns=[])
    geom = next(r for r in res if isinstance(r, np.ndarray) and r.dtype == object)
    out = _points(shapely.from_wkb(geom))
    _raw_cache[path] = out
    return out


def _kept_ferc_union():
    """Union of FERC regions kept by the pipeline (drops NotOrder1000)."""
    d = json.load(open(DATA / "nerc_gdf.geojson"))
    kept = [
        shapely.geometry.shape(f["geometry"])
        for f in d["features"]
        if f["properties"]["REGIONS"] != "NotOrder1000"
    ]
    return shapely.union_all(kept)


def load_raw_osm():
    return _geojson_points(RAW_MERGED)


def load_raw_osm_in_ferc():
    """Raw OSM filtered to kept FERC regions, recomputed live (what the sjoin should keep)."""
    lon, lat = _geojson_points(RAW_MERGED)
    union = _kept_ferc_union()
    pts = shapely.points(lon, lat)
    mask = shapely.intersects(union, pts)
    return lon[mask], lat[mask]


def load_processed_pkl():
    """FERC-joined artifact on disk (may be stale relative to the raw source)."""
    obj = pickle.load(open(DATA / "grid_processed" / "processed_substations.pkl", "rb"))
    gcol = "geometry" if "geometry" in obj.columns else next(
        c for c in obj.columns if "geom" in c.lower()
    )
    return _points(obj[gcol].values)


def load_ss_df():
    obj = pickle.load(open(DATA / "grid_processed" / "ss_df.pkl", "rb"))
    return obj["lon"].to_numpy(), obj["lat"].to_numpy()


def load_final_csv():
    df = pd.read_csv(DATA / "admittance_matrix" / "substation_info.csv")
    return df["longitude"].to_numpy(), df["latitude"].to_numpy()


STAGES = [
    ("0 raw OSM merged (source)", load_raw_osm),
    ("1 FERC sjoin recomputed live", load_raw_osm_in_ferc),
    ("2 processed_substations.pkl (on disk)", load_processed_pkl),
    ("3 after connectivity (ss_df)", load_ss_df),
    ("4 final substation_info.csv", load_final_csv),
]


def _count_in(lon, lat, box):
    l0, l1, a0, a1 = box
    return int(np.sum((lon >= l0) & (lon <= l1) & (lat >= a0) & (lat <= a1)))


def _ehv_line_segments():
    """Stage-1 EHV lines (post voltage and FERC) as lon/lat context."""
    obj = pickle.load(
        open(DATA / "grid_processed" / "processed_transmission_lines.pkl", "rb")
    )
    gcol = next(c for c in obj.columns if "geom" in c.lower())
    segs = []
    for g in obj[gcol].values:
        if g is None or getattr(g, "is_empty", True):
            continue
        parts = list(g.geoms) if g.geom_type.startswith("Multi") else [g]
        for part in parts:
            arr = np.asarray(part.coords, dtype=float)
            if arr.ndim == 2 and arr.shape[1] >= 2:
                segs.append(arr[:, :2])
    return segs


def _region_outlines():
    try:
        d = json.load(open(DATA / "nerc_gdf.geojson"))
    except FileNotFoundError:
        return []
    return [shapely.geometry.shape(f["geometry"]) for f in d["features"]]


def _draw_context(ax, outlines, line_segs, box):
    for geom in outlines:
        parts = list(geom.geoms) if geom.geom_type.startswith("Multi") else [geom]
        for part in parts:
            xs, ys = part.exterior.xy
            ax.plot(xs, ys, color="0.8", linewidth=0.4, zorder=1)
    lc = LineCollection(
        line_segs, colors="0.6", linewidths=0.3, alpha=0.5, zorder=2, rasterized=True
    )
    ax.add_collection(lc)
    l0, l1, a0, a1 = box
    ax.set_xlim(l0, l1)
    ax.set_ylim(a0, a1)
    ax.set_aspect(1.0 / np.cos(np.deg2rad((a0 + a1) / 2)))
    ax.set_xticks([])
    ax.set_yticks([])


def main():
    outlines = _region_outlines()
    log.info("Loading stage-1 EHV lines for context")
    line_segs = _ehv_line_segments()
    views = [("CONUS", CONUS), ("Washington", WA_VIEW), ("New York", NY_VIEW)]

    fig, axes = plt.subplots(
        len(STAGES), len(views), figsize=(4.2 * len(views), 3.0 * len(STAGES))
    )

    summary = []
    for row, (label, loader) in enumerate(STAGES):
        log.info("Loading stage %s", label)
        lon, lat = loader()
        counts = {name: _count_in(lon, lat, box) for name, box in REGIONS.items()}
        counts["total"] = len(lon)
        summary.append((label, counts))
        log.info(
            "stage %s: total=%s WA-north=%s WA-all=%s NY-north=%s NY-all=%s",
            label,
            counts["total"],
            counts["WA-north"],
            counts["WA-all"],
            counts["NY-north"],
            counts["NY-all"],
        )

        for col, (view_name, box) in enumerate(views):
            ax = axes[row, col]
            zoom = col > 0
            _draw_context(ax, outlines, line_segs if zoom else [], box)
            ax.scatter(
                lon, lat, s=6 if zoom else 1.5, c="crimson", zorder=3, edgecolors="none"
            )
            if col == 0:
                ax.set_ylabel(label, fontsize=8)
                ax.annotate(
                    f"n={counts['total']}  WA-N={counts['WA-north']}  NY-N={counts['NY-north']}",
                    xy=(0.01, 0.01),
                    xycoords="axes fraction",
                    fontsize=7,
                    color="0.2",
                )
            if row == 0:
                ax.set_title(view_name, fontsize=10)

    fig.suptitle(
        "Substation coverage by pipeline stage (gray = EHV lines needing an endpoint)",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    out = FIG_DIR / "sub_coverage_stages.png"
    fig.savefig(out, dpi=130)
    log.info("Wrote %s", out)

    csv_out = FIG_DIR / "sub_coverage_counts.csv"
    with open(csv_out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stage", "total", "WA-north", "WA-all", "NY-north", "NY-all"])
        for label, c in summary:
            w.writerow(
                [label, c["total"], c["WA-north"], c["WA-all"], c["NY-north"], c["NY-all"]]
            )
    log.info("Wrote %s", csv_out)


if __name__ == "__main__":
    main()
