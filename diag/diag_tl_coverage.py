"""
Role: Diagnostic that traces transmission-line coverage through the grid pipeline.
Description: Loads the transmission-line geometry at each processing stage, from
    the raw HIFLD shapefile to the final admittance CSV, and maps CONUS plus
    Washington and New York zooms side by side. The stage where lines drop out
    becomes visible, and per-stage counts for the WA-north and NY regions are
    logged and written to a CSV. Also loads the cached line_coords.pkl that
    create_hazard_maps draws, to expose stale-cache mismatches. Read only.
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
from shapely import wkt

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA = REPO_ROOT / "data"
FIG_DIR = Path(__file__).resolve().parent / "diag_figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s"
)
log = logging.getLogger("diag_tl_coverage")

CONUS = (-125.0, -66.5, 24.0, 50.0)
WA_VIEW = (-124.8, -116.9, 45.3, 49.2)
NY_VIEW = (-80.0, -71.5, 40.3, 45.2)

# Regions used for counting, not for the map extents.
REGIONS = {
    "WA-north": (-124.8, -116.9, 46.6, 49.1),
    "WA-all": (-124.8, -116.9, 45.5, 49.1),
    "NY-north": (-76.5, -73.3, 43.3, 45.1),
    "NY-all": (-79.8, -71.8, 40.4, 45.1),
}


def _segments(geoms):
    """Flatten an iterable of shapely geometries to a list of Nx2 arrays."""
    segs = []
    for g in geoms:
        if g is None or getattr(g, "is_empty", True):
            continue
        parts = list(g.geoms) if g.geom_type.startswith("Multi") else [g]
        for part in parts:
            arr = np.asarray(part.coords, dtype=float)
            if arr.ndim == 2 and arr.shape[1] >= 2:
                segs.append(arr[:, :2])
    return segs


def load_raw_hifld():
    """Raw HIFLD lines, reprojected from Web Mercator (EPSG:3857) to lon/lat."""
    from pyogrio.raw import read
    from pyproj import Transformer

    path = DATA / "Electric__Power_Transmission_Lines" / "Electric__Power_Transmission_Lines.shp"
    res = read(str(path), columns=["VOLTAGE"], read_geometry=True)
    geom = next(r for r in res if isinstance(r, np.ndarray) and r.dtype == object)
    segs = _segments(shapely.from_wkb(geom))
    transformer = Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True)
    out = []
    for arr in segs:
        lon, lat = transformer.transform(arr[:, 0], arr[:, 1])
        out.append(np.column_stack([lon, lat]))
    return out


def load_pickle_geoms(rel):
    obj = pickle.load(open(DATA / rel, "rb"))
    gcol = "geometry" if "geometry" in obj.columns else next(
        c for c in obj.columns if "geom" in c.lower()
    )
    return _segments(obj[gcol].values)


def load_final_csv():
    df = pd.read_csv(DATA / "admittance_matrix" / "transmission_lines.csv")
    return _segments(df["geometry"].map(wkt.loads).values)


def load_cached_line_coords():
    line_coordinates, _ = pickle.load(
        open(DATA / "econ_data" / "viz_data" / "line_coords.pkl", "rb")
    )
    return [np.asarray(c, dtype=float)[:, :2] for c in line_coordinates if len(c)]


STAGES = [
    ("0 raw HIFLD shapefile", load_raw_hifld),
    ("1 V>=160 kV + FERC sjoin", lambda: load_pickle_geoms("grid_processed/processed_transmission_lines.pkl")),
    ("2 substation connectivity", lambda: load_pickle_geoms("grid_processed/trans_lines_within_FERC_filtered.pkl")),
    ("3 bus topology (df_lines_EHV)", lambda: load_pickle_geoms("grid_processed/df_lines_EHV.pkl")),
    ("4 final transmission_lines.csv", load_final_csv),
    ("5 cached line_coords.pkl (hazards.png)", load_cached_line_coords),
]


def _count_in(segs, box):
    l0, l1, a0, a1 = box
    n = 0
    for arr in segs:
        x, y = arr[:, 0], arr[:, 1]
        if np.any((x >= l0) & (x <= l1) & (y >= a0) & (y <= a1)):
            n += 1
    return n


def _region_outlines():
    """Light gray NERC region boundaries for geographic context."""
    try:
        d = json.load(open(DATA / "nerc_gdf.geojson"))
    except FileNotFoundError:
        return []
    return [shapely.geometry.shape(f["geometry"]) for f in d["features"]]


def _draw_context(ax, outlines, box):
    for geom in outlines:
        parts = list(geom.geoms) if geom.geom_type.startswith("Multi") else [geom]
        for part in parts:
            xs, ys = part.exterior.xy
            ax.plot(xs, ys, color="0.75", linewidth=0.4, zorder=1)
    l0, l1, a0, a1 = box
    ax.set_xlim(l0, l1)
    ax.set_ylim(a0, a1)
    ax.set_aspect(1.0 / np.cos(np.deg2rad((a0 + a1) / 2)))
    ax.set_xticks([])
    ax.set_yticks([])


def main():
    outlines = _region_outlines()
    views = [("CONUS", CONUS), ("Washington", WA_VIEW), ("New York", NY_VIEW)]

    fig, axes = plt.subplots(
        len(STAGES), len(views), figsize=(4.2 * len(views), 3.0 * len(STAGES))
    )

    summary = []
    for row, (label, loader) in enumerate(STAGES):
        log.info("Loading stage %s", label)
        segs = loader()
        counts = {name: _count_in(segs, box) for name, box in REGIONS.items()}
        counts["total"] = len(segs)
        summary.append((label, counts))
        log.info(
            "stage %s: total=%s WA-north=%s WA-all=%s NY-all=%s",
            label,
            counts["total"],
            counts["WA-north"],
            counts["WA-all"],
            counts["NY-all"],
        )

        for col, (view_name, box) in enumerate(views):
            ax = axes[row, col]
            _draw_context(ax, outlines, box)
            lc = LineCollection(
                segs, colors="tab:blue", linewidths=0.4, alpha=0.7, rasterized=True
            )
            ax.add_collection(lc)
            if col == 0:
                ax.set_ylabel(label, fontsize=8)
                ax.annotate(
                    f"n={counts['total']}  WA-N={counts['WA-north']}  NY={counts['NY-all']}",
                    xy=(0.01, 0.01),
                    xycoords="axes fraction",
                    fontsize=7,
                    color="0.2",
                )
            if row == 0:
                ax.set_title(view_name, fontsize=10)

    fig.suptitle(
        "Transmission-line coverage by pipeline stage (WA collapses at stage 2)",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    out = FIG_DIR / "tl_coverage_stages.png"
    fig.savefig(out, dpi=130)
    log.info("Wrote %s", out)

    csv_out = FIG_DIR / "tl_coverage_counts.csv"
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
