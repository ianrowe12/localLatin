#!/usr/bin/env python3
"""The three main-text figures of the paper-spine rewrite (October 2026).

Reads only committed result CSVs (no embeddings, CPU only, a few seconds):
  runs/active/resubmit/results/phase_resubmit_results.csv   baseline and ABTT per layer
  runs/active/resubmit/layer_diagnostics/geometry_per_layer.csv  top-PC share, mean cosine
  runs/active/reframe/p2x2/p2x2_layers.csv                   T5-v1.1-base and Sentence-T5 layers
  runs/active/reframe/e1/e1_k_sweep.csv                      coordinate zeroing sweep
  runs/active/reframe/h1/h1_d_ablation.csv                   components-removed sweep
  runs/active/reframe/e2/e2_token_ablation.csv               token types dropped before pooling

Writes, in overleaf_drafts/figures/:
  fig_depth.pdf        (fig:depth, figure*)   baseline and ABTT test AUROC by layer, six panel
                                              models in one row, a gap between the third and
                                              fourth panel, each titled with the model and
                                              labeled "Layer", no group labels; one neutral
                                              color, a marker shape per condition (ABTT star,
                                              uncorrected open circle), collapsed layers'
                                              uncorrected markers in Figure 2's red (explained
                                              in the caption); Uncorrected/ABTT key above
  fig_depth_ident.pdf  (fig:depth_ident, appendix, figure*) the same row with test
                                              identification accuracy (%) instead of AUROC,
                                              no gray band; the red markers are still the
                                              layers collapsed in verification
  fig_diagnostics.pdf  (fig:diagnostics, figure, one column) uncorrected test AUROC against
                                              (a) mean pairwise cosine and (b) top-PC share
                                              (both on the training passages), one point per
                                              layer of the six panel models, T5-v1.1-base
                                              and Sentence-T5 (124 points); marker shape per
                                              model, every marker filled, collapsed layers
                                              dark red, healthy layers gray; status key above
                                              and model key below the panels
  fig_localize.pdf     (fig:localize, figure*) AUROC at the 26 collapsed layers (a) as the k
                                              largest coordinates (mean |x|) are zeroed, (b) as
                                              the top D principal components are removed and
                                              (c) as the top m token types are dropped before
                                              mean pooling; no random controls (they stay in
                                              Appendix D); the panel letter rides on the x
                                              label, as in fig_diagnostics; no text inside
                                              the panels, the caption explains the dashed
                                              0.90 line; the key names the three models
  fig_localize_col.pdf (fig:localize, figure, one column) the same three panels stacked

Shared style of the three figures: tick labels and keys 7 pt, axis labels,
and titles 8 pt; y label "AUROC" ("Uncorrected AUROC" in fig_diagnostics); keys
outside the panels, above them; the gray band below 0.70 in every panel and no other
reference line except fig_localize's dashed 0.90 (explained in the caption); collapsed layers
in DIAG_COLLAPSED red. Marker shapes: where models share a panel (fig_diagnostics,
fig_localize) each model has its DIAG_MARKER shape, the same in both; fig_depth gives every
model its own titled panel, so its shapes tell the two conditions apart (DEPTH_ABTT_MARKER,
DEPTH_UNCORR_MARKER), the same pair for every model.

Collapsed layer = baseline test AUROC below 0.70 (paper Sec. 4.1). Each line in fig_localize
is the median over that model's collapsed layers; the band spans their minimum to maximum.

  python scripts/paper/reframe/paper_figures.py            # all three
  python scripts/paper/reframe/paper_figures.py --only depth,localize
Python 3.10, pandas / numpy / matplotlib.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

RES_CSV = Path("runs/active/resubmit/results/phase_resubmit_results.csv")
GEOM_CSV = Path("runs/active/resubmit/layer_diagnostics/geometry_per_layer.csv")
P2X2_CSV = Path("runs/active/reframe/p2x2/p2x2_layers.csv")
KSWEEP_CSV = Path("runs/active/reframe/e1/e1_k_sweep.csv")
H1_CSV = Path("runs/active/reframe/h1/h1_d_ablation.csv")
TOKABL_CSV = Path("runs/active/reframe/e2/e2_token_ablation.csv")
FIG_DIR = Path("overleaf_drafts/figures")

COLLAPSE_AUROC = 0.70
TOP_PC_CUT = 0.76  # the paper's top-PC share threshold (Sec. 4.2; not drawn in Figure 2)
REPAIR_AUROC = 0.90
TEXT_WIDTH_IN = 6.3  # ACL two-column \textwidth (455 pt)
COLUMN_WIDTH_IN = 3.03  # ACL \columnwidth (219 pt)
DEPTH_HEIGHT_IN = 1.55  # height of the earlier fig_depth layout; dataset2_render.py sizes by it
# fig_depth: one row of six evenly spaced panels at TEXT_WIDTH_IN. Its
# height is the sum of these parts, in inches (top to bottom).
DEPTH_KEY_IN = 0.15  # Uncorrected / ABTT key, one row above the panels
DEPTH_TITLE_PAD = 5  # pt between the model name and the panel frame
# model name over each panel: 0.17 in at a 2 pt pad; a larger pad adds its extra points here,
# so the panels keep DEPTH_PANEL_IN
DEPTH_TITLE_IN = 0.17 + (DEPTH_TITLE_PAD - 2) / 72
DEPTH_PANEL_IN = 0.8525  # panel height
DEPTH_BOTTOM_IN = 0.36  # x tick labels and "Layer" under every panel
DEPTH_LEFT_FRAC = 0.075  # left edge of the first panel (y tick labels and "AUROC")
DEPTH_RIGHT_FRAC = 0.995
DEPTH_WSPACE = 0.12  # between panels, as a fraction of the mean panel width
DEPTH_GAP = 0.22  # extra gap between the third and fourth panel, in panel widths
DEPTH_MARK_EVERY = 4  # 24- and 28-layer models: markers at layer 1 and every 4th layer
DEPTH_COLOR = "#1F3A5F"  # one neutral navy for all models: each
# model has its own titled panel. Darker than LaTa's Okabe-Ito blue in Figure 3, so it does not
# read as a model color, and as dark as the gray in grayscale
# fig_depth markers: one pair of shapes for every model (the panel titles name the models);
# the shape tells the condition, the fill of the uncorrected marker the layer's status (open
# healthy, red collapsed). The star is the one shape no model of Figure 1 has elsewhere
# (Sentence-T5's in Figure 2). At 4 pt it reads as a star and, on a 12-layer panel (about
# 4.9 pt per layer), leaves the solid line visible between markers.
DEPTH_ABTT_MARKER = "*"  # ABTT, filled DEPTH_COLOR
DEPTH_ABTT_SIZE = 4.0  # pt; a star needs about 1.5 times a circle's size to read as one
DEPTH_UNCORR_MARKER = "o"  # uncorrected
DEPTH_UNCORR_SIZE = 2.6  # pt
DEPTH_UNCORR_FACE = "white"  # open; DIAG_HEALTHY for a tinted fill
DEPTH_UNCORR_EDGE_LW = 0.6  # DEPTH_COLOR edge (0.4 with the gray fill)
DEPTH_COLLAPSED_EDGE = "#A3123A"  # edge of the red collapsed markers: DIAG_COLLAPSED itself


@dataclass(frozen=True)
class DepthMetric:
    """What a fig_depth-style row plots on y: the uncorrected and ABTT columns of the frame,
    the y range, ticks and label, and whether the gray band below the AUROC collapse cutoff is
    drawn. Red markers always mark the layers collapsed in verification (aucroc_base below
    COLLAPSE_AUROC), whatever the metric."""
    base: str
    abtt: str
    ylim: Tuple[float, float]
    yticks: Tuple[float, ...]
    ylabel: str
    band: bool
    left: float = DEPTH_LEFT_FRAC  # left edge of the first panel (room for the y label)


# Figure 1 (fig_depth): verification AUROC, with the gray band below 0.70.
DEPTH_AUROC = DepthMetric("aucroc_base", "aucroc_abtt", (0.45, 1.0),
                          (0.5, 0.6, 0.7, 0.8, 0.9, 1.0), "AUROC", True)
# Appendix figure (fig_depth_ident): identification accuracy in percent; no band and no threshold
# line (the band marks an AUROC threshold). The label takes two lines: in one it is longer
# than the panel is tall.
DEPTH_IDENT = DepthMetric("ident_base", "ident_abtt", (25.0, 95.0), (30, 50, 70, 90),
                          "Identification\naccuracy (%)", False, left=0.09)
# fig_diagnostics: the figure height follows the legend layout (DIAG_LAYOUTS); these are the
# fixed parts, in inches. The panels keep DIAG_PANEL_IN whatever the layout.
DIAG_PANEL_IN = 1.49  # panel height
DIAG_XLAB_IN = 0.36  # x tick labels and x label below the panels
DIAG_MODEL_KEY_IN = 0.25  # model key, two rows of four
DIAG_STATUS_KEY_IN = 0.13  # status key, one row
DIAG_KEY_GAP_IN = 0.05  # between a key and its neighbor
DIAG_TOP_PAD_IN = 0.02
LOCALIZE_HEIGHT_IN = 1.75  # fig_localize (full width, three panels), 126 pt
LOCALIZE_COL_HEIGHT_IN = 4.6  # fig_localize_col (one column, three panels stacked)

# id, display, is_t5, colour (Okabe-Ito), marker, line style. Same colours and markers as
# geometry_vs_retrieval.py, abtt_subspace_whiten.py and e1_k_sweep.py.
PANEL = [
    ("bowphs/LaTa", "LaTa", True, "#0072B2", "o", "-"),
    ("bowphs/PhilTa", "PhilTa", True, "#E69F00", "s", "--"),
    ("google/mt5-base", "mT5-base", True, "#009E73", "^", "-."),
    ("sentence-transformers/LaBSE", "LaBSE", False, "#CC79A7", "D", "-"),
    ("Qwen/Qwen3-Embedding-0.6B", "Qwen3-0.6B", False, "#D55E00", "v", "-"),
    ("KaLM-Embedding/KaLM-embedding-multilingual-mini-instruct-v2.5", "KaLM-mini", False,
     "#56B4E9", "p", "-"),
]
# Where models share a panel (fig_diagnostics, fig_localize) each is drawn with its DIAG_MARKER
# shape (below), which the marker column above matches. fig_depth uses one pair of condition
# shapes for all (DEPTH_ABTT_MARKER, DEPTH_UNCORR_MARKER).
# The models beyond the panel whose per-layer diagnostics diagnostics_data adds and Figure 2
# draws (p2x2_layers.csv display names): T5-v1.1-base, the collapsing control that carries the
# mean-cosine finding, and Sentence-T5, the embedding-trained T5 encoder whose healthy layers
# reach a high top-PC share (Sec. 4.2). T5-base is not drawn.
DIAG_EXTRA = ["T5-v1.1-base", "Sentence-T5"]
# Diagnostics figure: every marker filled; collapsed layers in one strong color, healthy layers
# lighter. A thin dark edge keeps each shape readable where the healthy points overlap (a white
# edge lets the overlapping shapes merge into one mass).
DIAG_COLLAPSED = "#A3123A"  # dark crimson, outside the PANEL palette (Qwen3-0.6B is vermillion)
DIAG_HEALTHY = "#5F7FA8"  # a lighter navy (L* 52 against the red's 35),
# so the healthy points read as navy and stay lighter than the collapsed red in grayscale
DIAG_EDGE = "#555555"
DIAG_EDGE_LW = 0.3
DIAG_KEY = DEPTH_COLOR  # model key markers: the neutral navy, neither the status red nor the tint
# Diagnostics figure: marker shape per model (fig_localize uses the same shapes), with a size
# factor that evens out the shapes' visual weight. Legend order as below: the raw
# T5 models in the first row, the embedding-trained models in the second, four to a row.
DIAG_ORDER = ["LaTa", "PhilTa", "mT5-base", "T5-v1.1-base",
              "LaBSE", "Qwen3-0.6B", "KaLM-mini", "Sentence-T5"]
DIAG_MARKER = {"LaTa": ("o", 1.0), "PhilTa": ("s", 0.9), "mT5-base": ("^", 1.15),
               "T5-v1.1-base": ("X", 1.25), "LaBSE": ("D", 0.7), "Qwen3-0.6B": ("v", 1.15),
               "KaLM-mini": ("p", 1.15), "Sentence-T5": ("*", 1.9)}


def line_marker(name: str, size: float = 2.6):
    """Figure 2's shape for a model, with a line-plot marker size that applies its size factor
    (the factor scales area in Figure 2, so its square root scales the marker's width)."""
    mk, k = DIAG_MARKER[name]
    return mk, size * k ** 0.5


GRAY_BAND = "#f2f2f2"  # below the collapse cutoff, in every panel of the three figures
# No line at AUROC 0.5 in the three figures: published data figures rarely draw one, and an
# unlabeled line needs a caption clause.
# Legend layouts: which key goes above the panels and which below, each list top to bottom.
DIAG_LAYOUTS = {
    "A": (["model"], ["status"]),  # model key above, status key below
    "B": (["model", "status"], []),  # both above
    "C": ([], ["model", "status"]),  # both below
    "D": (["status"], ["model"]),  # status key above, model key below (installed)
}
DIAG_S = 13  # scatter marker area, pt^2, before the size factor
# Healthy layers the text of Section 4.2 points to, drawn on top of the healthy cloud.
DIAG_NAMED = {("LaTa", 1), ("LaTa", 12), ("mT5-base", 4), ("T5-v1.1-base", 1),
              ("T5-v1.1-base", 12)}
DISP = {m[0]: m[1] for m in PANEL}
T5_COLLAPSING = [m[1] for m in PANEL if m[2]]
H1_DS = (0, 1, 2, 3, 5, 7, 10)
K_MAX = 400
TOK_MS = (0, 1, 3, 10, 30, 100)  # m = 0: mean pooling with nothing dropped (uncorrected)
TOK_RANKING = "pc123"  # types ranked by their share of the top-three-PC variance (Sec. 6)
ZERO_RANKING = "mean_abs"  # "largest coordinates" = largest mean |x| on training passages


def style(tick: float = 8, legend: float = 8) -> None:
    """Shared rcParams. The three main-text figures call style(7, 7): tick labels and keys
    7 pt, everything else 8 pt. dataset2_render.py calls style() and keeps 8 pt."""
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": tick,
        "ytick.labelsize": tick, "legend.fontsize": legend, "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "grid.linewidth": 0.4, "grid.color": "#dddddd", "font.family": "DejaVu Sans",
        "lines.linewidth": 1.1, "xtick.major.width": 0.6, "ytick.major.width": 0.6})


# --------------------------------------------------------------------------- #
# Data (pure functions; tested in tests/test_paper_figures.py)
# --------------------------------------------------------------------------- #

def depth_data(res: pd.DataFrame) -> pd.DataFrame:
    """One row per panel model-layer: baseline and ABTT (train-selected D) test AUROC."""
    b = res[res.method == "baseline"][["model", "layer", "aucroc"]]
    a = res[res.method == "abtt_optimal"][["model", "layer", "aucroc"]]
    d = b.merge(a, on=["model", "layer"], suffixes=("_base", "_abtt"), validate="1:1")
    d = d[d.model.isin(DISP)].copy()
    d["m"] = d.model.map(DISP)
    return d.sort_values(["model", "layer"]).reset_index(drop=True)


def depth_ident_data(res: pd.DataFrame) -> pd.DataFrame:
    """depth_data plus test identification accuracy in percent (dir_acc_at_1 times 100) of the
    same baseline and ABTT rows: ident_base, ident_abtt. aucroc_base stays, for the red
    markers of the layers collapsed in verification."""
    d = depth_data(res)
    for method, col in (("baseline", "ident_base"), ("abtt_optimal", "ident_abtt")):
        x = res[res.method == method][["model", "layer", "dir_acc_at_1"]]
        d = d.merge(x.rename(columns={"dir_acc_at_1": col}), on=["model", "layer"],
                    validate="1:1")
        d[col] = 100 * d[col]
    return d


def diagnostics_data(res: pd.DataFrame, geom: pd.DataFrame,
                     p2x2: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Baseline test AUROC, top-PC share and mean pairwise cosine (both on the training
    passages, raw mean-pooled vectors), one row per layer. Panel from geometry_per_layer;
    the models in DIAG_EXTRA (T5-v1.1-base, Sentence-T5) from p2x2_layers (same definitions,
    train split)."""
    b = res[res.method == "baseline"][["model", "layer", "aucroc"]]
    g = geom[(geom.split == "train") & (geom.view == "raw")][
        ["model", "layer", "pc1_variance_ratio", "anisotropy_mean_cosine"]]
    d = b.merge(g, on=["model", "layer"], validate="1:1").rename(columns={
        "pc1_variance_ratio": "pc1", "anisotropy_mean_cosine": "mean_cos"})
    d = d[d.model.isin(DISP)].copy()
    d["m"] = d.model.map(DISP)
    parts = [d[["m", "layer", "aucroc", "pc1", "mean_cos"]]]
    if p2x2 is not None:
        parts.append(p2x2[p2x2.model.isin(DIAG_EXTRA)].rename(columns={"model": "m"})[
            ["m", "layer", "aucroc", "pc1", "mean_cos"]])
    return pd.concat(parts, ignore_index=True)


def diagnostics_points(d: pd.DataFrame) -> pd.DataFrame:
    """The rows Figure 2 draws: the six panel models, T5-v1.1-base and Sentence-T5."""
    return d[d.m.isin(DIAG_ORDER)].reset_index(drop=True)


def collapsed_layers(res: pd.DataFrame) -> pd.DataFrame:
    """Panel model-layers with baseline test AUROC below the collapse cutoff."""
    b = res[(res.method == "baseline") & (res.aucroc < COLLAPSE_AUROC)]
    return b[["model", "layer"]].reset_index(drop=True)


def _band(df: pd.DataFrame, x: str) -> pd.DataFrame:
    return (df.groupby(["model", x])["aucroc"].agg(["median", "min", "max"])
            .reset_index().sort_values(["model", x]))


def zeroing_bands(sweep: pd.DataFrame, coll: pd.DataFrame,
                  ranking: str = ZERO_RANKING) -> Dict[str, pd.DataFrame]:
    """Per model, median/min/max over its collapsed layers of test AUROC against k, for the
    ranked zeroing and for the random control (seed mean first, then over layers)."""
    s = sweep.merge(coll, on=["model", "layer"])
    s = s[s.k <= K_MAX]
    ranked = s[s.ranking == ranking]
    rnd = (s[s.ranking == "random"].groupby(["model", "layer", "k"])["aucroc"].mean()
           .reset_index())
    return {"ranked": _band(ranked, "k"), "random": _band(rnd, "k")}


def components_band(h1: pd.DataFrame, coll: pd.DataFrame) -> pd.DataFrame:
    """Per model, median/min/max over its collapsed layers of test AUROC after removing the
    top D components (D = 0 is centering only)."""
    h = h1.merge(coll, on=["model", "layer"])
    h = h[h.variant.isin(["center", "abtt"]) & h.D.isin(H1_DS)]
    return _band(h, "D")


def token_band(tok: pd.DataFrame, res: pd.DataFrame, coll: pd.DataFrame) -> pd.DataFrame:
    """Per model, median/min/max over its collapsed layers of test AUROC after dropping the
    top m token types (ranking TOK_RANKING, carrier arm) before mean pooling. m = 0 is the
    uncorrected baseline, which the mean arm reproduces (e2 gate 1a)."""
    t = tok.merge(coll, on=["model", "layer"])
    t = t[(t.ranking == TOK_RANKING) & (t.kind == "carrier") & t.m.isin(TOK_MS)]
    base = (res[res.method == "baseline"].merge(coll, on=["model", "layer"])
            [["model", "layer", "aucroc"]].assign(m=0))
    return _band(pd.concat([base, t[["model", "layer", "m", "aucroc"]]], ignore_index=True),
                 "m")


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #

def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02, metadata={"CreationDate": None})


def depth_marks(n: int) -> Optional[List[int]]:
    """Point indices (layer - 1) that carry a marker in fig_depth: every layer of a 12-layer
    model; layer 1 and every DEPTH_MARK_EVERY-th layer of a deeper one, where a marker at every
    layer merges into a bar."""
    if n <= 12:
        return None
    return [i for i in range(n) if i == 0 or (i + 1) % DEPTH_MARK_EVERY == 0]


def _depth_panel(ax, s: pd.DataFrame, name: str, first: bool,
                 metric: DepthMetric = DEPTH_AUROC) -> None:
    """One model's panel of fig_depth: gray band (if ``metric.band``), ABTT solid with
    DEPTH_ABTT_MARKER, uncorrected dotted with DEPTH_UNCORR_MARKER, the uncorrected markers of
    the layers collapsed in verification filled red, the model's name as the title and "Layer"
    under the panel. ``first`` carries the y label and ticks."""
    c = DEPTH_COLOR
    n = int(s.layer.max())
    me = depth_marks(n)
    if metric.band:
        ax.axhspan(metric.ylim[0], COLLAPSE_AUROC, color=GRAY_BAND, lw=0, zorder=0)
    ax.plot(s.layer, s[metric.abtt], color=c, lw=1.2, ls="-", marker=DEPTH_ABTT_MARKER,
            markersize=DEPTH_ABTT_SIZE, markevery=me, markerfacecolor=c, markeredgecolor=c,
            markeredgewidth=0.5, zorder=3)
    unc = dict(marker=DEPTH_UNCORR_MARKER, markersize=DEPTH_UNCORR_SIZE,
               markeredgewidth=DEPTH_UNCORR_EDGE_LW)
    ax.plot(s.layer, s[metric.base], color=c, lw=1.2, ls=":", markevery=me,
            markerfacecolor=DEPTH_UNCORR_FACE, markeredgecolor=c, zorder=4, **unc)
    coll = s[s.aucroc_base < COLLAPSE_AUROC]
    ax.plot(coll.layer, coll[metric.base], ls="none", markerfacecolor=DIAG_COLLAPSED,
            markeredgecolor=DEPTH_COLLAPSED_EDGE, zorder=5, **unc)
    ax.set_xlim(0.3, n + 0.7)
    step = 4 if n <= 12 else 8
    ax.set_xticks([1] + list(range(step, n + 1, step)))
    ax.set_ylim(*metric.ylim)
    ax.set_yticks(list(metric.yticks))
    ax.set_title(name, pad=DEPTH_TITLE_PAD)
    ax.set_xlabel("Layer")
    ax.grid(True, axis="y", zorder=0)
    if first:
        ax.set_ylabel(metric.ylabel)
    else:
        ax.tick_params(labelleft=False)


def _depth_key(fig, axes, height_in: float) -> None:
    """The Uncorrected / ABTT key, one row, centered above the panels, with each condition's
    line style and marker. The red collapsed markers are a status of points, not a condition,
    so the caption explains them, not the key."""
    from matplotlib.lines import Line2D

    c = DEPTH_COLOR
    key = [Line2D([0], [0], color=c, ls=":", marker=DEPTH_UNCORR_MARKER,
                  markersize=DEPTH_UNCORR_SIZE + 0.4, markerfacecolor=DEPTH_UNCORR_FACE,
                  markeredgecolor=c, markeredgewidth=DEPTH_UNCORR_EDGE_LW, label="Uncorrected"),
           Line2D([0], [0], color=c, ls="-", marker=DEPTH_ABTT_MARKER,
                  markersize=DEPTH_ABTT_SIZE + 0.4, markerfacecolor=c, markeredgecolor=c,
                  markeredgewidth=0.5, label="ABTT")]
    x0, x1 = axes[0].get_position().x0, axes[-1].get_position().x1
    fig.legend(handles=key, loc="upper center", bbox_to_anchor=((x0 + x1) / 2,
                                                                1 - 0.005 / height_in),
               ncol=len(key), frameon=False, handlelength=1.6, handletextpad=0.4, columnspacing=1.4,
               borderaxespad=0.0, borderpad=0.0)


def fig_depth(d: pd.DataFrame, path: Path, metric: DepthMetric = DEPTH_AUROC) -> Dict[str, object]:
    """One row of six panels at text width, in PANEL order (LaTa, PhilTa, mT5-base | LaBSE,
    Qwen3-0.6B, KaLM-mini), with a gap of DEPTH_GAP panel widths between the third and the
    fourth (the pretrained-only and the embedding-trained encoders; no group text, the caption
    names the models). Each panel is titled with the model's name and labeled "Layer" below;
    "AUROC" once at the left. One neutral color for every model. The two conditions differ in
    line style and marker shape: ABTT solid with filled DEPTH_ABTT_MARKER, uncorrected dotted
    with DEPTH_UNCORR_MARKER (face DEPTH_UNCORR_FACE); the uncorrected markers of collapsed
    layers (below COLLAPSE_AUROC) are filled in Figure 2's red. The Uncorrected / ABTT key sits
    in one row above the panels, outside them, and the caption explains the red markers.

    ``metric`` picks what y shows: DEPTH_AUROC for Figure 1 (fig_depth.pdf), DEPTH_IDENT for
    the appendix figure of identification accuracy (fig_depth_ident.pdf, no gray band); the
    red markers are the layers collapsed in verification in both.

    Returns what was drawn, for the tests: the number of red markers, each panel's (ABTT,
    uncorrected, collapsed) marker shapes, the gaps between neighboring panels (figure
    fraction), the panel titles and x labels, the y label, the number of shaded bands, the key
    entries and any free text on the figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style(7, 7)
    K, T, P, B = DEPTH_KEY_IN, DEPTH_TITLE_IN, DEPTH_PANEL_IN, DEPTH_BOTTOM_IN
    H = K + T + P + B
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, H))
    gs = fig.add_gridspec(1, len(PANEL) + 1, width_ratios=[1, 1, 1, DEPTH_GAP, 1, 1, 1],
                          wspace=DEPTH_WSPACE, left=metric.left, right=DEPTH_RIGHT_FRAC,
                          bottom=B / H, top=(B + P) / H)
    axes = []
    for i, (mid, name, _t5, _c, _mk, _ls) in enumerate(PANEL):
        ax = fig.add_subplot(gs[0, i if i < 3 else i + 1], sharey=axes[0] if axes else None)
        _depth_panel(ax, d[d.model == mid], name, first=(i == 0), metric=metric)
        axes.append(ax)
    _depth_key(fig, axes, H)
    drawn = [ln for ax in axes for ln in ax.get_lines()]
    boxes = [ax.get_position() for ax in axes]
    out = {"collapsed_markers": sum(len(ln.get_xdata()) for ln in drawn
                                    if ln.get_markerfacecolor() == DIAG_COLLAPSED),
           "collapsed_y": sorted(float(y) for ln in drawn
                                 if ln.get_markerfacecolor() == DIAG_COLLAPSED
                                 for y in ln.get_ydata()),
           "panel_markers": [tuple(ln.get_marker() for ln in ax.get_lines()) for ax in axes],
           "gaps": [b.x0 - a.x1 for a, b in zip(boxes, boxes[1:])],
           "titles": [ax.get_title() for ax in axes],
           "panel_height_in": [b.height * H for b in boxes],
           "height_in": H,
           "xlabels": [ax.get_xlabel() for ax in axes],
           "ylabel": axes[0].get_ylabel(),
           "bands": sum(len(ax.patches) for ax in axes),
           "key": [t.get_text() for leg in fig.legends for t in leg.get_texts()],
           "key_markers": [h.get_marker() for leg in fig.legends for h in leg.legend_handles],
           "figure_texts": [t.get_text() for t in fig.texts]}
    _save(fig, path)
    plt.close(fig)
    return out


def fig_diagnostics(d: pd.DataFrame, path: Path, layout: str = "D") -> None:
    """(a) mean pairwise cosine, (b) top-PC share, against uncorrected test AUROC, one point per
    layer of the six panel models, T5-v1.1-base and Sentence-T5 (diagnostics_points).
    Marker shape is the model (DIAG_MARKER, as in fig_localize), color the layer's status:
    every marker filled, collapsed layers dark red, healthy layers gray, each with a thin dark
    edge so that overlapping shapes stay readable. No text, threshold line or label in the
    panels other than the gray band, as in the other two figures. Collapsed layers, and the
    healthy layers the text names (LaTa 1 and 12, mT5-base layer 4, T5-v1.1-base 1 and 12),
    are drawn on top of the healthy cloud.

    Two keys, both outside the panels: the model key (one filled dark marker per model, two
    rows of four: raw T5, embedding-trained) and the status key (Collapsed, Healthy). ``layout``
    places them (DIAG_LAYOUTS): "A" model key above, status key below; "B" both above; "C" both
    below; "D" status key above, model key below (the paper's figure). The panels keep the same
    size in every layout, and the figure grows to hold the keys."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    above, below = DIAG_LAYOUTS[layout]
    key_h = {"model": DIAG_MODEL_KEY_IN, "status": DIAG_STATUS_KEY_IN}

    def stack(keys: List[str]) -> float:
        return sum(key_h[k] + DIAG_KEY_GAP_IN for k in keys)

    top_in = DIAG_TOP_PAD_IN + stack(above)
    bottom_in = DIAG_XLAB_IN + stack(below)
    height = top_in + DIAG_PANEL_IN + bottom_in

    style(7, 7)
    d = diagnostics_points(d)
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN_WIDTH_IN, height), sharey=True)
    coll = d.aucroc < COLLAPSE_AUROC
    named = pd.Series([(m, int(l)) in DIAG_NAMED for m, l in zip(d.m, d.layer)], index=d.index)
    for ax, col, xl in ((axes[0], "mean_cos", "(a) Mean pairwise cosine"),
                        (axes[1], "pc1", "(b) Top-PC share")):
        ax.axhspan(0.45, COLLAPSE_AUROC, color=GRAY_BAND, lw=0, zorder=0)
        for rows, z in ((~coll & ~named, 3), (coll, 4), (named & ~coll, 5)):
            for m in DIAG_ORDER:
                p = d[rows & (d.m == m)]
                if p.empty:
                    continue
                mk, k = DIAG_MARKER[m]
                ax.scatter(p[col], p.aucroc, s=DIAG_S * k, marker=mk,
                           facecolors=DIAG_COLLAPSED if z == 4 else DIAG_HEALTHY,
                           edgecolors=DIAG_EDGE, linewidths=DIAG_EDGE_LW, zorder=z)
        ax.set_xlim(-0.03, 1.03)
        ax.set_xticks([0, 0.5, 1.0])
        ax.set_xticklabels(["0", "0.5", "1"])
        ax.set_xlabel(xl)
        ax.grid(True, zorder=0)
    axes[0].set_ylim(0.45, 1.0)
    axes[0].set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    axes[0].set_ylabel("Uncorrected AUROC")

    models = [Line2D([0], [0], ls="none", marker=DIAG_MARKER[m][0],
                     markersize=3.6 * DIAG_MARKER[m][1] ** 0.5, markerfacecolor=DIAG_KEY,
                     markeredgecolor="none", label=m)
              for m in DIAG_ORDER]
    ncol = 4  # matplotlib fills a legend column by column; reorder so the rows read in order
    rows = [models[i:i + ncol] for i in range(0, len(models), ncol)]
    models = [row[c] for c in range(ncol) for row in rows if c < len(row)]
    # rectangular swatches, so that the status key does not read as a model's square
    status = [Patch(facecolor=c, edgecolor=DIAG_EDGE, lw=DIAG_EDGE_LW, label=s)
              for c, s in ((DIAG_COLLAPSED, "Collapsed"), (DIAG_HEALTHY, "Healthy"))]
    keys = {
        "model": dict(handles=models, ncol=ncol, handletextpad=0.15, columnspacing=0.9,
                      labelspacing=0.2, handlelength=1.0),
        "status": dict(handles=status, ncol=2, handletextpad=0.3, columnspacing=1.5,
                       handlelength=1.1, handleheight=0.55),
    }
    x_mid = 0.53  # over the panels rather than the whole figure (the y label sits left)
    y = height - DIAG_TOP_PAD_IN  # top of the next key slot, in inches from the bottom
    for k in above:
        fig.legend(loc="upper center", bbox_to_anchor=(x_mid, y / height), frameon=False,
                   fontsize=7, borderaxespad=0.0, **keys[k])
        y -= key_h[k] + DIAG_KEY_GAP_IN
    y = bottom_in - DIAG_XLAB_IN - DIAG_KEY_GAP_IN
    for k in below:
        fig.legend(loc="upper center", bbox_to_anchor=(x_mid, y / height), frameon=False,
                   fontsize=7, borderaxespad=0.0, **keys[k])
        y -= key_h[k] + DIAG_KEY_GAP_IN
    fig.subplots_adjust(left=0.17, right=0.985, bottom=bottom_in / height,
                        top=1 - top_in / height, wspace=0.12)
    _save(fig, path)
    plt.close(fig)


def fig_localize(zb: Dict[str, pd.DataFrame], cb: pd.DataFrame, tb: pd.DataFrame, path: Path,
                 column: bool = False) -> None:
    """Three panels side by side at text width, or (``column``) stacked at column width:
    (a) the k largest coordinates zeroed (log axis), (b) the top D principal components
    removed, (c) the top m token types dropped (both evenly spaced ticks). One color per model
    (the models share a panel) and Figure 2's marker shape (DIAG_MARKER), solid lines, filled
    markers; the gray band below 0.70 as in Figures 1 and 2, y ticks every 0.1, horizontal
    grid only. Figure 2's panel labels: "(a) ..." is the x label, no titles. No text inside
    the panels: the key above the panels names the three models, and the caption explains the
    dashed line at 0.90 and the band. Random controls are not drawn (Appendix D)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullFormatter

    style(7, 7)
    if column:
        fig = plt.figure(figsize=(COLUMN_WIDTH_IN, LOCALIZE_COL_HEIGHT_IN))
        gs = fig.add_gridspec(3, 1, left=0.16, right=0.98, bottom=0.09, top=0.94,
                              hspace=0.62)
        axes = [fig.add_subplot(gs[i, 0]) for i in range(3)]
    else:
        fig = plt.figure(figsize=(TEXT_WIDTH_IN, LOCALIZE_HEIGHT_IN))
        gs = fig.add_gridspec(1, 3, width_ratios=[1.2, 1.0, 1.0], wspace=0.07, left=0.072,
                              right=0.992, bottom=0.27, top=0.855)
        axes = [fig.add_subplot(gs[0, 0])]
        axes += [fig.add_subplot(gs[0, i], sharey=axes[0]) for i in (1, 2)]
    axk, axd, axt = axes
    t5 = [m for m in PANEL if m[2]]
    xd = {D: i for i, D in enumerate(H1_DS)}
    xm = {m: i for i, m in enumerate(TOK_MS)}
    for mid, name, _t5, c, _mk, _ls in t5:
        mk, ms = line_marker(name)
        line = dict(color=c, lw=1.2, ls="-", marker=mk, markersize=ms, markeredgewidth=0.6,
                    zorder=4)
        r = zb["ranked"][zb["ranked"].model == mid]
        axk.fill_between(r.k, r["min"], r["max"], color=c, alpha=0.13, lw=0, zorder=2)
        axk.plot(r.k, r["median"], **line)
        for ax, band, col, xpos in ((axd, cb, "D", xd), (axt, tb, "m", xm)):
            b = band[band.model == mid]
            xs = [xpos[int(v)] for v in b[col]]
            ax.fill_between(xs, b["min"], b["max"], color=c, alpha=0.13, lw=0, zorder=2)
            ax.plot(xs, b["median"], **line)
    repair = dict(color="#777777", lw=0.7, ls=(0, (4, 2)))
    for i, ax in enumerate(axes):
        ax.axhspan(0.45, COLLAPSE_AUROC, color=GRAY_BAND, lw=0, zorder=0)
        # zorder above the grid (1.5), so that the dashes stay visible over the 0.9 grid line
        ax.axhline(REPAIR_AUROC, zorder=1.8, **repair)
        ax.grid(True, axis="y", zorder=0)
        ax.set_ylim(0.45, 1.0)
        ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        if column:
            ax.set_ylabel("AUROC")
        elif i:
            ax.tick_params(labelleft=False)
    axk.set_xscale("log")
    ticks = (1, 3, 10, 30, 100, 400)
    axk.set_xticks(ticks)
    axk.set_xticklabels([str(k) for k in ticks])
    axk.xaxis.set_minor_formatter(NullFormatter())
    axk.set_xlim(0.85, 470)
    axk.set_ylabel("AUROC")
    for ax, xpos in ((axd, xd), (axt, xm)):
        ax.set_xticks(list(xpos.values()))
        ax.set_xticklabels([str(v) for v in xpos])
        ax.set_xlim(-0.3, len(xpos) - 0.7)
    axk.set_xlabel("(a) Coordinates zeroed ($k$)")
    axd.set_xlabel("(b) Components removed ($D$)")
    axt.set_xlabel("(c) Token types dropped ($m$)")
    hs = [Line2D([0], [0], color=c, lw=1.2, ls="-", marker=line_marker(name, 3.2)[0],
                 markersize=line_marker(name, 3.2)[1], label=name)
          for _mid, name, _t5, c, _mk, _ls in t5]
    x_mid = (axk.get_position().x0 + axt.get_position().x1) / 2
    y_top = (axk if column else axt).get_position().y1
    fig.legend(handles=hs, loc="lower center", ncol=len(hs), frameon=False, fontsize=7,
               bbox_to_anchor=(x_mid, y_top + (0.012 if column else 0.015)),
               handlelength=2.2, columnspacing=1.6 if not column else 1.0, borderaxespad=0.0)
    path.parent.mkdir(parents=True, exist_ok=True)
    # a fixed page (no tight bbox), so that the PDF is exactly the text or column width and
    # LaTeX includes it at 1:1, like fig_depth
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)


# --------------------------------------------------------------------------- #

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", default="depth,depth_ident,diagnostics,localize")
    ap.add_argument("--fig_dir", type=Path, default=FIG_DIR)
    args = ap.parse_args(argv)
    which = set(args.only.split(","))
    res = pd.read_csv(RES_CSV)
    if "depth" in which:
        fig_depth(depth_data(res), args.fig_dir / "fig_depth.pdf")
        print(f"wrote {args.fig_dir / 'fig_depth.pdf'}")
    if "depth_ident" in which:
        fig_depth(depth_ident_data(res), args.fig_dir / "fig_depth_ident.pdf", DEPTH_IDENT)
        print(f"wrote {args.fig_dir / 'fig_depth_ident.pdf'}")
    if "diagnostics" in which:
        p2x2 = pd.read_csv(P2X2_CSV) if P2X2_CSV.exists() else None
        if p2x2 is None:
            print(f"note: {P2X2_CSV} missing; T5-v1.1-base and Sentence-T5 left out")
        fig_diagnostics(diagnostics_data(res, pd.read_csv(GEOM_CSV), p2x2),
                        args.fig_dir / "fig_diagnostics.pdf")
        print(f"wrote {args.fig_dir / 'fig_diagnostics.pdf'}")
    if "localize" in which:
        coll = collapsed_layers(res)
        zb = zeroing_bands(pd.read_csv(KSWEEP_CSV), coll)
        cb = components_band(pd.read_csv(H1_CSV), coll)
        tb = token_band(pd.read_csv(TOKABL_CSV), res, coll)
        fig_localize(zb, cb, tb, args.fig_dir / "fig_localize.pdf")
        print(f"wrote {args.fig_dir / 'fig_localize.pdf'}")
        fig_localize(zb, cb, tb, args.fig_dir / "fig_localize_col.pdf", column=True)
        print(f"wrote {args.fig_dir / 'fig_localize_col.pdf'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
