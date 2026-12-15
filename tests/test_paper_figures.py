"""Guards for scripts/paper/reframe/paper_figures.py (main-text figures F1-F3).

Synthetic frames for the data functions, plus the committed result CSVs when they are
checked out: the numbers the paper quotes from each figure must be what the figure plots.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "paper" / "reframe"))

import paper_figures as pf  # noqa: E402


def _res(rows):
    return pd.DataFrame(rows, columns=["model", "layer", "method", "aucroc"])


def test_collapsed_layers_uses_baseline_below_cutoff():
    res = _res([("bowphs/LaTa", 1, "baseline", 0.93), ("bowphs/LaTa", 2, "baseline", 0.55),
                ("bowphs/LaTa", 2, "abtt_optimal", 0.97), ("bowphs/LaTa", 3, "baseline", 0.70)])
    c = pf.collapsed_layers(res)
    assert c.to_dict("records") == [{"model": "bowphs/LaTa", "layer": 2}]


def test_depth_data_pairs_baseline_and_abtt():
    res = _res([("bowphs/LaTa", 1, "baseline", 0.9), ("bowphs/LaTa", 1, "abtt_optimal", 0.97),
                ("x/other", 1, "baseline", 0.5), ("x/other", 1, "abtt_optimal", 0.6)])
    d = pf.depth_data(res)
    assert len(d) == 1 and d.m.iloc[0] == "LaTa"
    assert d.aucroc_base.iloc[0] == 0.9 and d.aucroc_abtt.iloc[0] == 0.97


def test_zeroing_bands_seed_mean_then_layer_band():
    coll = pd.DataFrame({"model": ["m", "m"], "layer": [1, 2]})
    rows = []
    for layer, base in ((1, 0.5), (2, 0.6)):
        rows.append(("m", layer, "mean_abs", -1, 10, base + 0.1))
        rows.append(("m", layer, "random", 0, 10, base))
        rows.append(("m", layer, "random", 1, 10, base + 0.02))
        rows.append(("m", layer, "mean_abs", -1, 500, 0.99))  # beyond K_MAX, dropped
    sweep = pd.DataFrame(rows, columns=["model", "layer", "ranking", "seed", "k", "aucroc"])
    zb = pf.zeroing_bands(sweep, coll)
    r = zb["ranked"]
    assert list(r.k) == [10]
    assert r["min"].iloc[0] == pytest.approx(0.6) and r["max"].iloc[0] == pytest.approx(0.7)
    q = zb["random"]
    assert q["min"].iloc[0] == pytest.approx(0.51) and q["max"].iloc[0] == pytest.approx(0.61)


def test_marker_shapes_distinct_where_models_share_a_panel():
    """Figures 2 and 3, where models share a panel, give each model its own shape, the same in
    both (DIAG_MARKER, which PANEL's marker column matches). Figure 1 gives every model its own
    titled panel, so its shapes tell the two conditions apart: two different shapes."""
    shapes = [shape for shape, _k in pf.DIAG_MARKER.values()]
    assert len(set(shapes)) == len(shapes)
    for _mid, name, _t5, _c, mk, _ls in pf.PANEL:
        assert pf.line_marker(name)[0] == pf.DIAG_MARKER[name][0] == mk, name
    assert pf.DEPTH_ABTT_MARKER != pf.DEPTH_UNCORR_MARKER


def test_depth_marks_thin_deep_models_only():
    assert pf.depth_marks(12) is None  # every layer
    assert pf.depth_marks(24) == [0, 3, 7, 11, 15, 19, 23]  # layers 1, 4, 8, ..., 24
    assert pf.depth_marks(28)[-1] == 27  # the last layer of Qwen3-0.6B keeps its marker


def test_components_band_keeps_center_and_grid():
    coll = pd.DataFrame({"model": ["m"], "layer": [1]})
    h1 = pd.DataFrame({"model": ["m"] * 4, "layer": [1] * 4,
                       "variant": ["raw", "center", "abtt", "abtt"], "D": [-1, 0, 3, 15],
                       "aucroc": [0.5, 0.49, 0.95, 0.97]})
    b = pf.components_band(h1, coll)
    assert list(b.D) == [0, 3]


# ---- the committed CSVs: numbers quoted in the paper ----------------------------------

def _need(*paths):
    for p in paths:
        if not (REPO_ROOT / p).exists():
            pytest.skip(f"{p} not checked out")


@pytest.fixture
def res(monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    _need(pf.RES_CSV)
    return pd.read_csv(pf.RES_CSV)


def test_real_depth_band(res):
    d = pf.depth_data(res)
    assert len(d) == 100
    assert round(d.aucroc_abtt.min(), 3) == 0.962 and round(d.aucroc_abtt.max(), 3) == 0.987


def test_real_depth_figure_marks_every_collapsed_layer_red(res, tmp_path):
    """Figure 1 fills one red marker per collapsed layer of the six main models, derived from
    the data. ABTT and uncorrected have different marker shapes, the same pair in every panel,
    and the red markers are uncorrected markers."""
    matplotlib = pytest.importorskip("matplotlib")
    d = pf.depth_data(res)
    expected = int((d.aucroc_base < pf.COLLAPSE_AUROC).sum())
    coll = pf.collapsed_layers(res)
    assert expected == int(coll.model.isin(pf.DISP).sum())
    with matplotlib.rc_context():
        drawn = pf.fig_depth(d, tmp_path / "fig_depth.pdf")
    assert drawn["collapsed_markers"] == expected
    pair = (pf.DEPTH_ABTT_MARKER, pf.DEPTH_UNCORR_MARKER, pf.DEPTH_UNCORR_MARKER)
    assert pair[0] != pair[1]
    assert drawn["panel_markers"] == [pair] * len(pf.PANEL)
    assert drawn["key_markers"] == [pf.DEPTH_UNCORR_MARKER, pf.DEPTH_ABTT_MARKER]


def test_real_depth_figure_is_one_row_of_titled_panels(res, tmp_path):
    """Figure 1 is one row of the six main models in PANEL order, each titled with its name and
    labeled "Layer", with a wider gap between the third and fourth panel (the two groups) than
    between the others; the key holds the two conditions only (the caption explains the red
    markers), and no group labels or other free text sit on the figure."""
    matplotlib = pytest.importorskip("matplotlib")
    d = pf.depth_data(res)
    with matplotlib.rc_context():
        drawn = pf.fig_depth(d, tmp_path / "fig_depth.pdf")
    assert drawn["titles"] == [name for _id, name, *_ in pf.PANEL]
    assert drawn["xlabels"] == ["Layer"] * len(pf.PANEL)
    assert drawn["key"] == ["Uncorrected", "ABTT"]
    assert drawn["figure_texts"] == []
    gaps = drawn["gaps"]
    assert len(gaps) == len(pf.PANEL) - 1
    others = gaps[:2] + gaps[3:]
    assert max(others) - min(others) < 1e-9 and gaps[2] > 2 * max(others)


def test_depth_title_pad_keeps_panel_height(res, tmp_path):
    """The model names stand DEPTH_TITLE_PAD (5 pt) off the panel frame, and
    the title row grows by the extra pad so the panels keep DEPTH_PANEL_IN."""
    matplotlib = pytest.importorskip("matplotlib")
    assert pf.DEPTH_TITLE_PAD == 5
    assert abs(pf.DEPTH_TITLE_IN - (0.17 + 3 / 72)) < 1e-12
    d = pf.depth_data(res)
    with matplotlib.rc_context():
        drawn = pf.fig_depth(d, tmp_path / "fig_depth.pdf")
    assert all(abs(h - pf.DEPTH_PANEL_IN) < 1e-9 for h in drawn["panel_height_in"])
    assert abs(drawn["height_in"] - (pf.DEPTH_KEY_IN + pf.DEPTH_TITLE_IN + pf.DEPTH_PANEL_IN
                                      + pf.DEPTH_BOTTOM_IN)) < 1e-12


def test_real_depth_ident_figure(res, tmp_path):
    """Appendix figure: Figure 1's row with identification accuracy (%) on y. The same
    six titled panels, "Layer" under each, the same key and marker pair, no gray band and no
    free text; the 26 red markers are the layers collapsed in verification, at 29.7 to 39.4,
    and ABTT lifts those layers to 75.6 or more (Section 7.1 and the caption)."""
    matplotlib = pytest.importorskip("matplotlib")
    d = pf.depth_ident_data(res)
    assert len(d) == 100
    assert set(res[res.method.isin(["baseline", "abtt_optimal"])].pooling) == {"mean"}
    coll = d[d.aucroc_base < pf.COLLAPSE_AUROC]
    assert len(coll) == 26
    assert (round(coll.ident_base.min(), 1), round(coll.ident_base.max(), 1)) == (29.7, 39.4)
    assert round(coll.ident_abtt.min(), 1) == 75.6
    with matplotlib.rc_context():
        drawn = pf.fig_depth(d, tmp_path / "fig_depth_ident.pdf", pf.DEPTH_IDENT)
    assert drawn["collapsed_markers"] == 26
    assert drawn["collapsed_y"] == sorted(coll.ident_base.tolist())
    assert drawn["titles"] == [name for _id, name, *_ in pf.PANEL]
    assert drawn["xlabels"] == ["Layer"] * len(pf.PANEL)
    assert drawn["ylabel"].replace("\n", " ") == "Identification accuracy (%)"
    assert drawn["key"] == ["Uncorrected", "ABTT"]
    assert drawn["key_markers"] == [pf.DEPTH_UNCORR_MARKER, pf.DEPTH_ABTT_MARKER]
    pair = (pf.DEPTH_ABTT_MARKER, pf.DEPTH_UNCORR_MARKER, pf.DEPTH_UNCORR_MARKER)
    assert drawn["panel_markers"] == [pair] * len(pf.PANEL)
    assert drawn["bands"] == 0 and drawn["figure_texts"] == []
    lo, hi = pf.DEPTH_IDENT.ylim
    assert lo < d[["ident_base", "ident_abtt"]].min().min()
    assert d[["ident_base", "ident_abtt"]].max().max() < hi
    # Figure 1 still draws its band in every panel
    with matplotlib.rc_context():
        f1 = pf.fig_depth(pf.depth_data(res), tmp_path / "fig_depth.pdf")
    assert f1["bands"] == len(pf.PANEL) and f1["ylabel"] == "AUROC"


def test_real_collapsed_count(res):
    c = pf.collapsed_layers(res)
    assert len(c) == 26
    assert c.groupby("model").size().to_dict() == {
        "bowphs/LaTa": 10, "bowphs/PhilTa": 9, "google/mt5-base": 7}


def test_real_localize_numbers(res):
    _need(pf.KSWEEP_CSV, pf.H1_CSV)
    coll = pf.collapsed_layers(res)
    zb = pf.zeroing_bands(pd.read_csv(pf.KSWEEP_CSV), coll)
    r = zb["ranked"]
    assert round(r[r.k <= 10]["max"].max(), 2) == 0.79  # best AUROC with ten zeroed
    assert r[r.k <= 10]["max"].max() < pf.REPAIR_AUROC  # none repaired
    cb = pf.components_band(pd.read_csv(pf.H1_CSV), coll)
    assert cb[cb.D == 3]["min"].min() >= 0.91  # three components: every layer >= 0.91
    # Figure 3 caption: "From D=3 every layer passes 0.90"
    assert cb[cb.D >= 3]["min"].min() >= pf.REPAIR_AUROC
    assert cb[cb.D == 2]["min"].min() < pf.REPAIR_AUROC


def test_token_band_prepends_uncorrected_and_keeps_carriers():
    coll = pd.DataFrame({"model": ["m"], "layer": [1]})
    res = _res([("m", 1, "baseline", 0.5), ("m", 2, "baseline", 0.9)])
    tok = pd.DataFrame({"model": ["m"] * 4, "layer": [1] * 4,
                        "ranking": ["pc123", "pc123", "pc1", "pc123"],
                        "kind": ["carrier", "control_mass", "carrier", "carrier"],
                        "m": [3, 3, 3, 1000], "aucroc": [0.92, 0.5, 0.7, 0.99]})
    b = pf.token_band(tok, res, coll)
    assert list(b.m) == [0, 3]
    assert list(b["median"]) == [0.5, 0.92]


def test_real_token_numbers(res):
    """Section 6: LaTa m=3 restores all 10 (median 0.919), PhilTa needs m=30 for all 9,
    mT5-base stays below 0.90 up to m=100 (best 0.748)."""
    _need(pf.TOKABL_CSV)
    coll = pf.collapsed_layers(res)
    tb = pf.token_band(pd.read_csv(pf.TOKABL_CSV), res, coll).set_index(["model", "m"])
    assert round(tb.loc[("bowphs/LaTa", 3), "median"], 3) == 0.919
    assert tb.loc[("bowphs/LaTa", 3), "min"] >= pf.REPAIR_AUROC
    assert tb.loc[("bowphs/PhilTa", 10), "min"] < pf.REPAIR_AUROC
    assert tb.loc[("bowphs/PhilTa", 30), "min"] >= pf.REPAIR_AUROC
    mt = tb.loc["google/mt5-base"]
    assert round(mt["max"].max(), 3) == 0.748 and mt["max"].max() < pf.REPAIR_AUROC


FIG_ONLY = {"fig_depth.pdf": "depth", "fig_depth_ident.pdf": "depth_ident",
            "fig_diagnostics.pdf": "diagnostics",
            "fig_localize.pdf": "localize", "fig_localize_col.pdf": "localize"}


@pytest.mark.parametrize("name", list(FIG_ONLY))
def test_figures_regenerate_byte_identically(res, tmp_path, name):
    """The committed main-text figures are what the generator draws from the committed CSVs."""
    matplotlib = pytest.importorskip("matplotlib")
    _need(pf.KSWEEP_CSV, pf.H1_CSV, pf.TOKABL_CSV, pf.GEOM_CSV, pf.P2X2_CSV)
    committed = REPO_ROOT / "overleaf_drafts" / "figures" / name
    if not committed.exists():
        pytest.skip(f"{name} not checked out")
    # style() sets global rcParams; restore them so later figure tests see the defaults
    with matplotlib.rc_context():
        pf.main(["--only", FIG_ONLY[name], "--fig_dir", str(tmp_path)])
    assert (tmp_path / name).read_bytes() == committed.read_bytes(), name


def test_real_diagnostics_ranges(res):
    _need(pf.GEOM_CSV, pf.P2X2_CSV)
    d = pf.diagnostics_data(res, pd.read_csv(pf.GEOM_CSV), pd.read_csv(pf.P2X2_CSV))
    # 100 panel layers + 12 each of T5-v1.1-base and Sentence-T5 (T5-base dropped)
    assert len(d) == 124
    assert set(d.m) == set(pf.DISP.values()) | {"T5-v1.1-base", "Sentence-T5"}
    healthy = d[d.aucroc >= pf.COLLAPSE_AUROC]
    assert len(healthy) == 88
    # Figure 2 draws all of them: 124 points, 88 healthy
    drawn = pf.diagnostics_points(d)
    assert len(drawn) == 124 and set(drawn.m) == set(pf.DIAG_ORDER) == set(d.m)
    assert (drawn.aucroc >= pf.COLLAPSE_AUROC).sum() == 88
    # the one healthy layer of the main models at or past a top-PC share of 0.76 (Sec. 4.2;
    # no line in the figure)
    main_healthy = healthy[healthy.m.isin(pf.DISP.values())]
    past = main_healthy[main_healthy.pc1 >= pf.TOP_PC_CUT]
    assert past[["m", "layer"]].to_dict("records") == [{"m": "mT5-base", "layer": 4}]
    assert (round(past.pc1.iloc[0], 3), round(past.aucroc.iloc[0], 3)) == (0.893, 0.799)
    # Sentence-T5: at or past 0.76 on layers 2 to 9 (shares 0.77 to 0.94), never collapsed
    st5 = d[d.m == "Sentence-T5"]
    assert (st5.aucroc >= pf.COLLAPSE_AUROC).all()
    assert sorted(st5[st5.pc1 >= pf.TOP_PC_CUT].layer) == list(range(2, 10))
    st5_hi = st5[st5.pc1 >= pf.TOP_PC_CUT].pc1
    assert (round(st5_hi.min(), 2), round(st5_hi.max(), 2)) == (0.77, 0.94)
    panel_coll = d[d.m.isin(pf.T5_COLLAPSING) & (d.aucroc < pf.COLLAPSE_AUROC)]
    assert round(panel_coll.pc1.min(), 2) == 0.76
    assert (round(panel_coll.mean_cos.min(), 2), round(panel_coll.mean_cos.max(), 2)) == (0.22, 0.58)
    emb = d[d.m.isin(["LaBSE", "Qwen3-0.6B", "KaLM-mini"])]
    # 0.5855 to 0.9737: "0.59-0.97" at two decimals (the spine draft said 0.58)
    assert (round(emb.mean_cos.min(), 3), round(emb.mean_cos.max(), 3)) == (0.585, 0.974)
    v11 = d[(d.m == "T5-v1.1-base") & (d.aucroc < pf.COLLAPSE_AUROC)]
    assert len(v11) == 10
    assert (round(v11.mean_cos.min(), 2), round(v11.mean_cos.max(), 2)) == (0.87, 0.96)
    assert v11.pc1.min() >= pf.TOP_PC_CUT
    # its two healthy layers, drawn on top of the cloud in panel (a)
    assert sorted(d[(d.m == "T5-v1.1-base") & (d.aucroc >= pf.COLLAPSE_AUROC)].layer) == [1, 12]
    assert {("T5-v1.1-base", 1), ("T5-v1.1-base", 12)} <= pf.DIAG_NAMED


def test_figure_colors():
    """Figures 1, 2, 6 and 7 use one neutral navy, Figure 2's healthy markers
    a lighter navy, and the dark red for collapsed layers."""
    assert pf.DEPTH_COLOR == "#1F3A5F"
    assert pf.DIAG_KEY == pf.DEPTH_COLOR
    assert pf.DIAG_HEALTHY == "#5F7FA8"
    assert pf.DIAG_COLLAPSED == "#A3123A" == pf.DEPTH_COLLAPSED_EDGE
    assert pf.GRAY_BAND == "#f2f2f2"
    assert [c for *_, c, _mk, _ls in pf.PANEL][:3] == ["#0072B2", "#E69F00", "#009E73"]
