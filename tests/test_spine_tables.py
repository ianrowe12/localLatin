"""The spine tables (scripts/paper/reframe/spine_tables.py): T1 tab:models, T2 tab:predictions,
T3 tab:headline and the appendix tab:all_models.

The tables are regenerated from the committed CSVs and compared byte for byte with the
committed .tex files, and the numbers the captions and the prose rely on are pinned against
the CSVs. Tests that need ``runs/`` skip when it is absent.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "paper" / "reframe"))

import spine_tables as S  # noqa: E402

TABLES = REPO / "overleaf_drafts" / "tables"
NEEDED = [S.P2X2_CSV, S.D2_CSV, S.RES_CSV, S.GEO_CSV, S.KSWEEP_CSV, S.DABL_CSV, S.SPLIT3_CSV,
          S.TOKABL_CSV, S.AUDIT_CSV, S.CI_DIR / "headline_ci.csv", S.CI_DIR / "run_info.json",
          S.CI_DIR / "headline_ci_diffs.csv"]
needs_data = pytest.mark.skipif(not all((REPO / p).exists() for p in NEEDED),
                                reason="committed result CSVs not present")


def test_ranges():
    assert S._ranges([]) == "none"
    assert S._ranges([5]) == "5"
    assert S._ranges([2, 3, 4, 7, 9, 10]) == "2--4, 7, 9--10"


def test_interval_format():
    assert S._int(0.90958, 0.96277, "auroc") == "[.910,.963]"
    assert S._int(0.6838, 0.7582, "dir1") == "[68.4,75.8]"


@needs_data
@pytest.mark.parametrize("name", ["models_main.tex", "all_models.tex", "predictions.tex",
                                  "headline_main.tex"])
def test_tables_match_committed(name):
    out = S.render_all(REPO)
    assert (TABLES / name).read_text() == out[name]


@needs_data
def test_model_summary():
    summ = S.summarize(S.per_layer(REPO))
    assert list(summ.index) == list(S.ALL_MODELS)
    collapsing = {m for m in S.ALL_MODELS if summ.loc[m, "n_collapsed"] > 0}
    assert collapsing == {"LaTa", "PhilTa", "mT5-base", "T5-v1.1-base"}
    assert collapsing == {m for m in S.ALL_MODELS if S.MODELS[m][3] == "v11"}
    assert int(summ["n_collapsed"].sum()) == 36
    assert summ.loc[["LaTa", "PhilTa", "mT5-base"], "n_collapsed"].sum() == 26
    assert round(float(summ["pc1_min_collapsed"].min()), 3) == 0.764
    exp = {"LaTa": (0.496, 6), "PhilTa": (0.538, 10), "mT5-base": (0.654, 5),
           "T5-v1.1-base": (0.489, 2), "T5-base": (0.816, 11), "LaBERTa": (0.826, 1),
           "PhilBERTa": (0.883, 6), "LaBSE": (0.806, 1), "T5-efficient-base": (0.736, 11)}
    for m, (auc, layer) in exp.items():
        assert f"{summ.loc[m, 'auroc_min']:.3f}" == f"{auc:.3f}"
        assert summ.loc[m, "auroc_min_layer"] == layer
    assert summ.loc["Qwen3-0.6B", "n_layers"] == 28 and summ.loc["KaLM-mini", "n_layers"] == 24
    # D2: T5-efficient-base (original layout, C4 only) does not collapse and stays below 0.76
    assert len(S.ALL_MODELS) == 13
    assert summ.loc["T5-efficient-base", "n_collapsed"] == 0
    assert summ.loc["T5-efficient-base", "n_high_pc1"] == 0
    assert f"{summ.loc['T5-efficient-base', 'pc1_max']:.3f}" == "0.627"


@needs_data
def test_prediction_numbers():
    x = S.prediction_numbers(REPO)
    assert x["n_collapsed"] == 26
    assert x["zero_repaired"] == 0 and f"{x['zero_best']:.3f}" == "0.794"
    assert x["rand_repaired"] == 0 and x["rand_k10_shift"] < 0.001
    assert x["center_repaired"] == 0 and f"{x['center_median']:.3f}" == "0.503"
    assert round(100 * x["d1_share_median"]) == 45 and x["d1_share_80"] == 1
    assert x["d3_n_091"] == 26 and x["d3_min"] >= 0.91
    assert f"{x['removed_median']:.3f}" == "0.489" and f"{x['retained_median']:.3f}" == "0.977"
    assert x["removed_below"] == 26
    assert (x["lata_restored"], x["lata_n"]) == (10, 10)
    assert f"{x['lata_median']:.3f}" == "0.919" and f"{x['lata_ctrl_median']:.3f}" == "0.500"
    assert x["mt5_restored"] == 0 and x["mt5_max_m"] == 100
    assert x["len_n05"] == 0


@needs_data
def test_headline_spread_and_reference():
    ci = pd.read_csv(REPO / S.CI_DIR / "headline_ci.csv")
    x = S.headline_numbers(ci)
    assert x["dir1_Base_spread"] == 39.3 and x["dir1_ABTT_spread"] == 3.3
    assert (x["dir1_Base_min"], x["dir1_Base_max"]) == (46.6, 85.9)
    assert (x["dir1_ABTT_min"], x["dir1_ABTT_max"]) == (86.1, 89.4)
    assert x["lex_dir1"] == 56.3 and "lex_auroc" not in x  # BM25, identification only


@needs_data
def test_headline_layout_and_reference_comparison():
    """T3 holds identification accuracy only, uncorrected and ABTT, with no Gain column (the
    paired gain intervals are still checked to sit above zero), a rule between the
    pretrained-only and the embedding-trained encoders, and a Fine-tuned column with the
    uncorrected accuracy of the three fine-tuned encoders; no arrows, no Spread row. The lexical
    baseline, BM25, is a last row after a rule, its value under Uncorrected and dashes under ABTT
    and Fine-tuned; it is the paper's only lexical baseline."""
    assert not hasattr(S, "below_reference") and not hasattr(S, "BELOW")
    t3 = S.render_all(REPO)["headline_main.tex"]
    assert r"Model & Uncorrected & ABTT & Fine-tuned \\" in t3
    assert r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lccc@{}}" in t3
    assert r"\end{tabular*}" in t3 and r"\tabcolsep" not in t3
    assert r"LaTa & 72.1 & 86.1 & 81.6 \\" in t3
    assert r"mT5-base & 46.6 & 88.5 & -- \\" in t3
    assert r"Qwen3-0.6B & 80.3 & 89.4 & 90.8 \\" in t3
    assert r"KaLM-mini & 85.9 & 89.4 & 91.7 \\" in t3
    assert "Gain" not in t3 and r"\phantom" not in t3
    body = t3.split(r"\midrule", 1)[1].split(r"\bottomrule")[0]
    rows = [row for row in body.split(r"\\") if "&" in row]
    assert sum(row.count(" & -- ") for row in rows[:-1]) == 3  # PhilTa, mT5-base, LaBSE not fine-tuned
    assert all(row.count("&") == 3 for row in rows)
    assert rows[-1].strip().endswith("\n" + "BM25 & 56.3 & -- & --")
    assert t3.count("56.3") == 1 and "89.9" not in t3 and "n-gram" not in t3
    assert r"\multicolumn" not in t3 and r"\rlap" not in t3
    assert r"\scriptsize" not in t3 and "[" not in body
    assert t3.count(r"\midrule") == 3
    assert r"\downarrow" not in t3
    assert "Spread" not in t3
    caption = t3[t3.index(r"\caption{"):]
    assert "Test" not in caption and "test" not in caption
    assert caption.startswith(r"\caption{Identification accuracy (\%) of the six encoders when "
                              r"uncorrected, with ABTT, and fine-tuned without ABTT, each at its own "
                              r"train-selected layer. The last row is the BM25 baseline, and "
                              r"a dash marks a condition that we did not run. With ABTT, the six encoders "
                              r"differ by at most 3.3 points.}")


@needs_data
def test_headline_keeps_the_gain_guard():
    """T3 prints no Gain column, but rendering still stops if a paired gain interval does
    not sit above zero."""
    ci = pd.read_csv(REPO / S.CI_DIR / "headline_ci.csv")
    info = json.loads((REPO / S.CI_DIR / "run_info.json").read_text())
    diffs = pd.read_csv(REPO / S.CI_DIR / "headline_ci_diffs.csv")
    bad = diffs.copy()
    sel = ((bad["group"] == "abtt_minus_base") & (bad["label"] == "KaLM-mini")
           & (bad["task"] == "B") & (bad["metric"] == "dir1"))
    bad.loc[sel, "ci_lo"] = -1.0
    with pytest.raises(SystemExit, match="above zero"):
        S.render_headline(ci, info, diffs=bad)


@needs_data
@pytest.mark.parametrize("row, setting, value, ok", [
    ("KaLM-mini", "ABTT", 0.50, False),     # an ABTT cell at or below BM25
    ("LaTa", "Base", 0.50, False),          # an uncorrected cell other than mT5-base below BM25
    ("mT5-base", "Base", 0.40, True),       # mT5-base uncorrected may sit below BM25
    ("mT5-base", "ABTT", 0.50, False),      # but not with ABTT
])
def test_headline_keeps_the_baseline_guard(row, setting, value, ok):
    """Section 7.2 says that with ABTT all six encoders score above BM25, and so does every
    uncorrected encoder except mT5-base, so rendering stops if a cell breaks that."""
    ci = pd.read_csv(REPO / S.CI_DIR / "headline_ci.csv")
    info = json.loads((REPO / S.CI_DIR / "run_info.json").read_text())
    diffs = pd.read_csv(REPO / S.CI_DIR / "headline_ci_diffs.csv")
    bad = ci.copy()
    sel = ((bad["task"] == "B") & (bad["row"] == row) & (bad["setting"] == setting)
           & (bad["metric"] == "dir1"))
    bad.loc[sel, "estimate"] = value
    if ok:
        S.render_headline(bad, info, diffs)
    else:
        with pytest.raises(SystemExit, match="BM25"):
            S.render_headline(bad, info, diffs)


@needs_data
def test_headline_needs_three_fine_tuned_encoders():
    """The caption says three fine-tuned encoders: rendering stops if headline_ci.csv has
    another number of fine-tuned uncorrected identification rows for the panel."""
    ci = pd.read_csv(REPO / S.CI_DIR / "headline_ci.csv")
    info = json.loads((REPO / S.CI_DIR / "run_info.json").read_text())
    diffs = pd.read_csv(REPO / S.CI_DIR / "headline_ci_diffs.csv")
    S.render_headline(ci, info, diffs)
    dropped = ci[~((ci["row"] == "LaTa (fine-tuned)") & (ci["setting"] == "Base"))]
    with pytest.raises(SystemExit, match="three fine-tuned"):
        S.render_headline(dropped, info, diffs)


@needs_data
def test_sources_must_agree(tmp_path):
    for p in (S.P2X2_CSV, S.D2_CSV, S.RES_CSV, S.GEO_CSV):
        (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO / p, tmp_path / p)
    S.per_layer(tmp_path)  # unchanged copies agree
    p2 = pd.read_csv(tmp_path / S.P2X2_CSV)
    p2.loc[(p2["model"] == "LaTa") & (p2["layer"] == 6), "aucroc"] += 1e-4
    p2.to_csv(tmp_path / S.P2X2_CSV, index=False)
    with pytest.raises(SystemExit, match="disagree"):
        S.per_layer(tmp_path)


@needs_data
def test_high_share_column_uses_the_collapse_floor():
    """One top-PC threshold in the paper (0.76): every collapsed layer reaches it, and the
    appendix column counts the layers at or above it, so the non-collapsed high-share layers
    (mT5-base layer 4, Sentence-T5) show up as the gap between the two columns."""
    assert S.HIGH_PC1 == 0.76
    summ = S.summarize(S.per_layer(REPO))
    assert float(summ["pc1_min_collapsed"].min()) >= S.HIGH_PC1
    assert summ.loc["mT5-base", "high_pc1_layers"] == "4--11"
    assert summ.loc["Sentence-T5", "high_pc1_layers"] == "2--9"
    assert summ.loc["Sentence-T5", "n_collapsed"] == 0
    tex = (TABLES / "all_models.tex").read_text()
    assert r"top-PC share\\$\ge$ 0.76" in tex and "0.6 " not in tex and "0.6." not in tex
    for name in ("models_main.tex", "all_models.tex", "predictions.tex", "headline_main.tex"):
        text = (TABLES / name).read_text()
        assert "centred" not in text and "Centre" not in text, name


@needs_data
def test_main_text_layout_of_t2_and_t3():
    """T2 is a one-column table that keeps all its numbers. T3 is a one-column table of
    identification accuracy at full column width that prints no gain interval; its last row is
    the BM25 baseline."""
    out = S.render_all(REPO)
    t2 = out["predictions.tex"]
    assert r"\begin{table}[t]" in t2 and "table*" not in t2 and r"\textwidth" not in t2
    for num in ("0.794", "0.0004", "400", "0.503", "0.541", "45\\%", "1/26", "0.914",
                "0.934", "0.978", "0.489", "0.977", "11\\%", "10/10", "0.919", "0.500",
                "0/7", "0.748", "0.44"):
        assert num in t2, num
    assert t2.count(r"\textbf{failed}") == 4
    t3 = out["headline_main.tex"]
    assert r"\begin{table}[t]" in t3 and "table*" not in t3
    assert r"\scriptsize" not in t3 and "BM25 & 56.3" in t3
    assert "Task" not in t3 and "$n$-gram" not in t3 and "Verification" not in t3
