"""Shape guards for the two paper table generators changed by #118 and #120.

Neither test looks at a real number. What they pin is the layout the two issues
asked for, because that is what silently regresses when a generator is edited
later: the reference block under the headline tables (#118), and the absence of
``base -> ABTT`` arrow cells in the main attribution table (#120).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "resubmit"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "ig"))

import build_headline_tables as bht  # noqa: E402
import build_main_attribution_artifacts as bmaa  # noqa: E402
import attribution_run_of_record as aror  # noqa: E402
import package_attribution_sweep_appendix as pasa  # noqa: E402


def _results_frame() -> pd.DataFrame:
    """Two layers per (model, method) so the train-selected layer is a real choice."""
    rows = []
    for model_id, _ in bht.MODELS:
        for method, _ in bht.METHODS:
            for layer, train, test in ((1, 0.60, 0.61), (2, 0.90, 0.91)):
                rows.append(
                    {
                        "model": model_id,
                        "repr": "hidden",
                        "method": method,
                        "layer": layer,
                        "aucroc": test,
                        "gap": test / 2,
                        "overall_assignment_acc": test,
                        "dir_acc_at_1": test - 0.01,
                        "train_aucroc": train,
                        "train_dir_acc_at_1": train,
                        "n_test": 858,
                        "n_existing": 535,
                    }
                )
    return pd.DataFrame(rows)


def _lexical_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "model": key,
                "aucroc": 0.9,
                "gap": 0.4,
                "overall_assignment_acc": 0.8,
                "dir_acc_at_1": 0.7,
            }
            for key, _ in bht.LEXICAL_SYSTEMS
        ]
    )


FT_LATA = "LaTa (fine-tuned)"
FT_QWEN = "Qwen3-0.6B (fine-tuned)"
FT_KALM = "KaLM-mini (fine-tuned)"


def _finetune_frame(*labels: str, assignment: float = 0.83,
                    dir_acc: float = 0.81) -> pd.DataFrame:
    """One ceiling per label, each with its baseline and ABTT row."""
    rows = []
    for label in labels or (FT_LATA,):
        for csv_label, method in bht.finetune_variants(label):
            rows.append(
                {
                    "system": csv_label,
                    "method": method,
                    "taskA_layer": 12,
                    "taskA_aucroc": 0.98,
                    "taskA_cosine_gap": 0.38,
                    "taskB_layer": 12,
                    "taskB_assignment_acc": assignment,
                    "taskB_dir_acc_at_1": dir_acc,
                }
            )
    return pd.DataFrame(rows)


def _render_task_a(lexical: pd.DataFrame | None = None) -> str:
    """The paper's default has no lexical rows (issue #197); pass a frame for
    the opt-in rebuttal variant."""
    results = _results_frame()
    best = bht.best_rows(results, "hidden", "train_aucroc")
    return bht.render_table(
        best,
        left_banner="Task A AUROC",
        right_banner="Task A cosine gap",
        left_col="aucroc",
        right_col="gap",
        fmt=".3f",
        scale=1.0,
        caption=bht.task_a_caption(best, lexical, _finetune_frame(), []),
        label="tab:taskA_headline",
        reference_lines=bht.reference_rows(
            lexical,
            _finetune_frame(),
            lexical_left_col="aucroc",
            lexical_right_col="gap",
            finetune_left_col="taskA_aucroc",
            finetune_right_col="taskA_cosine_gap",
            fmt=".3f",
            scale=1.0,
        ),
    )


def test_reference_block_sits_below_the_six_model_rows():
    tex = _render_task_a()
    lines = tex.splitlines()
    model_row = next(i for i, line in enumerate(lines) if line.startswith("KaLM-mini &"))
    ceiling_row = next(
        i for i, line in enumerate(lines) if line.startswith(FT_LATA)
    )
    assert model_row < ceiling_row


LEXICAL_TERMS = ("TF-IDF", "BM25", "Levenshtein", "lexical", "surface", "string")


def test_lexical_rows_and_clauses_are_off_by_default():
    """Issue #197: the paper carries no lexical baseline, in rows or caption."""
    tex = _render_task_a()
    for term in LEXICAL_TERMS:
        assert term not in tex, term
    # The reference block is still there and still holds the ceiling.
    assert r"\midrule" in tex
    assert any(
        line.startswith(FT_LATA + " &") for line in tex.splitlines()
    )


def test_lexical_rows_span_their_metric_block_when_opted_in():
    tex = _render_task_a(_lexical_frame())
    row = next(
        line for line in tex.splitlines() if line.startswith("TF-IDF char 3--5 &")
    )
    # One value per metric block, not one per post-processing setting.
    assert row.count(r"\multicolumn{4}{c}") == 2
    caption = tex[tex.index(r"\caption{") :]
    # The rebuttal variant keeps the framing constraint of issues #119 and #176.
    assert "not offered as retrievers that beat surface overlap" in caption
    assert "The zero-shot rows diagnose where the retrieval signal sits" in caption
    # The fine-tune clause opens with an acronym; it must not be lowercased
    # when it follows the lexical clause (review of PR #200).
    assert "and ABTT moves the fine-tuned encoder's AUROC" in caption


def test_finetune_row_leaves_the_sif_columns_empty():
    tex = _render_task_a()
    row = next(
        line for line in tex.splitlines() if line.startswith(FT_LATA + " &")
    )
    cells = [cell.strip() for cell in row.rstrip("\\ ").split("&")]
    # Model, then Base SIF ABTT SIF+ABTT twice.
    assert len(cells) == 9
    assert cells[2] == "--" and cells[4] == "--"
    assert cells[6] == "--" and cells[8] == "--"


@pytest.mark.parametrize("lexical", [None, _lexical_frame()], ids=["paper", "rebuttal"])
def test_caption_never_says_leads_or_reaches(lexical):
    # Issue #176: the comparison sentence is derived from the cells, and a
    # single-seed difference inside the seed spread is never a lead. Issue
    # #197 removed the comparison from the paper; the guard stays for the
    # fine-tuning clause and for the opt-in variant.
    tex = _render_task_a(lexical)
    caption = tex[tex.index(r"\caption{") :]
    assert "leads" not in caption and "reaches" not in caption
    assert "a ceiling at this training budget" in caption


def test_level_word_only_calls_a_lead_outside_the_seed_spread():
    assert bht.level_word(0.1, 1.0) == "level with"
    assert bht.level_word(-0.9, 1.0) == "level with"
    assert bht.level_word(1.5, 1.0) == "above"
    assert bht.level_word(-1.5, 1.0) == "below"


def test_task_b_comparison_states_the_ceiling_as_a_finding():
    results = _results_frame()
    best = bht.best_rows(results, "hidden", "train_dir_acc_at_1")
    # Fixture: ABTT cells at 0.91 assignment / 0.90 dir@1; lexical 0.80 / 0.70;
    # fine-tuned + ABTT 0.83 / 0.81, so below every zero-shot ABTT cell.
    sentence = bht.task_b_comparison(best, None, _finetune_frame())
    assert sentence.startswith("The fine-tuned encoder with ABTT (83.0 and 81.0)")
    assert "is below every zero-shot ABTT cell" in sentence
    assert "TF-IDF" not in sentence
    rebuttal = bht.task_b_comparison(best, _lexical_frame(), _finetune_frame())
    assert "TF-IDF char 3--5 is below the best zero-shot ABTT cell (80.0 against 91.0" in rebuttal
    assert "is below every zero-shot ABTT cell" in rebuttal


def test_task_b_lexical_row_inside_the_seed_spread_is_level():
    """A lexical row a fraction of a point above the best zero-shot ABTT cell
    is 'level with' it (seed spread up to 1.0; the #233 bootstrap agrees)."""
    best = bht.best_rows(_results_frame(), "hidden", "train_dir_acc_at_1")
    lexical = _lexical_frame().assign(overall_assignment_acc=0.915, dir_acc_at_1=0.905)
    sentence = bht.task_b_comparison(best, lexical, _finetune_frame())
    assert sentence.startswith("TF-IDF char 3--5 is level with the best zero-shot ABTT cell")


def test_task_a_comparison_covers_the_finetuned_row_alone_by_default():
    results = _results_frame()
    best = bht.best_rows(results, "hidden", "train_aucroc")
    sentence = bht.task_a_comparison(best, None, _finetune_frame())
    assert sentence.startswith("ABTT moves the fine-tuned encoder's AUROC")
    assert "TF-IDF" not in sentence


def test_both_headline_captions_share_the_finetune_pairs_clause():
    """Function level: given the same ``facts``, both caption builders emit the
    same pairs clause. The call site that once dropped ``facts`` on the Task B
    call is covered by ``test_main_writes_the_pairs_clause_into_both_headline_captions``."""
    results = _results_frame()
    finetune = _finetune_frame()
    best_a = bht.best_rows(results, "hidden", "train_aucroc")
    best_b = bht.best_rows(results, "hidden", "train_dir_acc_at_1")
    for facts in (
        [],
        [{"n_fit_pairs": 499, "n_all_train_pairs": 565, "n_dev_dirs": 28}],
    ):
        clause = bht.finetune_pairs_clause(facts)
        cap_a = bht.task_a_caption(best_a, None, finetune, facts)
        cap_b = bht.task_b_caption(results, best_b, None, finetune, facts)
        assert clause in cap_a and clause in cap_b
        assert "a ceiling at this training budget" in cap_a
        assert "a ceiling at this training budget" in cap_b
    assert "499 of the 565 positive train pairs (a 28-directory dev carve" in cap_b
    assert "left by a directory-level dev carve" not in cap_b


def test_main_writes_the_pairs_clause_into_both_headline_captions(tmp_path, monkeypatch):
    """Issue #185 review: ``main()`` once passed ``facts`` only on the Task A
    call, so the committed Task B caption printed the number-free fallback
    while the caption function itself was correct. This drives ``main()`` end
    to end and reads the clause back out of both written files."""
    _results_frame().to_csv(tmp_path / "r.csv", index=False)
    _finetune_frame().to_csv(tmp_path / "f.csv", index=False)
    facts = {"n_fit_pairs": 499, "n_all_train_pairs": 565, "n_dev_dirs": 28}
    (tmp_path / "run_info.json").write_text(json.dumps({"caption_facts": facts}))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_headline_tables.py",
            "--results_csv", str(tmp_path / "r.csv"),
            "--finetune_csv", str(tmp_path / "f.csv"),
            "--finetune_run_info", str(tmp_path / "run_info.json"),
            "--out_dir", str(tmp_path / "out"),
            "--no_lexical",
        ],
    )
    bht.main()
    clause = bht.finetune_pairs_clause([facts])
    assert "499 of the 565" in clause
    for name in ("taskA_headline.tex", "taskB_headline.tex"):
        tex = (tmp_path / "out" / name).read_text()
        assert clause in tex, name
        assert "left by a directory-level dev carve" not in tex, name
        # --no_lexical builds the tables with no lexical row or sentence.
        for term in LEXICAL_TERMS:
            assert term not in tex, (name, term)


def _run_main_with_lexical(tmp_path, monkeypatch, extra_args=()):
    _results_frame().to_csv(tmp_path / "r.csv", index=False)
    _lexical_frame().to_csv(tmp_path / "l.csv", index=False)
    _finetune_frame().to_csv(tmp_path / "f.csv", index=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_headline_tables.py",
            "--results_csv", str(tmp_path / "r.csv"),
            "--lexical_csv", str(tmp_path / "l.csv"),
            "--finetune_csv", str(tmp_path / "f.csv"),
            "--finetune_run_info", str(tmp_path / "absent.json"),
            "--out_dir", str(tmp_path / "out"),
            *extra_args,
        ],
    )
    bht.main()
    return {
        name: (tmp_path / "out" / name).read_text()
        for name in ("taskA_headline.tex", "taskB_headline.tex")
    }


def _row_labels(tex: str) -> set:
    return {line.split(" &")[0] for line in tex.splitlines() if " & " in line}


def test_main_adds_the_tfidf_reference_row_when_the_csv_is_passed(tmp_path, monkeypatch):
    """Issue #235: the paper's tables carry the TF-IDF reference it quotes,
    and only that one; BM25 and Levenshtein stay in the appendix table."""
    for name, tex in _run_main_with_lexical(tmp_path, monkeypatch).items():
        labels = _row_labels(tex)
        assert "TF-IDF char 3--5" in labels, name
        assert "BM25 (word)" not in labels and "Levenshtein" not in labels, name
        assert "the character 3--5-gram TF-IDF reference" in tex, name
        assert "three lexical baselines" not in tex, name
        assert "not offered as retrievers that beat surface overlap" in tex, name


def test_main_can_still_print_all_three_lexical_rows(tmp_path, monkeypatch):
    extra = []
    for key, _ in bht.LEXICAL_SYSTEMS:
        extra += ["--lexical_system", key]
    for name, tex in _run_main_with_lexical(tmp_path, monkeypatch, extra).items():
        labels = _row_labels(tex)
        for key, display in bht.LEXICAL_SYSTEMS:
            assert display in labels, (name, key)
        assert "three lexical baselines" in tex, name


def test_task_b_caption_opens_with_the_spread_takeaway():
    results = _results_frame()
    best = bht.best_rows(results, "hidden", "train_dir_acc_at_1")
    caption = bht.task_b_caption(results, best, None, _finetune_frame(), [])
    # Fixture: every train-selected cell is 0.90 dir@1 for every model.
    assert caption.startswith(
        "Task B autonomous routing for all six models under four post-processing "
        "settings, in percent. Baseline directory accuracy at rank 1 spans 90.0 to "
        "90.0 across models (0.0 points), and ABTT narrows it to 90.0 to 90.0 (0.0 points)."
    )


def test_task_a_caption_points_the_gap_definition_at_the_tasks_section():
    """Issue #235 item 1: fig:gap moved to an appendix."""
    tex = _render_task_a()
    assert r"Cosine gap is defined in Section~\ref{sec:tasks}" in tex
    assert r"\ref{fig:gap}" not in tex


# --- two fine-tuning ceilings in the reference block (#194) ----------------


def _two_model_finetune() -> pd.DataFrame:
    """LaTa below every zero-shot ABTT cell; Qwen3-0.6B above every one of them.

    The fixture's ABTT cells are 0.91 assignment / 0.90 dir@1, so 0.83/0.81 is
    below all of them and 0.95/0.94 is above all of them. If the caption were
    still written once and reused, the two rows would get the same verdict.
    """
    return pd.concat(
        [
            _finetune_frame(FT_LATA),
            _finetune_frame(FT_QWEN, assignment=0.95, dir_acc=0.94),
        ],
        ignore_index=True,
    )


def test_reference_block_gets_one_row_per_fine_tuned_model():
    lines = bht.reference_rows(
        _lexical_frame(),
        _two_model_finetune(),
        lexical_left_col="aucroc",
        lexical_right_col="gap",
        finetune_left_col="taskA_aucroc",
        finetune_right_col="taskA_cosine_gap",
        fmt=".3f",
        scale=1.0,
    )
    starts = [line.split(" &")[0] for line in lines if "&" in line]
    assert starts[0] == FT_LATA
    assert starts[1] == FT_QWEN


def test_each_ceiling_gets_its_own_verdict_from_its_own_cells():
    best = bht.best_rows(_results_frame(), "hidden", "train_dir_acc_at_1")
    sentence = bht.task_b_comparison(best, _lexical_frame(), _two_model_finetune())
    assert "below every zero-shot ABTT cell for LaTa (83.0 and 81.0)" in sentence
    assert "above every zero-shot ABTT cell for Qwen3-0.6B (95.0 and 94.0)" in sentence
    assert "encoders with ABTT sit" in sentence


def test_reference_caption_names_every_fine_tuned_model():
    best = bht.best_rows(_results_frame(), "hidden", "train_aucroc")
    facts = [{"n_fit_pairs": 499, "n_all_train_pairs": 565, "n_dev_dirs": 28}] * 2
    caption = bht.task_a_caption(best, None, _two_model_finetune(), facts)
    assert "LaTa and Qwen3-0.6B fine-tuned contrastively on 499 of the 565" in caption
    assert "Below the rule, reference systems on the same split" in caption
    assert "encoders' AUROC 0.980 to 0.980 for LaTa" in caption
    assert "for Qwen3-0.6B" in caption


def test_a_single_ceiling_keeps_the_published_wording():
    """Adding the second-model machinery must not rewrite a shipped caption."""
    best_a = bht.best_rows(_results_frame(), "hidden", "train_aucroc")
    best_b = bht.best_rows(_results_frame(), "hidden", "train_dir_acc_at_1")
    one = _finetune_frame(FT_LATA)
    assert (
        "ABTT moves the fine-tuned encoder's AUROC from 0.980 to 0.980 while "
        "moving its gap from 0.380 to 0.380."
    ) in bht.task_a_comparison(best_a, _lexical_frame(), one)
    assert (
        "the fine-tuned encoder with ABTT (83.0 and 81.0) is below every "
        "zero-shot ABTT cell (91.0 to 91.0 and 90.0 to 90.0)."
    ) in bht.task_b_comparison(best_b, _lexical_frame(), one)


def test_pairs_clause_drops_the_numbers_when_the_runs_disagree():
    """One split, one seed, so the counts must agree; if they do not, say less."""
    agreeing = [{"n_fit_pairs": 499, "n_all_train_pairs": 565, "n_dev_dirs": 28}] * 2
    assert "499 of the 565" in bht.finetune_pairs_clause(agreeing)
    disagreeing = [
        {"n_fit_pairs": 499, "n_all_train_pairs": 565, "n_dev_dirs": 28},
        {"n_fit_pairs": 480, "n_all_train_pairs": 565, "n_dev_dirs": 30},
    ]
    assert bht.finetune_pairs_clause(disagreeing) == (
        "the positive train pairs left by a directory-level dev carve"
    )


def test_main_accepts_one_finetune_csv_per_model(tmp_path, monkeypatch):
    _results_frame().to_csv(tmp_path / "r.csv", index=False)
    _lexical_frame().to_csv(tmp_path / "l.csv", index=False)
    _finetune_frame(FT_LATA).to_csv(tmp_path / "lata.csv", index=False)
    _finetune_frame(FT_QWEN, assignment=0.95, dir_acc=0.94).to_csv(
        tmp_path / "qwen.csv", index=False
    )
    facts = {"n_fit_pairs": 499, "n_all_train_pairs": 565, "n_dev_dirs": 28}
    for name in ("lata_info.json", "qwen_info.json"):
        (tmp_path / name).write_text(json.dumps({"caption_facts": facts}))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_headline_tables.py",
            "--results_csv", str(tmp_path / "r.csv"),
            "--lexical_csv", str(tmp_path / "l.csv"),
            "--finetune_csv", str(tmp_path / "lata.csv"),
            "--finetune_run_info", str(tmp_path / "lata_info.json"),
            "--finetune_csv", str(tmp_path / "qwen.csv"),
            "--finetune_run_info", str(tmp_path / "qwen_info.json"),
            "--out_dir", str(tmp_path / "out"),
        ],
    )
    bht.main()
    for name in ("taskA_headline.tex", "taskB_headline.tex"):
        tex = (tmp_path / "out" / name).read_text()
        assert FT_LATA + " &" in tex, name
        assert FT_QWEN + " &" in tex, name
        assert "LaTa and Qwen3-0.6B fine-tuned contrastively" in tex, name
    task_b = (tmp_path / "out" / "taskB_headline.tex").read_text()
    assert "below every zero-shot ABTT cell for LaTa" in task_b
    assert "above every zero-shot ABTT cell for Qwen3-0.6B" in task_b


# --- three fine-tuning ceilings in the reference block (#210) ---------------


def _three_model_finetune() -> pd.DataFrame:
    """One ceiling below every zero-shot ABTT cell, one above, one inside.

    The fixture's ABTT cells are 0.91 assignment / 0.90 dir@1. The three
    verdicts are deliberately different: if any of them were written once and
    reused, at least two rows would carry the wrong one.
    """
    return pd.concat(
        [
            _finetune_frame(FT_LATA),
            _finetune_frame(FT_QWEN, assignment=0.95, dir_acc=0.94),
            _finetune_frame(FT_KALM, assignment=0.92, dir_acc=0.89),
        ],
        ignore_index=True,
    )


def test_every_ceiling_that_was_run_is_a_default_input():
    """Issue #210: the paper reports all three ceilings, so a bare run must load
    all three. A model must leave the table by decision, never by a default."""
    assert len(bht.DEFAULT_FINETUNE_CSVS) == len(bht.DEFAULT_FINETUNE_RUN_INFOS) == 3
    for fragment in ("finetune_lata", "finetune_qwen3_0.6b", "finetune_kalm_mini"):
        assert any(fragment in path for path in bht.DEFAULT_FINETUNE_CSVS), fragment
    for fragment in ("finetune/run_info.json", "qwen3_0.6b", "kalm_mini"):
        assert any(fragment in path for path in bht.DEFAULT_FINETUNE_RUN_INFOS), fragment


def test_three_ceilings_each_keep_their_own_verdict():
    best = bht.best_rows(_results_frame(), "hidden", "train_dir_acc_at_1")
    sentence = bht.task_b_comparison(best, None, _three_model_finetune())
    assert "below every zero-shot ABTT cell for LaTa (83.0 and 81.0)" in sentence
    assert "above every zero-shot ABTT cell for Qwen3-0.6B (95.0 and 94.0)" in sentence
    assert "inside the zero-shot ABTT range for KaLM-mini (92.0 and 89.0)" in sentence
    # Three items take the serial comma; two do not.
    assert ", and inside the zero-shot ABTT range for KaLM-mini" in sentence


def test_three_ceilings_are_all_named_and_all_get_a_row():
    best = bht.best_rows(_results_frame(), "hidden", "train_aucroc")
    finetune = _three_model_finetune()
    facts = [{"n_fit_pairs": 499, "n_all_train_pairs": 565, "n_dev_dirs": 28}] * 3
    caption = bht.task_a_caption(best, None, finetune, facts)
    assert (
        "LaTa, Qwen3-0.6B, and KaLM-mini fine-tuned contrastively on 499 of the 565"
        in caption
    )
    lines = bht.reference_rows(
        None,
        finetune,
        lexical_left_col="aucroc",
        lexical_right_col="gap",
        finetune_left_col="taskA_aucroc",
        finetune_right_col="taskA_cosine_gap",
        fmt=".3f",
        scale=1.0,
    )
    starts = [line.split(" &")[0] for line in lines if "&" in line]
    assert starts == [FT_LATA, FT_QWEN, FT_KALM]


def _attribution_summary() -> pd.DataFrame:
    rows = []
    for model, _ in bmaa.MODELS:
        for method, _ in bmaa.METHODS:
            for variant, value in (("baseline", 0.2), ("abtt", 0.5)):
                row = {
                    "model": model,
                    "method": method,
                    "variant": variant,
                    "n": 200,
                    "full_cos_mean": 0.5,
                    f"{bmaa.DEL_GAP_KEY}_n": 200 if variant == "baseline" else 193,
                    f"{bmaa.INS_GAP_KEY}_n": 200 if variant == "baseline" else 193,
                }
                for key in bmaa.METRIC_KEYS:
                    row[f"{key}_mean"] = value
                # Criterion 5 is read off these columns rather than asserted, so
                # the secondary caption and the control table need them present.
                # Metrics that share a control column share its numbers, as the
                # real summary does (memo A3).
                for key in bmaa.SHUFFLE_KEYS:
                    row[bmaa._shuffle_gap_col(key, "mean")] = 0.1
                    row[bmaa._shuffle_gap_col(key, "se")] = 0.01
                    row[bmaa._shuffle_gap_col(key, "n")] = 200
                rows.append(row)
    return pd.DataFrame(rows)


def _set_shuffle_gap(summary: pd.DataFrame, model: str, method: str, variant: str,
                     keys: tuple[str, ...], mean: float, se: float) -> None:
    mask = ((summary["model"] == model) & (summary["method"] == method)
            & (summary["variant"] == variant))
    for key in keys:
        summary.loc[mask, bmaa._shuffle_gap_col(key, "mean")] = mean
        summary.loc[mask, bmaa._shuffle_gap_col(key, "se")] = se


def test_main_attribution_table_has_no_arrow_cells(tmp_path: Path):
    summary = bmaa.select_main_rows(_attribution_summary())
    out = tmp_path / "attribution_metrics_main.tex"
    bmaa.render_table(summary, out)
    tex = out.read_text()
    assert r"\rightarrow" not in tex
    # Paired base/ABTT columns for exactly the two selected metrics.
    assert tex.count(r"\multicolumn{2}{c}") == 2
    assert r"DelAUC gap" in tex and r"\rho_{\text{LOO}}" in tex


def test_secondary_attribution_table_carries_the_demoted_metrics(tmp_path: Path):
    summary = bmaa.select_main_rows(_attribution_summary())
    out = tmp_path / "attribution_metrics_secondary.tex"
    bmaa.render_secondary_table(summary, out)
    tex = out.read_text()
    assert r"\rightarrow" not in tex
    for label in (r"\tau_{\text{LOO}}", "InsAUC gap", r"Suff@25\%", r"Comp@25\%",
                  "MinFrac@0.80"):
        assert label in tex


# --- the shuffled-attribution control table (#226) ----------------------------


def test_shuffle_control_table_bolds_only_the_failing_cell(tmp_path: Path):
    """One row per cell, one column per identical-by-construction pair, and the
    cell that does not beat its own shuffle named in the caption with its gap."""
    summary = bmaa.select_main_rows(_attribution_summary())
    _set_shuffle_gap(summary, "google/mt5-base", "ig", "baseline",
                     (bmaa.INS_GAP_KEY, bmaa.AOPC_SUFF_KEY), -0.024, 0.001)
    out = tmp_path / "attribution_shuffle_control.tex"
    bmaa.render_shuffle_control_table(summary, out, source_run="run_x/metrics_y",
                                      shuffle_draws=5)
    tex = out.read_text()
    assert tex.splitlines()[1] == aror.stamp_line("run_x/metrics_y")
    assert tex.count(r"\textbf{") == 1
    assert r"\textbf{-0.024 (0.001)}" in tex
    assert "one cell at or below zero: mT5-base IG baseline on InsAUC gap, at -0.024" in tex
    assert "five permutations" in tex
    assert "DelAUC gap, AOPC-Comp" in tex and "InsAUC gap, AOPC-Suff" in tex
    body = [line for line in tex.splitlines() if line.endswith(r" \\")]
    assert len(body) == 1 + 12  # header row plus 3 models x 2 methods x 2 variants
    assert r"\label{tab:attribution_shuffle_control}" in tex


def test_shuffle_control_caption_reports_cells_inside_two_standard_errors():
    summary = bmaa.select_main_rows(_attribution_summary())
    _set_shuffle_gap(summary, "bowphs/PhilTa", "ig", "baseline",
                     (bmaa.INS_GAP_KEY, bmaa.AOPC_SUFF_KEY), 0.006, 0.0034)
    caption = bmaa.shuffle_control_caption(summary, shuffle_draws=5)
    assert "Every cell is positive." in caption
    assert ("One further cell is positive but within two standard errors of zero: "
            "PhilTa IG baseline on InsAUC gap.") in caption
    clean = bmaa.select_main_rows(_attribution_summary())
    assert "standard errors of zero" not in bmaa.shuffle_control_caption(clean, 5)


def test_shuffle_control_refuses_a_pair_whose_gaps_differ():
    """The caption says the paired metrics have identical gaps by construction;
    the generator checks that on every summary instead of asserting it."""
    summary = bmaa.select_main_rows(_attribution_summary())
    _set_shuffle_gap(summary, "bowphs/LaTa", "ig", "abtt", (bmaa.AOPC_COMP_KEY,), 0.2, 0.01)
    with pytest.raises(ValueError, match="gap mean .* identical by construction"):
        bmaa.check_shuffle_identities(summary)
    # The table prints the first key's SE too, so a differing SE is also refused.
    summary = bmaa.select_main_rows(_attribution_summary())
    _set_shuffle_gap(summary, "bowphs/LaTa", "ig", "abtt", (bmaa.AOPC_SUFF_KEY,), 0.1, 0.05)
    with pytest.raises(ValueError, match="gap se .* identical by construction"):
        bmaa.check_shuffle_identities(summary)


def test_shuffle_draws_of_record_match_the_code_default_and_the_sbatch():
    """The paper states the permutation count; the summary does not record it.

    It is pinned to the default in ``src/attribution_metrics.py`` and to the
    sbatch of record not overriding it, which together are the run's record.
    """
    sys.path.insert(0, str(REPO_ROOT / "src"))
    import attribution_metrics  # noqa: E402

    assert aror.SHUFFLE_DRAWS_OF_RECORD == attribution_metrics.DEFAULT_SHUFFLE_DRAWS
    sbatch = (REPO_ROOT / "slurm/ig/attribution_metrics_200pos_v1_draws20.sbatch").read_text()
    assert "--shuffle_draws" not in sbatch
    assert "--random_order_draws" in sbatch


def test_shuffle_control_table_reproduces_the_committed_one(tmp_path: Path):
    """Byte-identity from the run-of-record summary alone (no per-pair cache)."""
    _skip_unless(aror.DEFAULT_SUMMARY_CSV, "run-of-record summary")
    summary = bmaa._load_main_rows(aror.DEFAULT_SUMMARY_CSV)
    out = tmp_path / "attribution_shuffle_control.tex"
    bmaa.render_shuffle_control_table(summary, out,
                                      source_run=aror.run_name(aror.DEFAULT_SUMMARY_CSV))
    assert out.read_bytes() == (
        ATTRIBUTION_TABLES_DIR / "attribution_shuffle_control.tex").read_bytes()


def test_caption_omits_ties_only_on_an_explicit_opt_out():
    """A tie claim names a cell, so it may only come from per-pair differences.

    The published caption hardcoded "the LaTa MaRC DelAUC win is a tie at about
    1.2 standard errors". That was true of one sample; issue #141 re-sampled and
    the narrow cells moved. ``pairs_root=None`` is the deliberate opt-out
    (``--no_tie_clause``), and then the caption says nothing about ties rather
    than repeating the old claim.
    """
    summary = bmaa.select_main_rows(_attribution_summary())
    caption = bmaa.main_caption(summary, pairs_root=None)
    assert "standard error" not in caption
    assert "tie" not in caption


def test_caption_refuses_a_missing_per_pair_cache(tmp_path: Path):
    """A cache that should be there but is not must fail, not silently degrade.

    The per-pair cache is gitignored, so on a fresh clone the tie clause would
    otherwise vanish and the committed table would not regenerate from the repo.
    """
    summary = bmaa.select_main_rows(_attribution_summary())
    with pytest.raises(FileNotFoundError, match="per-pair metric cache"):
        bmaa.main_caption(summary, pairs_root=tmp_path / "absent")


def test_caption_names_the_tie_cell_from_paired_differences(tmp_path: Path):
    """A cell whose paired difference is inside the noise is named as a tie."""
    pairs_root = tmp_path / "v2_hidden" / "bowphs_PhilTa"
    pairs_root.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for i in range(40):
        rows = []
        for method, _ in bmaa.METHODS:
            # PhilTa/MaRC: a real gain. PhilTa/IG: noise around zero.
            shift = 0.5 if method == "retrieval_mark" else 0.0
            base = float(rng.normal(0.0, 0.05))
            rows.append({"model": "bowphs/PhilTa", "method": method,
                         "variant": "baseline", bmaa.RHO_KEY: base})
            rows.append({"model": "bowphs/PhilTa", "method": method,
                         "variant": "abtt", bmaa.RHO_KEY: base + shift
                         + float(rng.normal(0.0, 0.05))})
        (pairs_root / f"example{i:03d}.json").write_text(json.dumps(rows))

    stats = bmaa.paired_cell_stats(tmp_path / "v2_hidden", bmaa.RHO_KEY)
    ig_mean, ig_se = stats[("bowphs/PhilTa", "ig")]
    marc_mean, marc_se = stats[("bowphs/PhilTa", "retrieval_mark")]
    assert abs(ig_mean / ig_se) < 2.0
    assert abs(marc_mean / marc_se) > 2.0

    summary = bmaa.select_main_rows(_attribution_summary())
    clause = bmaa.tie_sentence(tmp_path / "v2_hidden", summary,
                               bmaa.RHO_KEY, "rho")
    assert "PhilTa IG" in clause
    assert "PhilTa MaRC" not in clause


def test_pair_count_phrase_collapses_when_every_cell_agrees():
    """The baseline count is a range now, but must not print as '200 to 200'."""
    assert bmaa._count_phrase(200, 200) == "200"
    assert bmaa._count_phrase(199, 200) == "199 to 200"


def test_load_main_rows_rejects_a_summary_missing_the_new_columns():
    summary = _attribution_summary().drop(columns=[f"{bmaa.DEL_GAP_KEY}_mean"])
    with pytest.raises(ValueError, match="missing required columns"):
        bmaa.select_main_rows(summary)


# --- Run of record (issue #201) -------------------------------------------------
#
# The committed attribution tables come from the benchmark v1 re-sample, but the
# generators' defaults stayed on the run 3 sample after #187, so a bare rerun
# rewrote the paper's numbers from the old run. These tests pin the defaults to
# the run of record and check that a bare regeneration is a no-op on the
# committed tables. The byte-identity tests need the run's summary (tracked) and,
# for the main generator, its gitignored per-pair cache, so they skip where that
# material is absent (CI) rather than fail.

TABLES_DIR = REPO_ROOT / "overleaf_drafts" / "tables"
# Token attribution left the paper (2 October 2026): its generators now write,
# and its committed tables and figure live, outside overleaf_drafts/.
ATTRIBUTION_ARTIFACTS_DIR = REPO_ROOT / "docs" / "analyses" / "attribution_artifacts"
ATTRIBUTION_TABLES_DIR = ATTRIBUTION_ARTIFACTS_DIR / "tables"


def test_generator_defaults_resolve_under_the_run_of_record(monkeypatch):
    assert aror.RUN_OF_RECORD == "ig_examples_200pos_v1"
    # Issue #206: the 20-draw metrics pass, written beside the 5-draw one.
    assert aror.METRICS_DIR_OF_RECORD == "attribution_metrics_draws20"
    assert aror.RUN_OF_RECORD in bmaa.DEFAULT_SUMMARY.parts
    assert aror.METRICS_DIR_OF_RECORD in bmaa.DEFAULT_SUMMARY.parts
    assert bmaa.DEFAULT_SUMMARY.name == "summary_v2.csv"

    monkeypatch.setattr(sys, "argv", ["package_attribution_sweep_appendix.py"])
    args = pasa.parse_args()
    for raw in (args.summary_csv, args.long_out, args.missing_report_out):
        assert aror.RUN_OF_RECORD in Path(raw).parts, raw
        assert aror.METRICS_DIR_OF_RECORD in Path(raw).parts, raw
        assert "run3" not in raw
    assert Path(args.main_tex_out).parent == ATTRIBUTION_TABLES_DIR
    assert Path(args.supplemental_tex_out).parent == ATTRIBUTION_TABLES_DIR


def test_stamped_table_refuses_a_different_run(tmp_path: Path):
    """A table built from one run is not silently rewritten from another."""
    stamped = tmp_path / "stamped.tex"
    stamped.write_text("% generated table\n% source run: run_a\n\\begin{table}\n")
    with pytest.raises(SystemExit, match="built from run run_a"):
        aror.refuse_run_change(stamped, "run_b")
    aror.refuse_run_change(stamped, "run_a")
    aror.refuse_run_change(stamped, "run_b", allow=True)
    # First-time stamping and scratch outputs: no stamp, no objection.
    unstamped = tmp_path / "legacy.tex"
    unstamped.write_text("% generated table\n\\begin{table}\n")
    aror.refuse_run_change(unstamped, "run_b")
    aror.refuse_run_change(tmp_path / "absent.tex", "run_b")
    # The stamp names the metrics directory as well as the run (issue #206):
    # one run can hold two metrics passes whose tables differ.
    assert aror.run_name("runs/active/run_c/attribution_metrics/summary_v2.csv") == (
        "run_c/attribution_metrics")
    assert aror.run_name("runs/active/run_c/attribution_metrics_draws20/summary_v2.csv") == (
        "run_c/attribution_metrics_draws20")


def _skip_unless(path: Path, what: str) -> None:
    if not path.exists():
        pytest.skip(f"{what} not present at {path}")


def test_bare_packager_run_reproduces_the_committed_sweep_tables(tmp_path: Path, monkeypatch):
    _skip_unless(aror.DEFAULT_SUMMARY_CSV, "run-of-record summary")
    monkeypatch.setattr(sys, "argv", [
        "package_attribution_sweep_appendix.py",
        "--main_tex_out", str(tmp_path / "main.tex"),
        "--supplemental_tex_out", str(tmp_path / "supp.tex"),
        "--long_out", str(tmp_path / "long.csv"),
        "--missing_report_out", str(tmp_path / "report.json"),
    ])
    pasa.main()
    for name, out in (("attribution_metrics_sweep_main_methods.tex", "main.tex"),
                      ("attribution_metrics_sweep_supplemental_methods.tex", "supp.tex")):
        assert (tmp_path / out).read_bytes() == (
            ATTRIBUTION_TABLES_DIR / name).read_bytes(), name
    assert (tmp_path / "long.csv").read_bytes() == (
        aror.ATTRIBUTION_METRICS_DIR / "summary_v2_sweep_long_appendix.csv").read_bytes()


def test_bare_headline_run_reproduces_the_committed_tables(tmp_path: Path, monkeypatch):
    """Issue #208: a bare run once dropped the Qwen3-0.6B fine-tuned row because
    the defaults named only the LaTa ceiling. Both ceilings are defaults now, and
    this drives ``main()`` with no arguments but ``--out_dir``."""
    for raw in [bht.DEFAULT_RESULTS_CSV, bht.DEFAULT_LEXICAL_CSV,
                *bht.DEFAULT_FINETUNE_CSVS, *bht.DEFAULT_FINETUNE_RUN_INFOS]:
        _skip_unless(REPO_ROOT / raw, "headline table input (gitignored)")
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setattr(sys, "argv", ["build_headline_tables.py",
                                      "--out_dir", str(tmp_path)])
    bht.main()
    for name in ("taskA_headline.tex", "taskB_headline.tex"):
        assert (tmp_path / name).read_bytes() == (TABLES_DIR / name).read_bytes(), name
    # selected_layers.tex was edited by hand and the generator was not updated: the committed
    # table prints Uncorr., ABTT and Fine-tuned per task (no SIF columns, no fine-tuned rows).
    # Its layers must still be the generator's.
    generated = _selected_rows((tmp_path / "selected_layers.tex").read_text())
    committed = _selected_rows((TABLES_DIR / "selected_layers.tex").read_text())
    for _, display in bht.MODELS:
        g, c = generated[display], committed[display]
        assert [c[0], c[1], c[3], c[4]] == [g[0], g[2], g[4], g[6]], display
        ft = generated.get(display + bht.FINETUNE_SUFFIX)
        assert [c[2], c[5]] == ([ft[0], ft[4]] if ft else ["--", "--"]), display


def test_bare_generator_run_reproduces_the_committed_main_tables(tmp_path: Path, monkeypatch):
    _skip_unless(aror.DEFAULT_SUMMARY_CSV, "run-of-record summary")
    _skip_unless(aror.ATTRIBUTION_METRICS_DIR / "v2_hidden", "per-pair cache (gitignored)")
    monkeypatch.setattr(sys, "argv", [
        "build_main_attribution_artifacts.py",
        "--table_out", str(tmp_path / "main.tex"),
        "--secondary_table_out", str(tmp_path / "secondary.tex"),
        "--shuffle_table_out", str(tmp_path / "shuffle.tex"),
        "--fig_out_base", str(tmp_path / "fig_attribution_rho_loo_main"),
    ])
    bmaa.main()
    for name, out in (("attribution_metrics_main.tex", "main.tex"),
                      ("attribution_metrics_secondary.tex", "secondary.tex"),
                      ("attribution_shuffle_control.tex", "shuffle.tex")):
        assert (tmp_path / out).read_bytes() == (
            ATTRIBUTION_TABLES_DIR / name).read_bytes(), name
    assert (tmp_path / "fig_attribution_rho_loo_main.tex").read_bytes() == (
        ATTRIBUTION_ARTIFACTS_DIR / "figures/fig_attribution_rho_loo_main.tex").read_bytes()


# --- the selected-layers appendix table (#219) -----------------------------
#
# The headline and fine-tuning tables used to carry the train-selected layer as
# a subscript on every cell. Issue #219 moved every one of those layers into one
# appendix table, ``tab:selected_layers``, written by the headline generator in
# the same run. These tests pin the plain cells, the new table's layout, and
# that the committed files carry no subscript.


def _split_selection_frame() -> pd.DataFrame:
    """Task A selects layer 2 and Task B selects layer 1, so a row that printed
    one task's layers under the other's banner would be caught."""
    frame = _results_frame()
    frame["train_dir_acc_at_1"] = np.where(frame["layer"] == 1, 0.90, 0.60)
    return frame


def _finetune_frame_with_layers() -> pd.DataFrame:
    """One ceiling whose Base and ABTT variants select different layers."""
    frame = _finetune_frame(FT_QWEN, assignment=0.95, dir_acc=0.94)
    frame.loc[frame["method"] == "baseline", ["taskA_layer", "taskB_layer"]] = [28, 28]
    frame.loc[frame["method"] == "abtt_optimal", ["taskA_layer", "taskB_layer"]] = [27, 5]
    return frame


def _selected_rows(tex: str) -> dict[str, list[str]]:
    rows = {}
    for line in tex.splitlines():
        if " & " in line and not line.startswith("&") and not line.startswith(r"\textbf"):
            cells = [c.strip() for c in line.rstrip(" \\").split("&")]
            rows[cells[0]] = cells[1:]
    return rows


def test_headline_cells_print_plain_numbers():
    tex = _render_task_a()
    assert r"\textsubscript" not in tex
    row = next(line for line in tex.splitlines() if line.startswith("LaTa &"))
    cells = [cell.strip() for cell in row.rstrip("\\ ").split("&")][1:]
    # Bold survives; nothing else decorates a cell.
    assert all(cell.startswith(r"\textbf{0.") or cell.startswith("0.") for cell in cells)
    assert "Table~\\ref{tab:selected_layers}" in tex[tex.index(r"\caption{"):]
    assert "subscript" not in tex


def test_selected_layers_table_lists_every_headline_layer():
    results = _split_selection_frame()
    best_a = bht.best_rows(results, "hidden", "train_aucroc")
    best_b = bht.best_rows(results, "hidden", "train_dir_acc_at_1")
    finetune = pd.concat([_finetune_frame(FT_LATA), _finetune_frame_with_layers()],
                         ignore_index=True)
    tex = bht.render_selected_layers_table(best_a, best_b, finetune)
    rows = _selected_rows(tex)
    for _, display in bht.MODELS:
        assert rows[display] == ["2"] * 4 + ["1"] * 4, display
    # Fine-tuned rows: Base and ABTT only, SIF empty, per task.
    assert rows[FT_LATA] == ["12", "--", "12", "--", "12", "--", "12", "--"]
    assert rows[FT_QWEN] == ["28", "--", "27", "--", "28", "--", "5", "--"]
    # Same row order as the headline tables: six models, a rule, the ceilings.
    assert list(rows) == [display for _, display in bht.MODELS] + [FT_LATA, FT_QWEN]
    assert tex.count(r"\midrule") == 2
    assert r"\label{tab:selected_layers}" in tex
    assert r"\textsubscript" not in tex
    caption = tex[tex.index(r"\caption{"):]
    for ref in ("tab:headline}", "tab:headline_ci}", "tab:finetune_ceiling"):
        assert ref in caption, ref
    assert tex.splitlines()[0] == "% generated table"


def test_selected_layers_table_is_the_layers_behind_the_headline_frames():
    """The layer printed for a cell is the layer the headline table scored at."""
    results = _split_selection_frame()
    best_a = bht.best_rows(results, "hidden", "train_aucroc")
    best_b = bht.best_rows(results, "hidden", "train_dir_acc_at_1")
    rows = _selected_rows(
        bht.render_selected_layers_table(best_a, best_b, _finetune_frame())
    )
    for model_id, display in bht.MODELS:
        for j, (method, _) in enumerate(bht.METHODS):
            a = best_a[(best_a["_model_id"] == model_id) & (best_a["_method"] == method)]
            b = best_b[(best_b["_model_id"] == model_id) & (best_b["_method"] == method)]
            assert rows[display][j] == str(int(a.iloc[0]["layer"]))
            assert rows[display][4 + j] == str(int(b.iloc[0]["layer"]))


def test_main_writes_the_selected_layers_table(tmp_path, monkeypatch):
    _split_selection_frame().to_csv(tmp_path / "r.csv", index=False)
    _finetune_frame().to_csv(tmp_path / "f.csv", index=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_headline_tables.py",
            "--results_csv", str(tmp_path / "r.csv"),
            "--finetune_csv", str(tmp_path / "f.csv"),
            "--finetune_run_info", str(tmp_path / "absent.json"),
            "--out_dir", str(tmp_path / "out"),
            "--no_lexical",
        ],
    )
    bht.main()
    tex = (tmp_path / "out" / "selected_layers.tex").read_text()
    assert r"\label{tab:selected_layers}" in tex
    for name in ("taskA_headline.tex", "taskB_headline.tex"):
        assert r"\textsubscript" not in (tmp_path / "out" / name).read_text(), name


def test_committed_tables_carry_no_layer_subscript():
    """Committed files, so this holds on CI without ``runs/``."""
    for name in ("taskA_headline.tex", "taskB_headline.tex", "finetune_ceiling.tex",
                 "selected_layers.tex"):
        tex = (TABLES_DIR / name).read_text()
        assert r"\textsubscript" not in tex, name
        assert "subscript" not in tex, name
    assert r"\label{tab:selected_layers}" in (TABLES_DIR / "selected_layers.tex").read_text()
    for name in ("taskA_headline.tex", "taskB_headline.tex", "finetune_ceiling.tex"):
        caption = (TABLES_DIR / name).read_text().split(r"\caption{", 1)[1]
        assert r"\ref{tab:selected_layers}" in caption, name
