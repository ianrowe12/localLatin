"""The generated ceiling table's caption must describe the run that made it (#138).

The caption used to carry literals: "the 565 positive pairs", "epoch 7, the
terminal epoch". Benchmark v1 changed the dev carve underneath them, so a
re-run would have shipped a table whose numbers were new and whose prose was
old, with nothing to signal the mismatch. ``CeilingFacts`` derives every one of
those statements from the run, and these tests are what keep them derived: each
one changes an input and asserts the output follows.

Since the caption rewrite of 2026-10-12 the caption is short: what the table
shows, the pair count, the units and one takeaway. The per-model epoch and
$D$-sweep sentences left it (Appendix H prose states them). ``CeilingFacts``
still derives them (``epoch_caption_sentence``, ``abtt_caption_sentence``) and
writes its own wording of them to the run notes (``notes``); these tests pin
that they are derived and that they stay out of the caption.

The header check guards a separate rule (#117): ``overleaf_drafts/tables/``
ships to Overleaf, so a generated file there must not name a repository path.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "resubmit"))

pytest.importorskip("torch", reason="finetune_ceiling imports torch")
pytest.importorskip("transformers", reason="finetune_ceiling imports transformers")

from finetune_pairs import build_pairs  # noqa: E402

import finetune_ceiling as ceiling  # noqa: E402


D_GRID = [1, 2, 3, 5, 7, 10]


def make_split() -> pd.DataFrame:
    """Four train directories of two files each, plus a test query per directory."""
    rows = []
    for d in range(4):
        folder = f"dir{d}"
        for i in range(2):
            rows.append({"folder_id": folder, "filename": f"tr{d}_{i}.txt", "split": "train",
                         "is_test_query": False})
        rows.append({"folder_id": folder, "filename": f"te{d}.txt", "split": "test",
                     "is_test_query": True})
    return pd.DataFrame(rows)


def make_ft_results(D_by_layer: dict) -> pd.DataFrame:
    """One abtt_fixed and one abtt_optimal row per layer, with a chosen D each."""
    rows = []
    for layer, D in D_by_layer.items():
        rows.append({"layer": layer, "method": "abtt_fixed", "D": 10,
                     "aucroc": 0.9, "dir_acc_at_1": 0.8})
        rows.append({"layer": layer, "method": "abtt_optimal", "D": D,
                     "aucroc": 0.9 if D == 10 else 0.95,
                     "dir_acc_at_1": 0.8 if D == 10 else 0.85})
    return pd.DataFrame(rows)


COMPARISON = pd.DataFrame([{
    "system": "LaTa (fine-tuned)", "finetuned": True, "method": "baseline",
    "taskA_layer": 12, "taskA_aucroc": 0.984, "taskA_cosine_gap": 0.384,
    "taskB_layer": 12, "taskB_assignment_acc": 0.826, "taskB_dir_acc_at_1": 0.808,
}])


def build_facts(selection, ft_results=None, epoch_budget=8, dev_frac=0.25,
                display_name=""):
    split = make_split()
    pair_data = build_pairs(split, dev_frac, 42)
    return ceiling.CeilingFacts(
        pair_data=pair_data,
        split_meta=split,
        D_values=D_GRID,
        selection=selection,
        epoch_budget=epoch_budget,
        ft_results=make_ft_results({12: 10}) if ft_results is None else ft_results,
        display_name=display_name,
    ), pair_data, split


def write_and_read(sections, out) -> str:
    """Render the table plus its notes file, returned together.

    Since the #239 review the run notes and the five-seed readout go to a
    notes file, never into the table; the assertions on them read both."""
    notes = out.with_suffix(".notes.txt")
    ceiling.write_tex(sections, out, notes_path=notes)
    tex = out.read_text(encoding="utf-8")
    assert tex.rstrip().endswith(r"\end{table}"), "the shipped table carries no trailing notes"
    return tex + ("\n" + notes.read_text(encoding="utf-8") if notes.exists() else "")


def caption_of(tex: str) -> str:
    """The caption text, from the opening brace to the end of its line."""
    return tex.split(r"\caption{", 1)[1].split("\n", 1)[0]


def render(tmp_path, facts, display_name: str = "LaTa") -> str:
    out = tmp_path / "finetune_ceiling.tex"
    return write_and_read(
        [ceiling.CeilingSection(display_name, COMPARISON, facts)], out
    )


def unwrapped(tex: str) -> str:
    """The file with comment markers and line wrapping removed.

    The notes are wrapped to a column width, so a sentence the generator emits
    as one string arrives split across lines. Assert on the sentence, not on
    where the wrapper happened to break it.
    """
    body = " ".join(
        line.lstrip("%").strip() for line in tex.splitlines() if line.startswith("%")
    )
    return " ".join(body.split())


def test_caption_quotes_the_runs_own_pair_count(tmp_path):
    facts, pair_data, _ = build_facts({"selected_epoch": 3, "epochs_run": 5})
    tex = render(tmp_path, facts)
    assert f"ceiling for LaTa on {len(pair_data.train_pairs)} training pairs;" in tex
    # The literal the caption used to hardcode must not survive a different run.
    assert "565" not in tex


def test_terminal_epoch_is_flagged_as_a_budget_ceiling(tmp_path):
    facts, _, _ = build_facts({"selected_epoch": 7, "epochs_run": 7}, epoch_budget=8)
    assert ("epoch 7, the terminal epoch of the sweep under the 8-epoch budget"
            in facts.epoch_caption_sentence())
    assert "ceiling at this training budget" in facts.epoch_caption_sentence()
    tex = render(tmp_path, facts)
    assert "Epoch 7 is the LAST epoch run under the 8-epoch budget" in unwrapped(tex)
    # The epoch sentence is Appendix H prose now, not caption text.
    assert "epoch" not in caption_of(tex)


def test_mid_run_epoch_is_not_called_terminal(tmp_path):
    facts, _, _ = build_facts({"selected_epoch": 4, "epochs_run": 8}, epoch_budget=8)
    assert "terminal" not in facts.epoch_caption_sentence()
    assert "epoch 4 of 8 run" in facts.epoch_caption_sentence()
    tex = render(tmp_path, facts)
    assert "terminal" not in tex
    assert "Epoch 4 of 8 run was selected" in unwrapped(tex)


def test_epoch_zero_says_training_bought_nothing(tmp_path):
    facts, _, _ = build_facts({"selected_epoch": 0, "epochs_run": 8})
    assert "kept the pretrained encoder (epoch 0)" in facts.epoch_caption_sentence()
    tex = render(tmp_path, facts)
    assert "PRE-TRAINED encoder" in unwrapped(tex)


def test_boundary_hit_is_reported_as_a_boundary_hit(tmp_path):
    facts, _, _ = build_facts(
        {"selected_epoch": 7, "epochs_run": 7},
        ft_results=make_ft_results({l: 10 for l in range(1, 13)}),
    )
    assert facts.n_optimal_at_max_D == facts.n_optimal_rows == 12
    assert facts.optimal_matches_fixed is True
    assert "select $D=10$ everywhere" in facts.abtt_caption_sentence()
    tex = render(tmp_path, facts)
    assert "$D" not in caption_of(tex)
    assert "Boundary hit, not a tuned optimum" in unwrapped(tex)
    assert "equals abtt_fixed in every row" in unwrapped(tex)


def test_a_genuine_sweep_is_not_reported_as_a_boundary_hit(tmp_path):
    D_by_layer = {l: (10 if l > 6 else 3) for l in range(1, 13)}
    facts, _, _ = build_facts(
        {"selected_epoch": 7, "epochs_run": 7}, ft_results=make_ft_results(D_by_layer)
    )
    assert facts.n_optimal_at_max_D == 6
    assert "6 of 12 layer rows select the top of the grid" in facts.abtt_caption_sentence()
    tex = render(tmp_path, facts)
    assert "selects its top value in 6 of 12 layer rows" in unwrapped(tex)
    assert "Boundary hit" not in unwrapped(tex)
    assert "everywhere" not in tex


def test_near_duplicate_overlap_is_counted_from_the_split(tmp_path):
    facts, pair_data, split = build_facts({"selected_epoch": 7, "epochs_run": 7})
    fit = set(pair_data.fit_dirs)
    expected = int(split[split["is_test_query"]]["folder_id"].isin(fit).sum())
    assert facts.n_test_queries == 4
    assert facts.n_test_queries_touched == expected
    tex = render(tmp_path, facts)
    assert f"{expected} of the 4 test query files" in unwrapped(tex)


def test_header_is_neutral_and_names_no_repository_path(tmp_path):
    facts, _, _ = build_facts({"selected_epoch": 7, "epochs_run": 7})
    tex = render(tmp_path, facts)
    assert tex.splitlines()[0] == "% generated table"
    for leak in ("runs/active", "scripts/", "/u/", "overleaf_drafts", ".py"):
        assert leak not in tex, f"generated table leaks a repository path: {leak}"


def test_missing_selection_drops_the_checkpoint_sentence_rather_than_guessing(tmp_path):
    facts, _, _ = build_facts(None)
    tex = render(tmp_path, facts)
    assert "selected checkpoint" not in tex
    assert "epoch" not in tex.split(r"\caption")[1].split("}")[0]


# --- two ceilings in one table (#194) --------------------------------------


def qwen_comparison() -> pd.DataFrame:
    return pd.DataFrame([{
        "system": "Qwen3-0.6B (fine-tuned)", "finetuned": True, "method": "baseline",
        "taskA_layer": 28, "taskA_aucroc": 0.97, "taskA_cosine_gap": 0.31,
        "taskB_layer": 28, "taskB_assignment_acc": 0.80, "taskB_dir_acc_at_1": 0.78,
    }])


def two_sections(tmp_path):
    """LaTa stopped at its terminal epoch on a boundary-hit D sweep; Qwen did not."""
    lata, _, _ = build_facts({"selected_epoch": 7, "epochs_run": 7},
                             display_name="LaTa")
    qwen, _, _ = build_facts(
        {"selected_epoch": 4, "epochs_run": 8},
        ft_results=make_ft_results({l: (10 if l > 6 else 3) for l in range(1, 13)}),
        display_name="Qwen3-0.6B",
    )
    out = tmp_path / "finetune_ceiling.tex"
    return write_and_read(
        [
            ceiling.CeilingSection("LaTa", COMPARISON, lata),
            ceiling.CeilingSection("Qwen3-0.6B", qwen_comparison(), qwen),
        ],
        out,
    )


def test_two_model_table_carries_both_models_rows(tmp_path):
    tex = two_sections(tmp_path)
    assert "LaTa (fine-tuned) &" in tex
    assert "Qwen3-0.6B (fine-tuned) &" in tex
    # A rule between the blocks, on top of the one under the header.
    body = tex[tex.index(r"\midrule"):tex.index(r"\bottomrule")]
    assert body.count(r"\midrule") == 2


def test_each_model_keeps_its_own_epoch_and_sweep_claims(tmp_path):
    """The second model must not inherit the first model's facts."""
    lata, _, _ = build_facts({"selected_epoch": 7, "epochs_run": 7},
                             display_name="LaTa")
    qwen, _, _ = build_facts(
        {"selected_epoch": 4, "epochs_run": 8},
        ft_results=make_ft_results({l: (10 if l > 6 else 3) for l in range(1, 13)}),
        display_name="Qwen3-0.6B",
    )
    assert ("The selected checkpoint for LaTa is epoch 7, the terminal epoch"
            in lata.epoch_caption_sentence())
    assert ("The selected checkpoint for Qwen3-0.6B is epoch 4 of 8 run"
            in qwen.epoch_caption_sentence())
    assert ("ABTT rows for LaTa sweep $D$ per layer on the training split and select "
            "$D=10$ everywhere") in lata.abtt_caption_sentence()
    assert ("ABTT rows for Qwen3-0.6B sweep $D$ per layer on the training split over the grid"
            in qwen.abtt_caption_sentence())
    tex = two_sections(tmp_path)
    # Both models are named in the lead sentence, and neither owns the table.
    assert "Fine-tuning ceiling for LaTa and Qwen3-0.6B on " in tex
    assert "checkpoint" not in caption_of(tex)


def test_notes_say_which_model_each_bullet_is_about(tmp_path):
    tex = two_sections(tmp_path)
    notes = unwrapped(tex)
    assert "LaTa: Epoch 7 is the LAST epoch run" in notes
    assert "Qwen3-0.6B: Epoch 4 of 8 run was selected" in notes
    # One header for the whole block, not one per model.
    assert tex.count("Notes for whoever moves these rows into the paper") == 1


def test_shared_pair_count_is_stated_once_and_dropped_when_runs_disagree(tmp_path):
    """Both ceilings use one split and one seed, so the count is theirs jointly."""
    tex = two_sections(tmp_path)
    facts, _, _ = build_facts({"selected_epoch": 7, "epochs_run": 7})
    assert f"Qwen3-0.6B on {facts.n_fit_pairs} training pairs;" in tex

    disagreeing = ceiling.CeilingFacts.from_dict(
        {**{k: v for k, v in vars(facts).items() if k != "display_name"},
         "n_all_train_pairs": facts.n_all_train_pairs + 1},
        "Qwen3-0.6B",
    )
    out = tmp_path / "mixed.tex"
    ceiling.write_tex(
        [
            ceiling.CeilingSection("LaTa", COMPARISON, facts),
            ceiling.CeilingSection("Qwen3-0.6B", qwen_comparison(), disagreeing),
        ],
        out,
    )
    mixed = out.read_text(encoding="utf-8")
    assert "Qwen3-0.6B on positive pairs from the training split;" in mixed


# --- three ceilings in one table (#210) ------------------------------------


def kalm_comparison() -> pd.DataFrame:
    return pd.DataFrame([{
        "system": "KaLM-mini (fine-tuned)", "finetuned": True, "method": "baseline",
        "taskA_layer": 24, "taskA_aucroc": 0.95, "taskA_cosine_gap": 0.42,
        "taskB_layer": 24, "taskB_assignment_acc": 0.86, "taskB_dir_acc_at_1": 0.84,
    }])


def three_sections(tmp_path):
    """A third ceiling joins the table with its own epoch and its own D sweep."""
    lata, _, _ = build_facts({"selected_epoch": 7, "epochs_run": 7},
                             display_name="LaTa")
    qwen, _, _ = build_facts(
        {"selected_epoch": 4, "epochs_run": 8},
        ft_results=make_ft_results({l: (10 if l > 6 else 3) for l in range(1, 13)}),
        display_name="Qwen3-0.6B",
    )
    kalm, _, _ = build_facts(
        {"selected_epoch": 2, "epochs_run": 6},
        ft_results=make_ft_results({l: (10 if l > 9 else 5) for l in range(1, 13)}),
        display_name="KaLM-mini",
    )
    out = tmp_path / "finetune_ceiling.tex"
    return write_and_read(
        [
            ceiling.CeilingSection("LaTa", COMPARISON, lata),
            ceiling.CeilingSection("Qwen3-0.6B", qwen_comparison(), qwen),
            ceiling.CeilingSection("KaLM-mini", kalm_comparison(), kalm),
        ],
        out,
    )


def test_three_model_table_carries_every_models_rows(tmp_path):
    """No ceiling is dropped from the table, whatever its result (#210)."""
    tex = three_sections(tmp_path)
    for system in ("LaTa (fine-tuned) &", "Qwen3-0.6B (fine-tuned) &",
                   "KaLM-mini (fine-tuned) &"):
        assert system in tex, system
    body = tex[tex.index(r"\midrule"):tex.index(r"\bottomrule")]
    assert body.count(r"\midrule") == 3


def test_three_model_caption_names_and_separates_every_model(tmp_path):
    tex = three_sections(tmp_path)
    assert "Fine-tuning ceiling for LaTa, Qwen3-0.6B and KaLM-mini" in tex
    caption = caption_of(tex)
    for gone in ("selected checkpoint", "ABTT rows for", "reference ceiling, not a proposed"):
        assert gone not in caption, gone
    notes = unwrapped(tex)
    assert "LaTa: Epoch 7 is the LAST epoch run" in notes
    assert "Qwen3-0.6B: Epoch 4 of 8 run was selected" in notes
    assert "KaLM-mini: Epoch 2 of 6 run was selected" in notes
    assert tex.count("Notes for whoever moves these rows into the paper") == 1


def test_from_dict_rebuilds_a_run_that_finished_elsewhere(tmp_path):
    """The extra section's facts come off disk, not from a recomputation."""
    facts, _, _ = build_facts({"selected_epoch": 7, "epochs_run": 7})
    saved = {k: v for k, v in vars(facts).items() if k != "display_name"}
    rebuilt = ceiling.CeilingFacts.from_dict(saved, "LaTa")
    assert rebuilt.display_name == "LaTa"
    assert rebuilt.n_all_train_pairs == facts.n_all_train_pairs
    assert rebuilt.epoch_caption_sentence() == (
        " The selected checkpoint for LaTa is epoch 7, the terminal epoch of the "
        "sweep under the 8-epoch budget, so this is a ceiling at this training "
        "budget rather than an asymptote."
    )


def test_load_extra_section_reads_the_csvs_and_the_saved_facts(tmp_path):
    facts, _, _ = build_facts({"selected_epoch": 7, "epochs_run": 7})
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    COMPARISON.to_csv(results_dir / "finetune_lata_ceiling_comparison.csv", index=False)
    out_dir = tmp_path / "ft"
    out_dir.mkdir()
    (out_dir / "run_info.json").write_text(json.dumps({
        "caption_facts": {k: v for k, v in vars(facts).items() if k != "display_name"}
    }))

    section = ceiling.load_extra_section(
        f"LaTa:finetune_lata:{out_dir}", results_dir
    )
    assert section.display_name == "LaTa"
    assert list(section.comparison["system"]) == list(COMPARISON["system"])
    assert section.facts.n_all_train_pairs == facts.n_all_train_pairs
    assert section.mseed_agg is None


def test_load_extra_section_refuses_a_malformed_spec(tmp_path):
    with pytest.raises(SystemExit, match="display_name"):
        ceiling.load_extra_section("LaTa:finetune_lata", tmp_path)


# --- plain cells; layers live in the appendix table (#219) ------------------


def test_cells_are_plain_and_the_caption_points_at_the_selected_layers_table(tmp_path):
    facts, _, _ = build_facts({"selected_epoch": 7, "epochs_run": 7})
    tex = render(tmp_path, facts)
    assert r"\textsubscript" not in tex
    assert "subscript" not in tex
    row = next(line for line in tex.splitlines() if line.startswith("LaTa (fine-tuned) &"))
    assert row == r"LaTa (fine-tuned) & 0.984 & 0.384 & 82.6 & 80.8 \\"
    caption = tex.split(r"\caption{", 1)[1]
    assert "; layers as in Table~\\ref{tab:selected_layers}." in caption


# --- five-seed column and caption takeaway (#235 items 4 and 13) ------------


def _four_row_comparison(name: str, ft_abtt_auc: float = 0.97) -> pd.DataFrame:
    """The four rows a real ceiling run writes, in ``system_order``."""
    rows = [
        (f"{name} (pre-trained)", False, "baseline", 0.938, 1),
        (f"{name} (pre-trained) + ABTT", False, "abtt_optimal", 0.971, 8),
        (f"{name} (fine-tuned)", True, "baseline", 0.984, 12),
        (f"{name} (fine-tuned) + ABTT", True, "abtt_optimal", ft_abtt_auc, 12),
    ]
    return pd.DataFrame([{
        "system": system, "finetuned": ft, "method": method,
        "taskA_layer": 12, "taskA_aucroc": auc, "taskA_cosine_gap": 0.4,
        "taskB_layer": layer, "taskB_assignment_acc": 0.85, "taskB_dir_acc_at_1": 0.84,
    } for system, ft, method, auc, layer in rows])


def _mseed(model: str, ft_abtt_mean: float) -> pd.DataFrame:
    return pd.DataFrame([
        {"model": model, "method": "baseline", "layer": 1,
         "dir_acc_at_1_mean": 0.731, "dir_acc_at_1_std": 0.010, "n_seeds": 5},
        {"model": model, "method": "abtt_optimal", "layer": 8,
         "dir_acc_at_1_mean": 0.877, "dir_acc_at_1_std": 0.004, "n_seeds": 5},
        {"model": model + "-ft", "method": "baseline", "layer": 12,
         "dir_acc_at_1_mean": 0.834, "dir_acc_at_1_std": 0.009, "n_seeds": 5},
        {"model": model + "-ft", "method": "abtt_optimal", "layer": 12,
         "dir_acc_at_1_mean": ft_abtt_mean, "dir_acc_at_1_std": 0.008, "n_seeds": 5},
    ])


def _render_seeded(tmp_path, sections) -> str:
    out = tmp_path / "finetune_ceiling.tex"
    ceiling.write_tex(sections, out)
    return out.read_text(encoding="utf-8")


def test_five_seed_values_are_printed_cells_not_comments(tmp_path):
    tex = _render_seeded(tmp_path, [
        ceiling.CeilingSection("LaTa", _four_row_comparison("LaTa"), None,
                               _mseed("bowphs/LaTa", 0.8766)),
    ])
    assert r"\begin{tabular}{lccccc}" in tex
    row = next(l for l in tex.splitlines() if l.startswith("LaTa (fine-tuned) + ABTT &"))
    assert row.endswith(r"& 87.7 $\pm$ 0.8 \\")
    # The CSV's "(pre-trained)" rows print as "(zero-shot)" (consistency review C18).
    row = next(l for l in tex.splitlines() if l.startswith("LaTa (zero-shot) &"))
    assert row.endswith(r"& 73.1 $\pm$ 1.0 \\")
    assert ("Test scores; identification in percent; last column: mean $\\pm$ s.d.\\ over five "
            "reseedings.") in tex
    assert "(pre-trained)" not in tex


def test_no_five_seed_column_without_every_sections_run(tmp_path):
    tex = _render_seeded(tmp_path, [
        ceiling.CeilingSection("LaTa", _four_row_comparison("LaTa"), None,
                               _mseed("bowphs/LaTa", 0.8766)),
        ceiling.CeilingSection("Qwen3-0.6B", _four_row_comparison("Qwen3-0.6B"), None, None),
    ])
    assert r"\begin{tabular}{lcccc}" in tex
    assert "5 reseedings" not in tex


def test_takeaway_gives_each_model_its_own_five_seed_verdict(tmp_path):
    tex = _render_seeded(tmp_path, [
        ceiling.CeilingSection("LaTa", _four_row_comparison("LaTa"), None,
                               _mseed("bowphs/LaTa", 0.8766)),
        ceiling.CeilingSection("Qwen3-0.6B", _four_row_comparison("Qwen3-0.6B"), None,
                               _mseed("Qwen/Qwen3-Embedding-0.6B", 0.923)),
    ])
    assert (
        "Fine-tuning raises verification AUROC and ABTT lowers it in point estimate; "
        "on reseeded identification, fine-tuned ABTT ties zero-shot ABTT for LaTa and "
        "exceeds it for Qwen3-0.6B.}"
    ) in tex


def test_takeaway_drops_the_abtt_clause_when_abtt_helps_a_fine_tuned_row(tmp_path):
    tex = _render_seeded(tmp_path, [
        ceiling.CeilingSection("LaTa", _four_row_comparison("LaTa", ft_abtt_auc=0.99),
                               None, None),
    ])
    assert "Fine-tuning raises verification AUROC.}" in tex
    assert "lowers it" not in tex


def test_bare_rebuild_reproduces_the_committed_table(tmp_path, monkeypatch):
    import rebuild_finetune_ceiling_tex as rebuild

    for spec in rebuild.DEFAULT_RUNS:
        _, prefix, out_dir = spec.split(":")
        for path in (REPO_ROOT / out_dir / "run_info.json",
                     REPO_ROOT / "runs/active/resubmit/results/finetune"
                     / f"{prefix}_ceiling_comparison.csv"):
            if not path.exists():
                pytest.skip(f"ceiling run input not present at {path}")
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setattr(sys, "argv", ["rebuild_finetune_ceiling_tex.py",
                                      "--tex_out", str(tmp_path / "ft.tex")])
    rebuild.main()
    committed = REPO_ROOT / "overleaf_drafts" / "tables" / "finetune_ceiling.tex"
    assert (tmp_path / "ft.tex").read_bytes() == committed.read_bytes()


# --- the committed caption (caption rewrite of 2026-10-12) -----------------


COMMITTED_CAPTION = (
    r"\caption{Fine-tuning ceiling for LaTa, Qwen3-0.6B and KaLM-mini on 499 training "
    r"pairs; layers as in Table~\ref{tab:selected_layers}. Test scores; identification in percent; "
    r"last column: mean $\pm$ s.d.\ over five reseedings. Fine-tuning raises verification "
    r"AUROC and ABTT lowers it in point estimate; on reseeded identification, fine-tuned ABTT "
    r"ties zero-shot ABTT for LaTa and exceeds it for Qwen3-0.6B and KaLM-mini.}"
)


def test_generator_emits_the_committed_caption_for_the_papers_three_ceilings(tmp_path):
    """Three sections shaped like the paper's runs (499 fit pairs; LaTa level,
    the other two above on five-seed routing) render the committed caption
    exactly, so the hand-applied caption and the generator cannot drift."""
    base, _, _ = build_facts({"selected_epoch": 7, "epochs_run": 7})
    facts = {**{k: v for k, v in vars(base).items() if k != "display_name"},
             "n_fit_pairs": 499, "n_all_train_pairs": 565}
    means = {"LaTa": 0.877, "Qwen3-0.6B": 0.923, "KaLM-mini": 0.930}
    sections = [
        ceiling.CeilingSection(
            name, _four_row_comparison(name),
            ceiling.CeilingFacts.from_dict(dict(facts), name),
            _mseed(name, means[name]),
        )
        for name in ("LaTa", "Qwen3-0.6B", "KaLM-mini")
    ]
    out = tmp_path / "finetune_ceiling.tex"
    ceiling.write_tex(sections, out)
    tex = out.read_text(encoding="utf-8")
    assert COMMITTED_CAPTION in tex.splitlines()
    committed = (REPO_ROOT / "overleaf_drafts" / "tables" / "finetune_ceiling.tex").read_text(
        encoding="utf-8")
    assert COMMITTED_CAPTION in committed.splitlines()


def test_committed_caption_is_short_and_keeps_to_the_vocabulary():
    words = COMMITTED_CAPTION.split()
    assert len(words) <= 56, len(words)  # 55 words plus the "\\ " of "s.d.\\ "
    for banned in ("hurts", "interval", "epoch", "InfoNCE", "$D"):
        assert banned not in COMMITTED_CAPTION, banned
