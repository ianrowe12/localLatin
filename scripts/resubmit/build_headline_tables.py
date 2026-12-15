"""Build the paper's two headline tables from the Task A/B results CSV.

``tab:taskA_headline`` and ``tab:taskB_headline`` carry most of the numbers the
abstract quotes, and until now they were hand-maintained (issue #81). Both are
pure functions of ``phase_resubmit_results.csv``, so this recovers them.

Layout, shared by both tables: six models down the side, four post-processing
settings across, twice over for two metrics. One layer is chosen per (model,
setting) cell by the training-set criterion for that task, so the test numbers
are never selected on test. The cells print the plain test score; the layer
behind every cell goes to a third table, ``tab:selected_layers``, written in
the same run from the same CSVs (issue #219 removed the per-cell layer
subscripts). That appendix table also lists the layers of the fine-tuned
reference rows, read from the same comparison CSVs, so the fine-tuning ceiling
table (``finetune_ceiling.py``) prints plain cells too and points here.

Below the six model rows sits a reference block (issue #118): the supervised
fine-tuning ceilings, scored on the same split, the same held-out test set and
the same evaluation code, so a reader does not have to leave the headline table
to see what supervision achieves. By default the block holds every committed
ceiling, LaTa, Qwen3-0.6B and KaLM-mini (issue #208: a bare run must reproduce
the committed tables; issue #210: it must also carry every model that was run).
A fine-tuned row fills only the Base and ABTT columns.

Lexical reference rows. Issue #197 (2026-09-15) took the three lexical
baselines (BM25, character 3-5-gram TF-IDF, Levenshtein) out of the paper; the
analysis reframe (issue #235) reverses that for the one the paper quotes, the
character 3-5-gram TF-IDF reference, which ties the best encoder on Task A.
The lexical CSV (``--lexical_csv``, default the committed results path) adds
one row per ``--lexical_system`` (default: the TF-IDF reference alone) spanning
its metric block, plus the caption clauses, so a bare run reproduces the
committed tables (issue #208). ``--no_lexical`` builds the tables without any
lexical row or sentence. The CSV is gitignored: a run without it stops and
says so rather than silently dropping the row.

``--finetune_csv`` is repeatable (issue #194): one ceiling per model, one row
per ceiling, and every caption claim about a ceiling is derived from that
model's own cells. A second model that beat a zero-shot cell where the first
did not has to change the sentence, not inherit it. Passing the flag replaces
the defaults, so a one-model table is still one ``--finetune_csv``.

    python scripts/resubmit/build_headline_tables.py
    python scripts/resubmit/build_headline_tables.py \
        --finetune_csv .../finetune_lata_ceiling_comparison.csv \
        --finetune_run_info .../finetune/run_info.json
    # all three lexical rows (rebuttal variant); or none at all
    python scripts/resubmit/build_headline_tables.py \
        --lexical_system "BM25 (word)" --lexical_system "TF-IDF char 3-5" \
        --lexical_system Levenshtein
    python scripts/resubmit/build_headline_tables.py --no_lexical
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import pandas as pd

# Ordering is shared with the per-layer appendix tables.
MODELS: List[Tuple[str, str]] = [
    ("bowphs/LaTa", "LaTa"),
    ("bowphs/PhilTa", "PhilTa"),
    ("google/mt5-base", "mT5-base"),
    ("sentence-transformers/LaBSE", "LaBSE"),
    ("Qwen/Qwen3-Embedding-0.6B", "Qwen3-0.6B"),
    (
        "KaLM-Embedding/KaLM-embedding-multilingual-mini-instruct-v2.5",
        "KaLM-mini",
    ),
]

# The ABTT columns use the train-tuned D, not the fixed one.
METHODS: List[Tuple[str, str]] = [
    ("baseline", "Base"),
    ("sif_only", "SIF"),
    ("abtt_optimal", "ABTT"),
    ("sif_abtt_optimal", "SIF+ABTT"),
]

# Order of the reference block, top to bottom.
LEXICAL_SYSTEMS: List[Tuple[str, str]] = [
    ("BM25 (word)", "BM25 (word)"),
    ("TF-IDF char 3-5", "TF-IDF char 3--5"),
    ("Levenshtein", "Levenshtein"),
]
# The paper prints only the reference it quotes (issue #235); the other two
# stay in the appendix table ``tab:lexical_baselines``.
TFIDF_KEY = "TF-IDF char 3-5"
DEFAULT_LEXICAL_SYSTEMS: List[str] = [TFIDF_KEY]

# Each fine-tuning ceiling was run with a baseline and an ABTT variant and
# nothing else, so a model's two CSV rows collapse into one table row that fills
# the Base and ABTT columns and leaves the two SIF columns empty. Issue #194
# added a second ceiling (Qwen3-0.6B), so the labels are read off the comparison
# CSVs rather than listed here: whichever models were run get a row.
FINETUNE_SUFFIX = " (fine-tuned)"
ABTT_SUFFIX = " + ABTT"


def finetune_labels(finetune: pd.DataFrame) -> List[str]:
    """The fine-tuned base labels, in the order the comparison CSVs supplied them."""
    labels: List[str] = []
    for system in finetune["system"]:
        if str(system).endswith(FINETUNE_SUFFIX) and system not in labels:
            labels.append(str(system))
    if not labels:
        raise SystemExit(
            "no '<model> (fine-tuned)' row in the fine-tuning ceiling CSV(s)"
        )
    return labels


def finetune_variants(label: str) -> List[Tuple[str, str]]:
    return [(label, "baseline"), (label + ABTT_SUFFIX, "abtt_optimal")]


def short_name(label: str) -> str:
    return label[: -len(FINETUNE_SUFFIX)] if label.endswith(FINETUNE_SUFFIX) else label


def _and_list(parts: Sequence[str]) -> str:
    parts = list(parts)
    if len(parts) < 2:
        return parts[0] if parts else ""
    return ", ".join(parts[:-1]) + (" and " if len(parts) == 2 else ", and ") + parts[-1]


DEFAULT_RESULTS_CSV = "runs/active/resubmit/results/phase_resubmit_results.csv"
DEFAULT_LEXICAL_CSV = "runs/active/resubmit/results/lexical_baselines.csv"

# The committed reference block, in row order: LaTa, Qwen3-0.6B, KaLM-mini.
# Every ceiling that was run is a default (issue #210): the paper reports all of
# them, and a bare run that named a subset is how a model gets dropped for its
# result rather than by decision.
DEFAULT_FINETUNE_CSVS = [
    "runs/active/resubmit/results/finetune/finetune_lata_ceiling_comparison.csv",
    "runs/active/resubmit/results/finetune/finetune_qwen3_0.6b_ceiling_comparison.csv",
    "runs/active/resubmit/results/finetune/finetune_kalm_mini_ceiling_comparison.csv",
]
DEFAULT_FINETUNE_RUN_INFOS = [
    "runs/active/resubmit/finetune/run_info.json",
    "runs/active/resubmit/finetune/qwen3_0.6b/run_info.json",
    "runs/active/resubmit/finetune/kalm_mini/run_info.json",
]

# Overleaf receives these files, so the header says nothing about the repo.
HEADER = "% generated table\n"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--results_csv", default=DEFAULT_RESULTS_CSV)
    p.add_argument(
        "--lexical_csv",
        default=DEFAULT_LEXICAL_CSV,
        help=(
            "The lexical baselines CSV (BM25, TF-IDF char 3-5, Levenshtein). "
            "The paper's tables print its TF-IDF row (issue #235)."
        ),
    )
    p.add_argument(
        "--no_lexical",
        action="store_true",
        help="Build the tables with no lexical row and no lexical sentence.",
    )
    p.add_argument(
        "--lexical_system",
        action="append",
        default=None,
        choices=[key for key, _ in LEXICAL_SYSTEMS],
        help=(
            "Lexical row to print with --lexical_csv. Repeat for several; "
            "default: the TF-IDF char 3-5 reference the paper quotes."
        ),
    )
    p.add_argument(
        "--finetune_csv",
        action="append",
        default=None,
        help=(
            "Comparison CSV of a fine-tuning ceiling. Repeat once per model; "
            "the reference block gets a row per model in the order given. "
            "Default: the committed ceilings, LaTa, Qwen3-0.6B then KaLM-mini."
        ),
    )
    p.add_argument(
        "--finetune_run_info",
        action="append",
        default=None,
        help=(
            "run_info.json written by a fine-tuning run; its caption_facts "
            "give the pair and dev-carve counts the reference caption quotes. "
            "Repeat alongside --finetune_csv. If absent, or if the runs "
            "disagree, the caption states the carve without numbers."
        ),
    )
    p.add_argument("--out_dir", default="overleaf_drafts/tables")
    p.add_argument("--repr_name", default="hidden")
    return p.parse_args()


def best_rows(
    results: pd.DataFrame, repr_name: str, select_on: str
) -> pd.DataFrame:
    """One row per (model, method): the layer that maximises `select_on` on train."""
    rows = []
    for model_id, _ in MODELS:
        for method, _ in METHODS:
            sub = results[
                (results["model"] == model_id)
                & (results["repr"] == repr_name)
                & (results["method"] == method)
            ]
            if sub.empty:
                raise SystemExit(
                    f"no rows for model={model_id!r} method={method!r} "
                    f"repr={repr_name!r} in the results CSV"
                )
            best = sub.loc[sub[select_on].idxmax()].copy()
            best["_model_id"] = model_id
            best["_method"] = method
            rows.append(best)
    return pd.DataFrame(rows)


def format_cells(values: Sequence[float], fmt: str) -> List[str]:
    """Format one metric block of a row, bolding every cell at the block maximum.

    Ties are bolded together. mT5-base reaches exactly the same assignment
    accuracy under ABTT and SIF+ABTT (identical integer counts), so an idxmax
    would drop one of the two bolds.
    """
    best = max(values)
    cells = []
    for value in values:
        text = format(value, fmt)
        if value == best:
            text = f"\\textbf{{{text}}}"
        cells.append(text)
    return cells


def finetune_cells(values: Sequence[float], fmt: str) -> List[str]:
    """Format a fine-tuning ceiling block, with empty cells where SIF has no run."""
    present = [v for v in values if not math.isnan(v)]
    best = max(present) if present else float("nan")
    cells = []
    for value in values:
        if math.isnan(value):
            cells.append("--")
            continue
        text = format(value, fmt)
        if value == best:
            text = f"\\textbf{{{text}}}"
        cells.append(text)
    return cells


NAN = float("nan")


def _finetune_variant_rows(finetune: pd.DataFrame, label: str) -> List[pd.Series]:
    """The Base and ABTT CSV rows of one ceiling, in that order, checked."""
    out = []
    for csv_label, method in finetune_variants(label):
        rows = finetune[finetune["system"] == csv_label]
        if rows.empty:
            raise SystemExit(f"no {csv_label!r} row in the fine-tuning ceiling CSV")
        row = rows.iloc[0]
        if row["method"] != method:
            raise SystemExit(
                f"{csv_label!r} is method {row['method']!r}, expected {method!r}"
            )
        out.append(row)
    return out


def _finetune_row(
    finetune: pd.DataFrame,
    label: str,
    left_col: str,
    right_col: str,
    fmt: str,
    scale: float,
) -> str:
    """One table row for the ceiling, its base value under Base and ABTT under ABTT."""
    left_values, right_values = [], []
    for row in _finetune_variant_rows(finetune, label):
        left_values.append(float(row[left_col]) * scale)
        right_values.append(float(row[right_col]) * scale)

    # Column order is Base, SIF, ABTT, SIF+ABTT; the ceiling has no SIF run.
    order = [left_values[0], NAN, left_values[1], NAN]
    order_right = [right_values[0], NAN, right_values[1], NAN]
    left = finetune_cells(order, fmt)
    right = finetune_cells(order_right, fmt)
    return " & ".join([label] + left + right) + r" \\"


def reference_rows(
    lexical: Optional[pd.DataFrame],
    finetune: pd.DataFrame,
    lexical_left_col: str,
    lexical_right_col: str,
    finetune_left_col: str,
    finetune_right_col: str,
    fmt: str,
    scale: float,
    lexical_systems: Sequence[str] = tuple(DEFAULT_LEXICAL_SYSTEMS),
) -> List[str]:
    """The reference block printed under the six model rows.

    Two kinds of row, shaped differently on purpose. A fine-tuned encoder still
    has a Base and an ABTT variant, so its numbers sit in those two columns and
    the SIF columns stay empty. A lexical baseline has no post-processing axis
    at all, so one value spans its whole metric block rather than being repeated
    four times, which would read as four separate runs. ``lexical`` is None
    unless ``--lexical_csv`` was given (issue #197), and then the block holds
    the fine-tuned row alone.
    """
    lines = [r"\midrule"]
    for label in finetune_labels(finetune):
        lines.append(
            _finetune_row(
                finetune,
                label,
                finetune_left_col,
                finetune_right_col,
                fmt,
                scale,
            )
        )

    if lexical is None:
        return lines

    for key, display in LEXICAL_SYSTEMS:
        if key not in lexical_systems:
            continue
        rows = lexical[lexical["model"] == key]
        if rows.empty:
            raise SystemExit(f"no {key!r} row in the lexical baselines CSV")
        row = rows.iloc[0]
        left = format(float(row[lexical_left_col]) * scale, fmt)
        right = format(float(row[lexical_right_col]) * scale, fmt)
        lines.append(
            f"{display} & \\multicolumn{{4}}{{c}}{{{left}}} "
            f"& \\multicolumn{{4}}{{c}}{{{right}}} \\\\"
        )

    return lines


def render_table(
    best: pd.DataFrame,
    left_banner: str,
    right_banner: str,
    left_col: str,
    right_col: str,
    fmt: str,
    scale: float,
    caption: str,
    label: str,
    reference_lines: Sequence[str],
) -> str:
    lines = [
        HEADER.rstrip("\n"),
        r"\begin{table*}[t]",
        r"\centering",
        # \footnotesize, not \small: the reference block adds rows (one by
        # default, four with --lexical_csv) and the table has to stay inside
        # the page budget alongside five other floats.
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        f"& \\multicolumn{{4}}{{c}}{{\\textbf{{{left_banner}}}}} "
        f"& \\multicolumn{{4}}{{c}}{{\\textbf{{{right_banner}}}}} \\\\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
        r"\textbf{Model} & "
        + " & ".join(label for _, label in METHODS)
        + " & "
        + " & ".join(label for _, label in METHODS)
        + r" \\",
        r"\midrule",
    ]

    for model_id, display in MODELS:
        rows = [
            best[(best["_model_id"] == model_id) & (best["_method"] == method)].iloc[0]
            for method, _ in METHODS
        ]
        left = format_cells([r[left_col] * scale for r in rows], fmt)
        right = format_cells([r[right_col] * scale for r in rows], fmt)
        lines.append(" & ".join([display] + left + right) + r" \\")

    lines += list(reference_lines)

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        r"\end{table*}",
    ]
    return "\n".join(lines) + "\n"


# --- the selected-layers appendix table (issue #219) ------------------------


def _model_layers(best: pd.DataFrame, model_id: str) -> List[str]:
    """The train-selected layer of each setting for one zero-shot model."""
    return [
        str(int(best[(best["_model_id"] == model_id) & (best["_method"] == method)]
                .iloc[0]["layer"]))
        for method, _ in METHODS
    ]


def _finetune_layers(finetune: pd.DataFrame, label: str, layer_col: str) -> List[str]:
    """Base and ABTT layers of one ceiling in the four-column order, SIF empty."""
    base, abtt = _finetune_variant_rows(finetune, label)
    return [str(int(base[layer_col])), "--", str(int(abtt[layer_col])), "--"]


# Printed setting names of tab:selected_layers: the paper calls the uncorrected condition
# "Uncorr.". The retired taskA/taskB headline tables keep METHODS' labels.
SELECTED_LAYERS_LABELS = {"Base": "Uncorr."}

# Column-group row of tab:selected_layers (a constant, so a caption-only re-render can
# splice it into the committed table when the run CSVs are absent).
SELECTED_LAYERS_BANNER = (
    r"& \multicolumn{4}{c}{\textbf{Verification layer}} "
    r"& \multicolumn{4}{c}{\textbf{Identification layer}} \\"
)


def selected_layers_caption() -> str:
    # Caption rewrite of 2026-10-12: the selection rule in one clause, plus the
    # two caption-only reading aids. "No layer is chosen on test" is Section 3.
    return (
        "Train-selected layer behind each encoder cell of Tables~\\ref{tab:headline}, "
        "\\ref{tab:headline_ci} and~\\ref{tab:finetune_ceiling}: the layer of highest "
        "training AUROC (verification layer) or highest training identification accuracy "
        "(identification layer). Layer 1 is the first "
        "transformer block. Fine-tuned rows have no SIF setting."
    )


def render_selected_layers_table(
    best_a: pd.DataFrame, best_b: pd.DataFrame, finetune: pd.DataFrame
) -> str:
    """One compact table of the layer behind every headline cell.

    Same row order as the headline tables (six models, a rule, the fine-tuned
    ceilings), and the same four settings across, once per task. ``best_a``
    and ``best_b`` are the frames the two headline tables are rendered from,
    so the layers here are the layers there by construction; the fine-tuned
    layers come from the same comparison CSVs as the reference rows.
    """
    lines = [
        HEADER.rstrip("\n"),
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{5pt}",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        SELECTED_LAYERS_BANNER,
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
        r"\textbf{Model} & "
        + " & ".join(SELECTED_LAYERS_LABELS.get(label, label) for _, label in METHODS)
        + " & "
        + " & ".join(SELECTED_LAYERS_LABELS.get(label, label) for _, label in METHODS)
        + r" \\",
        r"\midrule",
    ]
    for model_id, display in MODELS:
        cells = _model_layers(best_a, model_id) + _model_layers(best_b, model_id)
        lines.append(" & ".join([display] + cells) + r" \\")
    lines.append(r"\midrule")
    for label in finetune_labels(finetune):
        cells = (
            _finetune_layers(finetune, label, "taskA_layer")
            + _finetune_layers(finetune, label, "taskB_layer")
        )
        lines.append(" & ".join([label] + cells) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        f"\\caption{{{selected_layers_caption()}}}",
        r"\label{tab:selected_layers}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def load_finetune_facts(path: str) -> Optional[dict]:
    """The ``caption_facts`` block of the fine-tuning run's ``run_info.json``.

    Returns None when the file is absent so the caption can still be built,
    without the numbers, from the comparison CSV alone.
    """
    p = Path(path)
    if not p.exists():
        return None
    return json.loads(p.read_text()).get("caption_facts")


def finetune_pairs_clause(facts: Sequence[Optional[dict]]) -> str:
    """How many pairs the fine-tuned rows were trained on, read from the runs.

    The caption used to say "the 565 positive train pairs", which is the number
    available; a run trains on what is left after the directory-level dev carve
    (issue #185, review item 6). Quoting the runs' own counts keeps the caption
    from drifting when the carve or the split changes.

    Every ceiling is carved from one split with one seed, so the counts agree
    and the caption states them once. If a future run breaks that, the clause
    falls back to the number-free phrasing rather than quoting one model's
    counts for all of them.
    """
    known = [f for f in facts if f]
    if not known:
        return "the positive train pairs left by a directory-level dev carve"
    keys = ("n_fit_pairs", "n_all_train_pairs", "n_dev_dirs")
    shared = {k: {f[k] for f in known} for k in keys}
    if any(len(v) != 1 for v in shared.values()):
        return "the positive train pairs left by a directory-level dev carve"
    return (
        f"{shared['n_fit_pairs'].pop()} of the {shared['n_all_train_pairs'].pop()} "
        f"positive train pairs (a {shared['n_dev_dirs'].pop()}-directory dev carve "
        f"takes the rest)"
    )


def lexical_rows_phrase(lexical_systems: Sequence[str]) -> str:
    """How the caption names the lexical rows it prints."""
    systems = list(lexical_systems)
    if systems == [TFIDF_KEY]:
        return (
            "the character 3--5-gram TF-IDF reference (TF-IDF char 3--5), "
            "fitted on train files"
        )
    words = {1: "one", 2: "two", 3: "three"}
    return f"{words.get(len(systems), len(systems))} lexical baselines fitted on train files"


def reference_caption(
    comparison: str,
    facts: Sequence[Optional[dict]] = (),
    with_lexical: bool = False,
    model_names: Sequence[str] = ("LaTa",),
    lexical_systems: Sequence[str] = tuple(DEFAULT_LEXICAL_SYSTEMS),
) -> str:
    """The sentences that explain the reference block.

    The first says what the rows are, with the fine-tuning pair count taken
    from the run (``facts``) and a pointer to the appendix that gives the
    setup. ``comparison`` is one sentence, derived from the cells by the
    caller, that states how the reference rows sit against the model rows, so
    a re-run cannot ship new numbers under old prose. The fine-tuning ceiling
    is a finding at this training budget, not a bar cleared (issue #176).

    With ``with_lexical`` (the rebuttal variant, issue #197) the caption also
    names the three lexical rows and closes with the framing constraint from
    issues #119 and #176: no caption may imply that the embeddings beat
    surface matching on this corpus. Without it the paper carries no
    comparison against surface matching, so it says nothing either way.
    """
    names = _and_list(list(model_names))
    if not with_lexical:
        # "a reference system" for one ceiling, "reference systems" for more:
        # the article has to go with the plural, not just the noun.
        opening = (
            "a reference system" if len(model_names) == 1 else "reference systems"
        )
        return (
            f" Below the rule, {opening} on the same split with "
            "the same evaluation code: " + names + " fine-tuned contrastively on "
            + finetune_pairs_clause(facts)
            + ", a ceiling at this training budget (setup: "
            "Appendix~\\ref{app:reference_systems}). "
            + comparison
        )
    return (
        " Below the rule, reference systems on the same split with the same "
        "evaluation code: " + names + " fine-tuned contrastively on "
        + finetune_pairs_clause(facts)
        + ", a ceiling at this training budget, and "
        + lexical_rows_phrase(lexical_systems)
        + " (both setups: Appendix~\\ref{app:reference_systems}). "
        + comparison
        # The fine-tuned rows in the same table can exceed the lexical row,
        # so the closing sentence speaks about the zero-shot rows only, and
        # never implies that any embedding row beats surface overlap (#235).
        + " The zero-shot rows diagnose where the retrieval signal sits inside "
        "encoders; they are not offered as retrievers that beat surface overlap."
    )


def _lexical_value(lexical: pd.DataFrame, key: str, col: str) -> float:
    rows = lexical[lexical["model"] == key]
    if rows.empty:
        raise SystemExit(f"no {key!r} row in the lexical baselines CSV")
    return float(rows.iloc[0][col])


def _finetune_value(finetune: pd.DataFrame, csv_label: str, col: str) -> float:
    rows = finetune[finetune["system"] == csv_label]
    if rows.empty:
        raise SystemExit(f"no {csv_label!r} row in the fine-tuning ceiling CSV")
    return float(rows.iloc[0][col])


def level_word(diff: float, tolerance: float) -> str:
    """'level with' inside the seed spread, otherwise 'above' or 'below'.

    Issue #176: a 0.1-point single-seed difference against seed standard
    deviations of up to 1.0 is not a lead, so the caption may only say
    'above' or 'below' when the difference clears ``tolerance``.
    """
    if abs(diff) <= tolerance:
        return "level with"
    return "above" if diff > 0 else "below"


def task_a_comparison(
    best: pd.DataFrame, lexical: Optional[pd.DataFrame], finetune: pd.DataFrame
) -> str:
    """One sentence on the reference rows of the Task A table, from its cells.

    Without ``lexical`` the sentence covers the fine-tuned row alone.
    """
    abtt_best = float(best[best["_method"] == "abtt_optimal"]["aucroc"].max())
    labels = finetune_labels(finetune)

    def move(label: str) -> Tuple[float, float, float, float]:
        return (
            _finetune_value(finetune, label, "taskA_aucroc"),
            _finetune_value(finetune, label + ABTT_SUFFIX, "taskA_aucroc"),
            _finetune_value(finetune, label, "taskA_cosine_gap"),
            _finetune_value(finetune, label + ABTT_SUFFIX, "taskA_cosine_gap"),
        )

    if len(labels) == 1:
        # One ceiling keeps the published wording exactly, so adding the
        # machinery for a second model does not rewrite a shipped caption.
        ft_base, ft_abtt, ft_base_gap, ft_abtt_gap = move(labels[0])
        finetune_clause = (
            f"ABTT moves the fine-tuned encoder's AUROC from {ft_base:.3f} to "
            f"{ft_abtt:.3f} while moving its gap from {ft_base_gap:.3f} to "
            f"{ft_abtt_gap:.3f}."
        )
    else:
        moves = []
        for label in labels:
            ft_base, ft_abtt, ft_base_gap, ft_abtt_gap = move(label)
            moves.append(
                f"{ft_base:.3f} to {ft_abtt:.3f} for {short_name(label)} "
                f"(gap {ft_base_gap:.3f} to {ft_abtt_gap:.3f})"
            )
        finetune_clause = (
            "ABTT moves the fine-tuned encoders' AUROC " + _and_list(moves) + "."
        )
    if lexical is None:
        return finetune_clause
    tfidf = _lexical_value(lexical, "TF-IDF char 3-5", "aucroc")
    return (
        f"TF-IDF char 3--5 is {level_word(tfidf - abtt_best, 0.001)} the best "
        f"zero-shot ABTT AUROC ({tfidf:.3f} against {abtt_best:.3f}), and "
        + finetune_clause
    )


def task_b_comparison(
    best: pd.DataFrame, lexical: Optional[pd.DataFrame], finetune: pd.DataFrame
) -> str:
    """One sentence on the reference rows of the Task B table, from its cells.

    ``tolerance`` is one point: the five-seed standard deviations of the
    SIF+ABTT cells reach 1.0, so a smaller single-seed difference is 'level'.
    Without ``lexical`` the sentence covers the fine-tuned row alone.
    """
    abtt = best[best["_method"] == "abtt_optimal"]
    assign = 100.0 * abtt["overall_assignment_acc"]
    dir1 = 100.0 * abtt["dir_acc_at_1"]
    labels = finetune_labels(finetune)

    def placement(label: str) -> Tuple[float, float, str]:
        """Where one ceiling sits against the zero-shot ABTT cells.

        Derived per model from the cells, so a second ceiling that clears a
        cell the first one did not must change the sentence rather than
        inherit "below everything".
        """
        ft_assign = 100.0 * _finetune_value(
            finetune, label + ABTT_SUFFIX, "taskB_assignment_acc"
        )
        ft_dir1 = 100.0 * _finetune_value(
            finetune, label + ABTT_SUFFIX, "taskB_dir_acc_at_1"
        )
        if ft_assign < assign.min() and ft_dir1 < dir1.min():
            where = "below every zero-shot ABTT cell"
        elif ft_assign > assign.max() and ft_dir1 > dir1.max():
            where = "above every zero-shot ABTT cell"
        else:
            where = "inside the zero-shot ABTT range"
        return ft_assign, ft_dir1, where

    if len(labels) == 1:
        # One ceiling keeps the published wording exactly.
        ft_assign, ft_dir1, where = placement(labels[0])
        finetune_clause = (
            f"the fine-tuned encoder with ABTT ({ft_assign:.1f} and {ft_dir1:.1f}) "
            f"is {where} ({assign.min():.1f} to {assign.max():.1f} and "
            f"{dir1.min():.1f} to {dir1.max():.1f})."
        )
    else:
        placements = []
        for label in labels:
            ft_assign, ft_dir1, where = placement(label)
            placements.append(
                f"{where} for {short_name(label)} ({ft_assign:.1f} and {ft_dir1:.1f})"
            )
        finetune_clause = (
            "the fine-tuned encoders with ABTT sit " + _and_list(placements)
            + f", against cells spanning {assign.min():.1f} to {assign.max():.1f} "
            f"and {dir1.min():.1f} to {dir1.max():.1f}; these are point comparisons, "
            "and Appendix~\\ref{app:ci_pq} gives their bootstrap intervals."
        )
    if lexical is None:
        return finetune_clause[0].upper() + finetune_clause[1:]
    tf_assign = 100.0 * _lexical_value(lexical, "TF-IDF char 3-5", "overall_assignment_acc")
    tf_dir1 = 100.0 * _lexical_value(lexical, "TF-IDF char 3-5", "dir_acc_at_1")
    # "level with" inside the seed spread. The directory-level bootstrap of
    # issue #233 agrees: TF-IDF minus each of the two best zero-shot ABTT cells
    # (Qwen3-0.6B and KaLM-mini, tied at 89.4) is +0.5 DirAcc@1, with 95%
    # intervals of -1.4 to 2.5 and -1.3 to 2.3, so it is statistically level.
    standing = level_word(tf_assign - assign.max(), 1.0)
    return (
        f"TF-IDF char 3--5 is {standing} the "
        f"best zero-shot ABTT cell ({tf_assign:.1f} against {assign.max():.1f} assignment "
        f"accuracy, {tf_dir1:.1f} against {dir1.max():.1f} directory accuracy at "
        f"rank 1), and " + finetune_clause
    )


def task_a_caption(
    best: pd.DataFrame,
    lexical: Optional[pd.DataFrame],
    finetune: pd.DataFrame,
    facts: Sequence[Optional[dict]] = (),
    lexical_systems: Sequence[str] = tuple(DEFAULT_LEXICAL_SYSTEMS),
) -> str:
    base = best[best["_method"] == "baseline"]["aucroc"]
    abtt = best[best["_method"] == "abtt_optimal"]["aucroc"]
    return (
        "Task A pairwise duplicate detection for all six models under four "
        "post-processing settings. Each cell is a test-set score at the layer "
        "chosen by training-set AUROC, listed in Table~\\ref{tab:selected_layers}; "
        "ABTT uses $D$ tuned on train. Baseline AUROC spans "
        f"{base.min():.3f} to {base.max():.3f}, and ABTT lifts every model into a "
        f"{abtt.min():.3f} to {abtt.max():.3f} band. Cosine gap is defined in "
        "Section~\\ref{sec:tasks}. Per-layer "
        "grids: Appendix Tables~\\ref{tab:taskA_main}, \\ref{tab:taskA_appendix}, "
        "and~\\ref{tab:taskA_appendix_sif}."
        + reference_caption(
            task_a_comparison(best, lexical, finetune),
            facts,
            with_lexical=lexical is not None,
            model_names=[short_name(l) for l in finetune_labels(finetune)],
            lexical_systems=lexical_systems,
        )
    )


def task_b_takeaway(best: pd.DataFrame) -> str:
    """The caption's one-sentence result (issue #235 item 13), read off the
    cells: how far ABTT narrows the cross-model spread of directory accuracy
    at rank 1. Spreads come from the printed (rounded) cells, so the sentence
    cannot disagree with the table in the last digit."""
    base = 100.0 * best[best["_method"] == "baseline"]["dir_acc_at_1"]
    abtt = 100.0 * best[best["_method"] == "abtt_optimal"]["dir_acc_at_1"]
    b_lo, b_hi = round(float(base.min()), 1), round(float(base.max()), 1)
    a_lo, a_hi = round(float(abtt.min()), 1), round(float(abtt.max()), 1)
    return (
        f" Baseline directory accuracy at rank 1 spans {b_lo:.1f} to {b_hi:.1f} "
        f"across models ({b_hi - b_lo:.1f} points), and ABTT narrows it to "
        f"{a_lo:.1f} to {a_hi:.1f} ({a_hi - a_lo:.1f} points)."
    )


def task_b_caption(
    results: pd.DataFrame,
    best: pd.DataFrame,
    lexical: Optional[pd.DataFrame],
    finetune: pd.DataFrame,
    facts: Sequence[Optional[dict]] = (),
    lexical_systems: Sequence[str] = tuple(DEFAULT_LEXICAL_SYSTEMS),
) -> str:
    row = results.iloc[0]
    prior = 100.0 * float(row["n_existing"]) / float(row["n_test"])
    return (
        "Task B autonomous routing for all six models under four post-processing "
        "settings, in percent."
        + task_b_takeaway(best)
        + " Each cell is a test-set score at the layer chosen "
        "by training-set directory accuracy at rank 1, listed in "
        "Table~\\ref{tab:selected_layers}. "
        "Assignment accuracy scores the existing-versus-new decision alone, "
        "comparing each file's maximum cosine against the train-fit threshold "
        "$\\tau$; a degenerate threshold that routes everything as existing "
        f"already attains the {prior:.1f} percent class prior. Directory accuracy "
        "at rank 1 requires the correct directory, so read the two columns "
        "together. Per-layer grids: Appendix "
        "Tables~\\ref{tab:taskB_routing_main}, \\ref{tab:taskB_routing_appendix}, "
        "and~\\ref{tab:taskB_routing_appendix_sif}."
        + reference_caption(
            task_b_comparison(best, lexical, finetune),
            facts,
            with_lexical=lexical is not None,
            model_names=[short_name(l) for l in finetune_labels(finetune)],
            lexical_systems=lexical_systems,
        )
    )


def main() -> None:
    args = parse_args()
    results = pd.read_csv(args.results_csv)
    lexical = None
    if not args.no_lexical:
        if not Path(args.lexical_csv).exists():
            raise SystemExit(
                f"no lexical baselines CSV at {args.lexical_csv}; the paper's "
                "tables print its TF-IDF row. Pass --lexical_csv, or --no_lexical "
                "to build the tables without it."
            )
        lexical = pd.read_csv(args.lexical_csv)
    lexical_systems = args.lexical_system or list(DEFAULT_LEXICAL_SYSTEMS)
    finetune_csvs = args.finetune_csv or DEFAULT_FINETUNE_CSVS
    finetune = pd.concat(
        [pd.read_csv(path) for path in finetune_csvs], ignore_index=True
    )
    facts = [
        load_finetune_facts(path)
        for path in (args.finetune_run_info or DEFAULT_FINETUNE_RUN_INFOS)
    ]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    best_a = best_rows(results, args.repr_name, "train_aucroc")
    task_a = render_table(
        best_a,
        left_banner="Task A AUROC",
        right_banner="Task A cosine gap",
        left_col="aucroc",
        right_col="gap",
        fmt=".3f",
        scale=1.0,
        caption=task_a_caption(best_a, lexical, finetune, facts, lexical_systems),
        label="tab:taskA_headline",
        reference_lines=reference_rows(
            lexical,
            finetune,
            lexical_left_col="aucroc",
            lexical_right_col="gap",
            finetune_left_col="taskA_aucroc",
            finetune_right_col="taskA_cosine_gap",
            fmt=".3f",
            scale=1.0,
            lexical_systems=lexical_systems,
        ),
    )
    (out_dir / "taskA_headline.tex").write_text(task_a)
    print(f"Wrote {out_dir / 'taskA_headline.tex'}")

    best_b = best_rows(results, args.repr_name, "train_dir_acc_at_1")
    task_b = render_table(
        best_b,
        left_banner="Assignment accuracy",
        right_banner="Directory accuracy @1",
        left_col="overall_assignment_acc",
        right_col="dir_acc_at_1",
        fmt=".1f",
        scale=100.0,
        caption=task_b_caption(
            results, best_b, lexical, finetune, facts, lexical_systems
        ),
        label="tab:taskB_headline",
        reference_lines=reference_rows(
            lexical,
            finetune,
            lexical_left_col="overall_assignment_acc",
            lexical_right_col="dir_acc_at_1",
            finetune_left_col="taskB_assignment_acc",
            finetune_right_col="taskB_dir_acc_at_1",
            fmt=".1f",
            scale=100.0,
            lexical_systems=lexical_systems,
        ),
    )
    (out_dir / "taskB_headline.tex").write_text(task_b)
    print(f"Wrote {out_dir / 'taskB_headline.tex'}")

    layers = render_selected_layers_table(best_a, best_b, finetune)
    (out_dir / "selected_layers.tex").write_text(layers)
    print(f"Wrote {out_dir / 'selected_layers.tex'}")


if __name__ == "__main__":
    main()
