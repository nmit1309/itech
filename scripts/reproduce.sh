#!/usr/bin/env bash
# Reproduce the tables and figures of paper/ (one target each) and check the numbers registry.
#
#   bash scripts/reproduce.sh list          # targets, time, inputs
#   bash scripts/reproduce.sh fast          # every fast target (from locked predictions / locked intermediates), then check
#   bash scripts/reproduce.sh <target>      # one target
#
# Run from smartcoach-model/ with the venv active, on a clean commit (the scripts refuse a dirty tree).
# Data are not in git: see README.md "Tái lập" for what must be on disk (data/real, data/external/pbp, the
# locked intermediates). Targets marked MANUAL are either > 10 minutes or read hand labels; they only print the
# command (run them yourself in a separate terminal).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
STAMP=$(date +%Y%m%d_%H%M%S)

say() { printf '\n== %s\n' "$*"; }

# ------------------------------------------------------------------ fast targets (seconds to ~1 minute)
table_3d1() {  # paper/tables/table_3d1_selection.md, paper/limitations_3d1.md  (~1 min; trains M4 out-of-fold)
  say "table_3d1: OOF M4 cross-fitting + selection check (crossfit_3d1.py), ~1 min"
  if [ -e outputs/3d/tactic_oof.parquet ]; then
    echo "outputs/3d/tactic_oof.parquet exists (crossfit_3d1.py writes it once): comparing it only"
  else
    $PY scripts/crossfit_3d1.py --out "outputs/3d/repro_crossfit_$STAMP"
    $PY scripts/compare_outputs.py reports/3d1/output_sha256.txt "outputs/3d/repro_crossfit_$STAMP" \
      selection_check.json selection_numeric.csv selection_start_type.csv selection_tactic_by_drop_kind.csv \
      selection_tactic_share.csv selection_time_cell.csv --prefix crossfit_run1/
  fi
  $PY scripts/compare_outputs.py reports/3d1/output_sha256.txt outputs/3d tactic_oof.parquet
}

table_3d2() {  # paper/tables/table_3d2_context_usage.md, paper/limitations_3d2.md  (~10 s)
  say "table_3d2: usage by context (context_usage_3d2.py --no-hand-labels), ~10 s"
  if [ -e outputs/3d/context_usage.json ]; then
    echo "outputs/3d/context_usage.json exists (the script writes it once): move it away to rerun"; return 1
  fi
  $PY scripts/context_usage_3d2.py --no-hand-labels --out "outputs/3d/repro_context_$STAMP"
  $PY scripts/compare_outputs.py reports/3d2/output_sha256.txt "outputs/3d/repro_context_$STAMP" \
    usage_by_dimension.csv comparisons.csv team_share.csv team_spearman.csv gate_b3_per_game.csv gate_b2_crosstab.csv
  echo "(correction matrix not recomputed: it reads hand labels; its numbers come from the locked reports/3d2/summary.json)"
}

supp_3d2() {  # reports/3d-2_report.md section "3d-2 bổ sung"  (~10 s)
  say "supp_3d2: 3d-2 supplement (context_usage_3d2_supp.py), ~10 s"
  $PY scripts/context_usage_3d2_supp.py --out "outputs/3d/repro_supp_$STAMP"
  $PY scripts/compare_outputs.py reports/3d2/supplement/output_sha256.txt "outputs/3d/repro_supp_$STAMP" \
    feature_context_spearman.csv correction_ci.csv team_spearman_ci.csv global_shares.csv weak_by_forced.csv c1_no_buzzer.csv
}

paper_35b() {  # paper/tables/table_human_eval.md, paper/tables/table_label_audit.md  (~2 s, from committed metric files)
  say "paper_35b: tables from the locked 3.5b metric files (paper_tables_35b.py), ~2 s"
  $PY scripts/paper_tables_35b.py --metrics-dir reports/3.5b/metrics > /dev/null
  git diff --exit-code --stat -- paper/tables/table_human_eval.md paper/tables/table_label_audit.md \
    && echo "SAME: paper/tables/table_human_eval.md, paper/tables/table_label_audit.md"
}

table_35c() {  # paper/tables/table_35c_exploratory.md  (~1 s: verbatim copy of the locked 3.5c output)
  say "table_35c: paper table = verbatim copy of reports/3.5c/run1/tables_35c.md"
  $PY scripts/compare_outputs.py --text reports/3.5c/run1/tables_35c.md paper/tables/table_35c_exploratory.md --skip-got 4
}

figure_confusion() {  # paper/figures/confusion_best.png
  say "figure_confusion: MANUAL (error_analysis_35b.py reads hand labels)"
  echo "  python scripts/error_analysis_35b.py"
}

derived() {  # reports/derived_numbers.json  (~5 s)
  say "derived: recompute derived numbers (derive_numbers.py --check), ~5 s"
  $PY scripts/derive_numbers.py --check
}

check() {  # numbers registry  (~3 s)
  say "check: numbers registry (check_numbers.py)"
  $PY scripts/check_numbers.py
}

# ------------------------------------------------------------------ MANUAL targets (print the command only)
manual_score_35b() {  # outputs/3.5b/metrics (source of table_human_eval)  -- reads hand labels
  say "MANUAL score_35b (reads hand labels; rescoring from the 23 locked prediction files, ~2-5 min)"
  echo "  python scripts/evaluate_stage2_single.py score --single-annotator --out outputs/rescore/<run>"
}
manual_analysis_35c() {  # outputs/3.5c/run1 (source of table_35c)  -- reads hand labels
  say "MANUAL analysis_35c (reads hand labels, ~1-3 min)"
  echo "  python scripts/analysis_35c.py --out outputs/3.5c/<run>"
}
manual_audit_35b0() {  # reports/3.5b-0 (source of table_label_audit)  -- reads hand labels
  say "MANUAL audit_35b0 (reads hand labels; 20000 permutations, a few minutes)"
  echo "  python scripts/audit_stage2_labels.py --report-out outputs/rescore/audit_<run>"
}
manual_join_run2() {  # outputs/3d0/join_run2 (input of table_3d1 / table_3d2)  ~8 min
  say "MANUAL join_run2 (PBP join, lần nối 2, ~8 min; locked intermediate)"
  echo "  python scripts/join_pbp_3d0_v2.py --out outputs/3d0/<run>"
}
manual_data() {  # data/real (possessions, index, weak labels)  > 10 min
  say "MANUAL data pipeline (> 10 min: 60 SportVU games)"
  echo "  python scripts/extract_real_games.py"
  echo "  python scripts/build_real_possessions.py"
  echo "  python scripts/check_real_possessions.py"
  echo "  python scripts/run_weak_labeler.py"
}
manual_models_35b() {  # M1-M6 checkpoints and the 23 locked prediction files  > 10 min, reads hand labels at predict
  say "MANUAL models 3.5b (> 10 min; predict reads hand labels and was run ONCE: do not rerun predict)"
  echo "  python scripts/run_weak_baselines.py tabular --require-clean --out runs/weak_baselines_35b_B0"
  echo "  cmd /c start /low /wait python scripts/run_stage35a_queue.py --queue sequence_queue_35b_B0 --max-jobs 3"
}

list() {
  cat <<'EOF'
target            output (paper/ or source)                                   time     kind
table_3d1         table_3d1_selection.md, limitations_3d1.md                  ~1 min   fast (retrains OOF M4 if absent)
table_3d2         table_3d2_context_usage.md, limitations_3d2.md              ~10 s    fast (no hand label)
supp_3d2          reports/3d-2_report.md "3d-2 bổ sung"                       ~10 s    fast
paper_35b         table_human_eval.md, table_label_audit.md                   ~2 s     fast (committed metric files)
table_35c         table_35c_exploratory.md                                    ~1 s     fast (verbatim copy check)
derived           reports/derived_numbers.json                                ~5 s     fast
check             numbers registry                                            ~3 s     fast
figure_confusion  figures/confusion_best.png                                  ~1 min   MANUAL (hand labels)
manual_score_35b  outputs/3.5b/metrics                                        2-5 min  MANUAL (hand labels)
manual_analysis_35c outputs/3.5c/run1                                         1-3 min  MANUAL (hand labels)
manual_audit_35b0 reports/3.5b-0                                              minutes  MANUAL (hand labels)
manual_join_run2  outputs/3d0/join_run2                                       ~8 min   MANUAL (locked intermediate)
manual_data       data/real                                                   > 10 min MANUAL
manual_models_35b runs/*_B0, outputs/3.5b/preds                               > 10 min MANUAL
EOF
}

fast() { table_3d1; table_3d2; supp_3d2; paper_35b; table_35c; derived; check; }

target=${1:-list}
case "$target" in
  list|fast|table_3d1|table_3d2|supp_3d2|paper_35b|table_35c|figure_confusion|derived|check|manual_*) "$target" ;;
  *) echo "unknown target $target"; list; exit 2 ;;
esac
