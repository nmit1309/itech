#!/usr/bin/env bash
# Reproduce the tables and figures of paper/ (one target each) and check the numbers registry.
#
#   bash scripts/reproduce.sh list          # targets, time, inputs
#   bash scripts/reproduce.sh fast          # every fast target (from locked predictions / locked intermediates), then check
#   bash scripts/reproduce.sh <target>      # one target
#
# Run from smartcoach-model/ with the venv active, on a clean commit (the scripts refuse a dirty tree).
# Data are not in git: see README.md "Tái lập" for what must be on disk (data/real, data/external/pbp, the
# locked intermediates). EVERY target writes only under repro/<target>/<stamp>/ (gitignored) or a temporary clone
# there, never into the locked data/, runs/, outputs/, reports/, paper/ or configs/, and ends with KHỚP/LỆCH lines
# against the locked files. Targets marked MANUAL are > 10 minutes or read hand labels: run them yourself.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
STAMP=$(date +%Y%m%d_%H%M%S)

say() { printf '\n== %s\n' "$*"; }

# ------------------------------------------------------------------ fast targets (seconds to ~1 minute)
REPRO=repro

table_3d1() {  # paper/tables/table_3d1_selection.md, paper/limitations_3d1.md  (~1 min; retrains M4 out-of-fold)
  local d="$REPRO/table_3d1/$STAMP"
  say "table_3d1: OOF M4 cross-fitting + selection check (crossfit_3d1.py), ~1 min -> $d"
  $PY scripts/crossfit_3d1.py --out "$d" --oof-path "$d/tactic_oof.parquet"
  $PY scripts/compare_outputs.py reports/3d1/output_sha256.txt "$d" \
    selection_check.json selection_numeric.csv selection_start_type.csv selection_tactic_by_drop_kind.csv \
    selection_tactic_share.csv selection_time_cell.csv --prefix crossfit_run1/
  $PY scripts/compare_outputs.py reports/3d1/output_sha256.txt "$d" tactic_oof.parquet
  # The later targets read the locked OOF at outputs/3d/tactic_oof.parquet. In a fresh clone it is absent: the
  # rebuilt file is put there only if that path is EMPTY and its sha256 matched the locked one (never overwritten).
  if [ ! -e outputs/3d/tactic_oof.parquet ]; then
    mkdir -p outputs/3d && cp "$d/tactic_oof.parquet" outputs/3d/tactic_oof.parquet
    echo "outputs/3d/tactic_oof.parquet was absent: placed the rebuilt file (sha256 KHỚP above)"
  fi
}

table_3d2() {  # paper/tables/table_3d2_context_usage.md, paper/limitations_3d2.md  (~10 s)
  local d="$REPRO/table_3d2/$STAMP"
  say "table_3d2: usage by context (context_usage_3d2.py --no-hand-labels), ~10 s -> $d"
  $PY scripts/context_usage_3d2.py --no-hand-labels --out "$d" --usage-json "$d/context_usage.json"
  $PY scripts/compare_outputs.py reports/3d2/output_sha256.txt "$d" \
    usage_by_dimension.csv comparisons.csv team_share.csv team_spearman.csv gate_b3_per_game.csv gate_b2_crosstab.csv
  echo "(correction matrix not recomputed: it reads hand labels; its numbers come from the locked reports/3d2/summary.json)"
}

supp_3d2() {  # reports/3d-2_report.md section "3d-2 bổ sung"  (~10 s)
  local d="$REPRO/supp_3d2/$STAMP"
  say "supp_3d2: 3d-2 supplement (context_usage_3d2_supp.py), ~10 s -> $d"
  $PY scripts/context_usage_3d2_supp.py --out "$d"
  $PY scripts/compare_outputs.py reports/3d2/supplement/output_sha256.txt "$d" \
    feature_context_spearman.csv correction_ci.csv team_spearman_ci.csv global_shares.csv weak_by_forced.csv c1_no_buzzer.csv
}

paper_35b() {  # paper/tables/table_human_eval.md, paper/tables/table_label_audit.md  (~2 s, from committed metric files)
  local d="$REPRO/paper_35b/$STAMP"
  say "paper_35b: tables from the locked 3.5b metric files (paper_tables_35b.py), ~2 s -> $d"
  $PY scripts/paper_tables_35b.py --metrics-dir reports/3.5b/metrics --out-dir "$d" > /dev/null
  $PY scripts/compare_outputs.py --dirs paper/tables "$d" table_human_eval.md table_label_audit.md
}

table_35c() {  # paper/tables/table_35c_exploratory.md  (~1 s: verbatim copy of the locked 3.5c output)
  say "table_35c: paper table = verbatim copy of reports/3.5c/run1/tables_35c.md"
  $PY scripts/compare_outputs.py --text reports/3.5c/run1/tables_35c.md paper/tables/table_35c_exploratory.md --skip-got 4
}

derived() {  # reports/derived_numbers.json  (~5 s)
  say "derived: recompute derived numbers (derive_numbers.py --check), ~5 s"
  $PY scripts/derive_numbers.py --check
}

check() {  # numbers registry  (~3 s)
  say "check: numbers registry (check_numbers.py)"
  $PY scripts/check_numbers.py
}

# ------------------------------------------------------------------ MANUAL targets (you run them)
# > 10 min or reading hand labels. Same rule: output only under repro/<target>/<stamp>/ or a clone of HEAD there.

new_clone() {  # $1 = dir; clone of HEAD, its code used through PYTHONPATH (not the editable install)
  git clone --quiet --no-hardlinks . "$1/clone"
  git -C "$1/clone" log --oneline -1
}

figure_confusion() {  # paper/figures/confusion_best.png  (~1 min, reads hand labels)
  local d="$REPRO/figure_confusion/$STAMP"
  say "MANUAL figure_confusion (error_analysis_35b.py reads hand labels) -> $d"
  $PY scripts/error_analysis_35b.py --out-dir "$d"
  $PY scripts/compare_outputs.py --dirs paper/figures "$d/paper_figures" confusion_best.png || true
  $PY scripts/compare_outputs.py --dirs outputs/3.5b/metrics "$d" error_analysis.json error_analysis.md || true
}
manual_score_35b() {  # reports/3.5b/metrics (source of table_human_eval)  2-5 min, hand labels
  local d="$REPRO/manual_score_35b/$STAMP"
  say "MANUAL score_35b: rescoring from the 23 LOCKED prediction files (no predict) -> $d"
  $PY scripts/evaluate_stage2_single.py score --single-annotator --out "$d/metrics" --private-out "$d/private"
  $PY scripts/compare_outputs.py --dirs reports/3.5b/metrics "$d/metrics" metrics.csv summary.csv paired.csv info.json || true
}
manual_analysis_35c() {  # reports/3.5c/run1 (source of table_35c)  1-3 min, hand labels
  local d="$REPRO/manual_analysis_35c/$STAMP"
  say "MANUAL analysis_35c -> $d"
  $PY scripts/analysis_35c.py --out "$d"
  $PY scripts/compare_outputs.py --dirs reports/3.5c/run1 "$d" \
    1a_paired.csv 1a_per_seed.csv 1a_summary.csv 1b_gaps.csv 1c_points.csv info.json tables_35c.md || true
}
manual_audit_35b0() {  # reports/3.5b-0, configs/eval_sets_3.5b.yaml (source of table_label_audit)  minutes, hand labels
  local d="$REPRO/manual_audit_35b0/$STAMP"
  say "MANUAL audit_35b0 (20000 permutations) -> $d"
  mkdir -p "$d"
  $PY scripts/audit_stage2_labels.py --private-out "$d/private" --report-out "$d/report" \
    --eval-sets-out "$d/eval_sets_3.5b.yaml" > "$d/stdout.txt"
  $PY scripts/compare_outputs.py --dirs reports/3.5b-0 "$d/report" audit.json tables.md || true
  $PY scripts/compare_outputs.py --dirs configs "$d" eval_sets_3.5b.yaml || true
}
manual_join_run2() {  # outputs/3d0/join_run2 (input of table_3d1 / table_3d2)  ~8 min
  local d="$REPRO/manual_join_run2/$STAMP"
  say "MANUAL join_run2 (PBP join, lần nối 2, ~8 min) -> $d"
  $PY scripts/join_pbp_3d0_v2.py --out "$d"
  $PY scripts/compare_join_run2.py "$d" || true
}
manual_data() {  # data/real (possessions, index, weak labels)  > 10 min (60 SportVU games), in a clone of HEAD
  local d="$REPRO/manual_data/$STAMP"
  say "MANUAL data pipeline in a clone of HEAD -> $d/clone (the SportVU archives are only read)"
  mkdir -p "$d"; new_clone "$d"
  local arch; arch="$(cd .. && pwd -W)/NBA-Player-Movements-master/data/2016.NBA.Raw.SportVU.Game.Logs"
  # same config with archive_dir made absolute (the clone has no ../NBA-Player-Movements-master), kept outside the clone
  $PY -c 'import sys, yaml
cfg = yaml.safe_load(open("configs/possession.yaml", encoding="utf-8"))
cfg["extraction"]["archive_dir"] = sys.argv[2]
yaml.safe_dump(cfg, open(sys.argv[1], "w", encoding="utf-8"), allow_unicode=True, sort_keys=False)' "$d/possession.yaml" "$arch"
  local cfg; cfg="$(cd "$d" && pwd -W)/possession.yaml"
  ( cd "$d/clone" && export PYTHONPATH="$(pwd -W)/src" &&
    $PY scripts/extract_real_games.py --config "$cfg" &&
    $PY scripts/build_real_possessions.py --config "$cfg" &&
    $PY scripts/check_real_possessions.py --config "$cfg" &&
    $PY scripts/run_weak_labeler.py )
  $PY scripts/compare_outputs.py --dirs data/real "$d/clone/data/real" \
    possessions_unlabeled.pkl possessions_index.csv audit.json weak_labels.csv || true
  $PY scripts/compare_outputs.py --dirs docs "$d/clone/docs" real_games_manifest.csv real_games_rejected.csv || true
}
manual_models_35b() {  # M1-M6 checkpoints (runs/weak_baselines_35b_B0, runs/stage35b_B0_convergence)  > 10 min
  local d="$REPRO/manual_models_35b/$STAMP"
  say "MANUAL models 3.5b: TRAINING ONLY, in a clone of HEAD -> $d/clone (never predict; no hand label in the clone)"
  mkdir -p "$d"; new_clone "$d"
  # inputs copied, not linked; the exclusion list is data/splits/excluded_ids_602.csv (committed, ids only)
  mkdir -p "$d/clone/data/real" "$d/clone/runs"
  cp data/real/possessions_unlabeled.pkl data/real/weak_labels.csv "$d/clone/data/real/"
  cp runs/stage35b_B0_plan.json "$d/clone/runs/"
  ( cd "$d/clone" && export PYTHONPATH="$(pwd -W)/src" &&
    $PY scripts/run_weak_baselines.py tabular --require-clean --out runs/weak_baselines_35b_B0 &&
    cmd //c "start /low /wait $PY scripts/run_stage35a_queue.py --queue sequence_queue_35b_B0 --max-jobs 3" )
  $PY scripts/compare_outputs.py --sha-json reports/3.5b-B0/checkpoint_sha256.json \
    "$d/clone/runs/weak_baselines_35b_B0/runs" "$d/clone/runs/stage35b_B0_convergence/runs" || true
  for r in C5_xgboost_all21_s42 C5_xgboost_noncircular7_s42; do
    $PY scripts/compare_outputs.py --dirs "runs/weak_baselines_35b_B0/runs/$r" \
      "$d/clone/runs/weak_baselines_35b_B0/runs/$r" fit_ids.json test_metrics.json || true
  done
  $PY scripts/compare_outputs.py --dirs runs/stage35b_B0_convergence/runs/C5_lstm_resample32_h64_e40_s42 \
    "$d/clone/runs/stage35b_B0_convergence/runs/C5_lstm_resample32_h64_e40_s42" fit_ids.json test_metrics.json || true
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
--- MANUAL (you run them): output only under repro/<target>/<stamp>/, then KHỚP/LỆCH vs the locked files
figure_confusion  figures/confusion_best.png                                  ~1 min   hand labels
manual_score_35b  reports/3.5b/metrics (from the 23 locked predictions)       2-5 min  hand labels, no predict
manual_analysis_35c reports/3.5c/run1                                         1-3 min  hand labels
manual_audit_35b0 reports/3.5b-0, configs/eval_sets_3.5b.yaml                 minutes  hand labels
manual_join_run2  outputs/3d0/join_run2 (gates G1-G3 + sha256)                ~8 min
manual_data       data/real (clone of HEAD)                                   > 10 min
manual_models_35b runs/*_B0 checkpoints (clone of HEAD, training only)        > 10 min
EOF
}

fast() { table_3d1; table_3d2; supp_3d2; paper_35b; table_35c; derived; check; }

target=${1:-list}
case "$target" in
  list|fast|table_3d1|table_3d2|supp_3d2|paper_35b|table_35c|figure_confusion|derived|check|manual_*) "$target" ;;
  *) echo "unknown target $target"; list; exit 2 ;;
esac
