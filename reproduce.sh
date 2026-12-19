#!/usr/bin/env bash
# Reproduce Tactical Toggle from the raw SkillCorner open data to the toggle card, in order.
#
#   bash reproduce.sh                 # validation match 2007721
#   TEST=1 bash reproduce.sh          # also the held-out test match 2013725
#   PY=/path/to/python DEVICE=cuda bash reproduce.sh
#   RETRAIN=1 bash reproduce.sh       # train both models from scratch instead of using checkpoints/
#
# Install first: pip install -r requirements.txt (Python 3.11). Run from the project root. Needs one GPU. With the
# shipped checkpoints the whole run takes about 20 min; with RETRAIN=1 stage 1 adds about 6 h on an A40 / A100.
# Steps already done are skipped (downloads and dataset caches are reused; a model is trained only if its
# run folder has no best.pt). Results go to reports/ (git-ignored), models to runs/.
# The settings are those of the submitted runs (stage 2: start_5182503, stage 1: stage1_5183491); GPU
# nondeterminism can move the last digits.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-python}"
DEVICE="${DEVICE:-cuda}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
# The submitted models ship in checkpoints/ and are used unless RETRAIN=1, which trains both from scratch in
# their own run folders (about six GPU hours).
if [ "${RETRAIN:-0}" = "1" ]; then
  START=runs/start/start_retrain
  STAGE1=runs/stage1/stage1_retrain
else
  START=runs/start/start_repro
  STAGE1=runs/stage1/stage1_repro
  for pair in "checkpoints/start_5182503:$START" "checkpoints/stage1_5183491:$STAGE1"; do
    src="${pair%%:*}"; dst="${pair#*:}"
    if [ ! -f "$dst/best.pt" ]; then mkdir -p "$dst" && cp "$src/best.pt" "$src/args.json" "$dst/"; fi
  done
fi

echo "== 1. data: SkillCorner open data (20 matches, pinned commit, hash-checked)"
"$PY" -m tactical_toggle.data.download

echo "== 2. splits and spell starts (built and cached on first use)"
"$PY" -m tactical_toggle.data.splits
"$PY" -m tactical_toggle.data.starts

echo "== 3. stage 2: template start model (formation templates are built on first use)"
if [ ! -f "$START/best.pt" ]; then
  "$PY" -m tactical_toggle.train_start --fold sydney --templates --b3-share 0.5 \
      --toggle-to-b3 3-4-3 --toggle-to-b4 4-4-2 --seed 0 --device "$DEVICE" --name "$(basename $START)"
fi
"$PY" -m tactical_toggle.evaluate_start --run "$START" --device "$DEVICE"

echo "== 4. stage 1: joint forecaster (submitted run stopped on its time budget after epoch 35 of a 40-epoch schedule)"
if [ ! -f "$STAGE1/best.pt" ]; then
  "$PY" -m tactical_toggle.train_stage1 --split joint_sydney --style --context --system \
      --epochs 40 --stop-after 35 --seed 0 --device "$DEVICE" --name "$(basename $STAGE1)"
fi

echo "== 5. full pipeline on the validation match: accuracy and toggle gap"
"$PY" -m tactical_toggle.evaluate_pipeline --start-run "$START" --stage1-run "$STAGE1" --device "$DEVICE"

echo "== 6. toggle card: pitch control and running load per position"
"$PY" -m tactical_toggle.toggle_card --start-run "$START" --stage1-run "$STAGE1" --device "$DEVICE"
"$PY" -m tactical_toggle.toggle_card --start-run "$START" --stage1-run "$STAGE1" --legs 3 --device "$DEVICE"

echo "== 7. checks: chained rollouts from real starts (validation match); average defending shape"
"$PY" -m tactical_toggle.evaluate_chain --stage1-run "$STAGE1" --device "$DEVICE"
"$PY" -m tactical_toggle.evaluate_shape --start-run "$START" --stage1-run "$STAGE1" --device "$DEVICE"
if [ "${TEST:-0}" = "1" ]; then
  "$PY" -m tactical_toggle.toggle_card --start-run "$START" --stage1-run "$STAGE1" --part test --device "$DEVICE"
  "$PY" -m tactical_toggle.toggle_card --start-run "$START" --stage1-run "$STAGE1" --part test --legs 3 --device "$DEVICE"
  "$PY" -m tactical_toggle.evaluate_shape --start-run "$START" --stage1-run "$STAGE1" --part test --device "$DEVICE"
  echo "== 8. style check on the test match: own style vs every other team's style, real formation"
  "$PY" -m tactical_toggle.evaluate_style_swap --start-run "$START" --stage1-run "$STAGE1" --part test --device "$DEVICE"
fi
echo "done: reports/start, reports/pipeline, reports/toggle_card, reports/chain, reports/avg_shape, reports/style_swap"
