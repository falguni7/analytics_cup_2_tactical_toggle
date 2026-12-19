# Trained models behind the submitted results

- `start_5182503/`: stage 2, template start model (conditional flow matching), best epoch 329.
- `stage1_5183491/`: stage 1, joint forecaster, best epoch 30 (stopped on its time budget after epoch 35).

Each folder holds `best.pt` (weights, configuration, condition scalers; no tracking data) and `args.json`
(the training arguments). `reproduce.sh` copies them into `runs/` and skips training; `RETRAIN=1 bash
reproduce.sh` trains both models from scratch instead (about six GPU hours). Both models were trained on the
SkillCorner open data; see NOTICE.md.
