# Analytics Cup 2.0

## Tactical Toggle: Counterfactual Simulation of Defensive Systems from Tracking Data

## Abstract

#### Introduction

Coaches switch defensive system under tactical pressure or after injury, e.g. between a back four (4ATB) and a back three (3ATB). A team that has always defended in a back four has no record of a back three, so its own data cannot show what the switch would do. The league's data can: some teams defend in a back three, others in a back four, and each has a measurable style. Learning from all of them how a system shapes a defence and how style shows within it, we combine the team's own style and real back-four situations with the back three seen elsewhere, and simulate its players in that system (Figure 1), keeping the team's core defending principles (line height, pressing, compactness). With opponents and ball on their recorded trajectories, we ask whether the opponent's moves would still carry the same danger against the new shape, or whether the switch reduces it and forces a change of plan.


![Figure 1](docs/toggle_frame.png)

**Figure 1.** Auckland FC's 4-4-2 to toggled counterfactual 3-4-3 prediction. Red: replayed opponents and their pitch control; blue: simulated defenders; yellow: deepest line.


#### Methods

*Data.* We use the SkillCorner A-League 2024/25 open data (20 matches). A defending spell begins at an opponent possession gain or restart. Eighteen matches form the training set (3,283 4ATB and 337 3ATB spell starts); Auckland FC (4-4-2) v Central Coast Mariners (3-4-3) serves for validation, Western United (4-4-2) v Sydney FC (3-4-3) as held-out test.

*Formation templates.* Each formation's template is the mean settled shape (5.0–9.8 s into spells) of the training teams that used it, with slots assigned by linear sum assignment. A team thus borrows the other system's template from clubs that played it.

*Start model.* A conditional flow-matching model (Lipman et al., 2023) generates each player's displacement from his template slot at spell onset. The 29-dimensional condition holds a style vector (six measures, e.g. last-line height, per block height), seven match-context features (e.g. game state), and a system token (4ATB/3ATB).

*Forecaster.* A causal two-stream graph transformer, conditioned on the same vector, rolls our eleven players forward for 50 frames (9.8 s): an opponent stream encodes the replayed opponents and ball, and our stream attends to it and predicts velocities. Chaining 9.8 s legs extends spells to 29.4 s. Trained on all teams jointly, both models learn system and style effects across clubs.

*Counterfactual and metrics.* Each real spell start runs twice, with the team's own template and system token and with the other system's; the toggle works both ways (4-4-2 ↔ 3-4-3). We compare (i) opponent pitch control (Spearman, 2018) by zone, (ii) dangerous space, the share of pitch Expected Threat (Singh, 2019) the opponent controls, and (iii) running load per position.

*Validation.* Accuracy: from real starts on the validation match, the forecaster's mean player error is 3.8 m at 9.8 s and 3.6 m at 29.4 s, continuing from its own predictions. Style: on the test match, each team's own style predicts its movement better than any of twelve other teams' styles, so the model carries each team's own style.

#### Results

The two test teams mirror each other (Table 1; negative means less space for the opponent). A back three shrinks the opponent's space against Western United in every zone, and a back four grows it against Sydney FC. The wide effect builds over the spell: between 20 and 29.4 s it reaches −7.9% for Western United and +10.8% for Sydney FC. Team running changes by about 1%, and wing-backs run at most 2.5% more than full-backs.

**Table 1.** Test match, averaged over the first 10 s of defending spells: relative change, toggled vs real system [90% interval]. Bold: interval excludes zero.

| Change after toggling | Western United, 4-4-2 → 3-4-3 | Sydney FC, 3-4-3 → 4-4-2 |
|---|---|---|
| Opponent's dangerous space | **−1.2%** [−1.6, −0.7] | **+1.9%** [+1.5, +2.4] |
| Opponent's wide space, our third | **−4.9%** [−6.3, −3.5] | **+4.2%** [+2.3, +6.2] |
| Opponent's space behind our back line | **−6.1%** [−7.4, −4.6] | **+2.2%** [+0.3, +4.0] |
| Team running distance | **−1.2%** [−1.6, −0.8] | **+1.1%** [+0.7, +1.6] |
| Wide defenders' running distance | −0.7% [−2.0, +0.5] | **−2.3%** [−3.6, −1.0] |


#### Conclusion

On the test match the effect is consistent: a back three reduces the opponent's space wide, behind the last line and in dangerous areas. These numbers cover the defence only. They tell a manager whether a switch stops the team being outplayed against the same attacking system; whether that is worth the cost in attack stays the manager's call. Opponents replay their recorded paths, so we test the plan they executed, not their best answer. Future work would involve also predicting the opponent attack's reaction.

## How to run

Requirements: Linux, Python 3.11, one CUDA GPU (other setups: see `requirements.txt`). In a clean environment:

```bash
git clone https://github.com/falguni7/analytics_cup_2_tactical_toggle.git
cd analytics_cup_2_tactical_toggle
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
TEST=1 bash reproduce.sh     # drop TEST=1 for validation only
```

`reproduce.sh` downloads the data, loads both trained models from `checkpoints/` and runs the evaluations (about 20 minutes); `RETRAIN=1 bash reproduce.sh` trains the models from scratch instead (about six GPU hours). Results go to `reports/`: `toggle_card` (Table 1) and `chain`, `style_swap`(validation).

## References

- Spearman, W. (2018). *Beyond Expected Goals*. MIT Sloan Sports Analytics Conference.
- Singh, K. (2019). *Introducing Expected Threat (xT)*. https://karun.in/blog/expected-threat.html.
- Lipman, Y. et al. (2023). *Flow Matching for Generative Modeling*. ICLR.
- *Off Ball Run Decision Making and Route Optimization*. https://github.com/zcochran4275/skill_corner_analytics_cup_tracking_data_research

Licence: MIT (see LICENSE.md).
