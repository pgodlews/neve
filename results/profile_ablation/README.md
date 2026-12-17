# One model, three profiles: does the precision of the training data matter?

`profile_ablation_summary.json` is the output of `scripts/compare_profiles.py` for three
runs of `scripts/train.py`, one per Névé profile (fine, standard, compact), 13-14 December
2026, on one RTX 3090.

* Model: 10.7 M parameters, 18 surface variables at 0.25°, a 90 x 270 box around the UK
  (6 tiles), 3-hourly steps, 48 h rollouts.
* Training: 1979-2024 (134,416 frames), the same schedule for each profile (12 one-step
  epochs, 6 rollout epochs), seed 42, one run per profile.
* Evaluation: 1,212 rollouts over January 2025 to August 2026. For all three runs the
  initial states, the targets and the normalisation statistics come from the fine profile.

What to keep in mind when quoting it:

* One seed per profile, so differences of a few per cent between profiles are not
  significant. The 1° test in the dataset card (three seeds, against ERA5 itself) is the
  controlled one.
* The best checkpoint is chosen on the evaluation period, the same way for all three.
* Nothing here is scored against uncompressed ERA5: the reference is Névé fine.
* The download sizes are estimates (the 2024 global size x 6/256 x 46 years), not measured.
* Rain: the fine files were decoded on 13 December before the rain files were re-encoded
  with the dry threshold (neve 0.4.0, the same afternoon); the wet fraction in the decoded
  2024 data was 75.4 % for fine against 70.3 % for standard and compact. The rain scores of
  the fine run are therefore probably not comparable with the other two.
