# Stage 1B: intensity-aware rescoring of the archived head-study and Stage 5 exports (clean frames)

Run `job_63290017`, written 2026-12-15 17:19:41 PST.

## Engineering checks

| Check | Status | Expected | Observed |
|---|---|---|---|
| V3-01B-fixtures | PASS | every hand-computed fixture | 95/95 |
| V3-01B-inputs | PASS | verified 1A snapshot digest; 45 head-study + 100 Stage 5 rows recoverable; family draws and I_G edges equal the base | rows {'head_study': 45, 'stage_05': 100}; recoverable 145/145; family draws True; head-study families/edges True |
| V3-01B-references | PASS | every archive's frames and references equal the verified 1A clean references (order, counts, subpixel coordinates, I_G, bins) | 145 rows; 1 distinct reference files checked |
| V3-01B-parity | PASS | float64 scores and coordinates, ranked flags/ordinals/distances, operating matches, frame counts, AP and AP draws equal the archive | 145/145 partitions pass |
| V3-01B-identity | PASS | the same fit gives identical point metrics wherever it appears (incl. the 1A original/clean row) | 5/5 pairs equal over 88 metrics; max |diff| 0.00e+00 |
| V3-01B-integrity | PASS | unique candidate/match keys, ordinals inside each frame, no reference matched twice | 145 partitions clean |
| V3-01B-consistency | PASS | raw equal-weight IR-AP = AP and raw equal R_I = count recall (|diff| <= 1e-9) | max |IR-AP - AP| 0.00e+00, max |R_I - recall| 0.00e+00 |
| V3-01B-contrast-parity | PASS | 255 registered contrasts rebuilt; their AP rows equal the archived tables (atol 1e-9) | 255/255 equal; max |diff| 6.94e-18 |

## Head study (job 62923659): SSL minus original, by readout and epoch

Encoders are Stage 5 development-selected checkpoints; each readout is its own comparison.

| Readout | Epoch | Views | AP [95%] | IR-AP [95%] | R_I@0.5 [95%] |
|---|---:|---|---|---|---|
| linear_early | 5 | physical | +0.0009 [+0.0000, +0.0019] | +0.0039 [+0.0013, +0.0079] | -0.0035 [-0.0069, -0.0013] |
| linear_early | 5 | poisson_only | +0.0005 [-0.0001, +0.0012] | +0.0026 [+0.0008, +0.0054] | -0.0023 [-0.0043, -0.0007] |
| linear_early | 20 | physical | +0.0006 [-0.0004, +0.0015] | +0.0025 [-0.0000, +0.0051] | -0.0034 [-0.0050, -0.0022] |
| linear_early | 20 | poisson_only | +0.0002 [-0.0004, +0.0007] | +0.0009 [-0.0014, +0.0031] | -0.0031 [-0.0039, -0.0024] |
| linear_early | 50 | physical | +0.0015 [-0.0001, +0.0029] | +0.0047 [+0.0012, +0.0083] | -0.0019 [-0.0036, -0.0003] |
| linear_early | 50 | poisson_only | +0.0008 [-0.0004, +0.0017] | +0.0029 [+0.0001, +0.0055] | -0.0011 [-0.0024, +0.0002] |
| spatial_early | 5 | physical | +0.0001 [-0.0013, +0.0026] | +0.0017 [-0.0026, +0.0102] | -0.0108 [-0.0167, -0.0057] |
| spatial_early | 5 | poisson_only | +0.0007 [-0.0003, +0.0020] | +0.0047 [+0.0004, +0.0113] | -0.0024 [-0.0060, +0.0012] |
| spatial_early | 20 | physical | +0.0001 [-0.0037, +0.0036] | -0.0004 [-0.0079, +0.0072] | -0.0017 [-0.0093, +0.0061] |
| spatial_early | 20 | poisson_only | +0.0017 [-0.0014, +0.0053] | +0.0039 [-0.0057, +0.0135] | +0.0006 [-0.0073, +0.0074] |
| spatial_early | 50 | physical | +0.0052 [+0.0022, +0.0084] | +0.0081 [-0.0009, +0.0184] | +0.0075 [-0.0019, +0.0173] |
| spatial_early | 50 | poisson_only | +0.0002 [-0.0017, +0.0020] | -0.0032 [-0.0096, +0.0022] | +0.0065 [+0.0009, +0.0114] |
| spatial_early_late | 5 | physical | -0.0003 [-0.0041, +0.0094] | -0.0038 [-0.0106, +0.0235] | +0.0281 [-0.0020, +0.0655] |
| spatial_early_late | 5 | poisson_only | -0.0016 [-0.0068, +0.0074] | -0.0042 [-0.0114, +0.0223] | +0.0251 [-0.0041, +0.0606] |
| spatial_early_late | 20 | physical | +0.0001 [-0.0072, +0.0143] | -0.0001 [-0.0123, +0.0232] | -0.0111 [-0.0361, +0.0169] |
| spatial_early_late | 20 | poisson_only | +0.0047 [-0.0037, +0.0171] | +0.0087 [-0.0045, +0.0266] | +0.0015 [-0.0199, +0.0211] |
| spatial_early_late | 50 | physical | -0.0097 [-0.0172, -0.0025] | -0.0117 [-0.0373, +0.0028] | -0.0334 [-0.0561, -0.0093] |
| spatial_early_late | 50 | poisson_only | -0.0027 [-0.0065, +0.0010] | -0.0007 [-0.0186, +0.0078] | -0.0123 [-0.0304, +0.0071] |

## Stage 5 fixed-update contrasts (seed mean; 95% whole-family interval)

| Job | Milestone | Contrast | AP [95%] | IR-AP [95%] | R_I@0.5 [95%] |
|---|---|---|---|---|---|
| job_62821461 | fixed_250 | physical patch minus pretrained | +0.0002 [-0.0006, +0.0007] | +0.0002 [-0.0013, +0.0018] | -0.0010 [-0.0020, +0.0003] |
| job_62821461 | fixed_250 | physical patch minus Poisson patch | -0.0001 [-0.0002, +0.0000] | +0.0000 [-0.0003, +0.0004] | -0.0005 [-0.0010, +0.0001] |
| job_62821461 | fixed_250 | physical global minus pretrained | -0.0006 [-0.0011, -0.0003] | -0.0015 [-0.0029, -0.0000] | -0.0012 [-0.0024, +0.0002] |
| job_62821461 | fixed_250 | physical global minus Poisson global | -0.0001 [-0.0002, +0.0000] | -0.0003 [-0.0006, +0.0002] | -0.0003 [-0.0010, +0.0005] |
| job_62821461 | fixed_500 | physical patch minus pretrained | +0.0001 [-0.0006, +0.0006] | +0.0002 [-0.0013, +0.0017] | -0.0015 [-0.0025, -0.0002] |
| job_62821461 | fixed_500 | physical patch minus Poisson patch | -0.0002 [-0.0004, -0.0001] | -0.0003 [-0.0006, -0.0000] | -0.0010 [-0.0020, -0.0002] |
| job_62821461 | fixed_500 | physical global minus pretrained | -0.0007 [-0.0013, -0.0003] | -0.0019 [-0.0035, -0.0002] | -0.0018 [-0.0029, -0.0005] |
| job_62821461 | fixed_500 | physical global minus Poisson global | -0.0001 [-0.0003, +0.0000] | -0.0004 [-0.0008, +0.0001] | -0.0007 [-0.0015, -0.0001] |
| job_62840463 | fixed_250 | physical patch minus pretrained | +0.0003 [-0.0004, +0.0008] | +0.0005 [-0.0009, +0.0020] | -0.0007 [-0.0018, +0.0006] |
| job_62840463 | fixed_250 | physical patch minus Poisson patch | -0.0000 [-0.0002, +0.0001] | +0.0001 [-0.0004, +0.0005] | -0.0002 [-0.0010, +0.0004] |
| job_62840463 | fixed_250 | physical global minus pretrained | -0.0004 [-0.0010, -0.0001] | -0.0010 [-0.0022, +0.0005] | -0.0010 [-0.0023, +0.0007] |
| job_62840463 | fixed_250 | physical global minus Poisson global | -0.0000 [-0.0002, +0.0002] | +0.0000 [-0.0005, +0.0006] | -0.0001 [-0.0012, +0.0012] |
| job_62840463 | fixed_500 | physical patch minus pretrained | +0.0005 [-0.0002, +0.0011] | +0.0015 [-0.0004, +0.0034] | -0.0020 [-0.0031, -0.0008] |
| job_62840463 | fixed_500 | physical patch minus Poisson patch | -0.0000 [-0.0004, +0.0004] | +0.0003 [-0.0004, +0.0009] | -0.0008 [-0.0015, -0.0001] |
| job_62840463 | fixed_500 | physical global minus pretrained | -0.0005 [-0.0012, +0.0002] | -0.0012 [-0.0031, +0.0012] | -0.0023 [-0.0035, -0.0012] |
| job_62840463 | fixed_500 | physical global minus Poisson global | +0.0002 [-0.0003, +0.0007] | +0.0003 [-0.0006, +0.0014] | -0.0004 [-0.0013, +0.0004] |
| job_62840463 | fixed_1000 | physical patch minus pretrained | +0.0006 [-0.0004, +0.0015] | +0.0022 [-0.0002, +0.0047] | -0.0032 [-0.0047, -0.0022] |
| job_62840463 | fixed_1000 | physical patch minus Poisson patch | +0.0003 [-0.0002, +0.0009] | +0.0013 [+0.0005, +0.0021] | -0.0001 [-0.0009, +0.0006] |
| job_62840463 | fixed_1000 | physical global minus pretrained | -0.0005 [-0.0017, +0.0006] | -0.0013 [-0.0041, +0.0023] | -0.0036 [-0.0054, -0.0024] |
| job_62840463 | fixed_1000 | physical global minus Poisson global | +0.0003 [-0.0003, +0.0011] | +0.0007 [-0.0007, +0.0025] | -0.0004 [-0.0017, +0.0010] |
| job_62840463 | fixed_2000 | physical patch minus pretrained | +0.0005 [-0.0005, +0.0015] | +0.0025 [-0.0002, +0.0053] | -0.0038 [-0.0056, -0.0024] |
| job_62840463 | fixed_2000 | physical patch minus Poisson patch | +0.0006 [-0.0001, +0.0012] | +0.0019 [+0.0009, +0.0030] | -0.0001 [-0.0010, +0.0008] |
| job_62840463 | fixed_2000 | physical global minus pretrained | -0.0004 [-0.0017, +0.0009] | -0.0010 [-0.0041, +0.0031] | -0.0040 [-0.0058, -0.0026] |
| job_62840463 | fixed_2000 | physical global minus Poisson global | +0.0008 [-0.0000, +0.0018] | +0.0016 [+0.0000, +0.0036] | +0.0004 [-0.0010, +0.0018] |
| job_62879096 | fixed_250 | physical patch minus pretrained | +0.0000 [-0.0005, +0.0005] | -0.0001 [-0.0013, +0.0013] | -0.0007 [-0.0018, +0.0008] |
| job_62879096 | fixed_250 | physical patch minus Poisson patch | -0.0001 [-0.0003, +0.0001] | -0.0000 [-0.0005, +0.0004] | -0.0006 [-0.0015, +0.0004] |
| job_62879096 | fixed_250 | physical global minus pretrained | -0.0008 [-0.0012, -0.0006] | -0.0018 [-0.0029, -0.0004] | -0.0006 [-0.0020, +0.0011] |
| job_62879096 | fixed_250 | physical global minus Poisson global | -0.0002 [-0.0004, -0.0001] | -0.0002 [-0.0006, +0.0001] | +0.0001 [-0.0006, +0.0009] |
| job_62879096 | fixed_500 | physical patch minus pretrained | -0.0000 [-0.0006, +0.0003] | -0.0002 [-0.0015, +0.0013] | -0.0011 [-0.0022, +0.0003] |
| job_62879096 | fixed_500 | physical patch minus Poisson patch | -0.0001 [-0.0003, +0.0000] | -0.0001 [-0.0004, +0.0003] | -0.0006 [-0.0012, -0.0001] |
| job_62879096 | fixed_500 | physical global minus pretrained | -0.0010 [-0.0014, -0.0007] | -0.0022 [-0.0036, -0.0006] | -0.0010 [-0.0023, +0.0007] |
| job_62879096 | fixed_500 | physical global minus Poisson global | -0.0003 [-0.0005, -0.0001] | -0.0006 [-0.0010, -0.0001] | -0.0004 [-0.0010, +0.0003] |
| job_62884692 | fixed_250 | physical patch minus pretrained | +0.0001 [-0.0005, +0.0006] | +0.0002 [-0.0010, +0.0016] | -0.0006 [-0.0017, +0.0007] |
| job_62884692 | fixed_250 | physical patch minus Poisson patch | +0.0000 [-0.0002, +0.0002] | +0.0001 [-0.0005, +0.0006] | -0.0005 [-0.0014, +0.0002] |
| job_62884692 | fixed_250 | physical global minus pretrained | -0.0007 [-0.0011, -0.0005] | -0.0015 [-0.0025, -0.0002] | -0.0004 [-0.0018, +0.0014] |
| job_62884692 | fixed_250 | physical global minus Poisson global | -0.0002 [-0.0003, -0.0001] | -0.0003 [-0.0006, -0.0000] | +0.0002 [-0.0004, +0.0009] |
| job_62884692 | fixed_500 | physical patch minus pretrained | +0.0000 [-0.0004, +0.0004] | +0.0009 [-0.0006, +0.0025] | -0.0022 [-0.0037, -0.0007] |
| job_62884692 | fixed_500 | physical patch minus Poisson patch | -0.0001 [-0.0004, +0.0002] | +0.0004 [-0.0004, +0.0012] | -0.0005 [-0.0016, +0.0009] |
| job_62884692 | fixed_500 | physical global minus pretrained | -0.0013 [-0.0019, -0.0009] | -0.0025 [-0.0044, -0.0003] | -0.0020 [-0.0036, -0.0002] |
| job_62884692 | fixed_500 | physical global minus Poisson global | -0.0001 [-0.0003, +0.0001] | -0.0001 [-0.0008, +0.0007] | +0.0003 [-0.0008, +0.0018] |
| job_62884692 | fixed_1000 | physical patch minus pretrained | -0.0001 [-0.0008, +0.0006] | +0.0018 [-0.0006, +0.0039] | -0.0037 [-0.0064, -0.0013] |
| job_62884692 | fixed_1000 | physical patch minus Poisson patch | +0.0002 [-0.0003, +0.0007] | +0.0012 [+0.0001, +0.0022] | -0.0003 [-0.0021, +0.0017] |
| job_62884692 | fixed_1000 | physical global minus pretrained | -0.0015 [-0.0023, -0.0008] | -0.0023 [-0.0046, +0.0005] | -0.0037 [-0.0057, -0.0020] |
| job_62884692 | fixed_1000 | physical global minus Poisson global | +0.0002 [-0.0002, +0.0006] | +0.0010 [+0.0000, +0.0022] | +0.0003 [-0.0008, +0.0017] |
| job_62884692 | fixed_2000 | physical patch minus pretrained | -0.0002 [-0.0011, +0.0006] | +0.0020 [-0.0007, +0.0045] | -0.0047 [-0.0072, -0.0025] |
| job_62884692 | fixed_2000 | physical patch minus Poisson patch | +0.0003 [-0.0003, +0.0008] | +0.0017 [+0.0006, +0.0028] | -0.0003 [-0.0019, +0.0017] |
| job_62884692 | fixed_2000 | physical global minus pretrained | -0.0015 [-0.0024, -0.0007] | -0.0022 [-0.0046, +0.0009] | -0.0043 [-0.0063, -0.0028] |
| job_62884692 | fixed_2000 | physical global minus Poisson global | +0.0005 [+0.0000, +0.0011] | +0.0016 [+0.0006, +0.0029] | +0.0009 [+0.0000, +0.0020] |

## Readings and rankings

- Interval-versus-zero readings that change from AP: 782 of 1530 (`conclusion_changes.csv`).
- Same top model by AP and by IR-AP in 13 of 21 groups; median Kendall tau 0.89 (`rankings.csv`).
- Fixed-update cells with an IR-AP interval at or above +0.010: 0.

Retrospective, exploratory metrics on the seven open development families (clean frames only; these archives have no physical-condition evaluations). I_ref is a potential-derived peak height, not a calibrated intensity. The scientific reading stays PENDING until the agent has verified this evidence.
