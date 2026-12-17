# Stage 1A: intensity-aware rescoring of the latest physical-transfer encoders (job 62941819)

Run `job_63282574`, written 2026-12-15 14:50:58 PST.

## Engineering checks

| Check | Status | Expected | Observed |
|---|---|---|---|
| V3-01A-fixtures | PASS | every hand-computed fixture | 95/95 |
| V3-01A-inputs | PASS | plan, encoder states, head fits, challenge manifest, family draws, dose and labels match the archive | primary recoverable: True; 31,104,362 archived candidates |
| V3-01A-calibration | PASS | row->qx, col->qy, origin 128, 0.02 /A per px in files and manifests | 18/18 files |
| V3-01A-parity | PASS | 30 primary partitions: frame order and counts, float32 scores, ranked flags, AP and draws | 78/78 partitions pass |
| V3-01A-crosscheck | PASS | head digest, frames, candidate coordinates, ranked ordinals, matches, references equal | head_state=True, frames=True, candidate_coordinates=True, ranked_ordinals=True, operating_matches=True, references=True |
| V3-01A-integrity | PASS | unique candidate/match keys, ordinals inside each frame, no reference matched twice | 78 partitions clean |
| V3-01A-consistency | PASS | raw equal-weight IR-AP = V2 AP and raw equal R_I = count recall (|diff| <= 1e-9) | max |IR-AP - AP| 0.00e+00, max |R_I - recall| 0.00e+00 |
| V3-01A-contrasts | PASS | three planned paired contrasts on the composite with 2,000 defined AP draws | ['early loss effect, physical', 'early loss effect, poisson_only', 'physical minus original', 'physical minus poisson_only', 'poisson_only minus original'] |

## Absolute scores at 500 updates (physical-challenge composite)

| Model | AP@2px | IR-AP (frame-balanced) | R_I@0.5 (frame-balanced) | Precision@0.5 | FP/frame | Weakest-quarter recall | Top-10 recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 0.10653 | 0.21123 | 0.54988 | 0.12175 | 1383.6 | 0.30478 | 0.78216 |
| Physical s0 | 0.10743 | 0.21167 | 0.54648 | 0.12227 | 1363.2 | 0.29795 | 0.77676 |
| Physical s1 | 0.10722 | 0.21121 | 0.54640 | 0.12222 | 1364.0 | 0.29824 | 0.77638 |
| Poisson s0 | 0.10771 | 0.21194 | 0.54669 | 0.12232 | 1363.5 | 0.29837 | 0.77679 |
| Poisson s1 | 0.10737 | 0.21118 | 0.54652 | 0.12228 | 1363.9 | 0.29863 | 0.77638 |

## Paired contrasts (seed mean; 95% whole-family interval, conditional on seeds 0 and 1)

| Comparison | Condition | Metric | Seed 0 | Seed 1 | Estimate [95%] | Reading |
|---|---|---|---:|---:|---|---|
| physical minus original | clean | ap_px2 | +0.00041 | +0.00019 | +0.00030 [-0.00155, +0.00184] | includes zero |
| physical minus original | clean | irap_px2__frame_balanced__linear | +0.00013 | -0.00033 | -0.00010 [-0.00334, +0.00351] | includes zero |
| physical minus original | clean | wrecall_op_px2__frame_balanced__linear | -0.00211 | -0.00223 | -0.00217 [-0.00352, -0.00102] | below zero |
| physical minus original | nominal_counted | ap_px2 | +0.00037 | +0.00020 | +0.00029 [-0.00122, +0.00122] | includes zero |
| physical minus original | nominal_counted | irap_px2__frame_balanced__linear | -0.00126 | -0.00165 | -0.00145 [-0.00427, +0.00056] | includes zero |
| physical minus original | nominal_counted | wrecall_op_px2__frame_balanced__linear | -0.00460 | -0.00461 | -0.00461 [-0.00859, -0.00198] | below zero |
| physical minus original | physical_mean | ap_px2 | +0.00090 | +0.00069 | +0.00080 [-0.00060, +0.00158] | includes zero |
| physical minus original | physical_mean | irap_px2__frame_balanced__linear | +0.00044 | -0.00002 | +0.00021 [-0.00257, +0.00165] | includes zero |
| physical minus original | physical_mean | wrecall_op_px2__frame_balanced__linear | -0.00340 | -0.00349 | -0.00344 [-0.00842, +0.00005] | includes zero |
| poisson_only minus original | clean | ap_px2 | +0.00084 | +0.00051 | +0.00068 [-0.00119, +0.00219] | includes zero |
| poisson_only minus original | clean | irap_px2__frame_balanced__linear | +0.00068 | -0.00006 | +0.00031 [-0.00302, +0.00398] | includes zero |
| poisson_only minus original | clean | wrecall_op_px2__frame_balanced__linear | -0.00131 | -0.00163 | -0.00147 [-0.00272, -0.00030] | below zero |
| poisson_only minus original | nominal_counted | ap_px2 | +0.00064 | +0.00027 | +0.00046 [-0.00110, +0.00149] | includes zero |
| poisson_only minus original | nominal_counted | irap_px2__frame_balanced__linear | -0.00097 | -0.00175 | -0.00136 [-0.00451, +0.00109] | includes zero |
| poisson_only minus original | nominal_counted | wrecall_op_px2__frame_balanced__linear | -0.00451 | -0.00471 | -0.00461 [-0.00925, -0.00144] | below zero |
| poisson_only minus original | physical_mean | ap_px2 | +0.00118 | +0.00084 | +0.00101 [-0.00045, +0.00181] | includes zero |
| poisson_only minus original | physical_mean | irap_px2__frame_balanced__linear | +0.00072 | -0.00005 | +0.00033 [-0.00273, +0.00202] | includes zero |
| poisson_only minus original | physical_mean | wrecall_op_px2__frame_balanced__linear | -0.00320 | -0.00336 | -0.00328 [-0.00866, +0.00047] | includes zero |
| physical minus poisson_only | clean | ap_px2 | -0.00043 | -0.00032 | -0.00038 [-0.00048, -0.00025] | below zero |
| physical minus poisson_only | clean | irap_px2__frame_balanced__linear | -0.00055 | -0.00028 | -0.00041 [-0.00087, -0.00013] | below zero |
| physical minus poisson_only | clean | wrecall_op_px2__frame_balanced__linear | -0.00080 | -0.00060 | -0.00070 [-0.00101, -0.00036] | below zero |
| physical minus poisson_only | nominal_counted | ap_px2 | -0.00027 | -0.00007 | -0.00017 [-0.00038, +0.00001] | includes zero |
| physical minus poisson_only | nominal_counted | irap_px2__frame_balanced__linear | -0.00029 | +0.00010 | -0.00010 [-0.00068, +0.00040] | includes zero |
| physical minus poisson_only | nominal_counted | wrecall_op_px2__frame_balanced__linear | -0.00009 | +0.00009 | +0.00000 [-0.00093, +0.00105] | includes zero |
| physical minus poisson_only | physical_mean | ap_px2 | -0.00028 | -0.00015 | -0.00021 [-0.00035, -0.00006] | below zero |
| physical minus poisson_only | physical_mean | irap_px2__frame_balanced__linear | -0.00027 | +0.00003 | -0.00012 [-0.00060, +0.00028] | includes zero |
| physical minus poisson_only | physical_mean | wrecall_op_px2__frame_balanced__linear | -0.00021 | -0.00013 | -0.00017 [-0.00054, +0.00031] | includes zero |
| early loss effect, physical | clean | ap_px2 | -0.00060 | -0.00066 | -0.00063 [-0.00147, +0.00021] | includes zero |
| early loss effect, physical | clean | irap_px2__frame_balanced__linear | -0.00210 | -0.00231 | -0.00221 [-0.00394, -0.00045] | below zero |
| early loss effect, physical | clean | wrecall_op_px2__frame_balanced__linear | -0.00104 | -0.00103 | -0.00104 [-0.00268, +0.00133] | includes zero |
| early loss effect, physical | nominal_counted | ap_px2 | -0.00023 | -0.00050 | -0.00037 [-0.00159, +0.00081] | includes zero |
| early loss effect, physical | nominal_counted | irap_px2__frame_balanced__linear | -0.00202 | -0.00272 | -0.00237 [-0.00483, +0.00004] | includes zero |
| early loss effect, physical | nominal_counted | wrecall_op_px2__frame_balanced__linear | -0.00308 | -0.00230 | -0.00269 [-0.00418, -0.00100] | below zero |
| early loss effect, physical | physical_mean | ap_px2 | +0.00027 | -0.00006 | +0.00010 [-0.00115, +0.00139] | includes zero |
| early loss effect, physical | physical_mean | irap_px2__frame_balanced__linear | -0.00060 | -0.00143 | -0.00102 [-0.00380, +0.00189] | includes zero |
| early loss effect, physical | physical_mean | wrecall_op_px2__frame_balanced__linear | -0.00279 | -0.00226 | -0.00252 [-0.00634, +0.00019] | includes zero |
| early loss effect, poisson_only | clean | ap_px2 | -0.00003 | -0.00030 | -0.00017 [-0.00123, +0.00082] | includes zero |
| early loss effect, poisson_only | clean | irap_px2__frame_balanced__linear | -0.00119 | -0.00168 | -0.00143 [-0.00325, +0.00074] | includes zero |
| early loss effect, poisson_only | clean | wrecall_op_px2__frame_balanced__linear | -0.00082 | -0.00121 | -0.00102 [-0.00244, +0.00073] | includes zero |
| early loss effect, poisson_only | nominal_counted | ap_px2 | +0.00007 | -0.00028 | -0.00011 [-0.00148, +0.00123] | includes zero |
| early loss effect, poisson_only | nominal_counted | irap_px2__frame_balanced__linear | -0.00163 | -0.00209 | -0.00186 [-0.00470, +0.00077] | includes zero |
| early loss effect, poisson_only | nominal_counted | wrecall_op_px2__frame_balanced__linear | -0.00269 | -0.00271 | -0.00270 [-0.00512, -0.00072] | below zero |
| early loss effect, poisson_only | physical_mean | ap_px2 | +0.00058 | +0.00027 | +0.00042 [-0.00098, +0.00173] | includes zero |
| early loss effect, poisson_only | physical_mean | irap_px2__frame_balanced__linear | -0.00039 | -0.00078 | -0.00058 [-0.00370, +0.00240] | includes zero |
| early loss effect, poisson_only | physical_mean | wrecall_op_px2__frame_balanced__linear | -0.00250 | -0.00247 | -0.00249 [-0.00660, +0.00041] | includes zero |

These retrospective strength metrics are exploratory: they were defined after the V2 result was known and were not preregistered. I_ref is a potential-derived peak height (A7 I_G), not a calibrated scattered intensity. The frame-balanced estimand is primary because I_G scale grows with thickness. The scientific decision stays PENDING until the agent has verified this evidence.
