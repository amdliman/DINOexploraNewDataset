# Stage 2A: measurement, visibility, matching, oracle and decoder limits of the Stage 1A partitions

Run `job_63305208`, written 2026-12-15 20:47:39 PST.

## Engineering checks

| Check | Status | Expected | Observed |
|---|---|---|---|
| V3-02A-fixtures | PASS | every hand-computed fixture | 113/113 |
| V3-02A-inputs | PASS | 1A snapshot, V2 exports, frames, label digests, references, dose, donors | 128 pinned 1A files; 3150 condition views |
| V3-02A-replay | PASS | 30 partitions: pre-NMS maxima + 3 px NMS equal the 1A candidates bitwise; token grid 384x16x16, heatmap 256x256 | 30/30 |
| V3-02A-labels | PASS | A7 recomputed from dataPots equals every label digest; every rebuilt model input equals the replay | A7 3150/3150; inputs 3150/3150 (3150 bitwise); targets 3150/3150 |
| V3-02A-alignment | PASS | shift, swap and wrong-family references lower template AP in every condition; probes centered; template and FCN reproduce V2 | 90/90 rows pass |
| V3-02A-oracles | PASS | exact-coordinate oracle: AP = recall = 1 at 2 px in every condition (matcher and calibration) | clean AP 1.0000 R 1.0000; nominal_counted AP 1.0000 R 1.0000; defocus_p_B AP 1.0000 R 1.0000; defocus_m_C AP 1.0000 R 1.0000; astig_D AP 1.0000 R 1.0000; alpha105_E AP 1.0000 R 1.0000 |
| V3-02B-visibility | PASS | one proxy row and a tag per reference (1523671) | 1523671 rows; NaN SNR 0 |
| V3-02B-controls | PASS | head light metrics (all frames) equal the 1A draws (|diff| <= 1e-9); 2,000 defined draws | max |diff| 0.00e+00; min defined 2000 |
| V3-02B-categories | PASS | one category per reference and source; matched counts equal 1A tp_op_px2 per frame | 36 source/condition tables |
| V3-02B-integrity | PASS | unique (condition, frame, ordinal) and (frame, row, col) keys | clean |

## Error categories of the original head (share of references [95% family interval])

| Condition | Angle | matched | competed | below_threshold | coordinate | nms_suppressed | no_max_low_evidence | no_max_mixed | no_max_visible |
|---|---|---|---|---|---|---|---|---|---|
| clean | all | 0.414 | 0.000 | 0.036 | 0.308 | 0.008 | 0.197 | 0.031 | 0.006 |
| clean | 1 | 0.491 | 0.000 | 0.042 | 0.258 | 0.007 | 0.168 | 0.026 | 0.008 |
| clean | 2 | 0.392 | 0.000 | 0.036 | 0.332 | 0.008 | 0.202 | 0.026 | 0.005 |
| clean | 4 | 0.358 | 0.000 | 0.031 | 0.335 | 0.008 | 0.223 | 0.041 | 0.004 |
| nominal_counted | all | 0.395 | 0.000 | 0.056 | 0.334 | 0.007 | 0.172 | 0.029 | 0.006 |
| nominal_counted | 1 | 0.471 | 0.000 | 0.051 | 0.270 | 0.007 | 0.164 | 0.027 | 0.009 |
| nominal_counted | 2 | 0.361 | 0.000 | 0.060 | 0.359 | 0.007 | 0.183 | 0.025 | 0.005 |
| nominal_counted | 4 | 0.353 | 0.000 | 0.058 | 0.373 | 0.007 | 0.170 | 0.036 | 0.004 |
| physical_mean | all | 0.396 | 0.000 | 0.056 | 0.339 | 0.007 | 0.168 | 0.028 | 0.006 |
| physical_mean | 1 | 0.468 | 0.000 | 0.052 | 0.280 | 0.006 | 0.159 | 0.026 | 0.009 |
| physical_mean | 2 | 0.364 | 0.000 | 0.058 | 0.363 | 0.007 | 0.178 | 0.025 | 0.005 |
| physical_mean | 4 | 0.357 | 0.000 | 0.057 | 0.373 | 0.007 | 0.167 | 0.034 | 0.004 |

## Content controls (original head, IR-AP, all angles)

| Condition | Comparison | Margin [95%] | Families > 0 |
|---|---|---|---|
| alpha105_E | head minus wrong_frame | +0.1593 [+0.1172, +0.2103] | 7/7 |
| alpha105_E | head minus mean_map | +0.1375 [+0.0989, +0.1829] | 7/7 |
| alpha105_E | head minus max(wrong_frame, mean_map) | +0.1375 [+0.0989, +0.1829] | 7/7 |
| alpha105_E | head minus template | +0.0732 [+0.0418, +0.1033] | 6/7 |
| astig_D | head minus wrong_frame | +0.1589 [+0.1156, +0.2121] | 7/7 |
| astig_D | head minus mean_map | +0.1379 [+0.0997, +0.1862] | 7/7 |
| astig_D | head minus max(wrong_frame, mean_map) | +0.1379 [+0.0997, +0.1862] | 7/7 |
| astig_D | head minus template | +0.0659 [+0.0315, +0.1036] | 6/7 |
| clean | head minus wrong_frame | +0.1702 [+0.1280, +0.2237] | 7/7 |
| clean | head minus mean_map | +0.1490 [+0.1079, +0.1993] | 7/7 |
| clean | head minus max(wrong_frame, mean_map) | +0.1490 [+0.1079, +0.1993] | 7/7 |
| clean | head minus template | +0.0764 [+0.0475, +0.1078] | 6/7 |
| clean | head minus image_fcn | -0.0238 [-0.1416, +0.0728] | 4/7 |
| defocus_m_C | head minus wrong_frame | +0.1611 [+0.1197, +0.2145] | 7/7 |
| defocus_m_C | head minus mean_map | +0.1397 [+0.1018, +0.1878] | 7/7 |
| defocus_m_C | head minus max(wrong_frame, mean_map) | +0.1397 [+0.1018, +0.1878] | 7/7 |
| defocus_m_C | head minus template | +0.0683 [+0.0353, +0.1020] | 6/7 |
| defocus_p_B | head minus wrong_frame | +0.1647 [+0.1218, +0.2178] | 7/7 |
| defocus_p_B | head minus mean_map | +0.1430 [+0.1043, +0.1918] | 7/7 |
| defocus_p_B | head minus max(wrong_frame, mean_map) | +0.1430 [+0.1043, +0.1918] | 7/7 |
| defocus_p_B | head minus template | +0.0701 [+0.0372, +0.1047] | 6/7 |
| nominal_counted | head minus wrong_frame | +0.1659 [+0.1222, +0.2209] | 7/7 |
| nominal_counted | head minus mean_map | +0.1443 [+0.1022, +0.1953] | 7/7 |
| nominal_counted | head minus max(wrong_frame, mean_map) | +0.1443 [+0.1022, +0.1953] | 7/7 |
| nominal_counted | head minus template | +0.0729 [+0.0412, +0.1061] | 6/7 |
| physical_mean | head minus wrong_frame | +0.1604 [+0.1183, +0.2126] | 7/7 |
| physical_mean | head minus mean_map | +0.1389 [+0.1005, +0.1868] | 7/7 |
| physical_mean | head minus max(wrong_frame, mean_map) | +0.1389 [+0.1005, +0.1868] | 7/7 |
| physical_mean | head minus template | +0.0694 [+0.0372, +0.1037] | 6/7 |

## Oracle ceilings on clean frames (2 px)

| Oracle | NMS px | Angle | AP | Recall@0.5 | Attainable recall |
|---|---|---|---:|---:|---:|
| exact | none | all | 1.0000 | 1.0000 | 1.0000 |
| exact | none | 1 | 1.0000 | 1.0000 | 1.0000 |
| exact | none | 2 | 1.0000 | 1.0000 | 1.0000 |
| exact | none | 4 | 1.0000 | 1.0000 | 1.0000 |
| exact_rounded | none | all | 1.0000 | 1.0000 | 1.0000 |
| exact_rounded | none | 1 | 1.0000 | 1.0000 | 1.0000 |
| exact_rounded | none | 2 | 1.0000 | 1.0000 | 1.0000 |
| exact_rounded | none | 4 | 1.0000 | 1.0000 | 1.0000 |
| raster | 3 | all | 1.0000 | 1.0000 | 1.0000 |
| raster | 3 | 1 | 1.0000 | 1.0000 | 1.0000 |
| raster | 3 | 2 | 1.0000 | 1.0000 | 1.0000 |
| raster | 3 | 4 | 1.0000 | 1.0000 | 1.0000 |
| offset | 3 | all | 1.0000 | 1.0000 | 1.0000 |
| offset | 3 | 1 | 1.0000 | 1.0000 | 1.0000 |
| offset | 3 | 2 | 1.0000 | 1.0000 | 1.0000 |
| offset | 3 | 4 | 1.0000 | 1.0000 | 1.0000 |
| raster | 4 | all | 0.9999 | 0.9999 | 0.9999 |
| raster | 4 | 1 | 0.9999 | 0.9999 | 0.9999 |
| raster | 4 | 2 | 0.9999 | 0.9999 | 0.9999 |
| raster | 4 | 4 | 0.9999 | 0.9999 | 0.9999 |
| raster | 5 | all | 0.9993 | 0.9993 | 0.9993 |
| raster | 5 | 1 | 0.9993 | 0.9993 | 0.9993 |
| raster | 5 | 2 | 0.9993 | 0.9993 | 0.9993 |
| raster | 5 | 4 | 0.9993 | 0.9993 | 0.9993 |
| raster | 6 | all | 0.9977 | 0.9977 | 0.9977 |
| raster | 6 | 1 | 0.9977 | 0.9977 | 0.9977 |
| raster | 6 | 2 | 0.9977 | 0.9977 | 0.9977 |
| raster | 6 | 4 | 0.9977 | 0.9977 | 0.9977 |
| raster | 8 | all | 0.8738 | 0.8738 | 0.8738 |
| raster | 8 | 1 | 0.8739 | 0.8739 | 0.8739 |
| raster | 8 | 2 | 0.8739 | 0.8739 | 0.8739 |
| raster | 8 | 4 | 0.8735 | 0.8735 | 0.8735 |

## Decoder sweep (original head, clean)

| NMS px | Angle | AP | Recall@0.5 | Attainable recall | Candidates/frame |
|---|---|---:|---:|---:|---:|
| 0 | 1 | 0.2200 | 0.5078 | 0.5530 | 1995 |
| 2 | 1 | 0.2200 | 0.5078 | 0.5530 | 1995 |
| 3 | 1 | 0.2208 | 0.4914 | 0.5331 | 1821 |
| 4 | 1 | 0.2146 | 0.4596 | 0.4932 | 1598 |
| 5 | 1 | 0.2046 | 0.4129 | 0.4360 | 1280 |
| 0 | 2 | 0.0961 | 0.4125 | 0.4523 | 2071 |
| 2 | 2 | 0.0961 | 0.4125 | 0.4523 | 2071 |
| 3 | 2 | 0.0967 | 0.3919 | 0.4277 | 1888 |
| 4 | 2 | 0.0914 | 0.3551 | 0.3834 | 1651 |
| 5 | 2 | 0.0821 | 0.2979 | 0.3167 | 1309 |
| 0 | 4 | 0.0542 | 0.3770 | 0.4115 | 2149 |
| 2 | 4 | 0.0542 | 0.3770 | 0.4115 | 2149 |
| 3 | 4 | 0.0525 | 0.3578 | 0.3887 | 1961 |
| 4 | 4 | 0.0475 | 0.3201 | 0.3446 | 1705 |
| 5 | 4 | 0.0385 | 0.2558 | 0.2706 | 1347 |
| 0 | all | 0.1137 | 0.4325 | 0.4723 | 2072 |
| 2 | all | 0.1137 | 0.4325 | 0.4723 | 2072 |
| 3 | all | 0.1135 | 0.4138 | 0.4499 | 1890 |
| 4 | all | 0.1080 | 0.3783 | 0.4071 | 1651 |
| 5 | all | 0.0985 | 0.3223 | 0.3412 | 1312 |

## Template misalignment tests

- Required variants detected: 60/60; weakest swap in alpha105_E (upper bound -0.0065).

Retrospective diagnostics on the seven open development families. Visibility tags mean 'low evidence under this diagnostic', never 'invisible'. I_ref is a potential-derived peak height. The scientific reading stays PENDING until the agent has verified this evidence.
