# V4 — Does physics-guided DINOv3 adaptation improve Bragg localization?

Run `v4-r1` · profile `production` · generated 2026-12-20T23:13:23Z · code `4761a1984db8` (dirty tree)

## Decision (exploratory)

**Verdict for the primary contrast (M1 − M0, 21 labeled families, physical composite): USEFUL GAIN EXCLUDED.**

- ΔS = +0.002 [-0.002, +0.007] (paired 95% percentile interval, 2000 resamples of the 7 development families). Rule: promising needs ΔS ≥ +0.030, lower bound > 0 and weak-recall lower bound ≥ -0.010; useful gain excluded if the upper bound < +0.030.
- Full interval clears +0.030: no. Evidence of harm (whole interval below 0): no.
- Weak recall (bottom third by within-frame I_G, 2 px, operating point) Δ = -0.014 [-0.024, -0.006] — weak-reflection harm flagged.
- patch-projection training (M1-M2 @21): ΔS = +0.001 [-0.002, +0.005], unresolved
- Gram anchoring (M1-M3 @21): ΔS = +0.000 [+0.000, +0.000], resolved
- physical views (M1-M4 @21): ΔS = +0.000 [-0.001, +0.001], unresolved
- Label efficiency: M1 − M0 at seven labeled families ΔS = -0.002 [-0.004, -0.000]; M1 at seven vs M0 at 21 (remaining gap, descriptive) ΔS = -0.035 [-0.050, -0.023].
- Supporting benchmarks: ΔIR-AP = +0.012 [+0.002, +0.025] (target +0.010: reached); offset R² (2+3+4 probe, clean) Δ = -0.001 [-0.007, +0.007] (target +0.05: not reached); conditional offset RMSE relative change = -0.000 (target −10%: not reached).
- 4 mrad: ΔS (physical) = -0.001 [-0.004, +0.001]; high-overlap recall Δ = -0.011 [-0.027, +0.005] overall, -0.010 [-0.027, +0.007] at 4 mrad.
- All comparisons are exploratory and condition on the chosen seeds and panels. Seven development families limit generalization; intervals resample families only.

## Short answer for Iman

Verdict: **useful gain excluded**. M1 vs M0 (21 families, physical composite): ΔS +0.002 [-0.002, +0.007]. Changes that helped (resolved, positive): M1-M3 (+0.000 [+0.000, +0.000]); resolved harms: none. At 4 mrad ΔS -0.001 [-0.004, +0.001]; high-overlap recall Δ -0.011 [-0.027, +0.005]. Seven-family budget: M1 − M0 ΔS -0.002 [-0.004, -0.000]. Main limitation: seven development families (wide family-level intervals) and one synthetic-to-simulation domain. Recommendation: Stop pursuing this SSL recipe for detection gains of practical size; keep the frozen pretrained encoder (M0) with the new head as the baseline.

## Question 2 — complete Bragg peak sets

S (δ = 2 px, strengths in the same units, exact maximum-weight partial assignment) per frame, frame-mean per family and condition, physical composite (defocus signs averaged, then defocus, astigmatism and convergence ×1.05 equally), equal-weight families. Clean and nominal counted are shown separately. Secondary: δ = 1 and 4 px, fourth-root strengths, and the frozen training scaling factor (S_scaled, a separate diagnostic). Operating point: confidence ≥ 0.5, NMS 3 px, refined positions inside the valid support.

### Contrasts (paired family bootstrap)

| contrast | condition | endpoint | a | b | delta | lo | hi | resolved |
|---|---|---|---|---|---|---|---|---|
| M1-M0 @21 | physical | S | 0.0854 | 0.0833 | 0.0022 | -0.0022 | 0.0068 | False |
| M1-M0 @21 | physical | S_d1 | 0.0302 | 0.0286 | 0.0016 | -0.0009 | 0.0052 | False |
| M1-M0 @21 | physical | S_d4 | 0.1895 | 0.1890 | 0.0005 | -0.0037 | 0.0047 | False |
| M1-M0 @21 | physical | S_root4 | 0.0739 | 0.0713 | 0.0026 | 0.0004 | 0.0057 | True |
| M1-M0 @21 | physical | S_scaled | 0.0792 | 0.0752 | 0.0040 | -0.0007 | 0.0090 | False |
| M1-M0 @21 | physical | recall | 0.3132 | 0.3196 | -0.0064 | -0.0152 | 0.0020 | False |
| M1-M0 @21 | physical | precision | 0.1317 | 0.1275 | 0.0043 | 0.0019 | 0.0074 | True |
| M1-M0 @21 | physical | weak_recall | 0.2353 | 0.2498 | -0.0145 | -0.0239 | -0.0056 | True |
| M1-M0 @21 | physical | matched_rmse_px | 1.3375 | 1.3465 | -0.0090 | -0.0167 | 0.0002 | False |
| M1-M0 @21 | physical | strength_mae | 82.1123 | 78.5480 | 3.5643 | 0.5022 | 7.2821 | True |
| M1-M0 @21 | physical | mass_ratio | 1.1358 | 1.0991 | 0.0366 | 0.0100 | 0.0635 | True |
| M1-M0 @21 | clean | S | 0.0920 | 0.0929 | -0.0009 | -0.0044 | 0.0031 | False |
| M1-M0 @21 | clean | S_d1 | 0.0328 | 0.0327 | 0.0001 | -0.0024 | 0.0035 | False |
| M1-M0 @21 | clean | S_d4 | 0.2002 | 0.2042 | -0.0040 | -0.0069 | -0.0002 | True |
| M1-M0 @21 | clean | S_root4 | 0.0777 | 0.0777 | -0.0000 | -0.0013 | 0.0012 | False |
| M1-M0 @21 | clean | S_scaled | 0.0837 | 0.0852 | -0.0014 | -0.0048 | 0.0020 | False |
| M1-M0 @21 | clean | recall | 0.3128 | 0.3197 | -0.0069 | -0.0160 | 0.0026 | False |
| M1-M0 @21 | clean | precision | 0.1359 | 0.1349 | 0.0009 | -0.0005 | 0.0027 | False |
| M1-M0 @21 | clean | weak_recall | 0.2306 | 0.2409 | -0.0103 | -0.0191 | -0.0027 | True |
| M1-M0 @21 | clean | matched_rmse_px | 1.3280 | 1.3303 | -0.0023 | -0.0115 | 0.0061 | False |
| M1-M0 @21 | clean | strength_mae | 81.7661 | 78.7330 | 3.0331 | 0.0138 | 7.2933 | True |
| M1-M0 @21 | clean | mass_ratio | 1.0117 | 1.0707 | -0.0590 | -0.0913 | -0.0301 | True |
| M1-M0 @21 | nominal_counted | S | 0.0867 | 0.0844 | 0.0023 | -0.0014 | 0.0060 | False |
| M1-M0 @21 | nominal_counted | S_d1 | 0.0309 | 0.0291 | 0.0018 | -0.0005 | 0.0054 | False |
| M1-M0 @21 | nominal_counted | S_d4 | 0.1908 | 0.1899 | 0.0009 | -0.0030 | 0.0047 | False |
| M1-M0 @21 | nominal_counted | S_root4 | 0.0752 | 0.0728 | 0.0025 | 0.0007 | 0.0047 | True |
| M1-M0 @21 | nominal_counted | S_scaled | 0.0792 | 0.0754 | 0.0038 | -0.0003 | 0.0082 | False |
| M1-M0 @21 | nominal_counted | recall | 0.3134 | 0.3177 | -0.0043 | -0.0151 | 0.0042 | False |
| M1-M0 @21 | nominal_counted | precision | 0.1339 | 0.1295 | 0.0044 | 0.0021 | 0.0068 | True |
| M1-M0 @21 | nominal_counted | weak_recall | 0.2359 | 0.2459 | -0.0099 | -0.0182 | -0.0027 | True |
| M1-M0 @21 | nominal_counted | matched_rmse_px | 1.3348 | 1.3431 | -0.0083 | -0.0141 | -0.0018 | True |
| M1-M0 @21 | nominal_counted | strength_mae | 80.9682 | 77.9324 | 3.0358 | 0.4912 | 6.2650 | True |
| M1-M0 @21 | nominal_counted | mass_ratio | 1.0602 | 1.0359 | 0.0243 | -0.0004 | 0.0495 | False |
| M1-M0 @21 | defocus_p_B | S | 0.0858 | 0.0833 | 0.0025 | -0.0022 | 0.0074 | False |
| M1-M0 @21 | defocus_p_B | S_d1 | 0.0302 | 0.0283 | 0.0019 | -0.0007 | 0.0056 | False |
| M1-M0 @21 | defocus_p_B | S_d4 | 0.1899 | 0.1890 | 0.0009 | -0.0039 | 0.0059 | False |
| M1-M0 @21 | defocus_p_B | S_root4 | 0.0752 | 0.0722 | 0.0030 | 0.0004 | 0.0065 | True |
| M1-M0 @21 | defocus_p_B | S_scaled | 0.0797 | 0.0756 | 0.0040 | -0.0008 | 0.0089 | False |
| M1-M0 @21 | defocus_p_B | recall | 0.3203 | 0.3252 | -0.0049 | -0.0134 | 0.0022 | False |
| M1-M0 @21 | defocus_p_B | precision | 0.1333 | 0.1283 | 0.0049 | 0.0025 | 0.0080 | True |
| M1-M0 @21 | defocus_p_B | weak_recall | 0.2393 | 0.2549 | -0.0156 | -0.0232 | -0.0085 | True |
| M1-M0 @21 | defocus_p_B | matched_rmse_px | 1.3363 | 1.3453 | -0.0090 | -0.0188 | 0.0037 | False |
| M1-M0 @21 | defocus_p_B | strength_mae | 82.4966 | 78.0678 | 4.4287 | 1.9047 | 7.9843 | True |
| M1-M0 @21 | defocus_p_B | mass_ratio | 1.1317 | 1.0890 | 0.0427 | 0.0159 | 0.0709 | True |
| M1-M0 @21 | defocus_m_C | S | 0.0844 | 0.0829 | 0.0015 | -0.0021 | 0.0053 | False |
| M1-M0 @21 | defocus_m_C | S_d1 | 0.0295 | 0.0285 | 0.0010 | -0.0016 | 0.0044 | False |
| M1-M0 @21 | defocus_m_C | S_d4 | 0.1885 | 0.1889 | -0.0004 | -0.0042 | 0.0031 | False |
| M1-M0 @21 | defocus_m_C | S_root4 | 0.0733 | 0.0705 | 0.0028 | 0.0004 | 0.0067 | True |
| M1-M0 @21 | defocus_m_C | S_scaled | 0.0789 | 0.0754 | 0.0035 | -0.0003 | 0.0076 | False |
| M1-M0 @21 | defocus_m_C | recall | 0.3155 | 0.3241 | -0.0087 | -0.0171 | -0.0003 | True |
| M1-M0 @21 | defocus_m_C | precision | 0.1312 | 0.1264 | 0.0048 | 0.0020 | 0.0095 | True |
| M1-M0 @21 | defocus_m_C | weak_recall | 0.2372 | 0.2522 | -0.0150 | -0.0259 | -0.0051 | True |
| M1-M0 @21 | defocus_m_C | matched_rmse_px | 1.3391 | 1.3509 | -0.0118 | -0.0207 | -0.0021 | True |
| M1-M0 @21 | defocus_m_C | strength_mae | 82.3557 | 77.8100 | 4.5458 | 1.0815 | 8.5307 | True |
| M1-M0 @21 | defocus_m_C | mass_ratio | 1.1815 | 1.1501 | 0.0314 | 0.0061 | 0.0535 | True |
| M1-M0 @21 | astig_D | S | 0.0850 | 0.0832 | 0.0018 | -0.0025 | 0.0064 | False |
| M1-M0 @21 | astig_D | S_d1 | 0.0299 | 0.0289 | 0.0011 | -0.0013 | 0.0043 | False |
| M1-M0 @21 | astig_D | S_d4 | 0.1890 | 0.1887 | 0.0003 | -0.0040 | 0.0046 | False |
| M1-M0 @21 | astig_D | S_root4 | 0.0730 | 0.0709 | 0.0021 | -0.0001 | 0.0054 | False |
| M1-M0 @21 | astig_D | S_scaled | 0.0792 | 0.0755 | 0.0036 | -0.0008 | 0.0087 | False |
| M1-M0 @21 | astig_D | recall | 0.3113 | 0.3204 | -0.0091 | -0.0186 | -0.0000 | True |
| M1-M0 @21 | astig_D | precision | 0.1300 | 0.1264 | 0.0037 | 0.0013 | 0.0068 | True |
| M1-M0 @21 | astig_D | weak_recall | 0.2357 | 0.2516 | -0.0159 | -0.0262 | -0.0058 | True |
| M1-M0 @21 | astig_D | matched_rmse_px | 1.3402 | 1.3484 | -0.0083 | -0.0163 | 0.0010 | False |
| M1-M0 @21 | astig_D | strength_mae | 82.5719 | 79.2098 | 3.3621 | 0.5273 | 7.1857 | True |
| M1-M0 @21 | astig_D | mass_ratio | 1.1606 | 1.1246 | 0.0359 | 0.0070 | 0.0664 | True |
| M1-M0 @21 | alpha105_E | S | 0.0862 | 0.0835 | 0.0027 | -0.0021 | 0.0077 | False |
| M1-M0 @21 | alpha105_E | S_d1 | 0.0307 | 0.0285 | 0.0022 | -0.0004 | 0.0062 | False |
| M1-M0 @21 | alpha105_E | S_d4 | 0.1902 | 0.1892 | 0.0010 | -0.0035 | 0.0052 | False |
| M1-M0 @21 | alpha105_E | S_root4 | 0.0743 | 0.0717 | 0.0027 | 0.0007 | 0.0053 | True |
| M1-M0 @21 | alpha105_E | S_scaled | 0.0791 | 0.0746 | 0.0045 | -0.0009 | 0.0103 | False |
| M1-M0 @21 | alpha105_E | recall | 0.3105 | 0.3137 | -0.0032 | -0.0122 | 0.0049 | False |
| M1-M0 @21 | alpha105_E | precision | 0.1330 | 0.1287 | 0.0042 | 0.0018 | 0.0068 | True |
| M1-M0 @21 | alpha105_E | weak_recall | 0.2321 | 0.2442 | -0.0122 | -0.0223 | -0.0033 | True |
| M1-M0 @21 | alpha105_E | matched_rmse_px | 1.3347 | 1.3429 | -0.0082 | -0.0155 | 0.0005 | False |
| M1-M0 @21 | alpha105_E | strength_mae | 81.3390 | 78.4954 | 2.8436 | -0.2489 | 6.4094 | False |
| M1-M0 @21 | alpha105_E | mass_ratio | 1.0901 | 1.0532 | 0.0369 | 0.0063 | 0.0666 | True |
| M1-M2 @21 | physical | S | 0.0854 | 0.0842 | 0.0012 | -0.0022 | 0.0051 | False |
| M1-M2 @21 | physical | S_d1 | 0.0302 | 0.0296 | 0.0006 | -0.0004 | 0.0017 | False |
| M1-M2 @21 | physical | S_d4 | 0.1895 | 0.1879 | 0.0016 | -0.0028 | 0.0063 | False |
| M1-M2 @21 | physical | S_root4 | 0.0739 | 0.0728 | 0.0010 | -0.0017 | 0.0045 | False |
| M1-M2 @21 | physical | S_scaled | 0.0792 | 0.0779 | 0.0013 | -0.0015 | 0.0044 | False |
| M1-M2 @21 | physical | recall | 0.3132 | 0.3125 | 0.0007 | -0.0060 | 0.0091 | False |
| M1-M2 @21 | physical | precision | 0.1317 | 0.1292 | 0.0026 | -0.0012 | 0.0074 | False |
| M1-M2 @21 | physical | weak_recall | 0.2353 | 0.2368 | -0.0015 | -0.0100 | 0.0064 | False |
| M1-M2 @21 | physical | matched_rmse_px | 1.3375 | 1.3411 | -0.0035 | -0.0120 | 0.0042 | False |
| M1-M2 @21 | physical | strength_mae | 82.1123 | 80.8540 | 1.2583 | -0.6347 | 3.2169 | False |
| M1-M2 @21 | physical | mass_ratio | 1.1358 | 1.1155 | 0.0202 | 0.0001 | 0.0381 | True |
| M1-M2 @21 | clean | S | 0.0920 | 0.0913 | 0.0007 | -0.0033 | 0.0049 | False |
| M1-M2 @21 | clean | S_d1 | 0.0328 | 0.0327 | 0.0001 | -0.0017 | 0.0014 | False |
| M1-M2 @21 | clean | S_d4 | 0.2002 | 0.1992 | 0.0010 | -0.0038 | 0.0057 | False |
| M1-M2 @21 | clean | S_root4 | 0.0777 | 0.0773 | 0.0004 | -0.0025 | 0.0041 | False |
| M1-M2 @21 | clean | S_scaled | 0.0837 | 0.0840 | -0.0002 | -0.0036 | 0.0033 | False |
| M1-M2 @21 | clean | recall | 0.3128 | 0.3104 | 0.0024 | -0.0042 | 0.0109 | False |
| M1-M2 @21 | clean | precision | 0.1359 | 0.1353 | 0.0006 | -0.0028 | 0.0053 | False |
| M1-M2 @21 | clean | weak_recall | 0.2306 | 0.2290 | 0.0016 | -0.0050 | 0.0078 | False |
| M1-M2 @21 | clean | matched_rmse_px | 1.3280 | 1.3291 | -0.0011 | -0.0106 | 0.0069 | False |
| M1-M2 @21 | clean | strength_mae | 81.7661 | 79.8920 | 1.8740 | -0.1852 | 4.3847 | False |
| M1-M2 @21 | clean | mass_ratio | 1.0117 | 1.0204 | -0.0087 | -0.0457 | 0.0185 | False |
| M1-M2 @21 | nominal_counted | S | 0.0867 | 0.0854 | 0.0013 | -0.0027 | 0.0057 | False |
| M1-M2 @21 | nominal_counted | S_d1 | 0.0309 | 0.0301 | 0.0008 | -0.0004 | 0.0020 | False |
| M1-M2 @21 | nominal_counted | S_d4 | 0.1908 | 0.1891 | 0.0017 | -0.0035 | 0.0071 | False |
| M1-M2 @21 | nominal_counted | S_root4 | 0.0752 | 0.0740 | 0.0012 | -0.0016 | 0.0050 | False |
| M1-M2 @21 | nominal_counted | S_scaled | 0.0792 | 0.0779 | 0.0013 | -0.0020 | 0.0049 | False |
| M1-M2 @21 | nominal_counted | recall | 0.3134 | 0.3104 | 0.0030 | -0.0042 | 0.0124 | False |
| M1-M2 @21 | nominal_counted | precision | 0.1339 | 0.1310 | 0.0029 | -0.0012 | 0.0083 | False |
| M1-M2 @21 | nominal_counted | weak_recall | 0.2359 | 0.2331 | 0.0028 | -0.0045 | 0.0102 | False |
| M1-M2 @21 | nominal_counted | matched_rmse_px | 1.3348 | 1.3378 | -0.0030 | -0.0103 | 0.0026 | False |
| M1-M2 @21 | nominal_counted | strength_mae | 80.9682 | 79.6674 | 1.3007 | -1.3445 | 4.7876 | False |
| M1-M2 @21 | nominal_counted | mass_ratio | 1.0602 | 1.0391 | 0.0212 | 0.0013 | 0.0380 | True |
| M1-M2 @21 | defocus_p_B | S | 0.0858 | 0.0842 | 0.0016 | -0.0018 | 0.0053 | False |
| M1-M2 @21 | defocus_p_B | S_d1 | 0.0302 | 0.0292 | 0.0010 | 0.0000 | 0.0021 | True |
| M1-M2 @21 | defocus_p_B | S_d4 | 0.1899 | 0.1883 | 0.0017 | -0.0028 | 0.0063 | False |
| M1-M2 @21 | defocus_p_B | S_root4 | 0.0752 | 0.0740 | 0.0012 | -0.0013 | 0.0044 | False |
| M1-M2 @21 | defocus_p_B | S_scaled | 0.0797 | 0.0781 | 0.0015 | -0.0012 | 0.0046 | False |
| M1-M2 @21 | defocus_p_B | recall | 0.3203 | 0.3172 | 0.0030 | -0.0040 | 0.0113 | False |
| M1-M2 @21 | defocus_p_B | precision | 0.1333 | 0.1303 | 0.0030 | -0.0008 | 0.0077 | False |
| M1-M2 @21 | defocus_p_B | weak_recall | 0.2393 | 0.2413 | -0.0020 | -0.0090 | 0.0050 | False |
| M1-M2 @21 | defocus_p_B | matched_rmse_px | 1.3363 | 1.3386 | -0.0023 | -0.0089 | 0.0033 | False |
| M1-M2 @21 | defocus_p_B | strength_mae | 82.4966 | 80.9204 | 1.5762 | -0.0548 | 3.8016 | False |
| M1-M2 @21 | defocus_p_B | mass_ratio | 1.1317 | 1.1159 | 0.0158 | -0.0055 | 0.0341 | False |
| M1-M2 @21 | defocus_m_C | S | 0.0844 | 0.0833 | 0.0011 | -0.0024 | 0.0048 | False |
| M1-M2 @21 | defocus_m_C | S_d1 | 0.0295 | 0.0286 | 0.0009 | -0.0000 | 0.0020 | False |
| M1-M2 @21 | defocus_m_C | S_d4 | 0.1885 | 0.1873 | 0.0012 | -0.0036 | 0.0062 | False |
| M1-M2 @21 | defocus_m_C | S_root4 | 0.0733 | 0.0724 | 0.0008 | -0.0019 | 0.0039 | False |
| M1-M2 @21 | defocus_m_C | S_scaled | 0.0789 | 0.0777 | 0.0012 | -0.0017 | 0.0042 | False |
| M1-M2 @21 | defocus_m_C | recall | 0.3155 | 0.3157 | -0.0003 | -0.0068 | 0.0072 | False |
| M1-M2 @21 | defocus_m_C | precision | 0.1312 | 0.1289 | 0.0023 | -0.0013 | 0.0064 | False |
| M1-M2 @21 | defocus_m_C | weak_recall | 0.2372 | 0.2396 | -0.0024 | -0.0091 | 0.0033 | False |
| M1-M2 @21 | defocus_m_C | matched_rmse_px | 1.3391 | 1.3440 | -0.0049 | -0.0127 | 0.0029 | False |
| M1-M2 @21 | defocus_m_C | strength_mae | 82.3557 | 80.3197 | 2.0360 | 0.0252 | 4.6681 | True |
| M1-M2 @21 | defocus_m_C | mass_ratio | 1.1815 | 1.1636 | 0.0179 | -0.0012 | 0.0347 | False |
| M1-M2 @21 | astig_D | S | 0.0850 | 0.0836 | 0.0013 | -0.0022 | 0.0052 | False |
| M1-M2 @21 | astig_D | S_d1 | 0.0299 | 0.0297 | 0.0003 | -0.0008 | 0.0016 | False |
| M1-M2 @21 | astig_D | S_d4 | 0.1890 | 0.1872 | 0.0018 | -0.0028 | 0.0068 | False |
| M1-M2 @21 | astig_D | S_root4 | 0.0730 | 0.0719 | 0.0011 | -0.0017 | 0.0047 | False |
| M1-M2 @21 | astig_D | S_scaled | 0.0792 | 0.0778 | 0.0014 | -0.0014 | 0.0047 | False |
| M1-M2 @21 | astig_D | recall | 0.3113 | 0.3109 | 0.0004 | -0.0057 | 0.0086 | False |
| M1-M2 @21 | astig_D | precision | 0.1300 | 0.1276 | 0.0024 | -0.0013 | 0.0071 | False |
| M1-M2 @21 | astig_D | weak_recall | 0.2357 | 0.2368 | -0.0011 | -0.0106 | 0.0080 | False |
| M1-M2 @21 | astig_D | matched_rmse_px | 1.3402 | 1.3447 | -0.0045 | -0.0157 | 0.0061 | False |
| M1-M2 @21 | astig_D | strength_mae | 82.5719 | 81.6158 | 0.9561 | -0.8647 | 2.4068 | False |
| M1-M2 @21 | astig_D | mass_ratio | 1.1606 | 1.1370 | 0.0236 | 0.0015 | 0.0427 | True |
| M1-M2 @21 | alpha105_E | S | 0.0862 | 0.0853 | 0.0010 | -0.0025 | 0.0047 | False |
| M1-M2 @21 | alpha105_E | S_d1 | 0.0307 | 0.0302 | 0.0006 | -0.0005 | 0.0018 | False |
| M1-M2 @21 | alpha105_E | S_d4 | 0.1902 | 0.1886 | 0.0016 | -0.0025 | 0.0060 | False |
| M1-M2 @21 | alpha105_E | S_root4 | 0.0743 | 0.0734 | 0.0009 | -0.0017 | 0.0046 | False |
| M1-M2 @21 | alpha105_E | S_scaled | 0.0791 | 0.0781 | 0.0010 | -0.0017 | 0.0042 | False |
| M1-M2 @21 | alpha105_E | recall | 0.3105 | 0.3101 | 0.0004 | -0.0073 | 0.0098 | False |
| M1-M2 @21 | alpha105_E | precision | 0.1330 | 0.1304 | 0.0026 | -0.0013 | 0.0083 | False |
| M1-M2 @21 | alpha105_E | weak_recall | 0.2321 | 0.2332 | -0.0011 | -0.0102 | 0.0071 | False |
| M1-M2 @21 | alpha105_E | matched_rmse_px | 1.3347 | 1.3373 | -0.0025 | -0.0101 | 0.0042 | False |
| M1-M2 @21 | alpha105_E | strength_mae | 81.3390 | 80.3262 | 1.0127 | -1.2836 | 3.3458 | False |
| M1-M2 @21 | alpha105_E | mass_ratio | 1.0901 | 1.0698 | 0.0203 | 0.0018 | 0.0363 | True |
| M1-M3 @21 | physical | S | 0.0854 | 0.0852 | 0.0002 | 0.0000 | 0.0005 | True |
| M1-M3 @21 | physical | S_d1 | 0.0302 | 0.0300 | 0.0002 | 0.0000 | 0.0003 | True |
| M1-M3 @21 | physical | S_d4 | 0.1895 | 0.1891 | 0.0003 | 0.0001 | 0.0007 | True |
| M1-M3 @21 | physical | S_root4 | 0.0739 | 0.0737 | 0.0002 | -0.0000 | 0.0004 | False |
| M1-M3 @21 | physical | S_scaled | 0.0792 | 0.0789 | 0.0003 | -0.0000 | 0.0006 | False |
| M1-M3 @21 | physical | recall | 0.3132 | 0.3133 | -0.0001 | -0.0007 | 0.0008 | False |
| M1-M3 @21 | physical | precision | 0.1317 | 0.1315 | 0.0002 | -0.0001 | 0.0007 | False |
| M1-M3 @21 | physical | weak_recall | 0.2353 | 0.2351 | 0.0002 | -0.0005 | 0.0011 | False |
| M1-M3 @21 | physical | matched_rmse_px | 1.3375 | 1.3383 | -0.0008 | -0.0014 | -0.0002 | True |
| M1-M3 @21 | physical | strength_mae | 82.1123 | 81.9152 | 0.1971 | -0.1742 | 0.7930 | False |
| M1-M3 @21 | physical | mass_ratio | 1.1358 | 1.1311 | 0.0046 | 0.0021 | 0.0077 | True |
| M1-M3 @21 | clean | S | 0.0920 | 0.0918 | 0.0002 | -0.0001 | 0.0006 | False |
| M1-M3 @21 | clean | S_d1 | 0.0328 | 0.0326 | 0.0002 | 0.0000 | 0.0004 | True |
| M1-M3 @21 | clean | S_d4 | 0.2002 | 0.1999 | 0.0003 | -0.0000 | 0.0007 | False |
| M1-M3 @21 | clean | S_root4 | 0.0777 | 0.0775 | 0.0002 | -0.0001 | 0.0005 | False |
| M1-M3 @21 | clean | S_scaled | 0.0837 | 0.0835 | 0.0002 | 0.0000 | 0.0005 | True |
| M1-M3 @21 | clean | recall | 0.3128 | 0.3128 | -0.0000 | -0.0009 | 0.0009 | False |
| M1-M3 @21 | clean | precision | 0.1359 | 0.1358 | 0.0001 | -0.0005 | 0.0007 | False |
| M1-M3 @21 | clean | weak_recall | 0.2306 | 0.2304 | 0.0002 | -0.0014 | 0.0016 | False |
| M1-M3 @21 | clean | matched_rmse_px | 1.3280 | 1.3292 | -0.0012 | -0.0022 | -0.0001 | True |
| M1-M3 @21 | clean | strength_mae | 81.7661 | 81.6381 | 0.1280 | -0.3136 | 0.8071 | False |
| M1-M3 @21 | clean | mass_ratio | 1.0117 | 1.0060 | 0.0057 | 0.0031 | 0.0091 | True |
| M1-M3 @21 | nominal_counted | S | 0.0867 | 0.0863 | 0.0004 | 0.0001 | 0.0007 | True |
| M1-M3 @21 | nominal_counted | S_d1 | 0.0309 | 0.0305 | 0.0004 | 0.0002 | 0.0006 | True |
| M1-M3 @21 | nominal_counted | S_d4 | 0.1908 | 0.1903 | 0.0005 | 0.0002 | 0.0009 | True |
| M1-M3 @21 | nominal_counted | S_root4 | 0.0752 | 0.0750 | 0.0003 | 0.0000 | 0.0005 | True |
| M1-M3 @21 | nominal_counted | S_scaled | 0.0792 | 0.0787 | 0.0004 | 0.0001 | 0.0008 | True |
| M1-M3 @21 | nominal_counted | recall | 0.3134 | 0.3127 | 0.0007 | -0.0003 | 0.0016 | False |
| M1-M3 @21 | nominal_counted | precision | 0.1339 | 0.1335 | 0.0004 | -0.0001 | 0.0009 | False |
| M1-M3 @21 | nominal_counted | weak_recall | 0.2359 | 0.2349 | 0.0010 | -0.0002 | 0.0024 | False |
| M1-M3 @21 | nominal_counted | matched_rmse_px | 1.3348 | 1.3350 | -0.0002 | -0.0013 | 0.0009 | False |
| M1-M3 @21 | nominal_counted | strength_mae | 80.9682 | 80.9090 | 0.0592 | -0.1830 | 0.4052 | False |
| M1-M3 @21 | nominal_counted | mass_ratio | 1.0602 | 1.0555 | 0.0047 | 0.0025 | 0.0073 | True |
| M1-M3 @21 | defocus_p_B | S | 0.0858 | 0.0857 | 0.0001 | -0.0001 | 0.0004 | False |
| M1-M3 @21 | defocus_p_B | S_d1 | 0.0302 | 0.0302 | -0.0000 | -0.0001 | 0.0001 | False |
| M1-M3 @21 | defocus_p_B | S_d4 | 0.1899 | 0.1897 | 0.0002 | -0.0001 | 0.0006 | False |
| M1-M3 @21 | defocus_p_B | S_root4 | 0.0752 | 0.0750 | 0.0002 | 0.0000 | 0.0004 | True |
| M1-M3 @21 | defocus_p_B | S_scaled | 0.0797 | 0.0795 | 0.0001 | -0.0001 | 0.0004 | False |
| M1-M3 @21 | defocus_p_B | recall | 0.3203 | 0.3200 | 0.0003 | -0.0004 | 0.0012 | False |
| M1-M3 @21 | defocus_p_B | precision | 0.1333 | 0.1329 | 0.0004 | -0.0000 | 0.0010 | False |
| M1-M3 @21 | defocus_p_B | weak_recall | 0.2393 | 0.2388 | 0.0005 | -0.0004 | 0.0013 | False |
| M1-M3 @21 | defocus_p_B | matched_rmse_px | 1.3363 | 1.3366 | -0.0003 | -0.0011 | 0.0005 | False |
| M1-M3 @21 | defocus_p_B | strength_mae | 82.4966 | 81.9690 | 0.5276 | -0.0487 | 1.3211 | False |
| M1-M3 @21 | defocus_p_B | mass_ratio | 1.1317 | 1.1272 | 0.0045 | 0.0016 | 0.0081 | True |
| M1-M3 @21 | defocus_m_C | S | 0.0844 | 0.0841 | 0.0004 | 0.0002 | 0.0006 | True |
| M1-M3 @21 | defocus_m_C | S_d1 | 0.0295 | 0.0292 | 0.0003 | 0.0001 | 0.0005 | True |
| M1-M3 @21 | defocus_m_C | S_d4 | 0.1885 | 0.1881 | 0.0005 | 0.0002 | 0.0008 | True |
| M1-M3 @21 | defocus_m_C | S_root4 | 0.0733 | 0.0730 | 0.0003 | 0.0001 | 0.0005 | True |
| M1-M3 @21 | defocus_m_C | S_scaled | 0.0789 | 0.0786 | 0.0003 | 0.0001 | 0.0006 | True |
| M1-M3 @21 | defocus_m_C | recall | 0.3155 | 0.3155 | -0.0000 | -0.0007 | 0.0008 | False |
| M1-M3 @21 | defocus_m_C | precision | 0.1312 | 0.1309 | 0.0002 | -0.0001 | 0.0007 | False |
| M1-M3 @21 | defocus_m_C | weak_recall | 0.2372 | 0.2369 | 0.0003 | -0.0007 | 0.0012 | False |
| M1-M3 @21 | defocus_m_C | matched_rmse_px | 1.3391 | 1.3403 | -0.0013 | -0.0020 | -0.0005 | True |
| M1-M3 @21 | defocus_m_C | strength_mae | 82.3557 | 82.1626 | 0.1931 | -0.1955 | 0.6753 | False |
| M1-M3 @21 | defocus_m_C | mass_ratio | 1.1815 | 1.1765 | 0.0050 | 0.0025 | 0.0077 | True |
| M1-M3 @21 | astig_D | S | 0.0850 | 0.0847 | 0.0003 | 0.0000 | 0.0005 | True |
| M1-M3 @21 | astig_D | S_d1 | 0.0299 | 0.0297 | 0.0002 | 0.0000 | 0.0004 | True |
| M1-M3 @21 | astig_D | S_d4 | 0.1890 | 0.1886 | 0.0004 | 0.0002 | 0.0008 | True |
| M1-M3 @21 | astig_D | S_root4 | 0.0730 | 0.0728 | 0.0002 | -0.0001 | 0.0004 | False |
| M1-M3 @21 | astig_D | S_scaled | 0.0792 | 0.0788 | 0.0004 | 0.0000 | 0.0007 | True |
| M1-M3 @21 | astig_D | recall | 0.3113 | 0.3114 | -0.0001 | -0.0007 | 0.0006 | False |
| M1-M3 @21 | astig_D | precision | 0.1300 | 0.1299 | 0.0002 | -0.0002 | 0.0006 | False |
| M1-M3 @21 | astig_D | weak_recall | 0.2357 | 0.2354 | 0.0003 | -0.0009 | 0.0013 | False |
| M1-M3 @21 | astig_D | matched_rmse_px | 1.3402 | 1.3406 | -0.0004 | -0.0014 | 0.0006 | False |
| M1-M3 @21 | astig_D | strength_mae | 82.5719 | 82.2765 | 0.2954 | -0.1213 | 0.8583 | False |
| M1-M3 @21 | astig_D | mass_ratio | 1.1606 | 1.1553 | 0.0053 | 0.0027 | 0.0081 | True |
| M1-M3 @21 | alpha105_E | S | 0.0862 | 0.0860 | 0.0002 | -0.0001 | 0.0006 | False |
| M1-M3 @21 | alpha105_E | S_d1 | 0.0307 | 0.0306 | 0.0001 | -0.0001 | 0.0003 | False |
| M1-M3 @21 | alpha105_E | S_d4 | 0.1902 | 0.1899 | 0.0002 | -0.0000 | 0.0006 | False |
| M1-M3 @21 | alpha105_E | S_root4 | 0.0743 | 0.0742 | 0.0002 | -0.0000 | 0.0005 | False |
| M1-M3 @21 | alpha105_E | S_scaled | 0.0791 | 0.0789 | 0.0003 | -0.0001 | 0.0006 | False |
| M1-M3 @21 | alpha105_E | recall | 0.3105 | 0.3107 | -0.0002 | -0.0011 | 0.0008 | False |
| M1-M3 @21 | alpha105_E | precision | 0.1330 | 0.1328 | 0.0001 | -0.0003 | 0.0007 | False |
| M1-M3 @21 | alpha105_E | weak_recall | 0.2321 | 0.2321 | -0.0000 | -0.0011 | 0.0012 | False |
| M1-M3 @21 | alpha105_E | matched_rmse_px | 1.3347 | 1.3358 | -0.0011 | -0.0019 | -0.0003 | True |
| M1-M3 @21 | alpha105_E | strength_mae | 81.3390 | 81.4034 | -0.0644 | -0.6809 | 0.6401 | False |
| M1-M3 @21 | alpha105_E | mass_ratio | 1.0901 | 1.0862 | 0.0039 | 0.0013 | 0.0072 | True |
| M1-M4 @21 | physical | S | 0.0854 | 0.0854 | 0.0001 | -0.0012 | 0.0013 | False |
| M1-M4 @21 | physical | S_d1 | 0.0302 | 0.0303 | -0.0001 | -0.0011 | 0.0007 | False |
| M1-M4 @21 | physical | S_d4 | 0.1895 | 0.1885 | 0.0009 | -0.0014 | 0.0034 | False |
| M1-M4 @21 | physical | S_root4 | 0.0739 | 0.0736 | 0.0002 | -0.0007 | 0.0010 | False |
| M1-M4 @21 | physical | S_scaled | 0.0792 | 0.0785 | 0.0007 | -0.0005 | 0.0017 | False |
| M1-M4 @21 | physical | recall | 0.3132 | 0.3123 | 0.0009 | -0.0047 | 0.0062 | False |
| M1-M4 @21 | physical | precision | 0.1317 | 0.1312 | 0.0006 | -0.0003 | 0.0015 | False |
| M1-M4 @21 | physical | weak_recall | 0.2353 | 0.2374 | -0.0021 | -0.0087 | 0.0051 | False |
| M1-M4 @21 | physical | matched_rmse_px | 1.3375 | 1.3392 | -0.0017 | -0.0058 | 0.0023 | False |
| M1-M4 @21 | physical | strength_mae | 82.1123 | 82.7262 | -0.6139 | -3.1419 | 1.5051 | False |
| M1-M4 @21 | physical | mass_ratio | 1.1358 | 1.1088 | 0.0270 | -0.0082 | 0.0532 | False |
| M1-M4 @21 | clean | S | 0.0920 | 0.0928 | -0.0007 | -0.0034 | 0.0018 | False |
| M1-M4 @21 | clean | S_d1 | 0.0328 | 0.0337 | -0.0009 | -0.0028 | 0.0008 | False |
| M1-M4 @21 | clean | S_d4 | 0.2002 | 0.2000 | 0.0002 | -0.0034 | 0.0038 | False |
| M1-M4 @21 | clean | S_root4 | 0.0777 | 0.0779 | -0.0002 | -0.0018 | 0.0012 | False |
| M1-M4 @21 | clean | S_scaled | 0.0837 | 0.0840 | -0.0002 | -0.0022 | 0.0017 | False |
| M1-M4 @21 | clean | recall | 0.3128 | 0.3112 | 0.0016 | -0.0039 | 0.0070 | False |
| M1-M4 @21 | clean | precision | 0.1359 | 0.1352 | 0.0007 | -0.0013 | 0.0028 | False |
| M1-M4 @21 | clean | weak_recall | 0.2306 | 0.2291 | 0.0014 | -0.0054 | 0.0082 | False |
| M1-M4 @21 | clean | matched_rmse_px | 1.3280 | 1.3273 | 0.0007 | -0.0034 | 0.0052 | False |
| M1-M4 @21 | clean | strength_mae | 81.7661 | 81.4975 | 0.2685 | -2.4430 | 3.1327 | False |
| M1-M4 @21 | clean | mass_ratio | 1.0117 | 0.9931 | 0.0186 | -0.0174 | 0.0491 | False |
| M1-M4 @21 | nominal_counted | S | 0.0867 | 0.0864 | 0.0003 | -0.0013 | 0.0018 | False |
| M1-M4 @21 | nominal_counted | S_d1 | 0.0309 | 0.0311 | -0.0002 | -0.0012 | 0.0005 | False |
| M1-M4 @21 | nominal_counted | S_d4 | 0.1908 | 0.1895 | 0.0013 | -0.0018 | 0.0042 | False |
| M1-M4 @21 | nominal_counted | S_root4 | 0.0752 | 0.0749 | 0.0004 | -0.0007 | 0.0013 | False |
| M1-M4 @21 | nominal_counted | S_scaled | 0.0792 | 0.0782 | 0.0009 | -0.0001 | 0.0019 | False |
| M1-M4 @21 | nominal_counted | recall | 0.3134 | 0.3099 | 0.0035 | -0.0025 | 0.0095 | False |
| M1-M4 @21 | nominal_counted | precision | 0.1339 | 0.1329 | 0.0009 | -0.0005 | 0.0024 | False |
| M1-M4 @21 | nominal_counted | weak_recall | 0.2359 | 0.2344 | 0.0015 | -0.0041 | 0.0079 | False |
| M1-M4 @21 | nominal_counted | matched_rmse_px | 1.3348 | 1.3339 | 0.0009 | -0.0035 | 0.0055 | False |
| M1-M4 @21 | nominal_counted | strength_mae | 80.9682 | 81.7809 | -0.8128 | -4.7139 | 2.2965 | False |
| M1-M4 @21 | nominal_counted | mass_ratio | 1.0602 | 1.0340 | 0.0262 | -0.0090 | 0.0536 | False |
| M1-M4 @21 | defocus_p_B | S | 0.0858 | 0.0858 | 0.0000 | -0.0016 | 0.0015 | False |
| M1-M4 @21 | defocus_p_B | S_d1 | 0.0302 | 0.0303 | -0.0001 | -0.0010 | 0.0006 | False |
| M1-M4 @21 | defocus_p_B | S_d4 | 0.1899 | 0.1891 | 0.0008 | -0.0022 | 0.0040 | False |
| M1-M4 @21 | defocus_p_B | S_root4 | 0.0752 | 0.0750 | 0.0002 | -0.0010 | 0.0012 | False |
| M1-M4 @21 | defocus_p_B | S_scaled | 0.0797 | 0.0792 | 0.0005 | -0.0007 | 0.0018 | False |
| M1-M4 @21 | defocus_p_B | recall | 0.3203 | 0.3187 | 0.0015 | -0.0041 | 0.0068 | False |
| M1-M4 @21 | defocus_p_B | precision | 0.1333 | 0.1328 | 0.0005 | -0.0008 | 0.0020 | False |
| M1-M4 @21 | defocus_p_B | weak_recall | 0.2393 | 0.2424 | -0.0031 | -0.0090 | 0.0036 | False |
| M1-M4 @21 | defocus_p_B | matched_rmse_px | 1.3363 | 1.3382 | -0.0019 | -0.0075 | 0.0037 | False |
| M1-M4 @21 | defocus_p_B | strength_mae | 82.4966 | 82.8504 | -0.3539 | -2.5278 | 1.5143 | False |
| M1-M4 @21 | defocus_p_B | mass_ratio | 1.1317 | 1.1036 | 0.0282 | -0.0078 | 0.0567 | False |
| M1-M4 @21 | defocus_m_C | S | 0.0844 | 0.0844 | 0.0000 | -0.0018 | 0.0016 | False |
| M1-M4 @21 | defocus_m_C | S_d1 | 0.0295 | 0.0299 | -0.0004 | -0.0015 | 0.0004 | False |
| M1-M4 @21 | defocus_m_C | S_d4 | 0.1885 | 0.1874 | 0.0011 | -0.0013 | 0.0037 | False |
| M1-M4 @21 | defocus_m_C | S_root4 | 0.0733 | 0.0731 | 0.0001 | -0.0009 | 0.0010 | False |
| M1-M4 @21 | defocus_m_C | S_scaled | 0.0789 | 0.0784 | 0.0004 | -0.0012 | 0.0020 | False |
| M1-M4 @21 | defocus_m_C | recall | 0.3155 | 0.3158 | -0.0004 | -0.0058 | 0.0047 | False |
| M1-M4 @21 | defocus_m_C | precision | 0.1312 | 0.1304 | 0.0008 | -0.0002 | 0.0020 | False |
| M1-M4 @21 | defocus_m_C | weak_recall | 0.2372 | 0.2403 | -0.0031 | -0.0079 | 0.0013 | False |
| M1-M4 @21 | defocus_m_C | matched_rmse_px | 1.3391 | 1.3409 | -0.0019 | -0.0075 | 0.0038 | False |
| M1-M4 @21 | defocus_m_C | strength_mae | 82.3557 | 83.0115 | -0.6557 | -3.8337 | 2.5471 | False |
| M1-M4 @21 | defocus_m_C | mass_ratio | 1.1815 | 1.1500 | 0.0315 | -0.0034 | 0.0570 | False |
| M1-M4 @21 | astig_D | S | 0.0850 | 0.0847 | 0.0002 | -0.0009 | 0.0014 | False |
| M1-M4 @21 | astig_D | S_d1 | 0.0299 | 0.0299 | 0.0000 | -0.0009 | 0.0009 | False |
| M1-M4 @21 | astig_D | S_d4 | 0.1890 | 0.1879 | 0.0011 | -0.0010 | 0.0035 | False |
| M1-M4 @21 | astig_D | S_root4 | 0.0730 | 0.0728 | 0.0002 | -0.0006 | 0.0008 | False |
| M1-M4 @21 | astig_D | S_scaled | 0.0792 | 0.0782 | 0.0009 | -0.0002 | 0.0020 | False |
| M1-M4 @21 | astig_D | recall | 0.3113 | 0.3117 | -0.0003 | -0.0069 | 0.0058 | False |
| M1-M4 @21 | astig_D | precision | 0.1300 | 0.1298 | 0.0002 | -0.0005 | 0.0009 | False |
| M1-M4 @21 | astig_D | weak_recall | 0.2357 | 0.2389 | -0.0033 | -0.0108 | 0.0053 | False |
| M1-M4 @21 | astig_D | matched_rmse_px | 1.3402 | 1.3417 | -0.0015 | -0.0064 | 0.0031 | False |
| M1-M4 @21 | astig_D | strength_mae | 82.5719 | 82.7628 | -0.1909 | -2.4930 | 1.7795 | False |
| M1-M4 @21 | astig_D | mass_ratio | 1.1606 | 1.1305 | 0.0301 | -0.0099 | 0.0602 | False |
| M1-M4 @21 | alpha105_E | S | 0.0862 | 0.0862 | 0.0000 | -0.0014 | 0.0015 | False |
| M1-M4 @21 | alpha105_E | S_d1 | 0.0307 | 0.0307 | -0.0000 | -0.0012 | 0.0010 | False |
| M1-M4 @21 | alpha105_E | S_d4 | 0.1902 | 0.1894 | 0.0008 | -0.0018 | 0.0033 | False |
| M1-M4 @21 | alpha105_E | S_root4 | 0.0743 | 0.0739 | 0.0004 | -0.0007 | 0.0012 | False |
| M1-M4 @21 | alpha105_E | S_scaled | 0.0791 | 0.0786 | 0.0006 | -0.0006 | 0.0017 | False |
| M1-M4 @21 | alpha105_E | recall | 0.3105 | 0.3079 | 0.0026 | -0.0029 | 0.0077 | False |
| M1-M4 @21 | alpha105_E | precision | 0.1330 | 0.1320 | 0.0009 | -0.0004 | 0.0020 | False |
| M1-M4 @21 | alpha105_E | weak_recall | 0.2321 | 0.2320 | 0.0001 | -0.0074 | 0.0088 | False |
| M1-M4 @21 | alpha105_E | matched_rmse_px | 1.3347 | 1.3363 | -0.0016 | -0.0050 | 0.0013 | False |
| M1-M4 @21 | alpha105_E | strength_mae | 81.3390 | 82.4849 | -1.1460 | -3.8690 | 0.8205 | False |
| M1-M4 @21 | alpha105_E | mass_ratio | 1.0901 | 1.0690 | 0.0211 | -0.0100 | 0.0442 | False |
| M1-M0 @7 | physical | S | 0.0478 | 0.0499 | -0.0021 | -0.0042 | -0.0002 | True |
| M1-M0 @7 | physical | S_d1 | 0.0151 | 0.0161 | -0.0010 | -0.0019 | -0.0002 | True |
| M1-M0 @7 | physical | S_d4 | 0.1274 | 0.1333 | -0.0059 | -0.0089 | -0.0026 | True |
| M1-M0 @7 | physical | S_root4 | 0.0502 | 0.0520 | -0.0018 | -0.0037 | 0.0002 | False |
| M1-M0 @7 | physical | S_scaled | 0.0434 | 0.0444 | -0.0011 | -0.0031 | 0.0008 | False |
| M1-M0 @7 | physical | recall | 0.1838 | 0.2005 | -0.0167 | -0.0258 | -0.0071 | True |
| M1-M0 @7 | physical | precision | 0.1163 | 0.1157 | 0.0006 | -0.0021 | 0.0032 | False |
| M1-M0 @7 | physical | weak_recall | 0.1443 | 0.1637 | -0.0194 | -0.0304 | -0.0087 | True |
| M1-M0 @7 | physical | matched_rmse_px | 1.3668 | 1.3685 | -0.0018 | -0.0061 | 0.0030 | False |
| M1-M0 @7 | physical | strength_mae | 86.0652 | 79.3567 | 6.7084 | 3.4462 | 9.5822 | True |
| M1-M0 @7 | physical | mass_ratio | 0.7056 | 0.7755 | -0.0699 | -0.0920 | -0.0449 | True |
| M1-M0 @7 | clean | S | 0.0503 | 0.0539 | -0.0036 | -0.0058 | -0.0014 | True |
| M1-M0 @7 | clean | S_d1 | 0.0160 | 0.0174 | -0.0015 | -0.0024 | -0.0006 | True |
| M1-M0 @7 | clean | S_d4 | 0.1326 | 0.1413 | -0.0087 | -0.0119 | -0.0054 | True |
| M1-M0 @7 | clean | S_root4 | 0.0520 | 0.0542 | -0.0021 | -0.0040 | -0.0002 | True |
| M1-M0 @7 | clean | S_scaled | 0.0448 | 0.0475 | -0.0027 | -0.0049 | -0.0005 | True |
| M1-M0 @7 | clean | recall | 0.1839 | 0.1979 | -0.0141 | -0.0228 | -0.0045 | True |
| M1-M0 @7 | clean | precision | 0.1191 | 0.1194 | -0.0003 | -0.0028 | 0.0019 | False |
| M1-M0 @7 | clean | weak_recall | 0.1385 | 0.1541 | -0.0156 | -0.0276 | -0.0039 | True |
| M1-M0 @7 | clean | matched_rmse_px | 1.3608 | 1.3628 | -0.0020 | -0.0074 | 0.0035 | False |
| M1-M0 @7 | clean | strength_mae | 85.3915 | 78.4397 | 6.9518 | 3.3174 | 11.6033 | True |
| M1-M0 @7 | clean | mass_ratio | 0.6278 | 0.7093 | -0.0814 | -0.1022 | -0.0574 | True |
| M1-M0 @7 | nominal_counted | S | 0.0481 | 0.0503 | -0.0022 | -0.0041 | -0.0004 | True |
| M1-M0 @7 | nominal_counted | S_d1 | 0.0151 | 0.0161 | -0.0010 | -0.0017 | -0.0002 | True |
| M1-M0 @7 | nominal_counted | S_d4 | 0.1276 | 0.1337 | -0.0062 | -0.0089 | -0.0030 | True |
| M1-M0 @7 | nominal_counted | S_root4 | 0.0509 | 0.0529 | -0.0020 | -0.0039 | -0.0001 | True |
| M1-M0 @7 | nominal_counted | S_scaled | 0.0432 | 0.0443 | -0.0011 | -0.0030 | 0.0008 | False |
| M1-M0 @7 | nominal_counted | recall | 0.1850 | 0.2021 | -0.0170 | -0.0258 | -0.0076 | True |
| M1-M0 @7 | nominal_counted | precision | 0.1175 | 0.1171 | 0.0004 | -0.0022 | 0.0027 | False |
| M1-M0 @7 | nominal_counted | weak_recall | 0.1435 | 0.1628 | -0.0193 | -0.0310 | -0.0082 | True |
| M1-M0 @7 | nominal_counted | matched_rmse_px | 1.3653 | 1.3666 | -0.0013 | -0.0058 | 0.0031 | False |
| M1-M0 @7 | nominal_counted | strength_mae | 86.2689 | 79.1830 | 7.0859 | 3.6174 | 10.4901 | True |
| M1-M0 @7 | nominal_counted | mass_ratio | 0.6693 | 0.7374 | -0.0681 | -0.0813 | -0.0495 | True |
| M1-M0 @7 | defocus_p_B | S | 0.0477 | 0.0499 | -0.0022 | -0.0045 | -0.0000 | True |
| M1-M0 @7 | defocus_p_B | S_d1 | 0.0151 | 0.0161 | -0.0010 | -0.0021 | -0.0001 | True |
| M1-M0 @7 | defocus_p_B | S_d4 | 0.1270 | 0.1333 | -0.0063 | -0.0097 | -0.0025 | True |
| M1-M0 @7 | defocus_p_B | S_root4 | 0.0505 | 0.0524 | -0.0018 | -0.0041 | 0.0004 | False |
| M1-M0 @7 | defocus_p_B | S_scaled | 0.0433 | 0.0444 | -0.0011 | -0.0034 | 0.0010 | False |
| M1-M0 @7 | defocus_p_B | recall | 0.1852 | 0.2028 | -0.0175 | -0.0277 | -0.0065 | True |
| M1-M0 @7 | defocus_p_B | precision | 0.1166 | 0.1158 | 0.0008 | -0.0024 | 0.0035 | False |
| M1-M0 @7 | defocus_p_B | weak_recall | 0.1461 | 0.1665 | -0.0204 | -0.0323 | -0.0088 | True |
| M1-M0 @7 | defocus_p_B | matched_rmse_px | 1.3653 | 1.3672 | -0.0019 | -0.0070 | 0.0034 | False |
| M1-M0 @7 | defocus_p_B | strength_mae | 85.7923 | 78.7055 | 7.0867 | 3.9928 | 9.7653 | True |
| M1-M0 @7 | defocus_p_B | mass_ratio | 0.6998 | 0.7713 | -0.0715 | -0.0951 | -0.0463 | True |
| M1-M0 @7 | defocus_m_C | S | 0.0479 | 0.0494 | -0.0015 | -0.0031 | 0.0002 | False |
| M1-M0 @7 | defocus_m_C | S_d1 | 0.0151 | 0.0159 | -0.0007 | -0.0012 | -0.0002 | True |
| M1-M0 @7 | defocus_m_C | S_d4 | 0.1271 | 0.1328 | -0.0056 | -0.0085 | -0.0021 | True |
| M1-M0 @7 | defocus_m_C | S_root4 | 0.0499 | 0.0512 | -0.0014 | -0.0030 | 0.0002 | False |
| M1-M0 @7 | defocus_m_C | S_scaled | 0.0436 | 0.0442 | -0.0007 | -0.0024 | 0.0011 | False |
| M1-M0 @7 | defocus_m_C | recall | 0.1820 | 0.1981 | -0.0161 | -0.0241 | -0.0068 | True |
| M1-M0 @7 | defocus_m_C | precision | 0.1159 | 0.1148 | 0.0011 | -0.0012 | 0.0032 | False |
| M1-M0 @7 | defocus_m_C | weak_recall | 0.1428 | 0.1628 | -0.0200 | -0.0298 | -0.0107 | True |
| M1-M0 @7 | defocus_m_C | matched_rmse_px | 1.3676 | 1.3702 | -0.0026 | -0.0084 | 0.0035 | False |
| M1-M0 @7 | defocus_m_C | strength_mae | 86.7015 | 80.1946 | 6.5069 | 3.4223 | 9.0344 | True |
| M1-M0 @7 | defocus_m_C | mass_ratio | 0.7179 | 0.8016 | -0.0838 | -0.1086 | -0.0568 | True |
| M1-M0 @7 | astig_D | S | 0.0478 | 0.0501 | -0.0023 | -0.0046 | -0.0002 | True |
| M1-M0 @7 | astig_D | S_d1 | 0.0150 | 0.0164 | -0.0014 | -0.0027 | -0.0003 | True |
| M1-M0 @7 | astig_D | S_d4 | 0.1275 | 0.1336 | -0.0061 | -0.0094 | -0.0023 | True |
| M1-M0 @7 | astig_D | S_root4 | 0.0502 | 0.0519 | -0.0017 | -0.0035 | 0.0001 | False |
| M1-M0 @7 | astig_D | S_scaled | 0.0434 | 0.0447 | -0.0013 | -0.0034 | 0.0007 | False |
| M1-M0 @7 | astig_D | recall | 0.1839 | 0.2006 | -0.0167 | -0.0260 | -0.0071 | True |
| M1-M0 @7 | astig_D | precision | 0.1162 | 0.1154 | 0.0008 | -0.0018 | 0.0034 | False |
| M1-M0 @7 | astig_D | weak_recall | 0.1449 | 0.1642 | -0.0193 | -0.0314 | -0.0077 | True |
| M1-M0 @7 | astig_D | matched_rmse_px | 1.3681 | 1.3706 | -0.0025 | -0.0067 | 0.0024 | False |
| M1-M0 @7 | astig_D | strength_mae | 85.9997 | 79.5099 | 6.4898 | 3.2716 | 9.2616 | True |
| M1-M0 @7 | astig_D | mass_ratio | 0.7109 | 0.7894 | -0.0785 | -0.1066 | -0.0500 | True |
| M1-M0 @7 | alpha105_E | S | 0.0478 | 0.0500 | -0.0022 | -0.0042 | -0.0003 | True |
| M1-M0 @7 | alpha105_E | S_d1 | 0.0150 | 0.0158 | -0.0008 | -0.0015 | -0.0002 | True |
| M1-M0 @7 | alpha105_E | S_d4 | 0.1276 | 0.1334 | -0.0057 | -0.0084 | -0.0028 | True |
| M1-M0 @7 | alpha105_E | S_root4 | 0.0504 | 0.0524 | -0.0021 | -0.0041 | 0.0001 | False |
| M1-M0 @7 | alpha105_E | S_scaled | 0.0433 | 0.0442 | -0.0010 | -0.0030 | 0.0008 | False |
| M1-M0 @7 | alpha105_E | recall | 0.1839 | 0.2006 | -0.0167 | -0.0255 | -0.0067 | True |
| M1-M0 @7 | alpha105_E | precision | 0.1166 | 0.1165 | 0.0001 | -0.0029 | 0.0029 | False |
| M1-M0 @7 | alpha105_E | weak_recall | 0.1435 | 0.1622 | -0.0188 | -0.0296 | -0.0082 | True |
| M1-M0 @7 | alpha105_E | matched_rmse_px | 1.3657 | 1.3662 | -0.0006 | -0.0055 | 0.0045 | False |
| M1-M0 @7 | alpha105_E | strength_mae | 85.9489 | 79.1102 | 6.8387 | 3.4538 | 10.4267 | True |
| M1-M0 @7 | alpha105_E | mass_ratio | 0.6970 | 0.7507 | -0.0537 | -0.0696 | -0.0333 | True |
| M1@7 - M0@21 | physical | S | 0.0478 | 0.0833 | -0.0355 | -0.0500 | -0.0232 | True |
| M1@7 - M0@21 | physical | S_d1 | 0.0151 | 0.0286 | -0.0135 | -0.0196 | -0.0082 | True |
| M1@7 - M0@21 | physical | S_d4 | 0.1274 | 0.1890 | -0.0616 | -0.0799 | -0.0446 | True |
| M1@7 - M0@21 | physical | S_root4 | 0.0502 | 0.0713 | -0.0211 | -0.0300 | -0.0125 | True |
| M1@7 - M0@21 | physical | S_scaled | 0.0434 | 0.0752 | -0.0318 | -0.0488 | -0.0193 | True |
| M1@7 - M0@21 | physical | recall | 0.1838 | 0.3196 | -0.1358 | -0.1733 | -0.1018 | True |
| M1@7 - M0@21 | physical | precision | 0.1163 | 0.1275 | -0.0111 | -0.0218 | -0.0012 | True |
| M1@7 - M0@21 | physical | weak_recall | 0.1443 | 0.2498 | -0.1055 | -0.1455 | -0.0691 | True |
| M1@7 - M0@21 | physical | matched_rmse_px | 1.3668 | 1.3465 | 0.0203 | -0.0044 | 0.0438 | False |
| M1@7 - M0@21 | physical | strength_mae | 86.0652 | 78.5480 | 7.5172 | -1.8455 | 15.5342 | False |
| M1@7 - M0@21 | physical | mass_ratio | 0.7056 | 1.0991 | -0.3935 | -0.4611 | -0.3240 | True |
| M1@7 - M0@21 | clean | S | 0.0503 | 0.0929 | -0.0426 | -0.0587 | -0.0290 | True |
| M1@7 - M0@21 | clean | S_d1 | 0.0160 | 0.0327 | -0.0167 | -0.0236 | -0.0104 | True |
| M1@7 - M0@21 | clean | S_d4 | 0.1326 | 0.2042 | -0.0716 | -0.0912 | -0.0539 | True |
| M1@7 - M0@21 | clean | S_root4 | 0.0520 | 0.0777 | -0.0257 | -0.0370 | -0.0156 | True |
| M1@7 - M0@21 | clean | S_scaled | 0.0448 | 0.0852 | -0.0403 | -0.0618 | -0.0252 | True |
| M1@7 - M0@21 | clean | recall | 0.1839 | 0.3197 | -0.1358 | -0.1802 | -0.0991 | True |
| M1@7 - M0@21 | clean | precision | 0.1191 | 0.1349 | -0.0158 | -0.0260 | -0.0060 | True |
| M1@7 - M0@21 | clean | weak_recall | 0.1385 | 0.2409 | -0.1024 | -0.1490 | -0.0661 | True |
| M1@7 - M0@21 | clean | matched_rmse_px | 1.3608 | 1.3303 | 0.0306 | 0.0044 | 0.0581 | True |
| M1@7 - M0@21 | clean | strength_mae | 85.3915 | 78.7330 | 6.6585 | -0.5922 | 12.6985 | False |
| M1@7 - M0@21 | clean | mass_ratio | 0.6278 | 1.0707 | -0.4429 | -0.5314 | -0.3587 | True |
| M1@7 - M0@21 | nominal_counted | S | 0.0481 | 0.0844 | -0.0363 | -0.0537 | -0.0233 | True |
| M1@7 - M0@21 | nominal_counted | S_d1 | 0.0151 | 0.0291 | -0.0140 | -0.0211 | -0.0082 | True |
| M1@7 - M0@21 | nominal_counted | S_d4 | 0.1276 | 0.1899 | -0.0623 | -0.0835 | -0.0440 | True |
| M1@7 - M0@21 | nominal_counted | S_root4 | 0.0509 | 0.0728 | -0.0218 | -0.0320 | -0.0128 | True |
| M1@7 - M0@21 | nominal_counted | S_scaled | 0.0432 | 0.0754 | -0.0321 | -0.0514 | -0.0190 | True |
| M1@7 - M0@21 | nominal_counted | recall | 0.1850 | 0.3177 | -0.1327 | -0.1680 | -0.1018 | True |
| M1@7 - M0@21 | nominal_counted | precision | 0.1175 | 0.1295 | -0.0120 | -0.0217 | -0.0027 | True |
| M1@7 - M0@21 | nominal_counted | weak_recall | 0.1435 | 0.2459 | -0.1024 | -0.1417 | -0.0687 | True |
| M1@7 - M0@21 | nominal_counted | matched_rmse_px | 1.3653 | 1.3431 | 0.0222 | -0.0037 | 0.0493 | False |
| M1@7 - M0@21 | nominal_counted | strength_mae | 86.2689 | 77.9324 | 8.3365 | -0.4432 | 16.6474 | False |
| M1@7 - M0@21 | nominal_counted | mass_ratio | 0.6693 | 1.0359 | -0.3666 | -0.4211 | -0.3100 | True |
| M1@7 - M0@21 | defocus_p_B | S | 0.0477 | 0.0833 | -0.0356 | -0.0492 | -0.0239 | True |
| M1@7 - M0@21 | defocus_p_B | S_d1 | 0.0151 | 0.0283 | -0.0132 | -0.0186 | -0.0082 | True |
| M1@7 - M0@21 | defocus_p_B | S_d4 | 0.1270 | 0.1890 | -0.0620 | -0.0787 | -0.0459 | True |
| M1@7 - M0@21 | defocus_p_B | S_root4 | 0.0505 | 0.0722 | -0.0217 | -0.0303 | -0.0131 | True |
| M1@7 - M0@21 | defocus_p_B | S_scaled | 0.0433 | 0.0756 | -0.0323 | -0.0491 | -0.0199 | True |
| M1@7 - M0@21 | defocus_p_B | recall | 0.1852 | 0.3252 | -0.1400 | -0.1774 | -0.1060 | True |
| M1@7 - M0@21 | defocus_p_B | precision | 0.1166 | 0.1283 | -0.0117 | -0.0222 | -0.0016 | True |
| M1@7 - M0@21 | defocus_p_B | weak_recall | 0.1461 | 0.2549 | -0.1088 | -0.1516 | -0.0698 | True |
| M1@7 - M0@21 | defocus_p_B | matched_rmse_px | 1.3653 | 1.3453 | 0.0200 | -0.0046 | 0.0431 | False |
| M1@7 - M0@21 | defocus_p_B | strength_mae | 85.7923 | 78.0678 | 7.7244 | -0.3131 | 14.7380 | False |
| M1@7 - M0@21 | defocus_p_B | mass_ratio | 0.6998 | 1.0890 | -0.3892 | -0.4541 | -0.3196 | True |
| M1@7 - M0@21 | defocus_m_C | S | 0.0479 | 0.0829 | -0.0350 | -0.0483 | -0.0235 | True |
| M1@7 - M0@21 | defocus_m_C | S_d1 | 0.0151 | 0.0285 | -0.0134 | -0.0189 | -0.0083 | True |
| M1@7 - M0@21 | defocus_m_C | S_d4 | 0.1271 | 0.1889 | -0.0618 | -0.0791 | -0.0457 | True |
| M1@7 - M0@21 | defocus_m_C | S_root4 | 0.0499 | 0.0705 | -0.0206 | -0.0304 | -0.0119 | True |
| M1@7 - M0@21 | defocus_m_C | S_scaled | 0.0436 | 0.0754 | -0.0319 | -0.0482 | -0.0198 | True |
| M1@7 - M0@21 | defocus_m_C | recall | 0.1820 | 0.3241 | -0.1422 | -0.1812 | -0.1052 | True |
| M1@7 - M0@21 | defocus_m_C | precision | 0.1159 | 0.1264 | -0.0105 | -0.0224 | -0.0001 | True |
| M1@7 - M0@21 | defocus_m_C | weak_recall | 0.1428 | 0.2522 | -0.1094 | -0.1490 | -0.0716 | True |
| M1@7 - M0@21 | defocus_m_C | matched_rmse_px | 1.3676 | 1.3509 | 0.0168 | -0.0101 | 0.0444 | False |
| M1@7 - M0@21 | defocus_m_C | strength_mae | 86.7015 | 77.8100 | 8.8915 | -0.9363 | 17.0257 | False |
| M1@7 - M0@21 | defocus_m_C | mass_ratio | 0.7179 | 1.1501 | -0.4322 | -0.5064 | -0.3535 | True |
| M1@7 - M0@21 | astig_D | S | 0.0478 | 0.0832 | -0.0354 | -0.0501 | -0.0235 | True |
| M1@7 - M0@21 | astig_D | S_d1 | 0.0150 | 0.0289 | -0.0139 | -0.0204 | -0.0083 | True |
| M1@7 - M0@21 | astig_D | S_d4 | 0.1275 | 0.1887 | -0.0612 | -0.0799 | -0.0448 | True |
| M1@7 - M0@21 | astig_D | S_root4 | 0.0502 | 0.0709 | -0.0207 | -0.0299 | -0.0125 | True |
| M1@7 - M0@21 | astig_D | S_scaled | 0.0434 | 0.0755 | -0.0321 | -0.0499 | -0.0196 | True |
| M1@7 - M0@21 | astig_D | recall | 0.1839 | 0.3204 | -0.1365 | -0.1762 | -0.1013 | True |
| M1@7 - M0@21 | astig_D | precision | 0.1162 | 0.1264 | -0.0102 | -0.0208 | -0.0007 | True |
| M1@7 - M0@21 | astig_D | weak_recall | 0.1449 | 0.2516 | -0.1068 | -0.1498 | -0.0687 | True |
| M1@7 - M0@21 | astig_D | matched_rmse_px | 1.3681 | 1.3484 | 0.0197 | -0.0054 | 0.0447 | False |
| M1@7 - M0@21 | astig_D | strength_mae | 85.9997 | 79.2098 | 6.7899 | -2.7256 | 14.9491 | False |
| M1@7 - M0@21 | astig_D | mass_ratio | 0.7109 | 1.1246 | -0.4137 | -0.4892 | -0.3419 | True |
| M1@7 - M0@21 | alpha105_E | S | 0.0478 | 0.0835 | -0.0357 | -0.0510 | -0.0226 | True |
| M1@7 - M0@21 | alpha105_E | S_d1 | 0.0150 | 0.0285 | -0.0135 | -0.0196 | -0.0080 | True |
| M1@7 - M0@21 | alpha105_E | S_d4 | 0.1276 | 0.1892 | -0.0616 | -0.0817 | -0.0429 | True |
| M1@7 - M0@21 | alpha105_E | S_root4 | 0.0504 | 0.0717 | -0.0213 | -0.0304 | -0.0124 | True |
| M1@7 - M0@21 | alpha105_E | S_scaled | 0.0433 | 0.0746 | -0.0313 | -0.0485 | -0.0186 | True |
| M1@7 - M0@21 | alpha105_E | recall | 0.1839 | 0.3137 | -0.1298 | -0.1640 | -0.0977 | True |
| M1@7 - M0@21 | alpha105_E | precision | 0.1166 | 0.1287 | -0.0122 | -0.0228 | -0.0019 | True |
| M1@7 - M0@21 | alpha105_E | weak_recall | 0.1435 | 0.2442 | -0.1007 | -0.1369 | -0.0667 | True |
| M1@7 - M0@21 | alpha105_E | matched_rmse_px | 1.3657 | 1.3429 | 0.0228 | -0.0009 | 0.0450 | False |
| M1@7 - M0@21 | alpha105_E | strength_mae | 85.9489 | 78.4954 | 7.4536 | -2.5323 | 16.1271 | False |
| M1@7 - M0@21 | alpha105_E | mass_ratio | 0.6970 | 1.0532 | -0.3562 | -0.4186 | -0.2913 | True |

### Ranked metrics (IR-AP, AP, final recall)

| contrast | condition | endpoint | a | b | delta | lo | hi | resolved |
|---|---|---|---|---|---|---|---|---|
| M1-M0 @21 | physical | irap | 0.1113 | 0.0988 | 0.0125 | 0.0021 | 0.0252 | True |
| M1-M0 @21 | physical | ap | 0.0654 | 0.0616 | 0.0038 | -0.0003 | 0.0096 | False |
| M1-M0 @21 | physical | final_recall | 0.3651 | 0.3676 | -0.0025 | -0.0074 | 0.0039 | False |
| M1-M0 @21 | clean | irap | 0.1238 | 0.1232 | 0.0006 | -0.0058 | 0.0046 | False |
| M1-M0 @21 | clean | ap | 0.0686 | 0.0695 | -0.0009 | -0.0038 | 0.0015 | False |
| M1-M0 @21 | clean | final_recall | 0.3641 | 0.3716 | -0.0076 | -0.0131 | -0.0011 | True |
| M1-M0 @21 | nominal_counted | irap | 0.1181 | 0.1122 | 0.0059 | 0.0005 | 0.0111 | True |
| M1-M0 @21 | nominal_counted | ap | 0.0680 | 0.0657 | 0.0023 | -0.0006 | 0.0057 | False |
| M1-M0 @21 | nominal_counted | final_recall | 0.3650 | 0.3649 | 0.0001 | -0.0048 | 0.0055 | False |
| M1-M0 @21 | defocus_p_B | irap | 0.1122 | 0.0964 | 0.0158 | 0.0021 | 0.0304 | True |
| M1-M0 @21 | defocus_p_B | ap | 0.0675 | 0.0623 | 0.0052 | -0.0001 | 0.0115 | False |
| M1-M0 @21 | defocus_p_B | final_recall | 0.3718 | 0.3717 | 0.0001 | -0.0043 | 0.0054 | False |
| M1-M0 @21 | defocus_m_C | irap | 0.1075 | 0.0941 | 0.0134 | 0.0005 | 0.0306 | True |
| M1-M0 @21 | defocus_m_C | ap | 0.0643 | 0.0609 | 0.0034 | -0.0013 | 0.0107 | False |
| M1-M0 @21 | defocus_m_C | final_recall | 0.3693 | 0.3742 | -0.0049 | -0.0122 | 0.0041 | False |
| M1-M0 @21 | astig_D | irap | 0.1116 | 0.0975 | 0.0141 | 0.0018 | 0.0296 | True |
| M1-M0 @21 | astig_D | ap | 0.0645 | 0.0607 | 0.0038 | -0.0007 | 0.0106 | False |
| M1-M0 @21 | astig_D | final_recall | 0.3619 | 0.3677 | -0.0058 | -0.0117 | 0.0025 | False |
| M1-M0 @21 | alpha105_E | irap | 0.1125 | 0.1037 | 0.0088 | 0.0021 | 0.0176 | True |
| M1-M0 @21 | alpha105_E | ap | 0.0658 | 0.0625 | 0.0032 | 0.0003 | 0.0077 | True |
| M1-M0 @21 | alpha105_E | final_recall | 0.3627 | 0.3621 | 0.0007 | -0.0034 | 0.0064 | False |
| M1-M2 @21 | physical | irap | 0.1113 | 0.1031 | 0.0082 | -0.0007 | 0.0139 | False |
| M1-M2 @21 | physical | ap | 0.0654 | 0.0612 | 0.0042 | -0.0002 | 0.0083 | False |
| M1-M2 @21 | physical | final_recall | 0.3651 | 0.3606 | 0.0044 | -0.0033 | 0.0124 | False |
| M1-M2 @21 | clean | irap | 0.1238 | 0.1212 | 0.0026 | -0.0041 | 0.0076 | False |
| M1-M2 @21 | clean | ap | 0.0686 | 0.0670 | 0.0016 | -0.0028 | 0.0050 | False |
| M1-M2 @21 | clean | final_recall | 0.3641 | 0.3592 | 0.0049 | -0.0021 | 0.0133 | False |
| M1-M2 @21 | nominal_counted | irap | 0.1181 | 0.1136 | 0.0045 | -0.0049 | 0.0121 | False |
| M1-M2 @21 | nominal_counted | ap | 0.0680 | 0.0641 | 0.0039 | -0.0014 | 0.0087 | False |
| M1-M2 @21 | nominal_counted | final_recall | 0.3650 | 0.3574 | 0.0076 | -0.0018 | 0.0169 | False |
| M1-M2 @21 | defocus_p_B | irap | 0.1122 | 0.1044 | 0.0078 | -0.0014 | 0.0136 | False |
| M1-M2 @21 | defocus_p_B | ap | 0.0675 | 0.0632 | 0.0044 | -0.0001 | 0.0082 | False |
| M1-M2 @21 | defocus_p_B | final_recall | 0.3718 | 0.3653 | 0.0065 | -0.0015 | 0.0140 | False |
| M1-M2 @21 | defocus_m_C | irap | 0.1075 | 0.0995 | 0.0081 | -0.0009 | 0.0155 | False |
| M1-M2 @21 | defocus_m_C | ap | 0.0643 | 0.0606 | 0.0037 | -0.0002 | 0.0071 | False |
| M1-M2 @21 | defocus_m_C | final_recall | 0.3693 | 0.3663 | 0.0031 | -0.0055 | 0.0110 | False |
| M1-M2 @21 | astig_D | irap | 0.1116 | 0.1027 | 0.0089 | 0.0006 | 0.0162 | True |
| M1-M2 @21 | astig_D | ap | 0.0645 | 0.0599 | 0.0046 | 0.0003 | 0.0091 | True |
| M1-M2 @21 | astig_D | final_recall | 0.3619 | 0.3572 | 0.0047 | -0.0022 | 0.0122 | False |
| M1-M2 @21 | alpha105_E | irap | 0.1125 | 0.1047 | 0.0078 | -0.0023 | 0.0139 | False |
| M1-M2 @21 | alpha105_E | ap | 0.0658 | 0.0618 | 0.0040 | -0.0009 | 0.0084 | False |
| M1-M2 @21 | alpha105_E | final_recall | 0.3627 | 0.3589 | 0.0038 | -0.0044 | 0.0132 | False |
| M1-M3 @21 | physical | irap | 0.1113 | 0.1109 | 0.0004 | -0.0002 | 0.0009 | False |
| M1-M3 @21 | physical | ap | 0.0654 | 0.0652 | 0.0002 | -0.0001 | 0.0004 | False |
| M1-M3 @21 | physical | final_recall | 0.3651 | 0.3648 | 0.0002 | -0.0005 | 0.0009 | False |
| M1-M3 @21 | clean | irap | 0.1238 | 0.1238 | -0.0000 | -0.0010 | 0.0008 | False |
| M1-M3 @21 | clean | ap | 0.0686 | 0.0685 | 0.0001 | -0.0003 | 0.0004 | False |
| M1-M3 @21 | clean | final_recall | 0.3641 | 0.3639 | 0.0002 | -0.0007 | 0.0011 | False |
| M1-M3 @21 | nominal_counted | irap | 0.1181 | 0.1178 | 0.0003 | -0.0004 | 0.0006 | False |
| M1-M3 @21 | nominal_counted | ap | 0.0680 | 0.0677 | 0.0002 | -0.0000 | 0.0004 | False |
| M1-M3 @21 | nominal_counted | final_recall | 0.3650 | 0.3644 | 0.0007 | -0.0002 | 0.0014 | False |
| M1-M3 @21 | defocus_p_B | irap | 0.1122 | 0.1117 | 0.0005 | -0.0004 | 0.0011 | False |
| M1-M3 @21 | defocus_p_B | ap | 0.0675 | 0.0672 | 0.0003 | -0.0001 | 0.0006 | False |
| M1-M3 @21 | defocus_p_B | final_recall | 0.3718 | 0.3713 | 0.0006 | -0.0002 | 0.0014 | False |
| M1-M3 @21 | defocus_m_C | irap | 0.1075 | 0.1071 | 0.0004 | -0.0002 | 0.0009 | False |
| M1-M3 @21 | defocus_m_C | ap | 0.0643 | 0.0641 | 0.0002 | -0.0001 | 0.0004 | False |
| M1-M3 @21 | defocus_m_C | final_recall | 0.3693 | 0.3693 | 0.0000 | -0.0008 | 0.0006 | False |
| M1-M3 @21 | astig_D | irap | 0.1116 | 0.1109 | 0.0007 | 0.0001 | 0.0015 | True |
| M1-M3 @21 | astig_D | ap | 0.0645 | 0.0642 | 0.0003 | 0.0000 | 0.0005 | True |
| M1-M3 @21 | astig_D | final_recall | 0.3619 | 0.3616 | 0.0003 | -0.0004 | 0.0010 | False |
| M1-M3 @21 | alpha105_E | irap | 0.1125 | 0.1124 | 0.0002 | -0.0008 | 0.0006 | False |
| M1-M3 @21 | alpha105_E | ap | 0.0658 | 0.0656 | 0.0001 | -0.0002 | 0.0004 | False |
| M1-M3 @21 | alpha105_E | final_recall | 0.3627 | 0.3627 | 0.0000 | -0.0008 | 0.0009 | False |
| M1-M4 @21 | physical | irap | 0.1113 | 0.1046 | 0.0067 | 0.0005 | 0.0112 | True |
| M1-M4 @21 | physical | ap | 0.0654 | 0.0634 | 0.0019 | -0.0002 | 0.0041 | False |
| M1-M4 @21 | physical | final_recall | 0.3651 | 0.3682 | -0.0031 | -0.0067 | 0.0010 | False |
| M1-M4 @21 | clean | irap | 0.1238 | 0.1199 | 0.0040 | -0.0006 | 0.0065 | False |
| M1-M4 @21 | clean | ap | 0.0686 | 0.0672 | 0.0014 | -0.0001 | 0.0030 | False |
| M1-M4 @21 | clean | final_recall | 0.3641 | 0.3653 | -0.0012 | -0.0047 | 0.0030 | False |
| M1-M4 @21 | nominal_counted | irap | 0.1181 | 0.1129 | 0.0051 | -0.0003 | 0.0089 | False |
| M1-M4 @21 | nominal_counted | ap | 0.0680 | 0.0661 | 0.0019 | -0.0002 | 0.0039 | False |
| M1-M4 @21 | nominal_counted | final_recall | 0.3650 | 0.3660 | -0.0010 | -0.0044 | 0.0029 | False |
| M1-M4 @21 | defocus_p_B | irap | 0.1122 | 0.1043 | 0.0079 | -0.0009 | 0.0142 | False |
| M1-M4 @21 | defocus_p_B | ap | 0.0675 | 0.0651 | 0.0024 | -0.0002 | 0.0052 | False |
| M1-M4 @21 | defocus_p_B | final_recall | 0.3718 | 0.3744 | -0.0025 | -0.0062 | 0.0017 | False |
| M1-M4 @21 | defocus_m_C | irap | 0.1075 | 0.1004 | 0.0072 | -0.0003 | 0.0135 | False |
| M1-M4 @21 | defocus_m_C | ap | 0.0643 | 0.0626 | 0.0017 | -0.0009 | 0.0046 | False |
| M1-M4 @21 | defocus_m_C | final_recall | 0.3693 | 0.3733 | -0.0040 | -0.0082 | 0.0008 | False |
| M1-M4 @21 | astig_D | irap | 0.1116 | 0.1040 | 0.0076 | 0.0008 | 0.0127 | True |
| M1-M4 @21 | astig_D | ap | 0.0645 | 0.0627 | 0.0018 | -0.0004 | 0.0039 | False |
| M1-M4 @21 | astig_D | final_recall | 0.3619 | 0.3665 | -0.0046 | -0.0088 | 0.0004 | False |
| M1-M4 @21 | alpha105_E | irap | 0.1125 | 0.1075 | 0.0050 | -0.0000 | 0.0082 | False |
| M1-M4 @21 | alpha105_E | ap | 0.0658 | 0.0638 | 0.0020 | 0.0000 | 0.0038 | True |
| M1-M4 @21 | alpha105_E | final_recall | 0.3627 | 0.3642 | -0.0015 | -0.0045 | 0.0018 | False |
| M1-M0 @7 | physical | irap | 0.0563 | 0.0544 | 0.0019 | -0.0006 | 0.0043 | False |
| M1-M0 @7 | physical | ap | 0.0404 | 0.0409 | -0.0005 | -0.0022 | 0.0011 | False |
| M1-M0 @7 | physical | final_recall | 0.3028 | 0.3116 | -0.0089 | -0.0158 | -0.0012 | True |
| M1-M0 @7 | clean | irap | 0.0591 | 0.0596 | -0.0005 | -0.0046 | 0.0025 | False |
| M1-M0 @7 | clean | ap | 0.0411 | 0.0431 | -0.0020 | -0.0045 | -0.0000 | True |
| M1-M0 @7 | clean | final_recall | 0.3018 | 0.3132 | -0.0115 | -0.0187 | -0.0035 | True |
| M1-M0 @7 | nominal_counted | irap | 0.0580 | 0.0561 | 0.0018 | -0.0009 | 0.0043 | False |
| M1-M0 @7 | nominal_counted | ap | 0.0409 | 0.0415 | -0.0005 | -0.0025 | 0.0010 | False |
| M1-M0 @7 | nominal_counted | final_recall | 0.3031 | 0.3113 | -0.0081 | -0.0151 | -0.0016 | True |
| M1-M0 @7 | defocus_p_B | irap | 0.0566 | 0.0547 | 0.0019 | -0.0005 | 0.0041 | False |
| M1-M0 @7 | defocus_p_B | ap | 0.0408 | 0.0413 | -0.0005 | -0.0021 | 0.0010 | False |
| M1-M0 @7 | defocus_p_B | final_recall | 0.3046 | 0.3126 | -0.0080 | -0.0142 | -0.0009 | True |
| M1-M0 @7 | defocus_m_C | irap | 0.0562 | 0.0536 | 0.0026 | 0.0000 | 0.0063 | True |
| M1-M0 @7 | defocus_m_C | ap | 0.0402 | 0.0405 | -0.0003 | -0.0016 | 0.0012 | False |
| M1-M0 @7 | defocus_m_C | final_recall | 0.3031 | 0.3119 | -0.0088 | -0.0148 | -0.0015 | True |
| M1-M0 @7 | astig_D | irap | 0.0562 | 0.0535 | 0.0027 | 0.0001 | 0.0054 | True |
| M1-M0 @7 | astig_D | ap | 0.0404 | 0.0406 | -0.0003 | -0.0020 | 0.0013 | False |
| M1-M0 @7 | astig_D | final_recall | 0.3027 | 0.3116 | -0.0089 | -0.0162 | -0.0014 | True |
| M1-M0 @7 | alpha105_E | irap | 0.0562 | 0.0555 | 0.0007 | -0.0024 | 0.0030 | False |
| M1-M0 @7 | alpha105_E | ap | 0.0402 | 0.0411 | -0.0009 | -0.0029 | 0.0010 | False |
| M1-M0 @7 | alpha105_E | final_recall | 0.3018 | 0.3110 | -0.0092 | -0.0167 | -0.0007 | True |
| M1@7 - M0@21 | physical | irap | 0.0563 | 0.0988 | -0.0426 | -0.1069 | -0.0177 | True |
| M1@7 - M0@21 | physical | ap | 0.0404 | 0.0616 | -0.0213 | -0.0427 | -0.0124 | True |
| M1@7 - M0@21 | physical | final_recall | 0.3028 | 0.3676 | -0.0648 | -0.0865 | -0.0426 | True |
| M1@7 - M0@21 | clean | irap | 0.0591 | 0.1232 | -0.0641 | -0.1442 | -0.0238 | True |
| M1@7 - M0@21 | clean | ap | 0.0411 | 0.0695 | -0.0284 | -0.0595 | -0.0150 | True |
| M1@7 - M0@21 | clean | final_recall | 0.3018 | 0.3716 | -0.0699 | -0.0976 | -0.0483 | True |
| M1@7 - M0@21 | nominal_counted | irap | 0.0580 | 0.1122 | -0.0542 | -0.1221 | -0.0213 | True |
| M1@7 - M0@21 | nominal_counted | ap | 0.0409 | 0.0657 | -0.0248 | -0.0499 | -0.0138 | True |
| M1@7 - M0@21 | nominal_counted | final_recall | 0.3031 | 0.3649 | -0.0618 | -0.0831 | -0.0413 | True |
| M1@7 - M0@21 | defocus_p_B | irap | 0.0566 | 0.0964 | -0.0398 | -0.1136 | -0.0174 | True |
| M1@7 - M0@21 | defocus_p_B | ap | 0.0408 | 0.0623 | -0.0215 | -0.0470 | -0.0129 | True |
| M1@7 - M0@21 | defocus_p_B | final_recall | 0.3046 | 0.3717 | -0.0671 | -0.0879 | -0.0460 | True |
| M1@7 - M0@21 | defocus_m_C | irap | 0.0562 | 0.0941 | -0.0379 | -0.0985 | -0.0181 | True |
| M1@7 - M0@21 | defocus_m_C | ap | 0.0402 | 0.0609 | -0.0207 | -0.0412 | -0.0130 | True |
| M1@7 - M0@21 | defocus_m_C | final_recall | 0.3031 | 0.3742 | -0.0712 | -0.0931 | -0.0447 | True |
| M1@7 - M0@21 | astig_D | irap | 0.0562 | 0.0975 | -0.0413 | -0.1019 | -0.0164 | True |
| M1@7 - M0@21 | astig_D | ap | 0.0404 | 0.0607 | -0.0204 | -0.0409 | -0.0119 | True |
| M1@7 - M0@21 | astig_D | final_recall | 0.3027 | 0.3677 | -0.0650 | -0.0878 | -0.0423 | True |
| M1@7 - M0@21 | alpha105_E | irap | 0.0562 | 0.1037 | -0.0476 | -0.1111 | -0.0181 | True |
| M1@7 - M0@21 | alpha105_E | ap | 0.0402 | 0.0625 | -0.0223 | -0.0445 | -0.0118 | True |
| M1@7 - M0@21 | alpha105_E | final_recall | 0.3018 | 0.3621 | -0.0602 | -0.0812 | -0.0380 | True |

### By nominal angle (M1 − M0 and others)

| alpha | contrast | endpoint | delta | lo | hi |
|---|---|---|---|---|---|
| 1 | M1-M0 @21 | S | 0.0058 | -0.0006 | 0.0137 |
| 1 | M1-M0 @21 | weak_recall | -0.0109 | -0.0217 | -0.0008 |
| 1 | M1-M0 @21 | ov_high_recall | nan | nan | nan |
| 1 | M1-M2 @21 | S | 0.0037 | -0.0020 | 0.0103 |
| 1 | M1-M2 @21 | weak_recall | 0.0105 | 0.0003 | 0.0238 |
| 1 | M1-M2 @21 | ov_high_recall | nan | nan | nan |
| 1 | M1-M3 @21 | S | 0.0006 | 0.0001 | 0.0011 |
| 1 | M1-M3 @21 | weak_recall | 0.0002 | -0.0012 | 0.0019 |
| 1 | M1-M3 @21 | ov_high_recall | nan | nan | nan |
| 1 | M1-M4 @21 | S | 0.0033 | 0.0020 | 0.0046 |
| 1 | M1-M4 @21 | weak_recall | 0.0022 | -0.0060 | 0.0128 |
| 1 | M1-M4 @21 | ov_high_recall | nan | nan | nan |
| 1 | M1-M0 @7 | S | -0.0032 | -0.0057 | -0.0006 |
| 1 | M1-M0 @7 | weak_recall | -0.0203 | -0.0330 | -0.0072 |
| 1 | M1-M0 @7 | ov_high_recall | nan | nan | nan |
| 1 | M1@7 - M0@21 | S | -0.0561 | -0.0766 | -0.0376 |
| 1 | M1@7 - M0@21 | weak_recall | -0.1335 | -0.2067 | -0.0742 |
| 1 | M1@7 - M0@21 | ov_high_recall | nan | nan | nan |
| 2 | M1-M0 @21 | S | 0.0019 | -0.0048 | 0.0091 |
| 2 | M1-M0 @21 | weak_recall | -0.0142 | -0.0261 | -0.0032 |
| 2 | M1-M0 @21 | ov_high_recall | -0.0175 | -0.0175 | -0.0175 |
| 2 | M1-M2 @21 | S | 0.0008 | -0.0024 | 0.0045 |
| 2 | M1-M2 @21 | weak_recall | -0.0047 | -0.0157 | 0.0044 |
| 2 | M1-M2 @21 | ov_high_recall | 0.0091 | 0.0091 | 0.0091 |
| 2 | M1-M3 @21 | S | 0.0004 | 0.0001 | 0.0007 |
| 2 | M1-M3 @21 | weak_recall | 0.0008 | -0.0005 | 0.0022 |
| 2 | M1-M3 @21 | ov_high_recall | 0.0012 | 0.0012 | 0.0012 |
| 2 | M1-M4 @21 | S | -0.0008 | -0.0031 | 0.0013 |
| 2 | M1-M4 @21 | weak_recall | -0.0052 | -0.0145 | 0.0036 |
| 2 | M1-M4 @21 | ov_high_recall | -0.0134 | -0.0134 | -0.0134 |
| 2 | M1-M0 @7 | S | -0.0010 | -0.0033 | 0.0014 |
| 2 | M1-M0 @7 | weak_recall | -0.0197 | -0.0333 | -0.0070 |
| 2 | M1-M0 @7 | ov_high_recall | -0.0047 | -0.0047 | -0.0047 |
| 2 | M1@7 - M0@21 | S | -0.0316 | -0.0512 | -0.0161 |
| 2 | M1@7 - M0@21 | weak_recall | -0.1045 | -0.1433 | -0.0686 |
| 2 | M1@7 - M0@21 | ov_high_recall | -0.0514 | -0.0514 | -0.0514 |
| 4 | M1-M0 @21 | S | -0.0013 | -0.0039 | 0.0013 |
| 4 | M1-M0 @21 | weak_recall | -0.0182 | -0.0314 | -0.0059 |
| 4 | M1-M0 @21 | ov_high_recall | -0.0103 | -0.0266 | 0.0065 |
| 4 | M1-M2 @21 | S | -0.0009 | -0.0030 | 0.0012 |
| 4 | M1-M2 @21 | weak_recall | -0.0103 | -0.0209 | -0.0014 |
| 4 | M1-M2 @21 | ov_high_recall | -0.0121 | -0.0343 | 0.0085 |
| 4 | M1-M3 @21 | S | -0.0002 | -0.0003 | -0.0001 |
| 4 | M1-M3 @21 | weak_recall | -0.0002 | -0.0009 | 0.0005 |
| 4 | M1-M3 @21 | ov_high_recall | -0.0000 | -0.0022 | 0.0022 |
| 4 | M1-M4 @21 | S | -0.0022 | -0.0047 | 0.0002 |
| 4 | M1-M4 @21 | weak_recall | -0.0031 | -0.0104 | 0.0027 |
| 4 | M1-M4 @21 | ov_high_recall | -0.0053 | -0.0190 | 0.0084 |
| 4 | M1-M0 @7 | S | -0.0021 | -0.0044 | -0.0007 |
| 4 | M1-M0 @7 | weak_recall | -0.0184 | -0.0283 | -0.0082 |
| 4 | M1-M0 @7 | ov_high_recall | -0.0246 | -0.0344 | -0.0142 |
| 4 | M1@7 - M0@21 | S | -0.0187 | -0.0252 | -0.0120 |
| 4 | M1@7 - M0@21 | weak_recall | -0.0786 | -0.0929 | -0.0546 |
| 4 | M1@7 - M0@21 | ov_high_recall | -0.1369 | -0.2022 | -0.0763 |

Discordance guide: compare clean vs counted vs physical rows, weak/mid/strong recall, and S vs S_scaled (intensity calibration) above; a benefit confined to clean frames, strong reflections or S_scaled only is not a detector improvement.

## Question 1 — what adaptation changes in the encoder

Primary representation endpoint: within-patch localization from blocks 2+3+4 on patches holding exactly one of the frame's strongest ceil(10%) A7 centers (conditional analysis; weaker neighbors retained; half-open pixel support). Ridge on standardized channels, penalty chosen on the three fixed seven-family training panels as grouped inner folds, refitted on all 21 families; identical test patches for all encoders. This conditional probe cannot establish full-frame detection.

### Offset recovery (2-D RMSE in px; training-mean baseline)

| encoder | condition | feature_set | r2 | rmse | baseline_rmse | n_train | n_test |
|---|---|---|---|---|---|---|---|
| M0 | clean | b11 | 0.0409 | 7.5277 | 7.6811 | 34045.0000 | 11706 |
| M1_s0 | clean | b11 | 0.0354 | 7.5483 | 7.6811 | 34045.0000 | 11706 |
| M1_s1 | clean | b11 | 0.0366 | 7.5432 | 7.6811 | 34045.0000 | 11706 |
| M2_s0 | clean | b11 | 0.0363 | 7.5448 | 7.6811 | 34045.0000 | 11706 |
| M2_s1 | clean | b11 | 0.0369 | 7.5424 | 7.6811 | 34045.0000 | 11706 |
| M3_s0 | clean | b11 | 0.0357 | 7.5473 | 7.6811 | 34045.0000 | 11706 |
| M3_s1 | clean | b11 | 0.0369 | 7.5419 | 7.6811 | 34045.0000 | 11706 |
| M4_s0 | clean | b11 | 0.0350 | 7.5499 | 7.6811 | 34045.0000 | 11706 |
| M4_s1 | clean | b11 | 0.0359 | 7.5458 | 7.6811 | 34045.0000 | 11706 |
| M0 | clean | b234 | 0.2593 | 6.6087 | 7.6811 | 34045.0000 | 11706 |
| M1_s0 | clean | b234 | 0.2575 | 6.6147 | 7.6811 | 34045.0000 | 11706 |
| M1_s1 | clean | b234 | 0.2599 | 6.6022 | 7.6811 | 34045.0000 | 11706 |
| M2_s0 | clean | b234 | 0.2577 | 6.6152 | 7.6811 | 34045.0000 | 11706 |
| M2_s1 | clean | b234 | 0.2560 | 6.6220 | 7.6811 | 34045.0000 | 11706 |
| M3_s0 | clean | b234 | 0.2575 | 6.6146 | 7.6811 | 34045.0000 | 11706 |
| M3_s1 | clean | b234 | 0.2597 | 6.6031 | 7.6811 | 34045.0000 | 11706 |
| M4_s0 | clean | b234 | 0.2580 | 6.6141 | 7.6811 | 34045.0000 | 11706 |
| M4_s1 | clean | b234 | 0.2549 | 6.6269 | 7.6811 | 34045.0000 | 11706 |
| M0 | clean | b234+position | 0.3044 | 6.3759 | 7.6811 | 34045.0000 | 11706 |
| M1_s0 | clean | b234+position | 0.3030 | 6.3798 | 7.6811 | 34045.0000 | 11706 |
| M1_s1 | clean | b234+position | 0.3045 | 6.3718 | 7.6811 | 34045.0000 | 11706 |
| M2_s0 | clean | b234+position | 0.3016 | 6.3870 | 7.6811 | 34045.0000 | 11706 |
| M2_s1 | clean | b234+position | 0.3005 | 6.3915 | 7.6811 | 34045.0000 | 11706 |
| M3_s0 | clean | b234+position | 0.3031 | 6.3797 | 7.6811 | 34045.0000 | 11706 |
| M3_s1 | clean | b234+position | 0.3045 | 6.3722 | 7.6811 | 34045.0000 | 11706 |
| M4_s0 | clean | b234+position | 0.3023 | 6.3842 | 7.6811 | 34045.0000 | 11706 |
| M4_s1 | clean | b234+position | 0.3011 | 6.3896 | 7.6811 | 34045.0000 | 11706 |
| M0 | clean | b234_11 | 0.2654 | 6.5768 | 7.6811 | 34045.0000 | 11706 |
| M1_s0 | clean | b234_11 | 0.2571 | 6.6127 | 7.6811 | 34045.0000 | 11706 |
| M1_s1 | clean | b234_11 | 0.2616 | 6.5909 | 7.6811 | 34045.0000 | 11706 |
| M2_s0 | clean | b234_11 | 0.2601 | 6.6003 | 7.6811 | 34045.0000 | 11706 |
| M2_s1 | clean | b234_11 | 0.2578 | 6.6101 | 7.6811 | 34045.0000 | 11706 |
| M3_s0 | clean | b234_11 | 0.2571 | 6.6127 | 7.6811 | 34045.0000 | 11706 |
| M3_s1 | clean | b234_11 | 0.2615 | 6.5916 | 7.6811 | 34045.0000 | 11706 |
| M4_s0 | clean | b234_11 | 0.2596 | 6.6024 | 7.6811 | 34045.0000 | 11706 |
| M4_s1 | clean | b234_11 | 0.2567 | 6.6153 | 7.6811 | 34045.0000 | 11706 |
| M0 | clean | b234_knn15 | 0.2044 | 6.8893 | nan | 20000.0000 | 5000 |
| M1_s0 | clean | b234_knn15 | 0.2035 | 6.8916 | nan | 20000.0000 | 5000 |
| M1_s1 | clean | b234_knn15 | 0.2096 | 6.8655 | nan | 20000.0000 | 5000 |
| M2_s0 | clean | b234_knn15 | 0.2051 | 6.8842 | nan | 20000.0000 | 5000 |
| M2_s1 | clean | b234_knn15 | 0.2007 | 6.9033 | nan | 20000.0000 | 5000 |
| M3_s0 | clean | b234_knn15 | 0.2050 | 6.8852 | nan | 20000.0000 | 5000 |
| M3_s1 | clean | b234_knn15 | 0.2093 | 6.8667 | nan | 20000.0000 | 5000 |
| M4_s0 | clean | b234_knn15 | 0.2116 | 6.8583 | nan | 20000.0000 | 5000 |
| M4_s1 | clean | b234_knn15 | 0.2053 | 6.8841 | nan | 20000.0000 | 5000 |
| M0 | clean | pixels | 0.0494 | 7.4756 | 7.6811 | 34045.0000 | 11706 |
| M1_s0 | clean | pixels | 0.0494 | 7.4756 | 7.6811 | 34045.0000 | 11706 |
| M1_s1 | clean | pixels | 0.0494 | 7.4756 | 7.6811 | 34045.0000 | 11706 |
| M2_s0 | clean | pixels | 0.0494 | 7.4756 | 7.6811 | 34045.0000 | 11706 |
| M2_s1 | clean | pixels | 0.0494 | 7.4756 | 7.6811 | 34045.0000 | 11706 |
| M3_s0 | clean | pixels | 0.0494 | 7.4756 | 7.6811 | 34045.0000 | 11706 |
| M3_s1 | clean | pixels | 0.0494 | 7.4756 | 7.6811 | 34045.0000 | 11706 |
| M4_s0 | clean | pixels | 0.0494 | 7.4756 | 7.6811 | 34045.0000 | 11706 |
| M4_s1 | clean | pixels | 0.0494 | 7.4756 | 7.6811 | 34045.0000 | 11706 |
| M0 | clean | position | 0.1572 | 7.0009 | 7.6811 | 34045.0000 | 11706 |
| M1_s0 | clean | position | 0.1572 | 7.0009 | 7.6811 | 34045.0000 | 11706 |
| M1_s1 | clean | position | 0.1572 | 7.0009 | 7.6811 | 34045.0000 | 11706 |
| M2_s0 | clean | position | 0.1572 | 7.0009 | 7.6811 | 34045.0000 | 11706 |
| M2_s1 | clean | position | 0.1572 | 7.0009 | 7.6811 | 34045.0000 | 11706 |
| M3_s0 | clean | position | 0.1572 | 7.0009 | 7.6811 | 34045.0000 | 11706 |
| M3_s1 | clean | position | 0.1572 | 7.0009 | 7.6811 | 34045.0000 | 11706 |
| M4_s0 | clean | position | 0.1572 | 7.0009 | 7.6811 | 34045.0000 | 11706 |
| M4_s1 | clean | position | 0.1572 | 7.0009 | 7.6811 | 34045.0000 | 11706 |
| M0 | clean | pre | 0.0539 | 7.4546 | 7.6811 | 34045.0000 | 11706 |
| M1_s0 | clean | pre | 0.0537 | 7.4556 | 7.6811 | 34045.0000 | 11706 |
| M1_s1 | clean | pre | 0.0537 | 7.4558 | 7.6811 | 34045.0000 | 11706 |
| M2_s0 | clean | pre | 0.0539 | 7.4546 | 7.6811 | 34045.0000 | 11706 |
| M2_s1 | clean | pre | 0.0539 | 7.4546 | 7.6811 | 34045.0000 | 11706 |
| M3_s0 | clean | pre | 0.0537 | 7.4556 | 7.6811 | 34045.0000 | 11706 |
| M3_s1 | clean | pre | 0.0537 | 7.4558 | 7.6811 | 34045.0000 | 11706 |
| M4_s0 | clean | pre | 0.0539 | 7.4545 | 7.6811 | 34045.0000 | 11706 |
| M4_s1 | clean | pre | 0.0542 | 7.4540 | 7.6811 | 34045.0000 | 11706 |
| M0 | nominal_counted | b11 | 0.0398 | 7.5317 | 7.6811 | 34045.0000 | 11706 |
| M1_s0 | nominal_counted | b11 | 0.0339 | 7.5539 | 7.6811 | 34045.0000 | 11706 |
| M1_s1 | nominal_counted | b11 | 0.0350 | 7.5492 | 7.6811 | 34045.0000 | 11706 |
| M2_s0 | nominal_counted | b11 | 0.0344 | 7.5520 | 7.6811 | 34045.0000 | 11706 |
| M2_s1 | nominal_counted | b11 | 0.0351 | 7.5489 | 7.6811 | 34045.0000 | 11706 |
| M3_s0 | nominal_counted | b11 | 0.0342 | 7.5529 | 7.6811 | 34045.0000 | 11706 |
| M3_s1 | nominal_counted | b11 | 0.0353 | 7.5480 | 7.6811 | 34045.0000 | 11706 |
| M4_s0 | nominal_counted | b11 | 0.0333 | 7.5562 | 7.6811 | 34045.0000 | 11706 |
| M4_s1 | nominal_counted | b11 | 0.0344 | 7.5513 | 7.6811 | 34045.0000 | 11706 |
| M0 | nominal_counted | b234 | 0.2371 | 6.7040 | 7.6811 | 34045.0000 | 11706 |
| M1_s0 | nominal_counted | b234 | 0.2395 | 6.6934 | 7.6811 | 34045.0000 | 11706 |
| M1_s1 | nominal_counted | b234 | 0.2417 | 6.6810 | 7.6811 | 34045.0000 | 11706 |
| M2_s0 | nominal_counted | b234 | 0.2382 | 6.6999 | 7.6811 | 34045.0000 | 11706 |
| M2_s1 | nominal_counted | b234 | 0.2365 | 6.7059 | 7.6811 | 34045.0000 | 11706 |
| M3_s0 | nominal_counted | b234 | 0.2395 | 6.6933 | 7.6811 | 34045.0000 | 11706 |
| M3_s1 | nominal_counted | b234 | 0.2416 | 6.6816 | 7.6811 | 34045.0000 | 11706 |
| M4_s0 | nominal_counted | b234 | 0.2390 | 6.6964 | 7.6811 | 34045.0000 | 11706 |
| M4_s1 | nominal_counted | b234 | 0.2367 | 6.7055 | 7.6811 | 34045.0000 | 11706 |
| M0 | nominal_counted | b234+position | 0.2841 | 6.4663 | 7.6811 | 34045.0000 | 11706 |
| M1_s0 | nominal_counted | b234+position | 0.2863 | 6.4545 | 7.6811 | 34045.0000 | 11706 |
| M1_s1 | nominal_counted | b234+position | 0.2877 | 6.4468 | 7.6811 | 34045.0000 | 11706 |
| M2_s0 | nominal_counted | b234+position | 0.2839 | 6.4654 | 7.6811 | 34045.0000 | 11706 |
| M2_s1 | nominal_counted | b234+position | 0.2826 | 6.4704 | 7.6811 | 34045.0000 | 11706 |
| M3_s0 | nominal_counted | b234+position | 0.2863 | 6.4544 | 7.6811 | 34045.0000 | 11706 |
| M3_s1 | nominal_counted | b234+position | 0.2877 | 6.4468 | 7.6811 | 34045.0000 | 11706 |
| M4_s0 | nominal_counted | b234+position | 0.2848 | 6.4618 | 7.6811 | 34045.0000 | 11706 |
| M4_s1 | nominal_counted | b234+position | 0.2846 | 6.4629 | 7.6811 | 34045.0000 | 11706 |
| M0 | nominal_counted | b234_11 | 0.2384 | 6.6938 | 7.6811 | 34045.0000 | 11706 |
| M1_s0 | nominal_counted | b234_11 | 0.2381 | 6.6955 | 7.6811 | 34045.0000 | 11706 |
| M1_s1 | nominal_counted | b234_11 | 0.2416 | 6.6781 | 7.6811 | 34045.0000 | 11706 |
| M2_s0 | nominal_counted | b234_11 | 0.2389 | 6.6920 | 7.6811 | 34045.0000 | 11706 |
| M2_s1 | nominal_counted | b234_11 | 0.2360 | 6.7043 | 7.6811 | 34045.0000 | 11706 |
| M3_s0 | nominal_counted | b234_11 | 0.2381 | 6.6954 | 7.6811 | 34045.0000 | 11706 |
| M3_s1 | nominal_counted | b234_11 | 0.2415 | 6.6785 | 7.6811 | 34045.0000 | 11706 |
| M4_s0 | nominal_counted | b234_11 | 0.2390 | 6.6916 | 7.6811 | 34045.0000 | 11706 |
| M4_s1 | nominal_counted | b234_11 | 0.2366 | 6.7024 | 7.6811 | 34045.0000 | 11706 |
| M0 | nominal_counted | pixels | 0.0486 | 7.4787 | 7.6811 | 34045.0000 | 11706 |
| M1_s0 | nominal_counted | pixels | 0.0486 | 7.4787 | 7.6811 | 34045.0000 | 11706 |
| M1_s1 | nominal_counted | pixels | 0.0486 | 7.4787 | 7.6811 | 34045.0000 | 11706 |
| M2_s0 | nominal_counted | pixels | 0.0486 | 7.4787 | 7.6811 | 34045.0000 | 11706 |
| M2_s1 | nominal_counted | pixels | 0.0486 | 7.4787 | 7.6811 | 34045.0000 | 11706 |
| M3_s0 | nominal_counted | pixels | 0.0486 | 7.4787 | 7.6811 | 34045.0000 | 11706 |
| M3_s1 | nominal_counted | pixels | 0.0486 | 7.4787 | 7.6811 | 34045.0000 | 11706 |
| M4_s0 | nominal_counted | pixels | 0.0486 | 7.4787 | 7.6811 | 34045.0000 | 11706 |
| M4_s1 | nominal_counted | pixels | 0.0486 | 7.4787 | 7.6811 | 34045.0000 | 11706 |
| M0 | nominal_counted | position | 0.1572 | 7.0009 | 7.6811 | 34045.0000 | 11706 |
| M1_s0 | nominal_counted | position | 0.1572 | 7.0009 | 7.6811 | 34045.0000 | 11706 |
| M1_s1 | nominal_counted | position | 0.1572 | 7.0009 | 7.6811 | 34045.0000 | 11706 |
| M2_s0 | nominal_counted | position | 0.1572 | 7.0009 | 7.6811 | 34045.0000 | 11706 |
| M2_s1 | nominal_counted | position | 0.1572 | 7.0009 | 7.6811 | 34045.0000 | 11706 |
| M3_s0 | nominal_counted | position | 0.1572 | 7.0009 | 7.6811 | 34045.0000 | 11706 |
| M3_s1 | nominal_counted | position | 0.1572 | 7.0009 | 7.6811 | 34045.0000 | 11706 |
| M4_s0 | nominal_counted | position | 0.1572 | 7.0009 | 7.6811 | 34045.0000 | 11706 |
| M4_s1 | nominal_counted | position | 0.1572 | 7.0009 | 7.6811 | 34045.0000 | 11706 |
| M0 | nominal_counted | pre | 0.0460 | 7.4858 | 7.6811 | 34045.0000 | 11706 |
| M1_s0 | nominal_counted | pre | 0.0462 | 7.4854 | 7.6811 | 34045.0000 | 11706 |
| M1_s1 | nominal_counted | pre | 0.0462 | 7.4853 | 7.6811 | 34045.0000 | 11706 |
| M2_s0 | nominal_counted | pre | 0.0460 | 7.4858 | 7.6811 | 34045.0000 | 11706 |
| M2_s1 | nominal_counted | pre | 0.0460 | 7.4858 | 7.6811 | 34045.0000 | 11706 |
| M3_s0 | nominal_counted | pre | 0.0462 | 7.4854 | 7.6811 | 34045.0000 | 11706 |
| M3_s1 | nominal_counted | pre | 0.0462 | 7.4853 | 7.6811 | 34045.0000 | 11706 |
| M4_s0 | nominal_counted | pre | 0.0461 | 7.4854 | 7.6811 | 34045.0000 | 11706 |
| M4_s1 | nominal_counted | pre | 0.0466 | 7.4840 | 7.6811 | 34045.0000 | 11706 |

### Row and column R²

| encoder | condition | target | r2 | r2_vs_train_mean | rmse | baseline_rmse |
|---|---|---|---|---|---|---|
| M0 | clean | off_row | 0.2545 | 0.2545 | 4.4452 | 5.1484 |
| M0 | clean | off_col | 0.2640 | 0.2640 | 4.8903 | 5.7002 |
| M0 | nominal_counted | off_row | 0.2262 | 0.2262 | 4.5289 | 5.1484 |
| M0 | nominal_counted | off_col | 0.2480 | 0.2480 | 4.9430 | 5.7002 |
| M1_s0 | clean | off_row | 0.2487 | 0.2487 | 4.4625 | 5.1484 |
| M1_s0 | clean | off_col | 0.2663 | 0.2663 | 4.8826 | 5.7002 |
| M1_s0 | nominal_counted | off_row | 0.2279 | 0.2279 | 4.5239 | 5.1484 |
| M1_s0 | nominal_counted | off_col | 0.2510 | 0.2510 | 4.9331 | 5.7002 |
| M1_s1 | clean | off_row | 0.2470 | 0.2470 | 4.4675 | 5.1484 |
| M1_s1 | clean | off_col | 0.2727 | 0.2727 | 4.8611 | 5.7002 |
| M1_s1 | nominal_counted | off_row | 0.2250 | 0.2250 | 4.5323 | 5.1484 |
| M1_s1 | nominal_counted | off_col | 0.2585 | 0.2585 | 4.9086 | 5.7002 |
| M2_s0 | clean | off_row | 0.2520 | 0.2520 | 4.4527 | 5.1484 |
| M2_s0 | clean | off_col | 0.2634 | 0.2634 | 4.8922 | 5.7002 |
| M2_s0 | nominal_counted | off_row | 0.2283 | 0.2283 | 4.5228 | 5.1484 |
| M2_s0 | nominal_counted | off_col | 0.2480 | 0.2480 | 4.9430 | 5.7002 |
| M2_s1 | clean | off_row | 0.2484 | 0.2484 | 4.4636 | 5.1484 |
| M2_s1 | clean | off_col | 0.2636 | 0.2636 | 4.8916 | 5.7002 |
| M2_s1 | nominal_counted | off_row | 0.2237 | 0.2237 | 4.5362 | 5.1484 |
| M2_s1 | nominal_counted | off_col | 0.2493 | 0.2493 | 4.9389 | 5.7002 |
| M3_s0 | clean | off_row | 0.2488 | 0.2488 | 4.4623 | 5.1484 |
| M3_s0 | clean | off_col | 0.2663 | 0.2663 | 4.8827 | 5.7002 |
| M3_s0 | nominal_counted | off_row | 0.2280 | 0.2280 | 4.5237 | 5.1484 |
| M3_s0 | nominal_counted | off_col | 0.2510 | 0.2510 | 4.9332 | 5.7002 |
| M3_s1 | clean | off_row | 0.2469 | 0.2469 | 4.4680 | 5.1484 |
| M3_s1 | clean | off_col | 0.2725 | 0.2725 | 4.8620 | 5.7002 |
| M3_s1 | nominal_counted | off_row | 0.2249 | 0.2249 | 4.5327 | 5.1484 |
| M3_s1 | nominal_counted | off_col | 0.2583 | 0.2583 | 4.9091 | 5.7002 |
| M4_s0 | clean | off_row | 0.2532 | 0.2532 | 4.4493 | 5.1484 |
| M4_s0 | clean | off_col | 0.2629 | 0.2629 | 4.8940 | 5.7002 |
| M4_s0 | nominal_counted | off_row | 0.2293 | 0.2293 | 4.5198 | 5.1484 |
| M4_s0 | nominal_counted | off_col | 0.2486 | 0.2486 | 4.9410 | 5.7002 |
| M4_s1 | clean | off_row | 0.2470 | 0.2470 | 4.4675 | 5.1484 |
| M4_s1 | clean | off_col | 0.2627 | 0.2627 | 4.8946 | 5.7002 |
| M4_s1 | nominal_counted | off_row | 0.2254 | 0.2254 | 4.5311 | 5.1484 |
| M4_s1 | nominal_counted | off_col | 0.2481 | 0.2481 | 4.9429 | 5.7002 |

### M1 (seed mean) − M0, family bootstrap

| endpoint | condition | feature_set | M0 | M1 | delta | lo | hi | relative | rel_lo | rel_hi |
|---|---|---|---|---|---|---|---|---|---|---|
| offset_r2 | clean | b234 | 0.2593 | 0.2587 | -0.0006 | -0.0073 | 0.0070 | -0.0022 | -0.0253 | 0.0452 |
| offset_rmse_px | clean | b234 | 6.6087 | 6.6084 | -0.0002 | -0.0275 | 0.0315 | -0.0000 | -0.0045 | 0.0044 |

### Physical targets and controls (clean development rows)

Brightness = mean model input of the patch; integrated disk intensity = measured counts inside the probe-sized disk; A7 peak height = A7 z; log I_G = potential-derived strength (a proxy). Controls: detector-position indicators, raw pixels and features + position.

| encoder | subset | target | feature_set | r2 | mae | accuracy |
|---|---|---|---|---|---|---|
| M0 | A | log_IG | b234 | 0.7336 | 0.4810 | nan |
| M0 | A | a7_z | b234 | 0.1452 | 40.0809 | nan |
| M0 | A | log_disk_intensity | b234 | 0.8396 | 0.7165 | nan |
| M0 | A | brightness | b234 | 0.9925 | 0.0097 | nan |
| M0 | A | log_IG | b234_11 | 0.7753 | 0.4370 | nan |
| M0 | A | a7_z | b234_11 | 0.2126 | 38.5247 | nan |
| M0 | A | log_disk_intensity | b234_11 | 0.8425 | 0.7233 | nan |
| M0 | A | brightness | b234_11 | 0.9941 | 0.0086 | nan |
| M0 | A | log_IG | position | 0.0735 | 0.8825 | nan |
| M0 | A | a7_z | position | 0.0950 | 43.4998 | nan |
| M0 | A | log_disk_intensity | position | 0.1029 | 2.0229 | nan |
| M0 | A | brightness | position | 0.1662 | 0.1085 | nan |
| M0 | A | log_IG | pixels | 0.0590 | 0.8772 | nan |
| M0 | A | a7_z | pixels | -0.3391 | 53.3751 | nan |
| M0 | A | log_disk_intensity | pixels | 0.7567 | 0.9655 | nan |
| M0 | A | brightness | pixels | 1.0000 | 0.0000 | nan |
| M0 | A | log_IG | b234+position | 0.7440 | 0.4647 | nan |
| M0 | A | a7_z | b234+position | 0.3224 | 35.5458 | nan |
| M0 | A | log_disk_intensity | b234+position | 0.8508 | 0.7041 | nan |
| M0 | A | brightness | b234+position | 0.9923 | 0.0099 | nan |
| M0 | B | n_centres | b234 | 0.2023 | 0.9610 | nan |
| M0 | B | n_strong | b234 | 0.4653 | 0.2275 | nan |
| M0 | B | disk_coverage | b234 | 0.6575 | 0.0697 | nan |
| M0 | B | disk_overlap | b234 | 0.3907 | 0.0369 | nan |
| M0 | B | disk_multiplicity | b234 | 0.5779 | 0.5302 | nan |
| M0 | B | brightness | b234 | 0.9913 | 0.0072 | nan |
| M0 | B | kinematic_intensity | b234 | 0.9257 | 0.2164 | nan |
| M0 | B | excess_over_kinematic | b234 | 0.6542 | 0.3119 | nan |
| M0 | B | n_centres | b234_11 | 0.3247 | 0.8951 | nan |
| M0 | B | n_strong | b234_11 | 0.4797 | 0.2187 | nan |
| M0 | B | disk_coverage | b234_11 | 0.6955 | 0.0684 | nan |
| M0 | B | disk_overlap | b234_11 | 0.4682 | 0.0395 | nan |
| M0 | B | disk_multiplicity | b234_11 | 0.6831 | 0.4860 | nan |
| M0 | B | brightness | b234_11 | 0.9933 | 0.0063 | nan |
| M0 | B | kinematic_intensity | b234_11 | 0.9507 | 0.1764 | nan |
| M0 | B | excess_over_kinematic | b234_11 | 0.7314 | 0.2796 | nan |
| M0 | B | n_centres | position | 0.0457 | 1.0269 | nan |
| M0 | B | n_strong | position | 0.4549 | 0.1614 | nan |
| M0 | B | disk_coverage | position | 0.4656 | 0.0623 | nan |
| M0 | B | disk_overlap | position | 0.1748 | 0.0261 | nan |
| M0 | B | disk_multiplicity | position | 0.0226 | 0.8670 | nan |
| M0 | B | brightness | position | 0.3687 | 0.0608 | nan |
| M0 | B | kinematic_intensity | position | 0.9309 | 0.2284 | nan |
| M0 | B | excess_over_kinematic | position | 0.3230 | 0.4353 | nan |
| M0 | B | n_centres | pixels | -0.0688 | 1.1173 | nan |
| M0 | B | n_strong | pixels | 0.2059 | 0.2533 | nan |
| M0 | B | disk_coverage | pixels | 0.4783 | 0.0891 | nan |
| M0 | B | disk_overlap | pixels | 0.2320 | 0.0357 | nan |
| M0 | B | disk_multiplicity | pixels | 0.2997 | 0.6842 | nan |
| M0 | B | brightness | pixels | 1.0000 | 0.0000 | nan |
| M0 | B | kinematic_intensity | pixels | 0.4352 | 0.6255 | nan |
| M0 | B | excess_over_kinematic | pixels | 0.1482 | 0.4791 | nan |
| M0 | B | n_centres | b234+position | 0.1905 | 0.9649 | nan |
| M0 | B | n_strong | b234+position | 0.4990 | 0.2064 | nan |
| M0 | B | disk_coverage | b234+position | 0.7159 | 0.0639 | nan |
| M0 | B | disk_overlap | b234+position | 0.4150 | 0.0369 | nan |
| M0 | B | disk_multiplicity | b234+position | 0.5801 | 0.5339 | nan |
| M0 | B | brightness | b234+position | 0.9913 | 0.0072 | nan |
| M0 | B | kinematic_intensity | b234+position | 0.9681 | 0.1451 | nan |
| M0 | B | excess_over_kinematic | b234+position | 0.7303 | 0.2790 | nan |
| M0 | frame | thickness | cls | 0.9525 | 25.3991 | nan |
| M0 | frame | scattered_fraction | cls | 0.6759 | 0.1080 | nan |
| M0 | frame | kinematic_agreement | cls | 0.3332 | 0.1291 | nan |
| M0 | frame | angle | cls | nan | nan | 1.0000 |
| M0 | frame | thickness | mean11 | 0.9565 | 24.1850 | nan |
| M0 | frame | scattered_fraction | mean11 | 0.6566 | 0.1139 | nan |
| M0 | frame | kinematic_agreement | mean11 | 0.3027 | 0.1286 | nan |
| M0 | frame | angle | mean11 | nan | nan | 0.9962 |
| M0 | frame | thickness | mean234 | 0.9766 | 17.5875 | nan |
| M0 | frame | scattered_fraction | mean234 | 0.5294 | 0.1344 | nan |
| M0 | frame | kinematic_agreement | mean234 | 0.3096 | 0.1305 | nan |
| M0 | frame | angle | mean234 | nan | nan | 1.0000 |
| M0 | frame | thickness | pixels16 | 0.2877 | 101.7106 | nan |
| M0 | frame | scattered_fraction | pixels16 | 0.1561 | 0.1906 | nan |
| M0 | frame | kinematic_agreement | pixels16 | -0.0198 | 0.1744 | nan |
| M0 | frame | angle | pixels16 | nan | nan | 0.7314 |
| M1_s0 | A | log_IG | b234 | 0.7254 | 0.4924 | nan |
| M1_s0 | A | a7_z | b234 | 0.1568 | 39.8812 | nan |
| M1_s0 | A | log_disk_intensity | b234 | 0.8372 | 0.7178 | nan |
| M1_s0 | A | brightness | b234 | 0.9926 | 0.0096 | nan |
| M1_s0 | A | log_IG | b234_11 | 0.7409 | 0.4671 | nan |
| M1_s0 | A | a7_z | b234_11 | 0.2290 | 38.0559 | nan |
| M1_s0 | A | log_disk_intensity | b234_11 | 0.8301 | 0.7471 | nan |
| M1_s0 | A | brightness | b234_11 | 0.9937 | 0.0090 | nan |
| M1_s0 | A | log_IG | position | 0.0735 | 0.8825 | nan |
| M1_s0 | A | a7_z | position | 0.0950 | 43.4998 | nan |
| M1_s0 | A | log_disk_intensity | position | 0.1029 | 2.0229 | nan |
| M1_s0 | A | brightness | position | 0.1662 | 0.1085 | nan |
| M1_s0 | A | log_IG | pixels | 0.0590 | 0.8772 | nan |
| M1_s0 | A | a7_z | pixels | -0.3391 | 53.3751 | nan |
| M1_s0 | A | log_disk_intensity | pixels | 0.7567 | 0.9655 | nan |
| M1_s0 | A | brightness | pixels | 1.0000 | 0.0000 | nan |
| M1_s0 | A | log_IG | b234+position | 0.7432 | 0.4675 | nan |
| M1_s0 | A | a7_z | b234+position | 0.3263 | 35.4982 | nan |
| M1_s0 | A | log_disk_intensity | b234+position | 0.8475 | 0.7070 | nan |
| M1_s0 | A | brightness | b234+position | 0.9924 | 0.0098 | nan |
| M1_s0 | B | n_centres | b234 | 0.1994 | 0.9634 | nan |
| M1_s0 | B | n_strong | b234 | 0.4647 | 0.2289 | nan |
| M1_s0 | B | disk_coverage | b234 | 0.6625 | 0.0683 | nan |
| M1_s0 | B | disk_overlap | b234 | 0.4005 | 0.0362 | nan |
| M1_s0 | B | disk_multiplicity | b234 | 0.5661 | 0.5405 | nan |
| M1_s0 | B | brightness | b234 | 0.9918 | 0.0070 | nan |
| M1_s0 | B | kinematic_intensity | b234 | 0.9174 | 0.2292 | nan |
| M1_s0 | B | excess_over_kinematic | b234 | 0.6485 | 0.3161 | nan |
| M1_s0 | B | n_centres | b234_11 | 0.3109 | 0.9017 | nan |
| M1_s0 | B | n_strong | b234_11 | 0.4787 | 0.2204 | nan |
| M1_s0 | B | disk_coverage | b234_11 | 0.6896 | 0.0693 | nan |
| M1_s0 | B | disk_overlap | b234_11 | 0.4237 | 0.0360 | nan |
| M1_s0 | B | disk_multiplicity | b234_11 | 0.6633 | 0.5001 | nan |
| M1_s0 | B | brightness | b234_11 | 0.9928 | 0.0066 | nan |
| M1_s0 | B | kinematic_intensity | b234_11 | 0.9441 | 0.1913 | nan |
| M1_s0 | B | excess_over_kinematic | b234_11 | 0.7244 | 0.2819 | nan |
| M1_s0 | B | n_centres | position | 0.0457 | 1.0269 | nan |
| M1_s0 | B | n_strong | position | 0.4549 | 0.1614 | nan |
| M1_s0 | B | disk_coverage | position | 0.4656 | 0.0623 | nan |
| M1_s0 | B | disk_overlap | position | 0.1748 | 0.0261 | nan |
| M1_s0 | B | disk_multiplicity | position | 0.0226 | 0.8670 | nan |
| M1_s0 | B | brightness | position | 0.3687 | 0.0608 | nan |
| M1_s0 | B | kinematic_intensity | position | 0.9309 | 0.2284 | nan |
| M1_s0 | B | excess_over_kinematic | position | 0.3230 | 0.4353 | nan |
| M1_s0 | B | n_centres | pixels | -0.0688 | 1.1173 | nan |
| M1_s0 | B | n_strong | pixels | 0.2059 | 0.2533 | nan |
| M1_s0 | B | disk_coverage | pixels | 0.4783 | 0.0891 | nan |
| M1_s0 | B | disk_overlap | pixels | 0.2320 | 0.0357 | nan |
| M1_s0 | B | disk_multiplicity | pixels | 0.2997 | 0.6842 | nan |
| M1_s0 | B | brightness | pixels | 1.0000 | 0.0000 | nan |
| M1_s0 | B | kinematic_intensity | pixels | 0.4352 | 0.6255 | nan |
| M1_s0 | B | excess_over_kinematic | pixels | 0.1482 | 0.4791 | nan |
| M1_s0 | B | n_centres | b234+position | 0.1887 | 0.9679 | nan |
| M1_s0 | B | n_strong | b234+position | 0.5000 | 0.2069 | nan |
| M1_s0 | B | disk_coverage | b234+position | 0.7181 | 0.0622 | nan |
| M1_s0 | B | disk_overlap | b234+position | 0.4223 | 0.0363 | nan |
| M1_s0 | B | disk_multiplicity | b234+position | 0.5711 | 0.5424 | nan |
| M1_s0 | B | brightness | b234+position | 0.9918 | 0.0070 | nan |
| M1_s0 | B | kinematic_intensity | b234+position | 0.9669 | 0.1470 | nan |
| M1_s0 | B | excess_over_kinematic | b234+position | 0.7295 | 0.2808 | nan |
| M1_s0 | frame | thickness | cls | 0.9103 | 34.3000 | nan |
| M1_s0 | frame | scattered_fraction | cls | 0.6214 | 0.1176 | nan |
| M1_s0 | frame | kinematic_agreement | cls | 0.2768 | 0.1355 | nan |
| M1_s0 | frame | angle | cls | nan | nan | 0.9943 |
| M1_s0 | frame | thickness | mean11 | 0.9519 | 25.2589 | nan |
| M1_s0 | frame | scattered_fraction | mean11 | 0.6053 | 0.1221 | nan |
| M1_s0 | frame | kinematic_agreement | mean11 | 0.2058 | 0.1392 | nan |
| M1_s0 | frame | angle | mean11 | nan | nan | 0.9981 |
| M1_s0 | frame | thickness | mean234 | 0.9746 | 18.5106 | nan |
| M1_s0 | frame | scattered_fraction | mean234 | 0.5605 | 0.1324 | nan |
| M1_s0 | frame | kinematic_agreement | mean234 | 0.3051 | 0.1293 | nan |
| M1_s0 | frame | angle | mean234 | nan | nan | 1.0000 |
| M1_s0 | frame | thickness | pixels16 | 0.2877 | 101.7106 | nan |
| M1_s0 | frame | scattered_fraction | pixels16 | 0.1561 | 0.1906 | nan |
| M1_s0 | frame | kinematic_agreement | pixels16 | -0.0198 | 0.1744 | nan |
| M1_s0 | frame | angle | pixels16 | nan | nan | 0.7314 |
| M1_s1 | A | log_IG | b234 | 0.7219 | 0.4964 | nan |
| M1_s1 | A | a7_z | b234 | 0.1327 | 40.4575 | nan |
| M1_s1 | A | log_disk_intensity | b234 | 0.8368 | 0.7236 | nan |
| M1_s1 | A | brightness | b234 | 0.9921 | 0.0101 | nan |
| M1_s1 | A | log_IG | b234_11 | 0.7391 | 0.4667 | nan |
| M1_s1 | A | a7_z | b234_11 | 0.2108 | 38.5239 | nan |
| M1_s1 | A | log_disk_intensity | b234_11 | 0.8325 | 0.7459 | nan |
| M1_s1 | A | brightness | b234_11 | 0.9926 | 0.0098 | nan |
| M1_s1 | A | log_IG | position | 0.0735 | 0.8825 | nan |
| M1_s1 | A | a7_z | position | 0.0950 | 43.4998 | nan |
| M1_s1 | A | log_disk_intensity | position | 0.1029 | 2.0229 | nan |
| M1_s1 | A | brightness | position | 0.1662 | 0.1085 | nan |
| M1_s1 | A | log_IG | pixels | 0.0590 | 0.8772 | nan |
| M1_s1 | A | a7_z | pixels | -0.3391 | 53.3751 | nan |
| M1_s1 | A | log_disk_intensity | pixels | 0.7567 | 0.9655 | nan |
| M1_s1 | A | brightness | pixels | 1.0000 | 0.0000 | nan |
| M1_s1 | A | log_IG | b234+position | 0.7423 | 0.4695 | nan |
| M1_s1 | A | a7_z | b234+position | 0.3139 | 35.7618 | nan |
| M1_s1 | A | log_disk_intensity | b234+position | 0.8471 | 0.7111 | nan |
| M1_s1 | A | brightness | b234+position | 0.9917 | 0.0103 | nan |
| M1_s1 | B | n_centres | b234 | 0.1951 | 0.9655 | nan |
| M1_s1 | B | n_strong | b234 | 0.4657 | 0.2279 | nan |
| M1_s1 | B | disk_coverage | b234 | 0.6614 | 0.0686 | nan |
| M1_s1 | B | disk_overlap | b234 | 0.3972 | 0.0366 | nan |
| M1_s1 | B | disk_multiplicity | b234 | 0.5674 | 0.5392 | nan |
| M1_s1 | B | brightness | b234 | 0.9912 | 0.0072 | nan |
| M1_s1 | B | kinematic_intensity | b234 | 0.9187 | 0.2272 | nan |
| M1_s1 | B | excess_over_kinematic | b234 | 0.6485 | 0.3166 | nan |
| M1_s1 | B | n_centres | b234_11 | 0.3110 | 0.9038 | nan |
| M1_s1 | B | n_strong | b234_11 | 0.4756 | 0.2209 | nan |
| M1_s1 | B | disk_coverage | b234_11 | 0.6869 | 0.0693 | nan |
| M1_s1 | B | disk_overlap | b234_11 | 0.4455 | 0.0407 | nan |
| M1_s1 | B | disk_multiplicity | b234_11 | 0.6732 | 0.4947 | nan |
| M1_s1 | B | brightness | b234_11 | 0.9918 | 0.0070 | nan |
| M1_s1 | B | kinematic_intensity | b234_11 | 0.9437 | 0.1924 | nan |
| M1_s1 | B | excess_over_kinematic | b234_11 | 0.7243 | 0.2737 | nan |
| M1_s1 | B | n_centres | position | 0.0457 | 1.0269 | nan |
| M1_s1 | B | n_strong | position | 0.4549 | 0.1614 | nan |
| M1_s1 | B | disk_coverage | position | 0.4656 | 0.0623 | nan |
| M1_s1 | B | disk_overlap | position | 0.1748 | 0.0261 | nan |
| M1_s1 | B | disk_multiplicity | position | 0.0226 | 0.8670 | nan |
| M1_s1 | B | brightness | position | 0.3687 | 0.0608 | nan |
| M1_s1 | B | kinematic_intensity | position | 0.9309 | 0.2284 | nan |
| M1_s1 | B | excess_over_kinematic | position | 0.3230 | 0.4353 | nan |
| M1_s1 | B | n_centres | pixels | -0.0688 | 1.1173 | nan |
| M1_s1 | B | n_strong | pixels | 0.2059 | 0.2533 | nan |
| M1_s1 | B | disk_coverage | pixels | 0.4783 | 0.0891 | nan |
| M1_s1 | B | disk_overlap | pixels | 0.2320 | 0.0357 | nan |
| M1_s1 | B | disk_multiplicity | pixels | 0.2997 | 0.6842 | nan |
| M1_s1 | B | brightness | pixels | 1.0000 | 0.0000 | nan |
| M1_s1 | B | kinematic_intensity | pixels | 0.4352 | 0.6255 | nan |
| M1_s1 | B | excess_over_kinematic | pixels | 0.1482 | 0.4791 | nan |
| M1_s1 | B | n_centres | b234+position | 0.1844 | 0.9693 | nan |
| M1_s1 | B | n_strong | b234+position | 0.5020 | 0.2058 | nan |
| M1_s1 | B | disk_coverage | b234+position | 0.7174 | 0.0626 | nan |
| M1_s1 | B | disk_overlap | b234+position | 0.4203 | 0.0365 | nan |
| M1_s1 | B | disk_multiplicity | b234+position | 0.5709 | 0.5423 | nan |
| M1_s1 | B | brightness | b234+position | 0.9912 | 0.0072 | nan |
| M1_s1 | B | kinematic_intensity | b234+position | 0.9670 | 0.1477 | nan |
| M1_s1 | B | excess_over_kinematic | b234+position | 0.7298 | 0.2813 | nan |
| M1_s1 | frame | thickness | cls | 0.9144 | 33.7675 | nan |
| M1_s1 | frame | scattered_fraction | cls | 0.6139 | 0.1180 | nan |
| M1_s1 | frame | kinematic_agreement | cls | 0.3366 | 0.1300 | nan |
| M1_s1 | frame | angle | cls | nan | nan | 0.9924 |
| M1_s1 | frame | thickness | mean11 | 0.9502 | 25.8117 | nan |
| M1_s1 | frame | scattered_fraction | mean11 | 0.5954 | 0.1254 | nan |
| M1_s1 | frame | kinematic_agreement | mean11 | 0.2352 | 0.1371 | nan |
| M1_s1 | frame | angle | mean11 | nan | nan | 0.9924 |
| M1_s1 | frame | thickness | mean234 | 0.9724 | 19.2092 | nan |
| M1_s1 | frame | scattered_fraction | mean234 | 0.5365 | 0.1382 | nan |
| M1_s1 | frame | kinematic_agreement | mean234 | 0.2930 | 0.1307 | nan |
| M1_s1 | frame | angle | mean234 | nan | nan | 1.0000 |
| M1_s1 | frame | thickness | pixels16 | 0.2877 | 101.7106 | nan |
| M1_s1 | frame | scattered_fraction | pixels16 | 0.1561 | 0.1906 | nan |
| M1_s1 | frame | kinematic_agreement | pixels16 | -0.0198 | 0.1744 | nan |
| M1_s1 | frame | angle | pixels16 | nan | nan | 0.7314 |
| M2_s0 | A | log_IG | b234 | 0.7343 | 0.4796 | nan |
| M2_s0 | A | a7_z | b234 | 0.1726 | 39.4764 | nan |
| M2_s0 | A | log_disk_intensity | b234 | 0.8400 | 0.7142 | nan |
| M2_s0 | A | brightness | b234 | 0.9928 | 0.0095 | nan |
| M2_s0 | A | log_IG | b234_11 | 0.7477 | 0.4579 | nan |
| M2_s0 | A | a7_z | b234_11 | 0.2261 | 38.1905 | nan |
| M2_s0 | A | log_disk_intensity | b234_11 | 0.8380 | 0.7321 | nan |
| M2_s0 | A | brightness | b234_11 | 0.9941 | 0.0087 | nan |
| M2_s0 | A | log_IG | position | 0.0735 | 0.8825 | nan |
| M2_s0 | A | a7_z | position | 0.0950 | 43.4998 | nan |
| M2_s0 | A | log_disk_intensity | position | 0.1029 | 2.0229 | nan |
| M2_s0 | A | brightness | position | 0.1662 | 0.1085 | nan |
| M2_s0 | A | log_IG | pixels | 0.0590 | 0.8772 | nan |
| M2_s0 | A | a7_z | pixels | -0.3391 | 53.3751 | nan |
| M2_s0 | A | log_disk_intensity | pixels | 0.7567 | 0.9655 | nan |
| M2_s0 | A | brightness | pixels | 1.0000 | 0.0000 | nan |
| M2_s0 | A | log_IG | b234+position | 0.7456 | 0.4623 | nan |
| M2_s0 | A | a7_z | b234+position | 0.3351 | 35.1657 | nan |
| M2_s0 | A | log_disk_intensity | b234+position | 0.8499 | 0.7016 | nan |
| M2_s0 | A | brightness | b234+position | 0.9925 | 0.0096 | nan |
| M2_s0 | B | n_centres | b234 | 0.2018 | 0.9626 | nan |
| M2_s0 | B | n_strong | b234 | 0.4653 | 0.2277 | nan |
| M2_s0 | B | disk_coverage | b234 | 0.6588 | 0.0688 | nan |
| M2_s0 | B | disk_overlap | b234 | 0.3876 | 0.0367 | nan |
| M2_s0 | B | disk_multiplicity | b234 | 0.5874 | 0.5274 | nan |
| M2_s0 | B | brightness | b234 | 0.9919 | 0.0068 | nan |
| M2_s0 | B | kinematic_intensity | b234 | 0.9250 | 0.2174 | nan |
| M2_s0 | B | excess_over_kinematic | b234 | 0.6552 | 0.3125 | nan |
| M2_s0 | B | n_centres | b234_11 | 0.3035 | 0.9091 | nan |
| M2_s0 | B | n_strong | b234_11 | 0.4781 | 0.2203 | nan |
| M2_s0 | B | disk_coverage | b234_11 | 0.6879 | 0.0694 | nan |
| M2_s0 | B | disk_overlap | b234_11 | 0.4114 | 0.0363 | nan |
| M2_s0 | B | disk_multiplicity | b234_11 | 0.6622 | 0.5036 | nan |
| M2_s0 | B | brightness | b234_11 | 0.9932 | 0.0063 | nan |
| M2_s0 | B | kinematic_intensity | b234_11 | 0.9477 | 0.1843 | nan |
| M2_s0 | B | excess_over_kinematic | b234_11 | 0.7318 | 0.2777 | nan |
| M2_s0 | B | n_centres | position | 0.0457 | 1.0269 | nan |
| M2_s0 | B | n_strong | position | 0.4549 | 0.1614 | nan |
| M2_s0 | B | disk_coverage | position | 0.4656 | 0.0623 | nan |
| M2_s0 | B | disk_overlap | position | 0.1748 | 0.0261 | nan |
| M2_s0 | B | disk_multiplicity | position | 0.0226 | 0.8670 | nan |
| M2_s0 | B | brightness | position | 0.3687 | 0.0608 | nan |
| M2_s0 | B | kinematic_intensity | position | 0.9309 | 0.2284 | nan |
| M2_s0 | B | excess_over_kinematic | position | 0.3230 | 0.4353 | nan |
| M2_s0 | B | n_centres | pixels | -0.0688 | 1.1173 | nan |
| M2_s0 | B | n_strong | pixels | 0.2059 | 0.2533 | nan |
| M2_s0 | B | disk_coverage | pixels | 0.4783 | 0.0891 | nan |
| M2_s0 | B | disk_overlap | pixels | 0.2320 | 0.0357 | nan |
| M2_s0 | B | disk_multiplicity | pixels | 0.2997 | 0.6842 | nan |
| M2_s0 | B | brightness | pixels | 1.0000 | 0.0000 | nan |
| M2_s0 | B | kinematic_intensity | pixels | 0.4352 | 0.6255 | nan |
| M2_s0 | B | excess_over_kinematic | pixels | 0.1482 | 0.4791 | nan |
| M2_s0 | B | n_centres | b234+position | 0.1897 | 0.9672 | nan |
| M2_s0 | B | n_strong | b234+position | 0.5029 | 0.2058 | nan |
| M2_s0 | B | disk_coverage | b234+position | 0.7153 | 0.0626 | nan |
| M2_s0 | B | disk_overlap | b234+position | 0.4132 | 0.0365 | nan |
| M2_s0 | B | disk_multiplicity | b234+position | 0.5896 | 0.5313 | nan |
| M2_s0 | B | brightness | b234+position | 0.9919 | 0.0068 | nan |
| M2_s0 | B | kinematic_intensity | b234+position | 0.9678 | 0.1451 | nan |
| M2_s0 | B | excess_over_kinematic | b234+position | 0.7272 | 0.2824 | nan |
| M2_s0 | frame | thickness | cls | 0.9177 | 32.8632 | nan |
| M2_s0 | frame | scattered_fraction | cls | 0.6233 | 0.1178 | nan |
| M2_s0 | frame | kinematic_agreement | cls | 0.3474 | 0.1271 | nan |
| M2_s0 | frame | angle | cls | nan | nan | 0.9924 |
| M2_s0 | frame | thickness | mean11 | 0.9539 | 24.8860 | nan |
| M2_s0 | frame | scattered_fraction | mean11 | 0.6061 | 0.1264 | nan |
| M2_s0 | frame | kinematic_agreement | mean11 | 0.2714 | 0.1329 | nan |
| M2_s0 | frame | angle | mean11 | nan | nan | 0.9962 |
| M2_s0 | frame | thickness | mean234 | 0.9757 | 17.7041 | nan |
| M2_s0 | frame | scattered_fraction | mean234 | 0.5404 | 0.1388 | nan |
| M2_s0 | frame | kinematic_agreement | mean234 | 0.3184 | 0.1270 | nan |
| M2_s0 | frame | angle | mean234 | nan | nan | 1.0000 |
| M2_s0 | frame | thickness | pixels16 | 0.2877 | 101.7106 | nan |
| M2_s0 | frame | scattered_fraction | pixels16 | 0.1561 | 0.1906 | nan |
| M2_s0 | frame | kinematic_agreement | pixels16 | -0.0198 | 0.1744 | nan |
| M2_s0 | frame | angle | pixels16 | nan | nan | 0.7314 |
| M2_s1 | A | log_IG | b234 | 0.7314 | 0.4830 | nan |
| M2_s1 | A | a7_z | b234 | 0.1593 | 39.8643 | nan |
| M2_s1 | A | log_disk_intensity | b234 | 0.8383 | 0.7179 | nan |
| M2_s1 | A | brightness | b234 | 0.9925 | 0.0097 | nan |
| M2_s1 | A | log_IG | b234_11 | 0.7456 | 0.4597 | nan |
| M2_s1 | A | a7_z | b234_11 | 0.2132 | 38.4451 | nan |
| M2_s1 | A | log_disk_intensity | b234_11 | 0.8381 | 0.7319 | nan |
| M2_s1 | A | brightness | b234_11 | 0.9936 | 0.0090 | nan |
| M2_s1 | A | log_IG | position | 0.0735 | 0.8825 | nan |
| M2_s1 | A | a7_z | position | 0.0950 | 43.4998 | nan |
| M2_s1 | A | log_disk_intensity | position | 0.1029 | 2.0229 | nan |
| M2_s1 | A | brightness | position | 0.1662 | 0.1085 | nan |
| M2_s1 | A | log_IG | pixels | 0.0590 | 0.8772 | nan |
| M2_s1 | A | a7_z | pixels | -0.3391 | 53.3751 | nan |
| M2_s1 | A | log_disk_intensity | pixels | 0.7567 | 0.9655 | nan |
| M2_s1 | A | brightness | pixels | 1.0000 | 0.0000 | nan |
| M2_s1 | A | log_IG | b234+position | 0.7431 | 0.4651 | nan |
| M2_s1 | A | a7_z | b234+position | 0.3301 | 35.3222 | nan |
| M2_s1 | A | log_disk_intensity | b234+position | 0.8485 | 0.7058 | nan |
| M2_s1 | A | brightness | b234+position | 0.9923 | 0.0099 | nan |
| M2_s1 | B | n_centres | b234 | 0.2027 | 0.9630 | nan |
| M2_s1 | B | n_strong | b234 | 0.4668 | 0.2270 | nan |
| M2_s1 | B | disk_coverage | b234 | 0.6577 | 0.0686 | nan |
| M2_s1 | B | disk_overlap | b234 | 0.3884 | 0.0367 | nan |
| M2_s1 | B | disk_multiplicity | b234 | 0.5877 | 0.5232 | nan |
| M2_s1 | B | brightness | b234 | 0.9914 | 0.0070 | nan |
| M2_s1 | B | kinematic_intensity | b234 | 0.9254 | 0.2167 | nan |
| M2_s1 | B | excess_over_kinematic | b234 | 0.6529 | 0.3126 | nan |
| M2_s1 | B | n_centres | b234_11 | 0.3050 | 0.9092 | nan |
| M2_s1 | B | n_strong | b234_11 | 0.4769 | 0.2203 | nan |
| M2_s1 | B | disk_coverage | b234_11 | 0.6824 | 0.0700 | nan |
| M2_s1 | B | disk_overlap | b234_11 | 0.4379 | 0.0411 | nan |
| M2_s1 | B | disk_multiplicity | b234_11 | 0.6661 | 0.5002 | nan |
| M2_s1 | B | brightness | b234_11 | 0.9926 | 0.0066 | nan |
| M2_s1 | B | kinematic_intensity | b234_11 | 0.9466 | 0.1863 | nan |
| M2_s1 | B | excess_over_kinematic | b234_11 | 0.7333 | 0.2764 | nan |
| M2_s1 | B | n_centres | position | 0.0457 | 1.0269 | nan |
| M2_s1 | B | n_strong | position | 0.4549 | 0.1614 | nan |
| M2_s1 | B | disk_coverage | position | 0.4656 | 0.0623 | nan |
| M2_s1 | B | disk_overlap | position | 0.1748 | 0.0261 | nan |
| M2_s1 | B | disk_multiplicity | position | 0.0226 | 0.8670 | nan |
| M2_s1 | B | brightness | position | 0.3687 | 0.0608 | nan |
| M2_s1 | B | kinematic_intensity | position | 0.9309 | 0.2284 | nan |
| M2_s1 | B | excess_over_kinematic | position | 0.3230 | 0.4353 | nan |
| M2_s1 | B | n_centres | pixels | -0.0688 | 1.1173 | nan |
| M2_s1 | B | n_strong | pixels | 0.2059 | 0.2533 | nan |
| M2_s1 | B | disk_coverage | pixels | 0.4783 | 0.0891 | nan |
| M2_s1 | B | disk_overlap | pixels | 0.2320 | 0.0357 | nan |
| M2_s1 | B | disk_multiplicity | pixels | 0.2997 | 0.6842 | nan |
| M2_s1 | B | brightness | pixels | 1.0000 | 0.0000 | nan |
| M2_s1 | B | kinematic_intensity | pixels | 0.4352 | 0.6255 | nan |
| M2_s1 | B | excess_over_kinematic | pixels | 0.1482 | 0.4791 | nan |
| M2_s1 | B | n_centres | b234+position | 0.1903 | 0.9678 | nan |
| M2_s1 | B | n_strong | b234+position | 0.5033 | 0.2054 | nan |
| M2_s1 | B | disk_coverage | b234+position | 0.7152 | 0.0625 | nan |
| M2_s1 | B | disk_overlap | b234+position | 0.4152 | 0.0366 | nan |
| M2_s1 | B | disk_multiplicity | b234+position | 0.5895 | 0.5272 | nan |
| M2_s1 | B | brightness | b234+position | 0.9915 | 0.0070 | nan |
| M2_s1 | B | kinematic_intensity | b234+position | 0.9676 | 0.1462 | nan |
| M2_s1 | B | excess_over_kinematic | b234+position | 0.7261 | 0.2825 | nan |
| M2_s1 | frame | thickness | cls | 0.9130 | 34.4621 | nan |
| M2_s1 | frame | scattered_fraction | cls | 0.6176 | 0.1184 | nan |
| M2_s1 | frame | kinematic_agreement | cls | 0.3700 | 0.1266 | nan |
| M2_s1 | frame | angle | cls | nan | nan | 0.9943 |
| M2_s1 | frame | thickness | mean11 | 0.9532 | 25.1073 | nan |
| M2_s1 | frame | scattered_fraction | mean11 | 0.6147 | 0.1238 | nan |
| M2_s1 | frame | kinematic_agreement | mean11 | 0.2719 | 0.1333 | nan |
| M2_s1 | frame | angle | mean11 | nan | nan | 0.9924 |
| M2_s1 | frame | thickness | mean234 | 0.9763 | 17.3677 | nan |
| M2_s1 | frame | scattered_fraction | mean234 | 0.5308 | 0.1413 | nan |
| M2_s1 | frame | kinematic_agreement | mean234 | 0.3138 | 0.1282 | nan |
| M2_s1 | frame | angle | mean234 | nan | nan | 1.0000 |
| M2_s1 | frame | thickness | pixels16 | 0.2877 | 101.7106 | nan |
| M2_s1 | frame | scattered_fraction | pixels16 | 0.1561 | 0.1906 | nan |
| M2_s1 | frame | kinematic_agreement | pixels16 | -0.0198 | 0.1744 | nan |
| M2_s1 | frame | angle | pixels16 | nan | nan | 0.7314 |
| M3_s0 | A | log_IG | b234 | 0.7254 | 0.4924 | nan |
| M3_s0 | A | a7_z | b234 | 0.1568 | 39.8796 | nan |
| M3_s0 | A | log_disk_intensity | b234 | 0.8372 | 0.7176 | nan |
| M3_s0 | A | brightness | b234 | 0.9926 | 0.0096 | nan |
| M3_s0 | A | log_IG | b234_11 | 0.7409 | 0.4671 | nan |
| M3_s0 | A | a7_z | b234_11 | 0.2294 | 38.0437 | nan |
| M3_s0 | A | log_disk_intensity | b234_11 | 0.8302 | 0.7468 | nan |
| M3_s0 | A | brightness | b234_11 | 0.9937 | 0.0090 | nan |
| M3_s0 | A | log_IG | position | 0.0735 | 0.8825 | nan |
| M3_s0 | A | a7_z | position | 0.0950 | 43.4998 | nan |
| M3_s0 | A | log_disk_intensity | position | 0.1029 | 2.0229 | nan |
| M3_s0 | A | brightness | position | 0.1662 | 0.1085 | nan |
| M3_s0 | A | log_IG | pixels | 0.0590 | 0.8772 | nan |
| M3_s0 | A | a7_z | pixels | -0.3391 | 53.3751 | nan |
| M3_s0 | A | log_disk_intensity | pixels | 0.7567 | 0.9655 | nan |
| M3_s0 | A | brightness | pixels | 1.0000 | 0.0000 | nan |
| M3_s0 | A | log_IG | b234+position | 0.7432 | 0.4675 | nan |
| M3_s0 | A | a7_z | b234+position | 0.3262 | 35.4980 | nan |
| M3_s0 | A | log_disk_intensity | b234+position | 0.8475 | 0.7068 | nan |
| M3_s0 | A | brightness | b234+position | 0.9924 | 0.0098 | nan |
| M3_s0 | B | n_centres | b234 | 0.1995 | 0.9634 | nan |
| M3_s0 | B | n_strong | b234 | 0.4647 | 0.2289 | nan |
| M3_s0 | B | disk_coverage | b234 | 0.6625 | 0.0683 | nan |
| M3_s0 | B | disk_overlap | b234 | 0.4006 | 0.0362 | nan |
| M3_s0 | B | disk_multiplicity | b234 | 0.5663 | 0.5405 | nan |
| M3_s0 | B | brightness | b234 | 0.9919 | 0.0069 | nan |
| M3_s0 | B | kinematic_intensity | b234 | 0.9173 | 0.2293 | nan |
| M3_s0 | B | excess_over_kinematic | b234 | 0.6486 | 0.3161 | nan |
| M3_s0 | B | n_centres | b234_11 | 0.3108 | 0.9018 | nan |
| M3_s0 | B | n_strong | b234_11 | 0.4786 | 0.2204 | nan |
| M3_s0 | B | disk_coverage | b234_11 | 0.6896 | 0.0693 | nan |
| M3_s0 | B | disk_overlap | b234_11 | 0.4235 | 0.0360 | nan |
| M3_s0 | B | disk_multiplicity | b234_11 | 0.6631 | 0.5001 | nan |
| M3_s0 | B | brightness | b234_11 | 0.9928 | 0.0066 | nan |
| M3_s0 | B | kinematic_intensity | b234_11 | 0.9441 | 0.1914 | nan |
| M3_s0 | B | excess_over_kinematic | b234_11 | 0.7246 | 0.2818 | nan |
| M3_s0 | B | n_centres | position | 0.0457 | 1.0269 | nan |
| M3_s0 | B | n_strong | position | 0.4549 | 0.1614 | nan |
| M3_s0 | B | disk_coverage | position | 0.4656 | 0.0623 | nan |
| M3_s0 | B | disk_overlap | position | 0.1748 | 0.0261 | nan |
| M3_s0 | B | disk_multiplicity | position | 0.0226 | 0.8670 | nan |
| M3_s0 | B | brightness | position | 0.3687 | 0.0608 | nan |
| M3_s0 | B | kinematic_intensity | position | 0.9309 | 0.2284 | nan |
| M3_s0 | B | excess_over_kinematic | position | 0.3230 | 0.4353 | nan |
| M3_s0 | B | n_centres | pixels | -0.0688 | 1.1173 | nan |
| M3_s0 | B | n_strong | pixels | 0.2059 | 0.2533 | nan |
| M3_s0 | B | disk_coverage | pixels | 0.4783 | 0.0891 | nan |
| M3_s0 | B | disk_overlap | pixels | 0.2320 | 0.0357 | nan |
| M3_s0 | B | disk_multiplicity | pixels | 0.2997 | 0.6842 | nan |
| M3_s0 | B | brightness | pixels | 1.0000 | 0.0000 | nan |
| M3_s0 | B | kinematic_intensity | pixels | 0.4352 | 0.6255 | nan |
| M3_s0 | B | excess_over_kinematic | pixels | 0.1482 | 0.4791 | nan |
| M3_s0 | B | n_centres | b234+position | 0.1888 | 0.9678 | nan |
| M3_s0 | B | n_strong | b234+position | 0.5000 | 0.2069 | nan |
| M3_s0 | B | disk_coverage | b234+position | 0.7182 | 0.0622 | nan |
| M3_s0 | B | disk_overlap | b234+position | 0.4224 | 0.0363 | nan |
| M3_s0 | B | disk_multiplicity | b234+position | 0.5713 | 0.5423 | nan |
| M3_s0 | B | brightness | b234+position | 0.9918 | 0.0070 | nan |
| M3_s0 | B | kinematic_intensity | b234+position | 0.9669 | 0.1471 | nan |
| M3_s0 | B | excess_over_kinematic | b234+position | 0.7296 | 0.2807 | nan |
| M3_s0 | frame | thickness | cls | 0.9104 | 34.2706 | nan |
| M3_s0 | frame | scattered_fraction | cls | 0.6216 | 0.1175 | nan |
| M3_s0 | frame | kinematic_agreement | cls | 0.2765 | 0.1356 | nan |
| M3_s0 | frame | angle | cls | nan | nan | 0.9943 |
| M3_s0 | frame | thickness | mean11 | 0.9519 | 25.2506 | nan |
| M3_s0 | frame | scattered_fraction | mean11 | 0.6054 | 0.1221 | nan |
| M3_s0 | frame | kinematic_agreement | mean11 | 0.2051 | 0.1393 | nan |
| M3_s0 | frame | angle | mean11 | nan | nan | 0.9981 |
| M3_s0 | frame | thickness | mean234 | 0.9746 | 18.5206 | nan |
| M3_s0 | frame | scattered_fraction | mean234 | 0.5613 | 0.1322 | nan |
| M3_s0 | frame | kinematic_agreement | mean234 | 0.3042 | 0.1293 | nan |
| M3_s0 | frame | angle | mean234 | nan | nan | 1.0000 |
| M3_s0 | frame | thickness | pixels16 | 0.2877 | 101.7106 | nan |
| M3_s0 | frame | scattered_fraction | pixels16 | 0.1561 | 0.1906 | nan |
| M3_s0 | frame | kinematic_agreement | pixels16 | -0.0198 | 0.1744 | nan |
| M3_s0 | frame | angle | pixels16 | nan | nan | 0.7314 |
| M3_s1 | A | log_IG | b234 | 0.7220 | 0.4962 | nan |
| M3_s1 | A | a7_z | b234 | 0.1332 | 40.4473 | nan |
| M3_s1 | A | log_disk_intensity | b234 | 0.8369 | 0.7235 | nan |
| M3_s1 | A | brightness | b234 | 0.9922 | 0.0100 | nan |
| M3_s1 | A | log_IG | b234_11 | 0.7393 | 0.4667 | nan |
| M3_s1 | A | a7_z | b234_11 | 0.2118 | 38.4927 | nan |
| M3_s1 | A | log_disk_intensity | b234_11 | 0.8329 | 0.7452 | nan |
| M3_s1 | A | brightness | b234_11 | 0.9927 | 0.0098 | nan |
| M3_s1 | A | log_IG | position | 0.0735 | 0.8825 | nan |
| M3_s1 | A | a7_z | position | 0.0950 | 43.4998 | nan |
| M3_s1 | A | log_disk_intensity | position | 0.1029 | 2.0229 | nan |
| M3_s1 | A | brightness | position | 0.1662 | 0.1085 | nan |
| M3_s1 | A | log_IG | pixels | 0.0590 | 0.8772 | nan |
| M3_s1 | A | a7_z | pixels | -0.3391 | 53.3751 | nan |
| M3_s1 | A | log_disk_intensity | pixels | 0.7567 | 0.9655 | nan |
| M3_s1 | A | brightness | pixels | 1.0000 | 0.0000 | nan |
| M3_s1 | A | log_IG | b234+position | 0.7424 | 0.4694 | nan |
| M3_s1 | A | a7_z | b234+position | 0.3141 | 35.7553 | nan |
| M3_s1 | A | log_disk_intensity | b234+position | 0.8472 | 0.7110 | nan |
| M3_s1 | A | brightness | b234+position | 0.9918 | 0.0103 | nan |
| M3_s1 | B | n_centres | b234 | 0.1940 | 0.9662 | nan |
| M3_s1 | B | n_strong | b234 | 0.4658 | 0.2279 | nan |
| M3_s1 | B | disk_coverage | b234 | 0.6616 | 0.0685 | nan |
| M3_s1 | B | disk_overlap | b234 | 0.3972 | 0.0366 | nan |
| M3_s1 | B | disk_multiplicity | b234 | 0.5676 | 0.5390 | nan |
| M3_s1 | B | brightness | b234 | 0.9912 | 0.0072 | nan |
| M3_s1 | B | kinematic_intensity | b234 | 0.9186 | 0.2274 | nan |
| M3_s1 | B | excess_over_kinematic | b234 | 0.6478 | 0.3169 | nan |
| M3_s1 | B | n_centres | b234_11 | 0.3109 | 0.9039 | nan |
| M3_s1 | B | n_strong | b234_11 | 0.4756 | 0.2209 | nan |
| M3_s1 | B | disk_coverage | b234_11 | 0.6870 | 0.0693 | nan |
| M3_s1 | B | disk_overlap | b234_11 | 0.4454 | 0.0407 | nan |
| M3_s1 | B | disk_multiplicity | b234_11 | 0.6730 | 0.4948 | nan |
| M3_s1 | B | brightness | b234_11 | 0.9919 | 0.0070 | nan |
| M3_s1 | B | kinematic_intensity | b234_11 | 0.9437 | 0.1924 | nan |
| M3_s1 | B | excess_over_kinematic | b234_11 | 0.7239 | 0.2737 | nan |
| M3_s1 | B | n_centres | position | 0.0457 | 1.0269 | nan |
| M3_s1 | B | n_strong | position | 0.4549 | 0.1614 | nan |
| M3_s1 | B | disk_coverage | position | 0.4656 | 0.0623 | nan |
| M3_s1 | B | disk_overlap | position | 0.1748 | 0.0261 | nan |
| M3_s1 | B | disk_multiplicity | position | 0.0226 | 0.8670 | nan |
| M3_s1 | B | brightness | position | 0.3687 | 0.0608 | nan |
| M3_s1 | B | kinematic_intensity | position | 0.9309 | 0.2284 | nan |
| M3_s1 | B | excess_over_kinematic | position | 0.3230 | 0.4353 | nan |
| M3_s1 | B | n_centres | pixels | -0.0688 | 1.1173 | nan |
| M3_s1 | B | n_strong | pixels | 0.2059 | 0.2533 | nan |
| M3_s1 | B | disk_coverage | pixels | 0.4783 | 0.0891 | nan |
| M3_s1 | B | disk_overlap | pixels | 0.2320 | 0.0357 | nan |
| M3_s1 | B | disk_multiplicity | pixels | 0.2997 | 0.6842 | nan |
| M3_s1 | B | brightness | pixels | 1.0000 | 0.0000 | nan |
| M3_s1 | B | kinematic_intensity | pixels | 0.4352 | 0.6255 | nan |
| M3_s1 | B | excess_over_kinematic | pixels | 0.1482 | 0.4791 | nan |
| M3_s1 | B | n_centres | b234+position | 0.1832 | 0.9701 | nan |
| M3_s1 | B | n_strong | b234+position | 0.5021 | 0.2058 | nan |
| M3_s1 | B | disk_coverage | b234+position | 0.7173 | 0.0626 | nan |
| M3_s1 | B | disk_overlap | b234+position | 0.4202 | 0.0365 | nan |
| M3_s1 | B | disk_multiplicity | b234+position | 0.5711 | 0.5421 | nan |
| M3_s1 | B | brightness | b234+position | 0.9912 | 0.0072 | nan |
| M3_s1 | B | kinematic_intensity | b234+position | 0.9670 | 0.1477 | nan |
| M3_s1 | B | excess_over_kinematic | b234+position | 0.7288 | 0.2818 | nan |
| M3_s1 | frame | thickness | cls | 0.9141 | 33.8244 | nan |
| M3_s1 | frame | scattered_fraction | cls | 0.6161 | 0.1177 | nan |
| M3_s1 | frame | kinematic_agreement | cls | 0.3348 | 0.1302 | nan |
| M3_s1 | frame | angle | cls | nan | nan | 0.9924 |
| M3_s1 | frame | thickness | mean11 | 0.9503 | 25.7841 | nan |
| M3_s1 | frame | scattered_fraction | mean11 | 0.5963 | 0.1253 | nan |
| M3_s1 | frame | kinematic_agreement | mean11 | 0.2352 | 0.1370 | nan |
| M3_s1 | frame | angle | mean11 | nan | nan | 0.9924 |
| M3_s1 | frame | thickness | mean234 | 0.9725 | 19.2071 | nan |
| M3_s1 | frame | scattered_fraction | mean234 | 0.5370 | 0.1379 | nan |
| M3_s1 | frame | kinematic_agreement | mean234 | 0.2931 | 0.1307 | nan |
| M3_s1 | frame | angle | mean234 | nan | nan | 1.0000 |
| M3_s1 | frame | thickness | pixels16 | 0.2877 | 101.7106 | nan |
| M3_s1 | frame | scattered_fraction | pixels16 | 0.1561 | 0.1906 | nan |
| M3_s1 | frame | kinematic_agreement | pixels16 | -0.0198 | 0.1744 | nan |
| M3_s1 | frame | angle | pixels16 | nan | nan | 0.7314 |
| M4_s0 | A | log_IG | b234 | 0.7284 | 0.4893 | nan |
| M4_s0 | A | a7_z | b234 | 0.1579 | 39.8609 | nan |
| M4_s0 | A | log_disk_intensity | b234 | 0.8369 | 0.7197 | nan |
| M4_s0 | A | brightness | b234 | 0.9923 | 0.0098 | nan |
| M4_s0 | A | log_IG | b234_11 | 0.7472 | 0.4614 | nan |
| M4_s0 | A | a7_z | b234_11 | 0.2215 | 38.2909 | nan |
| M4_s0 | A | log_disk_intensity | b234_11 | 0.8335 | 0.7403 | nan |
| M4_s0 | A | brightness | b234_11 | 0.9936 | 0.0091 | nan |
| M4_s0 | A | log_IG | position | 0.0735 | 0.8825 | nan |
| M4_s0 | A | a7_z | position | 0.0950 | 43.4998 | nan |
| M4_s0 | A | log_disk_intensity | position | 0.1029 | 2.0229 | nan |
| M4_s0 | A | brightness | position | 0.1662 | 0.1085 | nan |
| M4_s0 | A | log_IG | pixels | 0.0590 | 0.8772 | nan |
| M4_s0 | A | a7_z | pixels | -0.3391 | 53.3751 | nan |
| M4_s0 | A | log_disk_intensity | pixels | 0.7567 | 0.9655 | nan |
| M4_s0 | A | brightness | pixels | 1.0000 | 0.0000 | nan |
| M4_s0 | A | log_IG | b234+position | 0.7445 | 0.4688 | nan |
| M4_s0 | A | a7_z | b234+position | 0.3262 | 35.4353 | nan |
| M4_s0 | A | log_disk_intensity | b234+position | 0.8480 | 0.7078 | nan |
| M4_s0 | A | brightness | b234+position | 0.9920 | 0.0100 | nan |
| M4_s0 | B | n_centres | b234 | 0.1992 | 0.9637 | nan |
| M4_s0 | B | n_strong | b234 | 0.4687 | 0.2276 | nan |
| M4_s0 | B | disk_coverage | b234 | 0.6577 | 0.0685 | nan |
| M4_s0 | B | disk_overlap | b234 | 0.3957 | 0.0365 | nan |
| M4_s0 | B | disk_multiplicity | b234 | 0.5813 | 0.5314 | nan |
| M4_s0 | B | brightness | b234 | 0.9913 | 0.0071 | nan |
| M4_s0 | B | kinematic_intensity | b234 | 0.9187 | 0.2267 | nan |
| M4_s0 | B | excess_over_kinematic | b234 | 0.6497 | 0.3143 | nan |
| M4_s0 | B | n_centres | b234_11 | 0.3117 | 0.9034 | nan |
| M4_s0 | B | n_strong | b234_11 | 0.4787 | 0.2200 | nan |
| M4_s0 | B | disk_coverage | b234_11 | 0.6874 | 0.0693 | nan |
| M4_s0 | B | disk_overlap | b234_11 | 0.4218 | 0.0358 | nan |
| M4_s0 | B | disk_multiplicity | b234_11 | 0.6663 | 0.5028 | nan |
| M4_s0 | B | brightness | b234_11 | 0.9926 | 0.0066 | nan |
| M4_s0 | B | kinematic_intensity | b234_11 | 0.9442 | 0.1910 | nan |
| M4_s0 | B | excess_over_kinematic | b234_11 | 0.7176 | 0.2853 | nan |
| M4_s0 | B | n_centres | position | 0.0457 | 1.0269 | nan |
| M4_s0 | B | n_strong | position | 0.4549 | 0.1614 | nan |
| M4_s0 | B | disk_coverage | position | 0.4656 | 0.0623 | nan |
| M4_s0 | B | disk_overlap | position | 0.1748 | 0.0261 | nan |
| M4_s0 | B | disk_multiplicity | position | 0.0226 | 0.8670 | nan |
| M4_s0 | B | brightness | position | 0.3687 | 0.0608 | nan |
| M4_s0 | B | kinematic_intensity | position | 0.9309 | 0.2284 | nan |
| M4_s0 | B | excess_over_kinematic | position | 0.3230 | 0.4353 | nan |
| M4_s0 | B | n_centres | pixels | -0.0688 | 1.1173 | nan |
| M4_s0 | B | n_strong | pixels | 0.2059 | 0.2533 | nan |
| M4_s0 | B | disk_coverage | pixels | 0.4783 | 0.0891 | nan |
| M4_s0 | B | disk_overlap | pixels | 0.2320 | 0.0357 | nan |
| M4_s0 | B | disk_multiplicity | pixels | 0.2997 | 0.6842 | nan |
| M4_s0 | B | brightness | pixels | 1.0000 | 0.0000 | nan |
| M4_s0 | B | kinematic_intensity | pixels | 0.4352 | 0.6255 | nan |
| M4_s0 | B | excess_over_kinematic | pixels | 0.1482 | 0.4791 | nan |
| M4_s0 | B | n_centres | b234+position | 0.1889 | 0.9671 | nan |
| M4_s0 | B | n_strong | b234+position | 0.5037 | 0.2060 | nan |
| M4_s0 | B | disk_coverage | b234+position | 0.7137 | 0.0625 | nan |
| M4_s0 | B | disk_overlap | b234+position | 0.4194 | 0.0365 | nan |
| M4_s0 | B | disk_multiplicity | b234+position | 0.5864 | 0.5326 | nan |
| M4_s0 | B | brightness | b234+position | 0.9913 | 0.0071 | nan |
| M4_s0 | B | kinematic_intensity | b234+position | 0.9660 | 0.1498 | nan |
| M4_s0 | B | excess_over_kinematic | b234+position | 0.7280 | 0.2808 | nan |
| M4_s0 | frame | thickness | cls | 0.9152 | 33.8607 | nan |
| M4_s0 | frame | scattered_fraction | cls | 0.6354 | 0.1183 | nan |
| M4_s0 | frame | kinematic_agreement | cls | 0.2933 | 0.1346 | nan |
| M4_s0 | frame | angle | cls | nan | nan | 0.9924 |
| M4_s0 | frame | thickness | mean11 | 0.9534 | 25.2659 | nan |
| M4_s0 | frame | scattered_fraction | mean11 | 0.5949 | 0.1273 | nan |
| M4_s0 | frame | kinematic_agreement | mean11 | 0.2410 | 0.1362 | nan |
| M4_s0 | frame | angle | mean11 | nan | nan | 0.9962 |
| M4_s0 | frame | thickness | mean234 | 0.9696 | 19.5939 | nan |
| M4_s0 | frame | scattered_fraction | mean234 | 0.4764 | 0.1523 | nan |
| M4_s0 | frame | kinematic_agreement | mean234 | 0.2934 | 0.1337 | nan |
| M4_s0 | frame | angle | mean234 | nan | nan | 1.0000 |
| M4_s0 | frame | thickness | pixels16 | 0.2877 | 101.7106 | nan |
| M4_s0 | frame | scattered_fraction | pixels16 | 0.1561 | 0.1906 | nan |
| M4_s0 | frame | kinematic_agreement | pixels16 | -0.0198 | 0.1744 | nan |
| M4_s0 | frame | angle | pixels16 | nan | nan | 0.7314 |
| M4_s1 | A | log_IG | b234 | 0.7225 | 0.4943 | nan |
| M4_s1 | A | a7_z | b234 | 0.1412 | 40.2261 | nan |
| M4_s1 | A | log_disk_intensity | b234 | 0.8387 | 0.7177 | nan |
| M4_s1 | A | brightness | b234 | 0.9922 | 0.0099 | nan |
| M4_s1 | A | log_IG | b234_11 | 0.7423 | 0.4645 | nan |
| M4_s1 | A | a7_z | b234_11 | 0.2135 | 38.4888 | nan |
| M4_s1 | A | log_disk_intensity | b234_11 | 0.8360 | 0.7408 | nan |
| M4_s1 | A | brightness | b234_11 | 0.9937 | 0.0090 | nan |
| M4_s1 | A | log_IG | position | 0.0735 | 0.8825 | nan |
| M4_s1 | A | a7_z | position | 0.0950 | 43.4998 | nan |
| M4_s1 | A | log_disk_intensity | position | 0.1029 | 2.0229 | nan |
| M4_s1 | A | brightness | position | 0.1662 | 0.1085 | nan |
| M4_s1 | A | log_IG | pixels | 0.0590 | 0.8772 | nan |
| M4_s1 | A | a7_z | pixels | -0.3391 | 53.3751 | nan |
| M4_s1 | A | log_disk_intensity | pixels | 0.7567 | 0.9655 | nan |
| M4_s1 | A | brightness | pixels | 1.0000 | 0.0000 | nan |
| M4_s1 | A | log_IG | b234+position | 0.7387 | 0.4721 | nan |
| M4_s1 | A | a7_z | b234+position | 0.3216 | 35.5412 | nan |
| M4_s1 | A | log_disk_intensity | b234+position | 0.8491 | 0.7051 | nan |
| M4_s1 | A | brightness | b234+position | 0.9919 | 0.0101 | nan |
| M4_s1 | B | n_centres | b234 | 0.1830 | 0.9719 | nan |
| M4_s1 | B | n_strong | b234 | 0.4633 | 0.2292 | nan |
| M4_s1 | B | disk_coverage | b234 | 0.6587 | 0.0685 | nan |
| M4_s1 | B | disk_overlap | b234 | 0.3924 | 0.0366 | nan |
| M4_s1 | B | disk_multiplicity | b234 | 0.5663 | 0.5388 | nan |
| M4_s1 | B | brightness | b234 | 0.9914 | 0.0072 | nan |
| M4_s1 | B | kinematic_intensity | b234 | 0.9191 | 0.2264 | nan |
| M4_s1 | B | excess_over_kinematic | b234 | 0.6486 | 0.3160 | nan |
| M4_s1 | B | n_centres | b234_11 | 0.3087 | 0.9049 | nan |
| M4_s1 | B | n_strong | b234_11 | 0.4752 | 0.2215 | nan |
| M4_s1 | B | disk_coverage | b234_11 | 0.6819 | 0.0700 | nan |
| M4_s1 | B | disk_overlap | b234_11 | 0.4108 | 0.0363 | nan |
| M4_s1 | B | disk_multiplicity | b234_11 | 0.6700 | 0.4971 | nan |
| M4_s1 | B | brightness | b234_11 | 0.9924 | 0.0067 | nan |
| M4_s1 | B | kinematic_intensity | b234_11 | 0.9438 | 0.1922 | nan |
| M4_s1 | B | excess_over_kinematic | b234_11 | 0.7202 | 0.2850 | nan |
| M4_s1 | B | n_centres | position | 0.0457 | 1.0269 | nan |
| M4_s1 | B | n_strong | position | 0.4549 | 0.1614 | nan |
| M4_s1 | B | disk_coverage | position | 0.4656 | 0.0623 | nan |
| M4_s1 | B | disk_overlap | position | 0.1748 | 0.0261 | nan |
| M4_s1 | B | disk_multiplicity | position | 0.0226 | 0.8670 | nan |
| M4_s1 | B | brightness | position | 0.3687 | 0.0608 | nan |
| M4_s1 | B | kinematic_intensity | position | 0.9309 | 0.2284 | nan |
| M4_s1 | B | excess_over_kinematic | position | 0.3230 | 0.4353 | nan |
| M4_s1 | B | n_centres | pixels | -0.0688 | 1.1173 | nan |
| M4_s1 | B | n_strong | pixels | 0.2059 | 0.2533 | nan |
| M4_s1 | B | disk_coverage | pixels | 0.4783 | 0.0891 | nan |
| M4_s1 | B | disk_overlap | pixels | 0.2320 | 0.0357 | nan |
| M4_s1 | B | disk_multiplicity | pixels | 0.2997 | 0.6842 | nan |
| M4_s1 | B | brightness | pixels | 1.0000 | 0.0000 | nan |
| M4_s1 | B | kinematic_intensity | pixels | 0.4352 | 0.6255 | nan |
| M4_s1 | B | excess_over_kinematic | pixels | 0.1482 | 0.4791 | nan |
| M4_s1 | B | n_centres | b234+position | 0.1730 | 0.9748 | nan |
| M4_s1 | B | n_strong | b234+position | 0.4999 | 0.2070 | nan |
| M4_s1 | B | disk_coverage | b234+position | 0.7142 | 0.0628 | nan |
| M4_s1 | B | disk_overlap | b234+position | 0.4166 | 0.0367 | nan |
| M4_s1 | B | disk_multiplicity | b234+position | 0.5720 | 0.5403 | nan |
| M4_s1 | B | brightness | b234+position | 0.9914 | 0.0072 | nan |
| M4_s1 | B | kinematic_intensity | b234+position | 0.9671 | 0.1476 | nan |
| M4_s1 | B | excess_over_kinematic | b234+position | 0.7281 | 0.2809 | nan |
| M4_s1 | frame | thickness | cls | 0.9070 | 35.2833 | nan |
| M4_s1 | frame | scattered_fraction | cls | 0.6591 | 0.1122 | nan |
| M4_s1 | frame | kinematic_agreement | cls | 0.3267 | 0.1295 | nan |
| M4_s1 | frame | angle | cls | nan | nan | 0.9943 |
| M4_s1 | frame | thickness | mean11 | 0.9520 | 25.2038 | nan |
| M4_s1 | frame | scattered_fraction | mean11 | 0.6133 | 0.1232 | nan |
| M4_s1 | frame | kinematic_agreement | mean11 | 0.2450 | 0.1352 | nan |
| M4_s1 | frame | angle | mean11 | nan | nan | 0.9943 |
| M4_s1 | frame | thickness | mean234 | 0.9726 | 18.8867 | nan |
| M4_s1 | frame | scattered_fraction | mean234 | 0.4848 | 0.1440 | nan |
| M4_s1 | frame | kinematic_agreement | mean234 | 0.2990 | 0.1297 | nan |
| M4_s1 | frame | angle | mean234 | nan | nan | 1.0000 |
| M4_s1 | frame | thickness | pixels16 | 0.2877 | 101.7106 | nan |
| M4_s1 | frame | scattered_fraction | pixels16 | 0.1561 | 0.1906 | nan |
| M4_s1 | frame | kinematic_agreement | pixels16 | -0.0198 | 0.1744 | nan |
| M4_s1 | frame | angle | pixels16 | nan | nan | 0.7314 |

Block curves, condition heatmaps (angle, depth bins, clean/counted, strength, kinematic agreement, overlap), the 4 mrad overlap breakdown, 15-NN recovery, PCA/k-means and the translation check are in the executed notebook and `tables/`. UMAP: not available in the pinned environment (omitted).

## SSL trajectories, Gram influence and integrity

| seed | trajectory | updates | skipped | final_total | final_dino | final_ibot | mean_gram_when_active | mean_gram_grad_share | final_drift_vs_pretrained | anchor_digest | fork_digest | encoder_digest |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s0 | M1 | 1000 | 0 | 18.2130 | 10.2918 | 7.9571 | 0.0003 | 0.0343 | 0.1732 | dfb642bba10bb05a | 2d06309790859752 | c2426b7341ef7b74 |
| s0 | M2 | 1000 | 0 | 18.1648 | 10.2910 | 7.9099 | 0.0003 | 0.0579 | 0.1592 | 15d8df8c0adb9b5a |  | f47a36ea1324acce |
| s0 | M3 | 1000 | 0 | 18.2106 | 10.2917 | 7.9554 | nan | nan | 0.1728 | dfb642bba10bb05a | 2d06309790859752 | b497ffcbf9c20a8f |
| s0 | M4 | 1000 | 0 | 18.1682 | 10.2422 | 7.9601 | 0.0002 | 0.0218 | 0.1601 | a5af211bcf19e013 |  | 2ed71ad62901b7f0 |
| s0 | trunk13 | 700 | 0 | 18.2718 | 10.3402 | 7.9680 | nan | nan | 0.1622 | dfb642bba10bb05a | 2d06309790859752 |  |
| s1 | M1 | 1000 | 0 | 18.3634 | 10.4089 | 7.9850 | 0.0003 | 0.0302 | 0.1879 | 7ecfdbd4bc9ce8d7 | f79dbb799ddf92bc | a485ac6126a594e2 |
| s1 | M2 | 1000 | 0 | 18.3715 | 10.4130 | 7.9866 | 0.0003 | 0.0498 | 0.1793 | 0d445f40f0222eb4 |  | 3e7a490ab76ae110 |
| s1 | M3 | 1000 | 0 | 18.3600 | 10.4075 | 7.9831 | nan | nan | 0.1885 | 7ecfdbd4bc9ce8d7 | f79dbb799ddf92bc | f57cb28f33448923 |
| s1 | M4 | 1000 | 0 | 18.3406 | 10.3526 | 8.0164 | 0.0003 | 0.0212 | 0.1754 | 06213137812f6af1 |  | aad7fd88eb1e014a |
| s1 | trunk13 | 700 | 0 | 18.3607 | 10.3933 | 7.9947 | nan | nan | 0.1758 | 7ecfdbd4bc9ce8d7 | f79dbb799ddf92bc |  |

- Matrix coverage: 216 / 216 cells, complete = True.
- Integrity: {"matrix_complete": true, "no_invalid_scores": true}.
- Small-batch head overfit on frozen M0 features: loss 2.745 -> 0.621 over 150 updates on 4 frames (drop 0.77, required 0.50, passed = True).
- Excluded frames: {"both_empty": 0, "zero_mass_flagged": 0}; excluded references: `tables/excluded_references.csv`.

## Evidence

- `run_manifest.json` (written before scoring), `decision.json`, `tables/*.csv|parquet`, `checks/`, `benchmark.json`, `PROGRESS.md`, `logs/`, `V4_results.executed.ipynb`.
- Bulky outputs (checkpoints, encoders, heads, per-frame scores): `/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset/outputs/runs/v4/v4-r1`.
- Independent recomputation of the primary effect: `independent_check/` (when run by the batch script).
