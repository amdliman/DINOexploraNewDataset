# V4 — Does physics-guided DINOv3 adaptation improve Bragg localization?

Run `_check-20261220T205130Z` · profile `check` · generated 2026-12-20T21:01:54Z · code `4761a1984db8` (dirty tree)

> **SYNTHETIC CHECK RUN.** Every number below comes from the synthetic `--check` fixture with tiny budgets. It exercises the code path only and carries no scientific meaning.

## Decision (exploratory)

**Verdict for the primary contrast (M1 − M0, 21 labeled families, physical composite): USEFUL GAIN EXCLUDED.**

- ΔS = +0.000 [-0.000, +0.000] (paired 95% percentile interval, 50 resamples of the 7 development families). Rule: promising needs ΔS ≥ +0.030, lower bound > 0 and weak-recall lower bound ≥ -0.010; useful gain excluded if the upper bound < +0.030.
- Full interval clears +0.030: no. Evidence of harm (whole interval below 0): no.
- Weak recall (bottom third by within-frame I_G, 2 px, operating point) Δ = -0.001 [-0.002, +0.001].
- patch-projection training (M1-M2 @21): ΔS = +0.000 [-0.000, +0.000], unresolved
- Gram anchoring (M1-M3 @21): ΔS = +0.000 [-0.000, +0.000], unresolved
- physical views (M1-M4 @21): ΔS = +0.000 [+0.000, +0.000], resolved
- Label efficiency: M1 − M0 at seven labeled families ΔS = -0.000 [-0.000, +0.000]; M1 at seven vs M0 at 21 (remaining gap, descriptive) ΔS = +0.001 [-0.000, +0.002].
- Supporting benchmarks: ΔIR-AP = +0.000 [-0.000, +0.000] (target +0.010: not reached); offset R² (2+3+4 probe, clean) Δ = +0.000 [+0.000, +0.000] (target +0.05: not reached); conditional offset RMSE relative change = -0.000 (target −10%: not reached).
- 4 mrad: ΔS (physical) = -0.000 [-0.000, +0.000]; high-overlap recall Δ = n/a [n/a, n/a] overall, n/a [n/a, n/a] at 4 mrad.
- All comparisons are exploratory and condition on the chosen seeds and panels. Seven development families limit generalization; intervals resample families only.

## Short answer for Iman

Verdict: **useful gain excluded**. M1 vs M0 (21 families, physical composite): ΔS +0.000 [-0.000, +0.000]. Changes that helped (resolved, positive): M1-M4 (+0.000 [+0.000, +0.000]); resolved harms: none. At 4 mrad ΔS -0.000 [-0.000, +0.000]; high-overlap recall Δ n/a [n/a, n/a]. Seven-family budget: M1 − M0 ΔS -0.000 [-0.000, +0.000]. Main limitation: seven development families (wide family-level intervals) and one synthetic-to-simulation domain. Recommendation: Stop pursuing this SSL recipe for detection gains of practical size; keep the frozen pretrained encoder (M0) with the new head as the baseline.

## Question 2 — complete Bragg peak sets

S (δ = 2 px, strengths in the same units, exact maximum-weight partial assignment) per frame, frame-mean per family and condition, physical composite (defocus signs averaged, then defocus, astigmatism and convergence ×1.05 equally), equal-weight families. Clean and nominal counted are shown separately. Secondary: δ = 1 and 4 px, fourth-root strengths, and the frozen training scaling factor (S_scaled, a separate diagnostic). Operating point: confidence ≥ 0.5, NMS 3 px, refined positions inside the valid support.

### Contrasts (paired family bootstrap)

| contrast | condition | endpoint | a | b | delta | lo | hi | resolved |
|---|---|---|---|---|---|---|---|---|
| M1-M0 @21 | physical | S | 0.0173 | 0.0173 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @21 | physical | S_d1 | 0.0043 | 0.0043 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @21 | physical | S_d4 | 0.0477 | 0.0477 | 0.0000 | 0.0000 | 0.0000 | True |
| M1-M0 @21 | physical | S_root4 | 0.0204 | 0.0204 | 0.0000 | 0.0000 | 0.0000 | True |
| M1-M0 @21 | physical | S_scaled | 0.0144 | 0.0144 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @21 | physical | recall | 0.5495 | 0.5494 | 0.0001 | -0.0001 | 0.0003 | False |
| M1-M0 @21 | physical | precision | 0.0332 | 0.0332 | 0.0000 | 0.0000 | 0.0000 | True |
| M1-M0 @21 | physical | weak_recall | 0.6047 | 0.6052 | -0.0005 | -0.0021 | 0.0006 | False |
| M1-M0 @21 | physical | matched_rmse_px | 1.3915 | 1.3917 | -0.0003 | -0.0012 | 0.0003 | False |
| M1-M0 @21 | physical | strength_mae | 0.7903 | 0.7897 | 0.0005 | -0.0002 | 0.0014 | False |
| M1-M0 @21 | physical | mass_ratio | 9.4536 | 9.4564 | -0.0028 | -0.0039 | -0.0018 | True |
| M1-M0 @21 | clean | S | 0.0177 | 0.0177 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M0 @21 | clean | S_d1 | 0.0045 | 0.0045 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @21 | clean | S_d4 | 0.0480 | 0.0480 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @21 | clean | S_root4 | 0.0209 | 0.0209 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M0 @21 | clean | S_scaled | 0.0147 | 0.0147 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M0 @21 | clean | recall | 0.5514 | 0.5528 | -0.0014 | -0.0026 | -0.0005 | True |
| M1-M0 @21 | clean | precision | 0.0334 | 0.0335 | -0.0001 | -0.0001 | -0.0000 | True |
| M1-M0 @21 | clean | weak_recall | 0.6121 | 0.6121 | 0.0000 | 0.0000 | 0.0000 | False |
| M1-M0 @21 | clean | matched_rmse_px | 1.3810 | 1.3815 | -0.0005 | -0.0019 | 0.0009 | False |
| M1-M0 @21 | clean | strength_mae | 0.7902 | 0.7900 | 0.0001 | -0.0009 | 0.0013 | False |
| M1-M0 @21 | clean | mass_ratio | 9.4159 | 9.4198 | -0.0039 | -0.0058 | -0.0021 | True |
| M1-M0 @21 | nominal_counted | S | 0.0176 | 0.0176 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @21 | nominal_counted | S_d1 | 0.0044 | 0.0044 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @21 | nominal_counted | S_d4 | 0.0480 | 0.0479 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @21 | nominal_counted | S_root4 | 0.0207 | 0.0207 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @21 | nominal_counted | S_scaled | 0.0146 | 0.0146 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @21 | nominal_counted | recall | 0.5499 | 0.5507 | -0.0008 | -0.0017 | -0.0000 | True |
| M1-M0 @21 | nominal_counted | precision | 0.0333 | 0.0333 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M0 @21 | nominal_counted | weak_recall | 0.6062 | 0.6070 | -0.0008 | -0.0016 | 0.0000 | False |
| M1-M0 @21 | nominal_counted | matched_rmse_px | 1.3839 | 1.3847 | -0.0008 | -0.0015 | -0.0003 | True |
| M1-M0 @21 | nominal_counted | strength_mae | 0.7966 | 0.7921 | 0.0045 | 0.0000 | 0.0080 | True |
| M1-M0 @21 | nominal_counted | mass_ratio | 9.4093 | 9.4133 | -0.0040 | -0.0068 | -0.0011 | True |
| M1-M0 @21 | defocus_p_B | S | 0.0173 | 0.0172 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M0 @21 | defocus_p_B | S_d1 | 0.0043 | 0.0043 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M0 @21 | defocus_p_B | S_d4 | 0.0477 | 0.0477 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M0 @21 | defocus_p_B | S_root4 | 0.0204 | 0.0204 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M0 @21 | defocus_p_B | S_scaled | 0.0143 | 0.0143 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M0 @21 | defocus_p_B | recall | 0.5470 | 0.5469 | 0.0001 | -0.0007 | 0.0012 | False |
| M1-M0 @21 | defocus_p_B | precision | 0.0331 | 0.0331 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M0 @21 | defocus_p_B | weak_recall | 0.6014 | 0.6023 | -0.0009 | -0.0026 | 0.0000 | False |
| M1-M0 @21 | defocus_p_B | matched_rmse_px | 1.3906 | 1.3916 | -0.0009 | -0.0037 | 0.0009 | False |
| M1-M0 @21 | defocus_p_B | strength_mae | 0.7933 | 0.7920 | 0.0013 | -0.0009 | 0.0037 | False |
| M1-M0 @21 | defocus_p_B | mass_ratio | 9.4527 | 9.4540 | -0.0013 | -0.0036 | 0.0014 | False |
| M1-M0 @21 | defocus_m_C | S | 0.0172 | 0.0172 | -0.0000 | -0.0001 | -0.0000 | True |
| M1-M0 @21 | defocus_m_C | S_d1 | 0.0042 | 0.0043 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @21 | defocus_m_C | S_d4 | 0.0476 | 0.0476 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M0 @21 | defocus_m_C | S_root4 | 0.0203 | 0.0203 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M0 @21 | defocus_m_C | S_scaled | 0.0143 | 0.0143 | -0.0000 | -0.0001 | -0.0000 | True |
| M1-M0 @21 | defocus_m_C | recall | 0.5467 | 0.5473 | -0.0005 | -0.0011 | 0.0000 | False |
| M1-M0 @21 | defocus_m_C | precision | 0.0330 | 0.0331 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M0 @21 | defocus_m_C | weak_recall | 0.6013 | 0.6016 | -0.0002 | -0.0019 | 0.0014 | False |
| M1-M0 @21 | defocus_m_C | matched_rmse_px | 1.3922 | 1.3916 | 0.0006 | 0.0000 | 0.0016 | True |
| M1-M0 @21 | defocus_m_C | strength_mae | 0.7864 | 0.7858 | 0.0006 | -0.0001 | 0.0014 | False |
| M1-M0 @21 | defocus_m_C | mass_ratio | 9.4791 | 9.4808 | -0.0016 | -0.0062 | 0.0015 | False |
| M1-M0 @21 | astig_D | S | 0.0171 | 0.0171 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M0 @21 | astig_D | S_d1 | 0.0041 | 0.0041 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M0 @21 | astig_D | S_d4 | 0.0476 | 0.0476 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @21 | astig_D | S_root4 | 0.0202 | 0.0202 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M0 @21 | astig_D | S_scaled | 0.0142 | 0.0142 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @21 | astig_D | recall | 0.5501 | 0.5501 | 0.0000 | -0.0008 | 0.0006 | False |
| M1-M0 @21 | astig_D | precision | 0.0332 | 0.0332 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M0 @21 | astig_D | weak_recall | 0.6067 | 0.6076 | -0.0009 | -0.0026 | 0.0000 | False |
| M1-M0 @21 | astig_D | matched_rmse_px | 1.3973 | 1.3972 | 0.0001 | -0.0012 | 0.0016 | False |
| M1-M0 @21 | astig_D | strength_mae | 0.7898 | 0.7884 | 0.0014 | 0.0001 | 0.0029 | True |
| M1-M0 @21 | astig_D | mass_ratio | 9.4570 | 9.4605 | -0.0036 | -0.0048 | -0.0026 | True |
| M1-M0 @21 | alpha105_E | S | 0.0176 | 0.0175 | 0.0000 | 0.0000 | 0.0001 | True |
| M1-M0 @21 | alpha105_E | S_d1 | 0.0045 | 0.0045 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @21 | alpha105_E | S_d4 | 0.0479 | 0.0478 | 0.0001 | 0.0000 | 0.0001 | True |
| M1-M0 @21 | alpha105_E | S_root4 | 0.0207 | 0.0207 | 0.0001 | 0.0000 | 0.0001 | True |
| M1-M0 @21 | alpha105_E | S_scaled | 0.0146 | 0.0146 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M0 @21 | alpha105_E | recall | 0.5515 | 0.5511 | 0.0005 | -0.0006 | 0.0015 | False |
| M1-M0 @21 | alpha105_E | precision | 0.0333 | 0.0333 | 0.0001 | -0.0000 | 0.0001 | False |
| M1-M0 @21 | alpha105_E | weak_recall | 0.6060 | 0.6061 | -0.0001 | -0.0019 | 0.0016 | False |
| M1-M0 @21 | alpha105_E | matched_rmse_px | 1.3856 | 1.3864 | -0.0007 | -0.0017 | 0.0000 | False |
| M1-M0 @21 | alpha105_E | strength_mae | 0.7912 | 0.7919 | -0.0007 | -0.0013 | -0.0000 | True |
| M1-M0 @21 | alpha105_E | mass_ratio | 9.4379 | 9.4413 | -0.0034 | -0.0066 | 0.0010 | False |
| M1-M2 @21 | physical | S | 0.0173 | 0.0173 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M2 @21 | physical | S_d1 | 0.0043 | 0.0043 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M2 @21 | physical | S_d4 | 0.0477 | 0.0477 | 0.0000 | 0.0000 | 0.0000 | True |
| M1-M2 @21 | physical | S_root4 | 0.0204 | 0.0204 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M2 @21 | physical | S_scaled | 0.0144 | 0.0144 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M2 @21 | physical | recall | 0.5495 | 0.5495 | 0.0000 | -0.0001 | 0.0002 | False |
| M1-M2 @21 | physical | precision | 0.0332 | 0.0332 | 0.0000 | 0.0000 | 0.0000 | True |
| M1-M2 @21 | physical | weak_recall | 0.6047 | 0.6048 | -0.0002 | -0.0006 | 0.0003 | False |
| M1-M2 @21 | physical | matched_rmse_px | 1.3915 | 1.3915 | -0.0000 | -0.0005 | 0.0004 | False |
| M1-M2 @21 | physical | strength_mae | 0.7903 | 0.7901 | 0.0001 | -0.0000 | 0.0004 | False |
| M1-M2 @21 | physical | mass_ratio | 9.4536 | 9.4554 | -0.0018 | -0.0025 | -0.0011 | True |
| M1-M2 @21 | clean | S | 0.0177 | 0.0177 | 0.0000 | -0.0001 | 0.0001 | False |
| M1-M2 @21 | clean | S_d1 | 0.0045 | 0.0045 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M2 @21 | clean | S_d4 | 0.0480 | 0.0480 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M2 @21 | clean | S_root4 | 0.0209 | 0.0209 | 0.0000 | -0.0001 | 0.0001 | False |
| M1-M2 @21 | clean | S_scaled | 0.0147 | 0.0147 | 0.0000 | -0.0001 | 0.0001 | False |
| M1-M2 @21 | clean | recall | 0.5514 | 0.5524 | -0.0009 | -0.0021 | 0.0002 | False |
| M1-M2 @21 | clean | precision | 0.0334 | 0.0334 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M2 @21 | clean | weak_recall | 0.6121 | 0.6121 | 0.0000 | 0.0000 | 0.0000 | False |
| M1-M2 @21 | clean | matched_rmse_px | 1.3810 | 1.3820 | -0.0009 | -0.0023 | 0.0004 | False |
| M1-M2 @21 | clean | strength_mae | 0.7902 | 0.7891 | 0.0011 | -0.0002 | 0.0023 | False |
| M1-M2 @21 | clean | mass_ratio | 9.4159 | 9.4166 | -0.0007 | -0.0028 | 0.0015 | False |
| M1-M2 @21 | nominal_counted | S | 0.0176 | 0.0176 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M2 @21 | nominal_counted | S_d1 | 0.0044 | 0.0044 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M2 @21 | nominal_counted | S_d4 | 0.0480 | 0.0480 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M2 @21 | nominal_counted | S_root4 | 0.0207 | 0.0207 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M2 @21 | nominal_counted | S_scaled | 0.0146 | 0.0146 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M2 @21 | nominal_counted | recall | 0.5499 | 0.5501 | -0.0002 | -0.0007 | 0.0005 | False |
| M1-M2 @21 | nominal_counted | precision | 0.0333 | 0.0333 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M2 @21 | nominal_counted | weak_recall | 0.6062 | 0.6062 | 0.0000 | 0.0000 | 0.0000 | False |
| M1-M2 @21 | nominal_counted | matched_rmse_px | 1.3839 | 1.3838 | 0.0001 | -0.0008 | 0.0008 | False |
| M1-M2 @21 | nominal_counted | strength_mae | 0.7966 | 0.7959 | 0.0007 | -0.0010 | 0.0021 | False |
| M1-M2 @21 | nominal_counted | mass_ratio | 9.4093 | 9.4110 | -0.0017 | -0.0036 | -0.0002 | True |
| M1-M2 @21 | defocus_p_B | S | 0.0173 | 0.0172 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M2 @21 | defocus_p_B | S_d1 | 0.0043 | 0.0043 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M2 @21 | defocus_p_B | S_d4 | 0.0477 | 0.0477 | 0.0000 | 0.0000 | 0.0001 | True |
| M1-M2 @21 | defocus_p_B | S_root4 | 0.0204 | 0.0204 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M2 @21 | defocus_p_B | S_scaled | 0.0143 | 0.0143 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M2 @21 | defocus_p_B | recall | 0.5470 | 0.5473 | -0.0003 | -0.0005 | 0.0000 | False |
| M1-M2 @21 | defocus_p_B | precision | 0.0331 | 0.0331 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M2 @21 | defocus_p_B | weak_recall | 0.6014 | 0.6031 | -0.0017 | -0.0034 | 0.0000 | False |
| M1-M2 @21 | defocus_p_B | matched_rmse_px | 1.3906 | 1.3920 | -0.0013 | -0.0035 | 0.0002 | False |
| M1-M2 @21 | defocus_p_B | strength_mae | 0.7933 | 0.7921 | 0.0012 | 0.0002 | 0.0025 | True |
| M1-M2 @21 | defocus_p_B | mass_ratio | 9.4527 | 9.4545 | -0.0018 | -0.0035 | 0.0002 | False |
| M1-M2 @21 | defocus_m_C | S | 0.0172 | 0.0172 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M2 @21 | defocus_m_C | S_d1 | 0.0042 | 0.0043 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M2 @21 | defocus_m_C | S_d4 | 0.0476 | 0.0476 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M2 @21 | defocus_m_C | S_root4 | 0.0203 | 0.0203 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M2 @21 | defocus_m_C | S_scaled | 0.0143 | 0.0143 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M2 @21 | defocus_m_C | recall | 0.5467 | 0.5467 | 0.0000 | -0.0005 | 0.0006 | False |
| M1-M2 @21 | defocus_m_C | precision | 0.0330 | 0.0330 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M2 @21 | defocus_m_C | weak_recall | 0.6013 | 0.6006 | 0.0007 | 0.0000 | 0.0021 | False |
| M1-M2 @21 | defocus_m_C | matched_rmse_px | 1.3922 | 1.3923 | -0.0000 | -0.0002 | 0.0001 | False |
| M1-M2 @21 | defocus_m_C | strength_mae | 0.7864 | 0.7863 | 0.0001 | -0.0007 | 0.0009 | False |
| M1-M2 @21 | defocus_m_C | mass_ratio | 9.4791 | 9.4802 | -0.0011 | -0.0026 | -0.0001 | True |
| M1-M2 @21 | astig_D | S | 0.0171 | 0.0171 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M2 @21 | astig_D | S_d1 | 0.0041 | 0.0042 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M2 @21 | astig_D | S_d4 | 0.0476 | 0.0476 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M2 @21 | astig_D | S_root4 | 0.0202 | 0.0202 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M2 @21 | astig_D | S_scaled | 0.0142 | 0.0142 | -0.0000 | -0.0001 | -0.0000 | True |
| M1-M2 @21 | astig_D | recall | 0.5501 | 0.5501 | 0.0000 | 0.0000 | 0.0000 | False |
| M1-M2 @21 | astig_D | precision | 0.0332 | 0.0332 | 0.0000 | 0.0000 | 0.0000 | True |
| M1-M2 @21 | astig_D | weak_recall | 0.6067 | 0.6067 | 0.0000 | 0.0000 | 0.0000 | False |
| M1-M2 @21 | astig_D | matched_rmse_px | 1.3973 | 1.3967 | 0.0006 | -0.0000 | 0.0017 | False |
| M1-M2 @21 | astig_D | strength_mae | 0.7898 | 0.7896 | 0.0002 | -0.0000 | 0.0007 | False |
| M1-M2 @21 | astig_D | mass_ratio | 9.4570 | 9.4582 | -0.0012 | -0.0024 | -0.0004 | True |
| M1-M2 @21 | alpha105_E | S | 0.0176 | 0.0176 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M2 @21 | alpha105_E | S_d1 | 0.0045 | 0.0045 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M2 @21 | alpha105_E | S_d4 | 0.0479 | 0.0479 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M2 @21 | alpha105_E | S_root4 | 0.0207 | 0.0207 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M2 @21 | alpha105_E | S_scaled | 0.0146 | 0.0146 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M2 @21 | alpha105_E | recall | 0.5515 | 0.5514 | 0.0002 | -0.0006 | 0.0010 | False |
| M1-M2 @21 | alpha105_E | precision | 0.0333 | 0.0333 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M2 @21 | alpha105_E | weak_recall | 0.6060 | 0.6060 | 0.0000 | 0.0000 | 0.0000 | False |
| M1-M2 @21 | alpha105_E | matched_rmse_px | 1.3856 | 1.3855 | 0.0001 | -0.0004 | 0.0006 | False |
| M1-M2 @21 | alpha105_E | strength_mae | 0.7912 | 0.7916 | -0.0005 | -0.0009 | -0.0000 | True |
| M1-M2 @21 | alpha105_E | mass_ratio | 9.4379 | 9.4407 | -0.0028 | -0.0054 | 0.0001 | False |
| M1-M3 @21 | physical | S | 0.0173 | 0.0173 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | physical | S_d1 | 0.0043 | 0.0043 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | physical | S_d4 | 0.0477 | 0.0477 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | physical | S_root4 | 0.0204 | 0.0204 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | physical | S_scaled | 0.0144 | 0.0144 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | physical | recall | 0.5495 | 0.5496 | -0.0001 | -0.0001 | 0.0000 | False |
| M1-M3 @21 | physical | precision | 0.0332 | 0.0332 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | physical | weak_recall | 0.6047 | 0.6047 | 0.0000 | 0.0000 | 0.0000 | False |
| M1-M3 @21 | physical | matched_rmse_px | 1.3915 | 1.3915 | -0.0001 | -0.0001 | 0.0000 | False |
| M1-M3 @21 | physical | strength_mae | 0.7903 | 0.7902 | 0.0000 | 0.0000 | 0.0001 | True |
| M1-M3 @21 | physical | mass_ratio | 9.4536 | 9.4537 | -0.0002 | -0.0005 | 0.0002 | False |
| M1-M3 @21 | clean | S | 0.0177 | 0.0177 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | clean | S_d1 | 0.0045 | 0.0045 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | clean | S_d4 | 0.0480 | 0.0480 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | clean | S_root4 | 0.0209 | 0.0209 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | clean | S_scaled | 0.0147 | 0.0147 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | clean | recall | 0.5514 | 0.5514 | 0.0000 | 0.0000 | 0.0000 | False |
| M1-M3 @21 | clean | precision | 0.0334 | 0.0334 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | clean | weak_recall | 0.6121 | 0.6121 | 0.0000 | 0.0000 | 0.0000 | False |
| M1-M3 @21 | clean | matched_rmse_px | 1.3810 | 1.3810 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | clean | strength_mae | 0.7902 | 0.7902 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | clean | mass_ratio | 9.4159 | 9.4160 | -0.0001 | -0.0006 | 0.0002 | False |
| M1-M3 @21 | nominal_counted | S | 0.0176 | 0.0176 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | nominal_counted | S_d1 | 0.0044 | 0.0044 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | nominal_counted | S_d4 | 0.0480 | 0.0480 | 0.0000 | 0.0000 | 0.0000 | True |
| M1-M3 @21 | nominal_counted | S_root4 | 0.0207 | 0.0207 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | nominal_counted | S_scaled | 0.0146 | 0.0146 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | nominal_counted | recall | 0.5499 | 0.5499 | 0.0000 | 0.0000 | 0.0000 | False |
| M1-M3 @21 | nominal_counted | precision | 0.0333 | 0.0333 | 0.0000 | 0.0000 | 0.0000 | False |
| M1-M3 @21 | nominal_counted | weak_recall | 0.6062 | 0.6062 | 0.0000 | 0.0000 | 0.0000 | False |
| M1-M3 @21 | nominal_counted | matched_rmse_px | 1.3839 | 1.3839 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | nominal_counted | strength_mae | 0.7966 | 0.7966 | 0.0000 | 0.0000 | 0.0000 | True |
| M1-M3 @21 | nominal_counted | mass_ratio | 9.4093 | 9.4096 | -0.0002 | -0.0007 | -0.0000 | True |
| M1-M3 @21 | defocus_p_B | S | 0.0173 | 0.0173 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | defocus_p_B | S_d1 | 0.0043 | 0.0043 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | defocus_p_B | S_d4 | 0.0477 | 0.0477 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | defocus_p_B | S_root4 | 0.0204 | 0.0204 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | defocus_p_B | S_scaled | 0.0143 | 0.0143 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | defocus_p_B | recall | 0.5470 | 0.5470 | 0.0000 | 0.0000 | 0.0000 | False |
| M1-M3 @21 | defocus_p_B | precision | 0.0331 | 0.0331 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | defocus_p_B | weak_recall | 0.6014 | 0.6014 | 0.0000 | 0.0000 | 0.0000 | False |
| M1-M3 @21 | defocus_p_B | matched_rmse_px | 1.3906 | 1.3906 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | defocus_p_B | strength_mae | 0.7933 | 0.7933 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | defocus_p_B | mass_ratio | 9.4527 | 9.4526 | 0.0001 | -0.0001 | 0.0003 | False |
| M1-M3 @21 | defocus_m_C | S | 0.0172 | 0.0172 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | defocus_m_C | S_d1 | 0.0042 | 0.0042 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | defocus_m_C | S_d4 | 0.0476 | 0.0476 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | defocus_m_C | S_root4 | 0.0203 | 0.0203 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | defocus_m_C | S_scaled | 0.0143 | 0.0143 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | defocus_m_C | recall | 0.5467 | 0.5470 | -0.0003 | -0.0006 | 0.0000 | False |
| M1-M3 @21 | defocus_m_C | precision | 0.0330 | 0.0331 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | defocus_m_C | weak_recall | 0.6013 | 0.6013 | 0.0000 | 0.0000 | 0.0000 | False |
| M1-M3 @21 | defocus_m_C | matched_rmse_px | 1.3922 | 1.3927 | -0.0004 | -0.0008 | 0.0000 | False |
| M1-M3 @21 | defocus_m_C | strength_mae | 0.7864 | 0.7862 | 0.0002 | -0.0000 | 0.0005 | False |
| M1-M3 @21 | defocus_m_C | mass_ratio | 9.4791 | 9.4793 | -0.0002 | -0.0006 | 0.0002 | False |
| M1-M3 @21 | astig_D | S | 0.0171 | 0.0171 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | astig_D | S_d1 | 0.0041 | 0.0041 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | astig_D | S_d4 | 0.0476 | 0.0476 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | astig_D | S_root4 | 0.0202 | 0.0202 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | astig_D | S_scaled | 0.0142 | 0.0142 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | astig_D | recall | 0.5501 | 0.5501 | 0.0000 | 0.0000 | 0.0000 | False |
| M1-M3 @21 | astig_D | precision | 0.0332 | 0.0332 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | astig_D | weak_recall | 0.6067 | 0.6067 | 0.0000 | 0.0000 | 0.0000 | False |
| M1-M3 @21 | astig_D | matched_rmse_px | 1.3973 | 1.3973 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | astig_D | strength_mae | 0.7898 | 0.7898 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | astig_D | mass_ratio | 9.4570 | 9.4571 | -0.0002 | -0.0009 | 0.0003 | False |
| M1-M3 @21 | alpha105_E | S | 0.0176 | 0.0176 | 0.0000 | 0.0000 | 0.0000 | True |
| M1-M3 @21 | alpha105_E | S_d1 | 0.0045 | 0.0045 | 0.0000 | 0.0000 | 0.0000 | True |
| M1-M3 @21 | alpha105_E | S_d4 | 0.0479 | 0.0479 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | alpha105_E | S_root4 | 0.0207 | 0.0207 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | alpha105_E | S_scaled | 0.0146 | 0.0146 | 0.0000 | 0.0000 | 0.0000 | True |
| M1-M3 @21 | alpha105_E | recall | 0.5515 | 0.5515 | 0.0000 | 0.0000 | 0.0000 | False |
| M1-M3 @21 | alpha105_E | precision | 0.0333 | 0.0333 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | alpha105_E | weak_recall | 0.6060 | 0.6060 | 0.0000 | 0.0000 | 0.0000 | False |
| M1-M3 @21 | alpha105_E | matched_rmse_px | 1.3856 | 1.3856 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | alpha105_E | strength_mae | 0.7912 | 0.7912 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | alpha105_E | mass_ratio | 9.4379 | 9.4381 | -0.0003 | -0.0007 | 0.0002 | False |
| M1-M4 @21 | physical | S | 0.0173 | 0.0173 | 0.0000 | 0.0000 | 0.0000 | True |
| M1-M4 @21 | physical | S_d1 | 0.0043 | 0.0043 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M4 @21 | physical | S_d4 | 0.0477 | 0.0477 | 0.0000 | 0.0000 | 0.0000 | True |
| M1-M4 @21 | physical | S_root4 | 0.0204 | 0.0204 | 0.0000 | 0.0000 | 0.0000 | True |
| M1-M4 @21 | physical | S_scaled | 0.0144 | 0.0144 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M4 @21 | physical | recall | 0.5495 | 0.5490 | 0.0005 | 0.0003 | 0.0008 | True |
| M1-M4 @21 | physical | precision | 0.0332 | 0.0332 | 0.0000 | 0.0000 | 0.0001 | True |
| M1-M4 @21 | physical | weak_recall | 0.6047 | 0.6050 | -0.0003 | -0.0011 | 0.0002 | False |
| M1-M4 @21 | physical | matched_rmse_px | 1.3915 | 1.3913 | 0.0001 | -0.0004 | 0.0006 | False |
| M1-M4 @21 | physical | strength_mae | 0.7903 | 0.7899 | 0.0004 | -0.0001 | 0.0008 | False |
| M1-M4 @21 | physical | mass_ratio | 9.4536 | 9.4537 | -0.0001 | -0.0016 | 0.0010 | False |
| M1-M4 @21 | clean | S | 0.0177 | 0.0177 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M4 @21 | clean | S_d1 | 0.0045 | 0.0045 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M4 @21 | clean | S_d4 | 0.0480 | 0.0480 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M4 @21 | clean | S_root4 | 0.0209 | 0.0209 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M4 @21 | clean | S_scaled | 0.0147 | 0.0147 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M4 @21 | clean | recall | 0.5514 | 0.5513 | 0.0001 | -0.0012 | 0.0014 | False |
| M1-M4 @21 | clean | precision | 0.0334 | 0.0334 | 0.0000 | -0.0001 | 0.0001 | False |
| M1-M4 @21 | clean | weak_recall | 0.6121 | 0.6114 | 0.0007 | 0.0000 | 0.0015 | False |
| M1-M4 @21 | clean | matched_rmse_px | 1.3810 | 1.3811 | -0.0000 | -0.0012 | 0.0008 | False |
| M1-M4 @21 | clean | strength_mae | 0.7902 | 0.7894 | 0.0008 | 0.0000 | 0.0017 | True |
| M1-M4 @21 | clean | mass_ratio | 9.4159 | 9.4139 | 0.0020 | -0.0008 | 0.0047 | False |
| M1-M4 @21 | nominal_counted | S | 0.0176 | 0.0176 | -0.0000 | -0.0001 | -0.0000 | True |
| M1-M4 @21 | nominal_counted | S_d1 | 0.0044 | 0.0045 | -0.0000 | -0.0001 | -0.0000 | True |
| M1-M4 @21 | nominal_counted | S_d4 | 0.0480 | 0.0480 | -0.0000 | -0.0001 | -0.0000 | True |
| M1-M4 @21 | nominal_counted | S_root4 | 0.0207 | 0.0208 | -0.0001 | -0.0001 | -0.0000 | True |
| M1-M4 @21 | nominal_counted | S_scaled | 0.0146 | 0.0147 | -0.0001 | -0.0001 | -0.0000 | True |
| M1-M4 @21 | nominal_counted | recall | 0.5499 | 0.5506 | -0.0007 | -0.0020 | 0.0003 | False |
| M1-M4 @21 | nominal_counted | precision | 0.0333 | 0.0333 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M4 @21 | nominal_counted | weak_recall | 0.6062 | 0.6062 | 0.0000 | 0.0000 | 0.0000 | False |
| M1-M4 @21 | nominal_counted | matched_rmse_px | 1.3839 | 1.3832 | 0.0007 | -0.0002 | 0.0014 | False |
| M1-M4 @21 | nominal_counted | strength_mae | 0.7966 | 0.7956 | 0.0010 | -0.0009 | 0.0026 | False |
| M1-M4 @21 | nominal_counted | mass_ratio | 9.4093 | 9.4099 | -0.0006 | -0.0020 | 0.0008 | False |
| M1-M4 @21 | defocus_p_B | S | 0.0173 | 0.0172 | 0.0001 | 0.0000 | 0.0001 | True |
| M1-M4 @21 | defocus_p_B | S_d1 | 0.0043 | 0.0043 | 0.0000 | 0.0000 | 0.0001 | True |
| M1-M4 @21 | defocus_p_B | S_d4 | 0.0477 | 0.0476 | 0.0001 | 0.0000 | 0.0001 | True |
| M1-M4 @21 | defocus_p_B | S_root4 | 0.0204 | 0.0203 | 0.0001 | 0.0000 | 0.0001 | True |
| M1-M4 @21 | defocus_p_B | S_scaled | 0.0143 | 0.0142 | 0.0001 | 0.0000 | 0.0001 | True |
| M1-M4 @21 | defocus_p_B | recall | 0.5470 | 0.5460 | 0.0010 | 0.0001 | 0.0019 | True |
| M1-M4 @21 | defocus_p_B | precision | 0.0331 | 0.0330 | 0.0001 | 0.0000 | 0.0001 | True |
| M1-M4 @21 | defocus_p_B | weak_recall | 0.6014 | 0.6022 | -0.0008 | -0.0016 | 0.0000 | False |
| M1-M4 @21 | defocus_p_B | matched_rmse_px | 1.3906 | 1.3915 | -0.0009 | -0.0020 | -0.0001 | True |
| M1-M4 @21 | defocus_p_B | strength_mae | 0.7933 | 0.7920 | 0.0013 | -0.0007 | 0.0037 | False |
| M1-M4 @21 | defocus_p_B | mass_ratio | 9.4527 | 9.4532 | -0.0005 | -0.0040 | 0.0021 | False |
| M1-M4 @21 | defocus_m_C | S | 0.0172 | 0.0172 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M4 @21 | defocus_m_C | S_d1 | 0.0042 | 0.0042 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M4 @21 | defocus_m_C | S_d4 | 0.0476 | 0.0476 | 0.0000 | 0.0000 | 0.0000 | True |
| M1-M4 @21 | defocus_m_C | S_root4 | 0.0203 | 0.0203 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M4 @21 | defocus_m_C | S_scaled | 0.0143 | 0.0143 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M4 @21 | defocus_m_C | recall | 0.5467 | 0.5465 | 0.0002 | 0.0000 | 0.0005 | False |
| M1-M4 @21 | defocus_m_C | precision | 0.0330 | 0.0330 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M4 @21 | defocus_m_C | weak_recall | 0.6013 | 0.6023 | -0.0009 | -0.0019 | 0.0000 | False |
| M1-M4 @21 | defocus_m_C | matched_rmse_px | 1.3922 | 1.3917 | 0.0006 | -0.0002 | 0.0013 | False |
| M1-M4 @21 | defocus_m_C | strength_mae | 0.7864 | 0.7846 | 0.0018 | 0.0001 | 0.0033 | True |
| M1-M4 @21 | defocus_m_C | mass_ratio | 9.4791 | 9.4783 | 0.0008 | -0.0007 | 0.0021 | False |
| M1-M4 @21 | astig_D | S | 0.0171 | 0.0171 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M4 @21 | astig_D | S_d1 | 0.0041 | 0.0042 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M4 @21 | astig_D | S_d4 | 0.0476 | 0.0476 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M4 @21 | astig_D | S_root4 | 0.0202 | 0.0202 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M4 @21 | astig_D | S_scaled | 0.0142 | 0.0142 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M4 @21 | astig_D | recall | 0.5501 | 0.5502 | -0.0000 | -0.0009 | 0.0005 | False |
| M1-M4 @21 | astig_D | precision | 0.0332 | 0.0332 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M4 @21 | astig_D | weak_recall | 0.6067 | 0.6076 | -0.0009 | -0.0026 | 0.0000 | False |
| M1-M4 @21 | astig_D | matched_rmse_px | 1.3973 | 1.3972 | 0.0001 | -0.0012 | 0.0017 | False |
| M1-M4 @21 | astig_D | strength_mae | 0.7898 | 0.7898 | 0.0000 | -0.0006 | 0.0008 | False |
| M1-M4 @21 | astig_D | mass_ratio | 9.4570 | 9.4571 | -0.0001 | -0.0023 | 0.0013 | False |
| M1-M4 @21 | alpha105_E | S | 0.0176 | 0.0176 | 0.0000 | 0.0000 | 0.0001 | True |
| M1-M4 @21 | alpha105_E | S_d1 | 0.0045 | 0.0045 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M4 @21 | alpha105_E | S_d4 | 0.0479 | 0.0478 | 0.0001 | 0.0000 | 0.0001 | True |
| M1-M4 @21 | alpha105_E | S_root4 | 0.0207 | 0.0207 | 0.0000 | 0.0000 | 0.0001 | True |
| M1-M4 @21 | alpha105_E | S_scaled | 0.0146 | 0.0146 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M4 @21 | alpha105_E | recall | 0.5515 | 0.5505 | 0.0011 | 0.0005 | 0.0017 | True |
| M1-M4 @21 | alpha105_E | precision | 0.0333 | 0.0333 | 0.0001 | 0.0000 | 0.0001 | True |
| M1-M4 @21 | alpha105_E | weak_recall | 0.6060 | 0.6052 | 0.0008 | 0.0000 | 0.0016 | False |
| M1-M4 @21 | alpha105_E | matched_rmse_px | 1.3856 | 1.3852 | 0.0004 | -0.0003 | 0.0010 | False |
| M1-M4 @21 | alpha105_E | strength_mae | 0.7912 | 0.7916 | -0.0005 | -0.0013 | 0.0003 | False |
| M1-M4 @21 | alpha105_E | mass_ratio | 9.4379 | 9.4383 | -0.0004 | -0.0026 | 0.0020 | False |
| M1-M0 @7 | physical | S | 0.0178 | 0.0178 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | physical | S_d1 | 0.0046 | 0.0046 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | physical | S_d4 | 0.0494 | 0.0494 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | physical | S_root4 | 0.0207 | 0.0207 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | physical | S_scaled | 0.0151 | 0.0151 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | physical | recall | 0.5375 | 0.5379 | -0.0004 | -0.0008 | 0.0000 | False |
| M1-M0 @7 | physical | precision | 0.0332 | 0.0333 | -0.0000 | -0.0000 | -0.0000 | True |
| M1-M0 @7 | physical | weak_recall | 0.5348 | 0.5351 | -0.0004 | -0.0009 | 0.0004 | False |
| M1-M0 @7 | physical | matched_rmse_px | 1.3849 | 1.3854 | -0.0005 | -0.0009 | -0.0001 | True |
| M1-M0 @7 | physical | strength_mae | 0.8334 | 0.8332 | 0.0002 | -0.0002 | 0.0006 | False |
| M1-M0 @7 | physical | mass_ratio | 9.1990 | 9.1985 | 0.0005 | -0.0001 | 0.0013 | False |
| M1-M0 @7 | clean | S | 0.0180 | 0.0180 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | clean | S_d1 | 0.0046 | 0.0046 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | clean | S_d4 | 0.0497 | 0.0497 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | clean | S_root4 | 0.0209 | 0.0209 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | clean | S_scaled | 0.0152 | 0.0152 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | clean | recall | 0.5326 | 0.5328 | -0.0002 | -0.0006 | 0.0003 | False |
| M1-M0 @7 | clean | precision | 0.0333 | 0.0333 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | clean | weak_recall | 0.5240 | 0.5232 | 0.0008 | 0.0001 | 0.0014 | True |
| M1-M0 @7 | clean | matched_rmse_px | 1.3815 | 1.3815 | 0.0000 | -0.0008 | 0.0007 | False |
| M1-M0 @7 | clean | strength_mae | 0.8469 | 0.8481 | -0.0012 | -0.0019 | -0.0003 | True |
| M1-M0 @7 | clean | mass_ratio | 9.0713 | 9.0710 | 0.0003 | -0.0012 | 0.0020 | False |
| M1-M0 @7 | nominal_counted | S | 0.0180 | 0.0180 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | nominal_counted | S_d1 | 0.0046 | 0.0046 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | nominal_counted | S_d4 | 0.0496 | 0.0496 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | nominal_counted | S_root4 | 0.0209 | 0.0209 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | nominal_counted | S_scaled | 0.0152 | 0.0152 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | nominal_counted | recall | 0.5346 | 0.5346 | -0.0000 | -0.0010 | 0.0009 | False |
| M1-M0 @7 | nominal_counted | precision | 0.0333 | 0.0333 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M0 @7 | nominal_counted | weak_recall | 0.5279 | 0.5284 | -0.0006 | -0.0020 | 0.0005 | False |
| M1-M0 @7 | nominal_counted | matched_rmse_px | 1.3798 | 1.3803 | -0.0005 | -0.0013 | 0.0002 | False |
| M1-M0 @7 | nominal_counted | strength_mae | 0.8428 | 0.8428 | 0.0001 | -0.0002 | 0.0004 | False |
| M1-M0 @7 | nominal_counted | mass_ratio | 9.1134 | 9.1121 | 0.0013 | 0.0003 | 0.0022 | True |
| M1-M0 @7 | defocus_p_B | S | 0.0178 | 0.0178 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | defocus_p_B | S_d1 | 0.0046 | 0.0046 | -0.0000 | -0.0000 | -0.0000 | True |
| M1-M0 @7 | defocus_p_B | S_d4 | 0.0493 | 0.0493 | -0.0000 | -0.0000 | -0.0000 | True |
| M1-M0 @7 | defocus_p_B | S_root4 | 0.0206 | 0.0207 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | defocus_p_B | S_scaled | 0.0150 | 0.0150 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | defocus_p_B | recall | 0.5358 | 0.5356 | 0.0001 | -0.0002 | 0.0006 | False |
| M1-M0 @7 | defocus_p_B | precision | 0.0331 | 0.0331 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | defocus_p_B | weak_recall | 0.5313 | 0.5314 | -0.0001 | -0.0011 | 0.0007 | False |
| M1-M0 @7 | defocus_p_B | matched_rmse_px | 1.3839 | 1.3835 | 0.0004 | -0.0001 | 0.0009 | False |
| M1-M0 @7 | defocus_p_B | strength_mae | 0.8304 | 0.8303 | 0.0001 | -0.0007 | 0.0012 | False |
| M1-M0 @7 | defocus_p_B | mass_ratio | 9.2334 | 9.2320 | 0.0014 | -0.0004 | 0.0029 | False |
| M1-M0 @7 | defocus_m_C | S | 0.0178 | 0.0179 | -0.0000 | -0.0001 | -0.0000 | True |
| M1-M0 @7 | defocus_m_C | S_d1 | 0.0046 | 0.0046 | -0.0000 | -0.0000 | -0.0000 | True |
| M1-M0 @7 | defocus_m_C | S_d4 | 0.0492 | 0.0493 | -0.0000 | -0.0001 | -0.0000 | True |
| M1-M0 @7 | defocus_m_C | S_root4 | 0.0207 | 0.0207 | -0.0000 | -0.0001 | -0.0000 | True |
| M1-M0 @7 | defocus_m_C | S_scaled | 0.0150 | 0.0151 | -0.0000 | -0.0001 | -0.0000 | True |
| M1-M0 @7 | defocus_m_C | recall | 0.5429 | 0.5433 | -0.0005 | -0.0009 | 0.0001 | False |
| M1-M0 @7 | defocus_m_C | precision | 0.0333 | 0.0334 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M0 @7 | defocus_m_C | weak_recall | 0.5404 | 0.5403 | 0.0001 | -0.0011 | 0.0020 | False |
| M1-M0 @7 | defocus_m_C | matched_rmse_px | 1.3877 | 1.3874 | 0.0003 | -0.0007 | 0.0013 | False |
| M1-M0 @7 | defocus_m_C | strength_mae | 0.8305 | 0.8297 | 0.0008 | -0.0000 | 0.0016 | False |
| M1-M0 @7 | defocus_m_C | mass_ratio | 9.2918 | 9.2911 | 0.0007 | -0.0011 | 0.0029 | False |
| M1-M0 @7 | astig_D | S | 0.0178 | 0.0178 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | astig_D | S_d1 | 0.0046 | 0.0046 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | astig_D | S_d4 | 0.0493 | 0.0493 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | astig_D | S_root4 | 0.0207 | 0.0207 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | astig_D | S_scaled | 0.0150 | 0.0150 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | astig_D | recall | 0.5379 | 0.5384 | -0.0005 | -0.0015 | 0.0004 | False |
| M1-M0 @7 | astig_D | precision | 0.0332 | 0.0332 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M0 @7 | astig_D | weak_recall | 0.5383 | 0.5392 | -0.0008 | -0.0029 | 0.0010 | False |
| M1-M0 @7 | astig_D | matched_rmse_px | 1.3866 | 1.3869 | -0.0002 | -0.0007 | 0.0004 | False |
| M1-M0 @7 | astig_D | strength_mae | 0.8330 | 0.8323 | 0.0007 | 0.0003 | 0.0011 | True |
| M1-M0 @7 | astig_D | mass_ratio | 9.2089 | 9.2087 | 0.0002 | -0.0015 | 0.0019 | False |
| M1-M0 @7 | alpha105_E | S | 0.0179 | 0.0179 | 0.0000 | 0.0000 | 0.0000 | True |
| M1-M0 @7 | alpha105_E | S_d1 | 0.0046 | 0.0046 | 0.0000 | 0.0000 | 0.0000 | True |
| M1-M0 @7 | alpha105_E | S_d4 | 0.0496 | 0.0496 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | alpha105_E | S_root4 | 0.0208 | 0.0208 | 0.0000 | 0.0000 | 0.0000 | True |
| M1-M0 @7 | alpha105_E | S_scaled | 0.0152 | 0.0152 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | alpha105_E | recall | 0.5354 | 0.5359 | -0.0005 | -0.0009 | -0.0001 | True |
| M1-M0 @7 | alpha105_E | precision | 0.0333 | 0.0333 | -0.0000 | -0.0001 | -0.0000 | True |
| M1-M0 @7 | alpha105_E | weak_recall | 0.5301 | 0.5304 | -0.0003 | -0.0012 | 0.0006 | False |
| M1-M0 @7 | alpha105_E | matched_rmse_px | 1.3823 | 1.3839 | -0.0017 | -0.0024 | -0.0006 | True |
| M1-M0 @7 | alpha105_E | strength_mae | 0.8368 | 0.8373 | -0.0006 | -0.0020 | 0.0005 | False |
| M1-M0 @7 | alpha105_E | mass_ratio | 9.1256 | 9.1252 | 0.0004 | -0.0001 | 0.0009 | False |
| M1@7 - M0@21 | physical | S | 0.0178 | 0.0173 | 0.0005 | -0.0002 | 0.0015 | False |
| M1@7 - M0@21 | physical | S_d1 | 0.0046 | 0.0043 | 0.0003 | 0.0000 | 0.0007 | True |
| M1@7 - M0@21 | physical | S_d4 | 0.0494 | 0.0477 | 0.0017 | 0.0009 | 0.0027 | True |
| M1@7 - M0@21 | physical | S_root4 | 0.0207 | 0.0204 | 0.0003 | -0.0006 | 0.0015 | False |
| M1@7 - M0@21 | physical | S_scaled | 0.0151 | 0.0144 | 0.0007 | 0.0000 | 0.0017 | True |
| M1@7 - M0@21 | physical | recall | 0.5375 | 0.5494 | -0.0119 | -0.0390 | 0.0143 | False |
| M1@7 - M0@21 | physical | precision | 0.0332 | 0.0332 | 0.0001 | -0.0016 | 0.0019 | False |
| M1@7 - M0@21 | physical | weak_recall | 0.5348 | 0.6052 | -0.0704 | -0.0918 | -0.0384 | True |
| M1@7 - M0@21 | physical | matched_rmse_px | 1.3849 | 1.3917 | -0.0068 | -0.0271 | 0.0097 | False |
| M1@7 - M0@21 | physical | strength_mae | 0.8334 | 0.7897 | 0.0437 | 0.0162 | 0.0832 | True |
| M1@7 - M0@21 | physical | mass_ratio | 9.1990 | 9.4564 | -0.2573 | -0.3820 | -0.1451 | True |
| M1@7 - M0@21 | clean | S | 0.0180 | 0.0177 | 0.0002 | -0.0005 | 0.0013 | False |
| M1@7 - M0@21 | clean | S_d1 | 0.0046 | 0.0045 | 0.0001 | -0.0002 | 0.0007 | False |
| M1@7 - M0@21 | clean | S_d4 | 0.0497 | 0.0480 | 0.0017 | 0.0008 | 0.0027 | True |
| M1@7 - M0@21 | clean | S_root4 | 0.0209 | 0.0209 | -0.0000 | -0.0010 | 0.0012 | False |
| M1@7 - M0@21 | clean | S_scaled | 0.0152 | 0.0147 | 0.0005 | -0.0002 | 0.0015 | False |
| M1@7 - M0@21 | clean | recall | 0.5326 | 0.5528 | -0.0202 | -0.0511 | 0.0043 | False |
| M1@7 - M0@21 | clean | precision | 0.0333 | 0.0335 | -0.0001 | -0.0019 | 0.0017 | False |
| M1@7 - M0@21 | clean | weak_recall | 0.5240 | 0.6121 | -0.0881 | -0.1202 | -0.0543 | True |
| M1@7 - M0@21 | clean | matched_rmse_px | 1.3815 | 1.3815 | -0.0001 | -0.0188 | 0.0141 | False |
| M1@7 - M0@21 | clean | strength_mae | 0.8469 | 0.7900 | 0.0569 | 0.0345 | 0.0835 | True |
| M1@7 - M0@21 | clean | mass_ratio | 9.0713 | 9.4198 | -0.3484 | -0.4680 | -0.2389 | True |
| M1@7 - M0@21 | nominal_counted | S | 0.0180 | 0.0176 | 0.0004 | -0.0003 | 0.0014 | False |
| M1@7 - M0@21 | nominal_counted | S_d1 | 0.0046 | 0.0044 | 0.0002 | -0.0002 | 0.0007 | False |
| M1@7 - M0@21 | nominal_counted | S_d4 | 0.0496 | 0.0479 | 0.0017 | 0.0008 | 0.0027 | True |
| M1@7 - M0@21 | nominal_counted | S_root4 | 0.0209 | 0.0207 | 0.0002 | -0.0008 | 0.0014 | False |
| M1@7 - M0@21 | nominal_counted | S_scaled | 0.0152 | 0.0146 | 0.0006 | -0.0001 | 0.0016 | False |
| M1@7 - M0@21 | nominal_counted | recall | 0.5346 | 0.5507 | -0.0162 | -0.0453 | 0.0093 | False |
| M1@7 - M0@21 | nominal_counted | precision | 0.0333 | 0.0333 | -0.0001 | -0.0018 | 0.0019 | False |
| M1@7 - M0@21 | nominal_counted | weak_recall | 0.5279 | 0.6070 | -0.0792 | -0.1133 | -0.0456 | True |
| M1@7 - M0@21 | nominal_counted | matched_rmse_px | 1.3798 | 1.3847 | -0.0049 | -0.0221 | 0.0107 | False |
| M1@7 - M0@21 | nominal_counted | strength_mae | 0.8428 | 0.7921 | 0.0507 | 0.0333 | 0.0717 | True |
| M1@7 - M0@21 | nominal_counted | mass_ratio | 9.1134 | 9.4133 | -0.2999 | -0.4158 | -0.1922 | True |
| M1@7 - M0@21 | defocus_p_B | S | 0.0178 | 0.0172 | 0.0005 | -0.0003 | 0.0016 | False |
| M1@7 - M0@21 | defocus_p_B | S_d1 | 0.0046 | 0.0043 | 0.0003 | -0.0001 | 0.0008 | False |
| M1@7 - M0@21 | defocus_p_B | S_d4 | 0.0493 | 0.0477 | 0.0016 | 0.0007 | 0.0026 | True |
| M1@7 - M0@21 | defocus_p_B | S_root4 | 0.0206 | 0.0204 | 0.0003 | -0.0007 | 0.0016 | False |
| M1@7 - M0@21 | defocus_p_B | S_scaled | 0.0150 | 0.0143 | 0.0007 | 0.0000 | 0.0017 | True |
| M1@7 - M0@21 | defocus_p_B | recall | 0.5358 | 0.5469 | -0.0111 | -0.0379 | 0.0179 | False |
| M1@7 - M0@21 | defocus_p_B | precision | 0.0331 | 0.0331 | 0.0000 | -0.0019 | 0.0019 | False |
| M1@7 - M0@21 | defocus_p_B | weak_recall | 0.5313 | 0.6023 | -0.0710 | -0.0951 | -0.0362 | True |
| M1@7 - M0@21 | defocus_p_B | matched_rmse_px | 1.3839 | 1.3916 | -0.0077 | -0.0311 | 0.0119 | False |
| M1@7 - M0@21 | defocus_p_B | strength_mae | 0.8304 | 0.7920 | 0.0384 | 0.0166 | 0.0704 | True |
| M1@7 - M0@21 | defocus_p_B | mass_ratio | 9.2334 | 9.4540 | -0.2206 | -0.3454 | -0.1012 | True |
| M1@7 - M0@21 | defocus_m_C | S | 0.0178 | 0.0172 | 0.0006 | -0.0000 | 0.0014 | False |
| M1@7 - M0@21 | defocus_m_C | S_d1 | 0.0046 | 0.0043 | 0.0003 | 0.0000 | 0.0007 | True |
| M1@7 - M0@21 | defocus_m_C | S_d4 | 0.0492 | 0.0476 | 0.0016 | 0.0008 | 0.0024 | True |
| M1@7 - M0@21 | defocus_m_C | S_root4 | 0.0207 | 0.0203 | 0.0004 | -0.0004 | 0.0014 | False |
| M1@7 - M0@21 | defocus_m_C | S_scaled | 0.0150 | 0.0143 | 0.0007 | 0.0002 | 0.0016 | True |
| M1@7 - M0@21 | defocus_m_C | recall | 0.5429 | 0.5473 | -0.0044 | -0.0333 | 0.0211 | False |
| M1@7 - M0@21 | defocus_m_C | precision | 0.0333 | 0.0331 | 0.0003 | -0.0016 | 0.0020 | False |
| M1@7 - M0@21 | defocus_m_C | weak_recall | 0.5404 | 0.6016 | -0.0611 | -0.0883 | -0.0317 | True |
| M1@7 - M0@21 | defocus_m_C | matched_rmse_px | 1.3877 | 1.3916 | -0.0039 | -0.0252 | 0.0139 | False |
| M1@7 - M0@21 | defocus_m_C | strength_mae | 0.8305 | 0.7858 | 0.0447 | 0.0193 | 0.0826 | True |
| M1@7 - M0@21 | defocus_m_C | mass_ratio | 9.2918 | 9.4808 | -0.1889 | -0.3034 | -0.0715 | True |
| M1@7 - M0@21 | astig_D | S | 0.0178 | 0.0171 | 0.0007 | -0.0000 | 0.0017 | False |
| M1@7 - M0@21 | astig_D | S_d1 | 0.0046 | 0.0041 | 0.0004 | 0.0002 | 0.0008 | True |
| M1@7 - M0@21 | astig_D | S_d4 | 0.0493 | 0.0476 | 0.0017 | 0.0009 | 0.0027 | True |
| M1@7 - M0@21 | astig_D | S_root4 | 0.0207 | 0.0202 | 0.0004 | -0.0004 | 0.0016 | False |
| M1@7 - M0@21 | astig_D | S_scaled | 0.0150 | 0.0142 | 0.0008 | 0.0002 | 0.0018 | True |
| M1@7 - M0@21 | astig_D | recall | 0.5379 | 0.5501 | -0.0122 | -0.0384 | 0.0124 | False |
| M1@7 - M0@21 | astig_D | precision | 0.0332 | 0.0332 | 0.0000 | -0.0015 | 0.0018 | False |
| M1@7 - M0@21 | astig_D | weak_recall | 0.5383 | 0.6076 | -0.0692 | -0.0932 | -0.0373 | True |
| M1@7 - M0@21 | astig_D | matched_rmse_px | 1.3866 | 1.3972 | -0.0106 | -0.0312 | 0.0065 | False |
| M1@7 - M0@21 | astig_D | strength_mae | 0.8330 | 0.7884 | 0.0446 | -0.0022 | 0.1028 | False |
| M1@7 - M0@21 | astig_D | mass_ratio | 9.2089 | 9.4605 | -0.2516 | -0.3708 | -0.1345 | True |
| M1@7 - M0@21 | alpha105_E | S | 0.0179 | 0.0175 | 0.0004 | -0.0003 | 0.0014 | False |
| M1@7 - M0@21 | alpha105_E | S_d1 | 0.0046 | 0.0045 | 0.0002 | -0.0002 | 0.0006 | False |
| M1@7 - M0@21 | alpha105_E | S_d4 | 0.0496 | 0.0478 | 0.0018 | 0.0009 | 0.0029 | True |
| M1@7 - M0@21 | alpha105_E | S_root4 | 0.0208 | 0.0207 | 0.0001 | -0.0008 | 0.0014 | False |
| M1@7 - M0@21 | alpha105_E | S_scaled | 0.0152 | 0.0146 | 0.0006 | -0.0001 | 0.0016 | False |
| M1@7 - M0@21 | alpha105_E | recall | 0.5354 | 0.5511 | -0.0157 | -0.0440 | 0.0113 | False |
| M1@7 - M0@21 | alpha105_E | precision | 0.0333 | 0.0333 | 0.0000 | -0.0018 | 0.0020 | False |
| M1@7 - M0@21 | alpha105_E | weak_recall | 0.5301 | 0.6061 | -0.0759 | -0.1038 | -0.0451 | True |
| M1@7 - M0@21 | alpha105_E | matched_rmse_px | 1.3823 | 1.3864 | -0.0041 | -0.0231 | 0.0114 | False |
| M1@7 - M0@21 | alpha105_E | strength_mae | 0.8368 | 0.7919 | 0.0449 | 0.0251 | 0.0713 | True |
| M1@7 - M0@21 | alpha105_E | mass_ratio | 9.1256 | 9.4413 | -0.3156 | -0.4423 | -0.1937 | True |

### Ranked metrics (IR-AP, AP, final recall)

| contrast | condition | endpoint | a | b | delta | lo | hi | resolved |
|---|---|---|---|---|---|---|---|---|
| M1-M0 @21 | physical | irap | 0.0199 | 0.0199 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @21 | physical | ap | 0.0215 | 0.0215 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @21 | physical | final_recall | 0.5720 | 0.5720 | -0.0000 | -0.0003 | 0.0003 | False |
| M1-M0 @21 | clean | irap | 0.0195 | 0.0196 | -0.0001 | -0.0001 | -0.0000 | True |
| M1-M0 @21 | clean | ap | 0.0212 | 0.0212 | -0.0001 | -0.0001 | -0.0000 | True |
| M1-M0 @21 | clean | final_recall | 0.5712 | 0.5725 | -0.0013 | -0.0024 | -0.0005 | True |
| M1-M0 @21 | nominal_counted | irap | 0.0197 | 0.0197 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M0 @21 | nominal_counted | ap | 0.0212 | 0.0213 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M0 @21 | nominal_counted | final_recall | 0.5718 | 0.5728 | -0.0010 | -0.0018 | -0.0002 | True |
| M1-M0 @21 | defocus_p_B | irap | 0.0197 | 0.0198 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M0 @21 | defocus_p_B | ap | 0.0213 | 0.0213 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M0 @21 | defocus_p_B | final_recall | 0.5697 | 0.5700 | -0.0003 | -0.0011 | 0.0006 | False |
| M1-M0 @21 | defocus_m_C | irap | 0.0199 | 0.0199 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M0 @21 | defocus_m_C | ap | 0.0215 | 0.0215 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @21 | defocus_m_C | final_recall | 0.5715 | 0.5720 | -0.0005 | -0.0012 | 0.0000 | False |
| M1-M0 @21 | astig_D | irap | 0.0203 | 0.0203 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M0 @21 | astig_D | ap | 0.0220 | 0.0219 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @21 | astig_D | final_recall | 0.5728 | 0.5728 | 0.0000 | -0.0008 | 0.0005 | False |
| M1-M0 @21 | alpha105_E | irap | 0.0197 | 0.0197 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M0 @21 | alpha105_E | ap | 0.0213 | 0.0213 | -0.0000 | -0.0001 | 0.0001 | False |
| M1-M0 @21 | alpha105_E | final_recall | 0.5725 | 0.5723 | 0.0003 | -0.0006 | 0.0013 | False |
| M1-M2 @21 | physical | irap | 0.0199 | 0.0199 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M2 @21 | physical | ap | 0.0215 | 0.0215 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M2 @21 | physical | final_recall | 0.5720 | 0.5720 | -0.0000 | -0.0003 | 0.0002 | False |
| M1-M2 @21 | clean | irap | 0.0195 | 0.0196 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M2 @21 | clean | ap | 0.0212 | 0.0212 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M2 @21 | clean | final_recall | 0.5712 | 0.5720 | -0.0008 | -0.0019 | 0.0002 | False |
| M1-M2 @21 | nominal_counted | irap | 0.0197 | 0.0197 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M2 @21 | nominal_counted | ap | 0.0212 | 0.0212 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M2 @21 | nominal_counted | final_recall | 0.5718 | 0.5720 | -0.0003 | -0.0008 | 0.0005 | False |
| M1-M2 @21 | defocus_p_B | irap | 0.0197 | 0.0198 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M2 @21 | defocus_p_B | ap | 0.0213 | 0.0213 | -0.0000 | -0.0001 | -0.0000 | True |
| M1-M2 @21 | defocus_p_B | final_recall | 0.5697 | 0.5700 | -0.0003 | -0.0006 | 0.0000 | False |
| M1-M2 @21 | defocus_m_C | irap | 0.0199 | 0.0199 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M2 @21 | defocus_m_C | ap | 0.0215 | 0.0215 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M2 @21 | defocus_m_C | final_recall | 0.5715 | 0.5715 | 0.0000 | -0.0005 | 0.0006 | False |
| M1-M2 @21 | astig_D | irap | 0.0203 | 0.0203 | 0.0000 | 0.0000 | 0.0000 | True |
| M1-M2 @21 | astig_D | ap | 0.0220 | 0.0220 | 0.0000 | 0.0000 | 0.0000 | True |
| M1-M2 @21 | astig_D | final_recall | 0.5728 | 0.5728 | 0.0000 | 0.0000 | 0.0000 | False |
| M1-M2 @21 | alpha105_E | irap | 0.0197 | 0.0197 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M2 @21 | alpha105_E | ap | 0.0213 | 0.0213 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M2 @21 | alpha105_E | final_recall | 0.5725 | 0.5725 | 0.0000 | -0.0007 | 0.0008 | False |
| M1-M3 @21 | physical | irap | 0.0199 | 0.0199 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | physical | ap | 0.0215 | 0.0215 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | physical | final_recall | 0.5720 | 0.5720 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M3 @21 | clean | irap | 0.0195 | 0.0195 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | clean | ap | 0.0212 | 0.0212 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | clean | final_recall | 0.5712 | 0.5712 | 0.0000 | 0.0000 | 0.0000 | False |
| M1-M3 @21 | nominal_counted | irap | 0.0197 | 0.0197 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | nominal_counted | ap | 0.0212 | 0.0212 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | nominal_counted | final_recall | 0.5718 | 0.5718 | 0.0000 | 0.0000 | 0.0000 | False |
| M1-M3 @21 | defocus_p_B | irap | 0.0197 | 0.0197 | -0.0000 | -0.0000 | -0.0000 | True |
| M1-M3 @21 | defocus_p_B | ap | 0.0213 | 0.0213 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | defocus_p_B | final_recall | 0.5697 | 0.5697 | 0.0000 | 0.0000 | 0.0000 | False |
| M1-M3 @21 | defocus_m_C | irap | 0.0199 | 0.0199 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | defocus_m_C | ap | 0.0215 | 0.0215 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | defocus_m_C | final_recall | 0.5715 | 0.5718 | -0.0003 | -0.0006 | 0.0000 | False |
| M1-M3 @21 | astig_D | irap | 0.0203 | 0.0203 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | astig_D | ap | 0.0220 | 0.0220 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | astig_D | final_recall | 0.5728 | 0.5728 | 0.0000 | 0.0000 | 0.0000 | False |
| M1-M3 @21 | alpha105_E | irap | 0.0197 | 0.0197 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | alpha105_E | ap | 0.0213 | 0.0213 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | alpha105_E | final_recall | 0.5725 | 0.5725 | 0.0000 | 0.0000 | 0.0000 | False |
| M1-M4 @21 | physical | irap | 0.0199 | 0.0199 | 0.0000 | 0.0000 | 0.0000 | True |
| M1-M4 @21 | physical | ap | 0.0215 | 0.0215 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M4 @21 | physical | final_recall | 0.5720 | 0.5714 | 0.0006 | 0.0002 | 0.0008 | True |
| M1-M4 @21 | clean | irap | 0.0195 | 0.0195 | 0.0000 | -0.0001 | 0.0001 | False |
| M1-M4 @21 | clean | ap | 0.0212 | 0.0212 | -0.0000 | -0.0001 | 0.0001 | False |
| M1-M4 @21 | clean | final_recall | 0.5712 | 0.5710 | 0.0003 | -0.0010 | 0.0014 | False |
| M1-M4 @21 | nominal_counted | irap | 0.0197 | 0.0197 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M4 @21 | nominal_counted | ap | 0.0212 | 0.0213 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M4 @21 | nominal_counted | final_recall | 0.5718 | 0.5723 | -0.0005 | -0.0014 | 0.0003 | False |
| M1-M4 @21 | defocus_p_B | irap | 0.0197 | 0.0197 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M4 @21 | defocus_p_B | ap | 0.0213 | 0.0213 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M4 @21 | defocus_p_B | final_recall | 0.5697 | 0.5687 | 0.0010 | 0.0003 | 0.0019 | True |
| M1-M4 @21 | defocus_m_C | irap | 0.0199 | 0.0198 | 0.0000 | 0.0000 | 0.0001 | True |
| M1-M4 @21 | defocus_m_C | ap | 0.0215 | 0.0215 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M4 @21 | defocus_m_C | final_recall | 0.5715 | 0.5712 | 0.0003 | 0.0000 | 0.0006 | False |
| M1-M4 @21 | astig_D | irap | 0.0203 | 0.0203 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M4 @21 | astig_D | ap | 0.0220 | 0.0220 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M4 @21 | astig_D | final_recall | 0.5728 | 0.5728 | 0.0000 | -0.0008 | 0.0005 | False |
| M1-M4 @21 | alpha105_E | irap | 0.0197 | 0.0197 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M4 @21 | alpha105_E | ap | 0.0213 | 0.0212 | 0.0000 | 0.0000 | 0.0001 | True |
| M1-M4 @21 | alpha105_E | final_recall | 0.5725 | 0.5715 | 0.0010 | 0.0001 | 0.0017 | True |
| M1-M0 @7 | physical | irap | 0.0198 | 0.0199 | -0.0000 | -0.0000 | -0.0000 | True |
| M1-M0 @7 | physical | ap | 0.0201 | 0.0201 | -0.0000 | -0.0000 | -0.0000 | True |
| M1-M0 @7 | physical | final_recall | 0.5483 | 0.5487 | -0.0004 | -0.0007 | 0.0000 | False |
| M1-M0 @7 | clean | irap | 0.0198 | 0.0198 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M0 @7 | clean | ap | 0.0198 | 0.0198 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | clean | final_recall | 0.5447 | 0.5450 | -0.0003 | -0.0009 | 0.0003 | False |
| M1-M0 @7 | nominal_counted | irap | 0.0198 | 0.0198 | 0.0000 | -0.0001 | 0.0001 | False |
| M1-M0 @7 | nominal_counted | ap | 0.0199 | 0.0199 | -0.0000 | -0.0001 | 0.0001 | False |
| M1-M0 @7 | nominal_counted | final_recall | 0.5456 | 0.5459 | -0.0003 | -0.0017 | 0.0010 | False |
| M1-M0 @7 | defocus_p_B | irap | 0.0198 | 0.0198 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | defocus_p_B | ap | 0.0201 | 0.0201 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | defocus_p_B | final_recall | 0.5471 | 0.5472 | -0.0001 | -0.0004 | 0.0003 | False |
| M1-M0 @7 | defocus_m_C | irap | 0.0201 | 0.0201 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | defocus_m_C | ap | 0.0204 | 0.0204 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | defocus_m_C | final_recall | 0.5533 | 0.5537 | -0.0003 | -0.0007 | -0.0001 | True |
| M1-M0 @7 | astig_D | irap | 0.0198 | 0.0198 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | astig_D | ap | 0.0202 | 0.0202 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M0 @7 | astig_D | final_recall | 0.5481 | 0.5486 | -0.0005 | -0.0014 | 0.0004 | False |
| M1-M0 @7 | alpha105_E | irap | 0.0197 | 0.0198 | -0.0001 | -0.0001 | -0.0000 | True |
| M1-M0 @7 | alpha105_E | ap | 0.0199 | 0.0199 | -0.0000 | -0.0001 | -0.0000 | True |
| M1-M0 @7 | alpha105_E | final_recall | 0.5466 | 0.5471 | -0.0005 | -0.0009 | 0.0001 | False |
| M1@7 - M0@21 | physical | irap | 0.0198 | 0.0199 | -0.0001 | -0.0016 | 0.0011 | False |
| M1@7 - M0@21 | physical | ap | 0.0201 | 0.0215 | -0.0015 | -0.0030 | -0.0003 | True |
| M1@7 - M0@21 | physical | final_recall | 0.5483 | 0.5720 | -0.0237 | -0.0494 | 0.0000 | False |
| M1@7 - M0@21 | clean | irap | 0.0198 | 0.0196 | 0.0002 | -0.0009 | 0.0010 | False |
| M1@7 - M0@21 | clean | ap | 0.0198 | 0.0212 | -0.0014 | -0.0027 | -0.0006 | True |
| M1@7 - M0@21 | clean | final_recall | 0.5447 | 0.5725 | -0.0278 | -0.0575 | -0.0030 | True |
| M1@7 - M0@21 | nominal_counted | irap | 0.0198 | 0.0197 | 0.0002 | -0.0009 | 0.0009 | False |
| M1@7 - M0@21 | nominal_counted | ap | 0.0199 | 0.0213 | -0.0014 | -0.0027 | -0.0006 | True |
| M1@7 - M0@21 | nominal_counted | final_recall | 0.5456 | 0.5728 | -0.0272 | -0.0539 | -0.0015 | True |
| M1@7 - M0@21 | defocus_p_B | irap | 0.0198 | 0.0198 | 0.0000 | -0.0015 | 0.0013 | False |
| M1@7 - M0@21 | defocus_p_B | ap | 0.0201 | 0.0213 | -0.0013 | -0.0030 | -0.0000 | True |
| M1@7 - M0@21 | defocus_p_B | final_recall | 0.5471 | 0.5700 | -0.0228 | -0.0473 | 0.0008 | False |
| M1@7 - M0@21 | defocus_m_C | irap | 0.0201 | 0.0199 | 0.0002 | -0.0013 | 0.0015 | False |
| M1@7 - M0@21 | defocus_m_C | ap | 0.0204 | 0.0215 | -0.0011 | -0.0028 | 0.0001 | False |
| M1@7 - M0@21 | defocus_m_C | final_recall | 0.5533 | 0.5720 | -0.0187 | -0.0474 | 0.0042 | False |
| M1@7 - M0@21 | astig_D | irap | 0.0198 | 0.0203 | -0.0004 | -0.0021 | 0.0009 | False |
| M1@7 - M0@21 | astig_D | ap | 0.0202 | 0.0219 | -0.0018 | -0.0034 | -0.0007 | True |
| M1@7 - M0@21 | astig_D | final_recall | 0.5481 | 0.5728 | -0.0247 | -0.0496 | -0.0021 | True |
| M1@7 - M0@21 | alpha105_E | irap | 0.0197 | 0.0197 | 0.0000 | -0.0012 | 0.0011 | False |
| M1@7 - M0@21 | alpha105_E | ap | 0.0199 | 0.0213 | -0.0014 | -0.0029 | -0.0003 | True |
| M1@7 - M0@21 | alpha105_E | final_recall | 0.5466 | 0.5723 | -0.0257 | -0.0527 | 0.0003 | False |

### By nominal angle (M1 − M0 and others)

| alpha | contrast | endpoint | delta | lo | hi |
|---|---|---|---|---|---|
| 1 | M1-M0 @21 | S | 0.0000 | 0.0000 | 0.0001 |
| 1 | M1-M0 @21 | weak_recall | -0.0023 | -0.0052 | 0.0000 |
| 1 | M1-M0 @21 | ov_high_recall | nan | nan | nan |
| 1 | M1-M2 @21 | S | 0.0000 | 0.0000 | 0.0000 |
| 1 | M1-M2 @21 | weak_recall | -0.0004 | -0.0008 | 0.0000 |
| 1 | M1-M2 @21 | ov_high_recall | nan | nan | nan |
| 1 | M1-M3 @21 | S | 0.0000 | -0.0000 | 0.0000 |
| 1 | M1-M3 @21 | weak_recall | 0.0000 | 0.0000 | 0.0000 |
| 1 | M1-M3 @21 | ov_high_recall | nan | nan | nan |
| 1 | M1-M4 @21 | S | 0.0000 | 0.0000 | 0.0001 |
| 1 | M1-M4 @21 | weak_recall | -0.0018 | -0.0036 | -0.0005 |
| 1 | M1-M4 @21 | ov_high_recall | nan | nan | nan |
| 1 | M1-M0 @7 | S | 0.0000 | -0.0000 | 0.0000 |
| 1 | M1-M0 @7 | weak_recall | -0.0013 | -0.0030 | 0.0002 |
| 1 | M1-M0 @7 | ov_high_recall | nan | nan | nan |
| 1 | M1@7 - M0@21 | S | 0.0005 | -0.0004 | 0.0018 |
| 1 | M1@7 - M0@21 | weak_recall | -0.0419 | -0.0661 | -0.0096 |
| 1 | M1@7 - M0@21 | ov_high_recall | nan | nan | nan |
| 2 | M1-M0 @21 | S | 0.0000 | -0.0000 | 0.0001 |
| 2 | M1-M0 @21 | weak_recall | 0.0008 | 0.0000 | 0.0016 |
| 2 | M1-M0 @21 | ov_high_recall | nan | nan | nan |
| 2 | M1-M2 @21 | S | 0.0000 | -0.0000 | 0.0000 |
| 2 | M1-M2 @21 | weak_recall | 0.0000 | 0.0000 | 0.0000 |
| 2 | M1-M2 @21 | ov_high_recall | nan | nan | nan |
| 2 | M1-M3 @21 | S | 0.0000 | -0.0000 | 0.0000 |
| 2 | M1-M3 @21 | weak_recall | 0.0000 | 0.0000 | 0.0000 |
| 2 | M1-M3 @21 | ov_high_recall | nan | nan | nan |
| 2 | M1-M4 @21 | S | 0.0001 | 0.0000 | 0.0001 |
| 2 | M1-M4 @21 | weak_recall | 0.0008 | 0.0000 | 0.0016 |
| 2 | M1-M4 @21 | ov_high_recall | nan | nan | nan |
| 2 | M1-M0 @7 | S | -0.0000 | -0.0000 | 0.0000 |
| 2 | M1-M0 @7 | weak_recall | -0.0004 | -0.0013 | 0.0005 |
| 2 | M1-M0 @7 | ov_high_recall | nan | nan | nan |
| 2 | M1@7 - M0@21 | S | 0.0009 | 0.0003 | 0.0017 |
| 2 | M1@7 - M0@21 | weak_recall | -0.0627 | -0.0791 | -0.0434 |
| 2 | M1@7 - M0@21 | ov_high_recall | nan | nan | nan |
| 4 | M1-M0 @21 | S | -0.0000 | -0.0001 | 0.0000 |
| 4 | M1-M0 @21 | weak_recall | -0.0001 | -0.0013 | 0.0011 |
| 4 | M1-M0 @21 | ov_high_recall | nan | nan | nan |
| 4 | M1-M2 @21 | S | -0.0000 | -0.0001 | 0.0000 |
| 4 | M1-M2 @21 | weak_recall | -0.0001 | -0.0013 | 0.0011 |
| 4 | M1-M2 @21 | ov_high_recall | nan | nan | nan |
| 4 | M1-M3 @21 | S | 0.0000 | -0.0000 | 0.0000 |
| 4 | M1-M3 @21 | weak_recall | 0.0000 | 0.0000 | 0.0000 |
| 4 | M1-M3 @21 | ov_high_recall | nan | nan | nan |
| 4 | M1-M4 @21 | S | -0.0000 | -0.0001 | 0.0000 |
| 4 | M1-M4 @21 | weak_recall | 0.0000 | 0.0000 | 0.0000 |
| 4 | M1-M4 @21 | ov_high_recall | nan | nan | nan |
| 4 | M1-M0 @7 | S | -0.0000 | -0.0000 | 0.0000 |
| 4 | M1-M0 @7 | weak_recall | 0.0007 | -0.0007 | 0.0018 |
| 4 | M1-M0 @7 | ov_high_recall | nan | nan | nan |
| 4 | M1@7 - M0@21 | S | 0.0003 | -0.0004 | 0.0011 |
| 4 | M1@7 - M0@21 | weak_recall | -0.1067 | -0.1466 | -0.0597 |
| 4 | M1@7 - M0@21 | ov_high_recall | nan | nan | nan |

Discordance guide: compare clean vs counted vs physical rows, weak/mid/strong recall, and S vs S_scaled (intensity calibration) above; a benefit confined to clean frames, strong reflections or S_scaled only is not a detector improvement.

## Question 1 — what adaptation changes in the encoder

Primary representation endpoint: within-patch localization from blocks 2+3+4 on patches holding exactly one of the frame's strongest ceil(10%) A7 centers (conditional analysis; weaker neighbors retained; half-open pixel support). Ridge on standardized channels, penalty chosen on the three fixed seven-family training panels as grouped inner folds, refitted on all 21 families; identical test patches for all encoders. This conditional probe cannot establish full-frame detection.

### Offset recovery (2-D RMSE in px; training-mean baseline)

| encoder | condition | feature_set | r2 | rmse | baseline_rmse | n_train | n_test |
|---|---|---|---|---|---|---|---|
| M0 | clean | b11 | 0.1403 | 5.8382 | 6.3159 | 1158.0000 | 396 |
| M1_s0 | clean | b11 | 0.1406 | 5.8373 | 6.3159 | 1158.0000 | 396 |
| M2_s0 | clean | b11 | 0.1404 | 5.8380 | 6.3159 | 1158.0000 | 396 |
| M3_s0 | clean | b11 | 0.1406 | 5.8373 | 6.3159 | 1158.0000 | 396 |
| M4_s0 | clean | b11 | 0.1409 | 5.8363 | 6.3159 | 1158.0000 | 396 |
| M0 | clean | b234 | 0.9294 | 1.6740 | 6.3159 | 1158.0000 | 396 |
| M1_s0 | clean | b234 | 0.9294 | 1.6736 | 6.3159 | 1158.0000 | 396 |
| M2_s0 | clean | b234 | 0.9294 | 1.6739 | 6.3159 | 1158.0000 | 396 |
| M3_s0 | clean | b234 | 0.9294 | 1.6736 | 6.3159 | 1158.0000 | 396 |
| M4_s0 | clean | b234 | 0.9294 | 1.6737 | 6.3159 | 1158.0000 | 396 |
| M0 | clean | b234+position | 0.9177 | 1.8068 | 6.3159 | 1158.0000 | 396 |
| M1_s0 | clean | b234+position | 0.9178 | 1.8066 | 6.3159 | 1158.0000 | 396 |
| M2_s0 | clean | b234+position | 0.9177 | 1.8067 | 6.3159 | 1158.0000 | 396 |
| M3_s0 | clean | b234+position | 0.9178 | 1.8066 | 6.3159 | 1158.0000 | 396 |
| M4_s0 | clean | b234+position | 0.9178 | 1.8065 | 6.3159 | 1158.0000 | 396 |
| M0 | clean | b234_11 | 0.9243 | 1.7335 | 6.3159 | 1158.0000 | 396 |
| M1_s0 | clean | b234_11 | 0.9243 | 1.7332 | 6.3159 | 1158.0000 | 396 |
| M2_s0 | clean | b234_11 | 0.9243 | 1.7334 | 6.3159 | 1158.0000 | 396 |
| M3_s0 | clean | b234_11 | 0.9243 | 1.7332 | 6.3159 | 1158.0000 | 396 |
| M4_s0 | clean | b234_11 | 0.9243 | 1.7331 | 6.3159 | 1158.0000 | 396 |
| M0 | clean | b234_knn15 | 0.8557 | 2.3707 | nan | 200.0000 | 100 |
| M1_s0 | clean | b234_knn15 | 0.8557 | 2.3707 | nan | 200.0000 | 100 |
| M2_s0 | clean | b234_knn15 | 0.8557 | 2.3707 | nan | 200.0000 | 100 |
| M3_s0 | clean | b234_knn15 | 0.8557 | 2.3707 | nan | 200.0000 | 100 |
| M4_s0 | clean | b234_knn15 | 0.8557 | 2.3707 | nan | 200.0000 | 100 |
| M0 | clean | pixels | 0.7434 | 3.1908 | 6.3159 | 1158.0000 | 396 |
| M1_s0 | clean | pixels | 0.7434 | 3.1908 | 6.3159 | 1158.0000 | 396 |
| M2_s0 | clean | pixels | 0.7434 | 3.1908 | 6.3159 | 1158.0000 | 396 |
| M3_s0 | clean | pixels | 0.7434 | 3.1908 | 6.3159 | 1158.0000 | 396 |
| M4_s0 | clean | pixels | 0.7434 | 3.1908 | 6.3159 | 1158.0000 | 396 |
| M0 | clean | position | -0.0055 | 6.3150 | 6.3159 | 1158.0000 | 396 |
| M1_s0 | clean | position | -0.0055 | 6.3150 | 6.3159 | 1158.0000 | 396 |
| M2_s0 | clean | position | -0.0055 | 6.3150 | 6.3159 | 1158.0000 | 396 |
| M3_s0 | clean | position | -0.0055 | 6.3150 | 6.3159 | 1158.0000 | 396 |
| M4_s0 | clean | position | -0.0055 | 6.3150 | 6.3159 | 1158.0000 | 396 |
| M0 | clean | pre | 0.7208 | 3.3289 | 6.3159 | 1158.0000 | 396 |
| M1_s0 | clean | pre | 0.7208 | 3.3289 | 6.3159 | 1158.0000 | 396 |
| M2_s0 | clean | pre | 0.7208 | 3.3289 | 6.3159 | 1158.0000 | 396 |
| M3_s0 | clean | pre | 0.7208 | 3.3289 | 6.3159 | 1158.0000 | 396 |
| M4_s0 | clean | pre | 0.7208 | 3.3289 | 6.3159 | 1158.0000 | 396 |
| M0 | nominal_counted | b11 | 0.0711 | 6.0677 | 6.3159 | 1158.0000 | 396 |
| M1_s0 | nominal_counted | b11 | 0.0710 | 6.0681 | 6.3159 | 1158.0000 | 396 |
| M2_s0 | nominal_counted | b11 | 0.0710 | 6.0680 | 6.3159 | 1158.0000 | 396 |
| M3_s0 | nominal_counted | b11 | 0.0710 | 6.0681 | 6.3159 | 1158.0000 | 396 |
| M4_s0 | nominal_counted | b11 | 0.0714 | 6.0666 | 6.3159 | 1158.0000 | 396 |
| M0 | nominal_counted | b234 | 0.9197 | 1.7844 | 6.3159 | 1158.0000 | 396 |
| M1_s0 | nominal_counted | b234 | 0.9197 | 1.7842 | 6.3159 | 1158.0000 | 396 |
| M2_s0 | nominal_counted | b234 | 0.9197 | 1.7844 | 6.3159 | 1158.0000 | 396 |
| M3_s0 | nominal_counted | b234 | 0.9197 | 1.7842 | 6.3159 | 1158.0000 | 396 |
| M4_s0 | nominal_counted | b234 | 0.9198 | 1.7841 | 6.3159 | 1158.0000 | 396 |
| M0 | nominal_counted | b234+position | 0.9115 | 1.8740 | 6.3159 | 1158.0000 | 396 |
| M1_s0 | nominal_counted | b234+position | 0.9115 | 1.8738 | 6.3159 | 1158.0000 | 396 |
| M2_s0 | nominal_counted | b234+position | 0.9115 | 1.8739 | 6.3159 | 1158.0000 | 396 |
| M3_s0 | nominal_counted | b234+position | 0.9115 | 1.8738 | 6.3159 | 1158.0000 | 396 |
| M4_s0 | nominal_counted | b234+position | 0.9115 | 1.8737 | 6.3159 | 1158.0000 | 396 |
| M0 | nominal_counted | b234_11 | 0.9178 | 1.8062 | 6.3159 | 1158.0000 | 396 |
| M1_s0 | nominal_counted | b234_11 | 0.9178 | 1.8060 | 6.3159 | 1158.0000 | 396 |
| M2_s0 | nominal_counted | b234_11 | 0.9178 | 1.8062 | 6.3159 | 1158.0000 | 396 |
| M3_s0 | nominal_counted | b234_11 | 0.9178 | 1.8060 | 6.3159 | 1158.0000 | 396 |
| M4_s0 | nominal_counted | b234_11 | 0.9178 | 1.8058 | 6.3159 | 1158.0000 | 396 |
| M0 | nominal_counted | pixels | 0.7431 | 3.1931 | 6.3159 | 1158.0000 | 396 |
| M1_s0 | nominal_counted | pixels | 0.7431 | 3.1931 | 6.3159 | 1158.0000 | 396 |
| M2_s0 | nominal_counted | pixels | 0.7431 | 3.1931 | 6.3159 | 1158.0000 | 396 |
| M3_s0 | nominal_counted | pixels | 0.7431 | 3.1931 | 6.3159 | 1158.0000 | 396 |
| M4_s0 | nominal_counted | pixels | 0.7431 | 3.1931 | 6.3159 | 1158.0000 | 396 |
| M0 | nominal_counted | position | -0.0055 | 6.3150 | 6.3159 | 1158.0000 | 396 |
| M1_s0 | nominal_counted | position | -0.0055 | 6.3150 | 6.3159 | 1158.0000 | 396 |
| M2_s0 | nominal_counted | position | -0.0055 | 6.3150 | 6.3159 | 1158.0000 | 396 |
| M3_s0 | nominal_counted | position | -0.0055 | 6.3150 | 6.3159 | 1158.0000 | 396 |
| M4_s0 | nominal_counted | position | -0.0055 | 6.3150 | 6.3159 | 1158.0000 | 396 |
| M0 | nominal_counted | pre | 0.7206 | 3.3301 | 6.3159 | 1158.0000 | 396 |
| M1_s0 | nominal_counted | pre | 0.7206 | 3.3301 | 6.3159 | 1158.0000 | 396 |
| M2_s0 | nominal_counted | pre | 0.7206 | 3.3301 | 6.3159 | 1158.0000 | 396 |
| M3_s0 | nominal_counted | pre | 0.7206 | 3.3301 | 6.3159 | 1158.0000 | 396 |
| M4_s0 | nominal_counted | pre | 0.7206 | 3.3301 | 6.3159 | 1158.0000 | 396 |

### Row and column R²

| encoder | condition | target | r2 | r2_vs_train_mean | rmse | baseline_rmse |
|---|---|---|---|---|---|---|
| M0 | clean | off_row | 0.9224 | 0.9232 | 1.2435 | 4.4863 |
| M0 | clean | off_col | 0.9364 | 0.9364 | 1.1207 | 4.4456 |
| M0 | nominal_counted | off_row | 0.9154 | 0.9163 | 1.2977 | 4.4863 |
| M0 | nominal_counted | off_col | 0.9240 | 0.9241 | 1.2247 | 4.4456 |
| M1_s0 | clean | off_row | 0.9224 | 0.9232 | 1.2430 | 4.4863 |
| M1_s0 | clean | off_col | 0.9364 | 0.9365 | 1.1206 | 4.4456 |
| M1_s0 | nominal_counted | off_row | 0.9155 | 0.9164 | 1.2975 | 4.4863 |
| M1_s0 | nominal_counted | off_col | 0.9240 | 0.9241 | 1.2247 | 4.4456 |
| M2_s0 | clean | off_row | 0.9224 | 0.9232 | 1.2434 | 4.4863 |
| M2_s0 | clean | off_col | 0.9364 | 0.9364 | 1.1207 | 4.4456 |
| M2_s0 | nominal_counted | off_row | 0.9154 | 0.9163 | 1.2977 | 4.4863 |
| M2_s0 | nominal_counted | off_col | 0.9240 | 0.9241 | 1.2247 | 4.4456 |
| M3_s0 | clean | off_row | 0.9224 | 0.9232 | 1.2430 | 4.4863 |
| M3_s0 | clean | off_col | 0.9364 | 0.9365 | 1.1206 | 4.4456 |
| M3_s0 | nominal_counted | off_row | 0.9155 | 0.9164 | 1.2975 | 4.4863 |
| M3_s0 | nominal_counted | off_col | 0.9240 | 0.9241 | 1.2247 | 4.4456 |
| M4_s0 | clean | off_row | 0.9224 | 0.9232 | 1.2431 | 4.4863 |
| M4_s0 | clean | off_col | 0.9364 | 0.9364 | 1.1207 | 4.4456 |
| M4_s0 | nominal_counted | off_row | 0.9154 | 0.9163 | 1.2977 | 4.4863 |
| M4_s0 | nominal_counted | off_col | 0.9241 | 0.9241 | 1.2244 | 4.4456 |

### M1 (seed mean) − M0, family bootstrap

| endpoint | condition | feature_set | M0 | M1 | delta | lo | hi | relative | rel_lo | rel_hi |
|---|---|---|---|---|---|---|---|---|---|---|
| offset_r2 | clean | b234 | 0.9294 | 0.9294 | 0.0000 | 0.0000 | 0.0001 | 0.0000 | 0.0000 | 0.0001 |
| offset_rmse_px | clean | b234 | 1.6740 | 1.6736 | -0.0004 | -0.0007 | -0.0000 | -0.0002 | -0.0005 | -0.0000 |

### Physical targets and controls (clean development rows)

Brightness = mean model input of the patch; integrated disk intensity = measured counts inside the probe-sized disk; A7 peak height = A7 z; log I_G = potential-derived strength (a proxy). Controls: detector-position indicators, raw pixels and features + position.

| encoder | subset | target | feature_set | r2 | mae | accuracy |
|---|---|---|---|---|---|---|
| M0 | A | log_IG | b234 | 0.7610 | 0.1403 | nan |
| M0 | A | a7_z | b234 | 0.6151 | 2.3962 | nan |
| M0 | A | log_disk_intensity | b234 | 0.8909 | 0.0916 | nan |
| M0 | A | brightness | b234 | 0.9229 | 0.0015 | nan |
| M0 | A | log_IG | b234_11 | 0.7613 | 0.1389 | nan |
| M0 | A | a7_z | b234_11 | 0.6137 | 2.4950 | nan |
| M0 | A | log_disk_intensity | b234_11 | 0.8978 | 0.0888 | nan |
| M0 | A | brightness | b234_11 | 0.9344 | 0.0014 | nan |
| M0 | A | log_IG | position | -0.0431 | 0.2636 | nan |
| M0 | A | a7_z | position | -0.0270 | 4.1753 | nan |
| M0 | A | log_disk_intensity | position | -0.0071 | 0.2752 | nan |
| M0 | A | brightness | position | 0.0022 | 0.0060 | nan |
| M0 | A | log_IG | pixels | 0.2898 | 0.2183 | nan |
| M0 | A | a7_z | pixels | 0.2867 | 3.5709 | nan |
| M0 | A | log_disk_intensity | pixels | 0.4091 | 0.2115 | nan |
| M0 | A | brightness | pixels | 1.0000 | 0.0000 | nan |
| M0 | A | log_IG | b234+position | 0.7064 | 0.1547 | nan |
| M0 | A | a7_z | b234+position | 0.5069 | 2.6353 | nan |
| M0 | A | log_disk_intensity | b234+position | 0.8490 | 0.1093 | nan |
| M0 | A | brightness | b234+position | 0.9087 | 0.0016 | nan |
| M0 | B | n_centres | b234 | 0.5809 | 0.2440 | nan |
| M0 | B | n_strong | b234 | 0.3304 | 0.1317 | nan |
| M0 | B | disk_coverage | b234 | 0.4940 | 0.0538 | nan |
| M0 | B | disk_overlap | b234 | -25.0867 | 0.0006 | nan |
| M0 | B | disk_multiplicity | b234 | 0.9433 | 0.0706 | nan |
| M0 | B | brightness | b234 | 0.9669 | 0.0009 | nan |
| M0 | B | kinematic_intensity | b234 | 0.9118 | 0.2010 | nan |
| M0 | B | excess_over_kinematic | b234 | 0.5617 | 0.1756 | nan |
| M0 | B | n_centres | b234_11 | 0.5850 | 0.2450 | nan |
| M0 | B | n_strong | b234_11 | 0.3945 | 0.1284 | nan |
| M0 | B | disk_coverage | b234_11 | 0.5435 | 0.0522 | nan |
| M0 | B | disk_overlap | b234_11 | -26.8149 | 0.0006 | nan |
| M0 | B | disk_multiplicity | b234_11 | 0.9427 | 0.0627 | nan |
| M0 | B | brightness | b234_11 | 0.9697 | 0.0008 | nan |
| M0 | B | kinematic_intensity | b234_11 | 0.9268 | 0.1867 | nan |
| M0 | B | excess_over_kinematic | b234_11 | 0.6775 | 0.1605 | nan |
| M0 | B | n_centres | position | 0.0194 | 0.4610 | nan |
| M0 | B | n_strong | position | 0.0001 | 0.1355 | nan |
| M0 | B | disk_coverage | position | -0.0008 | 0.0671 | nan |
| M0 | B | disk_overlap | position | -2.2581 | 0.0003 | nan |
| M0 | B | disk_multiplicity | position | 0.0065 | 0.3520 | nan |
| M0 | B | brightness | position | 0.2478 | 0.0043 | nan |
| M0 | B | kinematic_intensity | position | 0.1030 | 0.7307 | nan |
| M0 | B | excess_over_kinematic | position | 0.7880 | 0.1037 | nan |
| M0 | B | n_centres | pixels | 0.1386 | 0.4119 | nan |
| M0 | B | n_strong | pixels | 0.2358 | 0.1370 | nan |
| M0 | B | disk_coverage | pixels | 0.2344 | 0.0625 | nan |
| M0 | B | disk_overlap | pixels | -15.4933 | 0.0005 | nan |
| M0 | B | disk_multiplicity | pixels | 0.1293 | 0.3299 | nan |
| M0 | B | brightness | pixels | 1.0000 | 0.0000 | nan |
| M0 | B | kinematic_intensity | pixels | 0.5582 | 0.4579 | nan |
| M0 | B | excess_over_kinematic | pixels | 0.3325 | 0.1601 | nan |
| M0 | B | n_centres | b234+position | 0.5576 | 0.2548 | nan |
| M0 | B | n_strong | b234+position | 0.3639 | 0.1371 | nan |
| M0 | B | disk_coverage | b234+position | 0.4916 | 0.0577 | nan |
| M0 | B | disk_overlap | b234+position | -29.1566 | 0.0006 | nan |
| M0 | B | disk_multiplicity | b234+position | 0.9369 | 0.0744 | nan |
| M0 | B | brightness | b234+position | 0.9594 | 0.0010 | nan |
| M0 | B | kinematic_intensity | b234+position | 0.9379 | 0.1740 | nan |
| M0 | B | excess_over_kinematic | b234+position | 0.7809 | 0.1203 | nan |
| M0 | frame | thickness | cls | nan | 33.2138 | nan |
| M0 | frame | scattered_fraction | cls | 0.5261 | 0.0080 | nan |
| M0 | frame | kinematic_agreement | cls | 0.6134 | 0.0044 | nan |
| M0 | frame | angle | cls | nan | nan | 1.0000 |
| M0 | frame | thickness | mean11 | nan | 12.3186 | nan |
| M0 | frame | scattered_fraction | mean11 | 0.4870 | 0.0084 | nan |
| M0 | frame | kinematic_agreement | mean11 | 0.5755 | 0.0045 | nan |
| M0 | frame | angle | mean11 | nan | nan | 1.0000 |
| M0 | frame | thickness | mean234 | nan | 22.1365 | nan |
| M0 | frame | scattered_fraction | mean234 | 0.8225 | 0.0057 | nan |
| M0 | frame | kinematic_agreement | mean234 | 0.5390 | 0.0047 | nan |
| M0 | frame | angle | mean234 | nan | nan | 1.0000 |
| M0 | frame | thickness | pixels16 | nan | 42.5843 | nan |
| M0 | frame | scattered_fraction | pixels16 | 0.2384 | 0.0119 | nan |
| M0 | frame | kinematic_agreement | pixels16 | 0.2806 | 0.0061 | nan |
| M0 | frame | angle | pixels16 | nan | nan | 0.6667 |
| M1_s0 | A | log_IG | b234 | 0.7611 | 0.1403 | nan |
| M1_s0 | A | a7_z | b234 | 0.6151 | 2.3961 | nan |
| M1_s0 | A | log_disk_intensity | b234 | 0.8910 | 0.0916 | nan |
| M1_s0 | A | brightness | b234 | 0.9230 | 0.0015 | nan |
| M1_s0 | A | log_IG | b234_11 | 0.7614 | 0.1389 | nan |
| M1_s0 | A | a7_z | b234_11 | 0.6139 | 2.4947 | nan |
| M1_s0 | A | log_disk_intensity | b234_11 | 0.8979 | 0.0888 | nan |
| M1_s0 | A | brightness | b234_11 | 0.9345 | 0.0014 | nan |
| M1_s0 | A | log_IG | position | -0.0431 | 0.2636 | nan |
| M1_s0 | A | a7_z | position | -0.0270 | 4.1753 | nan |
| M1_s0 | A | log_disk_intensity | position | -0.0071 | 0.2752 | nan |
| M1_s0 | A | brightness | position | 0.0022 | 0.0060 | nan |
| M1_s0 | A | log_IG | pixels | 0.2898 | 0.2183 | nan |
| M1_s0 | A | a7_z | pixels | 0.2867 | 3.5709 | nan |
| M1_s0 | A | log_disk_intensity | pixels | 0.4091 | 0.2115 | nan |
| M1_s0 | A | brightness | pixels | 1.0000 | 0.0000 | nan |
| M1_s0 | A | log_IG | b234+position | 0.7066 | 0.1547 | nan |
| M1_s0 | A | a7_z | b234+position | 0.5070 | 2.6350 | nan |
| M1_s0 | A | log_disk_intensity | b234+position | 0.8491 | 0.1092 | nan |
| M1_s0 | A | brightness | b234+position | 0.9088 | 0.0016 | nan |
| M1_s0 | B | n_centres | b234 | 0.5808 | 0.2441 | nan |
| M1_s0 | B | n_strong | b234 | 0.3303 | 0.1317 | nan |
| M1_s0 | B | disk_coverage | b234 | 0.4941 | 0.0538 | nan |
| M1_s0 | B | disk_overlap | b234 | -25.0922 | 0.0006 | nan |
| M1_s0 | B | disk_multiplicity | b234 | 0.9433 | 0.0706 | nan |
| M1_s0 | B | brightness | b234 | 0.9669 | 0.0009 | nan |
| M1_s0 | B | kinematic_intensity | b234 | 0.9118 | 0.2010 | nan |
| M1_s0 | B | excess_over_kinematic | b234 | 0.5619 | 0.1756 | nan |
| M1_s0 | B | n_centres | b234_11 | 0.5849 | 0.2450 | nan |
| M1_s0 | B | n_strong | b234_11 | 0.3945 | 0.1284 | nan |
| M1_s0 | B | disk_coverage | b234_11 | 0.5437 | 0.0521 | nan |
| M1_s0 | B | disk_overlap | b234_11 | -26.8206 | 0.0006 | nan |
| M1_s0 | B | disk_multiplicity | b234_11 | 0.9427 | 0.0627 | nan |
| M1_s0 | B | brightness | b234_11 | 0.9698 | 0.0008 | nan |
| M1_s0 | B | kinematic_intensity | b234_11 | 0.9268 | 0.1867 | nan |
| M1_s0 | B | excess_over_kinematic | b234_11 | 0.6775 | 0.1605 | nan |
| M1_s0 | B | n_centres | position | 0.0194 | 0.4610 | nan |
| M1_s0 | B | n_strong | position | 0.0001 | 0.1355 | nan |
| M1_s0 | B | disk_coverage | position | -0.0008 | 0.0671 | nan |
| M1_s0 | B | disk_overlap | position | -2.2581 | 0.0003 | nan |
| M1_s0 | B | disk_multiplicity | position | 0.0065 | 0.3520 | nan |
| M1_s0 | B | brightness | position | 0.2478 | 0.0043 | nan |
| M1_s0 | B | kinematic_intensity | position | 0.1030 | 0.7307 | nan |
| M1_s0 | B | excess_over_kinematic | position | 0.7880 | 0.1037 | nan |
| M1_s0 | B | n_centres | pixels | 0.1386 | 0.4119 | nan |
| M1_s0 | B | n_strong | pixels | 0.2358 | 0.1370 | nan |
| M1_s0 | B | disk_coverage | pixels | 0.2344 | 0.0625 | nan |
| M1_s0 | B | disk_overlap | pixels | -15.4933 | 0.0005 | nan |
| M1_s0 | B | disk_multiplicity | pixels | 0.1293 | 0.3299 | nan |
| M1_s0 | B | brightness | pixels | 1.0000 | 0.0000 | nan |
| M1_s0 | B | kinematic_intensity | pixels | 0.5582 | 0.4579 | nan |
| M1_s0 | B | excess_over_kinematic | pixels | 0.3325 | 0.1601 | nan |
| M1_s0 | B | n_centres | b234+position | 0.5576 | 0.2548 | nan |
| M1_s0 | B | n_strong | b234+position | 0.3638 | 0.1371 | nan |
| M1_s0 | B | disk_coverage | b234+position | 0.4917 | 0.0577 | nan |
| M1_s0 | B | disk_overlap | b234+position | -29.1593 | 0.0006 | nan |
| M1_s0 | B | disk_multiplicity | b234+position | 0.9369 | 0.0744 | nan |
| M1_s0 | B | brightness | b234+position | 0.9594 | 0.0010 | nan |
| M1_s0 | B | kinematic_intensity | b234+position | 0.9379 | 0.1740 | nan |
| M1_s0 | B | excess_over_kinematic | b234+position | 0.7809 | 0.1203 | nan |
| M1_s0 | frame | thickness | cls | nan | 33.2132 | nan |
| M1_s0 | frame | scattered_fraction | cls | 0.5261 | 0.0080 | nan |
| M1_s0 | frame | kinematic_agreement | cls | 0.6136 | 0.0044 | nan |
| M1_s0 | frame | angle | cls | nan | nan | 1.0000 |
| M1_s0 | frame | thickness | mean11 | nan | 12.3207 | nan |
| M1_s0 | frame | scattered_fraction | mean11 | 0.4852 | 0.0084 | nan |
| M1_s0 | frame | kinematic_agreement | mean11 | 0.5760 | 0.0045 | nan |
| M1_s0 | frame | angle | mean11 | nan | nan | 1.0000 |
| M1_s0 | frame | thickness | mean234 | nan | 22.1300 | nan |
| M1_s0 | frame | scattered_fraction | mean234 | 0.8227 | 0.0057 | nan |
| M1_s0 | frame | kinematic_agreement | mean234 | 0.5390 | 0.0047 | nan |
| M1_s0 | frame | angle | mean234 | nan | nan | 1.0000 |
| M1_s0 | frame | thickness | pixels16 | nan | 42.5843 | nan |
| M1_s0 | frame | scattered_fraction | pixels16 | 0.2384 | 0.0119 | nan |
| M1_s0 | frame | kinematic_agreement | pixels16 | 0.2806 | 0.0061 | nan |
| M1_s0 | frame | angle | pixels16 | nan | nan | 0.6667 |
| M2_s0 | A | log_IG | b234 | 0.7610 | 0.1403 | nan |
| M2_s0 | A | a7_z | b234 | 0.6151 | 2.3963 | nan |
| M2_s0 | A | log_disk_intensity | b234 | 0.8909 | 0.0916 | nan |
| M2_s0 | A | brightness | b234 | 0.9229 | 0.0015 | nan |
| M2_s0 | A | log_IG | b234_11 | 0.7613 | 0.1389 | nan |
| M2_s0 | A | a7_z | b234_11 | 0.6138 | 2.4949 | nan |
| M2_s0 | A | log_disk_intensity | b234_11 | 0.8978 | 0.0888 | nan |
| M2_s0 | A | brightness | b234_11 | 0.9344 | 0.0014 | nan |
| M2_s0 | A | log_IG | position | -0.0431 | 0.2636 | nan |
| M2_s0 | A | a7_z | position | -0.0270 | 4.1753 | nan |
| M2_s0 | A | log_disk_intensity | position | -0.0071 | 0.2752 | nan |
| M2_s0 | A | brightness | position | 0.0022 | 0.0060 | nan |
| M2_s0 | A | log_IG | pixels | 0.2898 | 0.2183 | nan |
| M2_s0 | A | a7_z | pixels | 0.2867 | 3.5709 | nan |
| M2_s0 | A | log_disk_intensity | pixels | 0.4091 | 0.2115 | nan |
| M2_s0 | A | brightness | pixels | 1.0000 | 0.0000 | nan |
| M2_s0 | A | log_IG | b234+position | 0.7065 | 0.1547 | nan |
| M2_s0 | A | a7_z | b234+position | 0.5069 | 2.6352 | nan |
| M2_s0 | A | log_disk_intensity | b234+position | 0.8490 | 0.1093 | nan |
| M2_s0 | A | brightness | b234+position | 0.9088 | 0.0016 | nan |
| M2_s0 | B | n_centres | b234 | 0.5809 | 0.2441 | nan |
| M2_s0 | B | n_strong | b234 | 0.3303 | 0.1317 | nan |
| M2_s0 | B | disk_coverage | b234 | 0.4940 | 0.0538 | nan |
| M2_s0 | B | disk_overlap | b234 | -25.0879 | 0.0006 | nan |
| M2_s0 | B | disk_multiplicity | b234 | 0.9433 | 0.0706 | nan |
| M2_s0 | B | brightness | b234 | 0.9669 | 0.0009 | nan |
| M2_s0 | B | kinematic_intensity | b234 | 0.9118 | 0.2010 | nan |
| M2_s0 | B | excess_over_kinematic | b234 | 0.5618 | 0.1756 | nan |
| M2_s0 | B | n_centres | b234_11 | 0.5850 | 0.2450 | nan |
| M2_s0 | B | n_strong | b234_11 | 0.3945 | 0.1284 | nan |
| M2_s0 | B | disk_coverage | b234_11 | 0.5435 | 0.0522 | nan |
| M2_s0 | B | disk_overlap | b234_11 | -26.8166 | 0.0006 | nan |
| M2_s0 | B | disk_multiplicity | b234_11 | 0.9427 | 0.0627 | nan |
| M2_s0 | B | brightness | b234_11 | 0.9697 | 0.0008 | nan |
| M2_s0 | B | kinematic_intensity | b234_11 | 0.9268 | 0.1867 | nan |
| M2_s0 | B | excess_over_kinematic | b234_11 | 0.6775 | 0.1605 | nan |
| M2_s0 | B | n_centres | position | 0.0194 | 0.4610 | nan |
| M2_s0 | B | n_strong | position | 0.0001 | 0.1355 | nan |
| M2_s0 | B | disk_coverage | position | -0.0008 | 0.0671 | nan |
| M2_s0 | B | disk_overlap | position | -2.2581 | 0.0003 | nan |
| M2_s0 | B | disk_multiplicity | position | 0.0065 | 0.3520 | nan |
| M2_s0 | B | brightness | position | 0.2478 | 0.0043 | nan |
| M2_s0 | B | kinematic_intensity | position | 0.1030 | 0.7307 | nan |
| M2_s0 | B | excess_over_kinematic | position | 0.7880 | 0.1037 | nan |
| M2_s0 | B | n_centres | pixels | 0.1386 | 0.4119 | nan |
| M2_s0 | B | n_strong | pixels | 0.2358 | 0.1370 | nan |
| M2_s0 | B | disk_coverage | pixels | 0.2344 | 0.0625 | nan |
| M2_s0 | B | disk_overlap | pixels | -15.4933 | 0.0005 | nan |
| M2_s0 | B | disk_multiplicity | pixels | 0.1293 | 0.3299 | nan |
| M2_s0 | B | brightness | pixels | 1.0000 | 0.0000 | nan |
| M2_s0 | B | kinematic_intensity | pixels | 0.5582 | 0.4579 | nan |
| M2_s0 | B | excess_over_kinematic | pixels | 0.3325 | 0.1601 | nan |
| M2_s0 | B | n_centres | b234+position | 0.5576 | 0.2548 | nan |
| M2_s0 | B | n_strong | b234+position | 0.3639 | 0.1371 | nan |
| M2_s0 | B | disk_coverage | b234+position | 0.4916 | 0.0577 | nan |
| M2_s0 | B | disk_overlap | b234+position | -29.1571 | 0.0006 | nan |
| M2_s0 | B | disk_multiplicity | b234+position | 0.9369 | 0.0744 | nan |
| M2_s0 | B | brightness | b234+position | 0.9594 | 0.0010 | nan |
| M2_s0 | B | kinematic_intensity | b234+position | 0.9379 | 0.1740 | nan |
| M2_s0 | B | excess_over_kinematic | b234+position | 0.7809 | 0.1203 | nan |
| M2_s0 | frame | thickness | cls | nan | 33.2102 | nan |
| M2_s0 | frame | scattered_fraction | cls | 0.5262 | 0.0080 | nan |
| M2_s0 | frame | kinematic_agreement | cls | 0.6135 | 0.0044 | nan |
| M2_s0 | frame | angle | cls | nan | nan | 1.0000 |
| M2_s0 | frame | thickness | mean11 | nan | 12.3193 | nan |
| M2_s0 | frame | scattered_fraction | mean11 | 0.4865 | 0.0084 | nan |
| M2_s0 | frame | kinematic_agreement | mean11 | 0.5756 | 0.0045 | nan |
| M2_s0 | frame | angle | mean11 | nan | nan | 1.0000 |
| M2_s0 | frame | thickness | mean234 | nan | 22.1319 | nan |
| M2_s0 | frame | scattered_fraction | mean234 | 0.8226 | 0.0057 | nan |
| M2_s0 | frame | kinematic_agreement | mean234 | 0.5390 | 0.0047 | nan |
| M2_s0 | frame | angle | mean234 | nan | nan | 1.0000 |
| M2_s0 | frame | thickness | pixels16 | nan | 42.5843 | nan |
| M2_s0 | frame | scattered_fraction | pixels16 | 0.2384 | 0.0119 | nan |
| M2_s0 | frame | kinematic_agreement | pixels16 | 0.2806 | 0.0061 | nan |
| M2_s0 | frame | angle | pixels16 | nan | nan | 0.6667 |
| M3_s0 | A | log_IG | b234 | 0.7611 | 0.1403 | nan |
| M3_s0 | A | a7_z | b234 | 0.6151 | 2.3961 | nan |
| M3_s0 | A | log_disk_intensity | b234 | 0.8910 | 0.0916 | nan |
| M3_s0 | A | brightness | b234 | 0.9230 | 0.0015 | nan |
| M3_s0 | A | log_IG | b234_11 | 0.7614 | 0.1389 | nan |
| M3_s0 | A | a7_z | b234_11 | 0.6139 | 2.4947 | nan |
| M3_s0 | A | log_disk_intensity | b234_11 | 0.8979 | 0.0888 | nan |
| M3_s0 | A | brightness | b234_11 | 0.9345 | 0.0014 | nan |
| M3_s0 | A | log_IG | position | -0.0431 | 0.2636 | nan |
| M3_s0 | A | a7_z | position | -0.0270 | 4.1753 | nan |
| M3_s0 | A | log_disk_intensity | position | -0.0071 | 0.2752 | nan |
| M3_s0 | A | brightness | position | 0.0022 | 0.0060 | nan |
| M3_s0 | A | log_IG | pixels | 0.2898 | 0.2183 | nan |
| M3_s0 | A | a7_z | pixels | 0.2867 | 3.5709 | nan |
| M3_s0 | A | log_disk_intensity | pixels | 0.4091 | 0.2115 | nan |
| M3_s0 | A | brightness | pixels | 1.0000 | 0.0000 | nan |
| M3_s0 | A | log_IG | b234+position | 0.7066 | 0.1547 | nan |
| M3_s0 | A | a7_z | b234+position | 0.5070 | 2.6350 | nan |
| M3_s0 | A | log_disk_intensity | b234+position | 0.8491 | 0.1092 | nan |
| M3_s0 | A | brightness | b234+position | 0.9088 | 0.0016 | nan |
| M3_s0 | B | n_centres | b234 | 0.5808 | 0.2441 | nan |
| M3_s0 | B | n_strong | b234 | 0.3303 | 0.1317 | nan |
| M3_s0 | B | disk_coverage | b234 | 0.4941 | 0.0538 | nan |
| M3_s0 | B | disk_overlap | b234 | -25.0922 | 0.0006 | nan |
| M3_s0 | B | disk_multiplicity | b234 | 0.9433 | 0.0706 | nan |
| M3_s0 | B | brightness | b234 | 0.9669 | 0.0009 | nan |
| M3_s0 | B | kinematic_intensity | b234 | 0.9118 | 0.2010 | nan |
| M3_s0 | B | excess_over_kinematic | b234 | 0.5619 | 0.1756 | nan |
| M3_s0 | B | n_centres | b234_11 | 0.5849 | 0.2450 | nan |
| M3_s0 | B | n_strong | b234_11 | 0.3945 | 0.1284 | nan |
| M3_s0 | B | disk_coverage | b234_11 | 0.5437 | 0.0521 | nan |
| M3_s0 | B | disk_overlap | b234_11 | -26.8206 | 0.0006 | nan |
| M3_s0 | B | disk_multiplicity | b234_11 | 0.9427 | 0.0627 | nan |
| M3_s0 | B | brightness | b234_11 | 0.9698 | 0.0008 | nan |
| M3_s0 | B | kinematic_intensity | b234_11 | 0.9268 | 0.1867 | nan |
| M3_s0 | B | excess_over_kinematic | b234_11 | 0.6775 | 0.1605 | nan |
| M3_s0 | B | n_centres | position | 0.0194 | 0.4610 | nan |
| M3_s0 | B | n_strong | position | 0.0001 | 0.1355 | nan |
| M3_s0 | B | disk_coverage | position | -0.0008 | 0.0671 | nan |
| M3_s0 | B | disk_overlap | position | -2.2581 | 0.0003 | nan |
| M3_s0 | B | disk_multiplicity | position | 0.0065 | 0.3520 | nan |
| M3_s0 | B | brightness | position | 0.2478 | 0.0043 | nan |
| M3_s0 | B | kinematic_intensity | position | 0.1030 | 0.7307 | nan |
| M3_s0 | B | excess_over_kinematic | position | 0.7880 | 0.1037 | nan |
| M3_s0 | B | n_centres | pixels | 0.1386 | 0.4119 | nan |
| M3_s0 | B | n_strong | pixels | 0.2358 | 0.1370 | nan |
| M3_s0 | B | disk_coverage | pixels | 0.2344 | 0.0625 | nan |
| M3_s0 | B | disk_overlap | pixels | -15.4933 | 0.0005 | nan |
| M3_s0 | B | disk_multiplicity | pixels | 0.1293 | 0.3299 | nan |
| M3_s0 | B | brightness | pixels | 1.0000 | 0.0000 | nan |
| M3_s0 | B | kinematic_intensity | pixels | 0.5582 | 0.4579 | nan |
| M3_s0 | B | excess_over_kinematic | pixels | 0.3325 | 0.1601 | nan |
| M3_s0 | B | n_centres | b234+position | 0.5576 | 0.2548 | nan |
| M3_s0 | B | n_strong | b234+position | 0.3638 | 0.1371 | nan |
| M3_s0 | B | disk_coverage | b234+position | 0.4917 | 0.0577 | nan |
| M3_s0 | B | disk_overlap | b234+position | -29.1593 | 0.0006 | nan |
| M3_s0 | B | disk_multiplicity | b234+position | 0.9369 | 0.0744 | nan |
| M3_s0 | B | brightness | b234+position | 0.9594 | 0.0010 | nan |
| M3_s0 | B | kinematic_intensity | b234+position | 0.9379 | 0.1740 | nan |
| M3_s0 | B | excess_over_kinematic | b234+position | 0.7809 | 0.1203 | nan |
| M3_s0 | frame | thickness | cls | nan | 33.2132 | nan |
| M3_s0 | frame | scattered_fraction | cls | 0.5261 | 0.0080 | nan |
| M3_s0 | frame | kinematic_agreement | cls | 0.6136 | 0.0044 | nan |
| M3_s0 | frame | angle | cls | nan | nan | 1.0000 |
| M3_s0 | frame | thickness | mean11 | nan | 12.3207 | nan |
| M3_s0 | frame | scattered_fraction | mean11 | 0.4852 | 0.0084 | nan |
| M3_s0 | frame | kinematic_agreement | mean11 | 0.5760 | 0.0045 | nan |
| M3_s0 | frame | angle | mean11 | nan | nan | 1.0000 |
| M3_s0 | frame | thickness | mean234 | nan | 22.1301 | nan |
| M3_s0 | frame | scattered_fraction | mean234 | 0.8227 | 0.0057 | nan |
| M3_s0 | frame | kinematic_agreement | mean234 | 0.5390 | 0.0047 | nan |
| M3_s0 | frame | angle | mean234 | nan | nan | 1.0000 |
| M3_s0 | frame | thickness | pixels16 | nan | 42.5843 | nan |
| M3_s0 | frame | scattered_fraction | pixels16 | 0.2384 | 0.0119 | nan |
| M3_s0 | frame | kinematic_agreement | pixels16 | 0.2806 | 0.0061 | nan |
| M3_s0 | frame | angle | pixels16 | nan | nan | 0.6667 |
| M4_s0 | A | log_IG | b234 | 0.7612 | 0.1403 | nan |
| M4_s0 | A | a7_z | b234 | 0.6151 | 2.3960 | nan |
| M4_s0 | A | log_disk_intensity | b234 | 0.8910 | 0.0916 | nan |
| M4_s0 | A | brightness | b234 | 0.9230 | 0.0015 | nan |
| M4_s0 | A | log_IG | b234_11 | 0.7614 | 0.1389 | nan |
| M4_s0 | A | a7_z | b234_11 | 0.6138 | 2.4952 | nan |
| M4_s0 | A | log_disk_intensity | b234_11 | 0.8979 | 0.0888 | nan |
| M4_s0 | A | brightness | b234_11 | 0.9345 | 0.0014 | nan |
| M4_s0 | A | log_IG | position | -0.0431 | 0.2636 | nan |
| M4_s0 | A | a7_z | position | -0.0270 | 4.1753 | nan |
| M4_s0 | A | log_disk_intensity | position | -0.0071 | 0.2752 | nan |
| M4_s0 | A | brightness | position | 0.0022 | 0.0060 | nan |
| M4_s0 | A | log_IG | pixels | 0.2898 | 0.2183 | nan |
| M4_s0 | A | a7_z | pixels | 0.2867 | 3.5709 | nan |
| M4_s0 | A | log_disk_intensity | pixels | 0.4091 | 0.2115 | nan |
| M4_s0 | A | brightness | pixels | 1.0000 | 0.0000 | nan |
| M4_s0 | A | log_IG | b234+position | 0.7066 | 0.1547 | nan |
| M4_s0 | A | a7_z | b234+position | 0.5070 | 2.6350 | nan |
| M4_s0 | A | log_disk_intensity | b234+position | 0.8491 | 0.1092 | nan |
| M4_s0 | A | brightness | b234+position | 0.9088 | 0.0016 | nan |
| M4_s0 | B | n_centres | b234 | 0.5808 | 0.2440 | nan |
| M4_s0 | B | n_strong | b234 | 0.3304 | 0.1317 | nan |
| M4_s0 | B | disk_coverage | b234 | 0.4941 | 0.0538 | nan |
| M4_s0 | B | disk_overlap | b234 | -25.0891 | 0.0006 | nan |
| M4_s0 | B | disk_multiplicity | b234 | 0.9433 | 0.0707 | nan |
| M4_s0 | B | brightness | b234 | 0.9669 | 0.0009 | nan |
| M4_s0 | B | kinematic_intensity | b234 | 0.9118 | 0.2010 | nan |
| M4_s0 | B | excess_over_kinematic | b234 | 0.5620 | 0.1756 | nan |
| M4_s0 | B | n_centres | b234_11 | 0.5849 | 0.2450 | nan |
| M4_s0 | B | n_strong | b234_11 | 0.3945 | 0.1284 | nan |
| M4_s0 | B | disk_coverage | b234_11 | 0.5436 | 0.0521 | nan |
| M4_s0 | B | disk_overlap | b234_11 | -26.8160 | 0.0006 | nan |
| M4_s0 | B | disk_multiplicity | b234_11 | 0.9427 | 0.0627 | nan |
| M4_s0 | B | brightness | b234_11 | 0.9698 | 0.0008 | nan |
| M4_s0 | B | kinematic_intensity | b234_11 | 0.9268 | 0.1867 | nan |
| M4_s0 | B | excess_over_kinematic | b234_11 | 0.6777 | 0.1604 | nan |
| M4_s0 | B | n_centres | position | 0.0194 | 0.4610 | nan |
| M4_s0 | B | n_strong | position | 0.0001 | 0.1355 | nan |
| M4_s0 | B | disk_coverage | position | -0.0008 | 0.0671 | nan |
| M4_s0 | B | disk_overlap | position | -2.2581 | 0.0003 | nan |
| M4_s0 | B | disk_multiplicity | position | 0.0065 | 0.3520 | nan |
| M4_s0 | B | brightness | position | 0.2478 | 0.0043 | nan |
| M4_s0 | B | kinematic_intensity | position | 0.1030 | 0.7307 | nan |
| M4_s0 | B | excess_over_kinematic | position | 0.7880 | 0.1037 | nan |
| M4_s0 | B | n_centres | pixels | 0.1386 | 0.4119 | nan |
| M4_s0 | B | n_strong | pixels | 0.2358 | 0.1370 | nan |
| M4_s0 | B | disk_coverage | pixels | 0.2344 | 0.0625 | nan |
| M4_s0 | B | disk_overlap | pixels | -15.4933 | 0.0005 | nan |
| M4_s0 | B | disk_multiplicity | pixels | 0.1293 | 0.3299 | nan |
| M4_s0 | B | brightness | pixels | 1.0000 | 0.0000 | nan |
| M4_s0 | B | kinematic_intensity | pixels | 0.5582 | 0.4579 | nan |
| M4_s0 | B | excess_over_kinematic | pixels | 0.3325 | 0.1601 | nan |
| M4_s0 | B | n_centres | b234+position | 0.5576 | 0.2548 | nan |
| M4_s0 | B | n_strong | b234+position | 0.3639 | 0.1371 | nan |
| M4_s0 | B | disk_coverage | b234+position | 0.4917 | 0.0577 | nan |
| M4_s0 | B | disk_overlap | b234+position | -29.1585 | 0.0006 | nan |
| M4_s0 | B | disk_multiplicity | b234+position | 0.9368 | 0.0744 | nan |
| M4_s0 | B | brightness | b234+position | 0.9594 | 0.0010 | nan |
| M4_s0 | B | kinematic_intensity | b234+position | 0.9379 | 0.1740 | nan |
| M4_s0 | B | excess_over_kinematic | b234+position | 0.7810 | 0.1203 | nan |
| M4_s0 | frame | thickness | cls | nan | 33.1989 | nan |
| M4_s0 | frame | scattered_fraction | cls | 0.5259 | 0.0080 | nan |
| M4_s0 | frame | kinematic_agreement | cls | 0.6137 | 0.0044 | nan |
| M4_s0 | frame | angle | cls | nan | nan | 1.0000 |
| M4_s0 | frame | thickness | mean11 | nan | 12.3137 | nan |
| M4_s0 | frame | scattered_fraction | mean11 | 0.4855 | 0.0084 | nan |
| M4_s0 | frame | kinematic_agreement | mean11 | 0.5761 | 0.0045 | nan |
| M4_s0 | frame | angle | mean11 | nan | nan | 1.0000 |
| M4_s0 | frame | thickness | mean234 | nan | 22.1361 | nan |
| M4_s0 | frame | scattered_fraction | mean234 | 0.8227 | 0.0057 | nan |
| M4_s0 | frame | kinematic_agreement | mean234 | 0.5390 | 0.0047 | nan |
| M4_s0 | frame | angle | mean234 | nan | nan | 1.0000 |
| M4_s0 | frame | thickness | pixels16 | nan | 42.5843 | nan |
| M4_s0 | frame | scattered_fraction | pixels16 | 0.2384 | 0.0119 | nan |
| M4_s0 | frame | kinematic_agreement | pixels16 | 0.2806 | 0.0061 | nan |
| M4_s0 | frame | angle | pixels16 | nan | nan | 0.6667 |

Block curves, condition heatmaps (angle, depth bins, clean/counted, strength, kinematic agreement, overlap), the 4 mrad overlap breakdown, 15-NN recovery, PCA/k-means and the translation check are in the executed notebook and `tables/`. UMAP: not available in the pinned environment (omitted).

## SSL trajectories, Gram influence and integrity

| seed | trajectory | updates | skipped | final_total | final_dino | final_ibot | mean_gram_when_active | mean_gram_grad_share | final_drift_vs_pretrained | anchor_digest | fork_digest | encoder_digest |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s0 | M1 | 6 | 0 | 19.8569 | 11.2491 | 8.4455 | 0.0001 | 0.0467 | 0.0000 | a4f9a61fe54bebe4 | e4d1d74b18edc235 | 3ed51a1c4a7d39ca |
| s0 | M2 | 6 | 0 | 19.8530 | 11.2474 | 8.4451 | 0.0001 | 0.0585 | 0.0000 | 2cba77efacc88f9c |  | 41acee767c0c7837 |
| s0 | M3 | 6 | 0 | 19.8567 | 11.2491 | 8.4455 | nan | nan | 0.0000 | a4f9a61fe54bebe4 | e4d1d74b18edc235 | a5167c01428b7131 |
| s0 | M4 | 6 | 0 | 19.8652 | 11.2484 | 8.4494 | 0.0000 | 0.0170 | 0.0000 | a78270fcdb1efe79 |  | da86ad5b0b7c5246 |
| s0 | trunk13 | 4 | 0 | 19.6068 | 11.1416 | 8.4313 | nan | nan | 0.0000 | a4f9a61fe54bebe4 | e4d1d74b18edc235 |  |

- Matrix coverage: 120 / 120 cells, complete = True.
- Integrity: {"matrix_complete": true, "no_invalid_scores": true}.
- Small-batch head overfit on frozen M0 features: loss 2.550 -> 0.972 over 30 updates on 2 frames (drop 0.62, required 0.10, passed = True).
- Excluded frames: {"both_empty": 0, "zero_mass_flagged": 0}; excluded references: `tables/excluded_references.csv`.

## Evidence

- `run_manifest.json` (written before scoring), `decision.json`, `tables/*.csv|parquet`, `checks/`, `benchmark.json`, `PROGRESS.md`, `logs/`, `V4_results.executed.ipynb`.
- Bulky outputs (checkpoints, encoders, heads, per-frame scores): `/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset/outputs/runs/v4/_check-20261220T205130Z`.
- Independent recomputation of the primary effect: `independent_check/` (when run by the batch script).
