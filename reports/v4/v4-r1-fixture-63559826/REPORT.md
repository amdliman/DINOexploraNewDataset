# V4 — Does physics-guided DINOv3 adaptation improve Bragg localization?

Run `v4-r1-fixture-63559826` · profile `check` · generated 2026-12-20T21:45:34Z · code `4761a1984db8` (dirty tree)

> **SYNTHETIC CHECK RUN.** Every number below comes from the synthetic `--check` fixture with tiny budgets. It exercises the code path only and carries no scientific meaning.

## Decision (exploratory)

**Verdict for the primary contrast (M1 − M0, 21 labeled families, physical composite): USEFUL GAIN EXCLUDED.**

- ΔS = +0.000 [+0.000, +0.000] (paired 95% percentile interval, 50 resamples of the 7 development families). Rule: promising needs ΔS ≥ +0.030, lower bound > 0 and weak-recall lower bound ≥ -0.010; useful gain excluded if the upper bound < +0.030.
- Full interval clears +0.030: no. Evidence of harm (whole interval below 0): no.
- Weak recall (bottom third by within-frame I_G, 2 px, operating point) Δ = -0.001 [-0.001, -0.000] — weak-reflection harm flagged.
- patch-projection training (M1-M2 @21): ΔS = +0.000 [+0.000, +0.000], resolved
- Gram anchoring (M1-M3 @21): ΔS = -0.000 [-0.000, +0.000], unresolved
- physical views (M1-M4 @21): ΔS = +0.000 [+0.000, +0.000], resolved
- Label efficiency: M1 − M0 at seven labeled families ΔS = -0.000 [-0.000, +0.000]; M1 at seven vs M0 at 21 (remaining gap, descriptive) ΔS = +0.001 [-0.000, +0.002].
- Supporting benchmarks: ΔIR-AP = -0.000 [-0.000, +0.000] (target +0.010: not reached); offset R² (2+3+4 probe, clean) Δ = +0.000 [+0.000, +0.000] (target +0.05: not reached); conditional offset RMSE relative change = -0.000 (target −10%: not reached).
- 4 mrad: ΔS (physical) = -0.000 [-0.000, +0.000]; high-overlap recall Δ = n/a [n/a, n/a] overall, n/a [n/a, n/a] at 4 mrad.
- All comparisons are exploratory and condition on the chosen seeds and panels. Seven development families limit generalization; intervals resample families only.

## Short answer for Iman

Verdict: **useful gain excluded**. M1 vs M0 (21 families, physical composite): ΔS +0.000 [+0.000, +0.000]. Changes that helped (resolved, positive): M1-M2 (+0.000 [+0.000, +0.000]), M1-M4 (+0.000 [+0.000, +0.000]); resolved harms: none. At 4 mrad ΔS -0.000 [-0.000, +0.000]; high-overlap recall Δ n/a [n/a, n/a]. Seven-family budget: M1 − M0 ΔS -0.000 [-0.000, +0.000]. Main limitation: seven development families (wide family-level intervals) and one synthetic-to-simulation domain. Recommendation: Stop pursuing this SSL recipe for detection gains of practical size; keep the frozen pretrained encoder (M0) with the new head as the baseline.

## Question 2 — complete Bragg peak sets

S (δ = 2 px, strengths in the same units, exact maximum-weight partial assignment) per frame, frame-mean per family and condition, physical composite (defocus signs averaged, then defocus, astigmatism and convergence ×1.05 equally), equal-weight families. Clean and nominal counted are shown separately. Secondary: δ = 1 and 4 px, fourth-root strengths, and the frozen training scaling factor (S_scaled, a separate diagnostic). Operating point: confidence ≥ 0.5, NMS 3 px, refined positions inside the valid support.

### Contrasts (paired family bootstrap)

| contrast | condition | endpoint | a | b | delta | lo | hi | resolved |
|---|---|---|---|---|---|---|---|---|
| M1-M0 @21 | physical | S | 0.0173 | 0.0173 | 0.0000 | 0.0000 | 0.0000 | True |
| M1-M0 @21 | physical | S_d1 | 0.0043 | 0.0043 | 0.0000 | 0.0000 | 0.0000 | True |
| M1-M0 @21 | physical | S_d4 | 0.0477 | 0.0477 | 0.0000 | 0.0000 | 0.0001 | True |
| M1-M0 @21 | physical | S_root4 | 0.0205 | 0.0204 | 0.0000 | 0.0000 | 0.0000 | True |
| M1-M0 @21 | physical | S_scaled | 0.0144 | 0.0144 | 0.0000 | 0.0000 | 0.0000 | True |
| M1-M0 @21 | physical | recall | 0.5498 | 0.5496 | 0.0001 | -0.0002 | 0.0005 | False |
| M1-M0 @21 | physical | precision | 0.0332 | 0.0332 | 0.0000 | 0.0000 | 0.0000 | True |
| M1-M0 @21 | physical | weak_recall | 0.6044 | 0.6052 | -0.0008 | -0.0014 | -0.0003 | True |
| M1-M0 @21 | physical | matched_rmse_px | 1.3910 | 1.3912 | -0.0003 | -0.0006 | 0.0001 | False |
| M1-M0 @21 | physical | strength_mae | 0.7897 | 0.7894 | 0.0002 | -0.0005 | 0.0010 | False |
| M1-M0 @21 | physical | mass_ratio | 9.4557 | 9.4576 | -0.0019 | -0.0034 | 0.0001 | False |
| M1-M0 @21 | clean | S | 0.0176 | 0.0177 | -0.0001 | -0.0001 | -0.0000 | True |
| M1-M0 @21 | clean | S_d1 | 0.0045 | 0.0045 | -0.0000 | -0.0001 | -0.0000 | True |
| M1-M0 @21 | clean | S_d4 | 0.0480 | 0.0480 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M0 @21 | clean | S_root4 | 0.0208 | 0.0209 | -0.0001 | -0.0001 | -0.0000 | True |
| M1-M0 @21 | clean | S_scaled | 0.0146 | 0.0147 | -0.0001 | -0.0001 | -0.0000 | True |
| M1-M0 @21 | clean | recall | 0.5504 | 0.5524 | -0.0020 | -0.0036 | -0.0008 | True |
| M1-M0 @21 | clean | precision | 0.0333 | 0.0334 | -0.0001 | -0.0002 | 0.0000 | False |
| M1-M0 @21 | clean | weak_recall | 0.6114 | 0.6129 | -0.0015 | -0.0031 | 0.0000 | False |
| M1-M0 @21 | clean | matched_rmse_px | 1.3818 | 1.3812 | 0.0006 | -0.0011 | 0.0019 | False |
| M1-M0 @21 | clean | strength_mae | 0.7902 | 0.7922 | -0.0019 | -0.0075 | 0.0011 | False |
| M1-M0 @21 | clean | mass_ratio | 9.4145 | 9.4197 | -0.0052 | -0.0085 | -0.0027 | True |
| M1-M0 @21 | nominal_counted | S | 0.0176 | 0.0176 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M0 @21 | nominal_counted | S_d1 | 0.0044 | 0.0045 | -0.0000 | -0.0001 | -0.0000 | True |
| M1-M0 @21 | nominal_counted | S_d4 | 0.0479 | 0.0479 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @21 | nominal_counted | S_root4 | 0.0207 | 0.0207 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M0 @21 | nominal_counted | S_scaled | 0.0146 | 0.0146 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M0 @21 | nominal_counted | recall | 0.5496 | 0.5510 | -0.0013 | -0.0021 | -0.0005 | True |
| M1-M0 @21 | nominal_counted | precision | 0.0333 | 0.0333 | -0.0000 | -0.0001 | -0.0000 | True |
| M1-M0 @21 | nominal_counted | weak_recall | 0.6062 | 0.6070 | -0.0008 | -0.0016 | 0.0000 | False |
| M1-M0 @21 | nominal_counted | matched_rmse_px | 1.3838 | 1.3844 | -0.0005 | -0.0015 | 0.0006 | False |
| M1-M0 @21 | nominal_counted | strength_mae | 0.7964 | 0.7951 | 0.0012 | 0.0000 | 0.0023 | True |
| M1-M0 @21 | nominal_counted | mass_ratio | 9.4121 | 9.4168 | -0.0047 | -0.0077 | -0.0022 | True |
| M1-M0 @21 | defocus_p_B | S | 0.0172 | 0.0172 | -0.0000 | -0.0001 | 0.0001 | False |
| M1-M0 @21 | defocus_p_B | S_d1 | 0.0043 | 0.0043 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M0 @21 | defocus_p_B | S_d4 | 0.0476 | 0.0477 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M0 @21 | defocus_p_B | S_root4 | 0.0203 | 0.0203 | -0.0000 | -0.0001 | 0.0001 | False |
| M1-M0 @21 | defocus_p_B | S_scaled | 0.0143 | 0.0143 | -0.0000 | -0.0001 | 0.0001 | False |
| M1-M0 @21 | defocus_p_B | recall | 0.5457 | 0.5460 | -0.0003 | -0.0008 | 0.0007 | False |
| M1-M0 @21 | defocus_p_B | precision | 0.0330 | 0.0330 | -0.0000 | -0.0000 | 0.0001 | False |
| M1-M0 @21 | defocus_p_B | weak_recall | 0.6018 | 0.6037 | -0.0019 | -0.0052 | 0.0010 | False |
| M1-M0 @21 | defocus_p_B | matched_rmse_px | 1.3910 | 1.3905 | 0.0005 | -0.0016 | 0.0021 | False |
| M1-M0 @21 | defocus_p_B | strength_mae | 0.7920 | 0.7905 | 0.0015 | -0.0011 | 0.0050 | False |
| M1-M0 @21 | defocus_p_B | mass_ratio | 9.4561 | 9.4569 | -0.0008 | -0.0027 | 0.0012 | False |
| M1-M0 @21 | defocus_m_C | S | 0.0172 | 0.0172 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M0 @21 | defocus_m_C | S_d1 | 0.0042 | 0.0042 | 0.0000 | 0.0000 | 0.0000 | True |
| M1-M0 @21 | defocus_m_C | S_d4 | 0.0476 | 0.0476 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @21 | defocus_m_C | S_root4 | 0.0203 | 0.0203 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M0 @21 | defocus_m_C | S_scaled | 0.0143 | 0.0143 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @21 | defocus_m_C | recall | 0.5485 | 0.5477 | 0.0007 | -0.0009 | 0.0021 | False |
| M1-M0 @21 | defocus_m_C | precision | 0.0331 | 0.0331 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M0 @21 | defocus_m_C | weak_recall | 0.6023 | 0.6023 | 0.0000 | -0.0019 | 0.0029 | False |
| M1-M0 @21 | defocus_m_C | matched_rmse_px | 1.3924 | 1.3920 | 0.0003 | -0.0009 | 0.0014 | False |
| M1-M0 @21 | defocus_m_C | strength_mae | 0.7861 | 0.7838 | 0.0023 | 0.0001 | 0.0041 | True |
| M1-M0 @21 | defocus_m_C | mass_ratio | 9.4800 | 9.4813 | -0.0013 | -0.0040 | 0.0021 | False |
| M1-M0 @21 | astig_D | S | 0.0171 | 0.0171 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @21 | astig_D | S_d1 | 0.0042 | 0.0042 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @21 | astig_D | S_d4 | 0.0476 | 0.0476 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M0 @21 | astig_D | S_root4 | 0.0203 | 0.0202 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @21 | astig_D | S_scaled | 0.0142 | 0.0142 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @21 | astig_D | recall | 0.5504 | 0.5504 | 0.0000 | -0.0009 | 0.0007 | False |
| M1-M0 @21 | astig_D | precision | 0.0332 | 0.0332 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M0 @21 | astig_D | weak_recall | 0.6052 | 0.6067 | -0.0015 | -0.0034 | 0.0000 | False |
| M1-M0 @21 | astig_D | matched_rmse_px | 1.3965 | 1.3966 | -0.0001 | -0.0007 | 0.0005 | False |
| M1-M0 @21 | astig_D | strength_mae | 0.7896 | 0.7897 | -0.0001 | -0.0009 | 0.0009 | False |
| M1-M0 @21 | astig_D | mass_ratio | 9.4589 | 9.4605 | -0.0016 | -0.0053 | 0.0019 | False |
| M1-M0 @21 | alpha105_E | S | 0.0176 | 0.0176 | 0.0000 | 0.0000 | 0.0001 | True |
| M1-M0 @21 | alpha105_E | S_d1 | 0.0045 | 0.0045 | 0.0000 | 0.0000 | 0.0000 | True |
| M1-M0 @21 | alpha105_E | S_d4 | 0.0479 | 0.0478 | 0.0001 | 0.0000 | 0.0001 | True |
| M1-M0 @21 | alpha105_E | S_root4 | 0.0208 | 0.0207 | 0.0001 | 0.0000 | 0.0001 | True |
| M1-M0 @21 | alpha105_E | S_scaled | 0.0147 | 0.0146 | 0.0000 | 0.0000 | 0.0001 | True |
| M1-M0 @21 | alpha105_E | recall | 0.5518 | 0.5516 | 0.0002 | -0.0014 | 0.0013 | False |
| M1-M0 @21 | alpha105_E | precision | 0.0333 | 0.0333 | 0.0000 | -0.0001 | 0.0001 | False |
| M1-M0 @21 | alpha105_E | weak_recall | 0.6060 | 0.6059 | 0.0001 | -0.0021 | 0.0016 | False |
| M1-M0 @21 | alpha105_E | matched_rmse_px | 1.3847 | 1.3858 | -0.0011 | -0.0021 | -0.0002 | True |
| M1-M0 @21 | alpha105_E | strength_mae | 0.7903 | 0.7914 | -0.0011 | -0.0026 | 0.0005 | False |
| M1-M0 @21 | alpha105_E | mass_ratio | 9.4401 | 9.4431 | -0.0029 | -0.0063 | 0.0015 | False |
| M1-M2 @21 | physical | S | 0.0173 | 0.0173 | 0.0000 | 0.0000 | 0.0001 | True |
| M1-M2 @21 | physical | S_d1 | 0.0043 | 0.0043 | 0.0000 | 0.0000 | 0.0000 | True |
| M1-M2 @21 | physical | S_d4 | 0.0477 | 0.0477 | 0.0000 | 0.0000 | 0.0001 | True |
| M1-M2 @21 | physical | S_root4 | 0.0205 | 0.0204 | 0.0000 | 0.0000 | 0.0001 | True |
| M1-M2 @21 | physical | S_scaled | 0.0144 | 0.0144 | 0.0000 | 0.0000 | 0.0000 | True |
| M1-M2 @21 | physical | recall | 0.5498 | 0.5491 | 0.0006 | 0.0001 | 0.0011 | True |
| M1-M2 @21 | physical | precision | 0.0332 | 0.0332 | 0.0000 | 0.0000 | 0.0001 | True |
| M1-M2 @21 | physical | weak_recall | 0.6044 | 0.6041 | 0.0003 | -0.0003 | 0.0009 | False |
| M1-M2 @21 | physical | matched_rmse_px | 1.3910 | 1.3914 | -0.0005 | -0.0009 | -0.0001 | True |
| M1-M2 @21 | physical | strength_mae | 0.7897 | 0.7901 | -0.0004 | -0.0011 | 0.0002 | False |
| M1-M2 @21 | physical | mass_ratio | 9.4557 | 9.4559 | -0.0002 | -0.0014 | 0.0011 | False |
| M1-M2 @21 | clean | S | 0.0176 | 0.0177 | -0.0001 | -0.0001 | -0.0000 | True |
| M1-M2 @21 | clean | S_d1 | 0.0045 | 0.0045 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M2 @21 | clean | S_d4 | 0.0480 | 0.0480 | -0.0001 | -0.0001 | 0.0000 | False |
| M1-M2 @21 | clean | S_root4 | 0.0208 | 0.0209 | -0.0001 | -0.0001 | 0.0000 | False |
| M1-M2 @21 | clean | S_scaled | 0.0146 | 0.0147 | -0.0001 | -0.0001 | -0.0000 | True |
| M1-M2 @21 | clean | recall | 0.5504 | 0.5515 | -0.0011 | -0.0019 | -0.0004 | True |
| M1-M2 @21 | clean | precision | 0.0333 | 0.0334 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M2 @21 | clean | weak_recall | 0.6114 | 0.6114 | 0.0000 | 0.0000 | 0.0000 | False |
| M1-M2 @21 | clean | matched_rmse_px | 1.3818 | 1.3809 | 0.0010 | 0.0001 | 0.0022 | True |
| M1-M2 @21 | clean | strength_mae | 0.7902 | 0.7924 | -0.0021 | -0.0081 | 0.0011 | False |
| M1-M2 @21 | clean | mass_ratio | 9.4145 | 9.4170 | -0.0025 | -0.0058 | -0.0002 | True |
| M1-M2 @21 | nominal_counted | S | 0.0176 | 0.0176 | 0.0000 | -0.0001 | 0.0001 | False |
| M1-M2 @21 | nominal_counted | S_d1 | 0.0044 | 0.0044 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M2 @21 | nominal_counted | S_d4 | 0.0479 | 0.0479 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M2 @21 | nominal_counted | S_root4 | 0.0207 | 0.0207 | 0.0000 | -0.0001 | 0.0001 | False |
| M1-M2 @21 | nominal_counted | S_scaled | 0.0146 | 0.0146 | 0.0000 | -0.0001 | 0.0001 | False |
| M1-M2 @21 | nominal_counted | recall | 0.5496 | 0.5501 | -0.0005 | -0.0018 | 0.0007 | False |
| M1-M2 @21 | nominal_counted | precision | 0.0333 | 0.0333 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M2 @21 | nominal_counted | weak_recall | 0.6062 | 0.6070 | -0.0008 | -0.0016 | 0.0000 | False |
| M1-M2 @21 | nominal_counted | matched_rmse_px | 1.3838 | 1.3847 | -0.0008 | -0.0020 | 0.0002 | False |
| M1-M2 @21 | nominal_counted | strength_mae | 0.7964 | 0.7957 | 0.0007 | -0.0005 | 0.0019 | False |
| M1-M2 @21 | nominal_counted | mass_ratio | 9.4121 | 9.4141 | -0.0019 | -0.0050 | 0.0001 | False |
| M1-M2 @21 | defocus_p_B | S | 0.0172 | 0.0172 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M2 @21 | defocus_p_B | S_d1 | 0.0043 | 0.0043 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M2 @21 | defocus_p_B | S_d4 | 0.0476 | 0.0476 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M2 @21 | defocus_p_B | S_root4 | 0.0203 | 0.0203 | -0.0000 | -0.0000 | 0.0001 | False |
| M1-M2 @21 | defocus_p_B | S_scaled | 0.0143 | 0.0142 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M2 @21 | defocus_p_B | recall | 0.5457 | 0.5460 | -0.0003 | -0.0005 | 0.0000 | False |
| M1-M2 @21 | defocus_p_B | precision | 0.0330 | 0.0330 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M2 @21 | defocus_p_B | weak_recall | 0.6018 | 0.6035 | -0.0017 | -0.0034 | 0.0000 | False |
| M1-M2 @21 | defocus_p_B | matched_rmse_px | 1.3910 | 1.3912 | -0.0002 | -0.0016 | 0.0009 | False |
| M1-M2 @21 | defocus_p_B | strength_mae | 0.7920 | 0.7901 | 0.0018 | -0.0001 | 0.0047 | False |
| M1-M2 @21 | defocus_p_B | mass_ratio | 9.4561 | 9.4564 | -0.0003 | -0.0018 | 0.0016 | False |
| M1-M2 @21 | defocus_m_C | S | 0.0172 | 0.0172 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M2 @21 | defocus_m_C | S_d1 | 0.0042 | 0.0042 | 0.0000 | 0.0000 | 0.0000 | True |
| M1-M2 @21 | defocus_m_C | S_d4 | 0.0476 | 0.0476 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M2 @21 | defocus_m_C | S_root4 | 0.0203 | 0.0203 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M2 @21 | defocus_m_C | S_scaled | 0.0143 | 0.0143 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M2 @21 | defocus_m_C | recall | 0.5485 | 0.5474 | 0.0010 | -0.0005 | 0.0029 | False |
| M1-M2 @21 | defocus_m_C | precision | 0.0331 | 0.0331 | 0.0001 | -0.0000 | 0.0001 | False |
| M1-M2 @21 | defocus_m_C | weak_recall | 0.6023 | 0.6004 | 0.0019 | 0.0000 | 0.0057 | False |
| M1-M2 @21 | defocus_m_C | matched_rmse_px | 1.3924 | 1.3924 | -0.0001 | -0.0004 | 0.0003 | False |
| M1-M2 @21 | defocus_m_C | strength_mae | 0.7861 | 0.7859 | 0.0002 | -0.0025 | 0.0020 | False |
| M1-M2 @21 | defocus_m_C | mass_ratio | 9.4800 | 9.4805 | -0.0004 | -0.0020 | 0.0011 | False |
| M1-M2 @21 | astig_D | S | 0.0171 | 0.0171 | 0.0000 | 0.0000 | 0.0001 | True |
| M1-M2 @21 | astig_D | S_d1 | 0.0042 | 0.0042 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M2 @21 | astig_D | S_d4 | 0.0476 | 0.0476 | 0.0000 | 0.0000 | 0.0000 | True |
| M1-M2 @21 | astig_D | S_root4 | 0.0203 | 0.0202 | 0.0000 | 0.0000 | 0.0001 | True |
| M1-M2 @21 | astig_D | S_scaled | 0.0142 | 0.0142 | 0.0000 | 0.0000 | 0.0000 | True |
| M1-M2 @21 | astig_D | recall | 0.5504 | 0.5496 | 0.0008 | 0.0002 | 0.0014 | True |
| M1-M2 @21 | astig_D | precision | 0.0332 | 0.0332 | 0.0001 | 0.0000 | 0.0001 | True |
| M1-M2 @21 | astig_D | weak_recall | 0.6052 | 0.6052 | 0.0000 | 0.0000 | 0.0000 | False |
| M1-M2 @21 | astig_D | matched_rmse_px | 1.3965 | 1.3965 | 0.0001 | -0.0004 | 0.0004 | False |
| M1-M2 @21 | astig_D | strength_mae | 0.7896 | 0.7902 | -0.0006 | -0.0014 | -0.0000 | True |
| M1-M2 @21 | astig_D | mass_ratio | 9.4589 | 9.4597 | -0.0008 | -0.0033 | 0.0010 | False |
| M1-M2 @21 | alpha105_E | S | 0.0176 | 0.0176 | 0.0001 | 0.0000 | 0.0001 | True |
| M1-M2 @21 | alpha105_E | S_d1 | 0.0045 | 0.0045 | 0.0000 | 0.0000 | 0.0000 | True |
| M1-M2 @21 | alpha105_E | S_d4 | 0.0479 | 0.0478 | 0.0001 | 0.0000 | 0.0001 | True |
| M1-M2 @21 | alpha105_E | S_root4 | 0.0208 | 0.0207 | 0.0001 | 0.0000 | 0.0001 | True |
| M1-M2 @21 | alpha105_E | S_scaled | 0.0147 | 0.0146 | 0.0001 | 0.0000 | 0.0001 | True |
| M1-M2 @21 | alpha105_E | recall | 0.5518 | 0.5511 | 0.0007 | -0.0006 | 0.0021 | False |
| M1-M2 @21 | alpha105_E | precision | 0.0333 | 0.0333 | 0.0001 | -0.0000 | 0.0001 | False |
| M1-M2 @21 | alpha105_E | weak_recall | 0.6060 | 0.6052 | 0.0008 | 0.0000 | 0.0016 | False |
| M1-M2 @21 | alpha105_E | matched_rmse_px | 1.3847 | 1.3860 | -0.0013 | -0.0023 | -0.0006 | True |
| M1-M2 @21 | alpha105_E | strength_mae | 0.7903 | 0.7919 | -0.0016 | -0.0027 | -0.0002 | True |
| M1-M2 @21 | alpha105_E | mass_ratio | 9.4401 | 9.4397 | 0.0004 | -0.0024 | 0.0046 | False |
| M1-M3 @21 | physical | S | 0.0173 | 0.0173 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | physical | S_d1 | 0.0043 | 0.0043 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | physical | S_d4 | 0.0477 | 0.0477 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | physical | S_root4 | 0.0205 | 0.0205 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | physical | S_scaled | 0.0144 | 0.0144 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | physical | recall | 0.5498 | 0.5497 | 0.0000 | 0.0000 | 0.0001 | False |
| M1-M3 @21 | physical | precision | 0.0332 | 0.0332 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | physical | weak_recall | 0.6044 | 0.6043 | 0.0001 | 0.0000 | 0.0004 | False |
| M1-M3 @21 | physical | matched_rmse_px | 1.3910 | 1.3909 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M3 @21 | physical | strength_mae | 0.7897 | 0.7897 | -0.0000 | -0.0001 | -0.0000 | True |
| M1-M3 @21 | physical | mass_ratio | 9.4557 | 9.4555 | 0.0002 | -0.0001 | 0.0005 | False |
| M1-M3 @21 | clean | S | 0.0176 | 0.0176 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | clean | S_d1 | 0.0045 | 0.0045 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | clean | S_d4 | 0.0480 | 0.0480 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | clean | S_root4 | 0.0208 | 0.0208 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | clean | S_scaled | 0.0146 | 0.0146 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | clean | recall | 0.5504 | 0.5504 | 0.0000 | 0.0000 | 0.0000 | False |
| M1-M3 @21 | clean | precision | 0.0333 | 0.0333 | 0.0000 | 0.0000 | 0.0000 | False |
| M1-M3 @21 | clean | weak_recall | 0.6114 | 0.6114 | 0.0000 | 0.0000 | 0.0000 | False |
| M1-M3 @21 | clean | matched_rmse_px | 1.3818 | 1.3818 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | clean | strength_mae | 0.7902 | 0.7902 | -0.0000 | -0.0000 | -0.0000 | True |
| M1-M3 @21 | clean | mass_ratio | 9.4145 | 9.4146 | -0.0001 | -0.0005 | 0.0000 | False |
| M1-M3 @21 | nominal_counted | S | 0.0176 | 0.0176 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | nominal_counted | S_d1 | 0.0044 | 0.0044 | -0.0000 | -0.0000 | -0.0000 | True |
| M1-M3 @21 | nominal_counted | S_d4 | 0.0479 | 0.0479 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | nominal_counted | S_root4 | 0.0207 | 0.0207 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | nominal_counted | S_scaled | 0.0146 | 0.0146 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | nominal_counted | recall | 0.5496 | 0.5496 | 0.0000 | 0.0000 | 0.0000 | False |
| M1-M3 @21 | nominal_counted | precision | 0.0333 | 0.0333 | 0.0000 | 0.0000 | 0.0000 | False |
| M1-M3 @21 | nominal_counted | weak_recall | 0.6062 | 0.6062 | 0.0000 | 0.0000 | 0.0000 | False |
| M1-M3 @21 | nominal_counted | matched_rmse_px | 1.3838 | 1.3838 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | nominal_counted | strength_mae | 0.7964 | 0.7964 | -0.0000 | -0.0000 | -0.0000 | True |
| M1-M3 @21 | nominal_counted | mass_ratio | 9.4121 | 9.4121 | 0.0000 | 0.0000 | 0.0001 | True |
| M1-M3 @21 | defocus_p_B | S | 0.0172 | 0.0172 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | defocus_p_B | S_d1 | 0.0043 | 0.0043 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | defocus_p_B | S_d4 | 0.0476 | 0.0476 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | defocus_p_B | S_root4 | 0.0203 | 0.0203 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | defocus_p_B | S_scaled | 0.0143 | 0.0143 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | defocus_p_B | recall | 0.5457 | 0.5454 | 0.0002 | 0.0000 | 0.0007 | False |
| M1-M3 @21 | defocus_p_B | precision | 0.0330 | 0.0330 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | defocus_p_B | weak_recall | 0.6018 | 0.6011 | 0.0007 | 0.0000 | 0.0021 | False |
| M1-M3 @21 | defocus_p_B | matched_rmse_px | 1.3910 | 1.3907 | 0.0003 | -0.0000 | 0.0009 | False |
| M1-M3 @21 | defocus_p_B | strength_mae | 0.7920 | 0.7922 | -0.0002 | -0.0006 | -0.0000 | True |
| M1-M3 @21 | defocus_p_B | mass_ratio | 9.4561 | 9.4561 | -0.0000 | -0.0006 | 0.0005 | False |
| M1-M3 @21 | defocus_m_C | S | 0.0172 | 0.0172 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | defocus_m_C | S_d1 | 0.0042 | 0.0042 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | defocus_m_C | S_d4 | 0.0476 | 0.0476 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | defocus_m_C | S_root4 | 0.0203 | 0.0203 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | defocus_m_C | S_scaled | 0.0143 | 0.0143 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | defocus_m_C | recall | 0.5485 | 0.5485 | 0.0000 | 0.0000 | 0.0000 | False |
| M1-M3 @21 | defocus_m_C | precision | 0.0331 | 0.0331 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | defocus_m_C | weak_recall | 0.6023 | 0.6023 | 0.0000 | 0.0000 | 0.0000 | False |
| M1-M3 @21 | defocus_m_C | matched_rmse_px | 1.3924 | 1.3924 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | defocus_m_C | strength_mae | 0.7861 | 0.7861 | -0.0000 | -0.0000 | -0.0000 | True |
| M1-M3 @21 | defocus_m_C | mass_ratio | 9.4800 | 9.4798 | 0.0002 | -0.0001 | 0.0004 | False |
| M1-M3 @21 | astig_D | S | 0.0171 | 0.0171 | 0.0000 | 0.0000 | 0.0000 | True |
| M1-M3 @21 | astig_D | S_d1 | 0.0042 | 0.0042 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | astig_D | S_d4 | 0.0476 | 0.0476 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | astig_D | S_root4 | 0.0203 | 0.0203 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | astig_D | S_scaled | 0.0142 | 0.0142 | 0.0000 | 0.0000 | 0.0000 | True |
| M1-M3 @21 | astig_D | recall | 0.5504 | 0.5504 | 0.0000 | 0.0000 | 0.0000 | False |
| M1-M3 @21 | astig_D | precision | 0.0332 | 0.0332 | 0.0000 | 0.0000 | 0.0000 | False |
| M1-M3 @21 | astig_D | weak_recall | 0.6052 | 0.6052 | 0.0000 | 0.0000 | 0.0000 | False |
| M1-M3 @21 | astig_D | matched_rmse_px | 1.3965 | 1.3965 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | astig_D | strength_mae | 0.7896 | 0.7896 | -0.0000 | -0.0000 | -0.0000 | True |
| M1-M3 @21 | astig_D | mass_ratio | 9.4589 | 9.4590 | -0.0002 | -0.0005 | 0.0000 | False |
| M1-M3 @21 | alpha105_E | S | 0.0176 | 0.0176 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | alpha105_E | S_d1 | 0.0045 | 0.0045 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | alpha105_E | S_d4 | 0.0479 | 0.0479 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | alpha105_E | S_root4 | 0.0208 | 0.0208 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | alpha105_E | S_scaled | 0.0147 | 0.0147 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | alpha105_E | recall | 0.5518 | 0.5518 | 0.0000 | 0.0000 | 0.0000 | False |
| M1-M3 @21 | alpha105_E | precision | 0.0333 | 0.0333 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | alpha105_E | weak_recall | 0.6060 | 0.6060 | 0.0000 | 0.0000 | 0.0000 | False |
| M1-M3 @21 | alpha105_E | matched_rmse_px | 1.3847 | 1.3847 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | alpha105_E | strength_mae | 0.7903 | 0.7903 | -0.0000 | -0.0000 | -0.0000 | True |
| M1-M3 @21 | alpha105_E | mass_ratio | 9.4401 | 9.4396 | 0.0006 | 0.0000 | 0.0013 | True |
| M1-M4 @21 | physical | S | 0.0173 | 0.0173 | 0.0000 | 0.0000 | 0.0001 | True |
| M1-M4 @21 | physical | S_d1 | 0.0043 | 0.0043 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M4 @21 | physical | S_d4 | 0.0477 | 0.0477 | 0.0000 | 0.0000 | 0.0001 | True |
| M1-M4 @21 | physical | S_root4 | 0.0205 | 0.0204 | 0.0000 | 0.0000 | 0.0001 | True |
| M1-M4 @21 | physical | S_scaled | 0.0144 | 0.0144 | 0.0000 | 0.0000 | 0.0000 | True |
| M1-M4 @21 | physical | recall | 0.5498 | 0.5491 | 0.0007 | 0.0001 | 0.0014 | True |
| M1-M4 @21 | physical | precision | 0.0332 | 0.0332 | 0.0001 | 0.0000 | 0.0001 | True |
| M1-M4 @21 | physical | weak_recall | 0.6044 | 0.6041 | 0.0003 | -0.0005 | 0.0012 | False |
| M1-M4 @21 | physical | matched_rmse_px | 1.3910 | 1.3914 | -0.0005 | -0.0010 | 0.0001 | False |
| M1-M4 @21 | physical | strength_mae | 0.7897 | 0.7898 | -0.0002 | -0.0013 | 0.0010 | False |
| M1-M4 @21 | physical | mass_ratio | 9.4557 | 9.4577 | -0.0020 | -0.0034 | -0.0004 | True |
| M1-M4 @21 | clean | S | 0.0176 | 0.0177 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M4 @21 | clean | S_d1 | 0.0045 | 0.0045 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M4 @21 | clean | S_d4 | 0.0480 | 0.0480 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M4 @21 | clean | S_root4 | 0.0208 | 0.0208 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M4 @21 | clean | S_scaled | 0.0146 | 0.0147 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M4 @21 | clean | recall | 0.5504 | 0.5510 | -0.0007 | -0.0018 | 0.0004 | False |
| M1-M4 @21 | clean | precision | 0.0333 | 0.0334 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M4 @21 | clean | weak_recall | 0.6114 | 0.6106 | 0.0007 | 0.0000 | 0.0015 | False |
| M1-M4 @21 | clean | matched_rmse_px | 1.3818 | 1.3811 | 0.0007 | -0.0002 | 0.0019 | False |
| M1-M4 @21 | clean | strength_mae | 0.7902 | 0.7929 | -0.0026 | -0.0083 | 0.0003 | False |
| M1-M4 @21 | clean | mass_ratio | 9.4145 | 9.4179 | -0.0034 | -0.0083 | 0.0002 | False |
| M1-M4 @21 | nominal_counted | S | 0.0176 | 0.0176 | -0.0001 | -0.0001 | 0.0000 | False |
| M1-M4 @21 | nominal_counted | S_d1 | 0.0044 | 0.0045 | -0.0000 | -0.0001 | -0.0000 | True |
| M1-M4 @21 | nominal_counted | S_d4 | 0.0479 | 0.0480 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M4 @21 | nominal_counted | S_root4 | 0.0207 | 0.0208 | -0.0001 | -0.0001 | 0.0000 | False |
| M1-M4 @21 | nominal_counted | S_scaled | 0.0146 | 0.0147 | -0.0001 | -0.0001 | 0.0000 | False |
| M1-M4 @21 | nominal_counted | recall | 0.5496 | 0.5507 | -0.0010 | -0.0027 | -0.0000 | True |
| M1-M4 @21 | nominal_counted | precision | 0.0333 | 0.0333 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M4 @21 | nominal_counted | weak_recall | 0.6062 | 0.6055 | 0.0007 | 0.0000 | 0.0015 | False |
| M1-M4 @21 | nominal_counted | matched_rmse_px | 1.3838 | 1.3831 | 0.0007 | 0.0002 | 0.0015 | True |
| M1-M4 @21 | nominal_counted | strength_mae | 0.7964 | 0.7957 | 0.0007 | -0.0001 | 0.0018 | False |
| M1-M4 @21 | nominal_counted | mass_ratio | 9.4121 | 9.4150 | -0.0029 | -0.0063 | 0.0003 | False |
| M1-M4 @21 | defocus_p_B | S | 0.0172 | 0.0171 | 0.0001 | -0.0000 | 0.0002 | False |
| M1-M4 @21 | defocus_p_B | S_d1 | 0.0043 | 0.0043 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M4 @21 | defocus_p_B | S_d4 | 0.0476 | 0.0476 | 0.0001 | -0.0000 | 0.0002 | False |
| M1-M4 @21 | defocus_p_B | S_root4 | 0.0203 | 0.0203 | 0.0001 | -0.0000 | 0.0002 | False |
| M1-M4 @21 | defocus_p_B | S_scaled | 0.0143 | 0.0142 | 0.0001 | -0.0000 | 0.0001 | False |
| M1-M4 @21 | defocus_p_B | recall | 0.5457 | 0.5452 | 0.0005 | -0.0008 | 0.0024 | False |
| M1-M4 @21 | defocus_p_B | precision | 0.0330 | 0.0330 | 0.0000 | -0.0000 | 0.0002 | False |
| M1-M4 @21 | defocus_p_B | weak_recall | 0.6018 | 0.6019 | -0.0001 | -0.0016 | 0.0021 | False |
| M1-M4 @21 | defocus_p_B | matched_rmse_px | 1.3910 | 1.3923 | -0.0013 | -0.0034 | 0.0003 | False |
| M1-M4 @21 | defocus_p_B | strength_mae | 0.7920 | 0.7910 | 0.0010 | -0.0029 | 0.0054 | False |
| M1-M4 @21 | defocus_p_B | mass_ratio | 9.4561 | 9.4570 | -0.0009 | -0.0036 | 0.0013 | False |
| M1-M4 @21 | defocus_m_C | S | 0.0172 | 0.0172 | 0.0000 | 0.0000 | 0.0001 | True |
| M1-M4 @21 | defocus_m_C | S_d1 | 0.0042 | 0.0042 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M4 @21 | defocus_m_C | S_d4 | 0.0476 | 0.0476 | 0.0000 | 0.0000 | 0.0001 | True |
| M1-M4 @21 | defocus_m_C | S_root4 | 0.0203 | 0.0203 | 0.0001 | 0.0000 | 0.0001 | True |
| M1-M4 @21 | defocus_m_C | S_scaled | 0.0143 | 0.0143 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M4 @21 | defocus_m_C | recall | 0.5485 | 0.5470 | 0.0015 | 0.0006 | 0.0024 | True |
| M1-M4 @21 | defocus_m_C | precision | 0.0331 | 0.0330 | 0.0001 | 0.0001 | 0.0001 | True |
| M1-M4 @21 | defocus_m_C | weak_recall | 0.6023 | 0.5997 | 0.0026 | 0.0000 | 0.0063 | False |
| M1-M4 @21 | defocus_m_C | matched_rmse_px | 1.3924 | 1.3926 | -0.0003 | -0.0014 | 0.0006 | False |
| M1-M4 @21 | defocus_m_C | strength_mae | 0.7861 | 0.7845 | 0.0016 | -0.0005 | 0.0033 | False |
| M1-M4 @21 | defocus_m_C | mass_ratio | 9.4800 | 9.4830 | -0.0030 | -0.0055 | -0.0007 | True |
| M1-M4 @21 | astig_D | S | 0.0171 | 0.0171 | 0.0000 | 0.0000 | 0.0001 | True |
| M1-M4 @21 | astig_D | S_d1 | 0.0042 | 0.0042 | 0.0000 | 0.0000 | 0.0000 | True |
| M1-M4 @21 | astig_D | S_d4 | 0.0476 | 0.0476 | 0.0000 | 0.0000 | 0.0001 | True |
| M1-M4 @21 | astig_D | S_root4 | 0.0203 | 0.0202 | 0.0000 | 0.0000 | 0.0001 | True |
| M1-M4 @21 | astig_D | S_scaled | 0.0142 | 0.0142 | 0.0000 | 0.0000 | 0.0000 | True |
| M1-M4 @21 | astig_D | recall | 0.5504 | 0.5498 | 0.0006 | -0.0001 | 0.0014 | False |
| M1-M4 @21 | astig_D | precision | 0.0332 | 0.0332 | 0.0000 | 0.0000 | 0.0001 | True |
| M1-M4 @21 | astig_D | weak_recall | 0.6052 | 0.6058 | -0.0006 | -0.0017 | 0.0000 | False |
| M1-M4 @21 | astig_D | matched_rmse_px | 1.3965 | 1.3968 | -0.0002 | -0.0009 | 0.0003 | False |
| M1-M4 @21 | astig_D | strength_mae | 0.7896 | 0.7900 | -0.0004 | -0.0013 | 0.0005 | False |
| M1-M4 @21 | astig_D | mass_ratio | 9.4589 | 9.4617 | -0.0028 | -0.0048 | -0.0009 | True |
| M1-M4 @21 | alpha105_E | S | 0.0176 | 0.0176 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M4 @21 | alpha105_E | S_d1 | 0.0045 | 0.0045 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M4 @21 | alpha105_E | S_d4 | 0.0479 | 0.0479 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M4 @21 | alpha105_E | S_root4 | 0.0208 | 0.0207 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M4 @21 | alpha105_E | S_scaled | 0.0147 | 0.0146 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M4 @21 | alpha105_E | recall | 0.5518 | 0.5514 | 0.0005 | -0.0006 | 0.0019 | False |
| M1-M4 @21 | alpha105_E | precision | 0.0333 | 0.0333 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M4 @21 | alpha105_E | weak_recall | 0.6060 | 0.6059 | 0.0001 | -0.0015 | 0.0016 | False |
| M1-M4 @21 | alpha105_E | matched_rmse_px | 1.3847 | 1.3850 | -0.0003 | -0.0014 | 0.0006 | False |
| M1-M4 @21 | alpha105_E | strength_mae | 0.7903 | 0.7917 | -0.0014 | -0.0030 | 0.0004 | False |
| M1-M4 @21 | alpha105_E | mass_ratio | 9.4401 | 9.4414 | -0.0013 | -0.0061 | 0.0040 | False |
| M1-M0 @7 | physical | S | 0.0178 | 0.0178 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | physical | S_d1 | 0.0046 | 0.0046 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | physical | S_d4 | 0.0494 | 0.0494 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | physical | S_root4 | 0.0207 | 0.0207 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | physical | S_scaled | 0.0151 | 0.0151 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | physical | recall | 0.5375 | 0.5379 | -0.0004 | -0.0007 | -0.0001 | True |
| M1-M0 @7 | physical | precision | 0.0332 | 0.0333 | -0.0000 | -0.0000 | -0.0000 | True |
| M1-M0 @7 | physical | weak_recall | 0.5352 | 0.5355 | -0.0003 | -0.0008 | 0.0001 | False |
| M1-M0 @7 | physical | matched_rmse_px | 1.3851 | 1.3855 | -0.0004 | -0.0007 | -0.0000 | True |
| M1-M0 @7 | physical | strength_mae | 0.8336 | 0.8335 | 0.0002 | -0.0005 | 0.0009 | False |
| M1-M0 @7 | physical | mass_ratio | 9.1971 | 9.1978 | -0.0007 | -0.0015 | 0.0002 | False |
| M1-M0 @7 | clean | S | 0.0180 | 0.0180 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | clean | S_d1 | 0.0046 | 0.0046 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | clean | S_d4 | 0.0497 | 0.0497 | 0.0000 | 0.0000 | 0.0000 | True |
| M1-M0 @7 | clean | S_root4 | 0.0209 | 0.0209 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | clean | S_scaled | 0.0152 | 0.0152 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | clean | recall | 0.5327 | 0.5327 | 0.0000 | -0.0005 | 0.0007 | False |
| M1-M0 @7 | clean | precision | 0.0333 | 0.0333 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | clean | weak_recall | 0.5247 | 0.5237 | 0.0011 | 0.0003 | 0.0014 | True |
| M1-M0 @7 | clean | matched_rmse_px | 1.3816 | 1.3814 | 0.0002 | -0.0001 | 0.0006 | False |
| M1-M0 @7 | clean | strength_mae | 0.8463 | 0.8462 | 0.0001 | -0.0012 | 0.0019 | False |
| M1-M0 @7 | clean | mass_ratio | 9.0696 | 9.0705 | -0.0010 | -0.0023 | 0.0004 | False |
| M1-M0 @7 | nominal_counted | S | 0.0180 | 0.0180 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | nominal_counted | S_d1 | 0.0046 | 0.0046 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | nominal_counted | S_d4 | 0.0496 | 0.0496 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | nominal_counted | S_root4 | 0.0209 | 0.0209 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | nominal_counted | S_scaled | 0.0152 | 0.0152 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | nominal_counted | recall | 0.5345 | 0.5348 | -0.0003 | -0.0009 | 0.0002 | False |
| M1-M0 @7 | nominal_counted | precision | 0.0333 | 0.0333 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M0 @7 | nominal_counted | weak_recall | 0.5282 | 0.5290 | -0.0008 | -0.0015 | -0.0000 | True |
| M1-M0 @7 | nominal_counted | matched_rmse_px | 1.3802 | 1.3803 | -0.0001 | -0.0007 | 0.0004 | False |
| M1-M0 @7 | nominal_counted | strength_mae | 0.8424 | 0.8423 | 0.0001 | -0.0003 | 0.0006 | False |
| M1-M0 @7 | nominal_counted | mass_ratio | 9.1120 | 9.1110 | 0.0010 | -0.0001 | 0.0023 | False |
| M1-M0 @7 | defocus_p_B | S | 0.0178 | 0.0178 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | defocus_p_B | S_d1 | 0.0046 | 0.0046 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | defocus_p_B | S_d4 | 0.0493 | 0.0493 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M0 @7 | defocus_p_B | S_root4 | 0.0206 | 0.0207 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M0 @7 | defocus_p_B | S_scaled | 0.0150 | 0.0150 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | defocus_p_B | recall | 0.5354 | 0.5359 | -0.0005 | -0.0012 | 0.0000 | False |
| M1-M0 @7 | defocus_p_B | precision | 0.0331 | 0.0331 | -0.0000 | -0.0001 | -0.0000 | True |
| M1-M0 @7 | defocus_p_B | weak_recall | 0.5314 | 0.5319 | -0.0006 | -0.0021 | 0.0005 | False |
| M1-M0 @7 | defocus_p_B | matched_rmse_px | 1.3838 | 1.3842 | -0.0004 | -0.0008 | 0.0000 | False |
| M1-M0 @7 | defocus_p_B | strength_mae | 0.8305 | 0.8305 | 0.0000 | -0.0013 | 0.0017 | False |
| M1-M0 @7 | defocus_p_B | mass_ratio | 9.2312 | 9.2315 | -0.0003 | -0.0016 | 0.0005 | False |
| M1-M0 @7 | defocus_m_C | S | 0.0178 | 0.0178 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M0 @7 | defocus_m_C | S_d1 | 0.0046 | 0.0046 | -0.0000 | -0.0000 | -0.0000 | True |
| M1-M0 @7 | defocus_m_C | S_d4 | 0.0492 | 0.0493 | -0.0000 | -0.0001 | -0.0000 | True |
| M1-M0 @7 | defocus_m_C | S_root4 | 0.0207 | 0.0207 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M0 @7 | defocus_m_C | S_scaled | 0.0150 | 0.0151 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | defocus_m_C | recall | 0.5426 | 0.5432 | -0.0006 | -0.0014 | 0.0002 | False |
| M1-M0 @7 | defocus_m_C | precision | 0.0333 | 0.0334 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M0 @7 | defocus_m_C | weak_recall | 0.5399 | 0.5398 | 0.0001 | -0.0025 | 0.0020 | False |
| M1-M0 @7 | defocus_m_C | matched_rmse_px | 1.3872 | 1.3874 | -0.0002 | -0.0007 | 0.0004 | False |
| M1-M0 @7 | defocus_m_C | strength_mae | 0.8312 | 0.8305 | 0.0006 | -0.0002 | 0.0013 | False |
| M1-M0 @7 | defocus_m_C | mass_ratio | 9.2906 | 9.2904 | 0.0002 | -0.0013 | 0.0020 | False |
| M1-M0 @7 | astig_D | S | 0.0178 | 0.0178 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | astig_D | S_d1 | 0.0046 | 0.0046 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | astig_D | S_d4 | 0.0493 | 0.0493 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | astig_D | S_root4 | 0.0207 | 0.0207 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | astig_D | S_scaled | 0.0150 | 0.0150 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | astig_D | recall | 0.5381 | 0.5381 | -0.0000 | -0.0005 | 0.0006 | False |
| M1-M0 @7 | astig_D | precision | 0.0332 | 0.0332 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | astig_D | weak_recall | 0.5392 | 0.5397 | -0.0006 | -0.0013 | 0.0004 | False |
| M1-M0 @7 | astig_D | matched_rmse_px | 1.3871 | 1.3867 | 0.0004 | -0.0000 | 0.0010 | False |
| M1-M0 @7 | astig_D | strength_mae | 0.8322 | 0.8325 | -0.0003 | -0.0010 | 0.0003 | False |
| M1-M0 @7 | astig_D | mass_ratio | 9.2066 | 9.2066 | -0.0000 | -0.0017 | 0.0020 | False |
| M1-M0 @7 | alpha105_E | S | 0.0179 | 0.0179 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | alpha105_E | S_d1 | 0.0046 | 0.0046 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | alpha105_E | S_d4 | 0.0496 | 0.0496 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | alpha105_E | S_root4 | 0.0208 | 0.0208 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M0 @7 | alpha105_E | S_scaled | 0.0152 | 0.0151 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | alpha105_E | recall | 0.5353 | 0.5360 | -0.0006 | -0.0013 | -0.0000 | True |
| M1-M0 @7 | alpha105_E | precision | 0.0333 | 0.0333 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M0 @7 | alpha105_E | weak_recall | 0.5308 | 0.5309 | -0.0001 | -0.0009 | 0.0006 | False |
| M1-M0 @7 | alpha105_E | matched_rmse_px | 1.3828 | 1.3840 | -0.0012 | -0.0019 | -0.0004 | True |
| M1-M0 @7 | alpha105_E | strength_mae | 0.8378 | 0.8374 | 0.0004 | -0.0011 | 0.0018 | False |
| M1-M0 @7 | alpha105_E | mass_ratio | 9.1238 | 9.1258 | -0.0020 | -0.0032 | -0.0005 | True |
| M1@7 - M0@21 | physical | S | 0.0178 | 0.0173 | 0.0005 | -0.0001 | 0.0015 | False |
| M1@7 - M0@21 | physical | S_d1 | 0.0046 | 0.0043 | 0.0003 | 0.0000 | 0.0007 | True |
| M1@7 - M0@21 | physical | S_d4 | 0.0494 | 0.0477 | 0.0017 | 0.0009 | 0.0026 | True |
| M1@7 - M0@21 | physical | S_root4 | 0.0207 | 0.0204 | 0.0003 | -0.0006 | 0.0015 | False |
| M1@7 - M0@21 | physical | S_scaled | 0.0151 | 0.0144 | 0.0007 | 0.0000 | 0.0016 | True |
| M1@7 - M0@21 | physical | recall | 0.5375 | 0.5496 | -0.0122 | -0.0396 | 0.0133 | False |
| M1@7 - M0@21 | physical | precision | 0.0332 | 0.0332 | 0.0000 | -0.0016 | 0.0018 | False |
| M1@7 - M0@21 | physical | weak_recall | 0.5352 | 0.6052 | -0.0700 | -0.0923 | -0.0387 | True |
| M1@7 - M0@21 | physical | matched_rmse_px | 1.3851 | 1.3912 | -0.0061 | -0.0261 | 0.0106 | False |
| M1@7 - M0@21 | physical | strength_mae | 0.8336 | 0.7894 | 0.0442 | 0.0161 | 0.0840 | True |
| M1@7 - M0@21 | physical | mass_ratio | 9.1971 | 9.4576 | -0.2604 | -0.3865 | -0.1478 | True |
| M1@7 - M0@21 | clean | S | 0.0180 | 0.0177 | 0.0003 | -0.0004 | 0.0012 | False |
| M1@7 - M0@21 | clean | S_d1 | 0.0046 | 0.0045 | 0.0001 | -0.0002 | 0.0006 | False |
| M1@7 - M0@21 | clean | S_d4 | 0.0497 | 0.0480 | 0.0017 | 0.0009 | 0.0026 | True |
| M1@7 - M0@21 | clean | S_root4 | 0.0209 | 0.0209 | -0.0000 | -0.0010 | 0.0012 | False |
| M1@7 - M0@21 | clean | S_scaled | 0.0152 | 0.0147 | 0.0005 | -0.0002 | 0.0015 | False |
| M1@7 - M0@21 | clean | recall | 0.5327 | 0.5524 | -0.0197 | -0.0490 | 0.0037 | False |
| M1@7 - M0@21 | clean | precision | 0.0333 | 0.0334 | -0.0001 | -0.0018 | 0.0017 | False |
| M1@7 - M0@21 | clean | weak_recall | 0.5247 | 0.6129 | -0.0882 | -0.1206 | -0.0557 | True |
| M1@7 - M0@21 | clean | matched_rmse_px | 1.3816 | 1.3812 | 0.0004 | -0.0182 | 0.0146 | False |
| M1@7 - M0@21 | clean | strength_mae | 0.8463 | 0.7922 | 0.0542 | 0.0333 | 0.0798 | True |
| M1@7 - M0@21 | clean | mass_ratio | 9.0696 | 9.4197 | -0.3501 | -0.4694 | -0.2429 | True |
| M1@7 - M0@21 | nominal_counted | S | 0.0180 | 0.0176 | 0.0004 | -0.0003 | 0.0014 | False |
| M1@7 - M0@21 | nominal_counted | S_d1 | 0.0046 | 0.0045 | 0.0002 | -0.0002 | 0.0007 | False |
| M1@7 - M0@21 | nominal_counted | S_d4 | 0.0496 | 0.0479 | 0.0017 | 0.0008 | 0.0027 | True |
| M1@7 - M0@21 | nominal_counted | S_root4 | 0.0209 | 0.0207 | 0.0001 | -0.0008 | 0.0014 | False |
| M1@7 - M0@21 | nominal_counted | S_scaled | 0.0152 | 0.0146 | 0.0006 | -0.0001 | 0.0016 | False |
| M1@7 - M0@21 | nominal_counted | recall | 0.5345 | 0.5510 | -0.0165 | -0.0457 | 0.0093 | False |
| M1@7 - M0@21 | nominal_counted | precision | 0.0333 | 0.0333 | -0.0001 | -0.0018 | 0.0019 | False |
| M1@7 - M0@21 | nominal_counted | weak_recall | 0.5282 | 0.6070 | -0.0788 | -0.1125 | -0.0454 | True |
| M1@7 - M0@21 | nominal_counted | matched_rmse_px | 1.3802 | 1.3844 | -0.0042 | -0.0210 | 0.0108 | False |
| M1@7 - M0@21 | nominal_counted | strength_mae | 0.8424 | 0.7951 | 0.0473 | 0.0291 | 0.0704 | True |
| M1@7 - M0@21 | nominal_counted | mass_ratio | 9.1120 | 9.4168 | -0.3048 | -0.4174 | -0.1954 | True |
| M1@7 - M0@21 | defocus_p_B | S | 0.0178 | 0.0172 | 0.0005 | -0.0003 | 0.0016 | False |
| M1@7 - M0@21 | defocus_p_B | S_d1 | 0.0046 | 0.0043 | 0.0003 | -0.0001 | 0.0008 | False |
| M1@7 - M0@21 | defocus_p_B | S_d4 | 0.0493 | 0.0477 | 0.0017 | 0.0007 | 0.0026 | True |
| M1@7 - M0@21 | defocus_p_B | S_root4 | 0.0206 | 0.0203 | 0.0003 | -0.0007 | 0.0016 | False |
| M1@7 - M0@21 | defocus_p_B | S_scaled | 0.0150 | 0.0143 | 0.0007 | 0.0000 | 0.0017 | True |
| M1@7 - M0@21 | defocus_p_B | recall | 0.5354 | 0.5460 | -0.0106 | -0.0377 | 0.0181 | False |
| M1@7 - M0@21 | defocus_p_B | precision | 0.0331 | 0.0330 | 0.0001 | -0.0019 | 0.0019 | False |
| M1@7 - M0@21 | defocus_p_B | weak_recall | 0.5314 | 0.6037 | -0.0723 | -0.0957 | -0.0388 | True |
| M1@7 - M0@21 | defocus_p_B | matched_rmse_px | 1.3838 | 1.3905 | -0.0067 | -0.0295 | 0.0134 | False |
| M1@7 - M0@21 | defocus_p_B | strength_mae | 0.8305 | 0.7905 | 0.0400 | 0.0177 | 0.0716 | True |
| M1@7 - M0@21 | defocus_p_B | mass_ratio | 9.2312 | 9.4569 | -0.2257 | -0.3550 | -0.1043 | True |
| M1@7 - M0@21 | defocus_m_C | S | 0.0178 | 0.0172 | 0.0006 | 0.0000 | 0.0014 | True |
| M1@7 - M0@21 | defocus_m_C | S_d1 | 0.0046 | 0.0042 | 0.0003 | 0.0001 | 0.0008 | True |
| M1@7 - M0@21 | defocus_m_C | S_d4 | 0.0492 | 0.0476 | 0.0016 | 0.0007 | 0.0024 | True |
| M1@7 - M0@21 | defocus_m_C | S_root4 | 0.0207 | 0.0203 | 0.0004 | -0.0003 | 0.0014 | False |
| M1@7 - M0@21 | defocus_m_C | S_scaled | 0.0150 | 0.0143 | 0.0007 | 0.0002 | 0.0015 | True |
| M1@7 - M0@21 | defocus_m_C | recall | 0.5426 | 0.5477 | -0.0051 | -0.0354 | 0.0206 | False |
| M1@7 - M0@21 | defocus_m_C | precision | 0.0333 | 0.0331 | 0.0002 | -0.0017 | 0.0020 | False |
| M1@7 - M0@21 | defocus_m_C | weak_recall | 0.5399 | 0.6023 | -0.0624 | -0.0909 | -0.0328 | True |
| M1@7 - M0@21 | defocus_m_C | matched_rmse_px | 1.3872 | 1.3920 | -0.0049 | -0.0269 | 0.0133 | False |
| M1@7 - M0@21 | defocus_m_C | strength_mae | 0.8312 | 0.7838 | 0.0473 | 0.0212 | 0.0853 | True |
| M1@7 - M0@21 | defocus_m_C | mass_ratio | 9.2906 | 9.4813 | -0.1907 | -0.3052 | -0.0740 | True |
| M1@7 - M0@21 | astig_D | S | 0.0178 | 0.0171 | 0.0007 | -0.0000 | 0.0017 | False |
| M1@7 - M0@21 | astig_D | S_d1 | 0.0046 | 0.0042 | 0.0004 | 0.0002 | 0.0008 | True |
| M1@7 - M0@21 | astig_D | S_d4 | 0.0493 | 0.0476 | 0.0017 | 0.0009 | 0.0027 | True |
| M1@7 - M0@21 | astig_D | S_root4 | 0.0207 | 0.0202 | 0.0004 | -0.0005 | 0.0016 | False |
| M1@7 - M0@21 | astig_D | S_scaled | 0.0150 | 0.0142 | 0.0008 | 0.0002 | 0.0017 | True |
| M1@7 - M0@21 | astig_D | recall | 0.5381 | 0.5504 | -0.0123 | -0.0385 | 0.0118 | False |
| M1@7 - M0@21 | astig_D | precision | 0.0332 | 0.0332 | 0.0000 | -0.0015 | 0.0017 | False |
| M1@7 - M0@21 | astig_D | weak_recall | 0.5392 | 0.6067 | -0.0675 | -0.0928 | -0.0366 | True |
| M1@7 - M0@21 | astig_D | matched_rmse_px | 1.3871 | 1.3966 | -0.0095 | -0.0295 | 0.0080 | False |
| M1@7 - M0@21 | astig_D | strength_mae | 0.8322 | 0.7897 | 0.0425 | -0.0050 | 0.1021 | False |
| M1@7 - M0@21 | astig_D | mass_ratio | 9.2066 | 9.4605 | -0.2539 | -0.3735 | -0.1383 | True |
| M1@7 - M0@21 | alpha105_E | S | 0.0179 | 0.0176 | 0.0004 | -0.0003 | 0.0014 | False |
| M1@7 - M0@21 | alpha105_E | S_d1 | 0.0046 | 0.0045 | 0.0002 | -0.0002 | 0.0006 | False |
| M1@7 - M0@21 | alpha105_E | S_d4 | 0.0496 | 0.0478 | 0.0018 | 0.0009 | 0.0028 | True |
| M1@7 - M0@21 | alpha105_E | S_root4 | 0.0208 | 0.0207 | 0.0001 | -0.0008 | 0.0013 | False |
| M1@7 - M0@21 | alpha105_E | S_scaled | 0.0152 | 0.0146 | 0.0005 | -0.0001 | 0.0015 | False |
| M1@7 - M0@21 | alpha105_E | recall | 0.5353 | 0.5516 | -0.0163 | -0.0438 | 0.0097 | False |
| M1@7 - M0@21 | alpha105_E | precision | 0.0333 | 0.0333 | -0.0000 | -0.0017 | 0.0019 | False |
| M1@7 - M0@21 | alpha105_E | weak_recall | 0.5308 | 0.6059 | -0.0751 | -0.1039 | -0.0453 | True |
| M1@7 - M0@21 | alpha105_E | matched_rmse_px | 1.3828 | 1.3858 | -0.0030 | -0.0216 | 0.0120 | False |
| M1@7 - M0@21 | alpha105_E | strength_mae | 0.8378 | 0.7914 | 0.0464 | 0.0262 | 0.0725 | True |
| M1@7 - M0@21 | alpha105_E | mass_ratio | 9.1238 | 9.4431 | -0.3192 | -0.4471 | -0.1957 | True |

### Ranked metrics (IR-AP, AP, final recall)

| contrast | condition | endpoint | a | b | delta | lo | hi | resolved |
|---|---|---|---|---|---|---|---|---|
| M1-M0 @21 | physical | irap | 0.0199 | 0.0199 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M0 @21 | physical | ap | 0.0215 | 0.0215 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M0 @21 | physical | final_recall | 0.5720 | 0.5721 | -0.0000 | -0.0006 | 0.0004 | False |
| M1-M0 @21 | clean | irap | 0.0195 | 0.0196 | -0.0001 | -0.0002 | -0.0000 | True |
| M1-M0 @21 | clean | ap | 0.0211 | 0.0212 | -0.0001 | -0.0001 | -0.0000 | True |
| M1-M0 @21 | clean | final_recall | 0.5700 | 0.5720 | -0.0021 | -0.0037 | -0.0010 | True |
| M1-M0 @21 | nominal_counted | irap | 0.0197 | 0.0197 | -0.0000 | -0.0001 | -0.0000 | True |
| M1-M0 @21 | nominal_counted | ap | 0.0212 | 0.0213 | -0.0001 | -0.0001 | -0.0000 | True |
| M1-M0 @21 | nominal_counted | final_recall | 0.5710 | 0.5725 | -0.0016 | -0.0022 | -0.0008 | True |
| M1-M0 @21 | defocus_p_B | irap | 0.0197 | 0.0197 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M0 @21 | defocus_p_B | ap | 0.0213 | 0.0213 | -0.0000 | -0.0001 | 0.0001 | False |
| M1-M0 @21 | defocus_p_B | final_recall | 0.5681 | 0.5681 | 0.0000 | -0.0010 | 0.0013 | False |
| M1-M0 @21 | defocus_m_C | irap | 0.0199 | 0.0199 | 0.0001 | -0.0000 | 0.0002 | False |
| M1-M0 @21 | defocus_m_C | ap | 0.0216 | 0.0215 | 0.0001 | -0.0000 | 0.0001 | False |
| M1-M0 @21 | defocus_m_C | final_recall | 0.5728 | 0.5725 | 0.0003 | -0.0012 | 0.0016 | False |
| M1-M0 @21 | astig_D | irap | 0.0203 | 0.0203 | -0.0001 | -0.0002 | 0.0000 | False |
| M1-M0 @21 | astig_D | ap | 0.0219 | 0.0220 | -0.0001 | -0.0002 | 0.0000 | False |
| M1-M0 @21 | astig_D | final_recall | 0.5728 | 0.5731 | -0.0003 | -0.0013 | 0.0007 | False |
| M1-M0 @21 | alpha105_E | irap | 0.0197 | 0.0197 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M0 @21 | alpha105_E | ap | 0.0213 | 0.0213 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M0 @21 | alpha105_E | final_recall | 0.5728 | 0.5728 | 0.0000 | -0.0013 | 0.0010 | False |
| M1-M2 @21 | physical | irap | 0.0199 | 0.0199 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M2 @21 | physical | ap | 0.0215 | 0.0215 | 0.0000 | 0.0000 | 0.0000 | True |
| M1-M2 @21 | physical | final_recall | 0.5720 | 0.5715 | 0.0005 | 0.0001 | 0.0010 | True |
| M1-M2 @21 | clean | irap | 0.0195 | 0.0196 | -0.0001 | -0.0002 | -0.0000 | True |
| M1-M2 @21 | clean | ap | 0.0211 | 0.0212 | -0.0001 | -0.0001 | -0.0000 | True |
| M1-M2 @21 | clean | final_recall | 0.5700 | 0.5712 | -0.0013 | -0.0021 | -0.0005 | True |
| M1-M2 @21 | nominal_counted | irap | 0.0197 | 0.0197 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M2 @21 | nominal_counted | ap | 0.0212 | 0.0212 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M2 @21 | nominal_counted | final_recall | 0.5710 | 0.5718 | -0.0008 | -0.0022 | 0.0003 | False |
| M1-M2 @21 | defocus_p_B | irap | 0.0197 | 0.0197 | -0.0000 | -0.0001 | 0.0001 | False |
| M1-M2 @21 | defocus_p_B | ap | 0.0213 | 0.0213 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M2 @21 | defocus_p_B | final_recall | 0.5681 | 0.5684 | -0.0003 | -0.0010 | 0.0008 | False |
| M1-M2 @21 | defocus_m_C | irap | 0.0199 | 0.0199 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M2 @21 | defocus_m_C | ap | 0.0216 | 0.0216 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M2 @21 | defocus_m_C | final_recall | 0.5728 | 0.5723 | 0.0005 | -0.0008 | 0.0021 | False |
| M1-M2 @21 | astig_D | irap | 0.0203 | 0.0202 | 0.0000 | 0.0000 | 0.0001 | True |
| M1-M2 @21 | astig_D | ap | 0.0219 | 0.0219 | 0.0000 | 0.0000 | 0.0001 | True |
| M1-M2 @21 | astig_D | final_recall | 0.5728 | 0.5720 | 0.0008 | 0.0003 | 0.0014 | True |
| M1-M2 @21 | alpha105_E | irap | 0.0197 | 0.0197 | 0.0000 | -0.0001 | 0.0001 | False |
| M1-M2 @21 | alpha105_E | ap | 0.0213 | 0.0212 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M2 @21 | alpha105_E | final_recall | 0.5728 | 0.5723 | 0.0005 | -0.0006 | 0.0018 | False |
| M1-M3 @21 | physical | irap | 0.0199 | 0.0199 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | physical | ap | 0.0215 | 0.0215 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | physical | final_recall | 0.5720 | 0.5720 | 0.0000 | 0.0000 | 0.0001 | False |
| M1-M3 @21 | clean | irap | 0.0195 | 0.0195 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | clean | ap | 0.0211 | 0.0211 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | clean | final_recall | 0.5700 | 0.5700 | 0.0000 | 0.0000 | 0.0000 | False |
| M1-M3 @21 | nominal_counted | irap | 0.0197 | 0.0197 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | nominal_counted | ap | 0.0212 | 0.0212 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | nominal_counted | final_recall | 0.5710 | 0.5710 | 0.0000 | 0.0000 | 0.0000 | False |
| M1-M3 @21 | defocus_p_B | irap | 0.0197 | 0.0197 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | defocus_p_B | ap | 0.0213 | 0.0212 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M3 @21 | defocus_p_B | final_recall | 0.5681 | 0.5679 | 0.0003 | 0.0000 | 0.0008 | False |
| M1-M3 @21 | defocus_m_C | irap | 0.0199 | 0.0199 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | defocus_m_C | ap | 0.0216 | 0.0216 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | defocus_m_C | final_recall | 0.5728 | 0.5728 | 0.0000 | 0.0000 | 0.0000 | False |
| M1-M3 @21 | astig_D | irap | 0.0203 | 0.0203 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | astig_D | ap | 0.0219 | 0.0219 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | astig_D | final_recall | 0.5728 | 0.5728 | 0.0000 | 0.0000 | 0.0000 | False |
| M1-M3 @21 | alpha105_E | irap | 0.0197 | 0.0197 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | alpha105_E | ap | 0.0213 | 0.0213 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M3 @21 | alpha105_E | final_recall | 0.5728 | 0.5728 | 0.0000 | 0.0000 | 0.0000 | False |
| M1-M4 @21 | physical | irap | 0.0199 | 0.0199 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M4 @21 | physical | ap | 0.0215 | 0.0215 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M4 @21 | physical | final_recall | 0.5720 | 0.5713 | 0.0007 | 0.0001 | 0.0015 | True |
| M1-M4 @21 | clean | irap | 0.0195 | 0.0195 | -0.0001 | -0.0001 | 0.0000 | False |
| M1-M4 @21 | clean | ap | 0.0211 | 0.0211 | -0.0000 | -0.0001 | 0.0001 | False |
| M1-M4 @21 | clean | final_recall | 0.5700 | 0.5710 | -0.0010 | -0.0025 | 0.0002 | False |
| M1-M4 @21 | nominal_counted | irap | 0.0197 | 0.0197 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M4 @21 | nominal_counted | ap | 0.0212 | 0.0212 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M4 @21 | nominal_counted | final_recall | 0.5710 | 0.5720 | -0.0010 | -0.0029 | 0.0000 | False |
| M1-M4 @21 | defocus_p_B | irap | 0.0197 | 0.0197 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M4 @21 | defocus_p_B | ap | 0.0213 | 0.0212 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M4 @21 | defocus_p_B | final_recall | 0.5681 | 0.5676 | 0.0005 | -0.0011 | 0.0027 | False |
| M1-M4 @21 | defocus_m_C | irap | 0.0199 | 0.0198 | 0.0001 | 0.0001 | 0.0001 | True |
| M1-M4 @21 | defocus_m_C | ap | 0.0216 | 0.0215 | 0.0001 | 0.0001 | 0.0001 | True |
| M1-M4 @21 | defocus_m_C | final_recall | 0.5728 | 0.5710 | 0.0018 | 0.0009 | 0.0025 | True |
| M1-M4 @21 | astig_D | irap | 0.0203 | 0.0203 | -0.0000 | -0.0001 | 0.0001 | False |
| M1-M4 @21 | astig_D | ap | 0.0219 | 0.0219 | -0.0000 | -0.0002 | 0.0001 | False |
| M1-M4 @21 | astig_D | final_recall | 0.5728 | 0.5723 | 0.0005 | -0.0003 | 0.0014 | False |
| M1-M4 @21 | alpha105_E | irap | 0.0197 | 0.0197 | -0.0000 | -0.0000 | 0.0001 | False |
| M1-M4 @21 | alpha105_E | ap | 0.0213 | 0.0213 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M4 @21 | alpha105_E | final_recall | 0.5728 | 0.5723 | 0.0005 | -0.0008 | 0.0019 | False |
| M1-M0 @7 | physical | irap | 0.0198 | 0.0199 | -0.0000 | -0.0000 | -0.0000 | True |
| M1-M0 @7 | physical | ap | 0.0201 | 0.0201 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | physical | final_recall | 0.5481 | 0.5486 | -0.0004 | -0.0007 | -0.0001 | True |
| M1-M0 @7 | clean | irap | 0.0198 | 0.0198 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | clean | ap | 0.0198 | 0.0198 | 0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | clean | final_recall | 0.5448 | 0.5447 | 0.0001 | -0.0004 | 0.0007 | False |
| M1-M0 @7 | nominal_counted | irap | 0.0198 | 0.0198 | -0.0000 | -0.0000 | 0.0000 | False |
| M1-M0 @7 | nominal_counted | ap | 0.0199 | 0.0199 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M0 @7 | nominal_counted | final_recall | 0.5454 | 0.5458 | -0.0004 | -0.0011 | 0.0002 | False |
| M1-M0 @7 | defocus_p_B | irap | 0.0198 | 0.0198 | -0.0000 | -0.0001 | -0.0000 | True |
| M1-M0 @7 | defocus_p_B | ap | 0.0200 | 0.0201 | -0.0000 | -0.0001 | -0.0000 | True |
| M1-M0 @7 | defocus_p_B | final_recall | 0.5468 | 0.5475 | -0.0008 | -0.0015 | -0.0003 | True |
| M1-M0 @7 | defocus_m_C | irap | 0.0201 | 0.0201 | -0.0000 | -0.0001 | -0.0000 | True |
| M1-M0 @7 | defocus_m_C | ap | 0.0204 | 0.0204 | -0.0000 | -0.0001 | 0.0000 | False |
| M1-M0 @7 | defocus_m_C | final_recall | 0.5530 | 0.5535 | -0.0005 | -0.0014 | 0.0002 | False |
| M1-M0 @7 | astig_D | irap | 0.0199 | 0.0198 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M0 @7 | astig_D | ap | 0.0202 | 0.0202 | 0.0000 | -0.0000 | 0.0001 | False |
| M1-M0 @7 | astig_D | final_recall | 0.5481 | 0.5481 | -0.0001 | -0.0005 | 0.0004 | False |
| M1-M0 @7 | alpha105_E | irap | 0.0197 | 0.0198 | -0.0001 | -0.0001 | -0.0000 | True |
| M1-M0 @7 | alpha105_E | ap | 0.0199 | 0.0199 | -0.0000 | -0.0001 | -0.0000 | True |
| M1-M0 @7 | alpha105_E | final_recall | 0.5465 | 0.5471 | -0.0006 | -0.0011 | 0.0001 | False |
| M1@7 - M0@21 | physical | irap | 0.0198 | 0.0199 | -0.0001 | -0.0016 | 0.0011 | False |
| M1@7 - M0@21 | physical | ap | 0.0201 | 0.0215 | -0.0014 | -0.0030 | -0.0004 | True |
| M1@7 - M0@21 | physical | final_recall | 0.5481 | 0.5721 | -0.0239 | -0.0501 | -0.0006 | True |
| M1@7 - M0@21 | clean | irap | 0.0198 | 0.0196 | 0.0001 | -0.0009 | 0.0008 | False |
| M1@7 - M0@21 | clean | ap | 0.0198 | 0.0212 | -0.0014 | -0.0026 | -0.0006 | True |
| M1@7 - M0@21 | clean | final_recall | 0.5448 | 0.5720 | -0.0272 | -0.0555 | -0.0036 | True |
| M1@7 - M0@21 | nominal_counted | irap | 0.0198 | 0.0197 | 0.0001 | -0.0010 | 0.0009 | False |
| M1@7 - M0@21 | nominal_counted | ap | 0.0199 | 0.0213 | -0.0014 | -0.0027 | -0.0005 | True |
| M1@7 - M0@21 | nominal_counted | final_recall | 0.5454 | 0.5725 | -0.0272 | -0.0538 | -0.0013 | True |
| M1@7 - M0@21 | defocus_p_B | irap | 0.0198 | 0.0197 | 0.0001 | -0.0014 | 0.0014 | False |
| M1@7 - M0@21 | defocus_p_B | ap | 0.0200 | 0.0213 | -0.0012 | -0.0030 | 0.0000 | False |
| M1@7 - M0@21 | defocus_p_B | final_recall | 0.5468 | 0.5681 | -0.0214 | -0.0474 | 0.0023 | False |
| M1@7 - M0@21 | defocus_m_C | irap | 0.0201 | 0.0199 | 0.0002 | -0.0014 | 0.0016 | False |
| M1@7 - M0@21 | defocus_m_C | ap | 0.0204 | 0.0215 | -0.0011 | -0.0029 | 0.0002 | False |
| M1@7 - M0@21 | defocus_m_C | final_recall | 0.5530 | 0.5725 | -0.0196 | -0.0495 | 0.0036 | False |
| M1@7 - M0@21 | astig_D | irap | 0.0199 | 0.0203 | -0.0005 | -0.0021 | 0.0009 | False |
| M1@7 - M0@21 | astig_D | ap | 0.0202 | 0.0220 | -0.0018 | -0.0033 | -0.0007 | True |
| M1@7 - M0@21 | astig_D | final_recall | 0.5481 | 0.5731 | -0.0250 | -0.0504 | -0.0024 | True |
| M1@7 - M0@21 | alpha105_E | irap | 0.0197 | 0.0197 | 0.0000 | -0.0012 | 0.0011 | False |
| M1@7 - M0@21 | alpha105_E | ap | 0.0199 | 0.0213 | -0.0014 | -0.0029 | -0.0004 | True |
| M1@7 - M0@21 | alpha105_E | final_recall | 0.5465 | 0.5728 | -0.0263 | -0.0527 | -0.0013 | True |

### By nominal angle (M1 − M0 and others)

| alpha | contrast | endpoint | delta | lo | hi |
|---|---|---|---|---|---|
| 1 | M1-M0 @21 | S | 0.0000 | -0.0000 | 0.0000 |
| 1 | M1-M0 @21 | weak_recall | -0.0023 | -0.0047 | -0.0008 |
| 1 | M1-M0 @21 | ov_high_recall | nan | nan | nan |
| 1 | M1-M2 @21 | S | 0.0000 | -0.0000 | 0.0001 |
| 1 | M1-M2 @21 | weak_recall | 0.0001 | -0.0008 | 0.0013 |
| 1 | M1-M2 @21 | ov_high_recall | nan | nan | nan |
| 1 | M1-M3 @21 | S | -0.0000 | -0.0000 | 0.0000 |
| 1 | M1-M3 @21 | weak_recall | 0.0000 | 0.0000 | 0.0000 |
| 1 | M1-M3 @21 | ov_high_recall | nan | nan | nan |
| 1 | M1-M4 @21 | S | 0.0001 | 0.0000 | 0.0001 |
| 1 | M1-M4 @21 | weak_recall | 0.0008 | -0.0008 | 0.0028 |
| 1 | M1-M4 @21 | ov_high_recall | nan | nan | nan |
| 1 | M1-M0 @7 | S | -0.0000 | -0.0000 | 0.0000 |
| 1 | M1-M0 @7 | weak_recall | -0.0008 | -0.0018 | 0.0001 |
| 1 | M1-M0 @7 | ov_high_recall | nan | nan | nan |
| 1 | M1@7 - M0@21 | S | 0.0005 | -0.0004 | 0.0018 |
| 1 | M1@7 - M0@21 | weak_recall | -0.0390 | -0.0632 | -0.0075 |
| 1 | M1@7 - M0@21 | ov_high_recall | nan | nan | nan |
| 2 | M1-M0 @21 | S | 0.0001 | 0.0000 | 0.0001 |
| 2 | M1-M0 @21 | weak_recall | 0.0016 | 0.0004 | 0.0025 |
| 2 | M1-M0 @21 | ov_high_recall | nan | nan | nan |
| 2 | M1-M2 @21 | S | 0.0001 | 0.0000 | 0.0001 |
| 2 | M1-M2 @21 | weak_recall | 0.0013 | 0.0000 | 0.0025 |
| 2 | M1-M2 @21 | ov_high_recall | nan | nan | nan |
| 2 | M1-M3 @21 | S | 0.0000 | 0.0000 | 0.0000 |
| 2 | M1-M3 @21 | weak_recall | 0.0004 | 0.0000 | 0.0011 |
| 2 | M1-M3 @21 | ov_high_recall | nan | nan | nan |
| 2 | M1-M4 @21 | S | 0.0001 | 0.0000 | 0.0001 |
| 2 | M1-M4 @21 | weak_recall | 0.0009 | -0.0009 | 0.0025 |
| 2 | M1-M4 @21 | ov_high_recall | nan | nan | nan |
| 2 | M1-M0 @7 | S | 0.0000 | -0.0000 | 0.0000 |
| 2 | M1-M0 @7 | weak_recall | -0.0002 | -0.0014 | 0.0009 |
| 2 | M1-M0 @7 | ov_high_recall | nan | nan | nan |
| 2 | M1@7 - M0@21 | S | 0.0009 | 0.0003 | 0.0017 |
| 2 | M1@7 - M0@21 | weak_recall | -0.0626 | -0.0791 | -0.0440 |
| 2 | M1@7 - M0@21 | ov_high_recall | nan | nan | nan |
| 4 | M1-M0 @21 | S | -0.0000 | -0.0000 | 0.0000 |
| 4 | M1-M0 @21 | weak_recall | -0.0017 | -0.0032 | -0.0009 |
| 4 | M1-M0 @21 | ov_high_recall | nan | nan | nan |
| 4 | M1-M2 @21 | S | 0.0000 | -0.0000 | 0.0000 |
| 4 | M1-M2 @21 | weak_recall | -0.0004 | -0.0013 | 0.0000 |
| 4 | M1-M2 @21 | ov_high_recall | nan | nan | nan |
| 4 | M1-M3 @21 | S | -0.0000 | -0.0000 | 0.0000 |
| 4 | M1-M3 @21 | weak_recall | 0.0000 | 0.0000 | 0.0000 |
| 4 | M1-M3 @21 | ov_high_recall | nan | nan | nan |
| 4 | M1-M4 @21 | S | -0.0000 | -0.0000 | 0.0000 |
| 4 | M1-M4 @21 | weak_recall | -0.0009 | -0.0018 | 0.0000 |
| 4 | M1-M4 @21 | ov_high_recall | nan | nan | nan |
| 4 | M1-M0 @7 | S | -0.0000 | -0.0000 | 0.0000 |
| 4 | M1-M0 @7 | weak_recall | 0.0000 | -0.0007 | 0.0009 |
| 4 | M1-M0 @7 | ov_high_recall | nan | nan | nan |
| 4 | M1@7 - M0@21 | S | 0.0003 | -0.0004 | 0.0011 |
| 4 | M1@7 - M0@21 | weak_recall | -0.1085 | -0.1503 | -0.0614 |
| 4 | M1@7 - M0@21 | ov_high_recall | nan | nan | nan |

Discordance guide: compare clean vs counted vs physical rows, weak/mid/strong recall, and S vs S_scaled (intensity calibration) above; a benefit confined to clean frames, strong reflections or S_scaled only is not a detector improvement.

## Question 1 — what adaptation changes in the encoder

Primary representation endpoint: within-patch localization from blocks 2+3+4 on patches holding exactly one of the frame's strongest ceil(10%) A7 centers (conditional analysis; weaker neighbors retained; half-open pixel support). Ridge on standardized channels, penalty chosen on the three fixed seven-family training panels as grouped inner folds, refitted on all 21 families; identical test patches for all encoders. This conditional probe cannot establish full-frame detection.

### Offset recovery (2-D RMSE in px; training-mean baseline)

| encoder | condition | feature_set | r2 | rmse | baseline_rmse | n_train | n_test |
|---|---|---|---|---|---|---|---|
| M0 | clean | b11 | 0.1411 | 5.8355 | 6.3159 | 1158.0000 | 396 |
| M1_s0 | clean | b11 | 0.1414 | 5.8344 | 6.3159 | 1158.0000 | 396 |
| M2_s0 | clean | b11 | 0.1411 | 5.8354 | 6.3159 | 1158.0000 | 396 |
| M3_s0 | clean | b11 | 0.1414 | 5.8344 | 6.3159 | 1158.0000 | 396 |
| M4_s0 | clean | b11 | 0.1416 | 5.8338 | 6.3159 | 1158.0000 | 396 |
| M0 | clean | b234 | 0.9294 | 1.6737 | 6.3159 | 1158.0000 | 396 |
| M1_s0 | clean | b234 | 0.9294 | 1.6734 | 6.3159 | 1158.0000 | 396 |
| M2_s0 | clean | b234 | 0.9294 | 1.6737 | 6.3159 | 1158.0000 | 396 |
| M3_s0 | clean | b234 | 0.9294 | 1.6734 | 6.3159 | 1158.0000 | 396 |
| M4_s0 | clean | b234 | 0.9294 | 1.6733 | 6.3159 | 1158.0000 | 396 |
| M0 | clean | b234+position | 0.9178 | 1.8065 | 6.3159 | 1158.0000 | 396 |
| M1_s0 | clean | b234+position | 0.9178 | 1.8063 | 6.3159 | 1158.0000 | 396 |
| M2_s0 | clean | b234+position | 0.9178 | 1.8065 | 6.3159 | 1158.0000 | 396 |
| M3_s0 | clean | b234+position | 0.9178 | 1.8063 | 6.3159 | 1158.0000 | 396 |
| M4_s0 | clean | b234+position | 0.9178 | 1.8061 | 6.3159 | 1158.0000 | 396 |
| M0 | clean | b234_11 | 0.9243 | 1.7335 | 6.3159 | 1158.0000 | 396 |
| M1_s0 | clean | b234_11 | 0.9243 | 1.7331 | 6.3159 | 1158.0000 | 396 |
| M2_s0 | clean | b234_11 | 0.9243 | 1.7334 | 6.3159 | 1158.0000 | 396 |
| M3_s0 | clean | b234_11 | 0.9243 | 1.7331 | 6.3159 | 1158.0000 | 396 |
| M4_s0 | clean | b234_11 | 0.9243 | 1.7330 | 6.3159 | 1158.0000 | 396 |
| M0 | clean | b234_knn15 | 0.8554 | 2.3727 | nan | 200.0000 | 100 |
| M1_s0 | clean | b234_knn15 | 0.8554 | 2.3727 | nan | 200.0000 | 100 |
| M2_s0 | clean | b234_knn15 | 0.8554 | 2.3727 | nan | 200.0000 | 100 |
| M3_s0 | clean | b234_knn15 | 0.8554 | 2.3727 | nan | 200.0000 | 100 |
| M4_s0 | clean | b234_knn15 | 0.8554 | 2.3727 | nan | 200.0000 | 100 |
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
| M0 | clean | pre | 0.7205 | 3.3302 | 6.3159 | 1158.0000 | 396 |
| M1_s0 | clean | pre | 0.7205 | 3.3302 | 6.3159 | 1158.0000 | 396 |
| M2_s0 | clean | pre | 0.7205 | 3.3302 | 6.3159 | 1158.0000 | 396 |
| M3_s0 | clean | pre | 0.7205 | 3.3302 | 6.3159 | 1158.0000 | 396 |
| M4_s0 | clean | pre | 0.7205 | 3.3302 | 6.3159 | 1158.0000 | 396 |
| M0 | nominal_counted | b11 | 0.0730 | 6.0617 | 6.3159 | 1158.0000 | 396 |
| M1_s0 | nominal_counted | b11 | 0.0728 | 6.0623 | 6.3159 | 1158.0000 | 396 |
| M2_s0 | nominal_counted | b11 | 0.0729 | 6.0619 | 6.3159 | 1158.0000 | 396 |
| M3_s0 | nominal_counted | b11 | 0.0728 | 6.0623 | 6.3159 | 1158.0000 | 396 |
| M4_s0 | nominal_counted | b11 | 0.0732 | 6.0610 | 6.3159 | 1158.0000 | 396 |
| M0 | nominal_counted | b234 | 0.9197 | 1.7851 | 6.3159 | 1158.0000 | 396 |
| M1_s0 | nominal_counted | b234 | 0.9197 | 1.7850 | 6.3159 | 1158.0000 | 396 |
| M2_s0 | nominal_counted | b234 | 0.9197 | 1.7852 | 6.3159 | 1158.0000 | 396 |
| M3_s0 | nominal_counted | b234 | 0.9197 | 1.7850 | 6.3159 | 1158.0000 | 396 |
| M4_s0 | nominal_counted | b234 | 0.9197 | 1.7847 | 6.3159 | 1158.0000 | 396 |
| M0 | nominal_counted | b234+position | 0.9115 | 1.8741 | 6.3159 | 1158.0000 | 396 |
| M1_s0 | nominal_counted | b234+position | 0.9115 | 1.8740 | 6.3159 | 1158.0000 | 396 |
| M2_s0 | nominal_counted | b234+position | 0.9115 | 1.8741 | 6.3159 | 1158.0000 | 396 |
| M3_s0 | nominal_counted | b234+position | 0.9115 | 1.8740 | 6.3159 | 1158.0000 | 396 |
| M4_s0 | nominal_counted | b234+position | 0.9115 | 1.8738 | 6.3159 | 1158.0000 | 396 |
| M0 | nominal_counted | b234_11 | 0.9177 | 1.8070 | 6.3159 | 1158.0000 | 396 |
| M1_s0 | nominal_counted | b234_11 | 0.9177 | 1.8067 | 6.3159 | 1158.0000 | 396 |
| M2_s0 | nominal_counted | b234_11 | 0.9177 | 1.8070 | 6.3159 | 1158.0000 | 396 |
| M3_s0 | nominal_counted | b234_11 | 0.9177 | 1.8067 | 6.3159 | 1158.0000 | 396 |
| M4_s0 | nominal_counted | b234_11 | 0.9178 | 1.8066 | 6.3159 | 1158.0000 | 396 |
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
| M0 | nominal_counted | pre | 0.7207 | 3.3295 | 6.3159 | 1158.0000 | 396 |
| M1_s0 | nominal_counted | pre | 0.7207 | 3.3295 | 6.3159 | 1158.0000 | 396 |
| M2_s0 | nominal_counted | pre | 0.7207 | 3.3295 | 6.3159 | 1158.0000 | 396 |
| M3_s0 | nominal_counted | pre | 0.7207 | 3.3295 | 6.3159 | 1158.0000 | 396 |
| M4_s0 | nominal_counted | pre | 0.7207 | 3.3295 | 6.3159 | 1158.0000 | 396 |

### Row and column R²

| encoder | condition | target | r2 | r2_vs_train_mean | rmse | baseline_rmse |
|---|---|---|---|---|---|---|
| M0 | clean | off_row | 0.9223 | 0.9231 | 1.2438 | 4.4863 |
| M0 | clean | off_col | 0.9365 | 0.9365 | 1.1199 | 4.4456 |
| M0 | nominal_counted | off_row | 0.9153 | 0.9163 | 1.2983 | 4.4863 |
| M0 | nominal_counted | off_col | 0.9240 | 0.9240 | 1.2252 | 4.4456 |
| M1_s0 | clean | off_row | 0.9224 | 0.9232 | 1.2434 | 4.4863 |
| M1_s0 | clean | off_col | 0.9365 | 0.9365 | 1.1199 | 4.4456 |
| M1_s0 | nominal_counted | off_row | 0.9154 | 0.9163 | 1.2981 | 4.4863 |
| M1_s0 | nominal_counted | off_col | 0.9240 | 0.9240 | 1.2253 | 4.4456 |
| M2_s0 | clean | off_row | 0.9223 | 0.9231 | 1.2437 | 4.4863 |
| M2_s0 | clean | off_col | 0.9365 | 0.9365 | 1.1200 | 4.4456 |
| M2_s0 | nominal_counted | off_row | 0.9153 | 0.9163 | 1.2983 | 4.4863 |
| M2_s0 | nominal_counted | off_col | 0.9240 | 0.9240 | 1.2253 | 4.4456 |
| M3_s0 | clean | off_row | 0.9224 | 0.9232 | 1.2434 | 4.4863 |
| M3_s0 | clean | off_col | 0.9365 | 0.9365 | 1.1199 | 4.4456 |
| M3_s0 | nominal_counted | off_row | 0.9154 | 0.9163 | 1.2981 | 4.4863 |
| M3_s0 | nominal_counted | off_col | 0.9240 | 0.9240 | 1.2253 | 4.4456 |
| M4_s0 | clean | off_row | 0.9223 | 0.9232 | 1.2435 | 4.4863 |
| M4_s0 | clean | off_col | 0.9365 | 0.9366 | 1.1197 | 4.4456 |
| M4_s0 | nominal_counted | off_row | 0.9154 | 0.9163 | 1.2981 | 4.4863 |
| M4_s0 | nominal_counted | off_col | 0.9240 | 0.9241 | 1.2248 | 4.4456 |

### M1 (seed mean) − M0, family bootstrap

| endpoint | condition | feature_set | M0 | M1 | delta | lo | hi | relative | rel_lo | rel_hi |
|---|---|---|---|---|---|---|---|---|---|---|
| offset_r2 | clean | b234 | 0.9294 | 0.9294 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0001 |
| offset_rmse_px | clean | b234 | 1.6737 | 1.6734 | -0.0003 | -0.0007 | -0.0000 | -0.0002 | -0.0005 | -0.0000 |

### Physical targets and controls (clean development rows)

Brightness = mean model input of the patch; integrated disk intensity = measured counts inside the probe-sized disk; A7 peak height = A7 z; log I_G = potential-derived strength (a proxy). Controls: detector-position indicators, raw pixels and features + position.

| encoder | subset | target | feature_set | r2 | mae | accuracy |
|---|---|---|---|---|---|---|
| M0 | A | log_IG | b234 | 0.7612 | 0.1403 | nan |
| M0 | A | a7_z | b234 | 0.6152 | 2.3947 | nan |
| M0 | A | log_disk_intensity | b234 | 0.8908 | 0.0917 | nan |
| M0 | A | brightness | b234 | 0.9229 | 0.0015 | nan |
| M0 | A | log_IG | b234_11 | 0.7613 | 0.1388 | nan |
| M0 | A | a7_z | b234_11 | 0.6138 | 2.4951 | nan |
| M0 | A | log_disk_intensity | b234_11 | 0.8977 | 0.0888 | nan |
| M0 | A | brightness | b234_11 | 0.9343 | 0.0014 | nan |
| M0 | A | log_IG | position | -0.0431 | 0.2636 | nan |
| M0 | A | a7_z | position | -0.0270 | 4.1753 | nan |
| M0 | A | log_disk_intensity | position | -0.0071 | 0.2752 | nan |
| M0 | A | brightness | position | 0.0022 | 0.0060 | nan |
| M0 | A | log_IG | pixels | 0.2898 | 0.2183 | nan |
| M0 | A | a7_z | pixels | 0.2867 | 3.5709 | nan |
| M0 | A | log_disk_intensity | pixels | 0.4091 | 0.2115 | nan |
| M0 | A | brightness | pixels | 1.0000 | 0.0000 | nan |
| M0 | A | log_IG | b234+position | 0.7065 | 0.1548 | nan |
| M0 | A | a7_z | b234+position | 0.5069 | 2.6361 | nan |
| M0 | A | log_disk_intensity | b234+position | 0.8488 | 0.1092 | nan |
| M0 | A | brightness | b234+position | 0.9088 | 0.0016 | nan |
| M0 | B | n_centres | b234 | 0.5811 | 0.2438 | nan |
| M0 | B | n_strong | b234 | 0.3301 | 0.1317 | nan |
| M0 | B | disk_coverage | b234 | 0.4944 | 0.0538 | nan |
| M0 | B | disk_overlap | b234 | -25.1022 | 0.0006 | nan |
| M0 | B | disk_multiplicity | b234 | 0.9434 | 0.0706 | nan |
| M0 | B | brightness | b234 | 0.9670 | 0.0009 | nan |
| M0 | B | kinematic_intensity | b234 | 0.9118 | 0.2011 | nan |
| M0 | B | excess_over_kinematic | b234 | 0.5617 | 0.1757 | nan |
| M0 | B | n_centres | b234_11 | 0.5855 | 0.2447 | nan |
| M0 | B | n_strong | b234_11 | 0.3944 | 0.1284 | nan |
| M0 | B | disk_coverage | b234_11 | 0.5436 | 0.0522 | nan |
| M0 | B | disk_overlap | b234_11 | -26.7638 | 0.0006 | nan |
| M0 | B | disk_multiplicity | b234_11 | 0.9424 | 0.0628 | nan |
| M0 | B | brightness | b234_11 | 0.9699 | 0.0008 | nan |
| M0 | B | kinematic_intensity | b234_11 | 0.9266 | 0.1873 | nan |
| M0 | B | excess_over_kinematic | b234_11 | 0.6772 | 0.1606 | nan |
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
| M0 | B | n_centres | b234+position | 0.5580 | 0.2546 | nan |
| M0 | B | n_strong | b234+position | 0.3636 | 0.1371 | nan |
| M0 | B | disk_coverage | b234+position | 0.4918 | 0.0577 | nan |
| M0 | B | disk_overlap | b234+position | -29.1843 | 0.0006 | nan |
| M0 | B | disk_multiplicity | b234+position | 0.9366 | 0.0747 | nan |
| M0 | B | brightness | b234+position | 0.9594 | 0.0010 | nan |
| M0 | B | kinematic_intensity | b234+position | 0.9378 | 0.1742 | nan |
| M0 | B | excess_over_kinematic | b234+position | 0.7807 | 0.1205 | nan |
| M0 | frame | thickness | cls | nan | 33.2292 | nan |
| M0 | frame | scattered_fraction | cls | 0.5267 | 0.0080 | nan |
| M0 | frame | kinematic_agreement | cls | 0.6129 | 0.0044 | nan |
| M0 | frame | angle | cls | nan | nan | 1.0000 |
| M0 | frame | thickness | mean11 | nan | 12.2966 | nan |
| M0 | frame | scattered_fraction | mean11 | 0.4854 | 0.0084 | nan |
| M0 | frame | kinematic_agreement | mean11 | 0.5755 | 0.0045 | nan |
| M0 | frame | angle | mean11 | nan | nan | 1.0000 |
| M0 | frame | thickness | mean234 | nan | 22.1269 | nan |
| M0 | frame | scattered_fraction | mean234 | 0.8222 | 0.0057 | nan |
| M0 | frame | kinematic_agreement | mean234 | 0.5389 | 0.0047 | nan |
| M0 | frame | angle | mean234 | nan | nan | 1.0000 |
| M0 | frame | thickness | pixels16 | nan | 42.5843 | nan |
| M0 | frame | scattered_fraction | pixels16 | 0.2384 | 0.0119 | nan |
| M0 | frame | kinematic_agreement | pixels16 | 0.2806 | 0.0061 | nan |
| M0 | frame | angle | pixels16 | nan | nan | 0.6667 |
| M1_s0 | A | log_IG | b234 | 0.7613 | 0.1403 | nan |
| M1_s0 | A | a7_z | b234 | 0.6153 | 2.3947 | nan |
| M1_s0 | A | log_disk_intensity | b234 | 0.8908 | 0.0916 | nan |
| M1_s0 | A | brightness | b234 | 0.9230 | 0.0015 | nan |
| M1_s0 | A | log_IG | b234_11 | 0.7615 | 0.1387 | nan |
| M1_s0 | A | a7_z | b234_11 | 0.6140 | 2.4944 | nan |
| M1_s0 | A | log_disk_intensity | b234_11 | 0.8978 | 0.0888 | nan |
| M1_s0 | A | brightness | b234_11 | 0.9343 | 0.0014 | nan |
| M1_s0 | A | log_IG | position | -0.0431 | 0.2636 | nan |
| M1_s0 | A | a7_z | position | -0.0270 | 4.1753 | nan |
| M1_s0 | A | log_disk_intensity | position | -0.0071 | 0.2752 | nan |
| M1_s0 | A | brightness | position | 0.0022 | 0.0060 | nan |
| M1_s0 | A | log_IG | pixels | 0.2898 | 0.2183 | nan |
| M1_s0 | A | a7_z | pixels | 0.2867 | 3.5709 | nan |
| M1_s0 | A | log_disk_intensity | pixels | 0.4091 | 0.2115 | nan |
| M1_s0 | A | brightness | pixels | 1.0000 | 0.0000 | nan |
| M1_s0 | A | log_IG | b234+position | 0.7066 | 0.1548 | nan |
| M1_s0 | A | a7_z | b234+position | 0.5071 | 2.6358 | nan |
| M1_s0 | A | log_disk_intensity | b234+position | 0.8489 | 0.1092 | nan |
| M1_s0 | A | brightness | b234+position | 0.9089 | 0.0016 | nan |
| M1_s0 | B | n_centres | b234 | 0.5811 | 0.2438 | nan |
| M1_s0 | B | n_strong | b234 | 0.3300 | 0.1317 | nan |
| M1_s0 | B | disk_coverage | b234 | 0.4945 | 0.0538 | nan |
| M1_s0 | B | disk_overlap | b234 | -25.1071 | 0.0006 | nan |
| M1_s0 | B | disk_multiplicity | b234 | 0.9434 | 0.0706 | nan |
| M1_s0 | B | brightness | b234 | 0.9670 | 0.0009 | nan |
| M1_s0 | B | kinematic_intensity | b234 | 0.9118 | 0.2011 | nan |
| M1_s0 | B | excess_over_kinematic | b234 | 0.5618 | 0.1757 | nan |
| M1_s0 | B | n_centres | b234_11 | 0.5854 | 0.2447 | nan |
| M1_s0 | B | n_strong | b234_11 | 0.3943 | 0.1284 | nan |
| M1_s0 | B | disk_coverage | b234_11 | 0.5437 | 0.0522 | nan |
| M1_s0 | B | disk_overlap | b234_11 | -26.7683 | 0.0006 | nan |
| M1_s0 | B | disk_multiplicity | b234_11 | 0.9424 | 0.0628 | nan |
| M1_s0 | B | brightness | b234_11 | 0.9699 | 0.0008 | nan |
| M1_s0 | B | kinematic_intensity | b234_11 | 0.9267 | 0.1872 | nan |
| M1_s0 | B | excess_over_kinematic | b234_11 | 0.6773 | 0.1606 | nan |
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
| M1_s0 | B | n_centres | b234+position | 0.5579 | 0.2546 | nan |
| M1_s0 | B | n_strong | b234+position | 0.3635 | 0.1371 | nan |
| M1_s0 | B | disk_coverage | b234+position | 0.4919 | 0.0577 | nan |
| M1_s0 | B | disk_overlap | b234+position | -29.1863 | 0.0006 | nan |
| M1_s0 | B | disk_multiplicity | b234+position | 0.9366 | 0.0747 | nan |
| M1_s0 | B | brightness | b234+position | 0.9594 | 0.0010 | nan |
| M1_s0 | B | kinematic_intensity | b234+position | 0.9378 | 0.1742 | nan |
| M1_s0 | B | excess_over_kinematic | b234+position | 0.7807 | 0.1205 | nan |
| M1_s0 | frame | thickness | cls | nan | 33.2262 | nan |
| M1_s0 | frame | scattered_fraction | cls | 0.5268 | 0.0080 | nan |
| M1_s0 | frame | kinematic_agreement | cls | 0.6132 | 0.0044 | nan |
| M1_s0 | frame | angle | cls | nan | nan | 1.0000 |
| M1_s0 | frame | thickness | mean11 | nan | 12.2984 | nan |
| M1_s0 | frame | scattered_fraction | mean11 | 0.4836 | 0.0084 | nan |
| M1_s0 | frame | kinematic_agreement | mean11 | 0.5759 | 0.0045 | nan |
| M1_s0 | frame | angle | mean11 | nan | nan | 1.0000 |
| M1_s0 | frame | thickness | mean234 | nan | 22.1190 | nan |
| M1_s0 | frame | scattered_fraction | mean234 | 0.8224 | 0.0057 | nan |
| M1_s0 | frame | kinematic_agreement | mean234 | 0.5390 | 0.0047 | nan |
| M1_s0 | frame | angle | mean234 | nan | nan | 1.0000 |
| M1_s0 | frame | thickness | pixels16 | nan | 42.5843 | nan |
| M1_s0 | frame | scattered_fraction | pixels16 | 0.2384 | 0.0119 | nan |
| M1_s0 | frame | kinematic_agreement | pixels16 | 0.2806 | 0.0061 | nan |
| M1_s0 | frame | angle | pixels16 | nan | nan | 0.6667 |
| M2_s0 | A | log_IG | b234 | 0.7613 | 0.1403 | nan |
| M2_s0 | A | a7_z | b234 | 0.6152 | 2.3948 | nan |
| M2_s0 | A | log_disk_intensity | b234 | 0.8908 | 0.0917 | nan |
| M2_s0 | A | brightness | b234 | 0.9229 | 0.0015 | nan |
| M2_s0 | A | log_IG | b234_11 | 0.7613 | 0.1388 | nan |
| M2_s0 | A | a7_z | b234_11 | 0.6138 | 2.4950 | nan |
| M2_s0 | A | log_disk_intensity | b234_11 | 0.8977 | 0.0888 | nan |
| M2_s0 | A | brightness | b234_11 | 0.9343 | 0.0014 | nan |
| M2_s0 | A | log_IG | position | -0.0431 | 0.2636 | nan |
| M2_s0 | A | a7_z | position | -0.0270 | 4.1753 | nan |
| M2_s0 | A | log_disk_intensity | position | -0.0071 | 0.2752 | nan |
| M2_s0 | A | brightness | position | 0.0022 | 0.0060 | nan |
| M2_s0 | A | log_IG | pixels | 0.2898 | 0.2183 | nan |
| M2_s0 | A | a7_z | pixels | 0.2867 | 3.5709 | nan |
| M2_s0 | A | log_disk_intensity | pixels | 0.4091 | 0.2115 | nan |
| M2_s0 | A | brightness | pixels | 1.0000 | 0.0000 | nan |
| M2_s0 | A | log_IG | b234+position | 0.7065 | 0.1548 | nan |
| M2_s0 | A | a7_z | b234+position | 0.5070 | 2.6359 | nan |
| M2_s0 | A | log_disk_intensity | b234+position | 0.8488 | 0.1092 | nan |
| M2_s0 | A | brightness | b234+position | 0.9088 | 0.0016 | nan |
| M2_s0 | B | n_centres | b234 | 0.5812 | 0.2438 | nan |
| M2_s0 | B | n_strong | b234 | 0.3300 | 0.1317 | nan |
| M2_s0 | B | disk_coverage | b234 | 0.4944 | 0.0538 | nan |
| M2_s0 | B | disk_overlap | b234 | -25.1035 | 0.0006 | nan |
| M2_s0 | B | disk_multiplicity | b234 | 0.9434 | 0.0706 | nan |
| M2_s0 | B | brightness | b234 | 0.9670 | 0.0009 | nan |
| M2_s0 | B | kinematic_intensity | b234 | 0.9118 | 0.2011 | nan |
| M2_s0 | B | excess_over_kinematic | b234 | 0.5618 | 0.1757 | nan |
| M2_s0 | B | n_centres | b234_11 | 0.5855 | 0.2447 | nan |
| M2_s0 | B | n_strong | b234_11 | 0.3944 | 0.1284 | nan |
| M2_s0 | B | disk_coverage | b234_11 | 0.5436 | 0.0522 | nan |
| M2_s0 | B | disk_overlap | b234_11 | -26.7655 | 0.0006 | nan |
| M2_s0 | B | disk_multiplicity | b234_11 | 0.9424 | 0.0628 | nan |
| M2_s0 | B | brightness | b234_11 | 0.9699 | 0.0008 | nan |
| M2_s0 | B | kinematic_intensity | b234_11 | 0.9266 | 0.1873 | nan |
| M2_s0 | B | excess_over_kinematic | b234_11 | 0.6772 | 0.1606 | nan |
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
| M2_s0 | B | n_centres | b234+position | 0.5580 | 0.2546 | nan |
| M2_s0 | B | n_strong | b234+position | 0.3636 | 0.1371 | nan |
| M2_s0 | B | disk_coverage | b234+position | 0.4918 | 0.0577 | nan |
| M2_s0 | B | disk_overlap | b234+position | -29.1848 | 0.0006 | nan |
| M2_s0 | B | disk_multiplicity | b234+position | 0.9366 | 0.0747 | nan |
| M2_s0 | B | brightness | b234+position | 0.9594 | 0.0010 | nan |
| M2_s0 | B | kinematic_intensity | b234+position | 0.9378 | 0.1742 | nan |
| M2_s0 | B | excess_over_kinematic | b234+position | 0.7807 | 0.1205 | nan |
| M2_s0 | frame | thickness | cls | nan | 33.2257 | nan |
| M2_s0 | frame | scattered_fraction | cls | 0.5268 | 0.0080 | nan |
| M2_s0 | frame | kinematic_agreement | cls | 0.6130 | 0.0044 | nan |
| M2_s0 | frame | angle | cls | nan | nan | 1.0000 |
| M2_s0 | frame | thickness | mean11 | nan | 12.2973 | nan |
| M2_s0 | frame | scattered_fraction | mean11 | 0.4849 | 0.0084 | nan |
| M2_s0 | frame | kinematic_agreement | mean11 | 0.5756 | 0.0045 | nan |
| M2_s0 | frame | angle | mean11 | nan | nan | 1.0000 |
| M2_s0 | frame | thickness | mean234 | nan | 22.1221 | nan |
| M2_s0 | frame | scattered_fraction | mean234 | 0.8222 | 0.0057 | nan |
| M2_s0 | frame | kinematic_agreement | mean234 | 0.5389 | 0.0047 | nan |
| M2_s0 | frame | angle | mean234 | nan | nan | 1.0000 |
| M2_s0 | frame | thickness | pixels16 | nan | 42.5843 | nan |
| M2_s0 | frame | scattered_fraction | pixels16 | 0.2384 | 0.0119 | nan |
| M2_s0 | frame | kinematic_agreement | pixels16 | 0.2806 | 0.0061 | nan |
| M2_s0 | frame | angle | pixels16 | nan | nan | 0.6667 |
| M3_s0 | A | log_IG | b234 | 0.7613 | 0.1403 | nan |
| M3_s0 | A | a7_z | b234 | 0.6153 | 2.3947 | nan |
| M3_s0 | A | log_disk_intensity | b234 | 0.8908 | 0.0916 | nan |
| M3_s0 | A | brightness | b234 | 0.9230 | 0.0015 | nan |
| M3_s0 | A | log_IG | b234_11 | 0.7615 | 0.1387 | nan |
| M3_s0 | A | a7_z | b234_11 | 0.6140 | 2.4944 | nan |
| M3_s0 | A | log_disk_intensity | b234_11 | 0.8978 | 0.0888 | nan |
| M3_s0 | A | brightness | b234_11 | 0.9343 | 0.0014 | nan |
| M3_s0 | A | log_IG | position | -0.0431 | 0.2636 | nan |
| M3_s0 | A | a7_z | position | -0.0270 | 4.1753 | nan |
| M3_s0 | A | log_disk_intensity | position | -0.0071 | 0.2752 | nan |
| M3_s0 | A | brightness | position | 0.0022 | 0.0060 | nan |
| M3_s0 | A | log_IG | pixels | 0.2898 | 0.2183 | nan |
| M3_s0 | A | a7_z | pixels | 0.2867 | 3.5709 | nan |
| M3_s0 | A | log_disk_intensity | pixels | 0.4091 | 0.2115 | nan |
| M3_s0 | A | brightness | pixels | 1.0000 | 0.0000 | nan |
| M3_s0 | A | log_IG | b234+position | 0.7066 | 0.1548 | nan |
| M3_s0 | A | a7_z | b234+position | 0.5071 | 2.6358 | nan |
| M3_s0 | A | log_disk_intensity | b234+position | 0.8489 | 0.1092 | nan |
| M3_s0 | A | brightness | b234+position | 0.9089 | 0.0016 | nan |
| M3_s0 | B | n_centres | b234 | 0.5811 | 0.2438 | nan |
| M3_s0 | B | n_strong | b234 | 0.3300 | 0.1317 | nan |
| M3_s0 | B | disk_coverage | b234 | 0.4945 | 0.0538 | nan |
| M3_s0 | B | disk_overlap | b234 | -25.1071 | 0.0006 | nan |
| M3_s0 | B | disk_multiplicity | b234 | 0.9434 | 0.0706 | nan |
| M3_s0 | B | brightness | b234 | 0.9670 | 0.0009 | nan |
| M3_s0 | B | kinematic_intensity | b234 | 0.9118 | 0.2011 | nan |
| M3_s0 | B | excess_over_kinematic | b234 | 0.5618 | 0.1757 | nan |
| M3_s0 | B | n_centres | b234_11 | 0.5854 | 0.2447 | nan |
| M3_s0 | B | n_strong | b234_11 | 0.3943 | 0.1284 | nan |
| M3_s0 | B | disk_coverage | b234_11 | 0.5437 | 0.0522 | nan |
| M3_s0 | B | disk_overlap | b234_11 | -26.7683 | 0.0006 | nan |
| M3_s0 | B | disk_multiplicity | b234_11 | 0.9424 | 0.0628 | nan |
| M3_s0 | B | brightness | b234_11 | 0.9699 | 0.0008 | nan |
| M3_s0 | B | kinematic_intensity | b234_11 | 0.9267 | 0.1872 | nan |
| M3_s0 | B | excess_over_kinematic | b234_11 | 0.6773 | 0.1606 | nan |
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
| M3_s0 | B | n_centres | b234+position | 0.5579 | 0.2546 | nan |
| M3_s0 | B | n_strong | b234+position | 0.3635 | 0.1371 | nan |
| M3_s0 | B | disk_coverage | b234+position | 0.4919 | 0.0577 | nan |
| M3_s0 | B | disk_overlap | b234+position | -29.1863 | 0.0006 | nan |
| M3_s0 | B | disk_multiplicity | b234+position | 0.9366 | 0.0747 | nan |
| M3_s0 | B | brightness | b234+position | 0.9594 | 0.0010 | nan |
| M3_s0 | B | kinematic_intensity | b234+position | 0.9378 | 0.1742 | nan |
| M3_s0 | B | excess_over_kinematic | b234+position | 0.7807 | 0.1205 | nan |
| M3_s0 | frame | thickness | cls | nan | 33.2262 | nan |
| M3_s0 | frame | scattered_fraction | cls | 0.5268 | 0.0080 | nan |
| M3_s0 | frame | kinematic_agreement | cls | 0.6132 | 0.0044 | nan |
| M3_s0 | frame | angle | cls | nan | nan | 1.0000 |
| M3_s0 | frame | thickness | mean11 | nan | 12.2984 | nan |
| M3_s0 | frame | scattered_fraction | mean11 | 0.4836 | 0.0084 | nan |
| M3_s0 | frame | kinematic_agreement | mean11 | 0.5759 | 0.0045 | nan |
| M3_s0 | frame | angle | mean11 | nan | nan | 1.0000 |
| M3_s0 | frame | thickness | mean234 | nan | 22.1191 | nan |
| M3_s0 | frame | scattered_fraction | mean234 | 0.8224 | 0.0057 | nan |
| M3_s0 | frame | kinematic_agreement | mean234 | 0.5390 | 0.0047 | nan |
| M3_s0 | frame | angle | mean234 | nan | nan | 1.0000 |
| M3_s0 | frame | thickness | pixels16 | nan | 42.5843 | nan |
| M3_s0 | frame | scattered_fraction | pixels16 | 0.2384 | 0.0119 | nan |
| M3_s0 | frame | kinematic_agreement | pixels16 | 0.2806 | 0.0061 | nan |
| M3_s0 | frame | angle | pixels16 | nan | nan | 0.6667 |
| M4_s0 | A | log_IG | b234 | 0.7614 | 0.1402 | nan |
| M4_s0 | A | a7_z | b234 | 0.6153 | 2.3942 | nan |
| M4_s0 | A | log_disk_intensity | b234 | 0.8908 | 0.0916 | nan |
| M4_s0 | A | brightness | b234 | 0.9229 | 0.0015 | nan |
| M4_s0 | A | log_IG | b234_11 | 0.7615 | 0.1387 | nan |
| M4_s0 | A | a7_z | b234_11 | 0.6139 | 2.4950 | nan |
| M4_s0 | A | log_disk_intensity | b234_11 | 0.8977 | 0.0888 | nan |
| M4_s0 | A | brightness | b234_11 | 0.9343 | 0.0014 | nan |
| M4_s0 | A | log_IG | position | -0.0431 | 0.2636 | nan |
| M4_s0 | A | a7_z | position | -0.0270 | 4.1753 | nan |
| M4_s0 | A | log_disk_intensity | position | -0.0071 | 0.2752 | nan |
| M4_s0 | A | brightness | position | 0.0022 | 0.0060 | nan |
| M4_s0 | A | log_IG | pixels | 0.2898 | 0.2183 | nan |
| M4_s0 | A | a7_z | pixels | 0.2867 | 3.5709 | nan |
| M4_s0 | A | log_disk_intensity | pixels | 0.4091 | 0.2115 | nan |
| M4_s0 | A | brightness | pixels | 1.0000 | 0.0000 | nan |
| M4_s0 | A | log_IG | b234+position | 0.7066 | 0.1548 | nan |
| M4_s0 | A | a7_z | b234+position | 0.5070 | 2.6359 | nan |
| M4_s0 | A | log_disk_intensity | b234+position | 0.8488 | 0.1092 | nan |
| M4_s0 | A | brightness | b234+position | 0.9088 | 0.0016 | nan |
| M4_s0 | B | n_centres | b234 | 0.5811 | 0.2438 | nan |
| M4_s0 | B | n_strong | b234 | 0.3301 | 0.1317 | nan |
| M4_s0 | B | disk_coverage | b234 | 0.4945 | 0.0538 | nan |
| M4_s0 | B | disk_overlap | b234 | -25.1050 | 0.0006 | nan |
| M4_s0 | B | disk_multiplicity | b234 | 0.9433 | 0.0706 | nan |
| M4_s0 | B | brightness | b234 | 0.9670 | 0.0009 | nan |
| M4_s0 | B | kinematic_intensity | b234 | 0.9119 | 0.2011 | nan |
| M4_s0 | B | excess_over_kinematic | b234 | 0.5620 | 0.1757 | nan |
| M4_s0 | B | n_centres | b234_11 | 0.5855 | 0.2447 | nan |
| M4_s0 | B | n_strong | b234_11 | 0.3944 | 0.1284 | nan |
| M4_s0 | B | disk_coverage | b234_11 | 0.5437 | 0.0522 | nan |
| M4_s0 | B | disk_overlap | b234_11 | -26.7651 | 0.0006 | nan |
| M4_s0 | B | disk_multiplicity | b234_11 | 0.9423 | 0.0628 | nan |
| M4_s0 | B | brightness | b234_11 | 0.9699 | 0.0008 | nan |
| M4_s0 | B | kinematic_intensity | b234_11 | 0.9267 | 0.1872 | nan |
| M4_s0 | B | excess_over_kinematic | b234_11 | 0.6775 | 0.1606 | nan |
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
| M4_s0 | B | n_centres | b234+position | 0.5580 | 0.2546 | nan |
| M4_s0 | B | n_strong | b234+position | 0.3635 | 0.1371 | nan |
| M4_s0 | B | disk_coverage | b234+position | 0.4918 | 0.0578 | nan |
| M4_s0 | B | disk_overlap | b234+position | -29.1866 | 0.0006 | nan |
| M4_s0 | B | disk_multiplicity | b234+position | 0.9366 | 0.0747 | nan |
| M4_s0 | B | brightness | b234+position | 0.9594 | 0.0010 | nan |
| M4_s0 | B | kinematic_intensity | b234+position | 0.9378 | 0.1742 | nan |
| M4_s0 | B | excess_over_kinematic | b234+position | 0.7808 | 0.1205 | nan |
| M4_s0 | frame | thickness | cls | nan | 33.2127 | nan |
| M4_s0 | frame | scattered_fraction | cls | 0.5267 | 0.0080 | nan |
| M4_s0 | frame | kinematic_agreement | cls | 0.6133 | 0.0044 | nan |
| M4_s0 | frame | angle | cls | nan | nan | 1.0000 |
| M4_s0 | frame | thickness | mean11 | nan | 12.2918 | nan |
| M4_s0 | frame | scattered_fraction | mean11 | 0.4840 | 0.0084 | nan |
| M4_s0 | frame | kinematic_agreement | mean11 | 0.5760 | 0.0045 | nan |
| M4_s0 | frame | angle | mean11 | nan | nan | 1.0000 |
| M4_s0 | frame | thickness | mean234 | nan | 22.1270 | nan |
| M4_s0 | frame | scattered_fraction | mean234 | 0.8224 | 0.0057 | nan |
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
| s0 | M1 | 6 | 0 | 19.8572 | 11.2491 | 8.4455 | 0.0001 | 0.0469 | 0.0000 | b59252f26576a638 | 8c3ef69a3a22df8a | 6239868c238e41db |
| s0 | M2 | 6 | 0 | 19.8530 | 11.2474 | 8.4451 | 0.0001 | 0.0583 | 0.0000 | 0d2f9ca5abf5c02f |  | a2c4987268763c54 |
| s0 | M3 | 6 | 0 | 19.8570 | 11.2491 | 8.4455 | nan | nan | 0.0000 | b59252f26576a638 | 8c3ef69a3a22df8a | 7cb04afd4ed666b7 |
| s0 | M4 | 6 | 0 | 19.8655 | 11.2484 | 8.4494 | 0.0000 | 0.0174 | 0.0000 | 8493173537e2bf9c |  | a1a8386e1bfb0b1f |
| s0 | trunk13 | 4 | 0 | 19.6068 | 11.1416 | 8.4313 | nan | nan | 0.0000 | b59252f26576a638 | 8c3ef69a3a22df8a |  |

- Matrix coverage: 120 / 120 cells, complete = True.
- Integrity: {"matrix_complete": true, "no_invalid_scores": true}.
- Small-batch head overfit on frozen M0 features: loss 2.550 -> 0.970 over 30 updates on 2 frames (drop 0.62, required 0.10, passed = True).
- Excluded frames: {"both_empty": 0, "zero_mass_flagged": 0}; excluded references: `tables/excluded_references.csv`.

## Evidence

- `run_manifest.json` (written before scoring), `decision.json`, `tables/*.csv|parquet`, `checks/`, `benchmark.json`, `PROGRESS.md`, `logs/`, `V4_results.executed.ipynb`.
- Bulky outputs (checkpoints, encoders, heads, per-frame scores): `/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset/outputs/runs/v4/v4-r1-fixture-63559826`.
- Independent recomputation of the primary effect: `independent_check/` (when run by the batch script).
