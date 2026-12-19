# Round A · Frozen DINO encoders

**Seven-family physical − original IR-AP -0.00068 [-0.00228, +0.00062].** USEFUL_TARGET_EXCLUDED. Poisson-only − original -0.00025 [-0.00202, +0.00116] (USEFUL_TARGET_EXCLUDED).

**Spatial gap M(16) − M(6)** · original -0.00143 [-0.00359, +0.00025], physical -0.00163 [-0.00377, +0.00005]. **Decision · STOP**.

Physical − Poisson-only IR-AP -0.00044 [-0.00063, -0.00023]. Evidence for extra value from physical views under the registered rule: False.

| Supervised comparison | IR-AP difference [95% family interval] | 0.5 and B50 guards |
|---|---:|---|
| physical-original | -0.00068 [-0.00228, +0.00062] | True |
| poisson_only-original | -0.00025 [-0.00202, +0.00116] | True |
| physical-poisson_only | -0.00044 [-0.00063, -0.00023] | True |
| full_physical-original | +0.00213 [-0.00156, +0.00429] | True |
| full_poisson_only-original | +0.00275 [-0.00093, +0.00494] | True |
| full_physical-poisson_only | -0.00061 [-0.00088, -0.00041] | False |
| seven_physical-full_original | -0.06486 [-0.09120, -0.04575] | False |
| seven_original-full_original | -0.06417 [-0.09124, -0.04470] | False |

Primary panel effects (P0, P1, P2) -0.0009, -0.0007, -0.0004. SSL seed effects (0, 1) -0.0006, -0.0008. Defined draws 2000/2000. Single-family effects in the pinned order -0.0050, +0.0002, -0.0003, -0.0026, +0.0008, -0.0013, +0.0019. Family IDs and effects are paired in family_effects.csv.

Seven versus 21 within 0.010 with guards: physical False, original False. Full-label historical reading: NO_MEANINGFUL_GAIN (+0.030 weighted-recall requirement).

![IR-AP by active family count](learning_curve.png)
Crosses show the seven-family 180-update prefix. Circles use 500 updates, including archived e020 at 21.

![Development structure probes](representation.png)

The seven development families are exploratory. Intervals condition on the registered panels and SSL seeds. A7 heights are potential-derived proxies and the linear diagnostics measure readability.

### Measurement changes

| Condition | Original | Physical | Poisson only | Physical − original change in drop from clean |
|---|---:|---:|---:|---:|
| alpha105_E | 0.1529 | 0.1518 | 0.1523 | +0.0012 |
| astig_D | 0.1554 | 0.1545 | 0.1550 | +0.0011 |
| clean | 0.1587 | 0.1589 | 0.1593 | +0.0000 |
| defocus_m_C | 0.1580 | 0.1577 | 0.1581 | +0.0006 |
| defocus_p_B | 0.1591 | 0.1591 | 0.1596 | +0.0002 |
| nominal_counted | 0.1573 | 0.1560 | 0.1565 | +0.0015 |

Physical adaptation changed the clean-to-counted drop by +0.00147 [-0.00015, +0.00354]. The clean IR-AP change was +0.0002 and the counted change was -0.0013.

At 4 mrad, seven-way same-coordinate retrieval across independent Poisson draws was 0.978 for original and 0.983 for physical SSL. Counted-frame presence AP averaged 0.909 and 0.913, respectively. A coordinate-only identity ties all seven candidates (strict retrieval 0, random tie resolution 1/7).

At 4 mrad original M(0) was +0.00870 [+0.00005, +0.01758] and physical M(0) was +0.00818 [-0.00014, +0.01668]. Their 4 mrad spatial gaps were +0.00330 [-0.00016, +0.00539] and +0.00331 [-0.00020, +0.00566], respectively.

Read each drop alongside the clean score. The paired changes, token retrieval and structural controls are in robustness.csv, nuisance.csv and structure.csv. The same-field and changed-field pairs are labeled separately. See spatial.csv for directional denominators and decision.json for angle-specific M(0), M(6), M(16) and their intervals, including 4 mrad.

Independent reconstruction and the executed notebook accompany the sealed run. Any further round requires a separate PI decision.
