# Bragg spot detection after 500 SSL updates

Keep original DINO as the baseline. Neither advancement criterion was met.

Against original DINO, physical training changed the physical-challenge score by +0.00080 AP (95% material interval -0.00060 to +0.00158). Against noise-only training, the difference was -0.00021 AP (95% material interval -0.00035 to -0.00006).

Adding the block-2 learning signal to the earlier recipe changed physical-arm AP by +0.00010 AP (95% material interval -0.00115 to +0.00139) and noise-only AP by +0.00042 AP (95% material interval -0.00098 to +0.00173). All comparisons use the same 50-epoch head, seven development materials and two training seeds. The intervals resample materials and are conditional on those seeds. The per-condition differences, including nominal clean AP, are in contrasts.csv.

| Evaluation condition | Original DINO | Physical training | Noise-only training |
|---|---:|---:|---:|
| Physical challenge (primary) | 0.10653 | 0.10733 | 0.10754 |
| Positive defocus | 0.10844 | 0.10968 | 0.10993 |
| Negative defocus | 0.10744 | 0.10851 | 0.10875 |
| Twofold astigmatism | 0.10597 | 0.10698 | 0.10717 |
| 5% wider angle | 0.10568 | 0.10591 | 0.10611 |
| Nominal optics, counted | 0.10867 | 0.10895 | 0.10912 |
| Nominal optics, clean | 0.11347 | 0.11377 | 0.11415 |

Values are average precision at two pixels. Higher is better. The physical challenge gives equal weight to defocus, astigmatism and convergence-angle change. The two defocus signs share the defocus weight. The trained-model columns average both seeds.
