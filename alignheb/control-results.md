# AlignHeb control: how much do widths explain?

The solver sees ordered ink widths and an unbroken transcript. It predicts one contiguous span per cutout. The primary score is the percentage of cutouts with **both endpoints correct**. A substitution retains its index: a correct span can contain incorrect text.

## Original wrapping

Seed 42, 100 synthetic pages, 66 source handwriting faces drawn from 112 eligible writers, 6,241 words, 1,546 cutouts (4.04 words per cutout). The reference uses a different writer on each page pair, except for the same-font diagnostic. Words are sampled independently. The same pages are reused at each substitution rate.

| Words substituted | Equal word counts | Character widths¹ | Cross-font widths | Same-font widths | Cross-font word assignment |
|---:|---:|---:|---:|---:|---:|
| 0%  | 8.9% | 86.2% | 93.4% | 99.5% | 98.8% |
| 10% | 8.9% | 68.6% | 77.6% | 84.9% | 95.2% |
| 20% | 8.9% | 58.2% | 63.3% | 69.9% | 92.0% |
| 30% | 8.9% | 49.0% | 54.4% | 57.1% | 88.9% |

¹ One unit per character and per intervening space. All columns except the last measure exact cutout spans.

Cross-font minus character-count gains in percentage points, with exploratory paired 95% intervals: **+7.2 [3.1, 11.7]**, **+9.0 [3.8, 14.2]**, **+5.1 [−0.5, 10.8]**, **+5.4 [0.2, 10.4]**. Resample 100 page indices with replacement 10,000 times (NumPy `default_rng(42)`), dividing each resampled difference in exact counts by total resampled cutouts. These describe page variability in this generator, not independent unseen writers.

At 20% substitutions, 92% of word positions land on the correct line, yet over a third of whole spans are wrong. This is why the next method should be judged on whole spans. A solver that knows the exact source font also loses accuracy as substitutions increase.

## Longer lines

Repeat with `--pages 100 --seed 42 --samples 5 --line-width-factor 2.5` in a separate output directory. Verified identical source words, writer pairs, base sizes and edited transcripts for every page. The wider wrapping target produced 781 cutouts (7.99 words per cutout). Short paragraph endings remain; line-level size jitter and margins are resampled as wrapping changes.

| Words substituted | Equal word counts | Character widths | Cross-font widths | Same-font widths | Cross-font word assignment |
|---:|---:|---:|---:|---:|---:|
| 0%  | 3.7% | 63.3% | 75.9% | 85.4% | 97.7% |
| 10% | 3.7% | 54.2% | 61.5% | 68.4% | 96.3% |
| 20% | 3.7% | 46.9% | 51.9% | 53.5% | 94.9% |
| 30% | 3.7% | 44.8% | 46.6% | 50.2% | 94.0% |

Paired gains over character counts: **+12.7 [5.7, 20.0]**, **+7.3 [0.6, 14.1]**, **+5.0 [0.0, 10.3]**, **+1.8 [−3.5, 7.2]** percentage points. The advantage is clearest on clean text. At 30% substitutions these data do not establish a gain.

**Decision:** keep both width baselines. Test whether local visual evidence (ink projections or gradient features with DTW) recovers exact boundaries on these same pages, especially longer lines at 20–30% substitutions. Use widths as a soft prior; a hard constraint could prevent correction of the very errors we want to measure.

## Review and scope

The scale estimate uses totals and the invariant number of internal spaces, not ground-truth breaks. Checked 100 small random problems against exhaustive partition enumeration, independently recomputed every original run's case metrics from interval intersections and internal endpoints, and verified ink extents against all saved cutouts for the first five pages.

The generator assumes complete ordered lines and measures the tight horizontal ink extent. It does not model ORLI failures, large within-writer variation, missing passages, or extra transcript words. Substitution rates here are not character error rates. See [run instructions and assumptions](README-control.md).
