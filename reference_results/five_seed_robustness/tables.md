# Five-seed robustness: saved-result tables

Post hoc exploratory extension on previously studied folds. The paper is unchanged.

## Nominal 10% calibration target

| Model | 3-seed macro-F1 ± SD | 5-seed macro-F1 ± SD | Timely %: 3 → 5 seeds | Actual FAR %: 3 → 5 seeds | 5-seed exit flags % | 5-seed non-incorrect flags % |
| --- | --- | --- | --- | --- | --- | --- |
| Wh | 0.5105 ± 0.0090 | 0.5055 ± 0.0096 | 12.08 → 12.54 | 7.96 → 7.91 | 3.31 | 3.07 |
| Wh + both | 0.5302 ± 0.0107 | 0.5301 ± 0.0076 | 13.56 → 15.77 | 8.46 → 9.25 | 3.39 | 3.22 |
| Wh + counts | 0.5336 ± 0.0067 | 0.5269 ± 0.0173 | 13.80 → 13.82 | 9.08 → 8.66 | 3.39 | 3.15 |
| Wh + current capacity | 0.5290 ± 0.0052 | 0.5212 ± 0.0154 | 14.92 → 14.81 | 10.45 → 10.30 | 3.47 | 3.18 |

## Nominal 20% calibration target

| Model | 3-seed macro-F1 ± SD | 5-seed macro-F1 ± SD | Timely %: 3 → 5 seeds | Actual FAR %: 3 → 5 seeds | 5-seed exit flags % | 5-seed non-incorrect flags % |
| --- | --- | --- | --- | --- | --- | --- |
| Wh | 0.5105 ± 0.0090 | 0.5055 ± 0.0096 | 20.60 → 20.00 | 15.17 → 14.55 | 4.92 | 4.54 |
| Wh + both | 0.5302 ± 0.0107 | 0.5301 ± 0.0076 | 21.43 → 22.95 | 14.43 → 15.45 | 4.76 | 4.39 |
| Wh + counts | 0.5336 ± 0.0067 | 0.5269 ± 0.0173 | 24.33 → 23.30 | 18.16 → 16.79 | 5.16 | 4.58 |
| Wh + current capacity | 0.5290 ± 0.0052 | 0.5212 ± 0.0154 | 24.63 → 23.13 | 19.40 → 18.21 | 5.16 | 4.69 |

The SD is the sample SD of separately pooled seed metrics. Timely means onset or the next labeled step, bounded by episode end. Nominal targets are not FAR guarantees. Full monitoring means/SDs and per-class results remain in CSV/JSON.

## Paired contrasts at nominal 10%

| Contrast | Metric | Original 3-seed difference [95% interval] | Extended 5-seed difference [95% interval] |
| --- | --- | --- | --- |
| Wh_both minus Wh | clean_far (percentage points) | +0.4975 [-1.2079, +2.1980] | +1.3433 [+0.0880, +2.6719] |
| Wh_both minus Wh | episode_detection (percentage points) | +1.9538 [-0.1083, +4.3273] | +3.9787 [+2.0675, +6.1406] |
| Wh_both minus Wh | exit_far (percentage points) | +0.5376 [-1.0529, +2.2989] | +0.0806 [-1.3044, +1.2446] |
| Wh_both minus Wh | macro_f1 (F1 units) | +0.0198 [-0.0076, +0.0450] | +0.0246 [-0.0038, +0.0523] |
| Wh_both minus Wh | nonincorrect_burden (percentage points) | +0.2450 [-0.2671, +0.8516] | +0.1470 [-0.1950, +0.4783] |
| Wh_both minus Wh | onset (percentage points) | +1.1841 [-0.4462, +3.0305] | +2.4512 [+0.8163, +4.4342] |
| Wh_both minus Wh | timely (percentage points) | +1.4802 [-0.2481, +3.4756] | +3.2327 [+1.4440, +5.3568] |
| Wh_both minus Wh_counts | clean_far (percentage points) | -0.6219 [-2.3993, +1.1628] | +0.5970 [-0.6130, +1.8376] |
| Wh_both minus Wh_counts | episode_detection (percentage points) | -0.4144 [-2.1755, +1.3868] | +2.0604 [+0.5142, +3.8513] |
| Wh_both minus Wh_counts | exit_far (percentage points) | +0.0000 [-1.7621, +1.9694] | +0.0000 [-1.8024, +1.7113] |
| Wh_both minus Wh_counts | macro_f1 (F1 units) | -0.0034 [-0.0116, +0.0060] | +0.0032 [-0.0082, +0.0123] |
| Wh_both minus Wh_counts | nonincorrect_burden (percentage points) | -0.0653 [-0.5563, +0.5425] | +0.0735 [-0.3522, +0.4850] |
| Wh_both minus Wh_counts | onset (percentage points) | -0.3552 [-1.6807, +0.9580] | +1.1368 [-0.1487, +2.5783] |
| Wh_both minus Wh_counts | timely (percentage points) | -0.2368 [-1.6169, +1.2031] | +1.9538 [+0.4745, +3.6509] |
| Wh_both minus Wh_capacity | clean_far (percentage points) | -1.9900 [-3.8733, -0.2871] | -1.0448 [-2.4374, +0.1977] |
| Wh_both minus Wh_capacity | episode_detection (percentage points) | -1.1249 [-3.1252, +0.6804] | +1.3499 [-0.1951, +3.0594] |
| Wh_both minus Wh_capacity | exit_far (percentage points) | -0.5376 [-1.8433, +0.5781] | -0.0806 [-1.6421, +1.1077] |
| Wh_both minus Wh_capacity | macro_f1 (F1 units) | +0.0012 [-0.0098, +0.0118] | +0.0088 [-0.0004, +0.0157] |
| Wh_both minus Wh_capacity | nonincorrect_burden (percentage points) | -0.2205 [-0.6146, +0.1614] | +0.0392 [-0.2400, +0.3292] |
| Wh_both minus Wh_capacity | onset (percentage points) | -1.2433 [-2.8724, +0.3100] | +0.3908 [-1.0132, +1.8184] |
| Wh_both minus Wh_capacity | timely (percentage points) | -1.3618 [-3.2329, +0.2840] | +0.9591 [-0.5107, +2.5322] |

## Paired contrasts at nominal 20%

| Contrast | Metric | Original 3-seed difference [95% interval] | Extended 5-seed difference [95% interval] |
| --- | --- | --- | --- |
| Wh_both minus Wh | clean_far (percentage points) | -0.7463 [-3.4015, +1.9236] | +0.8955 [-0.8891, +2.6988] |
| Wh_both minus Wh | episode_detection (percentage points) | +0.8289 [-1.4699, +3.1148] | +3.7300 [+2.0813, +5.4940] |
| Wh_both minus Wh | exit_far (percentage points) | +0.0000 [-1.6205, +1.6921] | -0.1613 [-1.6592, +1.0776] |
| Wh_both minus Wh | macro_f1 (F1 units) | +0.0198 [-0.0076, +0.0450] | +0.0246 [-0.0038, +0.0523] |
| Wh_both minus Wh | nonincorrect_burden (percentage points) | -0.2123 [-0.8461, +0.3778] | -0.1519 [-0.7139, +0.3138] |
| Wh_both minus Wh | onset (percentage points) | +0.1184 [-1.8060, +2.0140] | +1.9183 [+0.4400, +3.5399] |
| Wh_both minus Wh | timely (percentage points) | +0.8289 [-1.3608, +3.0088] | +2.9485 [+1.2862, +4.9398] |
| Wh_both minus Wh_counts | clean_far (percentage points) | -3.7313 [-6.4202, -1.2672] | -1.3433 [-3.3767, +0.4983] |
| Wh_both minus Wh_counts | episode_detection (percentage points) | -3.1972 [-5.3935, -1.1864] | -0.0355 [-2.0185, +1.7540] |
| Wh_both minus Wh_counts | exit_far (percentage points) | -1.0753 [-2.8090, +0.1628] | -0.4032 [-2.3832, +1.0585] |
| Wh_both minus Wh_counts | macro_f1 (F1 units) | -0.0034 [-0.0116, +0.0060] | +0.0032 [-0.0082, +0.0123] |
| Wh_both minus Wh_counts | nonincorrect_burden (percentage points) | -0.7431 [-1.2048, -0.3630] | -0.1911 [-0.6137, +0.1276] |
| Wh_both minus Wh_counts | onset (percentage points) | -2.9603 [-4.8742, -1.2417] | -0.7105 [-2.4098, +0.8844] |
| Wh_both minus Wh_counts | timely (percentage points) | -2.9011 [-5.1282, -0.9370] | -0.3552 [-2.2645, +1.5280] |
| Wh_both minus Wh_capacity | clean_far (percentage points) | -4.9751 [-7.9648, -2.4561] | -2.7612 [-4.8439, -0.8752] |
| Wh_both minus Wh_capacity | episode_detection (percentage points) | -3.1380 [-5.1181, -1.1947] | +0.2487 [-1.5095, +1.9881] |
| Wh_both minus Wh_capacity | exit_far (percentage points) | -0.9409 [-2.6208, +0.6945] | -0.4032 [-2.3159, +1.1823] |
| Wh_both minus Wh_capacity | macro_f1 (F1 units) | +0.0012 [-0.0098, +0.0118] | +0.0088 [-0.0004, +0.0157] |
| Wh_both minus Wh_capacity | nonincorrect_burden (percentage points) | -0.7594 [-1.3449, -0.3094] | -0.3038 [-0.8435, +0.1196] |
| Wh_both minus Wh_capacity | onset (percentage points) | -3.4932 [-5.7223, -1.5362] | -1.1012 [-2.9821, +0.6864] |
| Wh_both minus Wh_capacity | timely (percentage points) | -3.1972 [-5.5975, -1.1673] | -0.1776 [-2.0903, +1.7091] |

Intervals use 2,000 identical whole-component draws across all models and seeds, averaging seed-specific paired differences inside each draw. They are not intervals derived from five independent datasets, and they do not remove post hoc design or reused-fold uncertainty. Original intervals are read verbatim, not recalculated.

## Pooled macro-F1 by seed

| Seed | Wh | Wh + both | Wh + counts | Wh + current capacity |
| --- | --- | --- | --- | --- |
| 467 | 0.517495 | 0.541901 | 0.540832 | 0.535009 |
| 468 | 0.513605 | 0.520853 | 0.532247 | 0.525921 |
| 469 | 0.500283 | 0.527916 | 0.527693 | 0.526203 |
| 470 | 0.501299 | 0.528887 | 0.536423 | 0.524207 |
| 471 | 0.494848 | 0.530744 | 0.497239 | 0.494782 |

Per-fold results, fold-mean F1, per-seed/per-fold contrasts and selection choices are saved separately. Fold means are not pooled OOF F1.
