# LeakBench blur sensitivity by dataset

**Team project · Varsha S Rao and collaborators**

Which test sets account for the drop in hits when the same XAttn pipeline processes digitally blurred images? This extension breaks down the pooled results in the README across five positive test sets, then bounds how many original hits could have become misses.

## Where did the hit rate fall most?

At defocus level 15, XAttn recorded **442 hits on 798 positive frames**, down from 691 on sharp frames. ETIS showed the largest change in hit rate, from 76.02% to 23.98%. ETIS and CVC-ColonDB together accounted for 196 of the 249 fewer hits (78.7%).

| Dataset | Frames | Sharp hits | Blurred hits | Net drop | Drop in percentage points |
|---|---:|---:|---:|---:|---:|
| Kvasir | 100 | 99 | 77 | 22 | 22.00 |
| CVC-ClinicDB | 62 | 62 | 47 | 15 | 24.19 |
| CVC-ColonDB | 380 | 322 | 228 | 94 | 24.74 |
| ETIS | 196 | 149 | 47 | 102 | 52.04 |
| CVC-300 | 60 | 59 | 43 | 16 | 26.67 |

The largest drop depends on blur severity. At defocus level 31, CVC-300 fell from 59 hits to 5 in 60 frames, a decline of 90 percentage points. CVC-ColonDB had the largest drop by count at that level, with 236 fewer hits in 380 frames.

## How many hits became misses?

Some frames missed on the sharp pass could become hits on the blurred pass. The totals alone cannot identify those frames. For example, ETIS recorded 149 sharp hits and 47 blurred hits on 196 frames at defocus level 15. If all 47 blurred hits were also sharp hits, 102 sharp hits became misses. If none overlapped, all 149 sharp hits became misses.

Given **S** sharp hits and **B** blurred hits on the same **N** frames, at least max(0, S − B) and at most min(S, N − B) sharp hits can become misses. Adding those limits across the five test sets gives **249 to 356 possible losses** at defocus level 15. This range follows from the counts alone. It describes the possible pairings of outcomes and carries no confidence level.

## Evidence and limits

The original blur_robustness.py builds one list of frames, then loops over the sharp condition and ten blur settings. The analysis uses its saved split sizes and four-decimal rates in recorded.json. It recovers each count with review.hits and checks the pooled totals. It assumes the same frames were processed every time. Equal split sizes alone cannot verify their identities.

One retained pixel within the mask suffices for a hit. A hit can therefore coexist with poor mask coverage. The sweep uses digitally blurred still frames, with levels scaled to a reference height of 352 pixels. The numbers describe one checkpoint. They do not establish live video or patient-level performance. Possible overlap between CVC-300 and CVC-ColonDB remains unresolved, so totals count benchmark entries.

## Reproduce the analysis

Run these commands from the repository root with Python 3.12. The new code uses only the standard library and the existing summaries. The full repository tests also need the packages in requirements.txt.

~~~bash
python blur_by_dataset.py
python -m unittest -v test_blur_by_dataset
~~~

The script compares each setting against sharp frames and prints all 50 dataset comparisons. It does not rerun inference or require images, masks, model weights or frame identifiers.
