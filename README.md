# LeakBench inference speed and blur sensitivity

**Team project · Varsha S Rao and collaborators**

Two local experiments ask whether a polyp segmentation pipeline keeps up with a target frame rate and how a fixed decision rule responds to blur. This package contains the saved aggregate measurements, a standalone analysis and reusable parts of the original test scripts.

## Frame time

The lowest recorded pipeline p95 was **52.83 ms** for U-Net with ResNet-34 in FP32. It averaged 25.0 frames per second, yet the 95th-percentile frame time exceeded the 40 ms budget for 25 FPS by 12.83 ms. None of the eight configurations met that budget at p95.

| Model | Precision | Forward p95 | Pipeline p95 | Pipeline FPS |
|---|---|---:|---:|---:|
| XAttn | FP16 | 74.37 ms | 81.23 ms | 19.3 |
| XAttn | FP32 | 81.50 ms | 75.36 ms | 21.2 |
| U-Net R34 | FP16 | 27.22 ms | 53.37 ms | 24.5 |
| U-Net R34 | FP32 | 22.24 ms | 52.83 ms | 25.0 |
| SegFormer B2 | FP16 | 52.90 ms | 519.55 ms | 2.5 |
| SegFormer B2 | FP32 | 83.95 ms | 596.35 ms | 1.9 |
| FPN PVTv2-B2 | FP16 | 64.46 ms | 116.08 ms | 15.2 |
| FPN PVTv2-B2 | FP32 | 82.49 ms | 117.34 ms | 14.2 |

**Recorded environment.** RTX 3050 Laptop GPU, 4,096 MiB, PyTorch 2.5.1 with CUDA 12.1. Batch size one, 352 × 352 input and 1,920 × 1,080 pipeline frame. The original script measured 200 forward passes and 50 pipeline iterations per configuration after warm-up. It used random inputs for timing. FPS equals 1,000 divided by mean milliseconds.

**Limits.** The pipeline included preprocessing, inference, upsampling and component statistics. It omitted video capture, decoding, display and tracking. The timing loop computed component peaks and areas without applying the final alarm rule. Forward and pipeline timings came from separate trials, so subtracting percentiles cannot estimate overhead. Only XAttn had a checkpoint-loading path. The other models used untrained weights, which can change component counts and processing cost. These numbers cannot establish deployment performance or a fair ranking of trained systems.

## Controlled blur

The recorded XAttn FP16 sweep used the same 798 positive frames and 2,000 sampled negatives in 11 conditions. The negatives comprised 1,184 PolypGen and 816 HyperKvasir frames. A positive hit required at least one retained pixel inside the reference mask. Any retained region on a negative frame counted as a false alarm. The rule retained connected regions above 0.5 with a peak of at least 0.995 and an area of at least one pixel.

| Condition | Hits out of 798 | Positive hit rate | False alarms out of 2,000 |
|---|---:|---:|---:|
| Sharp | 691 | 86.59% | 77 |
| Linear, level 15 | 536 | 67.17% | 39 |
| Defocus, level 15 | 442 | 55.39% | 30 |
| Linear, level 31 | 266 | 33.33% | 19 |
| Defocus, level 31 | 159 | 19.92% | 14 |

The original test digitally blurred still frames. Lengths refer to a 352-pixel reference height and scale with frame height. The sharp and blurred conditions reuse frames. The lower alarm counts at higher blur coincide with fewer positive hits. A one-pixel overlap can qualify as a hit even with poor segmentation. These measurements do not establish patient-level performance, live video robustness or clinical utility.

The separate benchmark audit flagged shared masks between CVC-300 and CVC-ColonDB. Both names occur here. The exact files used by these two experiments have not been matched, so independence remains unresolved.

## Verify the summaries

Python 3.12 runs the aggregate analysis with its standard library. The optional benchmark functions and tests require NumPy and OpenCV.

~~~bash
python review.py --fps 25
python review.py --fps 30
python -m pip install -r requirements.txt
python -m unittest -v
~~~

The analysis reads recorded.json. Counts come from the unique integer consistent with each split size and its four-decimal rate. The code rejects ambiguous values. All eight timing rows and eleven blur rows were checked against the original console tables. No GPU inference or training was repeated.

## Optional local use

The implementation adapts the timing statistic, blur kernels and connected-component rule from bench_latency.py and blur_robustness.py. The original smoke_test.py also checks private model and dataset paths. A successful smoke-test log was unavailable.

- Pass a local inference callback and a device synchronization function to benchmark.time_callable. The caller controls which stages are timed.
- Pass an iterable of BGR image and binary mask pairs to benchmark.score. Use None for a negative frame. The prediction callback returns a two-dimensional probability map at the original resolution. Start a fresh iterable for each condition.
- Keep private inputs outside this folder. The release candidate excludes frame examples, labels for individual frames, paths, predictions, original logs, model architectures and weights. The benchmark functions require a separate prediction implementation for new measurements.
