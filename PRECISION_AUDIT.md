# LeakBench · FP16 and FP32 timing comparison

**Team project · Varsha S Rao and collaborators**

## Where the speed changes direction

For XAttn, switching from FP32 to FP16 reduced the 95th-percentile (p95) forward time from 81.50 to 74.37 ms. The pipeline p95 rose from 75.36 to 81.23 ms. Average throughput fell from 21.2 to 19.3 frames per second.

The table shows FP16 minus FP32 for each model. Negative time and memory values indicate reductions. Positive FPS values indicate higher throughput.

| Model | Forward p95 (ms) | Pipeline p95 (ms) | Pipeline FPS | Peak forward memory (MiB) |
|---|---:|---:|---:|---:|
| XAttn | −7.13 | +5.87 | −1.9 | −74.1 |
| U-Net R34 | +4.98 | +0.54 | −0.5 | −63.4 |
| SegFormer B2 | −31.05 | −76.80 | +0.6 | −91.4 |
| FPN PVTv2-B2 | −18.03 | −1.26 | +1.0 | −80.7 |

## What to compare

FP16 used less peak memory during the forward pass for every model. Only SegFormer B2 and FPN PVTv2-B2 also had lower pipeline p95. U-Net R34 recorded higher p95 in both trials.

For a frame deadline, check the pipeline p95 directly. For example, U-Net R34 averaged 25.0 FPS in FP32, but its p95 of 52.83 ms exceeded the 40 ms frame budget at 25 FPS. Throughput uses the mean frame time. A p95 value describes the slower end of the distribution.

## Method and limits

The script pairs the FP16 and FP32 entries for each model in [recorded.json](recorded.json). It flags a reversal only when the two p95 changes have opposite signs. Differences use the published rounded measurements.

The original benchmark used random inputs on an RTX 3050 Laptop GPU. It timed 200 forward passes and 50 pipeline iterations separately after warm-up. The pipeline included preprocessing, inference, upsampling and component statistics. It excluded capture, decoding, display and tracking. The separate p95 measurements cannot isolate processing overhead or explain the reversal.

Only XAttn had a checkpoint-loading path. The other models used untrained weights, which can affect component processing. These summaries cannot establish statistical significance, accuracy or live performance. No inference was rerun.

## Reproduce the comparison

Run from the existing LeakBench repository root using Python 3.12 and the standard library.

```sh
python precision_audit.py
python -m unittest -v test_precision_audit
```

The JSON output includes both precision settings, signed changes and counts of models with reductions. The analysis needs only the existing aggregate file.
