# Real-time detection

`StreamingDetector` runs the same decision logic as the offline detector, but uses only
past samples, so it can sit behind a sensor and report beats as they happen.

| | Offline `detect_r_peaks` | Streaming `StreamingDetector` |
|---|---|---|
| Filtering | zero-phase (`sosfiltfilt`) | causal (`sosfilt`, state carried between chunks) |
| Derivative | central difference | original 5-point causal derivative |
| Memory | whole recording | constant, ≈ 1.5 s ring buffers |
| Latency | — | ≤ refractory + integration window + filter delay ≈ 0.39 s at 360 Hz |
| Chunk size | — | any; results are identical for every chunking |
| Throughput | ≈ 37 000× real time | ≈ 1 900× real time |

Peak picking waits one refractory period (200 ms) after a local maximum of the integrated
signal to confirm it, then applies the thresholds, T-wave test and search-back. The first two
seconds are buffered to initialise the thresholds and are then classified, so no beats are lost.

R-peak positions are recovered from the causal band-passed signal and corrected by the
filter's group delay at the QRS centre frequency (≈ 8.7 Hz).

```python
from ecg_analyzer import StreamingDetector

det = StreamingDetector(fs=360)
print(f"latency {det.latency * 1000:.0f} ms")
for chunk in source:
    for r in det.update(chunk):
        handle_beat(r)
det.flush()  # end of a short stream
det.reset()  # e.g. after electrodes reconnect
```

Try it in the terminal with `ecg-analyze stream`, or in the **Real-time** tab of the web app.
