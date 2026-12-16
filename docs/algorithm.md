# Algorithm

## Pre-processing

1. **Baseline removal** — two cascaded median filters (200 ms, 600 ms) estimate the baseline,
   which is subtracted. This preserves the ST segment better than a high-pass filter.
2. **Notch** at 50 or 60 Hz (zero-phase IIR, Q = 30).
3. **Band-pass** 0.5–40 Hz, 4th-order Butterworth, applied forwards and backwards.

## Pan-Tompkins (1985)

![Pan-Tompkins stages](images/pan_tompkins.png)

| Stage | Operation | Purpose |
|---|---|---|
| Band-pass | 5–15 Hz | Keep QRS energy, reject P/T waves, drift, EMG |
| Derivative | $y[n] = \frac{f_s}{8}(2x[n] + x[n-1] - x[n-3] - 2x[n-4])$ | Emphasise QRS slopes |
| Squaring | $y[n] = x[n]^2$ | Rectify, boost large slopes |
| Integration | 150 ms moving average | One smooth pulse per QRS |

**Adaptive thresholds.** Running estimates of the signal peak level $SPKI$ and noise peak level
$NPKI$ are updated with every classified peak:

$$SPKI \leftarrow 0.125\,PEAK + 0.875\,SPKI, \qquad NPKI \leftarrow 0.125\,PEAK + 0.875\,NPKI$$

$$THRESHOLD_1 = NPKI + 0.25\,(SPKI - NPKI), \qquad THRESHOLD_2 = 0.5\,THRESHOLD_1$$

**Search-back.** If no beat appears within 166 % of the mean of the last 8 RR intervals, the
largest peak in that gap above $THRESHOLD_2$ is accepted.

**T-wave discrimination.** A candidate within 360 ms of the previous beat is accepted only if its
maximal slope is at least half the slope of the previous QRS.

**Refractory period.** Two beats cannot be closer than 200 ms.

## Heart-rate variability

RR intervals outside 300–2000 ms, or more than 20 % away from a 5-beat running median
(ectopic beats, missed detections), are removed before computing:

| Domain | Metric | Definition |
|---|---|---|
| Time | SDNN | standard deviation of NN intervals |
| Time | RMSSD | $\sqrt{\overline{(NN_{i+1}-NN_i)^2}}$ |
| Time | pNN50 | % of successive differences > 50 ms |
| Frequency | LF, HF | Welch PSD of the 4 Hz spline-resampled tachogram, integrated over 0.04–0.15 and 0.15–0.4 Hz |
| Non-linear | SD1, SD2 | Poincaré ellipse axes: short- and long-term variability |

![HRV figures](images/hrv.png)

## References

- Pan J., Tompkins W. J. *A real-time QRS detection algorithm.* IEEE TBME 32(3), 1985.
- Task Force of the ESC and NASPE. *Heart rate variability: standards of measurement…* Circulation 93(5), 1996.
- Brennan M. et al. *Do existing measures of Poincaré plot geometry reflect nonlinear features of HRV?* IEEE TBME 48(11), 2001.
- McSharry P. E. et al. *A dynamical model for generating synthetic ECG signals.* IEEE TBME 50(3), 2003.
