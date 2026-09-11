"""
EXPLORATORY PROTOTYPE ONLY: FUTURE MULTIMODAL EXTENSION
======================================================
This module contains synthetic electrophysiology simulation and feature extraction logic
provided solely for future multimodal UI framework demonstration.

IMPORTANT SCIENTIFIC NOTICE:
- This module does NOT contain experimental biological data.
- The simulated traces are mathematical approximations of baseline tonic vs. burst firing
  and paroxysmal depolarizing shifts (PDS).
- It must NOT be presented as a validated Dravet syndrome classifier, clinical tool,
  or empirical biological proof.
- The approved scientific core of Stage 2 is the real GSE256142 transcriptomic phenotyping
  pipeline implemented in `src/stage2_phenotyping.py`.
"""

from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
MODELS_DIR = PROJECT_DIR / "models"
EPHYS_DATA_PATH = PROCESSED_DIR / "ephys_traces.csv"


def generate_mock_ephys_traces(
    n_samples: int = 60,
    duration_ms: int = 1000,
    sampling_rate_hz: int = 1000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Generate synthetic electrophysiology traces for UI mockup purposes:
    - Healthy-like (CTL): baseline resting potential (-65 mV) with regular spontaneous
      action potentials (3-6 Hz).
    - Disease-like (DS / Dravet): synthetic paroxysmal depolarizing shifts (PDS)
      and high-frequency burst clusters (15-30 Hz).

    Returns
    -------
    (traces, labels, sample_ids)
    where traces is (n_samples, duration_ms) float array in mV,
    labels is (n_samples,) binary int array (0 = healthy-like, 1 = disease-like),
    sample_ids is list of sample ID strings.
    """
    rng = np.random.RandomState(seed)
    n_points = int(duration_ms * (sampling_rate_hz / 1000.0))
    time_ms = np.linspace(0, duration_ms, n_points)

    traces = np.zeros((n_samples, n_points), dtype=float)
    labels = np.zeros(n_samples, dtype=int)
    sample_ids = []

    n_ctl = n_samples // 2
    n_ds = n_samples - n_ctl

    # Generate CTL traces
    for i in range(n_ctl):
        sample_ids.append(f"CTL_trace_{i+1:03d}")
        labels[i] = 0
        v_rest = -65.0 + rng.normal(0, 1.0)
        noise = rng.normal(0, 0.8, n_points)
        trace = v_rest + noise

        n_spikes = rng.randint(2, 6)
        spike_times = np.sort(rng.uniform(50, duration_ms - 50, n_spikes))
        for t_spk in spike_times:
            idx = int(t_spk * (sampling_rate_hz / 1000.0))
            for offset, amp in [(-2, 10), (-1, 35), (0, 75), (1, 30), (2, -10), (3, -15), (4, -8)]:
                pos = idx + offset
                if 0 <= pos < n_points:
                    trace[pos] += amp + rng.normal(0, 2.0)
        traces[i] = trace

    # Generate DS traces
    for j in range(n_ds):
        idx_sample = n_ctl + j
        sample_ids.append(f"DS_trace_{j+1:03d}")
        labels[idx_sample] = 1
        v_rest = -60.0 + rng.normal(0, 1.2)
        noise = rng.normal(0, 1.2, n_points)
        trace = v_rest + noise

        # Paroxysmal Depolarizing Shift (PDS)
        pds_start = rng.uniform(150, 300)
        pds_duration = rng.uniform(250, 450)
        pds_end = min(pds_start + pds_duration, duration_ms - 50)
        pds_mask = (time_ms >= pds_start) & (time_ms <= pds_end)
        trace[pds_mask] += 18.0 + rng.normal(0, 2.0, int(np.sum(pds_mask)))

        n_burst_spikes = rng.randint(12, 22)
        burst_times = np.sort(rng.uniform(pds_start, pds_end, n_burst_spikes))
        for t_spk in burst_times:
            s_idx = int(t_spk * (sampling_rate_hz / 1000.0))
            for offset, amp in [(-2, 12), (-1, 40), (0, 80), (1, 35), (2, -8), (3, -12), (4, -5)]:
                pos = s_idx + offset
                if 0 <= pos < n_points:
                    trace[pos] += amp + rng.normal(0, 2.0)

        n_extra = rng.randint(1, 4)
        extra_times = rng.uniform(50, duration_ms - 50, n_extra)
        for t_spk in extra_times:
            s_idx = int(t_spk * (sampling_rate_hz / 1000.0))
            for offset, amp in [(-1, 30), (0, 65), (1, 25)]:
                pos = s_idx + offset
                if 0 <= pos < n_points:
                    trace[pos] += amp
        traces[idx_sample] = trace

    return traces, labels, sample_ids


def extract_features(traces: np.ndarray, sampling_rate_hz: int = 1000) -> pd.DataFrame:
    """Extract electrophysiology summary features from voltage traces."""
    if traces.ndim == 1:
        traces = traces.reshape(1, -1)

    feature_rows = []
    spike_threshold_mv = 0.0

    for trace in traces:
        spikes = []
        for t in range(1, len(trace) - 1):
            if trace[t] > spike_threshold_mv and trace[t] > trace[t - 1] and trace[t] >= trace[t + 1]:
                spikes.append((t, trace[t]))

        spike_count = len(spikes)
        duration_sec = len(trace) / float(sampling_rate_hz)
        firing_rate_hz = spike_count / duration_sec if duration_sec > 0 else 0.0

        spike_amps = [amp - (-65.0) for (_, amp) in spikes]
        mean_spike_amp = float(np.mean(spike_amps)) if spike_amps else 0.0
        waveform_var = float(np.var(trace))

        if len(spikes) >= 3:
            isis = np.diff([t for (t, _) in spikes])
            burst_isis = [isi for isi in isis if isi < 50.0]
            burst_ratio = len(burst_isis) / float(len(isis)) if len(isis) > 0 else 0.0
        else:
            burst_ratio = 0.0

        depol_points = trace[trace > -50.0]
        max_depol = float(np.max(trace)) if len(trace) > 0 else -65.0
        mean_depol = float(np.mean(trace))
        pds_duration_ms = float(len(depol_points) * (1000.0 / sampling_rate_hz))

        feature_rows.append({
            "spike_count": float(spike_count),
            "firing_rate_hz": float(firing_rate_hz),
            "mean_spike_amplitude": round(mean_spike_amp, 3),
            "waveform_variance": round(waveform_var, 3),
            "burst_ratio": round(burst_ratio, 3),
            "max_depolarization": round(max_depol, 3),
            "mean_depolarization": round(mean_depol, 2),
            "pds_duration_ms": round(pds_duration_ms, 1),
        })

    return pd.DataFrame(feature_rows)


def detect_abnormal_segments(trace: np.ndarray, window_size: int = 50, threshold_mv: float = -45.0) -> list[tuple[int, int]]:
    """Flag intervals of sustained depolarization or high activity."""
    kernel = np.ones(window_size) / window_size
    smoothed = np.convolve(trace, kernel, mode="same")
    above = smoothed > threshold_mv

    segments = []
    in_segment = False
    start_idx = 0

    for i, val in enumerate(above):
        if val and not in_segment:
            in_segment = True
            start_idx = i
        elif not val and in_segment:
            in_segment = False
            if i - start_idx >= 30:
                segments.append((start_idx, i))
    if in_segment and (len(above) - start_idx >= 30):
        segments.append((start_idx, len(above)))

    return segments
