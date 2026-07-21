"""Validate a waveform surrogate model against a reference dataset.

Loads a validation dataset produced by generate_waveform_dataset.py, computes
h_plus and h_cross for each parameter sample theta with YOUR surrogate model
(fill in compute_surrogate_polarizations below), and reports the mismatch
between surrogate and reference waveforms.

Since the surrogate targets the exact waveforms of the reference model,
including its time and phase conventions, the mismatch is by default NOT
maximized over relative time and phase shifts:

    mismatch(a, b) = 1 - Re <a, b> / sqrt(<a, a> <b, b>),
    <a, b> = 4 df sum_f a(f) conj(b(f)) / PSD(f),   PSD = 1 (flat).

Pass --maximize-time-phase to compute the conventional maximized mismatch
instead (useful to diagnose whether errors are mere time/phase drifts).

Only numpy is required (the dataset file already contains everything).

Usage:
    python validate_surrogate.py validation_dataset.npz
"""

import argparse

import numpy as np


def compute_surrogate_polarizations(theta, parameter_names, frequencies, metadata):
    """Compute polarizations with YOUR surrogate model.

    ==================== FILL IN YOUR METHOD HERE ====================

    Parameters
    ----------
    theta : (n_samples, n_parameters) array
        Parameter samples; columns are given by parameter_names.
    parameter_names : list of str
        e.g. ['a_1', 'a_2', 'chirp_mass', 'mass_ratio', 'phase',
              'phi_12', 'phi_jl', 'theta_jn', 'tilt_1', 'tilt_2']
    frequencies : (n_frequencies,) array
        Uniform frequency grid in Hz on which to evaluate the waveforms.
        The reference waveforms are zero below metadata['f_min'].
    metadata : dict
        Fixed settings of the reference dataset: f_min, f_ref, approximant,
        duration, sampling_frequency, luminosity_distance, geocent_time.

    Returns
    -------
    h_plus, h_cross : (n_samples, n_frequencies) complex arrays
    """
    raise NotImplementedError("Plug in your surrogate model here.")


def mismatch(h_ref, h_model, frequencies, f_min, maximize=False, pad_factor=4):
    """Mismatch between two frequency-domain waveforms on a uniform grid,
    with a flat PSD. By default the raw, convention-preserving mismatch;
    with maximize=True, maximized over relative time and phase shifts.
    (To use a detector PSD instead, divide both waveforms by sqrt(PSD).)"""
    mask = frequencies >= f_min
    a = np.where(mask, h_ref, 0.0)
    b = np.where(mask, h_model, 0.0)
    norm = np.sqrt(np.sum(np.abs(a) ** 2) * np.sum(np.abs(b) ** 2))
    if norm == 0.0:
        return np.nan
    if not maximize:
        return 1.0 - np.real(np.sum(a * np.conj(b))) / norm
    # ifft of a * conj(b) evaluates the complex overlap on a grid of time
    # shifts; |.| maximizes over the phase, padding refines the time grid.
    n_fft = pad_factor * len(frequencies)
    correlation = np.abs(np.fft.ifft(a * np.conj(b), n=n_fft)) * n_fft
    k = np.argmax(correlation)
    # Parabolic interpolation around the peak for sub-grid time shifts.
    y_minus, y_0, y_plus = (
        correlation[k - 1],
        correlation[k],
        correlation[(k + 1) % n_fft],
    )
    denominator = y_minus - 2 * y_0 + y_plus
    peak = y_0
    if denominator < 0:
        delta = 0.5 * (y_minus - y_plus) / denominator
        peak = y_0 - 0.25 * (y_minus - y_plus) * delta
    return 1.0 - peak / norm


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset",
        type=str,
        help="Validation .npz file from generate_waveform_dataset.py",
    )
    parser.add_argument(
        "--outfile",
        type=str,
        default="mismatches.npz",
        help="Where to save per-sample mismatches.",
    )
    parser.add_argument(
        "--maximize-time-phase",
        action="store_true",
        help="Maximize the overlap over relative time and phase shifts "
        "(conventional mismatch) instead of the default raw mismatch.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    data = np.load(args.dataset)
    theta = data["theta"]
    parameter_names = list(data["parameter_names"])
    frequencies = data["frequencies"]
    f_min = float(data["f_min"])
    metadata = {
        key: data[key].item()
        for key in (
            "f_min",
            "f_ref",
            "approximant",
            "duration",
            "sampling_frequency",
            "luminosity_distance",
            "geocent_time",
        )
        if key in data
    }
    n_samples = theta.shape[0]
    print(f"Loaded {n_samples} validation waveforms from {args.dataset}")

    h_plus_model, h_cross_model = compute_surrogate_polarizations(
        theta, parameter_names, frequencies, metadata
    )

    if args.maximize_time_phase:
        print("Mismatches are maximized over relative time and phase shifts.")
    mismatches = np.zeros((n_samples, 2))
    for i in range(n_samples):
        mismatches[i, 0] = mismatch(
            data["h_plus"][i],
            h_plus_model[i],
            frequencies,
            f_min,
            maximize=args.maximize_time_phase,
        )
        mismatches[i, 1] = mismatch(
            data["h_cross"][i],
            h_cross_model[i],
            frequencies,
            f_min,
            maximize=args.maximize_time_phase,
        )

    np.savez(
        args.outfile,
        mismatches=mismatches,
        theta=theta,
        parameter_names=data["parameter_names"],
        polarizations=np.array(["plus", "cross"]),
        maximized_over_time_and_phase=args.maximize_time_phase,
    )
    print(f"Saved per-sample mismatches to {args.outfile}\n")

    print(f"{'':10s}{'mean':>12s}{'median':>12s}{'90%':>12s}{'99%':>12s}{'max':>12s}")
    for label, m in [("plus", mismatches[:, 0]), ("cross", mismatches[:, 1])]:
        stats = [
            np.nanmean(m),
            np.nanmedian(m),
            np.nanpercentile(m, 90),
            np.nanpercentile(m, 99),
            np.nanmax(m),
        ]
        print(f"{label:10s}" + "".join(f"{s:12.3e}" for s in stats))

    worst = np.argmax(np.nanmax(mismatches, axis=1))
    print(f"\nWorst sample: index {worst}, mismatch {np.nanmax(mismatches[worst]):.3e}")
    print(
        "  "
        + ", ".join(
            f"{name}={value:.3f}" for name, value in zip(parameter_names, theta[worst])
        )
    )


if __name__ == "__main__":
    main()
