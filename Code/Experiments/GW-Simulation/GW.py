import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    import numpy as np
    from matplotlib import pyplot as plt

    import lal
    import gwsurrogate

    import gpjax as gpx
    import jax
    from jax import numpy as jnp
    from pathlib import Path

    from utils.Model import load_model
    from utils.Training import load_dataset
    from utils.Plotting import (
        plot_with_focus,
        plot_single_prediction,
        plot_mismatch_boxplot,
        save,
    )
    import re

    from utils.Evaluation import inference

    jax.config.update("jax_enable_x64", True)
    prefix = Path("Experiments/GW-Simulation/Data/")  # for file storage
    return (
        Path,
        gpx,
        gwsurrogate,
        inference,
        jax,
        jnp,
        lal,
        load_dataset,
        load_model,
        np,
        plot_mismatch_boxplot,
        plot_single_prediction,
        plot_with_focus,
        plt,
        prefix,
        re,
        save,
    )


@app.cell
def _(gwsurrogate):
    # gwsurrogate.catalog.pull('NRSur7dq4') # Download the model - Only required once
    sur = gwsurrogate.LoadSurrogate("NRSur7dq4v2")
    return (sur,)


@app.cell
def _(jax, np, sur):
    q_bounds = (1.0, 4.0)  # Min / max of black hole mass ratios
    spin_bounds = (-0.4, 0.4)  # Min / max of normalized spin components
    dt = 0.1  # Ground truth model time step size
    f_low = 0.0  # Ground truth model minimum modelled frequency

    def generate_GW_parameters(key, n_P):
        # Generate Uniform[0,1) data
        P = jax.random.uniform(key, (n_P, 7))
        # Slice out parameters and linearly scale to bounds
        qs = P[:, 0] * (q_bounds[1] - q_bounds[0]) + q_bounds[0]
        A_spins = P[:, 1:4] * (spin_bounds[1] - spin_bounds[0]) + spin_bounds[0]
        B_spins = P[:, 4:] * (spin_bounds[1] - spin_bounds[0]) + spin_bounds[0]

        # return GW parameters as expected by our model (as normalized data matrix)
        # and as expected by ground truth model (as sets of parameters in bounds)
        model_params = (qs.squeeze(), A_spins, B_spins)
        return P, model_params

    def generate_GW_modes(mode, qs, chiAs, chiBs):
        # Generate given mode for parameter arrays using GWSurrogate model
        # GWSurroate is not vmappable and has no vectorized API, so a for loop must do :(
        hs = []
        for q, chiA, chiB in zip(qs, chiAs, chiBs):
            t, h, _ = sur(q, chiA, chiB, dt=dt, f_low=f_low, ellMax=2)
            hs.append(h[mode])
        hs = np.array(hs)
        return t, hs

    return (
        dt,
        f_low,
        generate_GW_modes,
        generate_GW_parameters,
        q_bounds,
        spin_bounds,
    )


@app.cell
def _(np):
    def normalize(data):
        max = np.max(data, axis=0, keepdims=True)
        min = np.min(data, axis=0, keepdims=True)
        normalized_data = (data - min) / (max - min)
        return normalized_data, max, min

    def input_transformation(t, mode, n_t):
        amplitudes = np.abs(mode)
        phases = np.unwrap(np.angle(mode))

        # Sample more close to end of interval
        t_normalized, max_t, min_t = normalize(t)
        t_new = (1 - np.logspace(0, -1, n_t, endpoint=True)) / 0.9
        idx = np.searchsorted(t_normalized, t_new)
        amplitudes_new = amplitudes[:, idx]
        phases_new = phases[:, idx]

        return np.linspace(0, 1, n_t), amplitudes_new, phases_new

    return (input_transformation,)


@app.cell
def _(
    generate_GW_modes,
    generate_GW_parameters,
    input_transformation,
    jax,
    jnp,
    load_dataset,
):
    def generate_or_load_dataset(base_path, seed, n_P, n_t, mode, variable):
        path = base_path / f"{n_P}/{mode}-{variable}.npz"
        if not path.exists():
            print(
                f"Generating dataset for mode {mode}, variable {variable} and with {n_P} samples."
            )
            print(path)
            key = jax.random.key(seed)
            P, (qs, chiAs, chiBs) = generate_GW_parameters(key, n_P)
            t, hs = generate_GW_modes(mode, qs, chiAs, chiBs)
            t_new, amps, phases = input_transformation(t, hs, n_t)
            y = amps if variable == "Amplitude" else phases
            jnp.savez(path, P=P, X=t_new, y=y.ravel())

        P, T, y = load_dataset(path)
        print(
            f"Loaded {P.shape[0]} samples of {variable}s for mode {mode} at {len(T)} timepoints."
        )
        return P, T, y

    return (generate_or_load_dataset,)


@app.cell
def _():
    # Define which dataset to generate
    mode = (2, 1)
    variable = "Phase"
    return mode, variable


@app.cell
def _(generate_or_load_dataset, mode, prefix, variable):
    train_data_path = prefix / "Train-Data"
    n_train = 1024
    n_t_train = 128
    train_seed = 8928124
    P_train, T_train, y_train = generate_or_load_dataset(
        train_data_path, train_seed, n_train, n_t_train, mode, variable
    )
    return


@app.cell
def _(generate_or_load_dataset, gpx, mode, prefix, variable):
    cond_data_path = prefix / "Conditioning-Data"
    n_cond = 2000
    n_t_cond = 256
    cond_seed = 6593756
    P_cond, T_cond, y_cond = generate_or_load_dataset(
        cond_data_path, cond_seed, n_cond, n_t_cond, mode, variable
    )

    D_cond = gpx.SeparableDataset(P_cond, T_cond, y_cond)
    return D_cond, cond_data_path, cond_seed, n_cond, n_t_cond


@app.cell
def _(generate_or_load_dataset, mode, prefix, variable):
    val_data_path = prefix / "Validation-Data"
    n_val = 256
    n_t_val = 400
    val_seed = 87387365
    P_val, T_val, y_val = generate_or_load_dataset(
        val_data_path, val_seed, n_val, n_t_val, mode, variable
    )
    return P_val, T_val, n_t_val, n_val, y_val


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Visualize single model's prediction in transformed input space
    """)
    return


@app.cell
def _(
    D_cond,
    P_val,
    Path,
    T_val,
    gpx,
    jnp,
    load_model,
    n_t_val,
    n_val,
    np,
    plot_single_prediction,
    prefix,
    save,
    y_val,
):
    run_name = "Best_21_Phase"
    checkpoint_path = Path(f"{prefix}/Checkpoints/{run_name}.eqx")

    opt_prior = load_model(checkpoint_path)
    likelihood = gpx.likelihoods.Gaussian(num_datapoints=D_cond.n, obs_stddev=0.001)
    opt_posterior = opt_prior * likelihood
    cond_posterior = opt_posterior.condition_on_data(D_cond, jitter=1e-9)

    p_eval = 3
    n_t_eval = 4000
    t_eval = np.linspace(0, 1, n_t_eval)
    _latent_dist = cond_posterior.predict(
        P_val[p_eval][None], t_eval[:, None], return_covariance_type="diagonal"
    )
    _predictive_dist = cond_posterior.likelihood(_latent_dist)

    mean = _predictive_dist.mean
    std = jnp.sqrt(_predictive_dist.variance)

    _plot = plot_single_prediction(
        t_true=T_val,
        y_true=y_val.reshape(n_val, n_t_val)[p_eval],
        t_pred=t_eval,
        pred_mean=mean,
        pred_std=std,
        title="Exemplary prediction for phase of mode (2,1)",
    )
    _plot
    save(_plot, "Experiments/GW-Simulation/Plots/21-Phase-Example")
    return n_t_eval, p_eval, t_eval


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Prediction on test set
    """)
    return


@app.cell
def _(
    generate_GW_modes,
    generate_GW_parameters,
    jax,
    jnp,
    load_dataset,
    prefix,
):
    test_mode = (2, 1)

    # Generate test set (without input transformation!)
    n_test = 128
    test_seed = 8658392
    test_data_path = prefix / f"Test-Data/{n_test}/{test_mode}.npz"
    if not test_data_path.exists():
        print(f"Generating testset with seed {test_seed} and {n_test} samples.")
        key = jax.random.key(test_seed)
        P, (qs, chiAs, chiBs) = generate_GW_parameters(key, n_test)
        t, hs = generate_GW_modes(test_mode, qs, chiAs, chiBs)
        jnp.savez(test_data_path, P=P, X=t, y=hs)

    P_test, T_test, mode_true = load_dataset(test_data_path)
    return P_test, T_test, mode_true, n_test, test_mode


@app.cell
def _(
    P_test,
    Path,
    T_test,
    cond_data_path,
    cond_seed,
    generate_or_load_dataset,
    gpx,
    inference,
    load_model,
    mode_true,
    n_cond,
    n_t_cond,
    n_t_eval,
    n_test,
    np,
    p_eval,
    plot_with_focus,
    plt,
    prefix,
    re,
    t_eval,
    test_mode,
):
    _run_name = "Best"

    variables = ["Amplitude", "Phase"]
    included_modes = [(2, 2), (2, 1), (2, 0), (2, -1), (2, -2)]

    amplitude_means = []
    phase_means = []
    for _variable in variables:
        for _mode in included_modes:
            # Load checkpoint
            mode_str = re.sub("\(|\ |\)|\,", "", str(_mode))
            _checkpoint_name = f"{_run_name}_{mode_str}_{_variable}"
            _checkpoint_path = Path(f"{prefix}/Checkpoints/{_checkpoint_name}.eqx")
            checkpoint = load_model(_checkpoint_path)
            # Load conditioning sets
            _D_cond = gpx.SeparableDataset(
                *generate_or_load_dataset(
                    cond_data_path, cond_seed, n_cond, n_t_cond, _mode, _variable
                )
            )

            # Conditioning
            _likelihood = gpx.likelihoods.Gaussian(
                num_datapoints=_D_cond.n, obs_stddev=0.001
            )
            posterior = checkpoint * _likelihood
            _cond_posterior = posterior.condition_on_data(_D_cond, jitter=1e-9)

            print(f"Running inference for model {_checkpoint_name}")
            _mean, _std = inference(
                _cond_posterior, P_test, t_eval[:, None], batch_size_P=128
            )
            _mean = _mean.reshape(n_test, n_t_eval)
            # _std = _std.reshape(n_test, n_t_eval)
            if _variable == "Amplitude":
                amplitude_means.append(_mean)
            else:
                phase_means.append(_mean)

    amplitude_means = np.array(amplitude_means)
    phase_means = np.array(phase_means)
    print(_D_cond.__repr__())

    def back_transform(amplitudes, phases, t_max, t_min):
        t_rec_norm = (1 - np.logspace(0, -1, n_t_eval, endpoint=True)) / 0.9
        t_rec = t_rec_norm * (t_max - t_min) + t_min
        modes = amplitudes * np.exp(1j * phases)
        return t_rec, modes

    t_rec, mode_rec = back_transform(amplitude_means, phase_means, 100, -4300)

    print(mode_rec.shape)
    mode_index = included_modes.index(test_mode)
    prediction = mode_rec[mode_index]
    _fig, (_ax1, _ax2) = plt.subplots(2)
    plot_with_focus(
        _ax1,
        T_test,
        mode_true[p_eval].real,
        label="Ground Truth",
        linewidth=1.0,
    )
    plot_with_focus(
        _ax1,
        t_rec,
        prediction[p_eval].real,
        label="Prediction",
        linestyle="--",
        linewidth=1.0,
    )
    plot_with_focus(
        _ax2,
        T_test,
        mode_true[p_eval].imag,
        label="Ground Truth",
        linewidth=1.0,
    )
    plot_with_focus(
        _ax2,
        t_rec,
        prediction[p_eval].imag,
        label="Prediction",
        linestyle="--",
        linewidth=1.0,
    )
    _fig.gca()
    return included_modes, mode_rec, t_rec


@app.cell
def _(T_test, jax, jnp, mode_rec, t_rec):
    # Interpolate ground truth to grid of predictions
    mode_rec_int = jax.vmap(
        jax.vmap(lambda mode: jnp.interp(T_test, t_rec, mode), in_axes=0, out_axes=0),
        in_axes=1,
        out_axes=1,
    )(mode_rec)

    print(mode_rec.shape)
    print(mode_rec_int.shape)
    # y_true = jax.vmap(lambda mode: jnp.interp(t_rec, T_test, mode))(mode_true)
    # print(y_pred.shape)
    # print(y_true.shape)
    # plt.plot(y_pred[p_eval])
    # plt.plot(y_true[p_eval])
    return (mode_rec_int,)


@app.cell
def _():
    # print(RMSE(y_true.real, 0))
    # plot_RMSEs(y_true.real, y_pred.real, RMSE, t_rec, [0], ["Test"])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Evaluation of produced polarizations
    """)
    return


@app.cell
def _(P_test, dt, f_low, np, q_bounds, spin_bounds, sur):
    def generate_ground_truth_polarizations(P, inclination, azimuth, ell_max):
        # Uses GWSurrogate to directly generate the polarizations without explicitly constructing the modes. This is the gold standard ground truth that I want to obtain.
        # Depends not just on the BBH parameters 'P', but also on the observer inclination and azimuth.
        qs = P[:, 0] * (q_bounds[1] - q_bounds[0]) + q_bounds[0]
        A_spins = P[:, 1:4] * (spin_bounds[1] - spin_bounds[0]) + spin_bounds[0]
        B_spins = P[:, 4:] * (spin_bounds[1] - spin_bounds[0]) + spin_bounds[0]
        polarizations = []
        for q, chiA, chiB in zip(qs, A_spins, B_spins):
            t, h, _ = sur(
                q,
                chiA,
                chiB,
                dt=dt,
                f_low=f_low,
                ellMax=ell_max,
                inclination=inclination,
                phi_ref=azimuth,
            )
            polarizations.append(h)
        polarizations = np.array(polarizations)
        return polarizations

    # Observer position in the BBH frame, in radians
    inclination = 1.1
    azimuth = 1.1

    pols_true = generate_ground_truth_polarizations(
        P_test, inclination, azimuth, ell_max=2
    )
    return azimuth, inclination, pols_true


@app.cell
def _(
    T_test,
    azimuth,
    inclination,
    included_modes,
    lal,
    mode_rec_int,
    np,
    plot_with_focus,
    plt,
    pols_true,
    save,
):
    def reconstruct_polarizations_from_modes(mode_list, inclination, azimuth):
        pols_rec = np.zeros_like(pols_true, dtype=complex)
        for lm in mode_list:
            ell, m = lm
            lm_index = included_modes.index(lm)
            _mode = mode_rec_int[lm_index]
            Y_lm = lal.SpinWeightedSphericalHarmonic(
                inclination, np.pi / 2.0 - azimuth, -2, ell, m
            )
            pols_rec += Y_lm * _mode
        return pols_rec

    pols_rec = reconstruct_polarizations_from_modes(
        [(2, -2), (2, 1), (2, 0), (2, -1), (2, 2)], inclination, azimuth
    )
    _p_eval = 0
    fig, ax = plt.subplots()
    plot_with_focus(
        ax,
        T_test,
        pols_rec.real[_p_eval],
        label="Prediction",
        linestyle="-",
        linewidth=1.0,
    )
    plot_with_focus(
        ax,
        T_test,
        pols_true.real[_p_eval],
        label="Ground truth",
        linestyle="-",
        linewidth=1.0,
    )
    ax.set_title("Exemplary reconstructed waveform")
    save(ax, "Experiments/GW-Simulation/Plots/Reconstructed-Waveform-Example")
    return (pols_rec,)


@app.cell(disabled=True)
def _(T_test, np, plot_mismatch_boxplot, pols_rec, pols_true):
    def time_series_to_frequency_series(t, x):
        fft_result = np.fft.fft(x, axis=-1)
        freqs = np.fft.fftfreq(len(t), d=t[1] - t[0])
        return freqs, fft_result

    # Function taken from script given to me by Maximilian Dax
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

    def mismatches_time_domain(
        # Wraps function 'mismatch' but calculates mean mismatch across samples
        # and transforms time series into frequency series first
        pol_ref,
        pol_model,
        times,
        f_min,
        maximize=False,
        pad_factor=4,
    ):
        freqs, h_ref = time_series_to_frequency_series(times, pol_ref)
        freqs, h_model = time_series_to_frequency_series(times, pol_model)
        mismatches = [
            mismatch(a, b, freqs, f_min, maximize, pad_factor)
            for a, b in zip(h_ref, h_model)
        ]

        return np.array(mismatches)

    mismatches_plus = mismatches_time_domain(
        pols_true.real, pols_rec.real, T_test, f_min=0, maximize=True
    )
    mismatches_cross = mismatches_time_domain(
        -pols_true.imag, -pols_rec.imag, T_test, f_min=0, maximize=True
    )
    mismatches = [mismatches_plus, mismatches_cross]
    labels = [r"$h_+$", r"$h_\times$"]

    for label, mismatch in zip(labels, mismatches):
        print(label + ":")
        print(f"Mean mismatch: {mismatch.mean():.3f}")
        print(f"Median mismatch: {np.median(mismatch):.3f}")

    plot_mismatch_boxplot(mismatches, labels)
    return


if __name__ == "__main__":
    app.run()
