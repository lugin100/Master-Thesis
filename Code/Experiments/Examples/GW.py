import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    import numpy as np
    from matplotlib import pyplot as plt
    import gwsurrogate

    import gpjax as gpx
    import jax
    from jax import numpy as jnp
    from pathlib import Path

    from utils.Model import load_model
    from utils.Training import load_dataset

    jax.config.update("jax_enable_x64", True)
    prefix = Path("Experiments/Examples/Data/GW")  # for file storage
    return (
        Path,
        gpx,
        gwsurrogate,
        jax,
        jnp,
        load_dataset,
        load_model,
        np,
        plt,
        prefix,
    )


@app.cell
def _(gwsurrogate):
    # gwsurrogate.catalog.pull('NRSur7dq4') # Download the model - Only required once
    sur = gwsurrogate.LoadSurrogate("NRSur7dq4")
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
            t, h, _ = sur(q, chiA, chiB, dt=dt, f_low=f_low)
            hs.append(h[mode])
        hs = np.array(hs)
        return t, hs

    return generate_GW_modes, generate_GW_parameters


@app.cell
def _(np):
    n_t_train = 128

    def normalize(data):
        max = np.max(data, axis=0, keepdims=True)
        min = np.min(data, axis=0, keepdims=True)
        normalized_data = (data - min) / (max - min)
        return normalized_data, max, min

    def input_transformation(t, mode):
        amplitudes = np.abs(mode)
        phases = np.unwrap(np.angle(mode))

        # Sample more close to end of interval
        t_normalized, max_t, min_t = normalize(t)
        t_new = (1 - np.logspace(0, -1, n_t_train, endpoint=True)) / 0.9
        idx = np.searchsorted(t_normalized, t_new)
        amplitudes_new = amplitudes[:, idx]
        phases_new = phases[:, idx]

        return np.linspace(0, 1, n_t_train), amplitudes_new, phases_new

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
    def generate_or_load_dataset(base_path, seed, n_P, mode, variable):
        path = base_path / f"{n_P}/{mode}-{variable}.npz"
        if not path.exists():
            print(
                f"Generating dataset for mode {mode}, variable {variable} and with {n_P} samples."
            )
            key = jax.random.key(seed)
            P, (qs, chiAs, chiBs) = generate_GW_parameters(key, n_P)
            t, hs = generate_GW_modes(mode, qs, chiAs, chiBs)
            t_new, amps, phases = input_transformation(t, hs)
            y = amps if variable == "amplitude" else phases
            jnp.savez(path, P=P, X=t_new, y=y.ravel())

        P, T, y = load_dataset(path)
        print(
            f"Loaded {P.shape[0]} samples of {variable}s for mode {mode} at {len(T)} timepoints."
        )
        return P, T, y

    return (generate_or_load_dataset,)


@app.cell
def _():
    mode = (2, 2)
    variable = "amplitude"
    return mode, variable


@app.cell
def _(generate_or_load_dataset, gpx, mode, prefix, variable):
    train_data_path = prefix / "Train-Data"
    n_train = 1024
    train_seed = 8928124
    P_train, T_train, y_train = generate_or_load_dataset(
        train_data_path, train_seed, n_train, mode, variable
    )

    D_train = gpx.SeparableDataset(P_train, T_train, y_train)
    return D_train, T_train, n_train, train_data_path, train_seed


@app.cell
def _(generate_or_load_dataset, mode, prefix, variable):
    val_data_path = prefix / "Validation-Data"
    n_val = 256
    val_seed = 87387365
    P_val, T_val, y_val = generate_or_load_dataset(
        val_data_path, val_seed, n_val, mode, variable
    )
    return P_val, T_val, y_val


@app.cell
def _(
    generate_GW_modes,
    generate_GW_parameters,
    jax,
    jnp,
    load_dataset,
    mode,
    prefix,
):
    # Generate test set (without input transformation!)
    n_test = 512
    test_seed = 8658392
    test_data_path = prefix / f"Test-Data/{n_test}/{mode}.npz"
    if not test_data_path.exists():
        print(f"Generating testset with seed {test_seed} and {n_test} samples.")
        key = jax.random.key(test_seed)
        P, (qs, chiAs, chiBs) = generate_GW_parameters(key, n_test)
        t, hs = generate_GW_modes(mode, qs, chiAs, chiBs)
        jnp.savez(test_data_path, P=P, X=t, y=hs)

    P_test, T_test, mode_test = load_dataset(test_data_path)
    return P_test, T_test, hs, mode_test, qs, t


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Visualize single model's prediction in transformed input space
    """)
    return


@app.cell
def _(
    D_train,
    P_val,
    Path,
    T_val,
    gpx,
    jnp,
    load_model,
    np,
    plt,
    prefix,
    y_val,
):
    run_name = "Test-Amps"
    checkpoint_path = Path(f"{prefix}/Checkpoints/{run_name}.eqx")

    opt_prior = load_model(checkpoint_path)
    likelihood = gpx.likelihoods.Gaussian(num_datapoints=D_train.n, obs_stddev=0.001)
    opt_posterior = opt_prior * likelihood
    cond_posterior = opt_posterior.condition_on_data(D_train, jitter=1e-9)

    q_eval = 17
    t_eval = np.linspace(0, 1, 1000)
    _latent_dist = cond_posterior.predict(
        P_val[q_eval][None], t_eval[:, None], return_covariance_type="diagonal"
    )
    _predictive_dist = cond_posterior.likelihood(_latent_dist)

    mean = _predictive_dist.mean
    std = jnp.sqrt(_predictive_dist.variance)
    plt.fill_between(
        t_eval,
        mean - 2 * std,
        mean + 2 * std,
        alpha=0.6,
        label="Two sigma",
    )
    plt.plot(T_val, y_val.reshape(256, 128)[q_eval], linestyle="--", color="red")
    plt.plot(t_eval, mean, alpha=0.5, color="cyan")
    plt.gca()
    return cond_posterior, q_eval, t_eval


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Prediction on test set
    """)
    return


@app.cell
def _(
    P_test,
    Path,
    T_test,
    cond_posterior,
    generate_or_load_dataset,
    gpx,
    load_model,
    mode,
    mode_test,
    n_train,
    np,
    plot_with_focus,
    plt,
    prefix,
    q_eval,
    t_eval,
    train_data_path,
    train_seed,
):
    _run_name = "Test"

    variables = ["amplitude", "phase"]

    means = []
    for _variable in variables:
        # Load checkpoint
        _checkpoint_path = Path(
            f"{prefix}/Checkpoints/{_run_name}-{mode}-{_variable}.eqx"
        )
        checkpoint = load_model(_checkpoint_path)

        # Load conditioning sets
        D_cond = gpx.SeparableDataset(
            *generate_or_load_dataset(
                train_data_path, train_seed, n_train, mode, _variable
            )
        )

        # Conditioning
        _likelihood = gpx.likelihoods.Gaussian(
            num_datapoints=D_cond.n, obs_stddev=0.001
        )
        posterior = checkpoint * _likelihood
        _cond_posterior = posterior.condition_on_data(D_cond, jitter=1e-9)
        _latent_dist = _cond_posterior.predict(
            P_test[q_eval][None], t_eval[:, None], return_covariance_type="diagonal"
        )
        _predictive_dist = cond_posterior.likelihood(_latent_dist)
        mean_pred = _predictive_dist.mean
        means.append(mean_pred)

    def back_transform(amplitudes, phases, t_max, t_min):
        N_eval = amplitudes.shape[-1]
        t_rec_norm = (1 - np.logspace(0, -1, N_eval, endpoint=True)) / 0.9
        t_rec = t_rec_norm * (t_max - t_min) + t_min
        modes = amplitudes * np.exp(1j * phases)
        return t_rec, modes

    t_rec, mode_rec = back_transform(means[0], means[1], 100, -4300)

    print(mode_test.shape)
    _fig, (_ax1, _ax2) = plt.subplots(2)
    plot_with_focus(
        _ax1,
        T_test,
        mode_test.reshape(-1, 44001)[q_eval].real,
        label="Ground Truth",
        linewidth=1.0,
    )
    plot_with_focus(
        _ax1, t_rec, mode_rec.T.real, label="Prediction", linestyle="--", linewidth=1.0
    )
    _ax1.legend()
    plot_with_focus(
        _ax2,
        T_test,
        mode_test.reshape(-1, 44001)[q_eval].imag,
        label="Ground Truth",
        linewidth=1.0,
    )
    plot_with_focus(
        _ax2, t_rec, mode_rec.T.imag, label="Prediction", linestyle="--", linewidth=1.0
    )
    _ax2.legend()
    return mode_rec, t_rec


@app.cell
def _(T_train, amps_train, phases_train, plt):
    q_plot = 0

    _fig, (_ax1, _ax2) = plt.subplots(1, 2)
    _ax1.plot(T_train, amps_train.reshape(512, 100)[q_plot])
    _ax1.set_title("Amplitudes")
    _ax2.plot(T_train, phases_train.reshape(512, 100)[q_plot])
    _ax2.set_title("Phases")
    _fig.gca()
    return


@app.cell
def _(np, plt):
    from matplotlib.ticker import FixedLocator, ScalarFormatter

    breakpoint = -500
    focus_multiplier = 3.0

    def forward(t):
        return np.where(
            t < breakpoint, t, breakpoint + (t - breakpoint) * focus_multiplier
        )

    def backward(t):
        return np.where(
            t < breakpoint, t, (t - breakpoint) / focus_multiplier + breakpoint
        )

    # plt.plot(t, [backward(a) for a in t])
    fig, ax = plt.subplots(layout="constrained")

    def plot_with_focus(ax, t, x, **kwargs):
        ax.plot(t, x, **kwargs)
        ax.set_xscale("function", functions=(forward, backward))
        ax.grid(True, linewidth=1.0, axis="x")
        major_tick_pos = [-4000, -3500, -3000, -2500, -2000, -1500, -1000, -500, 0]
        minor_tick_pos = [-250, 100]
        ax.xaxis.set_major_locator(FixedLocator(major_tick_pos))
        ax.xaxis.set_minor_locator(FixedLocator(minor_tick_pos))
        ax.xaxis.set_minor_formatter(ScalarFormatter())

    return (plot_with_focus,)


@app.cell
def _(hs, plot_with_focus, plt, t):
    _fig, (_ax1, _ax2) = plt.subplots(2)
    plot_with_focus(_ax1, t, hs.real.T)
    _ax1.set_title("Real part")
    plot_with_focus(_ax2, t, hs.imag.T)
    _ax2.set_title("Imaginary part")
    _fig.gca()
    return


@app.cell
def _():
    return


@app.cell
def _():
    # D_amp_train = gpx.SeparableDataset(A=P_train, B=T_train, y=amps_train)
    # D_phase_train = gpx.SeparableDataset(A=P_train, B=T_train, y=phases_train)
    return


@app.cell(disabled=True)
def _():
    """
    likelihood = gpx.likelihoods.Gaussian(num_datapoints=D_amp.n)
    kernel_P = gpx.kernels.RBF()
    kernel_X = gpx.kernels.RBF()
    meanf = gpx.mean_functions.Zero()
    prior_P = gpx.gps.Prior(mean_function=meanf, kernel=kernel_P)
    prior_X = gpx.gps.Prior(mean_function=meanf, kernel=kernel_X)
    prior = gpx.separable_gps.SeparablePrior(prior_P, prior_X)
    posterior = prior * likelihood

    optimizer = ox.chain(ox.clip(1.0), ox.adamw(learning_rate=1e-1))
    posterior_amp, history = gpx.fit(
        model=posterior,
        objective=lambda p, d: -gpx.objectives.separable_conjugate_mll(p, d),
        train_data=D_amp,
        optim=optimizer,
        num_iters=1000,
    )

    posterior_amp = posterior_amp.condition_on_data(D_amp)

    posterior_phase, history = gpx.fit(
        model=posterior,
        objective=lambda p, d: -gpx.objectives.separable_conjugate_mll(p, d),
        train_data=D_phase,
        optim=optimizer,
        num_iters=1000,
    )

    posterior_phase = posterior_phase.condition_on_data(D_phase)
    """
    return


@app.cell
def _():
    return


@app.cell
def _(
    mean_phase,
    phases_transformed,
    plt,
    posterior_phase,
    q_index,
    qs,
    std_phase,
    t_eval,
    t_transformed,
):
    _latent_dist = posterior_phase.predict(
        qs[q_index][None, None], t_eval[:, None], return_covariance_type="diagonal"
    )
    _predictive_dist = posterior_phase.likelihood(_latent_dist)

    # mean_phase = _predictive_dist.mean
    # std_phase = jnp.sqrt(_predictive_dist.variance)
    plt.fill_between(
        t_transformed[::100],
        mean_phase - 2 * std_phase,
        mean_phase + 2 * std_phase,
        alpha=0.2,
        label="Two sigma",
    )
    plt.plot(t_transformed, phases_transformed[q_index], linestyle="--", color="red")
    plt.plot(t_eval, mean_phase, alpha=0.5, color="cyan")
    plt.gca()
    return


@app.cell
def _(hs, mode_rec, plot_with_focus, plt, q_index, t, t_rec):
    _fig, (_ax1, _ax2) = plt.subplots(2)
    plot_with_focus(_ax1, t, hs[q_index].real, label="Ground Truth", linewidth=1.0)
    plot_with_focus(
        _ax1, t_rec, mode_rec.T.real, label="Prediction", linestyle="--", linewidth=1.0
    )
    _ax1.legend()
    plot_with_focus(_ax2, t, hs[q_index].imag, label="Ground Truth", linewidth=1.0)
    plot_with_focus(
        _ax2, t_rec, mode_rec.T.imag, label="Prediction", linestyle="--", linewidth=1.0
    )
    _ax1.legend()
    return


@app.cell
def _():
    import marimo as mo

    return (mo,)


if __name__ == "__main__":
    app.run()
