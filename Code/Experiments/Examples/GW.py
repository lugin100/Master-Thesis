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
    import optax as ox
    from pathlib import Path

    from utils.Training import load_dataset

    jax.config.update("jax_enable_x64", True)
    prefix = Path("Experiments/Examples/Data/GW")  # for file storage
    return gpx, gwsurrogate, jax, jnp, load_dataset, np, ox, plt, prefix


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
    f_low = 0.0  # Groud truth model minimum modelled frequency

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

    mode = (2, 2)
    return generate_GW_modes, generate_GW_parameters, mode


@app.cell
def _(np):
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
        t_new = (1 - np.logspace(0, -1, 100, endpoint=True)) / 0.9
        idx = np.searchsorted(t_normalized, t_new)
        amplitudes_new = amplitudes[:, idx]
        phases_new = phases[:, idx]

        return np.linspace(0, 1, 100), amplitudes_new, phases_new

    return (input_transformation,)


@app.cell
def _(
    generate_GW_modes,
    generate_GW_parameters,
    input_transformation,
    jax,
    jnp,
    load_dataset,
    mode,
):
    def generate_or_load_dataset(path, seed, n_P):
        amps_path = path / f"{n_P}-Amps.npz"
        phases_path = path / f"{n_P}-Phases.npz"
        if not amps_path.exists():
            print(f"Generating dataset with seed {seed} and {n_P} samples.")
            key = jax.random.key(seed)
            P, (qs, chiAs, chiBs) = generate_GW_parameters(key, n_P)
            t, hs = generate_GW_modes(mode, qs, chiAs, chiBs)
            t_new, amps, phases = input_transformation(t, hs)
            jnp.savez(amps_path, P=P, X=t_new, y=amps.ravel())
            jnp.savez(phases_path, P=P, X=t_new, y=phases.ravel())

        P, T, amps = load_dataset(amps_path)
        _, _, phases = load_dataset(phases_path)
        print(
            f"Loaded dataset with {P.shape[0]} parameter values and {len(T)} timepoints."
        )
        return P, T, amps, phases

    return (generate_or_load_dataset,)


@app.cell
def _(generate_or_load_dataset, prefix):
    train_data_path = prefix / "Train-Data"
    n_train = 512
    train_seed = 8928124
    P_train, T_train, amps_train, phases_train = generate_or_load_dataset(
        train_data_path, train_seed, n_train
    )
    return T_train, amps_train, phases_train


@app.cell
def _(generate_or_load_dataset, prefix):
    val_data_path = prefix / "Validation-Data"
    n_val = 100
    val_seed = 87387365
    P_val, T_val, amps_val, phases_val = generate_or_load_dataset(
        val_data_path, val_seed, n_val
    )
    return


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
    n_test = 500
    test_seed = 8658392
    test_data_path = prefix / f"Test-Data/{n_test}.npz"
    if not test_data_path.exists():
        print(f"Generating testset with seed {test_seed} and {n_test} samples.")
        key = jax.random.key(test_seed)
        P, (qs, chiAs, chiBs) = generate_GW_parameters(key, n_test)
        t, hs = generate_GW_modes(mode, qs, chiAs, chiBs)
        jnp.savez(test_data_path, P=P, X=t, y=hs.ravel())

    P_test, T_test, mode_test = load_dataset(test_data_path)
    return hs, qs, t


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
def _(T_train, amps_train, phases_train, plt):
    _fig, (_ax1, _ax2) = plt.subplots(1, 2)
    _ax1.plot(T_train, amps_train.reshape(20, 100).T)
    _ax1.set_title("Amplitudes")
    _ax2.plot(T_train, phases_train.reshape(20, 100).T)
    _ax2.set_title("Phases")
    _fig.gca()
    return


@app.cell
def _():
    # D_amp_train = gpx.SeparableDataset(A=P_train, B=T_train, y=amps_train)
    # D_phase_train = gpx.SeparableDataset(A=P_train, B=T_train, y=phases_train)
    return


@app.cell(disabled=True)
def _(D_amp, D_phase, gpx, ox):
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
    return posterior_amp, posterior_phase


@app.cell
def _(amp_transformed, jnp, np, plt, posterior_amp, qs, t_transformed):
    q_index = 2
    t_eval = np.linspace(0, 1, 1000)
    latent_dist = posterior_amp.predict(
        qs[q_index][None, None], t_eval[:, None], return_covariance_type="diagonal"
    )
    _predictive_dist = posterior_amp.likelihood(latent_dist)

    mean_amp = _predictive_dist.mean
    std_amp = jnp.sqrt(_predictive_dist.variance)
    plt.fill_between(
        t_transformed[::100],
        mean_amp - 2 * std_amp,
        mean_amp + 2 * std_amp,
        alpha=0.2,
        label="Two sigma",
    )
    plt.plot(t_transformed, amp_transformed[q_index], linestyle="--", color="red")
    plt.plot(t_eval, mean_amp, alpha=0.5, color="cyan")
    plt.gca()
    return mean_amp, q_index, t_eval


@app.cell
def _(
    jnp,
    phases_transformed,
    plt,
    posterior_phase,
    q_index,
    qs,
    t_eval,
    t_transformed,
):
    _latent_dist = posterior_phase.predict(
        qs[q_index][None, None], t_eval[:, None], return_covariance_type="diagonal"
    )
    _predictive_dist = posterior_phase.likelihood(_latent_dist)

    mean_phase = _predictive_dist.mean
    std_phase = jnp.sqrt(_predictive_dist.variance)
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
    return (mean_phase,)


@app.cell
def _(hs, mean_amp, mean_phase, np, plot_with_focus, plt, q_index, t):
    def back_transform(amplitudes, phases, t_max, t_min):
        N_eval = amplitudes.shape[-1]
        t_rec_norm = (1 - np.logspace(0, -1, N_eval, endpoint=True)) / 0.9
        t_rec = t_rec_norm * (t_max - t_min) + t_min
        modes = amplitudes * np.exp(1j * phases)
        return t_rec, modes

    t_rec, mode_rec = back_transform(mean_amp, mean_phase, 100, -4300)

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


if __name__ == "__main__":
    app.run()
