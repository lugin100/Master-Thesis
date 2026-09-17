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

    jax.config.update("jax_enable_x64", True)
    return gpx, gwsurrogate, jnp, np, ox, plt


@app.cell
def _(gwsurrogate):
    # gwsurrogate.catalog.pull('NRSur7dq4') # Only required once
    sur = gwsurrogate.LoadSurrogate("NRSur7dq4")
    return (sur,)


@app.cell
def _():
    chiA = [-0.1, 0.0, 0.0]  # Dimensionless spin of heavier BH
    chiB = [-0.0, 0.0, -0.0]  # Dimensionless spin of lighter BH
    dt = 0.1  # timestep size, Units of total mass M
    f_low = 0  # initial frequency, f_low=0 returns the full surrogate

    # h is dictionary of spin-weighted spherical harmonic modes
    # t is the corresponding time array in units of M
    # dyn stands for dynamics, do dyn.keys() to see contents
    # t, h, dyn = sur(q, chiA, chiB, dt=dt, f_low=f_low)
    return chiA, chiB, dt, f_low


@app.cell
def _(chiA, chiB, dt, f_low, np, sur):
    n_train = 10
    qs = np.linspace(1, 4.0, n_train)  # Sample mass ratios

    hs = []
    mode = (2, 2)
    for q in qs:
        t, h, _ = sur(q, chiA, chiB, dt=dt, f_low=f_low)
        hs.append(h[mode])

    t = t
    hs = np.array(hs)
    print(t.shape)
    print(hs.shape)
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
def _(hs, input_transformation, plt, t):
    t_transformed, amp_transformed, phases_transformed = input_transformation(t, hs)

    _fig, (_ax1, _ax2) = plt.subplots(1, 2)
    _ax1.plot(t_transformed, amp_transformed.T)
    _ax1.set_title("Amplitudes")
    _ax2.plot(t_transformed, phases_transformed.T)
    _ax2.set_title("Phases")
    _fig.gca()
    return amp_transformed, phases_transformed, t_transformed


@app.cell
def _(amp_transformed, gpx, phases_transformed, qs, t_transformed):
    D_amp = gpx.SeparableDataset(A=qs, B=t_transformed, y=amp_transformed.flatten())
    D_phase = gpx.SeparableDataset(
        A=qs, B=t_transformed, y=phases_transformed.flatten()
    )
    return D_amp, D_phase


@app.cell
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
def _(hs, mean_amp, mean_phase, np, plot_with_focus, plt, q_index, t, t_eval):
    def back_transform(t_eval, t_original, amplitudes, phases):
        assert len(t_eval) == amplitudes.shape[-1]
        u = -np.log10(np.clip(1 - 0.9 * t_eval, 1e-12, None))
        t_min, t_max = t_original[0], t_original[-1]
        t_phys = u * (t_max - t_min) + t_min

        t_out = np.linspace(t_min, t_max, len(t_eval), endpoint=True)
        # Find indices in t_phys that map to t_out
        idx = np.searchsorted(t_out, t_phys)
        idx = np.clip(idx, 0, len(t_out) - 1)

        mode_out = amplitudes[idx] * np.exp(1j * phases[idx])

        return t_out, mode_out

    t_rec, mode_rec = back_transform(t_eval, t, mean_amp, mean_phase)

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
