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

    jax.config.update("jax_enable_x64", True)
    return gpx, gwsurrogate, jnp, np, plt


@app.cell
def _(gwsurrogate):
    # gwsurrogate.catalog.pull('SEOBNRv4PHMSur') # Only required once
    sur = gwsurrogate.LoadSurrogate("SEOBNRv4PHMSur")
    return (sur,)


@app.cell
def _(sur):
    q = 2  # mass ratio, mA/mB >= 1.
    chiA = [-0.2, 0.4, 0.1]  # Dimensionless spin of heavier BH
    chiB = [-0.5, 0.2, -0.4]  # Dimensionless of lighter BH
    dt = 0.1  # timestep size, Units of total mass M
    f_low = 0  # initial frequency, f_low=0 returns the full surrogate

    # h is dictionary of spin-weighted spherical harmonic modes
    # t is the corresponding time array in units of M
    # dyn stands for dynamics, do dyn.keys() to see contents
    t, h, dyn = sur(q, chiA, chiB, dt=dt, f_low=f_low)
    return h, t


@app.cell
def _():
    return


@app.cell
def _(h, np, plt, t):
    mode = h[(2, 2)]

    mode_amplitude = np.abs(mode)
    # mode_phase = np.unwrap(np.angle(mode))
    plt.plot(t, mode_amplitude)
    return (mode_amplitude,)


@app.cell
def _(mode_amplitude, np, t):
    t_transformed = t - np.mean(t)
    t_transformed = t_transformed / np.max(t_transformed)
    mode_amp_transformed = mode_amplitude
    return mode_amp_transformed, t_transformed


@app.cell
def _(gpx, mode_amp_transformed, t_transformed):
    D = gpx.Dataset(t_transformed[::100, None], mode_amp_transformed[::100, None])
    return (D,)


@app.cell
def _(D, gpx, jnp, mode_amp_transformed, plt, t_transformed):
    likelihood = gpx.likelihoods.Gaussian(num_datapoints=D.n)
    kernel = gpx.kernels.RBF()  # 1-dimensional input
    meanf = gpx.mean_functions.Zero()
    prior = gpx.gps.Prior(mean_function=meanf, kernel=kernel)

    posterior = prior * likelihood

    opt_posterior, history = gpx.fit_scipy(
        model=posterior,
        objective=lambda p, d: -gpx.objectives.conjugate_mll(p, d),
        train_data=D,
    )

    latent_dist = opt_posterior.predict(
        t_transformed[::50, None], train_data=D, return_covariance_type="diagonal"
    )
    predictive_dist = opt_posterior.likelihood(latent_dist)

    predictive_mean = predictive_dist.mean
    predictive_std = jnp.sqrt(predictive_dist.variance)
    # ax.plot(D.X.squeeze(), D.y.squeeze(), "x", label="Observations", color=cols[0], alpha=0.5)
    plt.fill_between(
        t_transformed[::50],
        predictive_mean - 2 * predictive_std,
        predictive_mean + 2 * predictive_std,
        alpha=0.2,
        label="Two sigma",
    )
    plt.plot(t_transformed, mode_amp_transformed, linestyle="--", color="red")
    plt.plot(t_transformed[::50], predictive_mean, alpha=0.5, color="cyan")
    plt.gca()
    return


if __name__ == "__main__":
    app.run()
