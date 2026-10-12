import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    from datetime import date, timedelta
    from matplotlib import pyplot as plt
    import meteostat as ms
    import numpy as np
    from scipy.integrate import solve_ivp

    import jax
    from jax import numpy as jnp
    import gpjax as gpx
    from gpjax.kernels import Matern32
    from gpjax.mean_functions import Zero as zero_mean
    from gpjax import separable_gps

    jax.config.update("jax_enable_x64", True)  # Double precision
    return (
        Matern32,
        date,
        gpx,
        jnp,
        ms,
        np,
        plt,
        separable_gps,
        solve_ivp,
        timedelta,
        zero_mean,
    )


@app.cell
def _(date, ms, np, timedelta):
    def get_weather_data(num_days):
        POINT = ms.Point(48.5444, 9.0508, 500)
        _start = date(2000, 1, 1)
        _end = _start + timedelta(
            days=num_days - 1
        )  # start + num_days -1 because end is included

        _stations = ms.stations.nearby(POINT, limit=10)
        _ts = ms.hourly(_stations, _start, _end)
        _df = ms.interpolate(_ts, POINT).fetch()

        _data_values = _df[["temp", "wspd"]]
        return np.array(_data_values).astype(float)

    return (get_weather_data,)


@app.cell
def _(get_weather_data):
    num_days = 10
    weather_dataset = get_weather_data(num_days)
    weather_dataset.shape
    return num_days, weather_dataset


@app.cell
def _(np, weather_dataset):
    def weather_at_time(t):
        """
        Interpolate weather data for a given time t from the full time series.
        Args:
            t: (float or np.array) Time (in minutes) from the start.
        Returns:
            Interpolated value for temperature and wind speed.
        """
        minutes = np.arange(len(weather_dataset)) * 60
        temp = np.interp(t, minutes, weather_dataset[:, 0])
        wspd = np.interp(t, minutes, weather_dataset[:, 1])
        return temp, wspd

    t_window = np.linspace(0, 8 * 60, 8 * 60)  # Every minute for 8 hours

    I_max = 1000.0

    I_envelope = np.concatenate(
        (
            np.linspace(0, I_max, int(len(t_window) / 2)),
            np.linspace(I_max, 0, int(len(t_window) / 2)),
        )
    )

    def ampacity_at_time(t):
        return I_envelope[int(t % (8 * 60))]

    return I_envelope, ampacity_at_time, t_window, weather_at_time


@app.cell
def _(I_envelope, plt, t_window):
    plt.plot(t_window, I_envelope)
    plt.gca()
    return


@app.cell
def _(ampacity_at_time, np, num_days, solve_ivp, t_window, weather_at_time):
    # Definition of the ODE according to IEEE 738, including parameter values from their example

    T_low = 25.0
    T_high = 75.0
    R_T_low = 7.283e-5
    R_T_high = 8.688e-5

    D_0 = 28.14e-3
    eps = 0.8

    rho_f = 0.95
    mC_p = 1310

    def resistance(T):
        return (R_T_high - R_T_low) / (T_high - T_low) * (T - T_low) + R_T_low

    def q_radiation(T, T_ambient):
        return (
            17.8
            * D_0
            * eps
            * (((T + 273.0) / 100.0) ** 4 - ((T_ambient + 273.0) / 100.0) ** 4)
        )

    def q_convection(T, T_ambient, v_wind):
        T_film = (T - T_ambient) / 2.0
        mu_f = 1.458e-6 * (T_film + 273) ** 1.5 / (T_film + 383.4)
        N_re = D_0 * rho_f * v_wind / mu_f
        k_f = 2.424e-2 + 7.477e-5 * T_film - 4.407e-9 * T_film**2
        q_cn = 3.645 * rho_f**0.5 * D_0**0.75 * (T - T_ambient) ** 1.25
        q_c1 = (1.01 + 1.35 * N_re**0.52) * k_f * (T - T_ambient)

        q_c2 = 0.754 * N_re**0.6 * k_f * (T - T_ambient)
        assert np.all(np.isreal(q_cn)), "q_cn"
        assert np.all(np.isreal(q_c1)), "q_c1"
        assert np.all(np.isreal(q_c2)), "q_c2"
        return np.maximum(
            q_cn.real.astype(float),
            np.maximum(q_c1.real.astype(float), q_c2.real.astype(float)),
        )

    def rhs(t, T):
        """
        RHS for solve_ivp.
        Args:
            t: scalar time
            T: Current cable temperature
        Returns:
            dT/dt
        """
        T_ambient, v_wind = weather_at_time(t)
        ampacity = ampacity_at_time(t)

        res_T = resistance(T)

        q_rad = q_radiation(T, T_ambient)

        q_conv = q_convection(T, T_ambient, v_wind)

        return 1 / mC_p * (res_T * ampacity**2 - q_rad - q_conv)

    ts = np.linspace(0, num_days * 24 * 60, num_days * 24 * 60)

    T_0 = np.atleast_1d(weather_at_time(0)[0])

    sol = solve_ivp(
        rhs,
        (0, num_days * 24 * 60),
        T_0,
        t_eval=ts,
    )

    T_results = sol.y.reshape(-1, len(t_window))
    return (T_results,)


@app.cell
def _(T_results, plt, t_window, weather_at_time):
    window_index = 6
    t_eval = window_index * 8 * 60 + t_window
    ax1 = plt.gca()
    (line1,) = ax1.plot(t_window, T_results[window_index], color="Red", label="T")
    (line2,) = ax1.plot(
        t_window,
        weather_at_time(t_eval)[0],
        color="Orange",
        label="T_amb",
    )
    ax1.set_xlabel("Time (min)")
    ax1.set_ylabel("Temperature (°C)")

    ax2 = ax1.twinx()
    (line3,) = ax2.plot(
        t_window,
        weather_at_time(t_eval)[1],
        label="v_wind",
        color="blue",
    )
    ax2.set_ylabel("Wind Speed (m/s)")

    plt.title("Temperature and Wind Speed Profile")
    lines = [line1, line2, line3]
    labels = [line.get_label() for line in lines]
    ax1.legend(lines, labels, loc="best")

    plt.gca()
    return


@app.cell
def _(T_results):
    T_results.shape
    return


@app.cell
def _(T_results, jnp, t_window, weather_dataset):
    P = jnp.array(weather_dataset.reshape(-1, 8, 2).reshape(-1, 16))  # (n_windows, d_p)
    P = P[:10]
    X = jnp.array(t_window)[::4, None]  # (n_t,1)
    y = T_results[:10, ::4].ravel()
    return P, X, y


@app.cell
def _(P, X, gpx, y):
    D = gpx.SeparableDataset(P, X, y)
    print(D.__repr__())
    return (D,)


@app.cell
def _(D, Matern32, gpx, separable_gps, zero_mean):
    kernel_X = Matern32(active_dims=[0])

    meanf_X = zero_mean()
    prior_X = gpx.gps.Prior(mean_function=meanf_X, kernel=kernel_X)
    kernel_P = Matern32(active_dims=list(range(16)))
    meanf_P = zero_mean()
    prior_P = gpx.gps.Prior(mean_function=meanf_P, kernel=kernel_P)
    prior = separable_gps.SeparablePrior(prior_P, prior_X)
    likelihood = gpx.likelihoods.Gaussian(num_datapoints=D.n, obs_stddev=0.001)

    posterior = prior * likelihood
    return (posterior,)


@app.cell
def _(D, gpx, posterior):
    nll = -gpx.objectives.separable_conjugate_mll(posterior, D)

    print("Marginal NLL before optimization: ", nll)

    opt_posterior, history = gpx.fit_scipy(
        model=posterior,
        objective=lambda p, d: -gpx.objectives.separable_conjugate_mll(p, d),
        train_data=D,
    )
    nll = -gpx.objectives.separable_conjugate_mll(opt_posterior, D)
    print("Marginal NLL after optimization: ", nll)
    return (opt_posterior,)


@app.cell
def _(D, opt_posterior):
    cond_posterior = opt_posterior.condition_on_data(D, jitter=1e-9)
    return (cond_posterior,)


@app.cell
def _():
    return


@app.cell
def _(P, cond_posterior, jnp, t_window):
    latent_dist = cond_posterior.predict(
        P, t_window[:, None], return_covariance_type="diagonal", jitter=1e-9
    )
    predictive_dist = latent_dist

    mean = predictive_dist.mean.reshape((10, 480))
    std = jnp.sqrt(predictive_dist.variance).reshape((10, 480))

    print("Mean has Nan: ", jnp.any(jnp.isnan(mean)))
    print("Min covariance value: ", predictive_dist.variance.min())
    return mean, std


@app.cell
def _(T_results, mean, plt, std, t_window):
    test_index = 0
    _ax1 = plt.gca()
    _ax1.plot(t_window, T_results[test_index], color="Red", label="Ground truth")
    _ax1.plot(t_window, mean[test_index], linestyle="dashed")
    _ax1.fill_between(
        t_window,
        mean[test_index] - std[test_index],
        mean[test_index] + std[test_index],
        label="Posterior Uncertainty",
        alpha=0.4,
    )
    plt.gca()
    return


if __name__ == "__main__":
    app.run()
