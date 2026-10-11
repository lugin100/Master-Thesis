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

    return date, ms, np, plt, solve_ivp, timedelta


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
        return np.array(_data_values)

    return (get_weather_data,)


@app.cell
def _(get_weather_data):
    weather_dataset = get_weather_data(10)
    weather_dataset.shape
    return (weather_dataset,)


@app.cell
def _(np):
    def interpolate_hourly_data(t, data_matrix):
        """
        Interpolate weather data for a given time t from the full time series.
        Args:
            t: (float or np.array) Time (in minutes) from the start.
            data_matrix: (np.array of shape (num_days*24, 2)) Weather values (hourly).
        Returns:
            (np.array) Interpolated value for each weather variable.
        """
        minutes = np.arange(len(data_matrix)) * 3600
        return np.stack(
            [
                np.interp(t, minutes, data_matrix[:, i])
                for i in range(data_matrix.shape[1])
            ],
            axis=-1,
        )

    return (interpolate_hourly_data,)


@app.cell
def _(interpolate_hourly_data, np, num_days, solve_ivp, weather_dataset):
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

    def rhs(t, T, ampacity, weather_dataset):
        """
        RHS for solve_ivp.
        Args:
            t: scalar time
            T: np.array of shape (num_days,) - Current temperatures for all days
            I: scalar or np.array of shape (num_days,) - Currents
            weather_dataset: np.array of shape (num_days, 25, 2)
        Returns:
            np.array of shape (num_days,) - dT/dt for all days
        """
        temp_data = weather_dataset[:, :, 0]
        wind_data = weather_dataset[:, :, 1]

        T_ambient = interpolate_hourly_data(t, temp_data)
        v_wind = interpolate_hourly_data(t, wind_data)

        res_T = resistance(T)

        q_rad = q_radiation(T, T_ambient)

        q_conv = q_convection(T, T_ambient, v_wind)

        return 1 / mC_p * (res_T * ampacity**2 - q_rad - q_conv)

    # Setup variables
    I_dummy = 1000.0
    T0_dummy = 60.0

    t_eval = np.linspace(0, 86400, 1440)

    y0 = np.full(num_days, T0_dummy)

    sol = solve_ivp(
        rhs,
        (0, 86400),
        y0,
        t_eval=t_eval,
        args=(I_dummy, weather_dataset),
    )

    T_results = sol.y
    return (T_results,)


@app.cell
def _(T_results, np, plt, weather_dataset):
    day = 0

    ax1 = plt.gca()
    (line1,) = ax1.plot(
        np.linspace(0, 1440, 1440), T_results[day, :], color="Red", label="T"
    )
    (line2,) = ax1.plot(
        np.linspace(0, 1440, 25),
        weather_dataset[day, :, 0],
        color="Orange",
        label="T_amb",
    )
    ax1.set_xlabel("Time (min)")
    ax1.set_ylabel("Temperature (°C)")

    ax2 = ax1.twinx()
    (line3,) = ax2.plot(
        np.linspace(0, 1440, 25),
        weather_dataset[day, :, 1],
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


if __name__ == "__main__":
    app.run()
