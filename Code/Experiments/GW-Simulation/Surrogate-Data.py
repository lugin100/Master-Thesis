import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    return


@app.cell
def _():
    import numpy as np
    from matplotlib import pyplot as plt
    from cycler import cycler

    import lalsimulation as LS
    import lal

    import rompy as rp

    import jax
    from jax import numpy as jnp
    import gpjax as gpx

    jax.config.update("jax_enable_x64", True)
    return LS, cycler, gpx, jax, jnp, lal, np, plt, rp


@app.cell
def _(LS, lal, np):
    # define a simplified interface to the EOB model

    def Mq_to_m1m2(M, q):
        """Convert total mass, mass ratio pair to m1, m2"""
        m2 = M / (1.0 + q)
        m1 = M - m2
        return m1, m2

    def EOBNRv2_LAL_modes(
        Mtot=50.0, q=1.0, dt=1.0 / 2048.0, fmin=10.0, Dist=1.0, ell=2, emm=2
    ):
        """Simplified inferface to EOBNRv2 mode.

        INPUT
        =====
        Dist -- distance in megaparsecs.
        Mtot -- total mass in solar masses"""

        Dist = Dist * 1e6 * lal.PC_SI
        Mtot = Mtot * lal.MSUN_SI

        M1, M2 = Mq_to_m1m2(Mtot, q)

        h = LS.SimInspiralChooseTDMode(
            deltaT=dt,
            m1=M1,
            m2=M2,
            f_min=fmin,
            f_ref=20.0,
            r=Dist,
            lambda1=0.0,
            lambda2=0.0,
            waveFlags=None,
            nonGRparams=None,
            amplitudeO=0,
            phaseO=7,
            l=ell,
            m=emm,
            approximant=LS.EOBNRv2,
        )

        times = np.arange(np.size(h.data.data)) * h.deltaT

        return times, h.data.data

    return (EOBNRv2_LAL_modes,)


@app.cell
def _(EOBNRv2_LAL_modes):
    t, h = EOBNRv2_LAL_modes(80.0, 1.0, 1.0 / 2048.0, 10.0, 1.0, 2, 2)
    return h, t


@app.cell
def _(h, np, plt, t):
    plt.plot(t, np.real(h), "r", label="real")
    plt.plot(t, np.imag(h), "k--", label="imag")
    plt.legend()
    return


@app.cell
def _(EOBNRv2_LAL_modes, np):
    dt = 1.0 / 2048.0
    train_samples = 100

    def training_set_generator(N, verbose=False):
        """Generate N training samples from q in [1,2]"""
        qs = np.linspace(1.0, 2.0, N)
        training_data = []
        for q in qs:
            t, h = EOBNRv2_LAL_modes(
                Mtot=80.0, q=q, dt=dt, fmin=10.0, Dist=1.0, ell=2, emm=2
            )
            training_data.append(h)
            if verbose:
                print("length of h is %i" % len(h))
        return qs, training_data

    qs, training_data = training_set_generator(train_samples, verbose=False)

    def common_time_grid(training_data):
        """
        INPUT
        =====
        training_data: set of training waveforms

        OUTPUT
        ======
        training data as a numpy array, padding with zeros as
        necessary such that all waveforms are of the same length"""

        longest_waveform = 0
        for h in training_data:
            length = len(h)
            if length > longest_waveform:
                longest_waveform = length

        print("longest waveform size = %i" % longest_waveform)

        padded_training_data = []
        for h in training_data:
            nZeros = longest_waveform - len(h)
            h_pad = np.append(h, np.zeros(nZeros))
            padded_training_data.append(h_pad)

        times = np.arange(longest_waveform) * dt

        padded_training_data = np.vstack(padded_training_data).transpose()

        return times, padded_training_data

    times, training_data = common_time_grid(training_data)

    def get_peak(t, h):
        """Get argument and values of t and h at maximum value of |h| on a discrete grid."""
        arg = np.argmax(np.abs(h))
        return [arg, t[arg], h[arg]]

    def get_peaks(t, training_set):
        """Find the index of each waveform's peak in the entire training set."""
        time_peak_arg = []
        for i in range(train_samples):
            [arg, t_peak, h_peak] = get_peak(
                times, training_set[:, i]
            )  # i^th training sample
            time_peak_arg.append(arg)
            print("Waveform %i with t_peak = %f" % (i, t_peak))
        print(time_peak_arg)
        return time_peak_arg

    def align_peaks(times, training_set):
        """Peak align a set of waveforms. The shortest waveform is used as the reference
        one."""

        time_peak_arg = get_peaks(times, training_set)

        min_arg = min(time_peak_arg)
        aligned_training_set = []
        for i in range(train_samples):
            offset = time_peak_arg[i] - min_arg
            print("offset value of %i" % offset)
            h_aligned = training_set[offset:, i]
            aligned_training_set.append(h_aligned)

        t, training_data_aligned = common_time_grid(aligned_training_set)
        return training_data_aligned

    training_data = align_peaks(times, training_data)
    return qs, times, training_data


@app.cell
def _(cycler, np, plt, qs, times, training_data):
    q_colors = plt.cm.viridis(np.linspace(0, 1, len(qs)))
    plt.rcParams["axes.prop_cycle"] = cycler("color", q_colors)

    plt.plot("Real data over time")
    plt.plot(times, training_data)
    # plt.xlim(3.0, 4.0)
    plt.gca()
    return


@app.cell
def _(np, plt, times, training_data):
    amplitudes = np.abs(training_data)

    plt.title("Amplitude over time")
    plt.plot(times, amplitudes)
    plt.gca()
    return (amplitudes,)


@app.cell
def _(amplitudes, np, plt, qs, times):
    # Time integral over amplitudes
    print(amplitudes.shape)
    int = np.trapezoid(amplitudes, times, axis=0)
    plt.plot(qs, int)
    plt.gca()
    return


@app.cell
def _(np, plt, times, training_data):
    phases = np.unwrap(np.angle(training_data), axis=0)

    plt.title("Phase over time")
    plt.plot(times, phases)
    plt.gca()
    return (phases,)


@app.cell
def _(cycler, np, plt, qs, times, training_data):
    t_colors = plt.cm.viridis(np.linspace(0, 1, len(times[::100])))
    plt.rcParams["axes.prop_cycle"] = cycler("color", t_colors)

    plt.title("Real data over parameters")
    plt.plot(qs, training_data.real[::100].T)
    # plt.xlim(3.0, 4.0)
    plt.gca()
    return


@app.cell
def _(amplitudes, plt, qs):
    plt.title("Amplitude over parameters")
    plt.plot(qs, amplitudes[::100].T)
    plt.gca()
    return


@app.cell
def _(phases, plt, qs):
    plt.title("Phase over parameters")
    plt.plot(qs, phases[::100].T)
    plt.gca()
    return


@app.cell
def _(np, rp, times, training_data):
    u, s, vh = np.linalg.svd(training_data, full_matrices=False)
    basis_size = 15  # More vectors -> more accuracy but also more computational cost
    basis_set = u[:, 0:basis_size]
    eim = rp.EmpiricalInterpolant(
        basis_set.transpose(), verbose=True
    )  # Note the transpose
    eim_indices = eim.indices
    B = eim.B
    T_eim = times[eim_indices]
    print(eim_indices)
    print(T_eim)
    print(B.shape)
    return T_eim, eim_indices


@app.cell
def _(T_eim, eim_indices, gpx, np, plt, qs, training_data):
    y_train = training_data[eim_indices, :]
    y_train_amplitude = np.abs(y_train)
    t_train = T_eim

    D = gpx.SeparableDataset(A=t_train, B=qs, y=y_train_amplitude.reshape(-1, 1))
    _fig = plt.figure()
    _ax = _fig.add_subplot(projection="3d")
    _points = np.meshgrid(qs, t_train)
    _ax.scatter(_points[0], _points[1], y_train_amplitude)
    _ax.set_xlabel("q")
    _ax.set_ylabel("t")
    _ax.set_zlabel("y")
    _fig.gca()
    return D, t_train, y_train_amplitude


@app.cell
def _(amplitudes, np, plt, qs):
    # Peak height versus parameter
    heights = np.max(amplitudes, axis=0)
    plt.plot(qs, heights)
    return


@app.cell
def _(amplitudes, np, qs, times):
    # Bortfeld Bragg-Peak fit

    from pybragg import fitBP, bortfeld
    from scipy.optimize import curve_fit

    # print(times)
    # print(amplitudes[:,p].shape)
    def fit_bortfeld(t, values):
        initial_fit_params = fitBP(t, values)["bortfeld_fit_p"]
        scipy_fit_params = curve_fit(bortfeld, t, values, p0=initial_fit_params)[0]
        curve = bortfeld(t, *scipy_fit_params)
        return scipy_fit_params, curve

    params = np.zeros((100, 5))
    curves = np.zeros_like(amplitudes)
    for i in range(len(qs)):
        param_set, curve = fit_bortfeld(times, amplitudes[:, i])
        params[i] = param_set
        curves[:, i] = curve

    # normalized_amplitudes = amplitudes / curve[:,None]
    # plt.plot(times, normalized_amplitudes)
    # plt.xlim(3.5, 3.7)
    # plt.gca()
    return curves, params


@app.cell
def _(amplitudes, curves, p, plt, times):
    plt.plot(times, amplitudes[:, p])
    plt.plot(times, curves[:, p], c="blue")
    plt.gca()
    return


@app.cell
def _(params, plt, qs):
    _fig, (_ax0, _ax1, _ax2, _ax3, _ax4) = plt.subplots(5)
    _ax0.plot(qs, params[:, 0])
    _ax1.plot(qs, params[:, 1])
    _ax2.plot(qs, params[:, 2])
    _ax3.plot(qs, params[:, 3])
    _ax4.plot(qs, params[:, 4])
    _fig.gca()
    return


@app.cell
def _(amplitudes, curves, np, plt, qs, times):
    plt.imshow(
        np.abs(amplitudes - curves),
        aspect="auto",
        extent=[qs[0], qs[-1], times[0], times[-1]],
        origin="lower",
    )
    plt.colorbar()
    plt.xlabel("Mass ratio")
    plt.ylabel("Time")
    plt.gca()
    return


@app.cell
def _(D, T_eim, gpx, jax, jnp, plt, t_train, times, y_train_amplitude):
    p = 30

    def lengthscale_fn(x):
        """Small lengthscale near peak (x=0), large elsewhere."""
        # Sigmoid applied to distance from peak
        a = 0.1  # Minimum lengthscale (at peak)
        b = 2  # Maximum lengthscale (far from peak)
        k = 100.0  # Sharpness of transition
        x0 = 3.62  # Peak location
        dist = jnp.abs(x - x0)
        return a + (b - a) * (1 - jax.nn.sigmoid(k * (dist - 0.1))) ** (-1)

    _D = gpx.Dataset(t_train[:, None], y_train_amplitude[:, p, None])
    _meanf_t = gpx.mean_functions.Constant(3e-19)
    _kernel_t = gpx.kernels.Polynomial(degree=5) + gpx.kernels.Gibbs(
        lengthscale_fn=lengthscale_fn
    )

    _prior = gpx.gps.Prior(mean_function=_meanf_t, kernel=_kernel_t)
    _likelihood = gpx.likelihoods.Gaussian(num_datapoints=D.n)
    _posterior = _prior * _likelihood
    print(-gpx.objectives.conjugate_mll(_posterior, _D))

    _opt_post, _ = gpx.fit_scipy(
        model=_posterior,
        objective=lambda p, d: -gpx.objectives.conjugate_mll(p, d),
        train_data=_D,
    )

    print(-gpx.objectives.conjugate_mll(_opt_post, _D))

    _post_dist = _posterior.predict(
        times[:, None], train_data=_D, return_covariance_type="diagonal"
    )
    _mean = _post_dist.mean.reshape(len(times))

    _fig = plt.figure()
    _ax = _fig.add_subplot()
    print(times.shape)
    print(y_train_amplitude[:, p, None].shape)
    print(_mean.shape)
    _ax.scatter(T_eim, y_train_amplitude[:, p, None])
    _ax.plot(times, _mean, alpha=0.7)
    _ax2 = _ax.twinx()
    _ax2.plot(times, lengthscale_fn(times))
    _ax.set_xlabel("q")
    _ax.set_ylabel("y")
    _fig.gca()
    return (p,)


@app.cell
def _(D, gpx):
    meanf_t = gpx.mean_functions.Zero()
    kernel_t = gpx.kernels.Polynomial() + gpx.kernels.RationalQuadratic(
        lengthscale=0.1, alpha=1000.0
    )
    prior_t = gpx.gps.Prior(mean_function=meanf_t, kernel=kernel_t)

    meanf_p = gpx.mean_functions.Zero()
    kernel_p = gpx.kernels.Polynomial()
    prior_p = gpx.gps.Prior(mean_function=meanf_p, kernel=kernel_p)

    prior = gpx.separable_gps.SeparablePrior(prior_t, prior_p)

    likelihood = gpx.likelihoods.Gaussian(num_datapoints=D.n)
    print(-gpx.objectives.separable_conjugate_mll(prior, likelihood, D))

    opt_prior, history = gpx.fit_scipy(
        model=prior,
        objective=lambda p, d: -gpx.objectives.separable_conjugate_mll(
            p, likelihood, d
        ),
        train_data=D,
    )

    print(-gpx.objectives.separable_conjugate_mll(opt_prior, likelihood, D))
    return likelihood, opt_prior


@app.cell
def _(D, likelihood, opt_prior, qs, times):
    posterior = opt_prior * likelihood
    posterior.condition_on_data(D)
    post_dist = posterior.predict(
        times[:, None], qs[:, None], return_covariance_type="diagonal"
    )

    mean = post_dist.mean.reshape(len(times), len(qs))
    return mean, post_dist


@app.cell
def _(mean, np, plt, qs, t_train, times, y_train_amplitude):
    _fig = plt.figure()
    _ax = _fig.add_subplot(projection="3d")

    _train_points = np.meshgrid(qs, t_train)
    _ax.scatter(_train_points[0], _train_points[1], y_train_amplitude)
    _points = np.meshgrid(qs, times)
    _ax.plot(_points[0], _points[1], mean, alpha=0.7)
    _ax.set_xlabel("q")
    _ax.set_ylabel("t")
    _ax.set_zlabel("y")
    _fig.gca()
    return


@app.cell
def _(jax, plt, post_dist, times, y_amplitude):
    X_test = times[:, None]
    # post_dist = opt_prior.predict(X_test, qs, return_covariance_type="dense")

    prior_mean = post_dist.mean
    prior_std = post_dist.variance
    key = jax.random.key(238719)
    samples = post_dist.sample(key=key, sample_shape=(20,))

    fig, ax = plt.subplots()
    ax.plot(X_test, samples.T, alpha=0.5)
    ax.plot(X_test, prior_mean, label="Prior mean")
    ax.plot(X_test, y_amplitude, label="True value")
    ax.fill_between(
        X_test.flatten(),
        prior_mean - prior_std,
        prior_mean + prior_std,
        alpha=0.3,
        # color=cols[1],
        label="Prior variance",
    )
    ax.legend(loc="best")
    fig.gca()
    return


if __name__ == "__main__":
    app.run()
