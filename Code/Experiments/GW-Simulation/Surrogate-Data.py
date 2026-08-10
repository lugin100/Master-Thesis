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

    import lalsimulation as LS
    import lal

    return LS, lal, np, plt


@app.cell
def _(LS, lal, np):
    # define a simplified interface to the EOB model

    def Mq_to_m1m2(M, q):
        """Convert total mass, mass ratio pair to m1, m2"""
        m2 = M / (1.0 + q)
        m1 = M - m2
        return m1, m2

    def EOBNRv2_LAL_modes(
        Mtot=80.0, q=1.0, dt=1.0 / 2048.0, fmin=10.0, Dist=1.0, ell=2, emm=2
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
            f_ref=0.0,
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
def _(EOBNRv2_LAL_modes, np, plt):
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

    amplitudes = np.log(np.abs(training_data))
    phases = np.unwrap(np.angle(training_data), axis=0)
    plt.plot(times, amplitudes)
    plt.gca()
    return amplitudes, phases, qs, times


@app.cell
def _(np, phases, plt, qs, times):
    from cycler import cycler

    color = plt.cm.viridis(np.linspace(0, 1, len(qs)))
    plt.rcParams["axes.prop_cycle"] = cycler("color", color)
    plt.plot(times, phases)
    plt.xlim(3.0, 4.1)
    plt.gca()
    return


@app.cell
def _(amplitudes, plt, times):
    p = 50
    y_amplitude = amplitudes[:, p]
    y_amplitude_train = y_amplitude[::100]
    t_train = times[::100]
    plt.plot(t_train, y_amplitude_train, ".")
    plt.gca()
    return


@app.cell
def _(amplitudes):
    amplitudes.shape
    return


if __name__ == "__main__":
    app.run()
