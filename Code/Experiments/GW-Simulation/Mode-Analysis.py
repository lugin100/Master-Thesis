import marimo

__generated_with = "0.23.16"
app = marimo.App(width="full")


@app.cell
def _():
    import numpy as np
    from matplotlib import pyplot as plt
    from gwpy.frequencyseries import FrequencySeries
    from gwpy.timeseries import TimeSeries
    from lalsimulation.gwsignal.core.gw import GravitationalWaveModes
    from astropy import units as u
    from helper import ifft

    return (
        FrequencySeries,
        GravitationalWaveModes,
        TimeSeries,
        ifft,
        np,
        plt,
        u,
    )


@app.cell
def _(np):
    # Loading the dataset
    ds = np.load("Datasets/Mode-Test.npz", allow_pickle=True)
    freqs = ds["frequencies"]
    print(ds)
    p = 0
    return ds, freqs, p


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ##Visualizing the modes
    """)
    return


@app.cell
def _(ds, freqs, np, p, plt):
    def plot_amplitue_and_phase(freqs, data, axes=None, label=None):
        if axes is None:
            fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        ax1, ax2 = axes
        ax1.set_title("Log Amplitude")
        ax2.set_title("Phase")
        ax1.plot(freqs, np.log10(np.abs(data)), label=label)
        ax2.plot(freqs, np.unwrap(np.angle(data)), label=label)
        ax1.legend()
        ax2.legend()

    _fig, _axes = plt.subplots(1, 2, figsize=(10, 5))
    _fig.suptitle("l=2, varying m")
    plot_amplitue_and_phase(freqs, ds["h_2minus2"][p], axes=_axes, label="[2,-2]")
    plot_amplitue_and_phase(freqs, ds["h_2minus1"][p], axes=_axes, label="[2,-1]")
    plot_amplitue_and_phase(freqs, ds["h_20"][p], axes=_axes, label="[2,0]")
    plot_amplitue_and_phase(freqs, ds["h_21"][p], axes=_axes, label="[2,1]")
    plot_amplitue_and_phase(freqs, ds["h_22"][p], axes=_axes, label="[2,2]")
    _fig.gca()
    return (plot_amplitue_and_phase,)


@app.cell
def _(ds, freqs, ifft, p, plot_amplitue_and_phase, plt):
    _fig, _axes = plt.subplots(1, 2, figsize=(10, 5))
    plot_amplitue_and_phase(
        freqs, ifft(ds["h_2minus2"][p, 409:]), axes=_axes, label="[2,-2]"
    )
    # plot_amplitue_and_phase(freqs, ds["h_22"][p], axes=_axes, label="[2,2]")
    _fig.gca()
    return


@app.cell
def _(ds, freqs, p, plot_amplitue_and_phase, plt):
    _fig, _axes = plt.subplots(1, 2, figsize=(10, 5))
    _fig.suptitle("l=3, varying m")
    plot_amplitue_and_phase(freqs, ds["h_3minus3"][p], axes=_axes, label="[3,-3]")
    plot_amplitue_and_phase(freqs, ds["h_3minus2"][p], axes=_axes, label="[3,-2]")
    plot_amplitue_and_phase(freqs, ds["h_3minus1"][p], axes=_axes, label="[3,-1]")
    plot_amplitue_and_phase(freqs, ds["h_30"][p], axes=_axes, label="[3,0]")
    plot_amplitue_and_phase(freqs, ds["h_31"][p], axes=_axes, label="[3,1]")
    plot_amplitue_and_phase(freqs, ds["h_32"][p], axes=_axes, label="[3,2]")
    plot_amplitue_and_phase(freqs, ds["h_33"][p], axes=_axes, label="[3,3]")
    _fig.gca()
    return


@app.cell
def _(ds, freqs, plot_amplitue_and_phase, plt):
    _fig, _axes = plt.subplots(1, 2, figsize=(10, 5))

    for ps in range(10):
        plot_amplitue_and_phase(freqs, ds["h_2minus2"][ps], axes=_axes, label=f"p={ps}")
    _fig.suptitle("Mode [2,-2], 10 samples")
    _fig.gca()
    return


@app.cell
def _(FrequencySeries, GravitationalWaveModes, ds, np, p, plt, u):
    # Reconstruct frequency series from modes

    mode_dict = {
        tuple([2, -2]): FrequencySeries(ds["h_2minus2"][p, 4096:], f0=0, df=0.25),
        tuple([2, -1]): FrequencySeries(ds["h_2minus1"][p, 4096:], f0=0, df=0.25),
        tuple([2, 0]): FrequencySeries(ds["h_20"][p, 4096:], f0=0, df=0.25),
        tuple([2, 1]): FrequencySeries(ds["h_21"][p, 4096:], f0=0, df=0.25),
        tuple([2, 2]): FrequencySeries(ds["h_22"][p, 4096:], f0=0, df=0.25),
        tuple([3, -3]): FrequencySeries(ds["h_3minus3"][p, 4096:], f0=0, df=0.25),
        tuple([3, -2]): FrequencySeries(ds["h_3minus2"][p, 4096:], f0=0, df=0.25),
        tuple([3, -1]): FrequencySeries(ds["h_3minus1"][p, 4096:], f0=0, df=0.25),
        tuple([3, 0]): FrequencySeries(ds["h_30"][p, 4096:], f0=0, df=0.25),
        tuple([3, 1]): FrequencySeries(ds["h_31"][p, 4096:], f0=0, df=0.25),
        tuple([3, 2]): FrequencySeries(ds["h_32"][p, 4096:], f0=0, df=0.25),
        tuple([3, 3]): FrequencySeries(ds["h_33"][p, 4096:], f0=0, df=0.25),
        tuple([4, -4]): FrequencySeries(ds["h_4minus4"][p, 4096:], f0=0, df=0.25),
        tuple([4, -3]): FrequencySeries(ds["h_4minus3"][p, 4096:], f0=0, df=0.25),
        tuple([4, -2]): FrequencySeries(ds["h_4minus2"][p, 4096:], f0=0, df=0.25),
        tuple([4, -1]): FrequencySeries(ds["h_4minus1"][p, 4096:], f0=0, df=0.25),
        tuple([4, 0]): FrequencySeries(ds["h_40"][p, 4096:], f0=0, df=0.25),
        tuple([4, 1]): FrequencySeries(ds["h_41"][p, 4096:], f0=0, df=0.25),
        tuple([4, 2]): FrequencySeries(ds["h_42"][p, 4096:], f0=0, df=0.25),
        tuple([4, 3]): FrequencySeries(ds["h_43"][p, 4096:], f0=0, df=0.25),
        tuple([4, 4]): FrequencySeries(ds["h_44"][p, 4096:], f0=0, df=0.25),
    }

    gwm = GravitationalWaveModes(mode_dict)
    theta_jn = ds["theta"][0, 7] * u.rad
    phi_jl = ds["theta"][0, 6] * u.rad
    print(theta_jn, phi_jl)
    polarizations = gwm(theta_jn, np.pi / 2 * u.rad - 1.3 * u.rad)
    true_h_plus = ds["h_plus"][p]
    true_h_cross = ds["h_cross"][p]
    print(np.mean(np.abs(polarizations.hp - true_h_plus)))
    print(np.mean(np.abs(polarizations.hc - true_h_cross)))
    plt.plot(polarizations.hp)
    plt.plot(true_h_plus)
    plt.gca()
    return polarizations, true_h_cross, true_h_plus


@app.cell
def _(TimeSeries, ifft, plt, true_h_cross, true_h_plus):
    # Reconstruct time-domain wave
    true_t_plus = ifft(true_h_plus)
    true_t_plus = TimeSeries(true_t_plus, t0=0, sample_rate=4)
    true_t_cross = ifft(true_h_cross)
    true_t_cross = TimeSeries(true_t_cross, t0=0, sample_rate=4)
    print(true_t_cross.times)
    plt.plot(true_t_plus, label="plus")
    plt.plot(true_t_cross, label="cross")
    plt.legend()
    plt.gca()
    return (true_t_plus,)


@app.cell
def _(TimeSeries, ifft, plt, polarizations, true_t_plus):
    rec_t_plus = ifft(polarizations.hp.value)
    rec_t_plus = TimeSeries(rec_t_plus, t0=0, sample_rate=4)

    plt.plot(true_t_plus, label="true")
    plt.plot(rec_t_plus, label="rec")
    plt.legend()
    plt.gca()
    return


if __name__ == "__main__":
    app.run()
