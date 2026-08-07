import marimo

__generated_with = "0.23.16"
app = marimo.App(width="full")


@app.cell
def _():
    import numpy as np
    from matplotlib import pyplot as plt
    from gwpy.frequencyseries import FrequencySeries
    from lalsimulation.gwsignal.core.gw import GravitationalWaveModes
    from astropy import units as u

    return FrequencySeries, GravitationalWaveModes, np, plt, u


@app.cell
def _(np, plt):
    ds = np.load("Datasets/Mode-Test.npz")

    freqs = ds["frequencies"]

    p = 0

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
    _fig.suptitle("n=2, Varying l")
    plot_amplitue_and_phase(freqs, ds["f_2minus2"][p], axes=_axes, label="[2,-2]")
    plot_amplitue_and_phase(freqs, ds["f_2minus1"][p], axes=_axes, label="[2,-1]")
    plot_amplitue_and_phase(freqs, ds["f_20"][p], axes=_axes, label="[2,0]")
    plot_amplitue_and_phase(freqs, ds["f_21"][p], axes=_axes, label="[2,1]")
    plot_amplitue_and_phase(freqs, ds["f_22"][p], axes=_axes, label="[2,2]")
    _fig.gca()
    return ds, freqs, p, plot_amplitue_and_phase


@app.cell
def _(ds, freqs, p, plot_amplitue_and_phase, plt):
    _fig, _axes = plt.subplots(1, 2, figsize=(10, 5))
    _fig.suptitle("n=3, varying l")
    plot_amplitue_and_phase(freqs, ds["f_3minus3"][p], axes=_axes, label="[3,-3]")
    plot_amplitue_and_phase(freqs, ds["f_3minus2"][p], axes=_axes, label="[3,-2]")
    plot_amplitue_and_phase(freqs, ds["f_3minus1"][p], axes=_axes, label="[3,-1]")
    plot_amplitue_and_phase(freqs, ds["f_30"][p], axes=_axes, label="[3,0]")
    plot_amplitue_and_phase(freqs, ds["f_31"][p], axes=_axes, label="[3,1]")
    plot_amplitue_and_phase(freqs, ds["f_32"][p], axes=_axes, label="[3,2]")
    plot_amplitue_and_phase(freqs, ds["f_33"][p], axes=_axes, label="[3,3]")
    _fig.gca()
    return


@app.cell
def _(ds, freqs, plot_amplitue_and_phase, plt):
    _fig, _axes = plt.subplots(1, 2, figsize=(10, 5))

    for ps in range(10):
        plot_amplitue_and_phase(freqs, ds["f_2minus2"][ps], axes=_axes, label=f"p={ps}")
    _fig.suptitle("Mode [2,-2]")
    _fig.gca()
    return


@app.cell
def _(freqs):
    freqs
    return


@app.cell
def _(FrequencySeries, GravitationalWaveModes, ds, np, plt, u):
    # Reconstruct series from modes
    _p = 0
    mode_dict = {
        tuple([2, -2]): FrequencySeries(ds["f_2minus2"][_p], f0=-1024, df=0.25),
        tuple([2, -1]): FrequencySeries(ds["f_2minus1"][_p], f0=-1024, df=0.25),
        tuple([2, 0]): FrequencySeries(ds["f_20"][_p], f0=-1024, df=0.25),
        tuple([2, 1]): FrequencySeries(ds["f_21"][_p], f0=-1024, df=0.25),
        tuple([2, 2]): FrequencySeries(ds["f_22"][_p], f0=-1024, df=0.25),
    }
    gwm = GravitationalWaveModes(mode_dict)
    polarizations = gwm(np.pi / 3.0 * u.rad, np.pi / 2 * u.rad - 1.3 * u.rad)
    polarizations.hp

    plt.plot(polarizations.hp)
    return


@app.cell
def _(FrequencySeries, ds):
    FrequencySeries(ds["f_2minus2"][0], f0=-1024, df=0.25)
    return


if __name__ == "__main__":
    app.run()
