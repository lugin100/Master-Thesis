import numpy as np
from matplotlib import pyplot as plt
import tueplots
from tueplots import bundles

plt.rcParams.update(bundles.beamer_moml())
plt.rcParams.update({"figure.dpi": 150})
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": "DejaVu Sans"})
c0 = tueplots.constants.color.palettes.tue_plot[1]
c1 = tueplots.constants.color.palettes.tue_plot[0]


def load_dataset(name, parameter_standardization=None):
    ds = np.load(f"Datasets/{name}.npz")
    P = ds["theta"]
    if parameter_standardization is not None:
        p_means, p_stds = parameter_standardization
        P = (P - p_means) / p_stds
    X = np.linspace(0, ds["duration"], int(ds["duration"] * ds["sampling_frequency"]))
    h_plus = ds["h_plus"]
    h_cross = ds["h_cross"]
    return (
        P,
        ds["parameter_names"],
        X,
        h_plus,
        h_cross,
    )


def fft(spectrum):
    return np.fft.rfft(np.fft.fftshift(spectrum))


def ifft(signal):
    return np.fft.ifftshift(np.fft.irfft((signal)))


def plot_signal(T, signal, std=None, label=None):
    plt.plot(T, signal, label=label, lw=0.5, alpha=0.9)
    if std is not None:
        plt.fill_between(
            T,
            signal - std,
            signal + std,
            label=label + " std",
            alpha=0.6,
        )
    plt.xlabel("Time[s]")
    plt.ylabel("Signal [?]")
    plt.legend()
    plt.grid(True)


def plot_parameter_distribution(P, parameter_labels):
    print(parameter_labels)
    fig, ax = plt.subplots()
    ax.boxplot(P)
    ax.set_xticklabels(parameter_labels, rotation=45, ha="right")
    plt.ylabel("Parameter value")
    plt.show()
