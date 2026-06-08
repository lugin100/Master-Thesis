import numpy as np
import os
from matplotlib import pyplot as plt
import tueplots
from tueplots import bundles

params = bundles.beamer_moml()
params.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Roboto"],
        "font.cursive": ["Roboto"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Roboto",
        "mathtext.it": "Roboto:italic",
        "mathtext.bf": "Roboto:bold",
        "figure.dpi": 150,
    }
)
plt.rcParams.update(params)
c0 = tueplots.constants.color.palettes.tue_plot[1]
c1 = tueplots.constants.color.palettes.tue_plot[0]


def make_filename(title):
    return "Plots/" + title.replace(" ", "-") + ".pdf"


def plot_runtime(xs, ts, vs, title=None, label=None, save=False):
    plt.xscale("log")
    plt.yscale("log")
    plt.errorbar(xs, ts, yerr=vs, fmt="x", label=label, capsize=1.5, alpha=0.8)
    if title is not None:
        plt.title(title)

    plt.grid(visible=True)
    plt.xlabel("Size")
    plt.ylabel("Runtime [s]")
    plt.legend()
    if save:
        title = plt.gca().get_title()
        if not title:
            raise ValueError(
                "Need to pass a title in order to save the figure, because the title is used as filename."
            )
        plt.savefig(make_filename(title))


def plot_from_file(folder, title=None, label=None, save=False):
    xs = np.load("Runs/" + folder + "/Ns.npy")
    ts = np.load("Runs/" + folder + "/Ts.npy")
    vs = np.load("Runs/" + folder + "/Vs.npy")
    plot_runtime(xs, ts, vs, title=title, label=label, save=save)


def write_to_file(folder, xs, ts, vs):
    os.mkdir("Runs/" + folder)
    np.save("Runs/" + folder + "/Ns", xs)
    np.save("Runs/" + folder + "/Ts", ts)
    np.save("Runs/" + folder + "/Vs", vs)
