import numpy as np
import os
from pathlib import Path
import subprocess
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
    plt.errorbar(
        xs, ts, yerr=vs, fmt=".", label=label, capsize=1.5, alpha=0.8, markersize=1.0
    )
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


def plot_from_file(run_name, title=None, label=None, save=False):
    xs = np.load("Runs/" + run_name + "/Ns.npy")
    ts = np.load("Runs/" + run_name + "/Ts.npy")
    vs = np.load("Runs/" + run_name + "/Vs.npy")
    plot_runtime(xs, ts, vs, title=title, label=label, save=save)


def write_to_file(run_name, xs, ts, vs):
    if not os.path.exists("Runs/" + run_name):
        raise FileNotFoundError(
            f"Cannot find run_name {run_name}. Call save_metadata first. This prevents creating data without metadata."
        )
    np.save("Runs/" + run_name + "/Ns", xs)
    np.save("Runs/" + run_name + "/Ts", ts)
    np.save("Runs/" + run_name + "/Vs", vs)


def save_metadata(run_name, desc, seed, reps, device):
    if os.path.exists("Runs/" + run_name):
        raise ValueError(
            f"Run {run_name} already exists. This prevents overriding existing runs."
        )
    os.mkdir("Runs/" + run_name)
    with open("Runs/" + run_name + "/metadata.txt", "x", encoding="utf-8") as f:
        f.write(f"Run name: {run_name}\n")
        f.write(f"Description: {desc}\n")
        f.write(f"Seed: {seed}\n")
        f.write(f"Git Commit: {get_git_hash()}\n")
        f.write(f"Reps: {reps}\n")
        f.write(f"Computation on: {device}\n")


def get_git_hash() -> str:
    original_dir = Path.cwd()
    os.chdir("../../../Code/GPJax")
    hash = (
        subprocess.check_output(["git", "rev-parse", "--short", "HEAD"])
        .decode("ascii")
        .strip()
    )
    os.chdir(original_dir)
    return hash
