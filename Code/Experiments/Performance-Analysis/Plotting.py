import numpy as np

import matplotlib.pyplot as plt
import matplotlib.style
from matplotlib import font_manager

import tueplots
from tueplots import bundles

import glob
import subprocess
import copy
import os
from pathlib import Path

for f in glob.glob("/usr/local/share/fonts/c/*.ttf"):
    font_manager.fontManager.addfont(f)

matplotlib.style.use("default")
plt.rcParams.update(bundles.beamer_moml())
plt.rcParams.update(
    {
        "figure.dpi": 150,
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["CMU Serif"],
        "mathtext.fontset": "cm",
        "text.latex.preamble": r"\usepackage{lmodern}",
        "font.size": 11,
        "figure.titlesize": 12,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 11,
        "savefig.bbox": None,
    }
)

colors = tueplots.constants.color.palettes.tue_plot
colors = copy.deepcopy(colors)
colors[:2] = colors[:2][::-1]
c0 = colors[0]
c1 = colors[1]

figsize = (22 / 2.54, 10 / 2.54)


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
    run_name = "Experiments/Performance-Analysis/Runs/" + run_name
    xs = np.load(run_name + "/Ns.npy")
    ts = np.load(run_name + "/Ts.npy")
    vs = np.load(run_name + "/Vs.npy")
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
