import numpy as np
import jax.numpy as jnp

import matplotlib.pyplot as plt
import matplotlib.style
from matplotlib.animation import FuncAnimation
from matplotlib.ticker import FixedLocator, ScalarFormatter
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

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


def plot_trajectory_animation(
    T, S, truth, S_train=None, y_train=None, pred=None, std=None, title=None,
filename=None):
    fig, ax = plt.subplots(figsize=figsize)
    (line1,) = ax.plot(S, truth[0, :], label="True Solution", color=c0)
    if S_train is not None and y_train is not None:
        y_train = y_train.reshape((-1, len(S_train)))
        sparse_factor = truth.shape[0] / y_train.shape[0]
        points = ax.scatter(S_train, y_train[0, :], label="Training data", color=c0)
    if pred is not None:
        (line2,) = ax.plot(S, pred[0, :], label="Posterior mean", color=c1)
    if std is not None:
        fill = ax.fill_between(
            S,
            pred[0, :] - std[0, :],
            pred[0, :] + std[0, :],
            label="Posterior Uncertainty",
            alpha=0.4,
            color=c1,
        )
    ax.grid()
    ax.set_xlabel("$s$")
    ax.set_ylabel("$u(t,s)$")
    # fig.legend(loc="upper right")
    fig.suptitle(title)
    text = ax.text(-0.1, 1.4, "$t=0$")

    def update(frame):
        line1.set_ydata(truth[frame, :])
        output = [line1]
        if S is not None and y_train is not None:
            if frame % sparse_factor == 0:
                train_index = int(frame / sparse_factor)
                new = jnp.column_stack((S_train, y_train[train_index, :]))
                points.set_offsets(new)
                points.set_alpha(1.0)
                output.append(points)
            else:
                points.set_alpha(0.0)
        if pred is not None:
            line2.set_ydata(pred[frame, :])
            output.append(line2)
        if std is not None:
            deviation = 2 * std[frame, :]
            dummy = ax.fill_between(
                S, pred[frame, :] - deviation, pred[frame, :] + deviation
            )
            dp = dummy.get_paths()[0]
            dummy.remove()
            fill.set_paths([dp.vertices])
            output.append(fill)
        text.set_text(f"$t={T[frame]:.2f}$")
        return output

    frames = truth.shape[0]
    animation = FuncAnimation(fig, update, frames=frames, interval=100, blit=True)
    filename = filename if filename is not None else "animation"
    animation.save(
        filename=f"Experiments/Animation-Buffer/{filename}.mp4", writer="ffmpeg", dpi=300
    )


def plot_trajectory_static(
    T, S, truth, S_train=None, y_train=None, pred=None, std=None, title=None
):
    frames = truth.shape[0]
    frame_indices = np.linspace(0, frames - 1, 6).round().astype(int)

    fig, axs = plt.subplots(2, 3, figsize=figsize, sharex="col", sharey="row")
    axs = axs.ravel()

    y_train_reshaped = None
    sparse_factor = None
    if S_train is not None and y_train is not None:
        y_train_reshaped = y_train.reshape((-1, len(S_train)))
        sparse_factor = truth.shape[0] / y_train_reshaped.shape[0]

    ylim0 = None

    for i, (ax, frame) in enumerate(zip(axs, frame_indices)):
        ax.plot(S, truth[frame, :], label="True solution", color=c0)

        if S_train is not None and y_train_reshaped is not None:
            if frame % sparse_factor == 0:
                train_index = int(frame / sparse_factor)
                ax.scatter(
                    S_train,
                    y_train_reshaped[train_index, :],
                    label="Training data",
                    color=c0,
                )

        if pred is not None:
            ax.plot(S, pred[frame, :], label="Posterior mean", color=c1)

        if std is not None:
            deviation = 2 * std[frame, :]  # matches the FuncAnimation update
            ax.fill_between(
                S,
                pred[frame, :] - deviation,
                pred[frame, :] + deviation,
                label="Posterior standard deviation",
                alpha=0.4,
                color=c1,
            )

        ax.grid()
        ax.set_title(f"$t={T[frame]:.2f}$")

        # Shared axis labels: x labels on bottom row, y labels on left column
        row = i // 3
        col = i % 3
        if row == 1:
            ax.set_xlabel("$s$")
        if col == 0:
            ax.set_ylabel("$u(t,s)$")

        if i == 0:
            ylim0 = ax.get_ylim()

    # Use the same y-limits (from the first frame) for all subplots
    for ax in axs:
        ax.set_ylim(ylim0)

    fig.suptitle(title, weight="bold")
    plt.tight_layout()
    plt.sca(axs[-1])
    handles, labels = plt.gca().get_legend_handles_labels()
    labels, ids = np.unique(labels, return_index=True)
    handles = [handles[i] for i in ids]
    fig.legend(handles, labels, loc=(0, 0.821))
    return plt.gca()


def plot_initial_conditions(S, ics, title, alt_color=False, label=None, ax=None):
    c = c1 if alt_color else c0
    ax = ax if ax is not None else plt.subplots(figsize=figsize)[1]
    ax.plot(S, ics.mT, color=c, label=label)
    ax.set_xlabel("$s$")
    ax.set_ylabel("$u(t=0,s)$")
    ax.grid()
    if title is not None:
        ax.set_title(title, weight="bold")
    handles, labels = plt.gca().get_legend_handles_labels()
    labels, ids = np.unique(labels, return_index=True)
    handles = [handles[i] for i in ids]
    if len(handles) != 0:
        ax.legend(handles, labels, loc="best")
    return ax


def plot_2d_state(S, u, zmax=None, ax=None, title=None):
    if ax is None:
        fig, ax = plt.subplots(subplot_kw={"projection": "3d"})
    ax.view_init(elev=30, azim=30)
    # Scale z axis such that truth and pred are always visible
    middle_cmap = LinearSegmentedColormap.from_list(
        "middle_cmap", plt.get_cmap("gray")(np.linspace(0.25, 0.75, 256))
    )
    kwargs = {
        "label": "True Solution",
        "alpha": 1.0,
        "cmap": middle_cmap,
    }
    ax.plot_surface(S[0], S[1], u, **kwargs)
    ax.set_zlim(0.0, zmax)
    ax.set_xlabel(r"$S_1$")
    ax.set_ylabel(r"$S_2$")
    ax.set_title(title)
    return ax


def plot_RMSEs(ground_truth, predictions, RMSE, T_test, S_test, labels):
    if not isinstance(predictions, list):
        predictions = [predictions]
    if not isinstance(labels, list):
        labels = [labels]
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 2], hspace=0.5)

    ax_a = fig.add_subplot(gs[:, 0])  # Left: full figure height
    ax_t = fig.add_subplot(gs[0, 1])  # Top right
    ax_s = fig.add_subplot(gs[1, 1])  # Bottom right
    rmse_t = np.array(
        [RMSE(ground_truth, prediction, keepdims=[1]) for prediction in predictions]
    ).T
    rmse_a = np.array(
        [RMSE(ground_truth, prediction, keepdims=[0]) for prediction in predictions]
    ).T
    rmse_s = np.array(
        [RMSE(ground_truth, prediction, keepdims=[2]) for prediction in predictions]
    )
    bplot = ax_a.boxplot(rmse_a, patch_artist=True, label=labels)
    ax_a.set_xticklabels(labels, rotation=45, ha="right")
    ax_a.set_ylim(0, None)
    ax_a.set_title("RMSE over trajectories", weight="bold")
    ax_a.set_ylabel("RMSE")
    # Boxplot fill color
    for patch, color in zip(bplot["boxes"], colors):
        patch.set_facecolor(color)
    for median in bplot["medians"]:
        median.set_color("black")

    for rmse, label, color in zip(rmse_t.T, labels, colors):
        ax_t.plot(T_test, rmse, label=label, c=color)
    ax_t.set_title("RMSE over time", weight="bold")
    ax_t.set_ylim(0, None)
    ax_t.set_xlabel("$t$")
    # ax_t.legend(loc="upper right")
    for rmse, label, color in zip(rmse_s, labels, colors):
        ax_s.plot(S_test, rmse, label=label, c=color)
    ax_s.set_ylim(0, None)
    ax_s.set_title("RMSE over space", weight="bold")
    ax_s.set_xlabel("$s$")
    # ax_s.legend() Same legend as in ax_t
    fig.tight_layout()
    return fig.gca()


def plot_RMSEs_4d(ground_truth, predictions, RMSE, T_test, S_test, labels):
    if not isinstance(predictions, list):
        predictions = [predictions]
    if not isinstance(labels, list):
        labels = [labels]
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 2], hspace=0.45)

    ax_a = fig.add_subplot(gs[:, 0])

    gs_right = gs[:, 1].subgridspec(
        2, 2, width_ratios=[1.0, 1.0], hspace=0.5, wspace=0.1
    )

    ax_t = fig.add_subplot(gs_right[0, :])
    ax_s1 = fig.add_subplot(gs_right[1, 0])
    ax_s2 = fig.add_subplot(gs_right[1, 1], sharey=ax_s1)
    rmse_t = np.array(
        [RMSE(ground_truth, prediction, keepdims=[1]) for prediction in predictions]
    )
    rmse_a = np.array(
        [RMSE(ground_truth, prediction, keepdims=[0]) for prediction in predictions]
    ).T
    rmse_s1 = np.array(
        [RMSE(ground_truth, prediction, keepdims=[2]) for prediction in predictions]
    )
    rmse_s2 = np.array(
        [RMSE(ground_truth, prediction, keepdims=[3]) for prediction in predictions]
    )
    bplot = ax_a.boxplot(rmse_a, patch_artist=True, label=labels)
    ax_a.set_xticklabels(labels, rotation=45, ha="right", multialignment="left")
    # ax_a.set_xticklabels([])
    ax_a.set_ylim(0, None)
    ax_a.set_title("RMSE over trajectories", weight="bold")
    ax_a.set_ylabel("RMSE")
    # Boxplot fill color
    for patch, color in zip(bplot["boxes"], colors):
        patch.set_facecolor(color)
    for median in bplot["medians"]:
        median.set_color("black")

    for rmse, label, color in zip(rmse_t, labels, colors):
        ax_t.plot(T_test, rmse, label=label, c=color)
    ax_t.set_title("RMSE over time", weight="bold")
    ax_t.set_ylim(0, None)
    ax_t.set_xlabel("$t$")
    legend = ax_t.legend()
    for text in legend.get_texts():
        text.set_multialignment("left")
    for rmse, label, color in zip(rmse_s1, labels, colors):
        ax_s1.plot(S_test, rmse, label=label, c=color)
    ax_s1.set_ylim(0, None)
    ax_s1.set_title("RMSE over coordinate 1", weight="bold")
    ax_s1.set_xlabel("$s_1$")
    for rmse, label, color in zip(rmse_s2, labels, colors):
        ax_s2.plot(S_test, rmse, label=label, c=color)
    # ax_s2.set_ylim(0, None)
    ax_s2.set_title("RMSE over coordinate 2", weight="bold")
    ax_s2.set_xlabel("$s_2$")
    ax_s2.tick_params(axis="y", labelleft=False)
    fig.tight_layout()
    return fig.gca()


def plot_difficulty_vs_error(difficulty, rmses, labels):
    plt.figure(figsize=figsize)
    lim = max(max(max(rmses)), max(difficulty)) * 1.05
    for rmse, label in zip(rmses, labels):
        plt.scatter(difficulty, rmse, marker="x", label=label)
    plt.xlabel("RMSE between test IC and closest train IC")
    plt.ylabel("RMSE between ground truth\n and prediction")
    plt.xlim(0, lim)
    plt.ylim(0, lim)
    plt.grid(True, alpha=0.3)
    plt.legend()
    return plt.gca()


def plot_calibration_curve(conf_levels, coverages, labels):
    plt.figure(figsize=figsize)
    for coverage, label, color in zip(coverages, labels, colors):
        plt.plot(conf_levels, coverage, label=label, c=color)
    plt.title("Calibration curve", weight="bold")
    plt.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    plt.xlabel("Predicted confidence level")
    plt.ylabel("Empirical coverage")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    return plt.gca()


def plot_std_evolution(stds, labels, S):
    r"""Plot stacked plot of standard deviations across space.

    Args:
        stds: List of standard deviation arrays
        labels: list of string labels
        S: x-axis
    Returns: plt.gca() with plot data
    """
    fig, ax = plt.subplots(figsize=(6.0, 3.6))

    # Draw largest first so the progressively smaller (cooler coloured)
    # regions are laid on top of it; each is filled from 0 to its own std.
    for std, label in zip(stds, labels):
        ax.fill_between(S, 0.0, std, linewidth=0.9, label=label, alpha=0.6)

    # Tight framing like the reference figure (largest std touches the top).
    ax.set_xlim(S.min(), S.max())
    ax.set_ylim(0.0, max(float(np.max(s)) for s in stds))

    ax.set_xlabel(r"Domain $\mathbb{D}$")
    ax.set_ylabel("Marginal Std. Dev.")

    ax.legend(
        loc="upper right",
        frameon=True,
        edgecolor="black",
        framealpha=0.9,
        fontsize=8,
    )

    fig.tight_layout()
    return plt.gca()


def save(plot, path):
    # add_commit_hash(plot.figure)
    plot.figure.savefig(path + ".pdf", format="pdf", bbox_inches="tight")
    # plt.clf()
    return plot


def add_commit_hash(fig, repo_path=".", short=True, **text_kwargs):
    cmd = ["git", "-C", str(repo_path), "rev-parse"]
    if short:
        cmd.append("--short")
    cmd.append("HEAD")

    hash = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True).strip()
    hash = "\#" + hash
    fig.text(
        0.85,
        0.99,
        hash,
        # ha="right",
        # va="top",
        # transform=fig.transFigure,
        fontsize=9,
        **text_kwargs,
    )


def plot_trajectory_animation_2D(S, truth, pred=None, std=None):
    fig, ax = plt.subplots(subplot_kw={"projection": "3d"})
    # ax.view_init(elev=65, azim=-60)
    S0, S1 = S[0], S[1]
    # Scale z axis such that truth and pred are always visible
    vmin, vmax = truth.min(), truth.max()
    if pred is not None:
        vmin = min(pred.min(), vmin)
        vmax = min(pred.max(), vmax)

    truth_kwargs = {
        "label": "True Solution",
        "color": c0,
        "vmin": vmin,
        "vmax": vmax,
        "alpha": 0.7,
    }
    ax.plot_surface(S0, S1, truth[0], **truth_kwargs)

    if pred is not None:
        pred_kwargs = {
            "label": "Mean prediction",
            "color": c1,
            "vmin": vmin,
            "vmax": vmax,
            "alpha": 0.7,
        }
        ax.plot_surface(S0, S1, pred[0], **pred_kwargs)
    if std is not None:
        deviation_kwargs = {"label": "Posterior Uncertainty", "alpha": 0.4, "color": c1}
        ax.fill_between(
            S0,
            S1,
            pred[0, :] - 2 * std[0, :],
            S0,
            S1,
            pred[0, :] + 2 * std[0, :],
            **deviation_kwargs,
        )
    ax.grid(True)
    ax.set_xlabel("S0")
    ax.set_ylabel("S1")
    ax.set_zlabel("u")
    ax.set_zlim(vmin, vmax)

    def update(frame):
        # Have to redwraw each frame because plot_surface does not return
        # an object where the plot data can be modified
        ax.clear()
        surface_truth = ax.plot_surface(S0, S1, truth[frame], **truth_kwargs)
        ax.set_xlabel("S0")
        ax.set_ylabel("S1")
        ax.set_zlabel("u")
        ax.set_zlim(vmin, vmax)
        output = [surface_truth]

        if pred is not None:
            surface_mean = ax.plot_surface(S0, S1, pred[frame], **pred_kwargs)
            output.append(surface_mean)
        if std is not None:
            fill = ax.fill_between(
                S0,
                S1,
                pred[0, :] - 2 * std[0, :],
                S0,
                S1,
                pred[0, :] + 2 * std[0, :],
                **deviation_kwargs,
            )
            output.append(fill)
        return output

    frames = truth.shape[0]
    animation = FuncAnimation(fig, update, frames=frames, interval=200, blit=False)
    animation.save(
        filename="Experiments/Animation-Buffer/animation.mp4", writer="ffmpeg"
    )


def plot_parameter_coverage_2D(parameter_sets, dataset_labels, axis_labels):
    plt.figure(figsize=figsize)
    for P, label, c in zip(parameter_sets, dataset_labels, colors):
        plt.scatter(P[:, 0], P[:, 1], marker="x", s=8.0, label=label, c=c)
    plt.xscale("log")
    plt.yscale("log")
    plt.grid(True)
    plt.xlabel(axis_labels[0])
    plt.ylabel(axis_labels[1])
    plt.legend(loc=(0.0, 1.0))
    plt.title("Parameter coverage")
    return plt.gca()


def plot_single_prediction(t_true, y_true, t_pred, pred_mean, pred_std, title=None):
    plt.figure(figsize=figsize)
    plt.plot(t_pred, pred_mean, label="Posterior mean", c=c1)
    plt.fill_between(
        t_pred,
        pred_mean - pred_std,
        pred_mean + pred_std,
        alpha=0.4,
        label="Posterior standard deviation",
    )
    plt.plot(t_true, y_true, label="True value", c=c0)
    plt.xlabel("Transformed time")
    plt.ylabel("Normalized amplitude")
    plt.legend(loc="upper left")
    plt.title(title)
    return plt.gca()


breakpoint = -500
focus_multiplier = 3.0


def forward(t):
    return np.where(t < breakpoint, t, breakpoint + (t - breakpoint) * focus_multiplier)


def backward(t):
    return np.where(t < breakpoint, t, (t - breakpoint) / focus_multiplier + breakpoint)


def plot_with_focus(t, x, ax=None, **kwargs):
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    ax.plot(t, x, **kwargs)
    ax.legend(loc="upper left")
    ax.set_xscale("function", functions=(forward, backward))
    ax.grid(True, linewidth=1.0, axis="x")
    major_tick_pos = [-4000, -3500, -3000, -2500, -2000, -1500, -1000, -500, 0]
    minor_tick_pos = [-250, 100]
    ax.xaxis.set_major_locator(FixedLocator(major_tick_pos))
    ax.xaxis.set_minor_locator(FixedLocator(minor_tick_pos))
    ax.xaxis.set_minor_formatter(ScalarFormatter())
    # ax.xaxis.set_label_text("Dimensionless time")
    ax.yaxis.set_label_text("Normalized wave signal")
    return ax


def plot_polarizations(t, y_true, y_pred):
    fig, (ax1, ax2) = plt.subplots(2, figsize=figsize, sharex=True)
    plot_with_focus(t, y_true.real, ax1, label="Ground truth", c=c0)
    plot_with_focus(t, -y_true.imag, ax2, label="Ground truth", c=c0)
    plot_with_focus(t, y_pred.real, ax1, label="Prediction", c=c1)
    plot_with_focus(t, -y_pred.imag, ax2, label="Prediction", c=c1)
    fig.suptitle("Exemplary reconstructed waveform")
    ax1.set_ylabel(r"$h_+$")
    ax2.set_ylabel(r"$h_{\times}$")
    ax2.set_xlabel("Dimensionless time")
    return fig


def plot_mismatch_boxplot(mismatches, labels):
    _figsize = (figsize[0] / 2.0, figsize[1])
    plt.figure(figsize=_figsize)
    plt.boxplot(mismatches, patch_artist=True, label=labels)
    plt.gca().set_xticklabels(labels)
    plt.title("Mismatch distribution")
    plt.ylabel("Mismatch (dimensionless)")
    return plt.gca()


## Plotting for runtime analysis
def make_filename(title):
    return "Experiments/Performance-Analysis/Plots/" + title.replace(" ", "-") + ".pdf"


def plot_runtime(xs, ts, vs, title=None, label=None, ax=None, save=False):
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.errorbar(
        xs, ts, yerr=vs, fmt=".", label=label, capsize=1.5, alpha=0.8, markersize=1.0
    )
    if title is not None:
        ax.set_title(title)

    ax.grid(visible=True)
    ax.set_xlabel("Size")
    ax.set_ylabel("Runtime [s]")
    ax.legend()
    return ax


run_dir = "Experiments/Performance-Analysis/Runs/"


def plot_from_file(run_name, title=None, label=None, ax=None, save=False):
    xs = np.load(run_dir + run_name + "/Ns.npy")
    ts = np.load(run_dir + run_name + "/Ts.npy")
    vs = np.load(run_dir + run_name + "/Vs.npy")
    return plot_runtime(xs, ts, vs, title=title, label=label, ax=ax, save=save)


def write_to_file(run_name, xs, ts, vs):
    if not os.path.exists(run_dir + run_name):
        raise FileNotFoundError(
            f"Cannot find run_name {run_name}. Call save_metadata first. This prevents creating data without metadata."
        )
    np.save(run_dir + run_name + "/Ns", xs)
    np.save(run_dir + run_name + "/Ts", ts)
    np.save(run_dir + run_name + "/Vs", vs)


def save_metadata(run_name, desc, seed, reps, device):
    if os.path.exists(run_dir + run_name):
        raise ValueError(
            f"Run {run_name} already exists. This prevents overriding existing runs."
        )
    os.mkdir(run_dir + run_name)
    with open(run_dir + run_name + "/metadata.txt", "x", encoding="utf-8") as f:
        f.write(f"Run name: {run_name}\n")
        f.write(f"Description: {desc}\n")
        f.write(f"Seed: {seed}\n")
        f.write(f"Git Commit: {get_git_hash()}\n")
        f.write(f"Reps: {reps}\n")
        f.write(f"Computation on: {device}\n")


def get_git_hash() -> str:
    original_dir = Path.cwd()
    os.chdir("GPJax")
    hash = (
        subprocess.check_output(["git", "rev-parse", "--short", "HEAD"])
        .decode("ascii")
        .strip()
    )
    os.chdir(original_dir)
    return hash
