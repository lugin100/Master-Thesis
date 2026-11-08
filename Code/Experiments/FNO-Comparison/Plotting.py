import matplotlib.pyplot as plt
import numpy as np
import tueplots
from tueplots import bundles

import matplotlib.style

plt.rcParams["text.usetex"] = True

matplotlib.style.use("default")
plt.rcParams.update(bundles.beamer_moml())
plt.rcParams.update({"figure.dpi": 150})
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": "DejaVu Sans"})
colors = tueplots.constants.color.palettes.tue_plot
colors[:2] = colors[:2][::-1]
c0 = colors[0]
c1 = colors[1]


def plot_RMSEs(ground_truth, predictions, RMSE, T_test, S_test, labels):
    if not isinstance(predictions, list):
        predictions = [predictions]
    if not isinstance(labels, list):
        labels = [labels]
    fig = plt.figure(figsize=(8, 5))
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
    if ground_truth.ndim == 4:
        rmse_s1 = np.array(
            [RMSE(ground_truth, prediction, keepdims=[3]) for prediction in predictions]
        )
        rmse_s = np.concatenate(
            np.array([(rmse_s[i], rmse_s1[i]) for i in range(len(rmse_s))]), axis=0
        )
    bplot = ax_a.boxplot(rmse_a, patch_artist=True, label=labels)
    ax_a.set_xticklabels(labels, rotation=45, ha="right")
    ax_a.set_ylim(0, None)
    ax_a.set_title("RMSE over configurations", weight="bold")
    ax_a.set_ylabel("RMSE")
    # Boxplot fill color
    for patch, color in zip(bplot["boxes"], colors):
        patch.set_facecolor(color)
    for median in bplot["medians"]:
        median.set_color("black")

    ax_t.plot(T_test, rmse_t, label=labels)
    ax_t.set_title("RMSE over time", weight="bold")
    ax_t.set_ylim(0, None)
    ax_t.set_xlabel("$t$")
    ax_t.legend()
    ax_s.plot(S_test, rmse_s.T, label=labels)
    ax_s.set_ylim(0, None)
    ax_s.set_title("RMSE over space", weight="bold")
    ax_s.set_xlabel("$s$")
    ax_s.legend()
    fig.tight_layout()
    return fig.gca()


def save(plot, path):
    plot.figure.savefig(path, format="pdf", bbox_inches="tight")
    # plt.clf()
    return plot
