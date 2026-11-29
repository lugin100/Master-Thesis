import matplotlib.pyplot as plt
import matplotlib.style
from matplotlib import font_manager

import tueplots
from tueplots import bundles

import glob
import copy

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
