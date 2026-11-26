"""One consistent look for every figure."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src import config  # noqa: E402

BLUE = "#2a78d6"
ORANGE = "#eb6834"
GREY = "#8a8984"
INK = "#1f1f1c"

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 200,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": GREY,
    "axes.labelcolor": INK,
    "legend.frameon": False,
})


def save(figure, name: str) -> None:
    figure.tight_layout()
    figure.savefig(config.FIG_DIR / f"{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(figure)
