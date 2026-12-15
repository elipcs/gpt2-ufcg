"""Estilo único para as figuras do artigo (matplotlib, impressão em fundo claro)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

# Paleta categórica em ordem fixa (cada experimento sempre com a mesma cor)
CATEGORICA = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
COR_EXPERIMENTO = {
    "t1_vanilla": CATEGORICA[0],
    "t2_moe_ativos": CATEGORICA[1],
    "t3_moe_totais": CATEGORICA[2],
    "t4_rope": CATEGORICA[3],
    "x_moe_ativos_sem_aux": CATEGORICA[4],
}
TEXTO, TEXTO_2, GRADE = "#0b0b0b", "#52514e", "#e4e3df"

# Divergente azul <-> vermelho com cinza neutro no meio (para log2 do lift)
DIVERGENTE = LinearSegmentedColormap.from_list(
    "azul_vermelho", ["#104281", "#3987e5", "#f0efec", "#e66767", "#a32b2a"])


def cor(nome, i=0):
    return COR_EXPERIMENTO.get(nome, CATEGORICA[i % len(CATEGORICA)])


def estilo():
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "axes.edgecolor": TEXTO_2, "axes.labelcolor": TEXTO, "xtick.color": TEXTO_2,
        "ytick.color": TEXTO_2, "text.color": TEXTO,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRADE, "grid.linewidth": 0.6,
        "lines.linewidth": 1.6, "legend.frameon": False,
    })


def norma_divergente(vmax):
    return TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
