"""Figuras e tabelas do artigo a partir dos logs versionados em runs/.

    python plotar.py --runs t1_vanilla t2_moe_ativos t3_moe_totais t4_rope

Gera em runs/figuras/:
  curvas_loss.png          loss de treino (média móvel) e de validação x tokens
  utilizacao_<run>.png     fração de atribuições por especialista ao longo do treino
  resultados.md            tabela com parâmetros, loss, ppl, BPB, tok/s, memória e tempo
  bench_<cfg>.md           tabela do benchmark de otimizações
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

from gptpt import graficos


def entropia_normalizada(fr):
    fr = np.asarray(fr, dtype=float)
    fr = fr[fr > 0]
    return float(-(fr * np.log(fr)).sum() / np.log(len(fr))) if len(fr) > 1 else 0.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", default=None, help="padrão: todas as pastas com summary.json")
    p.add_argument("--runs-dir", default=os.environ.get("RUNS_DIR", "runs"))
    p.add_argument("--suavizar", type=int, default=5, help="janela da média móvel da loss de treino")
    a = p.parse_args()

    runs = a.runs or sorted(os.path.basename(os.path.dirname(c))
                            for c in glob.glob(os.path.join(a.runs_dir, "*", "train_log.csv")))
    saida = os.path.join(a.runs_dir, "figuras")
    os.makedirs(saida, exist_ok=True)
    plt = graficos.plt
    graficos.estilo()

    # ---- curvas de loss ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
    for i, r in enumerate(runs):
        d = os.path.join(a.runs_dir, r)
        c = graficos.cor(r, i)
        tr = pd.read_csv(os.path.join(d, "train_log.csv"))
        ax1.plot(tr["tokens"] / 1e6, tr["loss_ce"].rolling(a.suavizar, min_periods=1).mean(), color=c, label=r)
        ev = pd.read_csv(os.path.join(d, "eval_log.csv"))
        ax2.plot(ev["tokens"] / 1e6, ev["val_loss"], color=c, marker="o", ms=3, label=r)
    ax1.set_title("treino (entropia cruzada, média móvel)")
    ax2.set_title("validação (a cada 10% do treino)")
    for ax in (ax1, ax2):
        ax.set_xlabel("tokens de treino (milhões)")
    ax1.set_ylabel("loss (nats)")
    ax1.set_ylim(top=min(8.0, ax1.get_ylim()[1]))
    ax2.legend(loc="upper right")
    fig.savefig(os.path.join(saida, "curvas_loss.png"))
    plt.close(fig)

    # ---- utilização dos especialistas ----
    colapso = {}
    for r in runs:
        caminho = os.path.join(a.runs_dir, r, "moe_util.csv")
        if not os.path.exists(caminho):
            continue
        u = pd.read_csv(caminho)
        camadas = sorted(u["camada"].unique())
        E = u["especialista"].nunique()
        fig, axes = plt.subplots(1, len(camadas), figsize=(2.3 * len(camadas), 2.4), sharey=True)
        axes = np.atleast_1d(axes)
        colapso[r] = {}
        for ax, c in zip(axes, camadas):
            uc = u[u["camada"] == c].pivot(index="passo", columns="especialista", values="frac")
            for e in range(E):
                ax.plot(uc.index, uc[e], color=graficos.CATEGORICA[e % 8], lw=1.0, label=f"E{e}")
            ax.axhline(1 / E, color=graficos.TEXTO_2, ls="--", lw=0.8)
            final = uc.iloc[-1].values
            colapso[r][int(c)] = {"entropia_norm_final": entropia_normalizada(final),
                                  "frac_max_final": float(final.max()), "frac_min_final": float(final.min())}
            ax.set_title(f"camada {c} (H/Hmax={colapso[r][int(c)]['entropia_norm_final']:.2f})")
            ax.set_xlabel("passo")
        axes[0].set_ylabel("fração das atribuições")
        axes[-1].legend(fontsize=6, loc="upper left", bbox_to_anchor=(1.02, 1.0))
        fig.suptitle(f"{r}: uso dos especialistas no treino (tracejado = uniforme 1/{E})", fontsize=9, y=1.06)
        fig.savefig(os.path.join(saida, f"utilizacao_{r}.png"))
        plt.close(fig)
    if colapso:
        with open(os.path.join(saida, "colapso_especialistas.json"), "w") as f:
            json.dump(colapso, f, indent=2)

    # ---- tabela de resultados ----
    linhas = ["| Experimento | Parâm. totais | Parâm. ativos/token | Val loss | Val PPL | Val BPB | tok/s (regime) | Mem. pico (GB) | Tempo treino (min) | Tempo parede (min) |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for r in runs:
        s_path = os.path.join(a.runs_dir, r, "summary.json")
        if not os.path.exists(s_path):
            continue
        s = json.load(open(s_path))
        mem = f"{s['memoria_pico_gb']:.2f}" if s.get("memoria_pico_gb") else "-"
        linhas.append(f"| {r} | {s['parametros']['total']:,} | {s['parametros']['ativos_por_token']:,} | "
                      f"{s['val_loss']:.4f} | {s['val_ppl']:.2f} | {s['val_bpb']:.4f} | {(s.get('tok_s_regime') or s['tok_s_medio']):,.0f} | "
                      f"{mem} | {s['tempo_treino_s'] / 60:.1f} | {s['tempo_parede_s'] / 60:.1f} |")
    with open(os.path.join(saida, "resultados.md"), "w") as f:
        f.write("\n".join(linhas) + "\n")
    print("\n".join(linhas))

    # ---- benchmark ----
    for b in glob.glob(os.path.join(a.runs_dir, "bench", "*.csv")):
        df = pd.read_csv(b)
        tks = pd.to_numeric(df["tok_s"], errors="coerce")       # "OOM" vira NaN
        df["ganho_vs_anterior"] = (tks / tks.shift(1)).round(2)
        df["ganho_vs_livro"] = (tks / tks.iloc[0]).round(2)
        cols = ["variante", "tok_s", "ganho_vs_anterior", "ganho_vs_livro", "mem_pico_alocada_gb",
                "tempo_aquecimento_s"]
        md = "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] +
                       ["| " + " | ".join(str(v) for v in row) + " |" for row in df[cols].values])
        with open(os.path.join(saida, os.path.basename(b).replace(".csv", ".md")), "w") as f:
            f.write(md + "\n")
        print(md)
    print("Figuras em", saida)


if __name__ == "__main__":
    main()
