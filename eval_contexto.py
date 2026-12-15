"""Extrapolação de contexto: treina-se com 256 tokens e avalia-se em 256, 512 e 1024.

    python eval_contexto.py --ckpts checkpoints/t4_rope/final.pt checkpoints/t1_vanilla/final.pt

Para cada checkpoint e cada contexto L, avalia a validação em janelas de L tokens
sem sobreposição e registra (a) loss/BPB médios e (b) a loss média POR POSIÇÃO
dentro da janela. A curva por posição é o diagnóstico principal: se o modelo
extrapola, a loss nas posições > 256 fica igual ou menor que nas posições < 256
(mais contexto disponível); se não extrapola, ela sobe depois da posição 256.
A média sozinha mistura os dois efeitos.

O vanilla (embedding posicional aprendido com 256 posições) não tem como
representar posições >= 256; para ele L > 256 fica registrado como "n/a".
"""
import argparse
import csv
import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F

from gptpt import graficos
from gptpt.dados import TokenizadorUFCG, pre_tokenizar
from gptpt.modelo import GPTModel


@torch.no_grad()
def loss_por_posicao(model, ids, L, bpt, device, tokens_por_lote=16384):
    n_jan = (len(ids) - 1) // L
    X = torch.from_numpy(ids[:n_jan * L + 1].astype(np.int64))
    soma_pos = torch.zeros(L, dtype=torch.float64)
    n_bytes = 0
    bs = max(1, tokens_por_lote // L)
    for i in range(0, n_jan, bs):
        j = min(n_jan, i + bs)
        x = torch.stack([X[w * L:(w + 1) * L] for w in range(i, j)]).to(device)
        y = torch.stack([X[w * L + 1:(w + 1) * L + 1] for w in range(i, j)]).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(x)
        perda = F.cross_entropy(logits.flatten(0, 1).float(), y.flatten(), reduction="none").view(y.shape)
        soma_pos += perda.sum(0).double().cpu()
        n_bytes += bpt.to(device)[y].sum().item()
    por_pos = (soma_pos / n_jan).numpy()
    loss = float(soma_pos.sum() / (n_jan * L))
    return {"loss": loss, "bpb": float(soma_pos.sum()) / (math.log(2) * n_bytes), "por_posicao": por_pos}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpts", nargs="+", required=True)
    p.add_argument("--contextos", nargs="+", type=int, default=[256, 512, 1024])
    p.add_argument("--data-dir", default=os.environ.get("DATA_DIR", "corpus"))
    p.add_argument("--cache-dir", default=os.environ.get("CACHE_DIR", "cache"))
    p.add_argument("--runs-dir", default=os.environ.get("RUNS_DIR", "runs"))
    p.add_argument("--bin", type=int, default=16, help="largura do agrupamento de posições no gráfico")
    a = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = TokenizadorUFCG(os.path.join(a.data_dir, "tokenizer_16k", "tokenizer.json"))
    val_ids = pre_tokenizar(a.data_dir, a.cache_dir, "val", tok)
    bpt = tok.bytes_por_token("exato")
    saida = os.path.join(a.runs_dir, "extrapolacao")
    os.makedirs(saida, exist_ok=True)

    plt = graficos.plt
    graficos.estilo()
    fig, axes = plt.subplots(1, len(a.contextos), figsize=(3.2 * len(a.contextos), 2.6), sharey=True)
    axes = np.atleast_1d(axes)
    linhas = []
    for i_ck, caminho in enumerate(a.ckpts):
        ck = torch.load(caminho, map_location=device, weights_only=False)
        cfg = ck["config"]
        model = GPTModel(cfg["modelo"]).to(device).eval()
        model.load_state_dict(ck["model"])
        ctx_treino = cfg["modelo"]["context_length"]
        for ax, L in zip(axes, a.contextos):
            if cfg["modelo"].get("pos_emb", "aprendido") == "aprendido" and L > ctx_treino:
                linhas.append({"modelo": cfg["nome"], "contexto": L, "val_loss": "n/a", "val_bpb": "n/a",
                               "loss_pos_lt_treino": "n/a", "loss_pos_ge_treino": "n/a"})
                continue
            r = loss_por_posicao(model, val_ids, L, bpt, device)
            pp = r["por_posicao"]
            linhas.append({"modelo": cfg["nome"], "contexto": L, "val_loss": f"{r['loss']:.5f}",
                           "val_bpb": f"{r['bpb']:.5f}",
                           "loss_pos_lt_treino": f"{pp[:ctx_treino].mean():.5f}",
                           "loss_pos_ge_treino": f"{pp[ctx_treino:].mean():.5f}" if L > ctx_treino else ""})
            np.save(os.path.join(saida, f"por_posicao_{cfg['nome']}_L{L}.npy"), pp)
            nb = L // a.bin
            xs = np.arange(nb) * a.bin + a.bin / 2
            ax.plot(xs, pp[:nb * a.bin].reshape(nb, a.bin).mean(1), color=graficos.cor(cfg["nome"], i_ck),
                    label=cfg["nome"])
            print(f"{cfg['nome']:16s} L={L:5d} | loss {r['loss']:.4f} | bpb {r['bpb']:.4f}")
    for ax, L in zip(axes, a.contextos):
        ax.axvline(ctx_treino, color=graficos.TEXTO_2, ls="--", lw=0.8)
        ax.set_title(f"janela de {L} tokens")
        ax.set_xlabel("posição na janela")
    axes[0].set_ylabel("loss média (nats)")
    axes[0].legend()
    fig.savefig(os.path.join(saida, "loss_por_posicao.png"))

    with open(os.path.join(saida, "extrapolacao.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0].keys()))
        w.writeheader()
        w.writerows(linhas)
    print(json.dumps(linhas, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
