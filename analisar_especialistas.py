"""Que tokens cada especialista recebe? Há especialização por centro?

    python analisar_especialistas.py --ckpt checkpoints/t2_moe_ativos/final.pt

Roda o MoE sobre a validação (janelas de context_length sem sobreposição),
registra as k rotas de cada token em cada camada e cruza com:
  - categoria do token (heurística, ver categorizar()): citação (AUTOR, ano),
    número, pontuação, palavra funcional, espaço, <|endoftext|>, conteúdo;
  - o próprio token (top tokens por especialista);
  - o centro do documento (coluna sigla_centro do val.parquet).

Saídas em runs/<nome>/especialistas/: CSVs, heatmaps de log2(lift) e um resumo
com o V de Cramér (tamanho de efeito). Com milhões de tokens dependentes entre
si, um teste qui-quadrado seria "significativo" para qualquer diferença; por
isso reportamos tamanho de efeito, não p-valor.

lift(e, c) = P(especialista e | categoria c) / P(especialista e)
  > 1: o especialista recebe essa categoria mais do que a média.
"""
import argparse
import json
import os
import re
import unicodedata

import numpy as np
import torch

from gptpt import graficos
from gptpt.dados import TokenizadorUFCG, ler_documentos
from gptpt.modelo import GPTModel, MoEFeedForward

FUNCIONAIS = set("""a o as os um uma uns umas de do da dos das em no na nos nas por pelo pela pelos
pelas para pra com sem sob sobre entre até desde ao aos à às num numa nuns numas dum duma e ou mas
nem que se como quando porque pois porém contudo também não já mais menos muito muita muitos muitas
este esta estes estas esse essa esses essas isso isto aquele aquela aqueles aquelas aquilo seu sua
seus suas ele ela eles elas lhe lhes me te nós nos vos onde qual quais cujo cuja cujos cujas quem
tal tais todo toda todos todas cada outro outra outros outras""".split())

# (SOBRENOME, 2020), (SILVA; SOUZA, 2019a), (SILVA et al., 2018, p. 12) ...
RE_CITACAO = re.compile(r"\([^()]*?[A-ZÀ-Ý]{2,}[^()]*?,\s*(?:1[89]|20)\d{2}[a-z]?[^()]*?\)")
RE_NUMERO = re.compile(r"^\d+(?:[.,]\d+)*$")
CATEGORIAS = ["citação", "número", "pontuação", "funcional", "espaço", "eot", "conteúdo"]


def categorizar(doc, offsets):
    """Categoria de cada token do documento, a partir do trecho de texto que ele cobre."""
    spans_cit = [m.span() for m in RE_CITACAO.finditer(doc)]
    cats, j = [], 0
    for s, e in offsets:
        while j < len(spans_cit) and spans_cit[j][1] <= s:
            j += 1
        em_citacao = j < len(spans_cit) and spans_cit[j][0] < e and s < spans_cit[j][1]
        txt = doc[s:e].strip()
        if em_citacao:
            c = "citação"
        elif not txt:
            c = "espaço"
        elif RE_NUMERO.match(txt):
            c = "número"
        elif all(unicodedata.category(ch)[0] in "PS" for ch in txt):
            c = "pontuação"
        elif txt.lower() in FUNCIONAIS:
            c = "funcional"
        else:
            c = "conteúdo"
        cats.append(CATEGORIAS.index(c))
    return cats


def cramer_v(tab):
    tab = tab.astype(np.float64)
    tab = tab[tab.sum(1) > 0][:, tab.sum(0) > 0]
    n = tab.sum()
    esp = tab.sum(1, keepdims=True) * tab.sum(0, keepdims=True) / n
    chi2 = ((tab - esp) ** 2 / esp).sum()
    return float(np.sqrt(chi2 / (n * (min(tab.shape) - 1))))


def lift(tab):
    """tab: (grupos, especialistas) de contagens -> lift por célula."""
    p_e_dado_g = tab / np.maximum(tab.sum(1, keepdims=True), 1)
    p_e = tab.sum(0) / tab.sum()
    return p_e_dado_g / np.maximum(p_e, 1e-12)


def heatmap(mat_lift, linhas, titulo, caminho, contagens=None):
    plt = graficos.plt
    graficos.estilo()
    if contagens is not None:              # linhas sem nenhum token não têm lift definido
        manter = np.asarray(contagens) > 0
        mat_lift, contagens = mat_lift[manter], np.asarray(contagens)[manter]
        linhas = [l for l, m in zip(linhas, manter) if m]
    # escala limitada a [1/8, 8]: um zero isolado não pode dominar a cor do resto
    L = np.log2(np.clip(mat_lift, 1 / 8, 8))
    vmax = 3.0
    fig, ax = plt.subplots(figsize=(0.5 * L.shape[1] + 2.2, 0.32 * L.shape[0] + 1.2))
    im = ax.imshow(L, cmap=graficos.DIVERGENTE, norm=graficos.norma_divergente(vmax), aspect="auto")
    ax.grid(False)
    ax.set_xticks(range(L.shape[1]), [f"E{e}" for e in range(L.shape[1])])
    rot = [f"{l} (n={int(n):,})" for l, n in zip(linhas, contagens)] if contagens is not None else linhas
    ax.set_yticks(range(L.shape[0]), rot)
    for i in range(L.shape[0]):
        for j in range(L.shape[1]):
            ax.text(j, i, f"{mat_lift[i, j]:.2f}", ha="center", va="center", fontsize=6,
                    color=graficos.TEXTO if abs(L[i, j]) < 0.6 * vmax else "white")
    ax.set_title(titulo)
    cb = fig.colorbar(im, ax=ax, fraction=0.04)
    cb.set_label("log2(lift)")
    fig.savefig(caminho)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data-dir", default=os.environ.get("DATA_DIR", "corpus"))
    p.add_argument("--runs-dir", default=os.environ.get("RUNS_DIR", "runs"))
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--max-docs", type=int, default=None, help="limitar para teste rápido")
    p.add_argument("--min-contagem", type=int, default=50, help="mínimo para top tokens por lift")
    a = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location=device, weights_only=False)
    cfg = ck["config"]
    model = GPTModel(cfg["modelo"]).to(device).eval()
    model.load_state_dict(ck["model"])
    moes = [m for m in model.modules() if isinstance(m, MoEFeedForward)]
    assert moes, "checkpoint sem camadas MoE"
    for m in moes:
        m.registrar_rotas = True
    E, k, ctx = moes[0].n_experts, moes[0].top_k, cfg["modelo"]["context_length"]
    saida = os.path.join(a.runs_dir, cfg["nome"], "especialistas")
    os.makedirs(saida, exist_ok=True)

    # ---- tokens, categorias e centro de cada token da validação ----
    tok = TokenizadorUFCG(os.path.join(a.data_dir, "tokenizer_16k", "tokenizer.json"))
    docs = ler_documentos(os.path.join(a.data_dir, "val.txt"))
    centros = None
    pq = os.path.join(a.data_dir, "val.parquet")
    if os.path.exists(pq):
        import pandas as pd
        meta = pd.read_parquet(pq)
        if len(meta) == len(docs) and "sigla_centro" in meta.columns:
            centros = meta["sigla_centro"].astype(str).tolist()
        else:
            print(f"AVISO: val.parquet tem {len(meta)} linhas e val.txt tem {len(docs)} documentos "
                  f"(ou falta sigla_centro); análise por centro desativada. Confira a ordem no README do corpus.")
    if a.max_docs:
        docs = docs[:a.max_docs]
        centros = centros[:a.max_docs] if centros else None

    ids, cats, doc_de = [], [], []
    for d_i, enc in enumerate(tok.tok.encode_batch(docs)):
        ids += enc.ids + [tok.eot_id]
        cats += categorizar(docs[d_i], enc.offsets) + [CATEGORIAS.index("eot")]
        doc_de += [d_i] * (len(enc.ids) + 1)
    ids, cats, doc_de = np.array(ids), np.array(cats), np.array(doc_de)
    nomes_centro = sorted(set(centros)) if centros else []
    centro_tok = np.array([nomes_centro.index(centros[d]) for d in doc_de]) if centros else None

    # ---- roda o modelo e acumula contagens ----
    n_cam = len(moes)
    n_jan = (len(ids) - 1) // ctx
    cont_cat = np.zeros((n_cam, len(CATEGORIAS), E), dtype=np.int64)
    cont_tok = np.zeros((n_cam, tok.n_vocab, E), dtype=np.int64)
    cont_cen = np.zeros((n_cam, max(1, len(nomes_centro)), E), dtype=np.int64)
    X = torch.from_numpy(ids[:n_jan * ctx].reshape(n_jan, ctx))
    with torch.no_grad():
        for i in range(0, n_jan, a.batch_size):
            xb = X[i:i + a.batch_size].to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                model(xb)
            sl = slice(i * ctx, (i + xb.shape[0]) * ctx)
            t_ids, t_cat = ids[sl], cats[sl]
            t_cen = centro_tok[sl] if centro_tok is not None else None
            for c, m in enumerate(moes):
                rotas = m.ultimas_rotas.reshape(-1, k).cpu().numpy()      # (n_tokens, k)
                for slot in range(k):                                      # cada uma das k rotas conta
                    np.add.at(cont_cat[c], (t_cat, rotas[:, slot]), 1)
                    np.add.at(cont_tok[c], (t_ids, rotas[:, slot]), 1)
                    if t_cen is not None:
                        np.add.at(cont_cen[c], (t_cen, rotas[:, slot]), 1)

    # ---- saídas ----
    resumo = {"ckpt": a.ckpt, "n_tokens": int(n_jan * ctx), "camadas": []}
    linhas_cat, linhas_cen, linhas_top = [], [], []
    for c in range(n_cam):
        uso = cont_cat[c].sum(0) / cont_cat[c].sum()
        lc = lift(cont_cat[c])
        r = {"camada": c, "uso_especialistas_val": uso.round(4).tolist(),
             "cramer_v_categoria": cramer_v(cont_cat[c])}
        n_por_cat = cont_cat[c].sum(1) // k
        heatmap(lc, CATEGORIAS, f"Camada {c}: lift especialista x categoria",
                os.path.join(saida, f"lift_categoria_camada{c}.png"), n_por_cat)
        for g, nome in enumerate(CATEGORIAS):
            for e in range(E):
                linhas_cat.append(f"{c},{nome},{e},{cont_cat[c, g, e]},{lc[g, e]:.4f}")
        if centro_tok is not None:
            lcen = lift(cont_cen[c])
            r["cramer_v_centro"] = cramer_v(cont_cen[c])
            heatmap(lcen, nomes_centro, f"Camada {c}: lift especialista x centro",
                    os.path.join(saida, f"lift_centro_camada{c}.png"), cont_cen[c].sum(1) // k)
            for g, nome in enumerate(nomes_centro):
                for e in range(E):
                    linhas_cen.append(f"{c},{nome},{e},{cont_cen[c, g, e]},{lcen[g, e]:.4f}")
        lt = lift(cont_tok[c])
        tot_tok = cont_tok[c].sum(1)
        for e in range(E):
            por_cont = np.argsort(-cont_tok[c, :, e])[:20]
            elegiveis = np.where(tot_tok >= a.min_contagem * k)[0]
            por_lift = elegiveis[np.argsort(-lt[elegiveis, e])][:20]
            for crit, lista in (("contagem", por_cont), ("lift", por_lift)):
                for rk, t_id in enumerate(lista):
                    txt = tok.decode([int(t_id)]).replace("\n", "\\n").replace('"', "'")
                    linhas_top.append(f'{c},{e},{crit},{rk},{t_id},"{txt}",{cont_tok[c, t_id, e]},{lt[t_id, e]:.3f}')
        resumo["camadas"].append(r)

    with open(os.path.join(saida, "categoria_x_especialista.csv"), "w", encoding="utf-8") as f:
        f.write("camada,categoria,especialista,contagem,lift\n" + "\n".join(linhas_cat) + "\n")
    if linhas_cen:
        with open(os.path.join(saida, "centro_x_especialista.csv"), "w", encoding="utf-8") as f:
            f.write("camada,centro,especialista,contagem,lift\n" + "\n".join(linhas_cen) + "\n")
    with open(os.path.join(saida, "top_tokens.csv"), "w", encoding="utf-8") as f:
        f.write("camada,especialista,criterio,rank,token_id,token,contagem,lift\n" + "\n".join(linhas_top) + "\n")
    with open(os.path.join(saida, "resumo.json"), "w", encoding="utf-8") as f:
        json.dump(resumo, f, indent=2, ensure_ascii=False)
    print(json.dumps(resumo, indent=2, ensure_ascii=False))
    print("Saídas em", saida)


if __name__ == "__main__":
    main()
