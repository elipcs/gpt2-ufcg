"""Benchmark das otimizações do treino (tokens/s e memória de pico), em rodadas curtas.

As otimizações são ligadas de forma CUMULATIVA, na ordem abaixo, sempre com o
mesmo modelo, semente, lotes e passo de treino (gptpt.treino.passo_treino):

    0_livro_fp32     atenção do livro, fp32, AdamW comum, sem compile
    1_+amp_fp16      + autocast fp16 com GradScaler
    2_+sdpa          + scaled_dot_product_attention (FlashAttention/mem-efficient)
    3_+adamw_fused   + AdamW(fused=True)
    4_+compile       + torch.compile

    python bench.py --config configs/vanilla.json --passos 200 --aquecimento 50

tok/s é medido só nos passos depois do aquecimento (exclui a compilação e o
primeiro uso dos kernels); o tempo do aquecimento é registrado à parte.
Atenção: a ordem importa. O ganho de um item depende dos que vieram antes
(ex.: SDPA com fp16 pode usar FlashAttention; em fp32 não).
"""
import argparse
import copy
import csv
import gc
import os
import time

import torch

from gptpt.dados import TokenizadorUFCG, criar_dataloader, pre_tokenizar
from gptpt.modelo import GPTModel
from gptpt.treino import carregar_config, criar_otimizador, passo_treino

VARIANTES = [
    ("0_livro_fp32", dict(attn_impl="livro"), dict(amp=False, fused_adamw=False, compile=False)),
    ("1_+amp_fp16", dict(attn_impl="livro"), dict(amp=True, fused_adamw=False, compile=False)),
    ("2_+sdpa", dict(attn_impl="sdpa"), dict(amp=True, fused_adamw=False, compile=False)),
    ("3_+adamw_fused", dict(attn_impl="sdpa"), dict(amp=True, fused_adamw=True, compile=False)),
    ("4_+compile", dict(attn_impl="sdpa"), dict(amp=True, fused_adamw=True, compile=True)),
]


def medir(cfg, train_ids, device, passos, aquecimento, num_workers):
    m, t = cfg["modelo"], cfg["treino"]
    amp = t["amp"] and device.type == "cuda"
    torch.manual_seed(t["seed"])
    model = GPTModel(m).to(device)
    opt = criar_otimizador(model, t, device)
    for g in opt.param_groups:
        g["lr"] = t["peak_lr"] * 0.3      # LR fixo: aqui só interessa a velocidade
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    mt = torch.compile(model) if t["compile"] else model
    mt.train()
    loader = criar_dataloader(train_ids, t["batch_size"], m["context_length"], seed=t["seed"],
                              num_workers=num_workers)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for i, (xb, yb) in enumerate(loader):
        if i == aquecimento:
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_aq = time.time() - t0
            t1 = time.time()
        if i == passos:
            break
        xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
        ce, *_ = passo_treino(mt, model, opt, scaler, xb, yb, amp, t.get("aux_coef", 0.0),
                              t["grad_clip"], device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.time() - t1
    tokens = (passos - aquecimento) * t["batch_size"] * m["context_length"]
    r = {"tok_s": tokens / dt, "seg_por_passo": dt / (passos - aquecimento),
         "tempo_aquecimento_s": t_aq, "loss_ultimo_passo": ce.item(),
         "mem_pico_alocada_gb": torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else None,
         "mem_pico_reservada_gb": torch.cuda.max_memory_reserved() / 1e9 if device.type == "cuda" else None}
    del model, opt, mt
    gc.collect()
    torch._dynamo.reset()
    return r


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/vanilla.json")
    p.add_argument("--set", nargs="*", default=[])
    p.add_argument("--passos", type=int, default=200)
    p.add_argument("--aquecimento", type=int, default=50)
    p.add_argument("--so", nargs="*", default=None, help="rodar só estas variantes")
    p.add_argument("--data-dir", default=os.environ.get("DATA_DIR", "corpus"))
    p.add_argument("--cache-dir", default=os.environ.get("CACHE_DIR", "cache"))
    p.add_argument("--runs-dir", default=os.environ.get("RUNS_DIR", "runs"))
    p.add_argument("--num-workers", type=int, default=2)
    a = p.parse_args()

    base = carregar_config(a.config, a.set)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = TokenizadorUFCG(os.path.join(a.data_dir, "tokenizer_16k", "tokenizer.json"))
    train_ids = pre_tokenizar(a.data_dir, a.cache_dir, "train", tok)

    os.makedirs(os.path.join(a.runs_dir, "bench"), exist_ok=True)
    saida = os.path.join(a.runs_dir, "bench", f"bench_{base['nome']}.csv")
    campos = ["variante", "tok_s", "seg_por_passo", "tempo_aquecimento_s", "loss_ultimo_passo",
              "mem_pico_alocada_gb", "mem_pico_reservada_gb", "gpu", "torch", "batch_size", "passos"]
    linhas = []
    for nome, mod_m, mod_t in VARIANTES:
        if a.so and nome not in a.so:
            continue
        cfg = copy.deepcopy(base)
        cfg["modelo"].update(mod_m)
        cfg["treino"].update(mod_t)
        try:
            r = medir(cfg, train_ids, device, a.passos, a.aquecimento, a.num_workers)
        except torch.cuda.OutOfMemoryError:
            # não cabe na GPU com este batch: registra "OOM" (também é resultado) e segue
            r = {"tok_s": "OOM", "mem_pico_alocada_gb": "OOM", "tempo_aquecimento_s": None}
            gc.collect()
            torch.cuda.empty_cache()
            torch._dynamo.reset()
        r.update(variante=nome, gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
                 torch=torch.__version__, batch_size=cfg["treino"]["batch_size"], passos=a.passos)
        linhas.append(r)
        if r["tok_s"] == "OOM":
            print(f"{nome:16s} sem memória (OOM) com batch_size={cfg['treino']['batch_size']}")
            continue
        mem = f"{r['mem_pico_alocada_gb']:.2f} GB" if r["mem_pico_alocada_gb"] is not None else "-"
        print(f"{nome:16s} {r['tok_s']:>10,.0f} tok/s | pico {mem} | aquecimento {r['tempo_aquecimento_s']:.1f}s")
    with open(saida, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        for r in linhas:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items() if k in campos})
    print("Salvo em", saida)
