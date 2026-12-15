"""Loop de treino do Apêndice D (warmup linear + cosine decay + gradient clipping)
com AdamW (weight decay só nas matrizes), precisão mista fp16 + GradScaler,
torch.compile opcional, checkpoint/retomada e logs em CSV."""
import copy
import csv
import hashlib
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from .avaliacao import amostras_fixas, avaliar
from .dados import TokenizadorUFCG, criar_dataloader, lotes_por_epoca, pre_tokenizar
from .modelo import GPTModel, contar_parametros


# ---------------------------------------------------------------------------
# Configuração: arquivo JSON com herança ("base") e sobrescritas na linha de comando
# ---------------------------------------------------------------------------
def _mesclar(a, b):
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = _mesclar(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def carregar_config(caminho, sobrescritas=()):
    with open(caminho, encoding="utf-8") as f:
        cfg = json.load(f)
    if "base" in cfg:
        base = carregar_config(os.path.join(os.path.dirname(caminho), cfg.pop("base")))
        cfg = _mesclar(base, cfg)
    for s in sobrescritas:            # ex.: treino.batch_size=64
        chave, valor = s.split("=", 1)
        alvo = cfg
        *caminho_chave, ultima = chave.split(".")
        for c in caminho_chave:
            alvo = alvo.setdefault(c, {})
        try:
            alvo[ultima] = json.loads(valor)   # números, true/false, listas
        except json.JSONDecodeError:
            alvo[ultima] = valor               # texto puro, ex.: modelo.attn_impl=livro
    return cfg


# ---------------------------------------------------------------------------
# Otimizador e cronograma de learning rate
# ---------------------------------------------------------------------------
def criar_otimizador(model, t, device):
    """Weight decay só em parâmetros com 2+ dimensões (matrizes dos Linear e
    embeddings). Vieses e parâmetros do LayerNorm ficam sem decay."""
    com_decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    sem_decay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    grupos = [{"params": com_decay, "weight_decay": t["weight_decay"]},
              {"params": sem_decay, "weight_decay": 0.0}]
    fused = bool(t.get("fused_adamw", False)) and device.type == "cuda"
    return torch.optim.AdamW(grupos, lr=t["peak_lr"], betas=tuple(t.get("betas", (0.9, 0.999))),
                             fused=fused)


def lr_no_passo(passo, total, warmup, peak_lr, initial_lr, min_lr):
    """Igual ao Apêndice D: rampa linear de initial_lr a peak_lr, depois cosseno até min_lr."""
    if passo < warmup:
        return initial_lr + passo * (peak_lr - initial_lr) / warmup
    progresso = (passo - warmup) / max(1, total - warmup)
    return min_lr + (peak_lr - min_lr) * 0.5 * (1 + math.cos(math.pi * progresso))


# ---------------------------------------------------------------------------
# Logs em CSV que sobrevivem à retomada
# ---------------------------------------------------------------------------
class LogCSV:
    def __init__(self, caminho, campos):
        self.caminho, self.campos = caminho, campos
        if not os.path.exists(caminho):
            with open(caminho, "w", newline="") as f:
                csv.writer(f).writerow(campos)

    def truncar(self, passo_max):
        """Na retomada, remove linhas registradas depois do último checkpoint
        (esses passos vão ser refeitos)."""
        with open(self.caminho, newline="") as f:
            linhas = list(csv.DictReader(f))
        with open(self.caminho, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.campos)
            w.writeheader()
            w.writerows(l for l in linhas if int(l["passo"]) <= passo_max)

    def escrever(self, **kw):
        with open(self.caminho, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=self.campos).writerow(kw)


def sha256(caminho):
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def _salvar_atomico(obj, caminho):
    tmp = caminho + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, caminho)   # nunca deixa um last.pt pela metade se a sessão cair


def _estado_rng():
    return {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def _restaurar_rng(s):
    torch.set_rng_state(s["torch"].cpu())
    np.random.set_state(s["numpy"])
    random.setstate(s["python"])
    if s["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([t.cpu() for t in s["cuda"]])


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


# ---------------------------------------------------------------------------
# Treino
# ---------------------------------------------------------------------------
def passo_treino(modelo_treino, model, opt, scaler, xb, yb, amp, aux_coef, clip, device):
    """Um passo de otimização. Usado pelo treino e pelo benchmark (mesmo código)."""
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
        logits, aux, contagens = modelo_treino(xb, return_aux=True)
        # a entropia cruzada é calculada em fp32 (logits.float()) para estabilidade
        ce = F.cross_entropy(logits.flatten(0, 1).float(), yb.flatten())
        loss = ce + aux_coef * aux
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()      # fp16: multiplica a loss para os gradientes não zerarem
    scaler.unscale_(opt)               # clipping precisa dos gradientes na escala real
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
    scaler.step(opt)                   # pula o passo se houver inf/NaN nos gradientes
    scaler.update()
    return ce.detach(), aux.detach(), gn.detach(), contagens


def treinar(cfg, data_dir, cache_dir, run_dir, ckpt_dir, max_passos=None, retomar=True,
            amostras=True, device=None, num_workers=2, verbose=True):
    """Treina 1 configuração. Retoma automaticamente de ckpt_dir/last.pt se existir.
    max_passos limita o treino (benchmark/teste) SEM mudar o cronograma de LR
    quando None; quando dado, o cronograma passa a ter max_passos de total."""
    m, t = cfg["modelo"], cfg["treino"]
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(t.get("amp", False)) and device.type == "cuda"
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    # ---------------- dados ----------------
    tok = TokenizadorUFCG(os.path.join(data_dir, "tokenizer_16k", "tokenizer.json"))
    assert tok.n_vocab == m["vocab_size"], (tok.n_vocab, m["vocab_size"])
    train_ids = pre_tokenizar(data_dir, cache_dir, "train", tok)
    val_ids = pre_tokenizar(data_dir, cache_dir, "val", tok)
    bpt = tok.bytes_por_token(t.get("modo_bytes", "exato"))
    bs, ctx = t["batch_size"], m["context_length"]
    passos_epoca = lotes_por_epoca(len(train_ids), bs, ctx)
    total = max_passos if max_passos else passos_epoca * t.get("epocas", 1)
    warmup = max(1, int(t["warmup_frac"] * total))
    pontos_eval = sorted({round(i * t.get("eval_frac", 0.1) * total)
                          for i in range(int(round(1 / t.get("eval_frac", 0.1))) + 1)})
    val_loader = criar_dataloader(val_ids, bs, ctx, embaralhar=False, drop_last=False,
                                  num_workers=num_workers)

    # ---------------- modelo e otimizador ----------------
    torch.manual_seed(t["seed"])
    model = GPTModel(m).to(device)
    opt = criar_otimizador(model, t, device)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    params = contar_parametros(model)

    passo, tokens_vistos, treino_s, parede_s = 0, 0, 0.0, 0.0
    caminho_last = os.path.join(ckpt_dir, "last.pt")
    retomado = retomar and os.path.exists(caminho_last)
    if retomado:
        # map_location="cpu": os estados de RNG precisam continuar ByteTensors na CPU.
        # Pesos e estado do otimizador vão para a GPU no load_state_dict.
        ck = torch.load(caminho_last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        passo, tokens_vistos = ck["passo"], ck["tokens_vistos"]
        treino_s, parede_s = ck["treino_s"], ck["parede_s"]
        _restaurar_rng(ck["rng"])
        if verbose:
            print(f"Retomando do passo {passo}/{total}")

    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)

    log_tr = LogCSV(os.path.join(run_dir, "train_log.csv"),
                    ["passo", "tokens", "lr", "loss_ce", "loss_aux", "grad_norm", "tok_s", "escala_amp"])
    log_ev = LogCSV(os.path.join(run_dir, "eval_log.csv"),
                    ["passo", "frac", "tokens", "val_loss", "val_ppl", "val_bpb"])
    usa_moe = m.get("n_experts", 0) > 0
    log_moe = LogCSV(os.path.join(run_dir, "moe_util.csv"),
                     ["passo", "camada", "especialista", "frac"]) if usa_moe else None
    # Retomando: descarta linhas depois do checkpoint. Começando do zero: descarta
    # tudo (sobras de uma tentativa anterior que caiu antes do primeiro checkpoint).
    for lg in (log_tr, log_ev, log_moe):
        if lg is not None:
            lg.truncar(passo if retomado else -1)

    modelo_treino = torch.compile(model) if t.get("compile", False) else model
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    def avaliar_e_logar(p):
        r = avaliar(model, val_loader, bpt, device, amp)
        log_ev.escrever(passo=p, frac=round(p / total, 4), tokens=p * bs * ctx,
                        val_loss=f"{r['loss']:.5f}", val_ppl=f"{r['ppl']:.3f}", val_bpb=f"{r['bpb']:.5f}")
        if verbose:
            print(f"[eval] passo {p:6d} ({p / total:4.0%}) | val loss {r['loss']:.4f} "
                  f"| ppl {r['ppl']:.2f} | bpb {r['bpb']:.4f}")
        return r

    def salvar(p):
        _salvar_atomico({"model": model.state_dict(), "optimizer": opt.state_dict(),
                         "scaler": scaler.state_dict(), "passo": p, "tokens_vistos": tokens_vistos,
                         "treino_s": treino_s, "parede_s": parede_s + (time.time() - t_sessao),
                         "rng": _estado_rng(), "config": cfg}, caminho_last)

    # ---------------- loop ----------------
    t_sessao = time.time()
    if passo == 0 and 0 in pontos_eval:
        avaliar_e_logar(0)
    modelo_treino.train()
    acum = {"ce": torch.zeros((), device=device), "aux": torch.zeros((), device=device),
            "gn": torch.zeros((), device=device), "n": 0}
    cont_moe = None
    _sync(device)
    t_int, tok_int = time.time(), 0

    while passo < total:
        epoca, lote_ini = divmod(passo, passos_epoca)
        loader = criar_dataloader(train_ids, bs, ctx, embaralhar=True, seed=t["seed"], epoca=epoca,
                                  lote_inicial=lote_ini, num_workers=num_workers)
        for xb, yb in loader:
            if passo >= total:
                break
            lr = lr_no_passo(passo, total, warmup, t["peak_lr"], t["initial_lr"], t["min_lr"])
            for g in opt.param_groups:
                g["lr"] = lr
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            # Apêndice D: clipping só a partir do fim do warmup (antes, max_norm=inf só mede a norma)
            clip = t["grad_clip"] if passo >= warmup else float("inf")
            ce, aux, gn, contagens = passo_treino(modelo_treino, model, opt, scaler, xb, yb, amp,
                                                  t.get("aux_coef", 0.0), clip, device)
            passo += 1
            tokens_vistos += xb.numel()
            tok_int += xb.numel()
            acum["ce"] += ce; acum["aux"] += aux; acum["gn"] += gn; acum["n"] += 1
            if contagens is not None:
                cont_moe = contagens if cont_moe is None else cont_moe + contagens

            precisa_log = passo % t.get("log_every", 20) == 0 or passo == total
            precisa_eval = passo in pontos_eval
            precisa_ckpt = passo % t.get("ckpt_every", 500) == 0 or passo == total
            if precisa_log or precisa_eval or precisa_ckpt:
                _sync(device)
                dt = time.time() - t_int
                treino_s += dt
                if precisa_log:
                    n = acum["n"]
                    log_tr.escrever(passo=passo, tokens=tokens_vistos, lr=f"{lr:.3e}",
                                    loss_ce=f"{acum['ce'].item() / n:.5f}",
                                    loss_aux=f"{acum['aux'].item() / n:.5f}",
                                    grad_norm=f"{acum['gn'].item() / n:.4f}",
                                    tok_s=f"{tok_int / dt:.0f}", escala_amp=f"{scaler.get_scale():.0f}")
                    if cont_moe is not None:
                        fr = cont_moe / cont_moe.sum(dim=1, keepdim=True)
                        for c in range(fr.shape[0]):
                            for e in range(fr.shape[1]):
                                log_moe.escrever(passo=passo, camada=c, especialista=e,
                                                 frac=f"{fr[c, e].item():.5f}")
                    if verbose:
                        print(f"passo {passo:6d}/{total} | lr {lr:.2e} | loss {acum['ce'].item() / n:.4f}"
                              f" | aux {acum['aux'].item() / n:.3f} | {tok_int / dt:,.0f} tok/s")
                    acum = {k: (v.zero_() if torch.is_tensor(v) else 0) for k, v in acum.items()}
                    cont_moe = None
                if precisa_eval:
                    avaliar_e_logar(passo)
                if precisa_ckpt:
                    salvar(passo)
                _sync(device)
                t_int, tok_int = time.time(), 0

    # ---------------- final ----------------
    parede_s += time.time() - t_sessao
    final = avaliar(model, val_loader, bpt, device, amp)
    caminho_final = os.path.join(ckpt_dir, "final.pt")
    torch.save({"model": model.state_dict(), "config": cfg, "passo": passo}, caminho_final)
    # tok/s em regime: mediana dos intervalos depois dos primeiros 10% (exclui compilação)
    with open(log_tr.caminho, newline="") as f:
        tks = [float(l["tok_s"]) for l in csv.DictReader(f) if int(l["passo"]) > 0.1 * total]
    resumo = {
        "nome": cfg.get("nome"),
        "tok_s_regime": float(np.median(tks)) if tks else None,
        "parametros": params,
        "passos": passo, "tokens_treino": tokens_vistos,
        "val_loss": final["loss"], "val_ppl": final["ppl"], "val_bpb": final["bpb"],
        "tempo_treino_s": treino_s, "tempo_parede_s": parede_s,
        "tok_s_medio": tokens_vistos / max(treino_s, 1e-9),
        "memoria_pico_gb": torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else None,
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "retomado_alguma_vez": retomado,
        "sha256_final": sha256(caminho_final),
        "torch": torch.__version__,
    }
    # memória de pico vale para a última sessão (o contador zera quando a sessão cai)
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(resumo, f, indent=2, ensure_ascii=False)
    if amostras:
        am = amostras_fixas(model, tok, device, ctx)
        with open(os.path.join(run_dir, "samples.json"), "w", encoding="utf-8") as f:
            json.dump(am, f, indent=2, ensure_ascii=False)
    if verbose:
        print(json.dumps(resumo, indent=2, ensure_ascii=False))
    return resumo
