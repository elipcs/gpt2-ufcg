"""Loss, perplexidade e bits por byte; geração com temperatura, top-k e top-p."""
import math

import torch
import torch.nn.functional as F


@torch.no_grad()
def avaliar(model, loader, bytes_por_token, device, amp=False, max_lotes=None):
    """Percorre o loader (janelas sem sobreposição) e devolve:
    loss média por token (nats), perplexidade e BPB.

    BPB = soma das losses em nats / (ln 2 * bytes dos tokens-alvo avaliados).
    Só a entropia cruzada entra; a loss auxiliar do MoE não é métrica de modelagem.
    """
    estava_treinando = model.training
    model.eval()
    soma_loss, n_tokens, n_bytes = 0.0, 0, 0
    bytes_por_token = bytes_por_token.to(device)
    for k, (xb, yb) in enumerate(loader):
        if max_lotes is not None and k >= max_lotes:
            break
        xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits = model(xb)
        soma_loss += F.cross_entropy(logits.flatten(0, 1).float(), yb.flatten(), reduction="sum").item()
        n_tokens += yb.numel()
        n_bytes += bytes_por_token[yb].sum().item()
    if estava_treinando:
        model.train()
    loss = soma_loss / n_tokens
    return {"loss": loss, "ppl": math.exp(loss), "bpb": soma_loss / (math.log(2) * n_bytes),
            "n_tokens": n_tokens, "n_bytes": n_bytes}


def filtrar_logits(logits, temperatura=1.0, top_k=None, top_p=None):
    """logits: (b, V) do último passo. Devolve logits com -inf onde não pode amostrar."""
    logits = logits / temperatura
    if top_k is not None and top_k > 0:
        limiar = torch.topk(logits, min(top_k, logits.shape[-1]), dim=-1).values[:, -1:]
        logits = logits.masked_fill(logits < limiar, -torch.inf)
    if top_p is not None and top_p < 1.0:
        ordenados, idx = torch.sort(logits, descending=True, dim=-1)
        acum = ordenados.softmax(-1).cumsum(-1)
        # remove os tokens cuja massa acumulada ANTES deles já passa de top_p
        # (o primeiro token sempre fica)
        remover = (acum - ordenados.softmax(-1)) > top_p
        ordenados = ordenados.masked_fill(remover, -torch.inf)
        logits = torch.full_like(logits, -torch.inf).scatter(-1, idx, ordenados)
    return logits


@torch.no_grad()
def gerar(model, idx, max_new_tokens, context_size, temperatura=0.0, top_k=None, top_p=None,
          eos_id=None):
    """temperatura=0 -> guloso (generate_text_simple do livro). Senão, amostra."""
    model.eval()
    for _ in range(max_new_tokens):
        logits = model(idx[:, -context_size:])[:, -1, :].float()
        if temperatura == 0.0:
            prox = logits.argmax(dim=-1, keepdim=True)
        else:
            probs = filtrar_logits(logits, temperatura, top_k, top_p).softmax(-1)
            prox = torch.multinomial(probs, num_samples=1)
        if eos_id is not None and (prox == eos_id).all():
            break
        idx = torch.cat([idx, prox], dim=1)
    return idx


PROMPTS_FIXOS = ["Nos últimos anos,", "Este trabalho tem como objetivo", "No contexto brasileiro,"]

CONFIGS_DECODIFICACAO = {
    "guloso": dict(temperatura=0.0),
    "T=0.8,top_p=0.9": dict(temperatura=0.8, top_p=0.9),
    "T=1.0,top_k=50": dict(temperatura=1.0, top_k=50),
}


def amostras_fixas(model, tokenizer, device, context_size, max_new_tokens=60, seed=123):
    """Amostras dos 3 prompts fixos, com semente fixa, para cada decodificação."""
    saida = []
    for nome, kw in CONFIGS_DECODIFICACAO.items():
        for prompt in PROMPTS_FIXOS:
            torch.manual_seed(seed)
            idx = torch.tensor([tokenizer.encode(prompt)], device=device)
            out = gerar(model, idx, max_new_tokens, context_size, eos_id=tokenizer.eot_id, **kw)
            saida.append({"decodificacao": nome, "prompt": prompt,
                          "texto": tokenizer.decode(out[0].tolist())})
    return saida
