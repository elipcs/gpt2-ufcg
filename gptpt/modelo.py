"""GPT-2 do livro (caps. 3-4) com três extensões controladas por configuração:

- attn_impl: "livro" (atenção explícita com máscara, cap. 3) ou "sdpa"
  (torch.nn.functional.scaled_dot_product_attention, que usa FlashAttention
  ou memory-efficient attention quando a GPU permite);
- pos_emb: "aprendido" (embedding posicional absoluto do livro) ou "rope";
- n_experts > 0: troca o FeedForward por uma camada MoE top-k com loss
  auxiliar de balanceamento no estilo Switch Transformer.

Com attn_impl="livro", pos_emb="aprendido" e n_experts=0 o modelo é o
GPTModel do livro, com os mesmos parâmetros e o mesmo cálculo.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Peças do cap. 4 (iguais ao livro)
# ---------------------------------------------------------------------------
class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        return self.scale * (x - mean) / torch.sqrt(var + self.eps) + self.shift


class GELU(nn.Module):
    """Aproximação tanh do livro. math.sqrt no lugar de torch.sqrt(torch.tensor(...)):
    mesmo valor, sem criar um tensor a cada chamada."""
    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x.pow(3))))


class FeedForward(nn.Module):
    def __init__(self, emb_dim, hidden_dim):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            GELU(),
            nn.Linear(hidden_dim, emb_dim),
        )

    def forward(self, x):
        return self.layers(x)


# ---------------------------------------------------------------------------
# RoPE (Su et al., 2021), na forma "metade/metade" usada no Llama do repositório
# ---------------------------------------------------------------------------
def rope_cos_sin(max_len, head_dim, base=10_000.0):
    assert head_dim % 2 == 0, "head_dim precisa ser par para o RoPE"
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    pos = torch.arange(max_len, dtype=torch.float32)
    ang = torch.outer(pos, inv_freq)            # (max_len, head_dim/2)
    ang = torch.cat([ang, ang], dim=-1)         # (max_len, head_dim)
    return ang.cos(), ang.sin()


def aplicar_rope(x, cos, sin):
    # x: (b, n_heads, T, head_dim); cos/sin: (T, head_dim)
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    girado = torch.cat([-x2, x1], dim=-1)
    return (x * cos + girado * sin).to(x.dtype)


# ---------------------------------------------------------------------------
# Atenção multi-cabeça (cap. 3) com opção de SDPA e de RoPE
# ---------------------------------------------------------------------------
class MultiHeadAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg["emb_dim"]
        assert d % cfg["n_heads"] == 0
        self.n_heads = cfg["n_heads"]
        self.head_dim = d // cfg["n_heads"]
        self.impl = cfg.get("attn_impl", "livro")
        self.usa_rope = cfg.get("pos_emb", "aprendido") == "rope"
        self.p_drop = cfg["drop_rate"]

        self.W_query = nn.Linear(d, d, bias=cfg["qkv_bias"])
        self.W_key = nn.Linear(d, d, bias=cfg["qkv_bias"])
        self.W_value = nn.Linear(d, d, bias=cfg["qkv_bias"])
        self.out_proj = nn.Linear(d, d)
        self.dropout = nn.Dropout(cfg["drop_rate"])

        # persistent=False: buffers não entram no state_dict, então um checkpoint
        # treinado com uma implementação carrega na outra.
        if self.impl == "livro":
            ctx = cfg["context_length"]
            self.register_buffer("mask", torch.triu(torch.ones(ctx, ctx), diagonal=1).bool(),
                                 persistent=False)
        if self.usa_rope:
            cos, sin = rope_cos_sin(cfg.get("rope_max_len", 4096), self.head_dim,
                                    cfg.get("rope_base", 10_000.0))
            self.register_buffer("cos", cos, persistent=False)
            self.register_buffer("sin", sin, persistent=False)

    def forward(self, x):
        b, T, d = x.shape
        q = self.W_query(x).view(b, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.W_key(x).view(b, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.W_value(x).view(b, T, self.n_heads, self.head_dim).transpose(1, 2)

        if self.usa_rope:
            # RoPE gira Q e K conforme a posição; o produto q·k passa a depender só
            # da distância relativa. V não é girado: ele não entra no produto escalar.
            cos, sin = self.cos[:T], self.sin[:T]
            q, k = aplicar_rope(q, cos, sin), aplicar_rope(k, cos, sin)

        if self.impl == "sdpa":
            ctx = F.scaled_dot_product_attention(
                q, k, v, dropout_p=self.p_drop if self.training else 0.0, is_causal=True)
        else:
            scores = q @ k.transpose(2, 3)
            if T > self.mask.shape[0]:  # avaliação em contexto maior que o de treino
                mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)
            else:
                mask = self.mask[:T, :T]
            scores = scores.masked_fill(mask, -torch.inf)
            pesos = torch.softmax(scores / self.head_dim ** 0.5, dim=-1)
            ctx = self.dropout(pesos) @ v

        ctx = ctx.transpose(1, 2).contiguous().view(b, T, d)
        return self.out_proj(ctx)


# ---------------------------------------------------------------------------
# Mixture of Experts: roteamento top-k + loss de balanceamento (Switch)
# ---------------------------------------------------------------------------
class MoEFeedForward(nn.Module):
    """Cada especialista é um FeedForward igual ao do vanilla (GELU), só que com
    dimensão oculta `expert_hidden`. Assim a única mudança em relação ao denso é
    o roteamento, e não o tipo de FFN (o exemplo do repositório usa SwiGLU).

    Roteador: softmax sobre os E especialistas, escolhe os k maiores e
    renormaliza os k pesos para somarem 1 (como no Mixtral/Qwen3-MoE).

    Loss auxiliar (Fedus et al., 2022, eq. 4, generalizada para top-k):
        aux = E * sum_i f_i * P_i
    f_i = fração das N*k atribuições que foram para o especialista i (não diferenciável)
    P_i = probabilidade média que o roteador dá ao especialista i (diferenciável)
    Vale 1,0 com balanceamento perfeito e cresce quando poucos especialistas
    concentram tokens e probabilidade.
    """
    def __init__(self, emb_dim, expert_hidden, n_experts, top_k):
        super().__init__()
        self.n_experts, self.top_k = n_experts, top_k
        self.router = nn.Linear(emb_dim, n_experts, bias=False)
        self.experts = nn.ModuleList(FeedForward(emb_dim, expert_hidden) for _ in range(n_experts))
        self.registrar_rotas = False   # usado na análise: guarda o top-k de cada token
        self.ultimas_rotas = None

    def forward(self, x):
        b, T, d = x.shape
        xf = x.reshape(-1, d)                                   # (N, d)
        probs = self.router(xf).float().softmax(dim=-1)         # (N, E), roteador em fp32
        topk_p, topk_i = probs.topk(self.top_k, dim=-1)         # (N, k)
        topk_p = topk_p / topk_p.sum(dim=-1, keepdim=True)

        out = torch.zeros_like(xf)
        for e, especialista in enumerate(self.experts):
            # tokens (linhas) que escolheram e, e em qual das k posições
            tok, slot = torch.where(topk_i == e)
            y = especialista(xf[tok])
            out.index_add_(0, tok, (y * topk_p[tok, slot].unsqueeze(-1)).to(out.dtype))

        contagem = torch.bincount(topk_i.flatten(), minlength=self.n_experts).float()  # (E,)
        f = contagem / topk_i.numel()
        P = probs.mean(dim=0)
        aux = self.n_experts * (f * P).sum()

        if self.registrar_rotas:
            self.ultimas_rotas = topk_i.view(b, T, self.top_k).detach()
        return out.view(b, T, d), aux, contagem.detach()


# ---------------------------------------------------------------------------
# Bloco e modelo
# ---------------------------------------------------------------------------
class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg["emb_dim"]
        self.att = MultiHeadAttention(cfg)
        if cfg.get("n_experts", 0) > 0:
            self.ff = MoEFeedForward(d, cfg["expert_hidden"], cfg["n_experts"], cfg["top_k"])
        else:
            self.ff = FeedForward(d, cfg.get("ff_hidden", 4 * d))
        self.norm1 = LayerNorm(d)
        self.norm2 = LayerNorm(d)
        self.drop_resid = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        x = x + self.drop_resid(self.att(self.norm1(x)))
        h = self.ff(self.norm2(x))
        if isinstance(h, tuple):          # MoE devolve (saída, aux, contagem)
            h, aux, contagem = h
        else:
            aux, contagem = None, None
        x = x + self.drop_resid(h)
        return x, aux, contagem


class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = dict(cfg)
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.usa_pos_aprendido = cfg.get("pos_emb", "aprendido") == "aprendido"
        if self.usa_pos_aprendido:
            self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])
        # ModuleList (e não Sequential) porque cada bloco devolve também aux e contagem
        self.trf_blocks = nn.ModuleList(TransformerBlock(cfg) for _ in range(cfg["n_layers"]))
        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, in_idx, return_aux=False):
        b, T = in_idx.shape
        x = self.tok_emb(in_idx)
        if self.usa_pos_aprendido:
            if T > self.cfg["context_length"]:
                raise ValueError(f"Embedding posicional aprendido só cobre "
                                 f"{self.cfg['context_length']} posições; recebeu {T}.")
            x = x + self.pos_emb(torch.arange(T, device=in_idx.device))
        x = self.drop_emb(x)

        auxs, contagens = [], []
        for bloco in self.trf_blocks:
            x, aux, cont = bloco(x)
            if aux is not None:
                auxs.append(aux)
                contagens.append(cont)
        logits = self.out_head(self.final_norm(x))
        if not return_aux:
            return logits
        # média entre camadas: o coeficiente da aux não depende da profundidade
        aux_total = torch.stack(auxs).mean() if auxs else logits.new_zeros(())
        contagens = torch.stack(contagens) if contagens else None   # (n_camadas_moe, E)
        return logits, aux_total, contagens


# ---------------------------------------------------------------------------
# Contagem de parâmetros
# ---------------------------------------------------------------------------
def contar_parametros(model):
    """Totais e ativos por token. Num MoE, só k dos E especialistas de cada
    camada processam um token; os outros E-k contam no total, não nos ativos."""
    model = getattr(model, "_orig_mod", model)
    total = sum(p.numel() for p in model.parameters())
    inativos = 0
    for m in model.modules():
        if isinstance(m, MoEFeedForward):
            por_especialista = sum(p.numel() for p in m.experts[0].parameters())
            inativos += (m.n_experts - m.top_k) * por_especialista
    embed = model.tok_emb.weight.numel() + (model.pos_emb.weight.numel() if model.usa_pos_aprendido else 0)
    ffn = sum(p.numel() for blk in model.trf_blocks for p in blk.ff.parameters())
    return {
        "total": total,
        "ativos_por_token": total - inativos,
        "embeddings": embed,
        "cabeca_saida": model.out_head.weight.numel(),
        "ffn_total": ffn,
        "ffn_ativos": ffn - inativos,
        "nao_embedding": total - embed - model.out_head.weight.numel(),
    }
