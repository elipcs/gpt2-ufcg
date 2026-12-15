"""Testes de corretude (rodam em CPU em ~1 min):  python -m pytest -q tests"""
import json
import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gptpt.avaliacao import filtrar_logits  # noqa: E402
from gptpt.dados import GPTDatasetTokens, SamplerRetomavel, TokenizadorUFCG  # noqa: E402
from gptpt.modelo import GPTModel, MoEFeedForward, aplicar_rope, contar_parametros, rope_cos_sin  # noqa: E402
from gptpt.treino import carregar_config, treinar  # noqa: E402

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = lambda nome: carregar_config(os.path.join(RAIZ, "configs", nome))  # noqa: E731


def pequeno(cfg, **kw):
    m = dict(cfg["modelo"], vocab_size=500, context_length=32, emb_dim=64, n_heads=4, n_layers=2,
             ff_hidden=256, drop_rate=0.0)
    if m.get("n_experts", 0):
        m["expert_hidden"] = 256 // m["top_k"] if "ativos" in cfg["nome"] else 256 // m["n_experts"]
    m.update(kw)
    return m


# ---------------------------------------------------------------------------
# Modelo
# ---------------------------------------------------------------------------
def test_contagem_parametros_base():
    """Contagens de parâmetros da configuração base (ver tabela do README)."""
    v = contar_parametros(GPTModel(CFG("vanilla.json")["modelo"]))
    assert v["total"] == 11_414_016
    assert v["total"] - v["cabeca_saida"] == 7_318_016    # "~7M com weight tying"
    at = contar_parametros(GPTModel(CFG("moe_ativos.json")["modelo"]))
    to = contar_parametros(GPTModel(CFG("moe_totais.json")["modelo"]))
    rope = contar_parametros(GPTModel(CFG("rope.json")["modelo"]))
    # MoE (ativos): ativos/token iguais ao vanilla, a menos do roteador (4 camadas x 256 x 8) e vieses
    assert abs(at["ativos_por_token"] - v["total"]) / v["total"] < 0.002
    assert at["total"] > 1.5 * v["total"]
    # MoE (totais): totais iguais ao vanilla, a menos do roteador e vieses
    assert abs(to["total"] - v["total"]) / v["total"] < 0.002
    assert to["ffn_ativos"] < 0.3 * to["ffn_total"]
    assert v["total"] - rope["total"] == 256 * 256       # sem pos_emb
    print(json.dumps({"vanilla": v, "moe_ativos": at, "moe_totais": to, "rope": rope}, indent=1))


def test_igual_ao_livro():
    """Com attn_impl='livro' o modelo dá os mesmos logits do GPTModel do pacote do livro."""
    livro = pytest.importorskip("llms_from_scratch.ch04")
    cfg = pequeno(CFG("vanilla.json"), attn_impl="livro")
    ref = livro.GPTModel({k: cfg[k] for k in ["vocab_size", "context_length", "emb_dim", "n_heads",
                                               "n_layers", "drop_rate", "qkv_bias"]}).eval()
    nosso = GPTModel(cfg).eval()
    sd = {k: v for k, v in ref.state_dict().items() if not k.endswith(".mask")}
    nosso.load_state_dict(sd, strict=True)
    x = torch.randint(0, cfg["vocab_size"], (2, cfg["context_length"]))
    torch.testing.assert_close(nosso(x), ref(x))


def test_sdpa_igual_livro():
    cfg = pequeno(CFG("vanilla.json"))
    torch.manual_seed(0)
    a = GPTModel(dict(cfg, attn_impl="livro")).eval()
    b = GPTModel(dict(cfg, attn_impl="sdpa")).eval()
    b.load_state_dict(a.state_dict())
    x = torch.randint(0, cfg["vocab_size"], (2, cfg["context_length"]))
    torch.testing.assert_close(a(x), b(x), atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("arq", ["vanilla.json", "moe_ativos.json", "moe_totais.json", "rope.json"])
@pytest.mark.parametrize("impl", ["livro", "sdpa"])
def test_mascara_causal(arq, impl):
    """Mudar tokens futuros não muda os logits das posições anteriores."""
    cfg = pequeno(CFG(arq), attn_impl=impl)
    torch.manual_seed(0)
    model = GPTModel(cfg).eval()
    x = torch.randint(0, cfg["vocab_size"], (1, cfg["context_length"]))
    x2 = x.clone()
    x2[0, 20:] = torch.randint(0, cfg["vocab_size"], (cfg["context_length"] - 20,))
    l1, l2 = model(x), model(x2)
    torch.testing.assert_close(l1[:, :20], l2[:, :20])
    assert not torch.allclose(l1[:, 20:], l2[:, 20:])


def test_shapes_e_aux():
    cfg = pequeno(CFG("moe_ativos.json"))
    model = GPTModel(cfg)
    x = torch.randint(0, cfg["vocab_size"], (3, cfg["context_length"]))
    logits, aux, cont = model(x, return_aux=True)
    assert logits.shape == (3, cfg["context_length"], cfg["vocab_size"])
    assert cont.shape == (cfg["n_layers"], cfg["n_experts"])
    assert cont.sum(1).eq(3 * cfg["context_length"] * cfg["top_k"]).all()  # k rotas por token
    assert aux.item() >= 0.99   # mínimo teórico = 1 (balanceamento perfeito)


def test_moe_contra_calculo_manual():
    torch.manual_seed(0)
    moe = MoEFeedForward(16, 32, n_experts=4, top_k=2).eval()
    x = torch.randn(1, 5, 16)
    out, aux, _ = moe(x)
    for t in range(5):
        p = moe.router(x[0, t]).softmax(-1)
        pk, ik = p.topk(2)
        pk = pk / pk.sum()
        esperado = sum(pk[j] * moe.experts[ik[j]](x[0, t]) for j in range(2))
        torch.testing.assert_close(out[0, t], esperado, atol=1e-5, rtol=1e-4)


def test_aux_uniforme_vale_um():
    moe = MoEFeedForward(8, 16, n_experts=4, top_k=2)
    torch.nn.init.zeros_(moe.router.weight)   # roteador uniforme
    _, aux, _ = moe(torch.randn(2, 10, 8))
    assert abs(aux.item() - 1.0) < 1e-6


def test_moe_recebe_gradiente_no_roteador():
    cfg = pequeno(CFG("moe_ativos.json"))
    model = GPTModel(cfg)
    x = torch.randint(0, cfg["vocab_size"], (2, cfg["context_length"]))
    logits, aux, _ = model(x, return_aux=True)
    (logits.mean() + aux).backward()
    for blk in model.trf_blocks:
        assert blk.ff.router.weight.grad is not None and blk.ff.router.weight.grad.abs().sum() > 0


def test_rope_depende_so_da_distancia():
    cos, sin = rope_cos_sin(64, 16)
    q, k = torch.randn(16), torch.randn(16)

    def produto(m, n):
        qm = aplicar_rope(q.view(1, 1, 1, 16).expand(1, 1, 64, 16), cos, sin)[0, 0, m]
        kn = aplicar_rope(k.view(1, 1, 1, 16).expand(1, 1, 64, 16), cos, sin)[0, 0, n]
        return (qm * kn).sum()

    torch.testing.assert_close(produto(10, 3), produto(40, 33))
    torch.testing.assert_close(produto(5, 5), produto(60, 60))


def test_rope_aceita_contexto_maior_e_vanilla_recusa():
    cfg_r = pequeno(CFG("rope.json"))
    cfg_v = pequeno(CFG("vanilla.json"))
    x = torch.randint(0, 500, (1, 4 * cfg_r["context_length"]))
    for impl in ("livro", "sdpa"):
        assert GPTModel(dict(cfg_r, attn_impl=impl)).eval()(x).shape[1] == x.shape[1]
    with pytest.raises(ValueError):
        GPTModel(cfg_v)(x)


# ---------------------------------------------------------------------------
# Decodificação
# ---------------------------------------------------------------------------
def test_top_k_top_p():
    logits = torch.log(torch.tensor([[0.5, 0.3, 0.15, 0.05]]))
    assert torch.isfinite(filtrar_logits(logits, top_k=2)).sum() == 2
    # top_p=0.7: 0.5 sozinho não chega a 0.7, então entra também o 0.3
    assert torch.isfinite(filtrar_logits(logits, top_p=0.7)).tolist() == [[True, True, False, False]]
    assert torch.isfinite(filtrar_logits(logits, top_p=0.1)).sum() == 1   # o mais provável sempre fica


# ---------------------------------------------------------------------------
# Dados, tokenizador, treino e retomada (corpus sintético)
# ---------------------------------------------------------------------------
@pytest.fixture(scope="session")
def corpus(tmp_path_factory):
    from corpus_sintetico import gerar
    d = str(tmp_path_factory.mktemp("corpus"))
    vocab = gerar(d)
    return d, vocab


def test_bytes_exatos(corpus):
    d, _ = corpus
    tok = TokenizadorUFCG(os.path.join(d, "tokenizer_16k", "tokenizer.json"))
    s = "Análise da educação à luz (SILVA, 2020) dá-lo, ção e não"
    assert tok.bytes_por_token("exato")[tok.encode(s)].sum().item() == len(s.encode("utf-8"))


def test_sampler_retomavel():
    a = list(SamplerRetomavel(100, seed=1, epoca=3))
    b = list(SamplerRetomavel(100, seed=1, epoca=3, inicio=40))
    assert a[40:] == b and sorted(a) == list(range(100))
    assert a != list(SamplerRetomavel(100, seed=1, epoca=4))


def test_dataset_alvo_deslocado():
    ds = GPTDatasetTokens(np.arange(100, dtype=np.uint16), 10, 10)
    x, y = ds[3]
    assert x.tolist() == list(range(30, 40)) and y.tolist() == list(range(31, 41))


def _cfg_teste(corpus, arq):
    d, vocab = corpus
    cfg = CFG(arq)
    cfg["modelo"] = pequeno(cfg, vocab_size=vocab, drop_rate=0.1)
    cfg["treino"].update(batch_size=8, log_every=2, ckpt_every=3, compile=False)
    return cfg


@pytest.mark.parametrize("arq", ["vanilla.json", "moe_ativos.json"])
def test_retomada_exata(corpus, tmp_path, arq):
    """Treinar 8 passos direto == treinar 5, 'cair', e retomar até 8 (pesos idênticos)."""
    d, _ = corpus
    cfg = _cfg_teste(corpus, arq)
    kw = dict(data_dir=d, cache_dir=str(tmp_path / "cache"), num_workers=0, verbose=False, amostras=False)
    treinar(cfg, run_dir=str(tmp_path / "r1"), ckpt_dir=str(tmp_path / "c1"), max_passos=8, **kw)
    direto = torch.load(tmp_path / "c1" / "final.pt", weights_only=False)["model"]

    # sessão que "cai" depois do checkpoint do passo 3: simulada treinando com
    # total=8 mas interrompendo via exceção no passo 5
    import gptpt.treino as T
    original = T.passo_treino
    chamadas = {"n": 0}

    def com_queda(*a, **k):
        chamadas["n"] += 1
        if chamadas["n"] > 5:
            raise KeyboardInterrupt
        return original(*a, **k)

    T.passo_treino = com_queda
    try:
        with pytest.raises(KeyboardInterrupt):
            treinar(cfg, run_dir=str(tmp_path / "r2"), ckpt_dir=str(tmp_path / "c2"), max_passos=8, **kw)
    finally:
        T.passo_treino = original
    assert torch.load(tmp_path / "c2" / "last.pt", weights_only=False)["passo"] == 3
    treinar(cfg, run_dir=str(tmp_path / "r2"), ckpt_dir=str(tmp_path / "c2"), max_passos=8, **kw)
    retomado = torch.load(tmp_path / "c2" / "final.pt", weights_only=False)["model"]
    for k in direto:
        torch.testing.assert_close(direto[k], retomado[k], rtol=0, atol=0)
    # o log de treino não tem passos duplicados depois da retomada
    import pandas as pd
    log = pd.read_csv(tmp_path / "r2" / "train_log.csv")
    assert log["passo"].is_unique and log["passo"].max() == 8


def test_evaluate_cli(corpus, tmp_path):
    d, _ = corpus
    cfg = _cfg_teste(corpus, "rope.json")
    treinar(cfg, d, str(tmp_path / "cache"), str(tmp_path / "r"), str(tmp_path / "c"), max_passos=4,
            num_workers=0, verbose=False)
    import subprocess
    out = subprocess.run([sys.executable, os.path.join(RAIZ, "evaluate.py"), "--ckpt",
                          str(tmp_path / "c" / "final.pt"), "--texto", os.path.join(d, "val.txt"),
                          "--tokenizer", os.path.join(d, "tokenizer_16k", "tokenizer.json")],
                         capture_output=True, text=True, cwd=RAIZ)
    assert out.returncode == 0, out.stderr
    bpb = float(out.stdout.strip().split("=")[-1])
    resumo = json.load(open(tmp_path / "r" / "summary.json"))
    assert math.isclose(bpb, resumo["val_bpb"], rel_tol=1e-3)
