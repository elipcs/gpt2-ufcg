"""Treina um experimento. Retoma sozinho de <ckpt-dir>/<nome>/last.pt se existir.

Exemplo (um comando por experimento):
    python train.py --config configs/vanilla.json
Pastas vêm de variáveis de ambiente (ou argumentos):
    DATA_DIR  corpus descompactado (train.txt, val.txt, tokenizer_16k/)
    CACHE_DIR onde salvar train_ids.npy / val_ids.npy
    CKPT_DIR  checkpoints (no Colab, uma pasta do Google Drive)
    RUNS_DIR  logs CSV/JSON (versionar no git)
"""
import argparse
import os

from gptpt.treino import carregar_config, treinar

p = argparse.ArgumentParser()
p.add_argument("--config", required=True)
p.add_argument("--set", nargs="*", default=[], help="sobrescritas, ex.: treino.batch_size=64")
p.add_argument("--data-dir", default=os.environ.get("DATA_DIR", "corpus"))
p.add_argument("--cache-dir", default=os.environ.get("CACHE_DIR", "cache"))
p.add_argument("--ckpt-dir", default=os.environ.get("CKPT_DIR", "checkpoints"))
p.add_argument("--runs-dir", default=os.environ.get("RUNS_DIR", "runs"))
p.add_argument("--max-passos", type=int, default=None, help="só para testes rápidos")
p.add_argument("--nome", default=None, help="sobrescreve o nome do experimento")
p.add_argument("--sem-retomar", action="store_true")
p.add_argument("--num-workers", type=int, default=2)
a = p.parse_args()

cfg = carregar_config(a.config, a.set)
if a.nome:
    cfg["nome"] = a.nome
nome = cfg["nome"]
treinar(cfg, a.data_dir, a.cache_dir,
        run_dir=os.path.join(a.runs_dir, nome), ckpt_dir=os.path.join(a.ckpt_dir, nome),
        max_passos=a.max_passos, retomar=not a.sem_retomar, num_workers=a.num_workers)
