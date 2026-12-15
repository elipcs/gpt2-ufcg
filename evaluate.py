"""Recebe um checkpoint e um arquivo de texto e devolve o BPB.

    python evaluate.py --ckpt checkpoints/t1_vanilla/final.pt --texto corpus/val.txt

O texto é tratado como o train.txt/val.txt do corpus: documentos separados por
"\\n<|endoftext|>\\n", cada um tokenizado sozinho e terminado em <|endoftext|>.
Avalia janelas sem sobreposição de `context_length` tokens; os tokens finais que
não completam uma janela ficam de fora, e os bytes são contados só para os
tokens-alvo avaliados.
"""
import argparse
import json
import os

import torch

from gptpt.avaliacao import avaliar
from gptpt.dados import TokenizadorUFCG, criar_dataloader, ler_documentos, tokenizar_documentos
from gptpt.modelo import GPTModel
from gptpt.treino import sha256

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True)
p.add_argument("--texto", required=True)
p.add_argument("--tokenizer", default=os.path.join(os.environ.get("DATA_DIR", "corpus"),
                                                   "tokenizer_16k", "tokenizer.json"))
p.add_argument("--batch-size", type=int, default=64)
p.add_argument("--contexto", type=int, default=None, help="padrão: context_length do treino")
p.add_argument("--modo-bytes", default="exato", choices=["exato", "decodificado"])
p.add_argument("--amp", action="store_true", help="avaliar em fp16 (padrão: fp32)")
a = p.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ck = torch.load(a.ckpt, map_location=device, weights_only=False)
cfg_m = ck["config"]["modelo"]
model = GPTModel(cfg_m).to(device)
model.load_state_dict(ck["model"])

tok = TokenizadorUFCG(a.tokenizer)
ids = tokenizar_documentos(ler_documentos(a.texto), tok)
ctx = a.contexto or cfg_m["context_length"]
loader = criar_dataloader(ids, a.batch_size, ctx, embaralhar=False, drop_last=False, num_workers=0)
r = avaliar(model, loader, tok.bytes_por_token(a.modo_bytes), device, amp=a.amp and device.type == "cuda")
r.update({"ckpt": a.ckpt, "sha256": sha256(a.ckpt), "texto": a.texto, "contexto": ctx,
          "modo_bytes": a.modo_bytes})
print(json.dumps(r, indent=2, ensure_ascii=False))
print(f"BPB = {r['bpb']:.4f}")
