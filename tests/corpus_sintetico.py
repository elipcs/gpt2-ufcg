"""Gera um corpus falso com a mesma estrutura do pacote do corpus real
(train.txt, val.txt, val.parquet, tokenizer_16k/tokenizer.json) para testar o
código sem GPU e sem o corpus real. O vocabulário é pequeno (padrão 1000)."""
import os
import random
import sys

PALAVRAS = ("trabalho objetivo análise pesquisa sistema educação saúde engenharia direito "
            "dados resultados método estudo processo desenvolvimento avaliação ensino água "
            "solo estrutura projeto modelo programação aprendizagem paciente tratamento lei "
            "a o de da do em no na para com que se como uma um os as é são foi ser").split()
CENTROS = ["CEEI", "CCBS", "CCJS", "CH", "CTRN"]


def frase(rng):
    ws = [rng.choice(PALAVRAS) for _ in range(rng.randint(6, 18))]
    if rng.random() < 0.3:
        ws.append(f"({rng.choice(['SILVA', 'SOUZA', 'COSTA'])}, {rng.randint(1990, 2023)})")
    if rng.random() < 0.3:
        ws.append(str(rng.randint(1, 500)))
    return " ".join(ws).capitalize() + rng.choice([".", ";", ","])


def gerar(destino, n_train=400, n_val=60, vocab=1000, seed=0):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    rng = random.Random(seed)
    os.makedirs(os.path.join(destino, "tokenizer_16k"), exist_ok=True)
    sep = "\n<|endoftext|>\n"
    docs = {n: [" ".join(frase(rng) for _ in range(rng.randint(5, 25))) for _ in range(k)]
            for n, k in (("train", n_train), ("val", n_val))}
    for n, ds in docs.items():
        with open(os.path.join(destino, f"{n}.txt"), "w", encoding="utf-8") as f:
            f.write(sep.join(ds))
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=vocab, special_tokens=["<|endoftext|>"],
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train([os.path.join(destino, "train.txt")], tr)
    tok.save(os.path.join(destino, "tokenizer_16k", "tokenizer.json"))
    try:
        import pandas as pd
        pd.DataFrame({"sigla_centro": [rng.choice(CENTROS) for _ in docs["val"]]}).to_parquet(
            os.path.join(destino, "val.parquet"))
    except ImportError:
        pass
    return tok.get_vocab_size()


if __name__ == "__main__":
    print("vocab:", gerar(sys.argv[1] if len(sys.argv) > 1 else "corpus_sintetico"))
