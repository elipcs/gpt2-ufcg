"""Tokenizador, pré-tokenização, Dataset e DataLoader com retomada exata."""
import glob
import os
import shutil
import subprocess
import zipfile

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

SEP = "\n<|endoftext|>\n"   # separador de documentos nos .txt do corpus
# ID de um arquivo corpus.zip no Google Drive (opcional). O corpus não é distribuído
# com este repositório; defina CORPUS_DRIVE_ID se tiver acesso a uma cópia no Drive.
ID_DRIVE_CORPUS = os.environ.get("CORPUS_DRIVE_ID", "")


# ---------------------------------------------------------------------------
# Corpus
# ---------------------------------------------------------------------------
def localizar_corpus(destino="corpus", baixar=True):
    """Procura o corpus no Kaggle ou numa pasta local; se não achar, baixa do Drive (CORPUS_DRIVE_ID)."""
    achados = glob.glob("/kaggle/input/**/train.txt", recursive=True)
    if achados:
        return os.path.dirname(achados[0])
    for pasta in [destino, "corpus", "/content/corpus"]:
        if os.path.exists(os.path.join(pasta, "train.txt")):
            return pasta
    if not baixar or not ID_DRIVE_CORPUS:
        raise FileNotFoundError("Corpus não encontrado. Coloque train.txt, val.txt e tokenizer_16k/ "
                                "numa pasta e passe o caminho, ou defina CORPUS_DRIVE_ID.")
    if os.path.exists("corpus.zip"):
        os.remove("corpus.zip")
    if os.path.exists(destino):
        shutil.rmtree(destino)
    subprocess.run("pip install -q gdown", shell=True, check=True)
    subprocess.run(f"gdown --id {ID_DRIVE_CORPUS} -O corpus.zip", shell=True, check=True)
    with zipfile.ZipFile("corpus.zip") as z:
        z.extractall(destino)
    if os.path.exists(os.path.join(destino, "train.txt")):
        return destino
    raise FileNotFoundError("Download do corpus falhou.")


def ler_documentos(caminho_txt):
    with open(caminho_txt, encoding="utf-8") as f:
        return [d for d in f.read().split(SEP) if d.strip()]


# ---------------------------------------------------------------------------
# Tokenizador com a interface do tiktoken usada no livro
# ---------------------------------------------------------------------------
class TokenizadorUFCG:
    def __init__(self, caminho):
        from tokenizers import Tokenizer
        self.caminho = caminho
        self.tok = Tokenizer.from_file(caminho)
        self.eot_id = self.tok.token_to_id("<|endoftext|>")
        self.n_vocab = self.tok.get_vocab_size()

    def encode(self, texto, allowed_special=None):
        return self.tok.encode(texto).ids

    def encode_batch(self, textos):
        return [e.ids for e in self.tok.encode_batch(textos)]

    def decode(self, ids):
        return self.tok.decode(list(ids), skip_special_tokens=False)

    def bytes_por_token(self, modo="exato"):
        """Número de bytes UTF-8 que cada token representa.

        modo="decodificado": len(decode([i]).encode()), decodificando cada token sozinho.
            Um token que guarda só parte de um caractere multibyte (comum com
            acentos em BPE de byte) decodifica para U+FFFD e conta 3 bytes.
        modo="exato": no BPE em nível de byte cada caractere da string do token
            no vocabulário corresponde a exatamente um byte, então len(token)
            é o número real de bytes. A soma sobre um texto dá len(texto.encode()).
        Nos dois modos o <|endoftext|> conta 1 byte (o separador de documentos).
        """
        n = self.n_vocab
        if modo == "decodificado":
            b = [len(self.decode([i]).encode("utf-8")) for i in range(n)]
        elif modo == "exato":
            if "ByteLevel" not in str(self.tok.decoder):
                raise ValueError("modo 'exato' supõe decodificador ByteLevel; use modo='decodificado'.")
            b = [len(self.tok.id_to_token(i)) for i in range(n)]
        else:
            raise ValueError(modo)
        b = torch.tensor(b, dtype=torch.long)
        b[self.eot_id] = 1
        return b


# ---------------------------------------------------------------------------
# Pré-tokenização (uma vez, com cache em disco)
# ---------------------------------------------------------------------------
def tokenizar_documentos(docs, tokenizer, tamanho_lote=1000):
    """Cada documento é codificado separadamente e recebe <|endoftext|> no fim."""
    pedacos = []
    for i in range(0, len(docs), tamanho_lote):
        for ids in tokenizer.encode_batch(docs[i:i + tamanho_lote]):
            pedacos.append(np.asarray(ids + [tokenizer.eot_id], dtype=np.uint16))
    return np.concatenate(pedacos)


def pre_tokenizar(data_dir, cache_dir, nome, tokenizer):
    assert tokenizer.n_vocab <= 65535, "ids precisam caber em uint16"
    os.makedirs(cache_dir, exist_ok=True)
    destino = os.path.join(cache_dir, f"{nome}_ids.npy")
    if os.path.exists(destino):
        return np.load(destino)
    tokens = tokenizar_documentos(ler_documentos(os.path.join(data_dir, f"{nome}.txt")), tokenizer)
    np.save(destino, tokens)
    return tokens


# ---------------------------------------------------------------------------
# Dataset (janelas do GPTDatasetV1, recortadas sob demanda)
# ---------------------------------------------------------------------------
class GPTDatasetTokens(Dataset):
    """Mesmas janelas do GPTDatasetV1 do livro (cap. 2), recortadas sob demanda."""
    def __init__(self, token_ids, max_length, stride):
        self.ids = torch.from_numpy(np.asarray(token_ids).astype(np.int64))
        self.max_length, self.stride = max_length, stride
        self.n = len(range(0, len(token_ids) - max_length, stride))

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        i = idx * self.stride
        return self.ids[i:i + self.max_length], self.ids[i + 1:i + self.max_length + 1]


class SamplerRetomavel(Sampler):
    """Embaralhamento reprodutível por época, podendo começar no meio dela.

    A permutação da época é recalculada com a mesma semente e fatiada a partir
    do lote em que o treino parou, sem carregar os lotes já vistos.
    """
    def __init__(self, n, seed, epoca, inicio=0, embaralhar=True):
        self.n, self.seed, self.epoca, self.inicio, self.embaralhar = n, seed, epoca, inicio, embaralhar

    def ordem(self):
        if not self.embaralhar:
            return torch.arange(self.n)
        g = torch.Generator().manual_seed(self.seed + self.epoca)
        return torch.randperm(self.n, generator=g)

    def __iter__(self):
        return iter(self.ordem()[self.inicio:].tolist())

    def __len__(self):
        return self.n - self.inicio


def criar_dataloader(token_ids, batch_size, context_length, embaralhar=True, seed=123,
                     epoca=0, lote_inicial=0, drop_last=True, num_workers=2, pin_memory=None):
    """stride = context_length: janelas sem sobreposição, cada token visto uma vez por época."""
    ds = GPTDatasetTokens(token_ids, context_length, context_length)
    sampler = SamplerRetomavel(len(ds), seed, epoca, lote_inicial * batch_size, embaralhar)
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()
    # generator próprio: sem ele, cada iter(DataLoader) consome o RNG global do
    # PyTorch (para semear workers), e o dropout depois de uma retomada sairia diferente.
    return DataLoader(ds, batch_size=batch_size, sampler=sampler, drop_last=drop_last,
                      num_workers=num_workers, pin_memory=pin_memory,
                      generator=torch.Generator().manual_seed(seed + epoca))


def lotes_por_epoca(n_tokens, batch_size, context_length):
    n_janelas = len(range(0, n_tokens - context_length, context_length))
    return n_janelas // batch_size
