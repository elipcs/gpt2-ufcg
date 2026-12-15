# GPT-2 do zero em português: modelo denso × Mixture of Experts × RoPE

Estudo experimental sobre o que uma camada Mixture of Experts (MoE) ganha sobre o modelo denso, na mesma
escala e com o mesmo orçamento de tokens. A base é o `GPTModel` dos capítulos 3 a 5 de *Build a Large Language
Model (From Scratch)* (Raschka, 2024) e o laço de treino do Apêndice D do livro (aquecimento linear, decaimento
cosseno e corte da norma do gradiente). Os modelos são treinados do zero, por uma época, em introduções de
trabalhos acadêmicos da UFCG.

Experimentos, todos com 837 passos, lote de 128 × 256 tokens (27,4M tokens) e semente 123:

| Nome | Config | O que muda em relação ao modelo denso |
|---|---|---|
| `t1_vanilla` | `configs/vanilla.json` | nada (GPT-2 do livro, 4 camadas, dimensão 256, contexto 256) |
| `t2_moe_ativos` | `configs/moe_ativos.json` | FFN → MoE com 8 especialistas, top-2, mesmos parâmetros **ativos** |
| `t3_moe_totais` | `configs/moe_totais.json` | FFN → MoE com 8 especialistas, top-2, mesmos parâmetros **totais** |
| `t4_rope` | `configs/rope.json` | embedding posicional aprendido → RoPE |
| `x_moe_ativos_sem_aux` | `configs/moe_ativos_sem_aux.json` | `t2` sem a perda de balanceamento |

## Resultados na validação

| Experimento | Parâm. totais | Ativos/token | Perda | PPL | BPB | tok/s | Memória (GB) | Tempo (min) |
|---|---|---|---|---|---|---|---|---|
| t1_vanilla | 11.414.016 | 11.414.016 | 5,0586 | 157,4 | 1,4591 | 145.752 | 8,85 | 4,5 |
| t2_moe_ativos | 17.733.120 | 11.423.232 | 4,9622 | 142,9 | 1,4313 | 116.781 | 9,49 | 5,6 |
| t3_moe_totais | 11.429.376 | 9.847.296 | 5,1463 | 171,8 | 1,4844 | 127.049 | 9,00 | 4,9 |
| t4_rope | 11.348.480 | 11.348.480 | 4,5405 | 93,7 | 1,3096 | 142.359 | 8,86 | 5,1 |
| x_moe_ativos_sem_aux | 17.733.120 | 11.423.232 | 5,0112 | 150,1 | 1,4454 | 115.985 | 9,50 | 5,6 |

GPU Tesla T4 (Google Colab), PyTorch 2.14.1. tok/s é a mediana depois dos primeiros 10% dos passos; tempo é o
de parede, com compilação e avaliações. Cada configuração rodou uma vez: diferenças abaixo de 0,1 nat não são
conclusivas. Todos os números saem dos arquivos em `runs/` (tabela gerada por `plotar.py` em
`runs/figuras/resultados.md`).

## Como reproduzir

```bash
pip install -r requirements.txt                      # o torch já vem instalado no Colab
export DATA_DIR=corpus CACHE_DIR=cache CKPT_DIR=checkpoints RUNS_DIR=runs

python -m pytest -q tests                            # testes de corretude (CPU, ~30 s)

# benchmark das otimizações de treino (tokens/s e memória antes/depois)
python bench.py --config configs/vanilla.json --set treino.batch_size=64 nome=t1_vanilla_b64
python bench.py --config configs/vanilla.json --set nome=t1_vanilla_b128   # o fp32 do livro não cabe na T4
python bench.py --config configs/moe_ativos.json --so 3_+adamw_fused 4_+compile
python bench.py --config configs/moe_totais.json --so 3_+adamw_fused 4_+compile

# treinos (retomam sozinhos de $CKPT_DIR/<nome>/last.pt se a sessão cair)
python train.py --config configs/vanilla.json
python train.py --config configs/moe_ativos.json
python train.py --config configs/moe_totais.json
python train.py --config configs/rope.json
python train.py --config configs/moe_ativos_sem_aux.json

# análises
python analisar_especialistas.py --ckpt $CKPT_DIR/t2_moe_ativos/final.pt
python analisar_especialistas.py --ckpt $CKPT_DIR/t3_moe_totais/final.pt
python analisar_especialistas.py --ckpt $CKPT_DIR/x_moe_ativos_sem_aux/final.pt
python eval_contexto.py --ckpts $CKPT_DIR/t4_rope/final.pt $CKPT_DIR/t1_vanilla/final.pt
python plotar.py

# BPB de qualquer arquivo de texto com documentos separados por <|endoftext|>
python evaluate.py --ckpt $CKPT_DIR/t1_vanilla/final.pt --texto arquivo.txt
```

No Google Colab, use `notebooks/colab.ipynb`: ele monta o Drive, prepara as pastas e roda os mesmos comandos.

## Dados

O corpus não é distribuído neste repositório. O código espera uma pasta (`DATA_DIR`) com:

- `train.txt` e `val.txt`: documentos separados por `\n<|endoftext|>\n`;
- `val.parquet`: metadados da validação na mesma ordem de `val.txt`, com a coluna `sigla_centro`;
- `tokenizer_16k/tokenizer.json`: BPE em nível de byte (biblioteca `tokenizers`) com 16.000 tokens, em que
  `<|endoftext|>` tem id 0.

O corpus usado reúne a introdução de 23.026 trabalhos acadêmicos de 11 centros da UFCG (treino: 20.722
documentos, 27.451.491 tokens; validação: 1.152 documentos, 1.576.142 tokens). Para testar o código sem ele,
`tests/corpus_sintetico.py` gera uma pasta com a mesma estrutura.

## Estrutura

| Arquivo | Conteúdo |
|---|---|
| `gptpt/modelo.py` | `GPTModel` do livro com atenção SDPA, RoPE, MoE top-k com perda de balanceamento e contagem de parâmetros |
| `gptpt/dados.py` | tokenizador com a interface do `tiktoken`, pré-tokenização, Dataset e sampler com retomada exata |
| `gptpt/treino.py` | laço do Apêndice D, fp16 com `GradScaler`, AdamW fundido, `torch.compile`, checkpoint e logs em CSV |
| `gptpt/avaliacao.py` | perda, perplexidade e BPB; decodificação com temperatura, top-k e top-p |
| `configs/` | `base.json` e um arquivo por experimento que sobrescreve só o que muda |
| `runs/` | logs de treino e avaliação, uso dos especialistas, benchmarks, figuras e hashes |
| `tests/` | 24 testes, entre eles equivalência com o `GPTModel` do pacote do livro e retomada bit a bit |

## Decisões de implementação

1. **Especialistas com GELU.** Cada especialista é a FFN do modelo denso (duas camadas lineares e GELU) com
   dimensão oculta menor, para que a única diferença em relação ao denso seja o roteamento. O exemplo de MoE
   do repositório do livro usa SwiGLU.
2. **Tamanho dos especialistas.** No `t2`, dimensão oculta 512: dois especialistas por token somam a FFN de
   1024 do denso. No `t3`, dimensão 128: os oito somam 1024. As diferenças residuais de parâmetros vêm do
   roteador (4 camadas × 256 × 8) e dos vieses dos especialistas. Embeddings e cabeça de saída são 72% dos
   parâmetros do modelo denso; a FFN, que o MoE substitui, é 18%.
3. **Roteador.** Softmax sobre os 8 especialistas em fp32, top-2 e renormalização dos dois pesos, como no
   Mixtral. Nenhum token é descartado por limite de capacidade.
4. **Perda de balanceamento** do Switch Transformer, generalizada para top-k: `aux = E · Σ f_i · P_i`, em que
   `f_i` é a fração das atribuições e `P_i` a probabilidade média do roteador. Vale 1 com uso uniforme, entra
   com coeficiente 0,01 e é a média entre camadas. Perda, PPL e BPB reportados são só a entropia cruzada.
5. **Learning rate.** Rampa linear de 1e-4 a 1e-3 nos primeiros 5% dos passos e cosseno até 1e-5, com corte
   da norma do gradiente em 1,0 a partir do fim do aquecimento. O mesmo cronograma vale para todos os
   experimentos e não foi ajustado para nenhum deles.
6. **Weight decay** de 0,1 só nos parâmetros com duas ou mais dimensões; vieses e LayerNorm ficam sem decay.
7. **Dropout** de 0,1 em todos os modelos.
8. **BPB.** Os bytes de cada token são o comprimento do token no alfabeto de bytes do BPE, cuja soma é
   exatamente `len(texto.encode("utf-8"))`. A alternativa de decodificar cada token sozinho conta 3 bytes
   para tokens que guardam só parte de um caractere acentuado (`evaluate.py --modo-bytes decodificado`).
9. **SDPA na T4.** O kernel FlashAttention do PyTorch exige GPU sm80 ou superior; na T4 (sm75) o SDPA usa o
   kernel eficiente em memória, como registrado em `runs/ambiente/sdpa_backends.json`.
10. **Vazão.** `tok_s_regime` é a mediana dos intervalos de log depois dos primeiros 10% dos passos;
    `tok_s_medio` é tokens / tempo de treino (inclui compilação, exclui avaliação e checkpoint).

## Onde está cada resultado

| Resultado | Arquivo |
|---|---|
| Benchmark das otimizações | `runs/bench/*.csv`, `runs/figuras/bench_*.md` |
| Curvas de perda | `runs/<nome>/train_log.csv`, `runs/<nome>/eval_log.csv`, `runs/figuras/curvas_loss.png` |
| Resumo de cada treino | `runs/<nome>/summary.json` |
| Uso dos especialistas ao longo do treino | `runs/<nome>/moe_util.csv`, `runs/figuras/utilizacao_*.png` |
| Tokens por especialista, por categoria e por centro | `runs/<nome>/especialistas/`, `runs/figuras/especialistas_resumo.csv` |
| Extrapolação do RoPE (512 e 1024 tokens) | `runs/extrapolacao/` |
| Amostras dos prompts fixos | `runs/<nome>/samples.json` |
| Checagem de vazamento da máscara causal na GPU | `runs/checagens/vazamento_causal_gpu.json` |

## Hashes SHA-256 dos checkpoints finais

Os checkpoints não estão no repositório. [link para a pasta dos checkpoints](https://drive.google.com/drive/folders/1Kadqnv0M1QT8quhnzaSF6AzQtDrGIzpk?usp=drive_link)

| Checkpoint | SHA-256 |
|---|---|
| t1_vanilla/final.pt | `6da5f77316f2db6b474e29d3bda5a0104e2ea1c356de5277a370b9f01c8211fa` |
| t2_moe_ativos/final.pt | `10a5db92bd41f6445b673c6530dd06b96c9344ca982d22b38e05cc1af7c43c9a` |
| t3_moe_totais/final.pt | `c407884f9465c492849a658cf27d0d5faa90107194f5337b7b3270b66f945d4f` |
| t4_rope/final.pt | `612e86c04ba7970282e43cef86b15b2e5f5d3ce321f58cf8383953c283c06013` |
| x_moe_ativos_sem_aux/final.pt | `12c5f7dd06944f32495400bbb8d00953319ecf40e950508a3eea7d51a8383999` |

## Limitações

- Uma rodada por configuração, com a mesma semente; o learning rate não foi ajustado para nenhuma variante.
- As categorias de token em `analisar_especialistas.py` são heurísticas: a expressão regular de citação pega
  `(SILVA, 2020)`, `(SILVA; SOUZA, 2019a)` e `(COSTA et al., 2018, p. 12)`, mas não citações narrativas como
  `Silva (2020)`.
- A análise por centro supõe que `val.parquet` está na ordem dos documentos de `val.txt`; o script confere só o
  número de linhas.
- O benchmark é cumulativo: o ganho de cada otimização depende das anteriores.

## Contexto

Projeto desenvolvido para uma disciplina do Programa de Pós-Graduação em Ciência da Computação da UFCG. O
código e esta documentação foram escritos com assistência de um modelo de linguagem (Claude, Anthropic); os
experimentos foram executados e os resultados conferidos pelo autor.
