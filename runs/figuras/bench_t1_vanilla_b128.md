| variante | tok_s | ganho_vs_anterior | ganho_vs_livro | mem_pico_alocada_gb | tempo_aquecimento_s |
|---|---|---|---|---|---|
| 0_livro_fp32 | OOM | nan | nan | OOM | nan |
| 1_+amp_fp16 | 74549.5710 | nan | nan | 12.1351 | 20.9592 |
| 2_+sdpa | 85074.1002 | 1.14 | nan | 11.1978 | 18.8312 |
| 3_+adamw_fused | 85844.9102 | 1.01 | nan | 11.1978 | 19.0261 |
| 4_+compile | 136859.7929 | 1.59 | nan | 8.8494 | 40.9173 |
