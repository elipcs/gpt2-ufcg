| variante | tok_s | ganho_vs_anterior | ganho_vs_livro | mem_pico_alocada_gb | tempo_aquecimento_s |
|---|---|---|---|---|---|
| 0_livro_fp32 | 40948.1621 | nan | 1.0 | 7.2081 | 19.3441 |
| 1_+amp_fp16 | 73074.8364 | 1.78 | 1.78 | 6.1536 | 10.9406 |
| 2_+sdpa | 85083.7445 | 1.16 | 2.08 | 5.6849 | 9.8635 |
| 3_+adamw_fused | 85177.7041 | 1.0 | 2.08 | 5.6849 | 9.5638 |
| 4_+compile | 144986.9673 | 1.7 | 3.54 | 4.509 | 30.9988 |
