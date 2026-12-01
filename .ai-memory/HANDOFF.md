# Handoff — crate `packed/` (colunas comprimidas)
> Último agente: claude@2026-11-30
- Meta: controles justos no `packed_bench` -> feito (braços `a2`, `b3`), run3 completo em `docs/results/packed-run3.{txt,csv}`.
- Branch: `feat/packed-fair-controls` (PR aberto a partir do main).
- Resultado run3 (load ~9): regra pré-registrada passa (b2/c min 21,05; a/c min 6,42). a2/c min 5,32, b3/c min 16,97 (largura <=16) — mais fracos que a revisão (3,8x / 7,5x).
- Causa: `a2` ainda CPU-bound (~0,17 ns/t constante em todo N, ~45 GB/s); `b3` reaproveita a varredura escalar de `a` (~0,20 ns/t de piso).
- Testes: `cd packed && cargo test --release` ok; clippy -D warnings e fmt limpos.
- Não verificado: x86, Miri, larguras ímpares, RLE/dict, máquina ociosa.
- Próximo: `b3` = unpack + varredura NEON de `a2`; `a2` limitado por banda (unroll/múltiplos acumuladores); depois kernels p/ larguras ímpares.
