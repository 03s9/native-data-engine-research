# Resultado — filtro sobre coluna FOR + bit-packing (crate `packed/`)

**Estado:** regra de decisão registrada; nenhuma execução cronometrada feita ainda. Os números entram abaixo depois das
duas execuções completas, sem mudar esta regra.

## Regra de decisão (registrada antes de qualquer medição)

Escrita antes de rodar o `packed_bench` pela primeira vez (nem `--quick`). O próprio binário imprime a checagem desta regra
para cada execução isolada; o veredito exige as duas.

**Caminhos medidos** (todos alocam um `Bitmap` novo por chamada):

| Braço | O que faz |
| --- | --- |
| `a` | varre um `Vec<i64>` sem compressão, uma palavra de saída por 64 linhas (o que o LLVM emitir) |
| `b` | `PackedColumn::decode()` (aloca 8 bytes por linha) e depois a mesma varredura de `a` |
| `b2` | `decode_block` num buffer de 1024 valores na pilha e a mesma varredura; sem a alocação de 8N bytes |
| `c` | `filter_cmp` nos códigos: NEON nas larguras 4, 8, 16, 32, 64; largura 1 por operações de palavra (sem NEON) |
| `d` | `filter_cmp_scalar` (controle: compara nos códigos sem SIMD, um `get_code` por linha) |

**Grade:** larguras {1, 4, 8, 16, 32, 64}; N ∈ {64K, 1M, 16M, 64M}; seletividade alvo {1%, 50%, 99%} (vem dos dados, não do `rhs`);
operadores `Gt` e `Eq`. Cada ponto: saídas dos cinco braços iguais antes de cronometrar, aquecimento, mediana de 9 repetições
com os braços alternados na mesma repetição e o mesmo K.

- **H-P1 (comparar nos códigos ganha de descomprimir e varrer).** Vale se, e somente se, `mediana(b2) / mediana(c) ≥ 1,5`
  em **todo** ponto com largura ≤ 16 (larguras 1, 4, 8, 16), em todos os N, seletividades e operadores, **nas duas** execuções
  completas. O julgamento é contra `b2`, não `b`: `b` paga 8N bytes de alocação e falhas de página por chamada, o que poderia
  aprovar a hipótese por um motivo alheio a comparar nos códigos. `b` é relatado, não julgado.
  Um único ponto abaixo de 1,5 em qualquer execução reprova H-P1 como enunciada; os pontos que falharem são listados.
- **H-P2 (dado comprimido ganha da coluna sem compressão quando a varredura é limitada pela memória).** Vale se, e somente se,
  `mediana(a) / mediana(c) ≥ 1,2` em todo ponto com N = 64M e largura ≤ 16, nas duas execuções. N = 64M é o único da grade em que
  a coluna sem compressão (512 MB) passa de 10× o L2 de 16 MB do cluster P; 16M (128 MB) é só 8×. A margem de 1,2 fica acima da
  variação de 8–17% entre execuções vista nas rodadas H1a. As larguras 32 e 64 são relatadas (onde `c` não ganha de `a`), não julgadas.
- **SIMD como causa:** não é hipótese desta rodada. `d / c` é relatado como descrição. `d` usa o decodificador genérico por código,
  então `d / c` mistura "NEON" com "kernel especializado por largura"; não serve de controle limpo.
- **Critério de parada:** se H-P1 falhar, o plano para aqui e o resultado negativo fica registrado, como manda o plano.
