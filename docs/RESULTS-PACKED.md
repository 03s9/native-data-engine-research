# Resultado — filtro sobre coluna FOR + bit-packing (crate `packed/`)

**Veredito.** As duas hipóteses passam na regra registrada antes de medir, nas duas execuções completas e com margem larga.
H-P1: o menor `b2/c` em largura ≤ 16 foi **23,3x** (piso da regra: 1,5x). H-P2: o menor `a/c` em 64M e largura ≤ 16 foi **6,8x** (piso: 1,2x).
**O resultado diz menos do que esses números sugerem.** Os dois baselines são limitados por CPU, não por memória: `a` custa
~0,195 ns por tupla (~41 GB/s) em **todo** N, de 64K (cabe no cache) a 64M, e `b2` custa ~0,66 ns por tupla em todo N e em toda largura.
Então as razões medem sobretudo a qualidade dos kernels (NEON especializado contra um laço escalar que o LLVM não vetorizou bem e
um decodificador genérico com um `get_code` por valor), não o efeito de ler menos bytes. O controle mais limpo da rodada é o próprio
`c` em largura 64, que lê os mesmos 8 bytes por linha que `a`: em 64M ele já ganha **1,9x** de `a` sem compressão alguma.
Contra esse controle, a compressão vale **3,7x a 7,0x** em 64M nas larguras 4, 8 e 16 (`c(w64)/c(w)`), o que é a melhor estimativa
desta rodada para "ler menos bytes ajuda", e ainda mistura largura de lane com volume de bytes.

Medido em **um laptop** (Apple M4 Max, 14 CPUs lógicas, 36 GB, L2 de 16 MB no cluster P), uma thread, build release, máquina ocupada
(`uptime` no início: load 7,08 na execução 1 e 4,05 na execução 2). Nada sobre x86: lá `filter_cmp` cai no kernel escalar.

## Regra de decisão (registrada antes de qualquer medição, commit `cbea732`)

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

**Resultado da regra:** H-P1 cumprida (96 pontos por execução, nenhum abaixo de 1,5; mínimo 23,28 / 23,36, em largura 16 e 64M).
H-P2 cumprida (24 pontos por execução, nenhum abaixo de 1,2; mínimo 6,82 / 6,94, em largura 16). Pela própria regra, o plano não para.
A regra não foi alterada depois de ver dados. Ordem real: regra (`cbea732`) → uma execução `--quick` (64K e 1M, 3 repetições) só para
checar correção e tempo de execução → execução 1 → execução 2. A `--quick` já mostrou que `a` era limitado por CPU; nada foi mudado
por causa disso, nem no braço nem na regra, e a limitação vai declarada aqui.

## Números

Mediana de 9 repetições por ponto; cada célula é "execução 1 / execução 2" e, quando há faixa, o mínimo–máximo sobre os 6 pontos
(3 seletividades × `Gt`/`Eq`) daquela largura e N. Taxa = 8N / `packed_bytes` (palavras empacotadas + 17 bytes de cabeçalho por bloco).
GB/s de `c` conta os bytes comprimidos lidos; GB/s de `a`, os 8N bytes da coluna sem compressão. Linhas completas por N e
seletividade nos `.txt`; dados brutos nos CSV.

| Largura | N | Taxa | `c` ns/t | `a` ns/t | `b2` ns/t | `b` ns/t | `d` ns/t | `b2/c` | `b/c` | `a/c` | GB/s `c` | GB/s `a` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 64K | 56,5x | 0,006 / 0,005–0,006 | 0,20 / 0,20 | 0,67–0,68 / 0,66 | 1,45–1,46 / 1,40–1,41 | 0,87–2,65 / 0,84–2,82 | 107–121 / 108–120 | 227–260 / 230–256 | 31,6–36,4 / 32,2–35,8 | 22–25 / 23–26 | 39–40 / 41 |
| 1 | 1M | 56,5x | 0,005–0,006 / 0,005–0,006 | 0,20 / 0,19–0,20 | 0,67–0,68 / 0,66 | 1,46–1,50 / 1,42–1,47 | 0,87–3,85 / 0,84–3,56 | 114–138 / 113–137 | 247–305 / 245–298 | 33,8–41,4 / 33,6–40,6 | 24–29 / 24–30 | 39–40 / 41 |
| 1 | 16M | 56,5x | 0,004–0,006 / 0,005 | 0,20 / 0,19–0,20 | 0,66–0,68 / 0,66 | 1,44–1,49 / 1,39–1,45 | 0,86–3,75 / 0,83–3,62 | 120–146 / 122–143 | 267–320 / 266–309 | 35,9–43,6 / 35,9–42,7 | 25–31 / 26–31 | 40–41 / 41 |
| 1 | 64M | 56,5x | 0,004–0,005 / 0,004–0,005 | 0,20 / 0,20 | 0,65–0,66 / 0,65–0,66 | 1,41–1,47 / 1,42–1,45 | 0,84–3,69 / 0,84–3,65 | 122–146 / 120–147 | 266–315 / 260–317 | 36,2–43,4 / 35,6–43,6 | 26–31 / 26–31 | 41 / 41 |
| 4 | 64K | 15,5x | 0,023–0,024 / 0,023 | 0,20–0,21 / 0,20 | 0,68 / 0,65–0,66 | 1,47–1,49 / 1,41–1,43 | 0,87–2,63 / 0,84–2,67 | 28,6–29,5 / 28,7–29,1 | 61,9–64,2 / 62,3–63,0 | 8,6–8,9 / 8,6–8,7 | 22 / 23 | 38–39 / 41 |
| 4 | 1M | 15,5x | 0,022–0,023 / 0,021–0,022 | 0,20 / 0,19–0,20 | 0,67–0,68 / 0,66 | 1,39–1,50 / 1,41–1,49 | 0,87–3,74 / 0,84–3,52 | 29,7–30,6 / 30,1–30,8 | 62,9–67,6 / 64,7–69,1 | 8,8–9,1 / 8,9–9,2 | 23 / 24 | 40 / 41 |
| 4 | 16M | 15,5x | 0,022 / 0,021–0,022 | 0,20 / 0,19–0,20 | 0,65–0,66 / 0,65–0,66 | 1,41–1,48 / 1,39–1,46 | 0,85–3,70 / 0,84–3,57 | 29,6–30,4 / 30,1–30,8 | 64,1–67,7 / 63,6–67,9 | 8,8–9,1 / 8,9–9,1 | 23–24 / 24 | 41 / 41 |
| 4 | 64M | 15,5x | 0,021–0,022 / 0,021–0,022 | 0,19–0,20 / 0,19–0,20 | 0,65–0,66 / 0,66 | 1,40–1,45 / 1,41–1,48 | 0,85–3,66 / 0,84–3,63 | 29,8–30,8 / 29,8–30,8 | 63,8–67,2 / 63,9–68,6 | 8,9–9,2 / 8,9–9,2 | 23–24 / 23–24 | 40–41 / 41 |
| 8 | 64K | 7,87x | 0,015 / 0,015 | 0,20–0,21 / 0,19–0,20 | 0,67–0,68 / 0,66 | 1,50–1,52 / 1,45–1,46 | 0,87–2,65 / 0,84–2,54 | 43,9–46,0 / 42,4–44,9 | 98,1–101,7 / 93,9–99,4 | 13,3–13,9 / 12,7–13,4 | 66–69 / 66–70 | 39 / 41 |
| 8 | 1M | 7,87x | 0,014–0,015 / 0,014–0,015 | 0,20 / 0,19–0,20 | 0,67–0,68 / 0,66 | 1,43–1,53 / 1,37–1,47 | 0,86–3,80 / 0,83–3,54 | 46,2–46,9 / 45,3–47,3 | 100,0–105,2 / 94,4–103,3 | 13,7–14,2 / 13,3–14,0 | 70–71 / 70–73 | 39–40 / 41–42 |
| 8 | 16M | 7,87x | 0,014 / 0,014 | 0,20 / 0,19–0,20 | 0,65–0,67 / 0,65–0,66 | 1,39–1,46 / 1,39–1,45 | 0,85–3,66 / 0,84–3,61 | 45,6–47,5 / 46,0–47,2 | 98,2–103,4 / 97,7–104,3 | 13,6–14,0 / 13,6–14,0 | 71–73 / 72–73 | 41 / 41 |
| 8 | 64M | 7,87x | 0,015 / 0,015 | 0,19–0,20 / 0,19–0,20 | 0,65–0,66 / 0,65–0,66 | 1,42–1,48 / 1,39–1,45 | 0,84–3,67 / 0,84–3,61 | 43,0–44,3 / 42,8–44,7 | 93,7–97,4 / 94,6–97,5 | 12,8–13,2 / 12,8–13,2 | 67–69 / 66–69 | 41 / 41 |
| 16 | 64K | 3,97x | 0,024–0,025 / 0,024 | 0,20–0,21 / 0,20 | 0,68–0,69 / 0,66–0,67 | 1,57–1,58 / 1,52–1,53 | 0,88–2,66 / 0,84–3,00 | 27,8–28,1 / 27,5–28,0 | 63,7–65,2 / 63,4–64,6 | 8,2–8,4 / 8,2–8,3 | 82–83 / 84–85 | 39–40 / 40–41 |
| 16 | 1M | 3,97x | 0,023–0,024 / 0,022–0,024 | 0,20 / 0,19–0,20 | 0,67–0,68 / 0,66 | 1,45–1,51 / 1,40–1,45 | 0,87–3,77 / 0,84–3,54 | 28,3–28,9 / 27,6–29,3 | 61,2–64,1 / 59,3–64,0 | 8,4–8,6 / 8,2–8,7 | 84–87 / 84–90 | 39–40 / 41 |
| 16 | 16M | 3,97x | 0,027–0,028 / 0,027 | 0,20 / 0,19–0,20 | 0,66 / 0,66 | 1,41–1,49 / 1,42–1,48 | 0,84–3,68 / 0,84–3,64 | 23,8–24,6 / 24,3–24,9 | 51,3–55,3 / 52,2–55,6 | 7,1–7,3 / 7,2–7,4 | 73–76 / 74–76 | 41 / 41 |
| 16 | 64M | 3,97x | 0,028 / 0,028 | 0,19–0,20 / 0,19–0,20 | 0,66 / 0,66 | 1,36–1,48 / 1,41–1,45 | 0,84–3,66 / 0,84–3,61 | 23,3–23,8 / 23,4–23,9 | 48,3–52,4 / 50,5–52,3 | 6,8–7,1 / 6,9–7,1 | 71–73 / 72–73 | 41 / 41 |
| 32 | 64K | 1,99x | 0,042–0,043 / 0,041 | 0,20–0,21 / 0,19–0,20 | 0,67–0,69 / 0,66–0,67 | 1,55–1,58 / 1,51–1,53 | 0,88–2,75 / 0,84–3,07 | 15,6–16,3 / 16,0–16,3 | 35,9–37,6 / 36,8–37,5 | 4,7–4,9 / 4,7–4,8 | 93–96 / 97–99 | 38–40 / 41 |
| 32 | 1M | 1,99x | 0,041–0,044 / 0,040–0,043 | 0,20 / 0,19–0,20 | 0,67–0,68 / 0,65–0,66 | 1,43–1,52 / 1,40–1,48 | 0,87–3,71 / 0,83–3,56 | 15,5–16,4 / 15,4–16,3 | 33,5–36,7 / 34,0–36,2 | 4,6–4,9 / 4,6–4,8 | 92–97 / 94–100 | 39–40 / 41 |
| 32 | 16M | 1,99x | 0,051–0,052 / 0,051–0,053 | 0,20 / 0,19–0,20 | 0,66 / 0,66 | 1,41–1,51 / 1,41–1,48 | 0,85–3,66 / 0,84–3,62 | 12,6–12,9 / 12,4–12,9 | 27,3–29,0 / 27,1–28,8 | 3,7–3,8 / 3,7–3,8 | 77–79 / 76–78 | 41 / 41 |
| 32 | 64M | 1,99x | 0,052–0,053 / 0,053–0,054 | 0,20 / 0,19–0,20 | 0,66 / 0,66 | 1,42–1,43 / 1,41–1,46 | 0,85–3,68 / 0,84–3,62 | 12,3–12,6 / 12,2–12,5 | 26,6–27,1 / 26,6–27,2 | 3,6–3,7 / 3,6–3,7 | 75–77 / 75–76 | 41 / 41 |
| 64 | 64K | 1,00x | 0,081–0,082 / 0,077–0,080 | 0,20–0,21 / 0,19–0,20 | 0,63–0,65 / 0,61–0,62 | 1,58–1,62 / 1,56–1,58 | 0,87–2,61 / 0,83–2,63 | 7,7–8,0 / 7,6–7,9 | 19,3–20,0 / 19,7–20,4 | 2,4–2,6 / 2,4–2,5 | 97–99 / 100–104 | 38–40 / 41 |
| 64 | 1M | 1,00x | 0,081–0,086 / 0,080–0,082 | 0,20–0,21 / 0,19–0,20 | 0,63–0,64 / 0,61–0,62 | 1,45–1,58 / 1,45–1,59 | 0,86–3,66 / 0,83–3,54 | 7,4–7,8 / 7,5–7,8 | 17,6–18,8 / 17,9–19,8 | 2,3–2,5 / 2,4–2,5 | 93–99 / 98–101 | 39–40 / 40–42 |
| 64 | 16M | 1,00x | 0,102–0,106 / 0,102–0,105 | 0,20 / 0,19–0,20 | 0,60–0,61 / 0,61–0,63 | 1,46–1,58 / 1,44–1,56 | 0,86–3,61 / 0,84–3,60 | 5,7–6,0 / 5,9–6,1 | 13,8–15,4 / 14,1–15,3 | 1,8–1,9 / 1,9–2,0 | 75–79 / 77–79 | 41 / 40–41 |
| 64 | 64M | 1,00x | 0,104–0,105 / 0,103–0,104 | 0,20 / 0,19–0,20 | 0,60–0,61 / 0,61 | 1,46–1,54 / 1,46–1,55 | 0,85–3,65 / 0,84–3,64 | 5,8 / 5,8–5,9 | 13,9–14,7 / 14,0–15,0 | 1,9 / 1,9 | 77 / 77–78 | 41 / 40–41 |

Controle de compressão com o mesmo tipo de kernel, em 64M (`c` em largura 64 dividido por `c` na largura indicada; execução 1 / 2):
largura 1: 19,4–23,2 / 18,8–23,1; largura 4: 4,74–4,88 / 4,70–4,86; largura 8: 6,83–7,03 / 6,73–7,03; largura 16: 3,67–3,75 / 3,69–3,75;
largura 32: 1,95–1,98 / 1,93–1,96.

## O que explica os números (e o que não explicam)

- **`a` não é limitado por memória.** Custa ~0,195 ns/t (~41 GB/s) tanto em 64K, que cabe no cache, quanto em 64M (512 MB). O laço
  monta uma palavra de saída com um deslocamento variável por linha (`w |= (v op rhs) << j`); o assembly não foi inspecionado, mas
  a taxa constante mostra que o gargalo é instrução, não banda. Por isso H-P2 "passa" por um motivo misturado: `c` em largura 64,
  sem compressão, já ganha 1,9x de `a` em 64M. Um braço `a` com o mesmo kernel NEON de 64 bits sobre o `Vec<i64>` seria o controle certo;
  `c` em largura 64 é quase isso (mesmos bytes mais 17 bytes por bloco), mas não foi um braço separado.
- **`b2` também não.** ~0,66 ns/t em toda largura e todo N: o decodificador faz um `get_code` genérico (deslocamento, máscara,
  ramo para código que cruza palavra) por valor. Um decodificador especializado por largura (por exemplo, alargar u8 → i64 com NEON)
  seria muito mais rápido e encolheria `b2/c`. **H-P1 passou contra um decodificador ingênuo; não está medido contra um bom.**
  `b` soma a isso a alocação de 8N bytes por chamada: ~1,45 ns/t, ~2,2x `b2`.
- **Onde a memória aparece.** `c` fica mais lento de 1M para 16M nas larguras 16, 32 e 64 (largura 64: 0,081 → 0,104 ns/t,
  ~100 → ~77 GB/s de leitura), quando os dados deixam de caber no L2. Nas larguras 1, 4 e 8 o tempo de `c` quase não muda com N.
- **Largura 4 é mais lenta que 8** (0,022 contra 0,015 ns/t) apesar de ler metade dos bytes: separar nibbles e intercalar com
  `vzip` custa mais que a leitura. Largura 1 (sem NEON, operação por palavra) lê só 8 MB em 64M, mas aloca e zera 8 MB de bitmap
  por chamada; o GB/s baixo de `c` em largura 1 (~26) conta só a leitura e não diz nada sobre banda.
- **Seletividade só afeta `d`.** `d` vai de ~0,85 ns/t (1%) a ~3,6 ns/t (50%): o kernel escalar tem um `if` por linha e erra a previsão
  de desvio. `a`, `b2` e `c` não têm desvio por linha e não variam com a seletividade.
- **SIMD como causa:** `d/c` vai de ~8x a ~770x, mas `d` mistura três coisas (decodificador genérico, desvio por linha, ausência de SIMD).
  Não há controle que isole o NEON; esta rodada não afirma que o ganho venha do SIMD.

## Correção

- `packed/tests/neon_diff.rs`: `filter_cmp` (NEON) contra `filter_cmp_scalar` e contra o oráculo `filter_cmp_decoded`, em toda largura
  0..=64, comprimentos 0, 1, 2, 15, 16, 17, 63, 64, 65, 1023, 1024, 1025, 1090, 2049, início deslocado no buffer de origem, os seis operadores,
  `rhs` abaixo / no mínimo / dentro / no máximo / acima da faixa e extremos de i64. Cada bloco é forçado a ter exatamente a largura pedida
  (e isso é verificado), senão as larguras especializadas quase nunca rodariam. 177 840 + 305 880 comparações e 50 colunas de larguras
  mistas, 0 divergências. Também confere que os bits além de `len` são zero.
- Teste de mutação manual (não automatizado): seis alterações deliberadas no kernel (ordem do `vzip` na largura 4, ramo da largura 1,
  `vcgtq_u64` → `vcgeq_u64`, a soma em pares final, a ordem do estreitamento u32 → u16, o deslocamento da largura 2) fizeram os testes falhar.
- O `packed_bench` confere, antes de cronometrar cada ponto, que os cinco braços dão o mesmo bitmap.
- **Não verificado:** `cargo miri test` (Miri não está instalado nesta máquina).

## Limites

- Um laptop ocupado (load 4–7). As medianas variaram pouco entre as execuções (a maioria ≤ 5%), mas isso não substitui outra máquina.
- Só aarch64. Em x86 `filter_cmp` é o kernel escalar; nenhum AVX2 foi escrito.
- Os dois baselines são limitados por CPU (ver acima). As margens de H-P1 e H-P2 dizem mais sobre a qualidade relativa dos kernels
  do que sobre bytes lidos.
- Larguras sem kernel especializado (3, 5–7, 9–15, 17–31, 33–63) caem no laço escalar por código e **não foram medidas**; a grade só tem
  larguras especializadas. Numa coluna real com largura 12, por exemplo, `c` ficaria perto de `d`, não da tabela acima.
- Dados sintéticos: distribuição de códigos fixada para controlar a seletividade (valor máximo com probabilidade s, senão uniforme abaixo dele),
  blocos com largura exata, sem NULLs. Saída alocada por chamada em todos os braços.
- Só `Gt` e `Eq` foram cronometrados; os outros quatro operadores passam pelos mesmos três primitivos mais uma inversão de palavra.
- K é calibrado no braço mais rápido; em 64M, K = 1 a 3, então cada amostra de `c` é uma região de ~1 ms ou menos.
- Dados brutos: `docs/results/packed-run{1,2}.csv` e `.txt` (a primeira linha do `.txt` é o `uptime`).
  Reproduzir: `cd packed && cargo build --release --bin packed_bench && ./target/release/packed_bench --csv saida.csv`.

## Consequência para o plano

A regra manda seguir. Os próximos controles mais baratos, nesta ordem: (1) um braço `a` com NEON sobre `Vec<i64>`, que diria quanto de H-P2
é compressão; (2) um decodificador especializado por largura para `b2`, que diria se H-P1 sobrevive a um baseline decente;
(3) kernels para larguras ímpares ou um desempacotador genérico vetorizado.
