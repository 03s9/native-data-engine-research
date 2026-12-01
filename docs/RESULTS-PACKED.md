# Resultado — filtro sobre coluna FOR + bit-packing (crate `packed/`)

**Veredito.** As duas hipóteses passam na regra registrada antes de medir, nas duas execuções completas e com margem larga.
H-P1: o menor `b2/c` em largura ≤ 16 foi **23,3x** (piso da regra: 1,5x). H-P2: o menor `a/c` em 64M e largura ≤ 16 foi **6,8x** (piso: 1,2x).
**Margens com baselines justos (revisão independente, controle feito uma vez, máquina ocupada, load 6,25, 64M linhas, largura 16):**
H-P2 contra uma varredura NEON de `Vec<i64>`: **~3,8x** (largura 8: ~7x; largura 32: ~1,9–2,0x; largura 64: ~1,0x, o mesmo kernel nos mesmos bytes).
H-P1 contra decodificador especializado por largura + varredura NEON: **~7,5x** (largura 8: ~11,8x). O piso inferido com decodificador gratuito é ≥ 2,7x em largura 16.
As duas hipóteses seguem passando; os números de 23,3x e 6,8x acima são em boa parte artefato de baseline fraco.
**Execução 3 (2026-11-30, load 8,4–9,6) põe dois controles no binário (`a2`, `b3`), mas eles saíram mais fracos que os da revisão:**
`a2/c` mínimo 5,3x e `b3/c` mínimo 17,0x em largura ≤ 16 (ver "Execução 3"). As margens da revisão (~3,8x e ~7,5x) continuam sendo o limite mais apertado.

**Mas a regra, como foi escrita, não testou a tese de que ler menos bytes ganha quando a varredura é limitada pela memória.**
Os dois baselines são limitados por CPU: `a` custa ~0,20 ns por tupla (~41 GB/s) em **todo** N, de 64K (cabe no cache) a 64M, e
`b2` custa ~0,66 ns por tupla em todo N e toda largura. As razões medem sobretudo a qualidade dos kernels (NEON especializado contra
um laço escalar que o LLVM não vetorizou bem e um decodificador genérico com um `get_code` por valor).

O controle mais limpo da rodada é o próprio `c` em largura 64, que lê os mesmos 8 bytes por linha que `a`. Em 64M ele já ganha
**1,9x** de `a` sem compressão alguma. `c(w64)/c(w)` em 64M dá 4,7–4,9x (largura 4), 6,8–7,0x (8) e 3,7x (16), mas **em 64K, com tudo
no cache, a mesma razão já é 3,4–3,5x, 5,2–5,5x e 3,2–3,4x**. A maior parte dela é quantos códigos cabem num vetor, não banda.
A parte atribuível à memória é ~1,1–1,4x, e o único efeito de banda medido diretamente é `c` ficar 1,2–1,3x mais lento de 1M para 64M
nas larguras 16, 32 e 64; nas larguras 1, 4 e 8 `c` nunca chega a esse teto.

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

**Resultado da regra:** H-P1 cumprida (96 pontos por execução, nenhum abaixo de 1,5; mínimo 23,30 / 23,33, em largura 16 e 64M).
Contra o `b` literal o mínimo é 48,2 / 50,5. H-P2 cumprida (24 pontos por execução, nenhum abaixo de 1,2; mínimo 6,83 / 6,92, em largura 16).
Pela própria regra, o plano não para; mas veja acima por que H-P2 cumprida não confirma a tese de memória.
A regra não foi alterada depois de ver dados. Ordem real: regra (`cbea732`) → uma execução `--quick` (64K e 1M, 3 repetições) só para
checar correção e tempo de execução → execução 1 → execução 2. A `--quick` já mostrou que `a` era limitado por CPU; nada foi mudado
por causa disso, nem no braço nem na regra, e a limitação vai declarada aqui.

## Números

Mediana de 9 repetições por ponto; cada célula é "execução 1 / execução 2" e, quando há faixa, o mínimo–máximo sobre os 6 pontos
(3 seletividades × `Gt`/`Eq`) daquela largura e N. Taxa = 8N / `packed_bytes` (palavras empacotadas + 17 bytes de cabeçalho por bloco).
GB/s de `c` conta os bytes comprimidos lidos; GB/s de `a`, os 8N bytes da coluna sem compressão. Tabela gerada dos CSV
(`ns_per_call / n`); linhas por seletividade nos `.txt`.

| Largura | N | Taxa | `c` ns/t | `a` ns/t | `b2` ns/t | `b` ns/t | `d` ns/t | `b2/c` | `b/c` | `a/c` | GB/s `c` | GB/s `a` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 64K | 56,5x | 0,006 / 0,006 | 0,20–0,21 / 0,20 | 0,67–0,68 / 0,66 | 1,45–1,46 / 1,40–1,41 | 0,87–2,65 / 0,84–2,82 | 106,5–120,3 / 107,3–120,1 | 228,4–259,3 / 228,8–255,8 | 31,8–36,3 / 32,0–35,7 | 22–25 / 23–26 | 39–40 / 41 |
| 1 | 1M | 56,5x | 0,005–0,006 / 0,005–0,006 | 0,20–0,21 / 0,19–0,20 | 0,67–0,68 / 0,66 | 1,46–1,50 / 1,42–1,47 | 0,87–3,85 / 0,84–3,56 | 113,6–137,6 / 113,2–136,0 | 247,2–303,3 / 244,7–295,5 | 33,9–41,2 / 33,6–40,2 | 24–29 / 24–29 | 39–40 / 41 |
| 1 | 16M | 56,5x | 0,005–0,006 / 0,005 | 0,20 / 0,19–0,20 | 0,66–0,68 / 0,66 | 1,44–1,49 / 1,39–1,45 | 0,86–3,75 / 0,83–3,62 | 120,3–144,2 / 121,6–144,1 | 266,9–316,8 / 266,2–309,3 | 35,9–43,2 / 35,8–42,8 | 25–31 / 26–31 | 40–41 / 41 |
| 1 | 64M | 56,5x | 0,005 / 0,005 | 0,20 / 0,19–0,20 | 0,65–0,66 / 0,65–0,66 | 1,41–1,47 / 1,42–1,45 | 0,84–3,69 / 0,83–3,65 | 122,9–144,5 / 120,4–146,2 | 268,7–312,5 / 262,1–315,4 | 36,5–43,0 / 35,9–43,4 | 26–31 / 26–31 | 41 / 41 |
| 4 | 64K | 15,5x | 0,023–0,024 / 0,023 | 0,20–0,21 / 0,19–0,20 | 0,68 / 0,65–0,66 | 1,47–1,49 / 1,41–1,43 | 0,87–2,62 / 0,84–2,67 | 28,6–29,5 / 28,7–29,1 | 61,9–64,1 / 62,2–63,0 | 8,6–8,9 / 8,5–8,7 | 22 / 23 | 38–39 / 41 |
| 4 | 1M | 15,5x | 0,022–0,023 / 0,021–0,022 | 0,20 / 0,19–0,20 | 0,66–0,68 / 0,65–0,66 | 1,39–1,50 / 1,41–1,49 | 0,87–3,74 / 0,84–3,52 | 29,7–30,7 / 30,1–30,8 | 62,8–67,7 / 64,7–69,1 | 8,8–9,1 / 8,9–9,2 | 23 / 24 | 40 / 41 |
| 4 | 16M | 15,5x | 0,022 / 0,021–0,022 | 0,19–0,20 / 0,19–0,20 | 0,65–0,66 / 0,65–0,66 | 1,41–1,48 / 1,39–1,46 | 0,85–3,70 / 0,84–3,57 | 29,6–30,5 / 30,0–30,7 | 64,2–67,8 / 63,6–67,9 | 8,8–9,1 / 8,9–9,1 | 23–24 / 24 | 41 / 41 |
| 4 | 64M | 15,5x | 0,021–0,022 / 0,021–0,022 | 0,19–0,20 / 0,19–0,20 | 0,65–0,66 / 0,65–0,66 | 1,40–1,45 / 1,40–1,48 | 0,85–3,66 / 0,84–3,63 | 29,9–30,9 / 29,7–30,7 | 64,0–67,4 / 63,8–68,7 | 8,9–9,2 / 8,8–9,2 | 24 / 23–24 | 40–41 / 41 |
| 8 | 64K | 7,87x | 0,015 / 0,015–0,016 | 0,20–0,21 / 0,19–0,20 | 0,67–0,68 / 0,65–0,66 | 1,50–1,52 / 1,45–1,46 | 0,87–2,65 / 0,84–2,54 | 43,8–46,1 / 42,3–44,9 | 97,8–101,8 / 93,7–99,6 | 13,3–13,9 / 12,7–13,4 | 66–69 / 65–70 | 39 / 41 |
| 8 | 1M | 7,87x | 0,014–0,015 / 0,014–0,015 | 0,20 / 0,19–0,20 | 0,67–0,68 / 0,66 | 1,43–1,52 / 1,37–1,47 | 0,86–3,80 / 0,83–3,54 | 46,2–47,1 / 45,3–47,3 | 100,2–105,0 / 94,3–103,2 | 13,7–14,3 / 13,3–14,0 | 70–71 / 70–73 | 39–40 / 41–42 |
| 8 | 16M | 7,87x | 0,014 / 0,014 | 0,20 / 0,19–0,20 | 0,65–0,67 / 0,65–0,66 | 1,39–1,46 / 1,39–1,45 | 0,84–3,66 / 0,84–3,60 | 45,6–47,4 / 45,8–47,0 | 98,1–103,3 / 97,8–103,9 | 13,6–14,0 / 13,6–14,0 | 71–72 / 71–73 | 41 / 41 |
| 8 | 64M | 7,87x | 0,015 / 0,015 | 0,19–0,20 / 0,19–0,20 | 0,65–0,66 / 0,65–0,66 | 1,42–1,48 / 1,39–1,45 | 0,84–3,67 / 0,84–3,61 | 43,0–44,4 / 42,9–44,6 | 93,7–97,6 / 94,5–97,2 | 12,8–13,3 / 12,9–13,2 | 67–69 / 67–69 | 41 / 41 |
| 16 | 64K | 3,97x | 0,024–0,025 / 0,024 | 0,20–0,21 / 0,20 | 0,68–0,69 / 0,66–0,67 | 1,57–1,58 / 1,52–1,53 | 0,88–2,66 / 0,84–3,00 | 27,8–28,1 / 27,5–28,0 | 63,6–65,1 / 63,4–64,6 | 8,2–8,4 / 8,2–8,3 | 82–83 / 84–85 | 39–40 / 40–41 |
| 16 | 1M | 3,97x | 0,023–0,024 / 0,022–0,024 | 0,20 / 0,19–0,20 | 0,67–0,68 / 0,66 | 1,45–1,51 / 1,40–1,45 | 0,87–3,77 / 0,84–3,54 | 28,3–29,0 / 27,6–29,3 | 61,3–64,1 / 59,3–63,9 | 8,4–8,6 / 8,2–8,7 | 84–87 / 84–90 | 39–40 / 41 |
| 16 | 16M | 3,97x | 0,027–0,028 / 0,027 | 0,20 / 0,19–0,20 | 0,66 / 0,66 | 1,41–1,49 / 1,41–1,48 | 0,84–3,68 / 0,84–3,64 | 23,8–24,6 / 24,3–24,9 | 51,3–55,3 / 52,2–55,6 | 7,1–7,3 / 7,2–7,4 | 73–76 / 74–76 | 41 / 41 |
| 16 | 64M | 3,97x | 0,028 / 0,028 | 0,19–0,20 / 0,19 | 0,66 / 0,66 | 1,36–1,48 / 1,41–1,45 | 0,84–3,66 / 0,84–3,61 | 23,3–23,8 / 23,3–23,8 | 48,2–52,4 / 50,5–52,3 | 6,8–7,0 / 6,9–7,1 | 71–73 / 72–73 | 41 / 41 |
| 32 | 64K | 1,99x | 0,042–0,043 / 0,040–0,041 | 0,20–0,21 / 0,19–0,20 | 0,67–0,69 / 0,66–0,67 | 1,55–1,58 / 1,51–1,53 | 0,88–2,75 / 0,84–3,07 | 15,6–16,3 / 16,0–16,3 | 35,9–37,6 / 36,8–37,6 | 4,7–4,9 / 4,7–4,8 | 93–96 / 97–99 | 38–40 / 41 |
| 32 | 1M | 1,99x | 0,041–0,044 / 0,040–0,043 | 0,20 / 0,19 | 0,67–0,68 / 0,65–0,66 | 1,43–1,52 / 1,40–1,48 | 0,87–3,71 / 0,83–3,56 | 15,5–16,4 / 15,4–16,3 | 33,5–36,7 / 34,1–36,2 | 4,6–4,9 / 4,5–4,8 | 92–97 / 94–100 | 39–40 / 41 |
| 32 | 16M | 1,99x | 0,051–0,052 / 0,051–0,053 | 0,20 / 0,19–0,20 | 0,66 / 0,66 | 1,41–1,51 / 1,41–1,48 | 0,85–3,66 / 0,84–3,62 | 12,6–12,9 / 12,4–12,9 | 27,2–29,0 / 27,1–28,8 | 3,7–3,8 / 3,7–3,8 | 77–79 / 76–78 | 41 / 41 |
| 32 | 64M | 1,99x | 0,053–0,054 / 0,053–0,054 | 0,19–0,20 / 0,19–0,20 | 0,66 / 0,66 | 1,42–1,43 / 1,41–1,46 | 0,85–3,68 / 0,84–3,62 | 12,3–12,6 / 12,2–12,5 | 26,5–27,1 / 26,6–27,2 | 3,6–3,7 / 3,6–3,7 | 75–77 / 75–76 | 41 / 41 |
| 64 | 64K | 1,00x | 0,081–0,082 / 0,077–0,080 | 0,20–0,21 / 0,19–0,20 | 0,63–0,65 / 0,61–0,62 | 1,58–1,62 / 1,56–1,58 | 0,87–2,61 / 0,83–2,63 | 7,7–8,0 / 7,6–7,9 | 19,3–20,0 / 19,7–20,4 | 2,4–2,6 / 2,4–2,5 | 97–99 / 100–104 | 38–40 / 41 |
| 64 | 1M | 1,00x | 0,081–0,086 / 0,080–0,082 | 0,20–0,21 / 0,19–0,20 | 0,63–0,64 / 0,61–0,62 | 1,45–1,58 / 1,45–1,59 | 0,86–3,66 / 0,83–3,54 | 7,4–7,8 / 7,5–7,8 | 17,7–18,8 / 17,9–19,8 | 2,3–2,5 / 2,4–2,5 | 93–99 / 98–101 | 39–40 / 40–42 |
| 64 | 16M | 1,00x | 0,102–0,106 / 0,101–0,105 | 0,19–0,20 / 0,19–0,20 | 0,60–0,61 / 0,61–0,63 | 1,46–1,57 / 1,44–1,56 | 0,86–3,61 / 0,84–3,60 | 5,7–6,0 / 5,9–6,1 | 13,7–15,4 / 14,1–15,3 | 1,8–1,9 / 1,9–2,0 | 75–79 / 77–79 | 41 / 40–41 |
| 64 | 64M | 1,00x | 0,104–0,105 / 0,103–0,104 | 0,20 / 0,19–0,20 | 0,60–0,61 / 0,61 | 1,46–1,54 / 1,46–1,55 | 0,85–3,65 / 0,83–3,64 | 5,8 / 5,8–5,9 | 13,9–14,7 / 14,0–15,0 | 1,9 / 1,9 | 77 / 77–78 | 41 / 40–41 |

Controle "mesmo tipo de kernel, menos bytes": `c` em largura 64 dividido por `c` na largura indicada (execução 1 / execução 2).

| N | largura 1 | largura 4 | largura 8 | largura 16 | largura 32 |
| --- | --- | --- | --- | --- | --- |
| 64K (cache) | 12,9–14,4 / 12,7–14,4 | 3,46–3,51 / 3,37–3,54 | 5,23–5,45 / 5,16–5,39 | 3,28–3,40 / 3,23–3,37 | 1,87–1,95 / 1,89–1,95 |
| 1M | 14,4–16,7 / 13,7–16,9 | 3,62–3,90 / 3,69–3,85 | 5,56–6,05 / 5,54–5,82 | 3,39–3,67 / 3,39–3,60 | 1,86–2,06 / 1,88–1,97 |
| 16M | 18,2–23,0 / 18,7–22,7 | 4,61–4,86 / 4,71–4,87 | 7,06–7,54 / 7,12–7,42 | 3,69–3,95 / 3,74–3,90 | 1,96–2,03 / 1,92–2,03 |
| 64M | 19,5–23,0 / 19,0–23,0 | 4,75–4,89 / 4,70–4,87 | 6,85–7,04 / 6,75–7,02 | 3,68–3,74 / 3,69–3,75 | 1,95–1,98 / 1,93–1,96 |

A razão cresce de 64K para 64M só por um fator de ~1,1–1,4: é o quanto o kernel de largura 64 perde ao sair do cache. Nada aqui mostra
uma largura estreita ficando mais rápida com N grande; o que muda é o denominador de referência, não o kernel estreito.

## Execução 3: controles no binário (`a2`, `b3`)

Mesma grade e mesmo binário, mais dois braços (commit desta mudança; regra pré-registrada inalterada):

| Braço | O que faz |
| --- | --- |
| `a2` | varre o `Vec<i64>` com comparações NEON de 64 bits explícitas (fora do aarch64, igual a `a`) |
| `b3` | decodificador especializado por largura num buffer de 1024 valores na pilha e depois **a mesma varredura escalar de `a`** |

Uma execução completa, máquina mais ocupada que nas execuções 1–2 (`uptime`: load 9,62 no início, 9,14 no fim). A regra pré-registrada também passa
nesta execução: H-P1 `b2/c` mínimo 21,05 (96 pontos), H-P2 `a/c` mínimo 6,42 (24 pontos). Faixa = mín–máx sobre 3 seletividades × `Gt`/`Eq`
(medianas recalculadas do CSV).

| Largura | N | `c` ns/t | `a2` ns/t | `b3` ns/t | `a2/c` | `b3/c` |
| --- | --- | --- | --- | --- | --- | --- |
| 8 | 64M | 0,016–0,019 | 0,17–0,20 | 0,44–0,51 | 10,3–11,4 | 26,1–29,0 |
| 16 | 64K | 0,023–0,029 | 0,17–0,21 | 0,59–0,74 | 7,0–8,2 | 24,8–29,0 |
| 16 | 16M | 0,031–0,040 | 0,17–0,21 | 0,60–0,73 | 4,7–6,8 | 17,0–23,6 |
| 16 | 64M | 0,031–0,036 | 0,17–0,20 | 0,61–0,69 | 5,3–6,0 | 18,6–19,8 |
| 32 | 64M | 0,058–0,067 | 0,17–0,20 | 0,72–0,84 | 2,7–3,0 | 12,0–12,8 |
| 64 | 64M | 0,117–0,137 | 0,17–0,21 | 0,33–0,39 | 1,4–1,6 | 2,8–2,9 |

Mínimos em largura ≤ 16: `a2/c` 5,32 (64M, 24 pontos), `b3/c` 16,97 (todo N, 96 pontos). Nenhum ponto abaixo dos pisos 1,2 / 1,5.

- **`a2` mal melhora `a`** (~0,17–0,18 contra ~0,20–0,22 ns/t) e continua com custo constante de 64K a 64M (~45 GB/s): ainda limitado
  por instrução, não por banda. A revisão chegou a ~3,8x com um kernel melhor; este `a2` não o reproduz. A tese de memória segue sem teste direto.
- **`b3` herda a varredura escalar de `a`** (~0,20 ns/t só nela), então nunca fica abaixo disso; em largura 32 empata com `b2`.
  Não é o controle "decodificador especializado + varredura NEON" da revisão (~7,5x). Juntar `unpack` com a varredura de `a2` é o próximo controle.
- `c` está ~10–30% mais lento que nas execuções 1–2 nos mesmos pontos (largura 16, 64M: 0,031–0,036 contra 0,028), coerente com o load maior;
  as razões contra `a`/`b2` caíram na mesma proporção.

## O que explica os números (e o que não explicam)

- **`a` não é limitado por memória.** Custa ~0,20 ns/t (~41 GB/s) tanto em 64K quanto em 64M (512 MB). O laço
  monta uma palavra de saída com um deslocamento variável por linha (`w |= (v op rhs) << j`); o assembly não foi inspecionado, mas
  a taxa constante mostra que o gargalo é instrução, não banda. Por isso H-P2 "passa" por um motivo misturado: `c` em largura 64,
  sem compressão, já ganha 1,9x de `a` em 64M. Um braço `a` com o mesmo kernel NEON de 64 bits sobre o `Vec<i64>` seria o controle certo;
  `c` em largura 64 é quase isso (mesmos bytes mais 17 bytes por bloco), mas não foi um braço separado.
- **`b2` também não.** ~0,66 ns/t em toda largura e todo N: o decodificador faz um `get_code` genérico (deslocamento, máscara,
  ramo para código que cruza palavra) por valor. Um decodificador especializado por largura (por exemplo, alargar u8 → i64 com NEON)
  seria muito mais rápido e encolheria `b2/c`. **H-P1 passou contra um decodificador ingênuo; não está medido contra um bom.**
  `b` soma a isso a alocação de 8N bytes por chamada: ~1,45 ns/t, ~2,2x `b2`.
- **Onde a memória aparece.** Mediana de `c` de 1M para 64M: largura 16 1,20x / 1,22x mais lenta, 32 1,26x / 1,29x, 64 1,26x / 1,29x
  (largura 64: ~100 → ~77 GB/s de leitura). Larguras 1, 4 e 8: 0,93–1,06x, sem efeito de N.
- **Largura 4 é mais lenta que 8** (0,022 contra 0,015 ns/t) apesar de ler metade dos bytes: separar nibbles e intercalar com
  `vzip` custa mais que a leitura. Largura 1 (sem NEON, operação por palavra) lê só 8 MB em 64M, mas aloca e zera 8 MB de bitmap
  por chamada; o GB/s baixo de `c` em largura 1 (~26) conta só a leitura e não diz nada sobre banda.
- **Seletividade só afeta `d`.** `d` vai de ~0,85 ns/t (1%) a ~3,6 ns/t (50%): o kernel escalar tem um `if` por linha e erra a previsão
  de desvio. `a`, `b2` e `c` não têm desvio por linha e não variam com a seletividade.
- **SIMD como causa:** `d/c` vai de ~8x a ~790x, mas `d` mistura três coisas (decodificador genérico, desvio por linha, ausência de SIMD).
  Não há controle que isole o NEON; esta rodada não afirma que o ganho venha do SIMD.

## Correção

- `packed/tests/neon_diff.rs`: `filter_cmp` (NEON) contra `filter_cmp_scalar` e contra o oráculo `filter_cmp_decoded`, em toda largura
  0..=64, comprimentos 0, 1, 2, 15, 16, 17, 63, 64, 65, 1023, 1024, 1025, 1090, 2049, os seis operadores,
  `rhs` abaixo / no mínimo / dentro / no máximo / acima da faixa e extremos de i64. Cada bloco é forçado a ter exatamente a largura pedida
  (e isso é verificado), senão as larguras especializadas quase nunca rodariam. 177 840 + 305 880 comparações e 50 colunas de larguras
  mistas, 0 divergências. Também confere que os bits além de `len` são zero. Caudas ímpares são cobertas pelo último bloco parcial;
  o "início deslocado" no buffer de origem não chega desalinhado ao kernel, porque `encode` copia e reempacota.
- Teste de mutação manual (não automatizado): seis alterações deliberadas no kernel (ordem do `vzip` na largura 4, ramo da largura 1,
  `vcgtq_u64` → `vcgeq_u64`, a soma em pares final, a ordem do estreitamento u32 → u16, o deslocamento da largura 2) fizeram os testes falhar.
- O `packed_bench` confere, antes de cronometrar cada ponto, que os cinco braços dão o mesmo bitmap.
- **Não verificado:** `cargo miri test` (Miri não está instalado nesta máquina).

## Limites

- Um laptop ocupado (load 4–7). As medianas variaram pouco entre as execuções (a maioria ≤ 5%), mas isso não substitui outra máquina.
- Só aarch64. Em x86 `filter_cmp` é o kernel escalar; nenhum AVX2 foi escrito.
- Os dois baselines são limitados por CPU (ver acima). As margens de H-P1 e H-P2 dizem mais sobre a qualidade relativa dos kernels
  do que sobre bytes lidos.
- A largura 2 tem kernel NEON testado, mas não cronometrado. Larguras sem kernel especializado (3, 5–7, 9–15, 17–31, 33–63) caem no
  laço escalar por código e **não foram medidas**; numa coluna real com largura 12, por exemplo, `c` ficaria perto de `d`, não da tabela.
- Dados sintéticos: distribuição de códigos fixada para controlar a seletividade (valor máximo com probabilidade s, senão uniforme abaixo dele),
  blocos com largura exata, sem NULLs. Saída alocada por chamada em todos os braços.
- Só `Gt` e `Eq` foram cronometrados; os outros quatro operadores passam pelos mesmos três primitivos mais uma inversão de palavra.
- K é calibrado no braço mais rápido; em 64M, K = 1 a 4, e cada amostra de `c` leva de 1 a 7 ms.
- Micro-resultados de RLE e dicionário não foram medidos (opcionais).
- Dados brutos: `docs/results/packed-run{1,2,3}.csv` e `.txt` (no início do `.txt`, o `uptime`).
  Reproduzir: `cd packed && cargo build --release --bin packed_bench && ./target/release/packed_bench --csv saida.csv`.

## Consequência para o plano

A regra manda seguir, mas a tese de memória continua sem teste direto. Os próximos controles mais baratos, nesta ordem:
(1) e (2) foram medidos pela revisão e entraram no `packed_bench` como `a2`/`b3` na execução 3, mas mais fracos que os da revisão;
falta um `a2` limitado por banda e um `b3` com varredura NEON; (3) kernels para larguras ímpares ou um desempacotador genérico vetorizado.
