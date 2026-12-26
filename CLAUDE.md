# lambda_android (OBD2 / Speeduino live dashboard)

Projeto Android Studio (`lambda_android/`), repo `rcaldas-com/obd2`. Distinto do
app web `car` (manutenções, Next.js, outro repo) — notas antigas de lá citam
OBD2 como "integração em andamento"; este repo é essa integração, rodando em
hardware real.

**O que é:** painel ao vivo numa multimídia automotiva Android, lendo por USB
duas fontes independentes ao mesmo tempo:
- **ELM327** → ECU original do carro (PIDs OBD2 padrão);
- **Speeduino** → a ECU que realmente comanda ignição/injeção hoje, protocolo
  binário do TunerStudio.

Mais um logger `.msl` (formato TunerStudio) e velocidade por GPS.

## O carro: duas ECUs ao mesmo tempo

A original continua no carro, alimentada e lendo os próprios sensores
(**inclusive o de detonação**), mas **não comanda mais a ignição** — quem
comanda é a Speeduino. Isso é a base do recurso mais importante do app hoje
(tela de ponto, abaixo): o ponto que a original reporta no PID 010E é o que
*ela* comandaria, e ela recua esse valor quando o sensor de detonação dela
acusa. Ou seja, dá pra usar a original como detector de detonação emprestado
enquanto se sobe o ponto na Speeduino.

**Firmware da Speeduino é modificado**, não é o oficial: build 202501.7 com
6 saídas de ignição (o carro usa Wasted COP). O que está gravado hoje saiu da
cópia manual `~/docs/speeduino/speeduino-202501.7_6ign`; desde 2026-11-29 o
controle é `firmware/` (branch `car/omega36-v03`, ver `firmware/README.md` e
`firmware/INVENTARIO.md`). A assinatura serial continua `"speeduino 202501"`,
que é o que `SpeeduinoManager.verifySignature()` espera — o `build` do
`firmware/` recusa build cuja assinatura não bata com a do `.ini`.

## Firmware (firmware/) — versões, patches, build, gravação, inventário

`firmware/fw.py` (atalhos `fetch_release`, `build`, `flash`, `rebase`) + tela
`firmware.html` do app **efi** com backend `firmware/server.py` (serviço
`efi-fw` no compose da stack `rcaldas`, `/api/fw/` pelo nginx do efi). Clone do oficial em
`firmware/speeduino/` (repo próprio, ignorado aqui) com branches `base/<versão>`
(tag + patches comuns) e `car/*`. Só o `pio run` roda em container (host sem
`python3-venv`); a gravação pelo navegador é o `stk500v2.js` do efi. Detalhes,
decisões e resultado da simulação do decoder no `firmware/README.md`.

**Tune do carro pelo site (12/2026):** `firmware/tune.py` compila o `.msq` do
TunerStudio nas páginas da ECU (com máscara do que o `.msq` define) e
`fw.py tune enviar` manda pro car app como base aprovada; o dono ajusta
ventoinha e corte de giro dentro de limites e grava pelo efi (`tuneWriter.js`:
backup no servidor, RAM conferida, depois burn). Isso **não** é correção de VE
(continua manual, abaixo). O `SpeeduinoManager` do efi agora escreve página
(`readPage`/`writePage`/`burnPage`); o do Android segue só leitura.
Detalhes no `firmware/README.md`.

## As três telas (e por que cada uma lê o que lê)

O botão do canto alterna em ciclo: **λ → ponto → informações gerais**. Cada tela
manda numa cadência diferente de leitura do ELM327 (ver `pollRunnable` em
`MainActivity`), porque o ELM327 é uma porta serial só a 38400 e cada PID a mais
derruba a taxa de todos:

1. **Lambda (λ)** — só os dois PIDs wideband (0134/0138) pra taxa máxima
   (~8-10 Hz). Voltagem/água/alertas entram a cada 3 s (`ALERT_CHECK_INTERVAL_MS`)
   pra não roubar banda.
2. **Ponto de ignição** — só o 010E no loop rápido. Detalhe importante: antes
   deste trabalho o 010E era lido *junto com os alertas*, a cada 3 s, e um
   evento de recuo cabia inteiro entre duas amostras.
3. **Informações gerais** — pacote lento (rotação, temperaturas, velocidade,
   bateria) + dados da Speeduino, incluindo **% de etanol do sensor flex**
   (`DashboardView`, já funcionava).

## Tela de ponto: o desenho e os porquês

Objetivo: achar o maior ponto que o motor aguenta em cada condição, com a
gasolina de hoje (mais álcool que na época do projeto do motor), usando o recuo
da original como evidência de detonação.

- **`KnockWatch.java`** — lógica pura (sem Android), fácil de raciocinar em
  cima. Só considera a condição "estável" quando rotação/MAP/TPS ficam numa
  faixa estreita por 4 s; aí fixa uma referência (mediana do 010E na janela) e
  passa a medir `recuo = referência − ponto atual`. Passou de 2° por 2 amostras,
  é evento (com histerese pra sair, no mesmo espírito do `AlertManager`).
  - A referência **sobe** junto se a original adiantar sozinha, mas **nunca
    desce** — se descesse, absorveria o próprio recuo que se está caçando.
  - Tolerâncias folgadas de propósito (±150 rpm, ±8 kPa, ±3% TPS): subir ponto
    numa condição estável mexe um pouco na rotação/carga *por causa do próprio
    ajuste sendo testado*; apertado demais soltaria a referência exatamente na
    hora do teste.
  - Botão **REF** trava/destrava a referência à mão (travada, sobrevive à
    condição sair da faixa).
- **`IgnitionChartView.java`** — escala Y **adaptativa**, ao contrário do
  gráfico de lambda que é fixa. O que se procura é um recuo de 2-3°; numa escala
  fixa de 0-50° isso seria 4% da altura da tela, invisível justo no que importa.
  Vão mínimo de 8° e limites presos a passos de 2° pra não tremer a cada amostra.
- Evento dá **bipe** (`ToneGenerator`) além do aviso visual — o ajuste é feito
  com o carro andando, não dá pra depender de alguém olhando o gráfico.

**Limitação conhecida, e é séria:** a janela em que a original escuta o sensor
de detonação é sincronizada com o ângulo onde *ela* espera a combustão. Com a
Speeduino bem mais avançada, a detonação acontece mais cedo e pode cair fora
dessa janela — detonação real sem recuo no 010E. Ou seja, **quando falha, falha
em silêncio e para o lado perigoso**. Serve pra achar o limite com margem, não
como única rede de segurança. O certo, mais pra frente, é entrada de detonação
na própria Speeduino (TPIC8101/HIP9011), janelada contra o ponto que ela mesma
comanda; aí o 010E vira segunda opinião.

## A porta serial é uma só — e por isso a tela de ponto não depende da Speeduino

Pra **alterar** o ponto ao vivo hoje é preciso TunerStudio no notebook, ligado
na USB da Speeduino. Só um mestre por porta: com o TS conectado, o app **não**
consegue falar com a Speeduino.

Por isso a tela de ponto foi feita pra funcionar **só com o ELM327**: o 010E é
da original, e rotação/MAP/TPS (que o `KnockWatch` usa pra medir estabilidade)
também saem dela (PIDs 010C/010B/0111, via `readGenericPid`). Quando a Speeduino
*está* disponível, o app prefere os dados dela (é a carga que os mapas usam de
verdade) e ainda libera o ELM327 pra ficar 100% no 010E —
ver `readIgnitionContextStep()`.

Alternativas descartadas por ora: **Serial3** do Mega existe no firmware mas
exigiria fiação nova do cofre até o painel; **FTDI + extensor USB** não resolve
dois mestres numa porta, só permite levar o notebook pra dentro do carro (o que
é o método atual de escrever).

## Alterar o ponto pelo app (ainda não implementado) — tudo que já foi levantado

`SpeeduinoManager` é **somente leitura** hoje, de propósito. Se for implementar
escrita, o levantamento já está feito:

**Protocolo** (conferido em `comms.cpp` do firmware modificado; mesmo envelope
tamanho+payload+CRC32 que o `readOutputChannels()` já usa):
- **Ler página** — `'p'`: `['p', tsCanId, página, offsetLo, offsetHi, lenLo, lenHi]`
- **Escrever** — `'M'`: `['M', tsCanId, página, offsetLo, offsetHi, lenLo, lenHi, dados...]`
- **Gravar na EEPROM** — `'b'`: `['b', tsCanId, página]`
  (sem o `'b'`, a alteração fica só na RAM e um reset volta ao mapa salvo — o
  que é uma rede de segurança natural na fase de testes)

**Tabela de ignição = página 3** (de `projectCfg/mainController.ini` do projeto
TS em `~/docs/tuner/Omega_3.6_0.3/`, que é o `.ini` deste carro; `pageSize` da
página 3 = 288 bytes):
| campo | tipo | offset | tamanho | conversão |
|-------|------|--------|---------|-----------|
| `advTable1` (mapa de ponto) | U08 | 0 | 16×16 = 256 | **graus = byte − 40** |
| `rpmBins2` (eixo X) | U08 | 256 | 16 | RPM = byte × 100 |
| `mapBins1` (eixo Y) | U08 | 272 | 16 | carga, resolução por `ignLoadRes` |

**Como alterar sem criar armadilha (importante):** a Speeduino interpola
bilinearmente entre as 4 células em volta, `entregue = Σ wᵢ·Cᵢ` com `Σ wᵢ = 1`.
Somar Δ **nas 4 células de uma vez** faz o valor entregue subir exatamente Δ em
*qualquer* posição dentro daquele quadrado — o que se testou é o que se tem,
mesmo se o motor derivar. Mexer só na célula mais próxima (o "follow mode" do
TS) dá só `w·Δ` naquele ponto, então se acaba enfiando muito mais grau na célula
pra sentir o efeito — e aí, se o motor andar pra cima dela, pega tudo, um valor
que nunca foi testado. É o mesmo motivo pelo qual o usuário, no TS, sai do
follow e uniformiza os vizinhos na mão.

Ordem segura pra construir isso: ler a página 3 e conferir contra o TS →
escrever com **motor desligado** e ler de volta comparando → só então ao vivo.

## Ambiente de build (esta máquina é o local de build)

Precisa de JDK **com** `javac` (a instalação padrão aqui era só JRE) e do
Android SDK — ambos já instalados:

```bash
cd /var/rcaldas/obd2/lambda_android
JAVA_HOME=/usr/lib/jvm/java-21-openjdk-amd64 ANDROID_HOME=/var/rcaldas/android-sdk ./gradlew assembleDebug
```
APK em `app/build/outputs/apk/debug/app-debug.apk` (versionado no git, ao
contrário de `local.properties`, que é ignorado). Se o Gradle reclamar de
`does not provide the required capabilities: [JAVA_COMPILER]` depois de instalar
o JDK, é cache do daemon: `./gradlew --stop` e roda de novo.

## Restrições da multimídia

`minSdk 21` (Android 5.0) e o rádio original do carro é antigo mesmo. Na
prática: **nada de emoji fora do BMP** em texto de UI (sai quadradinho com a
fonte velha) — os rótulos usam só glifos tipo `λ`, `⚙`, `☰`, `°`. Tracejado
(`DashPathEffect`) com camada de hardware pode sair sólido em Android antigo;
não quebra nada, as curvas se distinguem por cor e espessura.

## Logs

`.msl` (formato TunerStudio), **start/stop manual** por um botão em
Configurações — **nada grava sozinho**. O logger CSV automático antigo foi
removido (rodava em toda conexão do ELM327, escrevia 4 colunas sempre vazias e
fazia I/O síncrono na thread de UI). O `.msl` tem `fsync` periódico e um
`BroadcastReceiver` de `ACTION_SHUTDOWN` pra sobreviver a corte de energia, e um
indicador "REC" nas telas.

**O log é hoje pra corrigir VE, não ponto** (ponto é ao vivo — ver a tela
acima; o log já teve `Advance _Current`/`Advance_OBD2`, foram removidas).
Em 12/2026 o `Advance _Current` voltou no log do efi (só lá; o
`MslLogger.java` do lambda_android segue sem): é o avanço que a Speeduino
comanda, registrado como referência junto com a mistura — não é o recuo da
ECU original pelo OBD2, que continua só ao vivo.
Colunas atuais, todas da Speeduino exceto Lambda/Lambda2 (que só o ELM327 tem,
sondas na injeção original). Nomes batidos contra um log `.msl` exportado
direto do TunerStudio (sem o nosso app, carro só com Speeduino) em
2026-10-01 — a maioria já batia, só `GammaE`/`RPMdot`/`TPSdot`/`Engine
Status`/`Baro Correction` tinham grafia própria daqui e foram trocadas pro
nome padrão do TunerStudio, pra deixar os dois tipos de log comparáveis:

`Time, RPM, MAP, TPS, CLT, IAT, Baro Pressure, Gbaro, VE _Current, Gammae,
Lambda Target, Lambda, Lambda2, Ethanol, rpm/s, MAPdot, TPS DOT, DFCO,
Engine, Accel Enrich`

No efi, depois dessas: `IAC value, Gair, Gwarm, Gego, PW, Battery V, Sync
Loss #, Advance _Current` (sempre no fim, pra não mudar a posição das que
já existem; nomes conferidos num `.msl` real do TunerStudio do Omega 2.2).
Pra análise de mistura por célula e teste do `BARO_LOAD_WEIGHT`:
Gair/Gwarm/Gego separam as parcelas do Gammae, PW e Battery V conferem o
combustível comandado, Sync Loss # mostra falha de rotação.
Desde 21/12, no fim: `Wheel Speed (kph), Gear` (só com VSS na tune; marcam
engarrafamento, parada e estrada para o `estado_termico.py`) e `Fuel Temp,
GfuelTemp` (só com flex ligado: temperatura da gasolina do sensor
Continental, para testar a teoria da gasolina quente direto).

- **Lambda2 é exceção**: não existe em log padrão do TunerStudio, é
  específico deste carro (sonda 1 com defeito, lambda2 é a boa).
  No efi (12/2026) a coluna só entra no arquivo se a 2ª sonda do OBD2
  estiver lendo quando o log começa: coluna vazia travava leitor de análise
  e o `ve_filter.py` escolhia `Lambda2` como referência só por ela existir —
  no Omega 2.2 (sem OBD2) pegava a coluna vazia. Desde 21/12 ele só escolhe
  `Lambda2` se mais da metade das linhas tiver leitura (logs antigos do efi
  com a coluna vazia voltam a usar `Lambda`).
- **VE _Current**, não VE1/VE2: é a VE realmente usada no cálculo do PW, as
  outras são só a leitura crua da tabela.
- **Lambda Target**, não AFR: AFR não é comparável entre etanol/gasolina;
  calculado como `afrTarget / stoich`, e `stoich` é config da tune (não sai no
  bloco ao vivo) — lido uma vez por conexão via comando de leitura de página
  `'p'` (`SpeeduinoManager.readStoich()`, página 1 offset 50).
- **DFCO** (byte 1 bit 4), **Engine** (byte 2 cru — running/crank/ASE/
  warmup/AE por TPS/enleanment de desaceleração/AE por MAP/enleanment por MAP)
  e **Accel Enrich** (byte 16, %): decodificadas pra filtrar corte/transitório
  com precisão, sem depender de olhar o Gammae cru (que carrega correções
  legítimas de flex/IAT/CLT junto, então nem sempre fica perto de 100 — ver
  seção de VE abaixo).
- **MAPdot e Ethanol não apareceram** no log padrão do TunerStudio usado pra
  conferir esses nomes (projeto não tinha esses canais habilitados nessa
  captura) — mantidos como estão até aparecerem num log real pra confirmar.
- **MAPdot vem sempre zero** neste carro — o firmware só calcula quando
  `aeMode = MAP` na tune; este carro usa `aeMode = TPS`. Não é bug, é peso
  morto nesta config.

## Acerto de tabela VE a partir do log — ferramenta e achados

Objetivo: usar os logs pra corrigir a tabela VE (motor tunado com 35% de
etanol, tabela original não reflete isso direito). Fica em `filter_log/`
(ignorado no git — são dados de teste, não código; ver `.gitignore`, cobre
`.msl` e `.mlg`). `.mlg` (formato binário nativo do TunerStudio) vira
`.msl` com **`filter_log/mlg2msl.py`** (desde 2026-12-08; antes a decisão era
depender do conversor do TS). Formato MLVLG v1/v2; o TS 3.6 grava um campo
de bits tipo 16 (Engine Prot. RPM/CLT, 1 byte, nomes na área de info) que
sai como byte cru. Conferido contra um `.msl` exportado pelo TS do mesmo log:
mesmo número de registros, zero divergência nas colunas usadas.

**`filter_log/ve_filter.py`** — filtra um `.msl` deixando só os momentos
utilizáveis, com **peso contínuo (0-1) por amostra**, não corte binário: o que
estraga uma leitura não é estar variando agora, é ter variado há pouco e a
sonda ainda não ter alcançado. Aceita tanto log do nosso app quanto log
padrão direto do TunerStudio (`pega_alias()` tenta os dois nomes possíveis de
cada coluna renomeada — ver seção de Logs acima).

- Descarte duro: DFCO, AE/enleanment ativo (via `Engine`/`DFCO`; em log
  antigo sem essas colunas, cai pro fallback `Gammae == 0` — mais fraco, só
  pega corte, não AE/enleanment isolado), ASE/warmup, motor frio (CLT < 70°C),
  lambda fora de 0,6-1,6.
- **Warmup: prefere `Gwarm` ao bit do byte `Engine` quando a coluna existe.**
  Achado num log padrão do TunerStudio (2026-09-30): o bit WARMUP ficou
  **ligado em 100% das 31 mil amostras**, com CLT estável em 87-92°C e
  `Gwarm` travado em 100% o tempo todo (nenhuma correção de aquecimento de
  fato acontecendo) — zerava a cobertura toda (0 amostras sobreviviam a
  qualquer limiar). Causa (confirmada pelo usuário, que configura a tabela
  WUE direto no TunerStudio): o bit parece acompanhar "CLT ainda não chegou
  no último bin da tabela WUE", não "correção ainda diferente de 100%" — e
  o último bin desta tune é 102°C/110% (não 100%), porque o usuário usa essa
  tabela também como proteção contra superaquecimento (enriquece a mistura
  acima de certa temperatura pra ajudar a esfriar; baixou esse limite pra
  105°C depois, considerando 110% em 102°C exagerado — carro raramente chega
  lá em condição normal). Então qualquer CLT abaixo do último bin mantém o
  bit ligado mesmo com a correção já achatada em 100% no meio da tabela — é
  comportamento do firmware com essa tune, não bug do log nem do filtro.
  `Gwarm != 100%` é o sinal direto (o próprio fator aplicado), por isso tem
  prioridade quando a coluna existe; sem ela (log antigo do nosso app, que
  não loga `Gwarm`), cai pro bit de novo, sem mudança de comportamento.
- **TPS mexendo** também é descarte duro, detectado pelo `TPS DOT` **e** pela
  própria coluna TPS (variou >1% em 0,5s): o `TPS DOT` do log padrão do TS vem
  quantizado em 15 %/s e deixava passar pedal lento — 7-9% das amostras
  aprovadas tinham TPS variando >2% em 1s com `TPS DOT` zerado.
- Janela de assentamento depois de qualquer um desses (1,0s de corte + rampa
  de 2,0s com o peso subindo de 0,2 a 1) — sem isso sobra "eco" do
  transitório mesmo com a flag já desarmada. E **0,5s de corte antes** também:
  o atraso da sonda é estimado, não medido, e a amostra colada antes do TPS
  mexer pode casar com lambda já do transitório.
- Atraso da sonda **variável**, não fixo: escala com o inverso do fluxo
  (rotação × MAP), ancorado em 0,8s a 1800rpm/45kPa (valor que
  `ve_map_optimizer.py` já estimava fixo pelo DFCO).
- Peso cai com |RPMdot| e com variação do MAP numa janela de 1s, na forma
  `1/(1+(x/escala)²)` (metade na escala, cauda longa) — **classifica, não
  elimina**. Era gaussiana até 2026-11; a cauda curta zerava amostra com
  rpmdot moderado, o que somado ao limiar 0,3 apagava área pouco passada.
- **Limite de volume por célula** (`--max-por-celula`, padrão 5s de amostra
  por ponto da tabela; 0 desliga) — a lógica do mapa de "hits" do autotune do
  TS: ponto muito passado fica só com as melhores amostras, ponto pouco
  passado fica com o que tiver. Pedido do usuário: acertar com amostra ruim é
  melhor que não acertar; o problema era o contrário, cruzeiro dominando o
  log. Conta no **ponto da tabela mais próximo** (2450rpm é a coluna 2400),
  não no intervalo entre bins. "Melhores" com desconto por passagem
  (`peso × 0,5` a cada segundo já usado da mesma passagem pela célula) —
  várias passagens curtas valem mais que um cruzeiro longo, que é uma
  condição só.
- **Piso padrão: peso ≥ 0,05** (era 0,3) — só tira lixo; quem enxuga célula
  cheia é o limite acima. Medido nos logs do Omega 2.0 (2026-09-30/10-01): o
  desvio do erro de lambda dentro da célula ficou ~0,1-0,2pp acima do filtro
  antigo em 0,3, com mais células cobertas.
- **Tune achada sozinha**: sem `--tune`, procura `<mesmo nome>.mlg` em
  `~/docs/tuner/*/DataLogs` e usa a `CurrentTune.msq` daquele projeto; não
  achando, cai na do Omega 3.6 (logs do nosso app). Antes o padrão fixo era a
  do 3.6 e os logs do TS (Omega 2.0) saíam nos bins do carro errado. A tune dá
  os bins reais e a resolução do sensor MAP (`mapMin`/`mapMax` da calibração)
  pro aviso de bins finos demais.
- **`Time` inválido ou emendado**: log convertido pelo TS pode vir com `NaN`
  na 1a linha, ou começar em 0 e pular pra negativo (-2130 → +2123). Isso
  travava a janela do MAP no índice 0 — media o log inteiro, peso ~0 em quase
  tudo (foi o que zerou o log de 2026-10-01). Agora linha sem `Time` sai, e
  `Time` voltando ou com buraco >1s parte o log em trechos independentes
  (janela, assentamento e lambda casado não atravessam a emenda).
- **Sonda de referência: `Lambda2` quando a coluna existe e tem leitura**, senão `Lambda`
  (`--lambda` força). Até 2026-11-06 o filtro lia sempre `Lambda`, que no
  log do nosso app (Omega 3.6) é a sonda 1 com defeito: lê ~5% mais pobre que
  a `Lambda2` (mediana +0,03 a +0,056) e nem acusa o ar livre do DFCO (no
  log 09-11, `Lambda2` foi a 2,1-2,3 em 148 cortes, `Lambda` nunca saiu de
  0,6-1,6). Na seleção quase não muda (o fora de faixa coincide com DFCO, já
  descartado — 148 de 28 mil amostras no 09-11); muda a análise de erro.
- Gera um `.msl` novo só com as amostras mantidas + coluna `FilterWeight`,
  pra abrir no MegaLogViewer, e imprime o mapa de amostras por ponto da
  tabela (`*` = no limite).

**Achados, todos verificados no dado real (4 logs, ~124 mil amostras
injetando):**

1. **MAP vs. baro discordam ~8-10 kPa em repouso** (MAP lê ~90 e poucos, baro
   100). É o sensor MPX5700A (7 bar) dentro do próprio spec (±2,5% do fundo de
   escala = ±17,5 kPa) — **não é erro de calibração, `mapMin=-31`/`mapMax=746`
   é a calibração correta pro sensor físico**. Recalibrar mentiria a leitura.
   Sem ação por enquanto, mas guardar: **qualquer correção baseada no baro
   neste carro está parcialmente corrigindo discordância entre sensores, não
   só altitude** — diferente do outro carro do usuário, onde MAP e baro batem
   exatos parados e por isso a multiplicação por MAP já corrige sozinha sem
   precisar de `Baro Correction`. Critério do usuário pra ativar essa tabela
   aqui: só quando a diferença for inconstestável (mesma carga/condição,
   baro diferente, nada mais explica).
2. **Resolução do MAP**: uniforme, ~0,76 kPa/contagem de ADC (10 bits em 777
   kPa de faixa). Sem lacuna na leitura nem piso de resolução diferente —
   degrada em vácuo alto só por ser fração maior da leitura (5% a 15kPa vs.
   1% a 80kPa), não por limitação física adicional.
3. **Bins de carga**: tinha 3 pares a 2 kPa de distância (72/74, 78/80) — menos
   que a resolução do sensor (~2,6 contagens), não resolvíveis. E o primeiro
   bin (22) ficava acima de onde o carro roda de verdade: com o filtro
   excluindo corte corretamente, ~14% de tudo que injeta fica ≤21 kPa (descida
   com TPS de 3-5% segurando o carro, não marcha lenta — marcha lenta deste
   carro fica em 26-29 kPa). Primeiro bin recalibrado pelo usuário pro menor
   MAP médio que ainda injeta na maioria das vezes.
4. **Viés subida × descida é real, mas é transitório, não estrutural** —
   mistura fica mais pobre subindo que descendo na MESMA célula RPM×MAP,
   consistente nos 3 logs (+0,4 a +1,4pp). Não é IAT (ΔIAT subida-descida
   medido em +0,07°C, irrelevante). Encolhe quando o filtro aperta → é filme
   de combustível na parede do coletor/porta (pior com etanol, calor de
   vaporização maior), o mesmo motivo de existir AE/enleanment. **Implicação:
   não deve virar valor de VE** — entra na tabela só o valor das amostras mais
   estáveis; a diferença residual é papel do AE/enleanment, não da VE.
   **Ressalva (2026-11-06): esses números foram medidos com a sonda 1
   (`Lambda`, a com defeito).** Refeito com `Lambda2` em peso ≥ 0,3: +2,6 /
   +1,3 / −0,7 pp nos 3 logs — a consistência de sinal não se sustenta com a
   sonda boa. A implicação prática (só amostra estável vira VE) continua
   valendo por si; a explicação "filme de combustível" fica sem
   confirmação. Nos logs do TS do Omega 2.0 o mesmo teste dá +5 a +8 pp —
   outro carro, não investigado.
   Pendente: separar "ladeira real" de "MAP subindo" (são a mesma coisa nesse
   teste) exigiria altitude real (GPS) com MAP constante — não fechado, só
   citado se um dia quiser confirmar isso à parte.
5. **`decelAmount = 78%`** na tune explica os GammaE≈77 vistos no log
   (enleanment de desaceleração, não enriquecimento). Critério do usuário:
   GammaE fora de ~95-105 não é descarte automático por si só — ele carrega
   correções legítimas (flex/IAT/CLT) que costumam estar bem calibradas; o
   descarte certo é pelas flags de transitório (item acima), não por faixa de
   GammaE.

**Descartado por ora**: rede neural pra classificar "trecho bom" (não há
rótulo independente pra aprender — o filtro de regras/peso é o método;
ML já é usado no estágio de *correção* em `ve_map_optimizer.py`, que é onde
faz sentido). GPS pra qualificar carga (MAP com mesma rotação já é a carga —
redundante); GPS só teria uso se um dia quiser desconfundir ladeira de MAP
subindo (item 4 acima), não como substituto de carga.

**`filter_log/estado_termico.py`** (12/2026) — relatório do "estado
térmico": quanto a mistura fica mais pobre ou mais rica que o normal da
célula ao longo do dia, por janela de 3 min. A falta é ln(λ × VE) na mesma
célula de 250 rpm × 4 kPa. λ × VE não muda com edição de VE entre logs, mas
muda se a tabela de IAT ou a de baro mudar: não misturar logs com essas
tabelas diferentes. Amostras e atraso da sonda vêm do `preparar`/`avaliar`
do ve_filter. Os logs entram numa linha do tempo pelo horário do nome do
arquivo e são comparados com uma "T lenta" (IAT com atraso, um τ para
esquentar e outro para esfriar), em três políticas para o intervalo entre
logs: interpolar o IAT, segurar a T lenta parada, recomeçar a cada log.
Modelo bom é o que prevê o log deixado de fora, não o que ajusta melhor.
No fim, tradução para o firmware: τ e uma tabela de 6 pontos no formato da
Fuel Temp Correction. `--saida` grava as janelas em .tsv e cópia dos logs
com as colunas `T lenta` e `Corr est`, para ver no MegaLogViewer.
Achados do Omega 2.2 em 19–20/12 (11 logs, 45 janelas):
- O rpm/s, na mesma célula e no mesmo log, muda a falta só ±0,5%. A
  "subida pede mais" não é instantânea.
- O que explica é o excesso T lenta − IAT (+0,54 e −0,53 %/°C, quase iguais
  e opostos), com τ curto (5 min esquentando, 10 esfriando, recomeçando a
  cada log). Depois de calor parado (engarrafamento), o ar esfria rápido e o
  que esquentou parado não: fica até ~6% pobre. Com o ar esquentando, fica
  um pouco rico. A previsão fora da amostra cai de 3,3% (IAT + baro) para
  2,6%, mas o resultado depende de 3 logs de um dia só.
- Não explicado: o pobre que dura mais de 1 h depois do engarrafamento (+5%
  no início do log seguinte, +2% uma hora depois). Carregar a T lenta de um
  log para o outro piorou a previsão; pode ser a gasolina do tanque, que o
  IAT não enxerga.
- 21/12 (2 logs, 3 h, com paradas de 15 min em lenta de propósito)
  **derrubou o modelo do excesso**: nas paradas longas ficou pobre (+2 a
  +5%), onde ele previa rico. Repetiu o que é sólido: depois de
  engarrafamento fica pobre (+3 a +6%) por 30–60 min com o IAT já baixo, em
  todas as faixas de PW, da lenta ao PW > 5 ms. Isso descarta o bico quente
  (tempo de abertura pesaria mais na lenta) e aponta para a gasolina. Também
  houve trechos ricos só com vácuo (WOT igual): 1º engarrafamento do dia
  (−3%), as voltas depois da 1ª parada (−2%, contra as voltas iguais depois
  da 2ª) e a chegada depois de descida (lenta −5%); nenhum modelo térmico
  explica. Melhor variável única nos 3 dias: IAT com atraso de 10 min subindo
  e 160 descendo, +0,16 %/°C (validação por blocos de 30 min: 4,1% → 3,6%).
  Ainda não dá para patch de firmware.
- Sensor de IAT (21/12): parado em lenta, leva 1,5–2,5 min para começar a
  subir e depois sobe 1,1–1,4 °C/min sem estabilizar em 15 min; andando,
  desce com τ de 5,5–6 min depois de engarrafamento curto e 11,5 min depois
  do pesado. O τ muda com o tamanho do calor acumulado, então é calor
  guardado na caixa do filtro e no cofre, não atraso do sensor. O
  `ADCFILTER_IAT` (90, lido a 4 Hz) dá ~0,25 s e não tem nada a ver.
- O VSS está configurado na tune (5456 pulsos/km). Até 21/12 o log do efi
  não gravava a velocidade (engarrafamento só pela lenta); desde então grava
  `Wheel Speed (kph)` e `Gear`, e o `estado_termico.py` usa o VSS para o
  "parado" e mostra km/h e % parado por janela.
- Voltas iguais no mesmo percurso (21/12), 1ª volta com ar ~12 °C mais
  quente que a 2ª: diferença zero em 3 de 4 comparações (sessão 2, metades
  da estrada pós-engarrafamento, metades do log 2). Só a 1ª volta depois da
  1ª parada saiu rica (−2,8%, com vácuo; WOT igual). Dentro de blocos de 15–30
  min o IAT pede −0,06 a −0,10 %/°C além da tabela, intervalo cruzando zero:
  **a tabela de IAT atual (−0,1 %/°C) está dentro do que dá para medir entre
  26 e 66 °C**; abaixo e acima disso não há dado.
- No firmware, a tabela Fuel Temp Correction só vale com flex ligado, e o
  sensor de flex calcula `fuelTemp` pela largura do pulso (`timers.cpp`,
  `sensors.cpp:flexPulse` mede o tempo em nível baixo; fórmula GM/Continental
  1 ms = −40 °C, 5 ms = 125 °C). O sensor do carro, **06K907811B**, é o
  Continental A2C53390019 (VW/Audi), da mesma família do GM: 50–150 Hz para o
  etanol e largura do pulso para a temperatura. Ou seja, a Speeduino já lê a
  temperatura da gasolina sem patch nenhum — conferir na 1ª partida fria se
  `Fuel Temp` ≈ ambiente (há tabela de rusEFI com a largura caindo com a
  temperatura; se vier invertido, é polaridade). Na v0.4 o flex entra no D2
  (o VSS no D20, o KEY do HC-05 no D3: sem conflito). O efi grava
  `Fuel Temp`/`GfuelTemp` com o flex ligado, e o `estado_termico.py` compara
  a gasolina medida com a T lenta quando houver 4 logs com a coluna.

**Pendente, próximo passo natural**: pausar/retomar gravação da tela
principal (não só start/stop em Configurações) — deixa o usuário pausar em
trânsito/semáforo/oscilação e eliminar lixo na origem, sem precisar do
filtro pra isso depois.

## Arquivos

`MainActivity.java` (orquestra telas/threads/polling), `KnockWatch.java`,
`IgnitionChartView.java`, `LambdaChartView.java`, `DashboardView.java`,
`Elm327Manager.java`, `SpeeduinoManager.java`, `MslLogger.java`,
`ObdPid.java` (tabela de PIDs decodificáveis), `DeviceRoleManager.java` (qual
USB é o quê), `UsbSerialSession.java`, `GpsSpeedProvider.java`,
`AlertManager.java`.

## Versão web: repo `efi` (efi.rcaldas.com)

O porte para o navegador (que era a pasta `web/` daqui) virou o repo
`rcaldas-com/efi` em 12/2026, submódulo `efi/` da stack `rcaldas`
(`/var/rcaldas/rcaldas/efi`), com histórico preservado. Roda no
computador (WebSerial) e no celular Android (WebUSB, PWA). Arquitetura,
o que foi portado e o que falta: `CLAUDE.md` do efi. Mudança de protocolo,
PID ou coluna de log feita aqui no Android precisa ser repetida lá.

## Fora deste repo

`~/obd2` é este projeto. O app de manutenções (`car`) é outro repo com
`CLAUDE.md` próprio; se e como os dados de OBD2 entram lá nunca foi
reconfirmado — não assuma um plano de integração sem checar.
