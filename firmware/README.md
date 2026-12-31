# Firmware Speeduino — versões, patches, build, gravação, inventário

Firmware das injeções (Arduino Mega 2560; placas v0.4.4d SMD, v0.4.3d THT e
a v0.3 do Omega 3.6). Tudo pela linha de comando (`fw.py` e atalhos) ou pela
tela **Firmware** do app efi (repo `rcaldas-com/efi`, Configurações → Firmware).

```
firmware/
  speeduino/        clone do oficial (repo próprio, ignorado aqui) — branches base/* e car/*
  fw.py             a ferramenta; fetch_release, build, flash, rebase = atalhos pra ela
  server.py         backend local da tela do efi (/api/fw/ via nginx do efi, serviço efi-fw)
  docker/           imagem com PlatformIO 6.1.18 (build e backend)
  releases/<v>/     .hex e .ini OFICIAIS baixados (referência / voltar atrás)
  builds/<id>/      firmware.hex + speeduino.ini + BUILD.md + build.json de cada build
  INVENTARIO.md     qual build está em qual carro/placa, desde quando
  sim/              simulação do decoder e teste de gravação sem placa
```

## Uso

```bash
cd firmware
./fw.py versoes                    # oficiais (speeduino.com) x o que tem aqui
./fetch_release 202501.7           # .hex/.ini oficiais -> releases/202501.7/
./fw.py branches                   # base/* e car/* com carro, placa, opções, patches
./build car/omega36-v03            # -> builds/<data>_car-omega36-v03_<commit>/
./flash                            # escolhe build, lista portas, confirma, grava (avrdude)
./fw.py inventario registrar --carro "Omega 2.2" --placa "v0.4.4d SMD" --build <id>
./rebase 202501.8                  # quando sair versão nova (ver abaixo)
./fw.py push                       # branches + tags build/* pro repo privado (depois de build/rebase)
```

App web (efi): `cd /var/rcaldas/rcaldas && docker compose up -d efi efi-fw`, abrir
`http://localhost:8420/firmware.html` (Chrome/Edge — a gravação é WebSerial). Compilar e
registrar passam pelo container `efi-fw`;
**gravar é no navegador**, com a placa na USB desta máquina. Rebase fica só na linha de comando
(conflito precisa de revisão).

## Clone e branches

- `speeduino/` é `github.com/speeduino/speeduino` (o `noisymime/speeduino` redireciona pra ele —
  mesmo repo), remote `upstream`. **Base de produção é sempre uma tag lançada**, nunca o master
  (reorganizado: decoders foram pra `src/decoders/`, idle pra `src/controllers/`).
- `base/<versão>` = tag oficial + patches comuns, um commit por patch, mais `rcaldas/base.conf`
  (tag, ambiente `megaatmega2560`, opções ligadas em todas as builds — passadas por
  `PLATFORMIO_BUILD_FLAGS`, sem tocar no `platformio.ini` oficial).
- `car/<carro>` = `base/` + mudanças do carro + `rcaldas/car.conf` (carro, placa, layout de placa
  que a tune tem que usar, `EXTRA_FLAGS` somadas às do `base.conf`). Hoje: `car/omega36-v03`
  (IGN5/IGN6 em D11/D12 da v0.3) e `car/omega22-v04` — este sem código próprio (60-2, centelha
  perdida e passo de 4 fios são tune, conferido em `~/docs/tuner/Omega_2.2_0.4`), só liga
  `BARO_LOAD_WEIGHT` no `EXTRA_FLAGS` (`car/suprema20-v03` idem, com o layout `v0.3`); o branch existe pra ter onde pôr opção/mudança do carro e
  pra build/inventário saírem com o nome do carro e o layout de placa (`v0.4`) no BUILD.md.
- Toda build marca o commit com a tag `build/<id>` — continua alcançável depois de rebase.
- Remote `origin` = `github.com/rcaldas-com/speeduino` (privado). `./fw.py push` manda
  `base/*`, `car/*`, `archive/*`, as tags `build/*` e as tags oficiais dos `base/` — rodar depois
  de build e de rebase (o backend web não faz push: não tem a chave SSH no container).

## Build

`./build <branch>` compila o que está **commitado** (worktree limpo em `.work/`) no container
`speeduino-fw:local` e gera `builds/<data>_<branch>_<commit>/`. Antes de compilar confere que a
assinatura gravada no firmware (`codeVersion` e resposta ao `Q`) é a mesma do `.ini` — é o que
faz o TunerStudio aceitar o `.ini` oficial da versão; build com assinatura diferente é recusada.
Nenhum patch atual muda o `.ini`.

Toolchain validado: a tag `202501.7` sem nada compilada aqui sai **byte a byte igual** ao `.hex`
oficial (`speeduino.com/fw/bin/202501.7.hex`) — atmelavr 5.3.0, avr-gcc 7.3.0.

## Gravação

- CLI: `avrdude -patmega2560 -cwiring -b115200 -D` (mesmos parâmetros do SpeedyLoader), avrdude do
  pacote do PlatformIO em `.pio-core`. Lembra de fechar o TunerStudio e salvar o `.msq`, lista as
  portas e pede "sim".
- Web: `src/js/stk500v2.js` do efi, STK500v2 direto pelo WebSerial, conferido contra o
  `stk500boot.c` do bootloader. Grava da página 0 em diante sem pular (o bootloader apaga páginas
  em sequência a partir de 0, não pela página escrita), confere lendo de volta, e depois pergunta
  a versão ao firmware novo (`S`).
- `sim/teste_gravacao.py`: emulador do bootloader validado com o avrdude real, e o gravador JS
  testado contra o mesmo emulador — os dois deixam na flash exatamente a imagem do `.hex`.
  **Ainda não gravado numa placa de verdade pelo navegador**: primeira vez, numa placa de bancada.

## EEPROM (backup e apagar)

`./fw.py eeprom ler` faz backup da EEPROM em `eeprom/<data>_backup.bin`; `./fw.py eeprom apagar` faz o
backup e deixa tudo 0xFF (chip novo: a 202501 reinicia as páginas com layout v0.4 e o TunerStudio manda
a tune de novo; as tabelas de calibração CLT/IAT/O2 têm que ser refeitas). Não dá pelo avrdude: o
`stk500boot.c` do Mega lê EEPROM do endereço errado depois do primeiro bloco. Então os dois comandos
gravam o `eeprom_tool/` (mini firmware que manda a EEPROM pela serial com soma de conferência e apaga sob
comando, sem tocar em pino) e **a Speeduino tem que ser gravada de volta depois** (`./flash`).
Testado no simavr (env `sim` do `eeprom_tool`) e usado na placa do Omega 2.2 em 2026-12-12 (backup +
apagar + regravação da Speeduino).

## Rebase pra versão nova

`./rebase <tag>`: `git fetch --tags upstream`, cria `base/<tag>` aplicando os patches do último
`base/` (cherry-pick, `BASE_TAG` atualizado) e leva cada `car/*` pra cima dele (os antigos ficam
em `archive/<versão>/car/*`). Nada fica pela metade — conflito aborta aquele branch e relata
commit e arquivos. Commit de correção com trailer `Upstream-Fix: <padrão>` é pulado se o padrão
já existe na tag nova ("já no oficial", em vez de conflito).

Testado: contra `202501-fixes` (futura 202501.8) aplica tudo limpo; contra o master, o homing é
reconhecido como já corrigido e o patch do decoder conflita (arquivo mudou de lugar) — vai
precisar de port à mão quando sair uma versão com essa reorganização.

## Gravador online (efi + car app)

O dono do carro grava pelo efi.rcaldas.com (`gravar.html`) o firmware homologado do carro, ligando
ou desligando só as opções que o admin liberou em car.rcaldas.com/dashboard/efi. Compilar continua
só aqui: a publicação já leva **todas as combinações** das opções que podem variar.

    ./fw.py publicar car/omega22-v04 --variar BARO_LOAD_WEIGHT,BT_AT_CONFIG --notas "..."
    ./fw.py publicados
    EFI_PUBLISH_TOKEN=... ./fw.py enviar <id>        # (EFI_PUBLISH_URL p/ outro destino, ex.: dev)

- `publicar`: worktree limpo do commit, as flags do `base.conf`/`car.conf` que não variam ficam
  fixas, e cada combinação das `--variar` (no máximo 5 = 32 compilações de ~7 s) vira um
  `publicados/<data>_<perfil>_<commit>/vNN.hex`, com `release.json` (opções com nome, descrição,
  aviso e padrão = se a flag está ligada no conf do carro; sha256 e uso de cada variante) e o
  `speeduino.ini`. Combinação com opção ligada sem a que ela `requer` não é compilada. Tag
  `pub/<id>` no commit (vai no `fw.py push`). A variante com as flags do conf é byte a byte a
  build normal do mesmo commit (conferido: `923fedff…` nas duas).
- **`opcoes.json`** é o catálogo: só flag que está nele pode variar; o texto aparece pro admin e pro
  dono do carro. Opção nova de patch → entrada nova aqui (`placas` = `pin_layout` em que faz
  sentido; `requer` = flags que precisam vir junto).
- `enviar` manda pro car app (`POST /api/efi/releases`, token `EFI_PUBLISH_TOKEN` igual ao do car).
  Chega como **rascunho**; publicar e configurar cada carro é no admin. Reenviar o mesmo id é
  recusado (409).
- Gravou pelo site → vira manutenção do carro no car app. O INVENTARIO.md continua sendo o registro
  daqui (gravações pela linha de comando/tela de dev).

### Tune do carro (base aprovada + ajustes do dono)

O admin manda a tune aprovada do carro (o `.msq` do projeto do TunerStudio); o dono mexe só em
alguns itens, dentro de limites, e grava pelo efi. Gravar por lá também desfaz o que tiver sido
mudado pelo TunerStudio.

    ./fw.py tune compilar ~/docs/tuner/Omega_2.2_0.4/CurrentTune.msq       # confere, salva em tunes/
    EFI_PUBLISH_TOKEN=... ./fw.py tune enviar <id do carro> <msq>       # base nova do carro

- `tune.py` lê o `[Constants]` do `speeduino.ini` da publicação (`--release`, padrão a última
  publicada; ou `--ini`), com os `#if` resolvidos pelo `ecuSettings` de
  `projectCfg/project.properties` do projeto (`--projeto`, padrão a pasta do `.msq`; ou
  `--settings CELSIUS,LAMBDA,...`), e converte cada valor do `.msq` pro byte da página
  (`bruto = round(valor/escala − translate)`, expressões de escala avaliadas pelo `[OutputChannels]`).
  Sai uma **máscara** por página: só os bytes que o `.msq` define são escritos, o resto fica como
  está na ECU. Conferido: o `.msq` de 12/12 compilado = a EEPROM lida no mesmo dia, 0 bytes
  diferentes em todas as páginas (o eixo de carga das tabelas fica invertido na EEPROM, na RAM não).
- `AJUSTES` em `tune.py` é o catálogo do que o dono pode mexer, com limite absoluto (o admin
  aperta por carro, nunca afrouxa): ventoinha liga (85–105 °C) e histerese (2–8 °C), só com o
  controle de ventoinha ligado na tune; corte de giro (3000–7000) e corte suave (2500–6900, pelo
  menos 100 abaixo do corte — `REGRAS`). Item novo = entrada nova aqui.
- O pacote leva a assinatura do firmware e o sha256 do `.ini`; o car só deixa gravar se o `.ini`
  for o da versão gravada no carro. Chega como base nova: limites e valores do dono continuam para
  os itens que ainda existem. Testes: `python3 -m unittest test_tune`.
- A gravação pelo efi (`tuneWriter.js`): lê tudo, manda backup pro servidor (`efi_tune_backup`, só
  se algo vai mudar), escreve na RAM só os bytes que mudam e lê de volta, e só então burn das
  páginas alteradas. Falhou antes do burn → desligar e ligar a ignição volta ao que era.
  **Ainda não testado numa ECU de verdade** (só com a ECU simulada): primeira vez na bancada, motor
  desligado, com um `.msq` salvo pelo TunerStudio antes.

## Patches comuns (base/202501.7)

1. **Homing do motor de passo no modo Stepper Closed+Open loop** ao passar de USB pra 12 V
   (`sensors.cpp` só testava STEP_CL/STEP_OL). Helper `isStepperIac()`, mesma ideia do master
   (PR #1484). `Upstream-Fix: isStepperIac`.
2. **`MISSING_TOOTH_ALWAYS_CHECK_GAP`** (ligada): com sync e ≥ 2000 rpm, procura a falha em todo
   dente; falha só vale se durar ≥ (faltam+2)/2 períodos médios da volta anterior; falha válida
   com contagem incompleta conta sync loss e ressincroniza ali. Abaixo de 2000 rpm ou sem sync, o
   caminho oficial. Sem a opção, o código compilado é o oficial (o patch só adiciona linhas).
3. **`MISSING_TOOTH_SYNC_LOSS_ON_OVERCOUNT`** (desligada; exige a 2): passou do nº de dentes sem
   achar a falha = sync loss em vez de assumir dente 1.
4. **`BARO_LOAD_WEIGHT`** (desligada no `base/`; ligada no `car/omega22-v04`): correção
   barométrica de combustível ponderada pela carga. O oficial aplica o % da `baroFuelTable` igual
   em qualquer carga; medido no Omega 2.2 a 90 kPa de baro, o motor pede ~+4-5% em carga leve
   (MAP/baro ~0,5) e só ~+1% perto de plena carga (~0,95) — gás residual/contrapressão de escape.
   Com a opção a tabela fica **calibrada para carga leve** e `correctionBaro()` aplica só uma
   fração dela:
   - `peso` = `BARO_LW_W_HI` com MAP/baro ≤ `BARO_LW_RATIO_LO`, `BARO_LW_W_LO` com MAP/baro ≥
     `BARO_LW_RATIO_HI`, linear entre os dois;
   - `efetivo = 100 + (tabela − 100) × peso / 100`, arredondado ao inteiro mais próximo (truncar
     faria +0,8% virar 0), saturado em 0..255. Só inteiros; tabela < 100 funciona igual
     (redução também é ponderada). `baro` = 0 (sem leitura) devolve a tabela.

   | constante | padrão | |
   |---|---|---|
   | `BARO_LW_RATIO_LO` | 55 | MAP/baro em %; abaixo disso, peso `W_HI` |
   | `BARO_LW_RATIO_HI` | 95 | acima disso, peso `W_LO` |
   | `BARO_LW_W_HI` | 100 | peso em % (tabela inteira) |
   | `BARO_LW_W_LO` | 20 | peso em % perto de plena carga |

   Exemplo com tabela 104 (+4%) a baro 90: MAP 45 → 104, MAP 72 → 102, MAP 88 → 101.
   Ligar: `EXTRA_FLAGS="-DBARO_LOAD_WEIGHT"` no `rcaldas/car.conf` do carro (ou no `BUILD_FLAGS`
   do `base.conf` pra todos); trocar uma constante: `-DBARO_LW_W_LO=30` etc. no mesmo lugar
   (`static_assert` recusa combinação fora de faixa ou que estouraria int16 no AVR). Nada muda no
   `.ini` nem em página/EEPROM; o canal **Gbaro** (`baroCorrection`) mostra o valor efetivo, então
   o log já registra quanto foi aplicado. Depende de MAP e baro coerentes: sensor de baro separado,
   ou baro lido pelo MAP na partida — com MAP descalibrado a razão sai errada. Sem a opção o
   `.hex` é byte a byte o mesmo de antes; com ela, +260 bytes de flash, RAM igual.
5. **`BT_AT_CONFIG`** (ligada no `base/`): configurar o HC-05/HC-06 do slot da v0.4 ou v0.3 pela USB,
   sem conversor USB-serial — tela de firmware do efi, seção "Bluetooth do slot"
   (`js/btConfig.js`). No slot J2 da v0.4.4d o módulo fica na **Serial0** (TXD→D0, RXD←D1 por
   divisor) e o EN/KEY do HC-05 no **D3**; na v0.3.7 é igual, mas o RXD vai direto no D1 (sem divisor) e o
   KEY no **D15** (RX da Serial3). O firmware escolhe pelo layout de placa da tune. Comando novo **`'Y'`** (protocolo novo, envelope com
   CRC): uma troca AT por comando — põe a Serial0 na velocidade pedida, sobe o KEY se pedido,
   manda o texto, junta a resposta (até o tempo máximo ou 150 ms de silêncio) e volta a 115200.
   Formato e códigos de status no cabeçalho de `speeduino/bt_at.h`. Quem decide o que mandar
   (detecção HC-05 × HC-06, sequência, CR/LF ou não) é o navegador, então módulo novo não exige
   firmware novo. Recusa com motor girando (bloqueia o laço por até ~6 s), se o comando não veio
   pela Serial0, com tooth/composite logger ligado, e só mexe no KEY com o pino livre: v0.4 (`pinMapping` 3)
   sem VVT2; v0.3 (`pinMapping` 2) com a Serial3 desligada e o D15 fora de uso na tune. Durante a troca o que vai pro módulo também chega no PC como lixo;
   o navegador acha o quadro da resposta pelo CRC. A implementação fica **no próprio `bt_at.h`**,
   incluído só pelo `comms.cpp`: um `.cpp` a mais, mesmo vazio, muda o `.hex` (ordem da ligação
   com LTO). Sem a opção o `.hex` é byte a byte o mesmo; com ela, +2,5 KB de flash e +20 B de RAM.
   Teste do parse no PC: `rcaldas/test/bt_at_test.cpp` (comando no cabeçalho). **Ainda sem teste
   na bancada** (mini AT do HC-05 com KEY alto, reset de volta ao modo de dados).

6. **`BARO_KEEP_ON_RESTART`** (ligada no `base/`; sem efeito com sensor de baro externo): sem sensor
   externo, o oficial lê o MAP no boot supondo o motor parado, usa como baro e grava na EEPROM. Se a
   ECU reiniciar com o motor girando, o vácuo do coletor vira baro até o motor parar (Suprema 2.0,
   30/12: 80 kPa no lugar de ~90). Com a opção, a leitura do boot é provisória: vale se for confirmada
   com o motor parado ou se o 1º RPM for de partida (< *Cranking RPM*); se o 1º RPM já for de motor
   funcionando, volta o último baro bom da EEPROM. Limite: esse último é o da última parada, não
   acompanha a altitude da viagem. Teste: `test/test_sensors/test_baro_restart.cpp`.

### Testes unitários do oficial

`test/test_fuel` (inclui os casos do patch 4) roda no simavr, no mesmo container da build:

    docker run --rm --user $(id -u):$(id -g) -e HOME=/tmp \
      -e PLATFORMIO_CORE_DIR=$PWD/.pio-core -v $PWD:$PWD -w $PWD/speeduino \
      -e PLATFORMIO_BUILD_FLAGS="-DMISSING_TOOTH_ALWAYS_CHECK_GAP -DBARO_LOAD_WEIGHT" \
      speeduino-fw:local pio test -e megaatmega2560_sim_unittest -f test_fuel

(o env nativo do `platformio.ini` ignora o `test_fuel`). 95/95 com `BARO_LOAD_WEIGHT`, 88/88 sem.

### Simulação (`sim/missing_tooth_sim.py`, port de `triggerPri_missingTooth` + `setFilter`)

Roda 60-2 a 3500 rpm, 1 pulso espúrio em cada posição × 19 frações do intervalo:

| filtro | variante | pior caso (ângulo errado com sync) | persistente | silenciosos |
|---|---|---|---|---|
| Off | oficial | 7,98 voltas (= até o fim da simulação) | 1102/1102 | 875 |
| Off | ALWAYS_CHECK_GAP | 1,00 volta | 0 | 0 |
| Medium | oficial | 7,29 voltas | 25/245 | 198 |
| Medium | ALWAYS_CHECK_GAP | 1,00 volta | 0 | 0 |

"Silencioso" = ângulo errado sem nenhum sync loss contado. Rampas sem ruído até 50.000 rpm/s:
nenhum falso positivo com ALWAYS_CHECK_GAP. A opção 3 ganha 1 dente no pior caso mas, em
aceleração forte (≥ 25.000 rpm/s na 36-1, ≥ 45.000 na 60-2), rejeita uma falha real e vira sync
loss de verdade — por isso desligada. Abaixo de 2000 rpm tudo idêntico ao oficial. A simulação
modela ignição não sequencial (os carros de hoje); com came, o próprio came corrige a fase.
