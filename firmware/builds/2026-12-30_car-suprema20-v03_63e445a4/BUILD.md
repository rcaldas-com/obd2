# Build 2026-12-30_car-suprema20-v03_63e445a4

- **Versão base:** 202501.7 (oficial) — `202501.7-9-g63e445a4`
- **Branch / commit:** `car/suprema20-v03` @ `63e445a4df21` (tag `build/2026-12-30_car-suprema20-v03_63e445a4`)
- **Carro:** Omega Suprema 2.0
- **Placa da ECU:** Speeduino v0.3
- **Layout de placa no TunerStudio:** `v0.3` (a tune TEM que usar esse)
- **Notas:** Roda 60-2, centelha perdida, lenta PWM. Sem mudança de código própria: usa os patches comuns (falha em todo dente) e liga BARO_LOAD_WEIGHT. A baroFuelTable deste carro vale 100% em 88 kPa (altitude onde a VE foi acertada); não copiar a do Omega 2.2, que vale 104%.
- **Opções de compilação:** `-DMISSING_TOOTH_ALWAYS_CHECK_GAP` `-DBT_AT_CONFIG` `-DBARO_KEEP_ON_RESTART` `-DBARO_LOAD_WEIGHT`
- **Assinatura:** `speeduino 202501` — igual à do .ini oficial (TunerStudio aceita o .ini da 202501.7)
- **Uso:** Flash 89.8% (used 227976 bytes from 253952 bytes); RAM 93.0% (used 7621 bytes from 8192 bytes)
- **Toolchain:** PlatformIO atmelavr 5.3.0, toolchain-atmelavr 1.70300.191015 (env `megaatmega2560`)

## Patches sobre a 202501.7

- 48aa1e2b fix: homing do motor de passo também no modo Stepper Closed+Open loop
- d91dba98 feat: opção MISSING_TOOTH_ALWAYS_CHECK_GAP no decoder de dente faltante
- b1a2d92a feat: opção MISSING_TOOTH_SYNC_LOSS_ON_OVERCOUNT (desligada nas builds)
- 18f45fa5 build: metadados do base/202501.7 (tag, ambiente, opções ligadas)
- e946846a feat: opção BARO_LOAD_WEIGHT, correção barométrica ponderada pela carga
- dc3a2858 feat: opção BT_AT_CONFIG, configurar o Bluetooth do slot da v0.4 pela USB
- 25da0ab6 feat: BT_AT_CONFIG aciona o KEY do HC-05 também na v0.3 (D15)
- 1654e010 feat: BARO_KEEP_ON_RESTART, não ler vácuo como baro se a ECU reiniciar com o motor girando
- 63e445a4 build: metadados do carro Omega Suprema 2.0, com BARO_LOAD_WEIGHT

## Arquivos

- `firmware.hex` — sha256 `574aaa0abd63c50a25b72e79f70047e33a1af10d0e55d92e70b3b8497e09fa2f`
- `speeduino.ini` — sha256 `86b60fc11541da7c99ac5addcf109cccd915b7ed6c8c2e5809c9bade02911764` (reference/speeduino.ini do mesmo commit)
