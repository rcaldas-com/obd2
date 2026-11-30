# Build 2026-11-29_car-omega22-v04_c15eb5a3

- **Versão base:** 202501.7 (oficial) — `202501.7-5-gc15eb5a3`
- **Branch / commit:** `car/omega22-v04` @ `c15eb5a3b18b` (tag `build/2026-11-29_car-omega22-v04_c15eb5a3`)
- **Carro:** Omega 2.2
- **Placa:** Speeduino v0.4 (v0.4.4d SMD ou v0.4.3d THT)
- **Layout de placa no TunerStudio:** `v0.4` (a tune TEM que usar esse)
- **Notas:** Roda 60-2, centelha perdida, motor de passo de 4 fios. Sem mudança de código própria: usa os patches comuns (homing do passo, falha em todo dente).
- **Opções de compilação:** `-DMISSING_TOOTH_ALWAYS_CHECK_GAP`
- **Assinatura:** `speeduino 202501` — igual à do .ini oficial (TunerStudio aceita o .ini da 202501.7)
- **Uso:** Flash 88.7% (used 225360 bytes from 253952 bytes); RAM 92.8% (used 7599 bytes from 8192 bytes)
- **Toolchain:** PlatformIO atmelavr 5.3.0, toolchain-atmelavr 1.70300.191015 (env `megaatmega2560`)

## Patches sobre a 202501.7

- 48aa1e2b fix: homing do motor de passo também no modo Stepper Closed+Open loop
- d91dba98 feat: opção MISSING_TOOTH_ALWAYS_CHECK_GAP no decoder de dente faltante
- b1a2d92a feat: opção MISSING_TOOTH_SYNC_LOSS_ON_OVERCOUNT (desligada nas builds)
- 18f45fa5 build: metadados do base/202501.7 (tag, ambiente, opções ligadas)
- c15eb5a3 build: metadados do carro Omega 2.2

## Arquivos

- `firmware.hex` — sha256 `39645f0d7a2b664821b66da0e43b723abf529da9a664c2e63d3f908d4ac987a2`
- `speeduino.ini` — sha256 `86b60fc11541da7c99ac5addcf109cccd915b7ed6c8c2e5809c9bade02911764` (reference/speeduino.ini do mesmo commit)
