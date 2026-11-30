# Build 2026-11-29_car-omega36-v6_43ef660b

- **Versão base:** 202501.7 (oficial) — `202501.7-6-g43ef660b`
- **Branch / commit:** `car/omega36-v6` @ `43ef660b7297` (tag `build/2026-11-29_car-omega36-v6_43ef660b`)
- **Carro:** Omega 3.6 V6
- **Placa:** Speeduino v0.3 com IGN5 (D11) e IGN6 (D12) adicionadas
- **Layout de placa no TunerStudio:** `v0.3` (a tune TEM que usar esse)
- **Notas:** Bobinas individuais (wasted COP, 6 saídas). Só 3 canais de injeção (D11/D12 viraram ignição).
- **Opções de compilação:** `-DMISSING_TOOTH_ALWAYS_CHECK_GAP`
- **Assinatura:** `speeduino 202501` — igual à do .ini oficial (TunerStudio aceita o .ini da 202501.7)
- **Uso:** Flash 88.7% (used 225362 bytes from 253952 bytes); RAM 92.8% (used 7599 bytes from 8192 bytes)
- **Toolchain:** PlatformIO atmelavr 5.3.0, toolchain-atmelavr 1.70300.191015 (env `megaatmega2560`)

## Patches sobre a 202501.7

- 48aa1e2b fix: homing do motor de passo também no modo Stepper Closed+Open loop
- d91dba98 feat: opção MISSING_TOOTH_ALWAYS_CHECK_GAP no decoder de dente faltante
- b1a2d92a feat: opção MISSING_TOOTH_SYNC_LOSS_ON_OVERCOUNT (desligada nas builds)
- 18f45fa5 build: metadados do base/202501.7 (tag, ambiente, opções ligadas)
- 7f61c965 feat(omega36): IGN5/IGN6 nos pinos D11/D12 da placa v0.3
- 43ef660b build: metadados do carro Omega 3.6 V6

## Arquivos

- `firmware.hex` — sha256 `ea06bb2b944339bb329c3c88107c27c47cded6587f56bcf0a8cca72ff7eb0021`
- `speeduino.ini` — sha256 `86b60fc11541da7c99ac5addcf109cccd915b7ed6c8c2e5809c9bade02911764` (reference/speeduino.ini do mesmo commit)
