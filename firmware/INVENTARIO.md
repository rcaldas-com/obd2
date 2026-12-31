# Inventário de firmware

Qual firmware está em qual carro, em qual versão de placa. A fonte é o **Histórico** (uma linha por gravação, mais nova embaixo); **Atual** é gerado dele — último registro de cada carro. Registrar com `./fw.py inventario registrar ...` ou pela tela de firmware do app web, ou à mão mantendo o formato da tabela.

## Atual

| Carro | Versão da placa | Build | Firmware | Desde |
|---|---|---|---|---|
| Omega 2.2 Preto | v0.4.4d SMD | 2026-11-29_car-omega22-v04_c15eb5a3 | 202501.7 + 5 commits (car/omega22-v04) | 2026-12-12 |
| Omega 3.6 V6 | v0.3 (IGN5/IGN6 adicionadas) | — | 202501.7 + IGN5/IGN6 (cópia manual em docs/speeduino/speeduino-202501.7_6ign) | 2026-04-28 |
| Suprema 2.0 | v0.3 | 2026-12-30_car-suprema20-v03_b2ccd8a0 | 202501.7 + 8 commits (car/suprema20-v03) | 2026-12-30 |

## Histórico

| Data | Carro | Versão da placa | Build | Firmware | Obs |
|---|---|---|---|---|---|
| 2026-04-28 | Omega 3.6 V6 | v0.3 (IGN5/IGN6 adicionadas) | — | 202501.7 + IGN5/IGN6 (cópia manual em docs/speeduino/speeduino-202501.7_6ign) | Anterior a este controle. Data = última modificação da cópia, não a da gravação (não registrada). |
| 2026-11-29 | Omega 2.2 Preto | v0.4 | 2026-11-29_car-omega22-v04_c15eb5a3 | 202501.7 + 5 commits (car/omega22-v04) |  |
| 2026-12-12 | Omega 2.2 Preto | v0.4.4d SMD | 2026-11-29_car-omega22-v04_c15eb5a3 | 202501.7 + 5 commits (car/omega22-v04) |  |
| 2026-12-30 | Suprema 2.0 | v0.3 | 2026-12-30_car-suprema20-v03_b2ccd8a0 | 202501.7 + 8 commits (car/suprema20-v03) |  |
