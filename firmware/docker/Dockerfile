# Ambiente de build do firmware Speeduino: Python + PlatformIO com versão
# fixa (o host não tem python3-venv, e assim a build não depende do que
# estiver instalado na máquina). Toolchain/plataforma ficam no
# PLATFORMIO_CORE_DIR montado de fora (firmware/.pio-core), pra não baixar
# de novo a cada build. Também roda o backend local do app web (server.py).
# libelf1: o simavr do PlatformIO (testes em megaatmega2560_sim_unittest)
# linka nela e a imagem slim não traz.
FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates libelf1 \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir platformio==6.1.18
ENV PLATFORMIO_CORE_DIR=/pio-core \
    PLATFORMIO_NO_ANSI=1 \
    PYTHONUNBUFFERED=1
WORKDIR /firmware
