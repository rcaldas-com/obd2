#!/usr/bin/env python3
"""
Testa gravação sem placa, contra o emulador do bootloader do Mega 2560
(stk500v2_emulador.py):

  avrdude  o avrdude real (pacote do PlatformIO, o mesmo do SpeedyLoader)
           por um pseudo-terminal — valida que o EMULADOR se comporta como
           o bootloader que o avrdude espera;
  js       o gravador do app web (web/src/js/stk500v2.js) rodando em Node
           (container node), falando com o emulador por stdin/stdout —
           valida o GRAVADOR contra o mesmo emulador.

Os dois têm que deixar na flash exatamente a imagem do .hex.

Uso:
    teste_gravacao.py [avrdude|js|tudo] [arquivo.hex]
"""

import os
import subprocess
import sys
import tempfile

AQUI = os.path.dirname(os.path.abspath(__file__))
FW = os.path.dirname(AQUI)
EMU = os.path.join(AQUI, 'stk500v2_emulador.py')
APP_END = 0x3E000
NODE = 'node:22.11.0-alpine'


def imagem_hex(caminho):
    img = bytearray(b'\xff' * APP_END)
    base = 0
    for ln in open(caminho):
        ln = ln.strip()
        if not ln.startswith(':'):
            continue
        b = bytes.fromhex(ln[1:])
        n, a, t = b[0], (b[1] << 8) | b[2], b[3]
        if t == 0:
            img[base + a:base + a + n] = b[4:4 + n]
        elif t == 2:
            base = ((b[4] << 8) | b[5]) << 4
        elif t == 4:
            base = ((b[4] << 8) | b[5]) << 16
    return bytes(img)


def confere(nome, dump, hexp):
    ok = open(dump, 'rb').read() == imagem_hex(hexp)
    print(f'{nome}: flash do emulador {"==" if ok else "!="} imagem do .hex -> {"OK" if ok else "FALHOU"}')
    return ok


def teste_avrdude(hexp, tmp):
    dump = os.path.join(tmp, 'avrdude.bin')
    emu = subprocess.Popen([sys.executable, EMU, '--pty', '--dump', dump],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    pty = emu.stdout.readline().strip()
    av = os.path.join(FW, '.pio-core', 'packages', 'tool-avrdude')
    # -c stk500v2: mesmo protocolo do -c wiring, sem o pulso de DTR (que não
    # existe num pty); o resto do que o SpeedyLoader passa, igual
    cmd = [os.path.join(av, 'avrdude'), '-patmega2560', '-C', os.path.join(av, 'avrdude.conf'),
           '-cstk500v2', '-b115200', '-P', pty, '-D', f'-Uflash:w:{hexp}:i']
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if r.returncode != 0:
        print(r.stderr[-2000:])
    emu.wait(timeout=10)
    print('   ' + emu.stderr.read().strip())
    return r.returncode == 0 and confere('avrdude', dump, hexp)


def teste_js(hexp, tmp):
    dump = os.path.join(tmp, 'js.bin')
    web_js = os.path.join(os.path.dirname(FW), 'web', 'src', 'js')
    # node no container, emulador no host: o container fala com o emulador
    # pelos pipes do próprio docker run (stdin/stdout), e o emulador roda
    # num processo à parte ligado a eles
    node = subprocess.Popen(['docker', 'run', '--rm', '-i', '-v', f'{web_js}:/js:ro', '-v', f'{AQUI}:/sim:ro',
                             '-v', f'{hexp}:/fw.hex:ro', NODE, 'node', '/sim/teste_stk500v2.mjs', '/fw.hex'],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    emu = subprocess.Popen([sys.executable, EMU, '--stdio', '--dump', dump],
                           stdin=node.stdout, stdout=node.stdin, stderr=subprocess.PIPE, text=True)
    node.stdout.close()
    node.stdin.close()
    err_node = node.stderr.read()
    node.wait(timeout=300)
    emu.wait(timeout=10)
    print('   ' + err_node.decode().strip().replace('\n', '\n   '))
    print('   ' + emu.stderr.read().strip())
    return node.returncode == 0 and confere('js', dump, hexp)


def main():
    qual = sys.argv[1] if len(sys.argv) > 1 else 'tudo'
    hexp = os.path.abspath(sys.argv[2] if len(sys.argv) > 2 else
                           os.path.join(FW, 'releases', '202501.7', 'firmware.hex'))
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        if qual in ('avrdude', 'tudo'):
            ok &= teste_avrdude(hexp, tmp)
        if qual in ('js', 'tudo'):
            ok &= teste_js(hexp, tmp)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
