#!/usr/bin/env python3
"""
Emulador do bootloader STK500v2 do Arduino Mega 2560 — port do que importa
de stk500boot.c (framework-arduino-avr/bootloaders/stk500v2), pra testar
gravação sem placa:

  - parser de mensagem (ESC, seq, tamanho, TOKEN, dados, XOR) — seq tem que
    ser 1 ou igual ao seqNum atual, senão a mensagem é ignorada;
  - CMD_PROGRAM_FLASH_ISP apaga a página `eraseAddress` (que só anda pra
    frente, 256 bytes por comando, começando em 0) e não a página do
    endereço escrito — gravar fora de ordem ou pulando página corrompe,
    igual na placa;
  - leitura/escrita/assinatura (1E 98 01), LEAVE_PROGMODE encerra;
  - EEPROM com o mesmo defeito do original: escrita em address>>1, leitura
    em address (sem dividir) — leitura depois de um LOAD_ADDRESS diferente
    de 0 sai do endereço dobrado. Por isso o fw.py não usa avrdude pra
    EEPROM (usa eeprom_tool/).

Uso:
    stk500v2_emulador.py --pty      cria um pseudo-terminal e imprime o
                                    caminho (pro avrdude -P), fica até sair
    stk500v2_emulador.py --stdio    fala por stdin/stdout (pro teste do JS)
    ... --dump saida.bin            ao sair (LEAVE_PROGMODE), grava a flash
    ... --eeprom eeprom.bin         EEPROM persistente: lê ao iniciar (se
                                    existir) e grava ao sair
"""

import argparse
import os
import sys

MESSAGE_START, TOKEN = 0x1B, 0x0E
CMD_SIGN_ON, CMD_SET_PARAMETER, CMD_GET_PARAMETER = 0x01, 0x02, 0x03
CMD_LOAD_ADDRESS = 0x06
CMD_ENTER_PROGMODE_ISP, CMD_LEAVE_PROGMODE_ISP, CMD_CHIP_ERASE_ISP = 0x10, 0x11, 0x12
CMD_PROGRAM_FLASH_ISP, CMD_READ_FLASH_ISP = 0x13, 0x14
CMD_PROGRAM_EEPROM_ISP, CMD_READ_EEPROM_ISP = 0x15, 0x16
CMD_READ_FUSE_ISP, CMD_READ_LOCK_ISP, CMD_READ_SIGNATURE_ISP = 0x18, 0x1A, 0x1B
CMD_SPI_MULTI = 0x1D
STATUS_CMD_OK, STATUS_CMD_FAILED = 0x00, 0xC0
SIGNATURE = 0x1E9801          # ATmega2560
SPM_PAGESIZE = 256
FLASH = 256 * 1024
APP_END = 0x3E000             # bootloader de 8 KB no fim
FUSES = {'low': 0xFF, 'high': 0xD8, 'ext': 0xFD, 'lock': 0xCF}


class Bootloader:
    def __init__(self):
        self.flash = bytearray(b'\xff' * FLASH)
        self.eeprom = bytearray(b'\xff' * 4096)
        self.address = 0
        self.erase_address = 0
        self.seq = 0
        self.leave = False
        self.estado = 'START'
        self.buf = bytearray()
        self.paginas_escritas = 0

    def recebe(self, c):
        """Um byte do UART; devolve a resposta (bytes) quando fecha mensagem."""
        e = self.estado
        if e == 'START':
            if c == MESSAGE_START:
                self.estado, self.ck = 'SEQ', MESSAGE_START
        elif e == 'SEQ':
            if c == 1 or c == self.seq:
                self.seq, self.estado = c, 'SIZE1'
                self.ck ^= c
            else:
                self.estado = 'START'
        elif e == 'SIZE1':
            self.tam, self.estado = c << 8, 'SIZE2'
            self.ck ^= c
        elif e == 'SIZE2':
            self.tam |= c
            self.estado = 'TOKEN'
            self.ck ^= c
        elif e == 'TOKEN':
            if c == TOKEN:
                self.estado, self.buf = 'DATA', bytearray()
                self.ck ^= c
            else:
                self.estado = 'START'
        elif e == 'DATA':
            self.buf.append(c)
            self.ck ^= c
            if len(self.buf) == self.tam:
                self.estado = 'CHECK'
        elif e == 'CHECK':
            self.estado = 'START'
            if c == self.ck:
                return self.processa(self.buf)
        return b''

    def processa(self, m):
        cmd = m[0]
        r = bytearray([cmd])
        if cmd == CMD_SPI_MULTI:
            if m[4] == 0x30:
                ans = (SIGNATURE >> (8 * (2 - min(m[6], 2)))) & 0xFF
            elif m[4] == 0x50:
                ans = FUSES['low']
            elif m[4] == 0x58:
                ans = FUSES['high']
            else:
                ans = 0
            r += bytes([STATUS_CMD_OK, 0, m[4], 0, ans, STATUS_CMD_OK])
        elif cmd == CMD_SIGN_ON:
            r += bytes([STATUS_CMD_OK, 8]) + b'AVRISP_2'
        elif cmd == CMD_GET_PARAMETER:
            r += bytes([STATUS_CMD_OK, {0x90: 0x0F, 0x91: 0x02, 0x92: 0x0A}.get(m[1], 0)])
        elif cmd in (CMD_LEAVE_PROGMODE_ISP, CMD_SET_PARAMETER, CMD_ENTER_PROGMODE_ISP):
            if cmd == CMD_LEAVE_PROGMODE_ISP:
                self.leave = True
            r.append(STATUS_CMD_OK)
        elif cmd == CMD_READ_SIGNATURE_ISP:
            idx = min(m[4], 2)
            r += bytes([STATUS_CMD_OK, (SIGNATURE >> (8 * (2 - idx))) & 0xFF, STATUS_CMD_OK])
        elif cmd == CMD_READ_LOCK_ISP:
            r += bytes([STATUS_CMD_OK, FUSES['lock'], STATUS_CMD_OK])
        elif cmd == CMD_READ_FUSE_ISP:
            f = (FUSES['ext'] if m[3] == 0x08 else FUSES['low']) if m[2] == 0x50 else FUSES['high']
            r += bytes([STATUS_CMD_OK, f, STATUS_CMD_OK])
        elif cmd == CMD_CHIP_ERASE_ISP:
            self.erase_address = 0
            r.append(STATUS_CMD_FAILED)       # "issue 543": o original devolve FAILED
        elif cmd == CMD_LOAD_ADDRESS:
            self.address = ((m[1] << 24 | m[2] << 16 | m[3] << 8 | m[4]) << 1) & 0xFFFFFFFF
            r.append(STATUS_CMD_OK)
        elif cmd in (CMD_PROGRAM_FLASH_ISP, CMD_PROGRAM_EEPROM_ISP):
            size = m[1] << 8 | m[2]
            dados = m[10:10 + size]
            if cmd == CMD_PROGRAM_FLASH_ISP:
                if self.erase_address < APP_END:
                    p = self.erase_address
                    self.flash[p:p + SPM_PAGESIZE] = b'\xff' * SPM_PAGESIZE
                    self.erase_address += SPM_PAGESIZE
                # boot_page_fill/boot_page_write: escrever num byte não
                # apagado só consegue zerar bits (AND), como na flash real
                for i, b in enumerate(dados):
                    a = self.address + i
                    if a < APP_END:
                        self.flash[a] &= b
                self.address += size
                self.paginas_escritas += 1
            else:
                for i, b in enumerate(dados):
                    self.eeprom[(self.address >> 1) + i] = b
                self.address += 2 * size
            r.append(STATUS_CMD_OK)
        elif cmd in (CMD_READ_FLASH_ISP, CMD_READ_EEPROM_ISP):
            size = m[1] << 8 | m[2]
            r.append(STATUS_CMD_OK)
            if cmd == CMD_READ_FLASH_ISP:
                r += self.flash[self.address:self.address + size]
                self.address += size
            else:
                a = self.address
                r += self.eeprom[a:a + size]
                self.address += size
            r.append(STATUS_CMD_OK)
        else:
            r.append(STATUS_CMD_FAILED)
        out = bytearray([MESSAGE_START, self.seq, len(r) >> 8, len(r) & 0xFF, TOKEN]) + r
        ck = 0
        for b in out:
            ck ^= b
        out.append(ck)
        self.seq = (self.seq + 1) & 0xFF
        return bytes(out)


def roda(fd_in, fd_out, bl):
    while not bl.leave:
        try:
            dados = os.read(fd_in, 4096)
        except OSError:
            break
        if not dados:
            break
        for c in dados:
            resp = bl.recebe(c)
            if resp:
                os.write(fd_out, resp)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--pty', action='store_true')
    g.add_argument('--stdio', action='store_true')
    ap.add_argument('--dump')
    ap.add_argument('--eeprom')
    a = ap.parse_args()
    bl = Bootloader()
    if a.eeprom and os.path.exists(a.eeprom):
        d = open(a.eeprom, 'rb').read()
        bl.eeprom[:len(d)] = d
    if a.pty:
        import pty
        import tty
        mestre, escravo = pty.openpty()
        tty.setraw(escravo)
        print(os.ttyname(escravo), flush=True)
        roda(mestre, mestre, bl)
    else:
        roda(sys.stdin.fileno(), sys.stdout.fileno(), bl)
    if a.dump:
        open(a.dump, 'wb').write(bl.flash[:APP_END])
    if a.eeprom:
        open(a.eeprom, 'wb').write(bl.eeprom)
    print(f'emulador: saiu (LEAVE={bl.leave}), {bl.paginas_escritas} páginas escritas',
          file=sys.stderr, flush=True)


if __name__ == '__main__':
    main()
