#!/usr/bin/env python3
"""
Converte log binário do TunerStudio (.mlg, formato MLVLG v1/v2) em .msl
(texto separado por tab, mesmo layout que o TunerStudio exporta), pra usar
no ve_filter.py e nas análises sem passar pelo conversor do TS.

Formato (MegaLogViewer "MLG binary"):
  cabeçalho  'MLVLG\\0', versão U16, timestamp U32, [v2: infoStart U32],
             dataBegin U32, recordLength U16, nFields U16 (big-endian)
  campo      tipo U8, nome[34], unidade[10], estilo U8, escala F32,
             transform F32, dígitos S8, [v2: categoria[34]]
             valor = (bruto + transform) * escala
  registro   bloco U8 (0 = dados, 1 = marcador), contador U8, tempo U16,
             dados (recordLength bytes) + CRC U8 | marcador: mensagem[50]

Uso:
    python3 mlg2msl.py log.mlg [saida.msl]
"""

import struct
import sys

TIPOS = {0: '>B', 1: '>b', 2: '>H', 3: '>h', 4: '>I', 5: '>i', 6: '>q', 7: '>f',
         10: '>B', 11: '>H', 12: '>I',
         # 16: campo de bits do TS 3.6 (ex.: Engine Prot. RPM/CLT), 1 byte; os
         # nomes dos bits ficam na área de info — sai como um byte cru
         16: '>B'}


def ler_mlg(caminho):
    d = open(caminho, 'rb').read()
    if d[:6] != b'MLVLG\x00':
        raise ValueError('não é um .mlg (MLVLG)')
    versao = struct.unpack('>H', d[6:8])[0]
    if versao == 2:
        _, _, inicio, reclen, nf = struct.unpack('>IIIHH', d[8:24])
        pos, tam_campo = 24, 89
    else:
        _, inicio, reclen, nf = struct.unpack('>IIHH', d[8:20])
        pos, tam_campo = 20, 55
    campos = []
    for _ in range(nf):
        c = d[pos:pos + tam_campo]
        tipo = c[0]
        nome = c[1:35].split(b'\0')[0].decode('latin-1') or f'bits{len(campos)}'
        unid = c[35:45].split(b'\0')[0].decode('latin-1')
        escala, transf = struct.unpack('>ff', c[46:54])
        digitos = struct.unpack('>b', c[54:55])[0]
        if tipo == 16:
            escala, transf, digitos = 1.0, 0.0, 0
        campos.append((tipo, nome, unid, escala, transf, digitos))
        pos += tam_campo
    soma = sum(struct.calcsize(TIPOS[c[0]]) for c in campos)
    if soma != reclen:
        raise ValueError(f'campos somam {soma} bytes, registro tem {reclen}')
    linhas = []
    p = inicio
    while p + 4 <= len(d):
        bloco = d[p]
        if bloco == 0:
            reg = d[p + 4:p + 4 + reclen]
            if len(reg) < reclen:
                break
            o, vals = 0, []
            for tipo, _, _, escala, transf, _ in campos:
                fmt = TIPOS[tipo]
                n = struct.calcsize(fmt)
                bruto = struct.unpack(fmt, reg[o:o + n])[0]
                o += n
                vals.append((bruto + transf) * escala)
            linhas.append(vals)
            p += 4 + reclen + 1
        elif bloco == 1:
            p += 4 + 50
        else:
            break
    return campos, linhas


def escrever_msl(campos, linhas, saida, origem):
    with open(saida, 'w', encoding='utf-8') as f:
        f.write(f'"convertido de {origem} por mlg2msl.py"\n"MLG binário"\n#\n')
        f.write('\t'.join(c[1] for c in campos) + '\n')
        f.write('\t'.join(c[2] for c in campos) + '\n')
        for v in linhas:
            f.write('\t'.join(f'{x:.{max(c[5], 0)}f}' if c[5] >= 0 else f'{x:g}'
                              for x, c in zip(v, campos)) + '\n')


if __name__ == '__main__':
    ent = sys.argv[1]
    sai = sys.argv[2] if len(sys.argv) > 2 else ent.rsplit('.', 1)[0] + '.msl'
    campos, linhas = ler_mlg(ent)
    escrever_msl(campos, linhas, sai, ent.rsplit('/', 1)[-1])
    print(f'{len(linhas)} registros, {len(campos)} campos -> {sai}')
