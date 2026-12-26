"""Tune da Speeduino: .msq do TunerStudio -> páginas da ECU (bytes), pelo
speeduino.ini da versão do firmware.

É a base aprovada de cada carro (etapa 3 do portal): o efi grava essas
páginas na ECU com a sobreposição dos ajustes que o dono pode fazer
(ventoinha, corte de giro), sempre dentro de limites. Compilar fica aqui no
dev porque o .msq guarda valores em unidade de gente (°C, rpm, ms) e só o ini
da versão diz offset, tipo, escala e deslocamento de cada um — inclusive
escala por expressão ({0.1 / stoich}, {fuelLoadRes}) e variante por
configuração do projeto (#if CELSIUS / LAMBDA, de ecuSettings no
project.properties).

Saída (pacote):
- páginas 1..nPages: `dados` (bytes) + `mascara` (bits que a tune define;
  o resto do byte e os bytes de fora ficam como estão na ECU);
- `ajustes`: os parâmetros que o dono pode mexer, com página/offset/escala
  pra o car app aplicar o valor por cima, o valor da base, o limite absoluto
  (catálogo daqui) e o limite padrão por carro (o admin aperta, nunca alarga
  além do absoluto).

Uso: `fw.py tune compilar <msq> [--ini X] [--projeto DIR]` (mostra e salva o
pacote) e `fw.py tune enviar <carro> <msq> ...`.
"""
import base64
import gzip
import hashlib
import math
import os
import re
import struct
import xml.etree.ElementTree as ET

TIPOS = {  # struct, bytes, mínimo, máximo
    'U08': ('B', 1, 0, 0xFF), 'S08': ('b', 1, -0x80, 0x7F),
    'U16': ('H', 2, 0, 0xFFFF), 'S16': ('h', 2, -0x8000, 0x7FFF),
    'U32': ('I', 4, 0, 0xFFFFFFFF), 'S32': ('i', 4, -0x80000000, 0x7FFFFFFF),
}

# Parâmetros que o dono do carro pode ajustar. `limite` é o absoluto (nem o
# admin passa disso); `padrao(base)` é o limite que o carro recebe ao ter a
# base definida — o admin pode apertar ou abrir até o absoluto. `quando`:
# só entra no pacote se a tune usa a função (ventoinha liga/desliga).
AJUSTES = {
    'fanSP': {
        'nome': 'Ventoinha liga em', 'unidade': '°C', 'passo': 1,
        'limite': (85, 105), 'padrao': lambda b: (85, 105),
        'quando': ('fanEnable', 1),  # "On/Off"
        'ajuda': 'Temperatura da água em que a ventoinha liga.',
    },
    'fanHyster': {
        'nome': 'Ventoinha desliga depois de cair', 'unidade': '°C', 'passo': 1,
        'limite': (2, 8), 'padrao': lambda b: (2, 8),
        'quando': ('fanEnable', 1),
        'ajuda': 'Quantos graus abaixo do "liga" a ventoinha desliga.',
    },
    'hardRevLim': {
        'nome': 'Corte de giro', 'unidade': 'rpm', 'passo': 100,
        'limite': (3000, 7000),
        # Padrão: até 2000 rpm abaixo da base, nunca acima dela (subir o
        # corte além do aprovado só o admin libera).
        'padrao': lambda b: (max(3000, b - 2000), b),
        'ajuda': 'Rotação em que a injeção corta (limitador).',
    },
    'SoftRevLim': {
        'nome': 'Corte suave', 'unidade': 'rpm', 'passo': 100,
        'limite': (2500, 6900),
        'padrao': lambda b: (max(2500, b - 2000), b),
        'ajuda': 'Rotação em que começa o corte suave (atraso de ponto), antes do corte de giro.',
    },
}
# Regras entre ajustes: a <= b - folga.
REGRAS = [
    {'a': 'SoftRevLim', 'b': 'hardRevLim', 'folga': 100,
     'texto': 'o corte suave tem de ficar pelo menos 100 rpm abaixo do corte de giro'},
]


class ErroTune(Exception):
    pass


# ------------------------------------------------------------------ ini
def _split_campos(s):
    """Divide por vírgula respeitando aspas, {} e []."""
    out, cur, prof, aspas = [], [], 0, False
    for ch in s:
        if aspas:
            cur.append(ch)
            if ch == '"':
                aspas = False
            continue
        if ch == '"':
            aspas = True
        elif ch in '{[(':
            prof += 1
        elif ch in '}])':
            prof -= 1
        elif ch == ',' and prof == 0:
            out.append(''.join(cur).strip())
            cur = []
            continue
        cur.append(ch)
    if cur or out:
        out.append(''.join(cur).strip())
    return out


def _sem_comentario(linha):
    aspas = False
    for i, ch in enumerate(linha):
        if ch == '"':
            aspas = not aspas
        elif ch == ';' and not aspas:
            return linha[:i]
    return linha


def ler_ini(caminho, settings):
    """Linhas ativas do ini (com #if/#else/#endif/#set/#unset resolvidos) por
    seção, e os #define."""
    settings = set(settings)
    secoes, defines = {}, {}
    pilha = []  # (ativo_do_bloco, já_teve_ramo_verdadeiro, pai_ativo)
    ativo = True
    secao = None
    with open(caminho, encoding='latin-1') as f:
        for bruta in f:
            linha = _sem_comentario(bruta).strip()
            if not linha:
                continue
            if linha.startswith('#'):
                partes = linha.split(None, 1)
                d = partes[0]
                arg = partes[1].strip() if len(partes) > 1 else ''
                if d == '#if':
                    cond = arg in settings
                    pilha.append((ativo, cond))
                    ativo = ativo and cond
                elif d == '#else':
                    pai, cond = pilha[-1]
                    ativo = pai and not cond
                elif d == '#endif':
                    ativo, _ = pilha.pop()
                elif not ativo:
                    pass
                elif d == '#set':
                    settings.add(arg)
                elif d == '#unset':
                    settings.discard(arg)
                elif d == '#define':
                    nome, _, val = arg.partition('=')
                    defines[nome.strip()] = val.strip()
                continue
            if not ativo:
                continue
            m = re.fullmatch(r'\[(\w+)\]', linha)
            if m:
                secao = m.group(1)
                secoes.setdefault(secao, [])
                continue
            if secao:
                secoes[secao].append(linha)
    if pilha:
        raise ErroTune('ini com #if sem #endif')
    return secoes, defines


def _expande(lista, defines, prof=0):
    out = []
    for item in lista:
        if item.startswith('$') and item[1:] in defines and prof < 20:
            out += _expande(_split_campos(defines[item[1:]]), defines, prof + 1)
        else:
            out.append(item)
    return out


def _num_ou_expr(s):
    s = s.strip()
    if s.startswith('{') and s.endswith('}'):
        return ('expr', s[1:-1].strip())
    try:
        return float(s)
    except ValueError:
        return ('expr', s)


def _unq(s):
    s = s.strip()
    return s[1:-1] if len(s) >= 2 and s[0] == '"' and s[-1] == '"' else s


def constantes(secoes, defines):
    """[Constants] -> (cabecalho, {nome: definição}). Definição:
    {pagina, tipo, offset, forma ('scalar'|'array'|'bits'), dims, bits,
    unidade, escala, deslocamento, lo, hi, digitos, opcoes}."""
    cab, consts = {}, {}
    pagina, ultimo_offset = None, 0
    for linha in secoes.get('Constants', []):
        nome, _, resto = linha.partition('=')
        nome, resto = nome.strip(), resto.strip()
        if nome == 'page':
            pagina = int(resto)
            continue
        campos = _split_campos(resto)
        forma = campos[0] if campos else ''
        if forma not in ('scalar', 'array', 'bits', 'string'):
            cab[nome] = resto
            continue
        if pagina is None:
            raise ErroTune(f'{nome}: constante antes de "page ="')
        if forma == 'string':
            continue  # nenhuma string em página na Speeduino; ignorada
        tipo = campos[1]
        off_txt = campos[2]
        offset = ultimo_offset if off_txt == 'lastOffset' else int(off_txt)
        ultimo_offset = offset
        d = {'pagina': pagina, 'tipo': tipo, 'offset': offset, 'forma': forma}
        if forma == 'bits':
            m = re.fullmatch(r'\[(\d+):(\d+)\]', campos[3].replace(' ', ''))
            d['bits'] = (int(m.group(1)), int(m.group(2)))
            # Cada texto entre aspas (ou $macro) é uma opção, seja qual for o
            # separador: o ini oficial tem '"Generic (Fixed List)". "Generic
            # (ini File)".' (ponto no lugar de vírgula) e o TunerStudio aceita
            # — dividir por vírgula juntava três opções e deslocava o índice.
            itens = re.findall(r'"[^"]*"|\$\w+', ', '.join(campos[4:]))
            d['opcoes'] = [_unq(o) for o in _expande(itens, defines)]
        else:
            i = 3
            if forma == 'array':
                dims = campos[3].strip()[1:-1].replace(' ', '')
                r, _, c = dims.partition('x')
                d['dims'] = (int(r), int(c) if c else 1)
                i = 4
            d['unidade'] = campos[i] if i < len(campos) else ''
            d['escala'] = _num_ou_expr(campos[i + 1]) if i + 1 < len(campos) else 1.0
            d['deslocamento'] = _num_ou_expr(campos[i + 2]) if i + 2 < len(campos) else 0.0
            d['lo'] = _num_ou_expr(campos[i + 3]) if i + 3 < len(campos) else None
            d['hi'] = _num_ou_expr(campos[i + 4]) if i + 4 < len(campos) else None
            d['digitos'] = _num_ou_expr(campos[i + 5]) if i + 5 < len(campos) else 0
        consts[nome] = d
    return cab, consts


def expressoes(secoes):
    """Variáveis calculadas (`nome = { expr }`) de [OutputChannels] e
    [PcVariables] — usadas em escalas como {fuelLoadRes}."""
    out = {}
    for sec in ('PcVariables', 'OutputChannels'):
        for linha in secoes.get(sec, []):
            m = re.fullmatch(r'(\w+)\s*=\s*\{(.*)\}', linha)
            if m:
                out[m.group(1)] = m.group(2).strip()
    return out


# ------------------------------------------------------------ expressões
_TOKEN = re.compile(r'\s*(?:(\d+\.\d*|\.\d+|\d+)|(\w+)|(\|\||&&|==|!=|<=|>=|<<|>>|[-+*/%()?:<>!&|^~,]))')


def _tokens(s):
    pos, out = 0, []
    s = s.strip()
    while pos < len(s):
        m = _TOKEN.match(s, pos)
        if not m or m.end() == pos:
            raise ErroTune(f'expressão inválida: {s!r}')
        pos = m.end()
        if m.group(1):
            out.append(('n', float(m.group(1))))
        elif m.group(2):
            out.append(('id', m.group(2)))
        else:
            out.append(('op', m.group(3)))
    return out


_BIN = [  # precedência crescente
    ('||',), ('&&',), ('|',), ('^',), ('&',), ('==', '!='),
    ('<', '>', '<=', '>='), ('<<', '>>'), ('+', '-'), ('*', '/', '%'),
]


class _Avaliador:
    """Expressões do ini (estilo C: ternário, lógicos, comparação,
    aritmética). Identificador = valor da tune (bits -> índice da opção) ou
    outra expressão."""

    def __init__(self, resolver):
        self.resolver = resolver

    def avaliar(self, texto):
        self.t, self.i = _tokens(texto), 0
        v = self._ternario()
        if self.i != len(self.t):
            raise ErroTune(f'sobrou texto na expressão {texto!r}')
        return v

    def _olha(self):
        return self.t[self.i] if self.i < len(self.t) else (None, None)

    def _come(self, op):
        if self._olha() == ('op', op):
            self.i += 1
            return True
        return False

    def _ternario(self):
        c = self._bin(0)
        if self._come('?'):
            a = self._ternario()
            if not self._come(':'):
                raise ErroTune('ternário sem ":"')
            b = self._ternario()
            return a if c else b
        return c

    def _bin(self, nivel):
        if nivel == len(_BIN):
            return self._unario()
        v = self._bin(nivel + 1)
        while True:
            k, op = self._olha()
            if k != 'op' or op not in _BIN[nivel]:
                return v
            self.i += 1
            w = self._bin(nivel + 1)
            v = {
                '||': lambda: float(bool(v) or bool(w)), '&&': lambda: float(bool(v) and bool(w)),
                '|': lambda: float(int(v) | int(w)), '^': lambda: float(int(v) ^ int(w)),
                '&': lambda: float(int(v) & int(w)), '==': lambda: float(v == w),
                '!=': lambda: float(v != w), '<': lambda: float(v < w), '>': lambda: float(v > w),
                '<=': lambda: float(v <= w), '>=': lambda: float(v >= w),
                '<<': lambda: float(int(v) << int(w)), '>>': lambda: float(int(v) >> int(w)),
                '+': lambda: v + w, '-': lambda: v - w, '*': lambda: v * w,
                '/': lambda: v / w if w else 0.0, '%': lambda: float(math.fmod(v, w)) if w else 0.0,
            }[op]()

    def _unario(self):
        if self._come('-'):
            return -self._unario()
        if self._come('!'):
            return float(not self._unario())
        if self._come('~'):
            return float(~int(self._unario()))
        if self._come('+'):
            return self._unario()
        k, v = self._olha()
        if k == 'n':
            self.i += 1
            return v
        if k == 'id':
            self.i += 1
            if self._come('('):
                raise ErroTune(f'função {v}() em escala/deslocamento não suportada')
            return float(self.resolver(v))
        if self._come('('):
            x = self._ternario()
            if not self._come(')'):
                raise ErroTune('falta ")"')
            return x
        raise ErroTune('expressão incompleta')


# ------------------------------------------------------------------ msq
def ler_msq(caminho):
    """{nome: {'valor': float | [floats] | str, 'unidade', 'pagina'}} e o
    versionInfo."""
    arv = ET.parse(caminho)
    raiz = arv.getroot()
    ns = ''
    if raiz.tag.startswith('{'):
        ns = raiz.tag.split('}')[0] + '}'
    info = raiz.find(f'{ns}versionInfo')
    versao = dict(info.attrib) if info is not None else {}
    biblio = raiz.find(f'{ns}bibliography')
    out = {}
    for pag in raiz.findall(f'{ns}page'):
        num = pag.get('number')
        for c in pag:
            if c.tag != f'{ns}constant':
                continue
            texto = (c.text or '').strip()
            nome = c.get('name')
            if texto.startswith('"'):
                valor = _unq(texto)
            else:
                nums = texto.split()
                try:
                    vals = [float(x) for x in nums]
                except ValueError:
                    valor = texto
                else:
                    valor = vals[0] if len(vals) == 1 and not c.get('rows') else vals
            out[nome] = {'valor': valor, 'unidade': c.get('units'),
                         'pagina': int(num) + 1 if num is not None else None}
    if biblio is not None:
        versao['writeDate'] = biblio.get('writeDate')
    return out, versao


def settings_do_projeto(pasta):
    """ecuSettings do project.properties do TunerStudio (CELSIUS, LAMBDA…)."""
    for nome in ('project.properties',):
        p = os.path.join(pasta, 'projectCfg', nome) if not pasta.endswith('projectCfg') else os.path.join(pasta, nome)
        if os.path.exists(p):
            with open(p, encoding='latin-1') as f:
                for linha in f:
                    if linha.startswith('ecuSettings='):
                        return [s for s in linha.split('=', 1)[1].strip().split('|') if s]
    return None


# ------------------------------------------------------------ compilação
class Tune:
    def __init__(self, ini, msq, settings):
        self.ini_path = ini
        self.secoes, self.defines = ler_ini(ini, settings)
        self.cab, self.consts = constantes(self.secoes, self.defines)
        self.exprs = expressoes(self.secoes)
        self.msq, self.versao = ler_msq(msq)
        self.settings = list(settings)
        self.n_paginas = int(self.cab.get('nPages', '0'))
        self.tamanhos = [int(x) for x in _split_campos(self.cab['pageSize'])]
        if self.cab.get('endianness', 'little').strip() != 'little':
            raise ErroTune('só ini little-endian')
        self._cache = {}
        self.avisos = []

    # valor de usuário de uma constante (pro avaliador)
    def valor(self, nome, _prof=0):
        if nome in self._cache:
            return self._cache[nome]
        if _prof > 30:
            raise ErroTune(f'expressão recursiva em {nome}')
        if nome in self.msq and nome in self.consts:
            d, v = self.consts[nome], self.msq[nome]['valor']
            if d['forma'] == 'bits':
                r = self._indice_opcao(nome, d, v)
            elif isinstance(v, list):
                raise ErroTune(f'{nome} é tabela, não cabe numa expressão')
            else:
                r = float(v)
        elif nome in self.exprs:
            r = _Avaliador(lambda n: self.valor(n, _prof + 1)).avaliar(self.exprs[nome])
        else:
            raise ErroTune(f'expressão usa {nome}, que não está nem na tune nem no ini')
        self._cache[nome] = r
        return r

    def _num(self, x):
        if isinstance(x, tuple):
            return _Avaliador(self.valor).avaliar(x[1])
        return float(x)

    def _indice_opcao(self, nome, d, v):
        if isinstance(v, float):
            return int(v)
        if v in d['opcoes']:
            return d['opcoes'].index(v)
        # TunerStudio às vezes grava sem o espaço do fim ("Relative ")
        limpas = [o.strip() for o in d['opcoes']]
        if v.strip() in limpas:
            return limpas.index(v.strip())
        # Bits sem lista de opções (ex.: unusedX): o msq grava o número.
        if re.fullmatch(r'-?\d+', v.strip()):
            return int(v.strip())
        raise ErroTune(f'{nome}: opção "{v}" não existe no ini ({", ".join(d["opcoes"][:6])}…)')

    def bruto(self, nome, valor_usuario):
        """Valor de usuário -> inteiro da ECU (TS: bruto = v/escala − desloc)."""
        d = self.consts[nome]
        esc, des = self._num(d['escala']), self._num(d['deslocamento'])
        if esc == 0:
            raise ErroTune(f'{nome}: escala 0')
        return int(round(valor_usuario / esc - des))

    def compilar(self):
        dados = [bytearray(t) for t in self.tamanhos]
        mascara = [bytearray(t) for t in self.tamanhos]
        dono = {}  # (pág, byte, bit) -> constante que escreveu (apelidos lastOffset)
        usadas, faltam = 0, []
        for nome, d in self.consts.items():
            if nome not in self.msq:
                faltam.append(nome)
                continue
            p = d['pagina'] - 1
            if not 0 <= p < len(dados):
                raise ErroTune(f'{nome}: página {d["pagina"]} fora do ini')
            fmt, n, lo, hi = TIPOS[d['tipo']]
            m = self.msq[nome]
            if d['forma'] != 'bits' and m['unidade'] is not None and _unq(d['unidade']) != m['unidade'] \
                    and not d['unidade'].startswith('{'):
                self.avisos.append(f'{nome}: unidade no ini "{_unq(d["unidade"])}" e no msq "{m["unidade"]}" '
                                   '(configuração do projeto diferente?)')
            if d['forma'] == 'bits':
                b0, b1 = d['bits']
                idx = self._indice_opcao(nome, d, m['valor'])
                largura = b1 - b0 + 1
                if idx >= 1 << largura:
                    raise ErroTune(f'{nome}: opção {idx} não cabe em {largura} bits')
                atual = struct.unpack_from('<' + fmt, dados[p], d['offset'])[0]
                cmask = ((1 << largura) - 1) << b0
                novo = (atual & ~cmask) | (idx << b0)
                self._escreve(dados[p], mascara[p], dono, p, d['offset'], fmt, n, novo, cmask, nome)
            else:
                vals = m['valor'] if isinstance(m['valor'], list) else [m['valor']]
                total = d['dims'][0] * d['dims'][1] if d['forma'] == 'array' else 1
                if len(vals) != total:
                    raise ErroTune(f'{nome}: {len(vals)} valores no msq, ini espera {total}')
                for k, v in enumerate(vals):
                    r = self.bruto(nome, float(v))
                    if not lo <= r <= hi:
                        raise ErroTune(f'{nome}[{k}] = {v} vira {r}, fora de {d["tipo"]}')
                    self._escreve(dados[p], mascara[p], dono, p, d['offset'] + k * n, fmt, n,
                                  r, (1 << (8 * n)) - 1, nome)
            usadas += 1
        return {'dados': dados, 'mascara': mascara, 'usadas': usadas, 'faltam': faltam}

    def _escreve(self, buf, msk, dono, p, off, fmt, n, valor, cmask, nome):
        if off + n > len(buf):
            raise ErroTune(f'{nome}: offset {off}+{n} passa da página {p + 1} ({len(buf)} bytes)')
        ufmt = fmt.upper()
        antes = struct.unpack_from('<' + ufmt, buf, off)[0]
        m_antes = struct.unpack_from('<' + ufmt, msk, off)[0]
        struct.pack_into('<' + fmt, buf, off, valor)
        depois = struct.unpack_from('<' + ufmt, buf, off)[0]
        # Apelido (lastOffset): mesmos bits já escritos por outra constante
        # precisam dar o mesmo valor.
        sobrepos = m_antes & cmask
        if sobrepos and (antes & sobrepos) != (depois & sobrepos):
            outro = dono.get((p, off), '?')
            raise ErroTune(f'{nome} e {outro} ocupam os mesmos bits na página {p + 1}, offset {off}, '
                           f'com valores diferentes ({antes & sobrepos} ≠ {depois & sobrepos})')
        struct.pack_into('<' + ufmt, msk, off, m_antes | cmask)
        dono.setdefault((p, off), nome)

    def decodificar(self, dados, nome):
        """Inverso (pra conferir): bytes -> valor de usuário."""
        d = self.consts[nome]
        fmt, n, _, _ = TIPOS[d['tipo']]
        buf = dados[d['pagina'] - 1]
        if d['forma'] == 'bits':
            b0, b1 = d['bits']
            raw = struct.unpack_from('<' + fmt.upper(), buf, d['offset'])[0]
            return (raw >> b0) & ((1 << (b1 - b0 + 1)) - 1)
        esc, des = self._num(d['escala']), self._num(d['deslocamento'])
        total = d['dims'][0] * d['dims'][1] if d['forma'] == 'array' else 1
        vals = [(struct.unpack_from('<' + fmt, buf, d['offset'] + k * n)[0] + des) * esc for k in range(total)]
        return vals if d['forma'] == 'array' else vals[0]

    def ajustes(self):
        out = {}
        for nome, cat in AJUSTES.items():
            d = self.consts.get(nome)
            if not d or nome not in self.msq or d['forma'] != 'scalar':
                continue
            q = cat.get('quando')
            if q and (q[0] not in self.msq or self.valor(q[0]) != q[1]):
                continue
            base = float(self.msq[nome]['valor'])
            pmin, pmax = cat['padrao'](base)
            out[nome] = {
                'nome': cat['nome'], 'unidade': cat['unidade'], 'passo': cat['passo'], 'ajuda': cat['ajuda'],
                'pagina': d['pagina'], 'offset': d['offset'], 'tipo': d['tipo'],
                'escala': self._num(d['escala']), 'deslocamento': self._num(d['deslocamento']),
                'base': base,
                'limite': {'min': cat['limite'][0], 'max': cat['limite'][1]},
                'padrao': {'min': max(cat['limite'][0], min(pmin, base)), 'max': min(cat['limite'][1], max(pmax, base))},
            }
            lim = out[nome]['limite']
            if not lim['min'] <= base <= lim['max']:
                self.avisos.append(f'{nome}: a base ({base:g}) está fora do limite absoluto '
                                   f'{lim["min"]:g}–{lim["max"]:g}; o dono não vai poder ajustar sem antes trazer pra dentro')
        regras = [r for r in REGRAS if r['a'] in out and r['b'] in out]
        return out, regras


def compilar(msq, ini, settings):
    """Pacote pronto pra mandar ao car app (+ resumo pra mostrar)."""
    t = Tune(ini, msq, settings)
    assinatura = t.versao.get('signature')
    if not assinatura:
        raise ErroTune('msq sem assinatura (versionInfo signature)')
    if int(t.versao.get('nPages', t.n_paginas)) != t.n_paginas:
        raise ErroTune(f'msq tem {t.versao.get("nPages")} páginas e o ini {t.n_paginas}: versão diferente')
    c = t.compilar()
    # Confere ida e volta: decodificar os bytes tem de dar o valor do msq
    # (dentro de meia escala).
    for nome, d in t.consts.items():
        if nome not in t.msq:
            continue
        v = t.msq[nome]['valor']
        dec = t.decodificar(c['dados'], nome)
        if d['forma'] == 'bits':
            if dec != t._indice_opcao(nome, d, v):
                raise ErroTune(f'conferência falhou em {nome}')
            continue
        esc = abs(t._num(d['escala'])) or 1
        a = v if isinstance(v, list) else [v]
        b = dec if isinstance(dec, list) else [dec]
        for x, y in zip(a, b):
            if abs(float(x) - y) > esc / 2 + 1e-6:
                raise ErroTune(f'conferência falhou em {nome}: msq {x}, bytes dão {y}')
    ajustes, regras = t.ajustes()
    with open(msq, 'rb') as f:
        msq_bytes = f.read()
    with open(ini, 'rb') as f:
        ini_bytes = f.read()
    return {
        'formato': 1,
        'assinatura': assinatura,
        'firmware': t.versao.get('firmwareInfo'),
        'ini_sha256': hashlib.sha256(ini_bytes).hexdigest(),
        'settings': t.settings,
        'msq': {
            'nome': os.path.basename(msq), 'sha256': hashlib.sha256(msq_bytes).hexdigest(),
            'gravado': t.versao.get('writeDate'),
            'gz': base64.b64encode(gzip.compress(msq_bytes, mtime=0)).decode(),
        },
        'paginas': [{
            'n': i + 1, 'tamanho': len(c['dados'][i]),
            'dados': base64.b64encode(bytes(c['dados'][i])).decode(),
            'mascara': base64.b64encode(bytes(c['mascara'][i])).decode(),
        } for i in range(t.n_paginas)],
        'ajustes': ajustes,
        'regras': regras,
    }, {
        'constantes_usadas': c['usadas'],
        'constantes_sem_valor_no_msq': c['faltam'],
        'avisos': t.avisos,
        'bytes_definidos': [sum(1 for b in m if b) for m in c['mascara']],
    }
