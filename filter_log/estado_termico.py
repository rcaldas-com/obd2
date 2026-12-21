#!/usr/bin/env python3
"""
Estado térmico do motor ao longo do dia: quanto a mistura fica mais pobre ou
mais rica do que a tabela pretende, janela a janela, e se uma temperatura
LENTA explica isso. Base para decidir uma correção no firmware.

A temperatura lenta é o IAT com atraso grande, com um tempo para esquentar e
outro para esfriar. Ela continua de um log para o outro enquanto o carro está
ligado. Se a gasolina quente for a causa (linha com retorno: a gasolina passa
pela flauta quente e volta para o tanque, e demora a esfriar), essa
temperatura deve prever o pobre melhor que o próprio IAT.

Métrica "falta": ln(λ × VE) comparado na mesma célula (rpm × MAP). A
amostra é filtrada e o λ casado com o atraso da sonda pelo próprio ve_filter
(preparar/avaliar). λ × VE não muda quando a VE é editada entre os logs: a
VE sobe 5%, o λ cai 5%. Já as correções aplicadas (Gair, Gbaro) ficam de
fora de propósito: a falta é o que AINDA falta com as correções atuais. Por
isso as tabelas de correção (IAT, baro) não podem ter mudado entre os logs.
Positivo = mais pobre que o normal daquela célula = pede mais combustível.

Passos:
  1. cada log vira janelas de --janela s; a falta de cada janela sai junto
     com o normal de cada célula (efeitos fixos, por médias alternadas);
  2. os logs entram numa linha do tempo pelo horário de início (nome do
     arquivo ou "Capture Date"). Intervalo entre logs até --lacuna-max é o
     mesmo período de carro (IAT interpolado no intervalo); acima disso, a
     temperatura lenta recomeça do IAT do início do log;
  3. modelos comparados pela previsão de um log que ficou de fora (ajusta
     nos outros, inclusive a escolha dos tempos), não pelo ajuste no próprio
     dado.

Saída: linha do tempo por janela, comparação de modelos, coeficientes com
intervalo por reamostragem de logs e a tradução para o firmware (tabela de
6 pontos no formato da "Fuel Temp Correction" e os dois tempos do filtro).

Uso:
    python3 estado_termico.py LOG [LOG ...] [--janela 180] [--min-peso 0.05]
                              [--lacuna-max 240] [--saida pasta/] [--tune X.msq]

Colunas opcionais do log (efi desde 21/12):
  - "Wheel Speed (kph)": a linha do tempo mostra velocidade média e % do
    tempo parado por janela, e "parado" passa a ser VSS < 3 km/h (sem VSS,
    parado = lenta: rpm < 1000 e TPS < 1);
  - "Fuel Temp" (sensor flex Continental): com 4 logs ou mais que tenham a
    coluna, sai uma comparação só nessas janelas entre a temperatura da
    gasolina MEDIDA, o IAT e a T lenta — o teste direto da teoria.
Além da T lenta, entra como explicação alternativa o "tempo parado
acumulado" (0 a 1, com atraso de 1ª ordem): calor de ficar parado sem vento.

Aceita .msl e .mlg. Use logs com o motor no mesmo estado mecânico (mesmo
ponto de comando, mesmos sensores); misturar antes/depois de reparo mistura
o que se quer medir com o que mudou no motor.
"""

import argparse
import bisect
import math
import os
import random
import re
import statistics
import sys
from collections import defaultdict
from datetime import datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ve_filter as V  # noqa: E402
import mlg2msl  # noqa: E402

# ---------------------------------------------------------------- parâmetros
CEL_RPM = 250.0             # célula fina: dentro dela a VE quase não varia
CEL_MAP = 4.0
MIN_AMOSTRAS_JANELA = 50    # janela com menos amostras aprovadas fica de fora
TAUS_MIN = [5, 10, 20, 30, 45, 60, 90, 120, 160, 240]   # grade dos tempos (min) da temperatura lenta
TAUS_PARADO_MIN = [5, 10, 20, 40, 80, 160]   # grade do tempo parado acumulado
TAUS_CARGA_MIN = [5, 10, 20, 40]              # grade da carga acumulada (explicação alternativa)
PASSO_LACUNA_S = 10.0       # passo da simulação dentro do intervalo entre logs
LACUNA_SEGURA_S = 60.0      # buraco no tempo maior que isso: o filtro não anda (política 'segura')
COL_VSS = 'Wheel Speed (kph)'   # nomes do [Datalog] do .ini, como o efi grava
COL_TGAS = 'Fuel Temp'
VSS_PARADO_KMH = 3.0
TGAS_VALIDA = (-30.0, 120.0)    # fora disso é sensor solto/fora da faixa (o firmware satura em −40/125)
POLITICAS = {
    'interp': 'intervalo com IAT interpolado',
    'segura': 'T lenta parada no intervalo',
    'reinicia': 'recomeça a cada log',
}
N_BOOT = 300
MESES = {m: i + 1 for i, m in enumerate(
    ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])}


# ------------------------------------------------------------------- leitura
def ler_log(caminho):
    """(cab, nomes, unid, dados) de .msl ou .mlg; dados = dicts de strings/floats."""
    if caminho.lower().endswith('.mlg'):
        campos, linhas = mlg2msl.ler_mlg(caminho)
        nomes = [c[1] for c in campos]
        unid = [c[2] for c in campos]
        cab = [f'"convertido de {os.path.basename(caminho)} por estado_termico.py"', '"MLG binário"', '#']
        return cab, nomes, unid, [dict(zip(nomes, v)) for v in linhas]
    return V.ler_msl(caminho)


def inicio_do_log(caminho, cab):
    """Horário de início: nome do arquivo (TS e efi gravam assim), senão o
    'Capture Date' do cabeçalho do efi, senão a data do arquivo."""
    m = re.search(r'(\d{4})-(\d{2})-(\d{2})_(\d{2})\.(\d{2})\.(\d{2})', os.path.basename(caminho))
    if m:
        return datetime(*map(int, m.groups()))
    for ln in cab:
        m = re.search(r'(\w{3}) (\w{3}) (\d{1,2}) (\d{4}) (\d{2}):(\d{2}):(\d{2})', ln)
        if m and m.group(2) in MESES:
            return datetime(int(m.group(4)), MESES[m.group(2)], int(m.group(3)),
                            int(m.group(5)), int(m.group(6)), int(m.group(7)))
    return datetime.fromtimestamp(os.path.getmtime(caminho))


def escolher_lambda(dados, forcada):
    """Lambda2 só se a coluna tiver leitura de verdade (o efi chegou a gravar
    a coluna vazia quando a 2ª sonda não lia)."""
    if forcada:
        return forcada
    if dados and 'Lambda2' in dados[0]:
        amostra = dados[::max(1, len(dados) // 500)]
        ok = sum(1 for r in amostra if V.num(r.get('Lambda2')) not in (None, 0))
        if ok > 0.5 * len(amostra):
            return 'Lambda2'
    return 'Lambda'


class Log:
    def __init__(self, caminho, min_peso, lam_forcada):
        self.caminho = caminho
        self.nome = os.path.basename(caminho)
        self.cab, self.nomes, self.unid, brutos = ler_log(caminho)
        self.inicio = inicio_do_log(caminho, self.cab)
        self.col_lam = escolher_lambda(brutos, lam_forcada)
        dados = V.preparar(brutos, self.col_lam)
        self.brutos = brutos
        self.pos = {}   # política → (cadeia, início na cadeia em s, índice do 1º ponto)
        if not dados:
            raise ValueError('log sem linhas com Time válido')
        self.t0 = dados[0]['_t']
        self.tem_vss = COL_VSS in self.nomes
        self.tem_tgas = COL_TGAS in self.nomes
        # linha do tempo crua (todas as linhas): o filtro lento precisa do IAT
        # contínuo. (t, IAT, carga, parado 0/1)
        self.tl = []
        self.vel = []    # (t, km/h) se o log tem VSS
        self.tgas = []   # (t, °C) se o log tem Fuel Temp válida
        for r in dados:
            iat = V.num(r.get('IAT'))
            baro = V.num(r.get('Baro Pressure'))
            if iat is None:
                continue
            t = r['_t'] - self.t0
            rpm = r['_rpm'] or 0
            pr = (r['_map'] / baro) if (baro and r['_map'] is not None) else 0.0
            carga = pr * rpm / 3000.0 if rpm > 500 else 0.0
            vss = V.num(r.get(COL_VSS)) if self.tem_vss else None
            if vss is not None:
                parado = 1.0 if vss < VSS_PARADO_KMH else 0.0
                self.vel.append((t, vss))
            else:
                parado = 1.0 if rpm < 1000 and (r['_tps'] or 0) < 1 else 0.0
            tg = V.num(r.get(COL_TGAS)) if self.tem_tgas else None
            if tg is not None and TGAS_VALIDA[0] < tg < TGAS_VALIDA[1]:
                self.tgas.append((t, tg))
            self.tl.append((t, iat, carga, parado))
        self.dur = self.tl[-1][0] if self.tl else 0.0
        self.tem_tgas = bool(self.tgas)
        # amostras aprovadas pelo ve_filter
        self.am = []
        for r in dados:
            w, _ = V.avaliar(r)
            if w <= 0 or w < min_peso:
                continue
            ve, lam = r['_ve'], r['_lam_casado']
            iat = V.num(r.get('IAT'))
            baro = V.num(r.get('Baro Pressure'))
            if not ve or not lam or iat is None or not baro or r['_rpm'] < 650:
                continue
            self.am.append(dict(
                t=r['_t'] - self.t0, w=w, rpm=r['_rpm'], map=r['_map'],
                y=math.log(lam * ve), iat=iat, baro=baro, pr=r['_map'] / baro,
                clt=r['_clt'] or float('nan'),
                gair=V.num(r.get('Gair'), float('nan')), gbaro=V.num(r.get('Gbaro'), float('nan'))))

    def t_abs(self, t):
        return self.inicio + timedelta(seconds=t)


# ------------------------------------------------- linha do tempo e filtros
def montar_cadeias(logs, lacuna_max_s, politica):
    """Agrupa os logs em períodos contínuos de carro. Cada cadeia vira uma
    lista de pontos (seg_desde_inicio_cadeia, IAT, carga, parado, log | None)."""
    cadeias, atual, fim_ant = [], None, None
    for lg in sorted(logs, key=lambda x: x.inicio):
        ini = lg.inicio
        nova = (atual is None or politica == 'reinicia'
                or (ini - fim_ant).total_seconds() > lacuna_max_s
                or (ini - fim_ant).total_seconds() < -60)
        if nova:
            atual = {'t0': ini, 'pts': [], 'logs': []}
            cadeias.append(atual)
        elif politica == 'interp':
            # intervalo sem log: IAT reta do último ao primeiro, carga zero
            a = atual['pts'][-1]
            t_ini = (ini - atual['t0']).total_seconds()
            iat_b = lg.tl[0][1]
            n = int((t_ini - a[0]) // PASSO_LACUNA_S)
            for k in range(1, n):
                f = k / n
                atual['pts'].append((a[0] + f * (t_ini - a[0]), a[1] + f * (iat_b - a[1]), 0.0, 0.0, None))
        base = (ini - atual['t0']).total_seconds()
        lg.pos[politica] = (len(cadeias) - 1, base, len(atual['pts']))
        for t, iat, carga, parado in lg.tl:
            atual['pts'].append((base + t, iat, carga, parado, lg))
        atual['logs'].append(lg)
        fim_ant = lg.t_abs(lg.dur)
    return cadeias


def filtro_lento(pts, tau_sobe_s, tau_desce_s, col=1):
    """IAT (col 1), carga (col 2) ou parado (col 3) com atraso de 1ª ordem, tempo diferente
    para subir e para descer. Começa no valor médio dos primeiros 30 s."""
    if not pts:
        return []
    ini = [p[col] for p in pts if p[0] - pts[0][0] <= 30] or [pts[0][col]]
    T = sum(ini) / len(ini)
    out, t_ant = [], pts[0][0]
    for p in pts:
        dt = max(0.0, p[0] - t_ant)
        t_ant = p[0]
        tau = tau_sobe_s if p[col] > T else tau_desce_s
        if 0 < dt <= LACUNA_SEGURA_S:   # buraco maior: política 'segura', fica parado
            T += (p[col] - T) * (1.0 - math.exp(-dt / tau))
        out.append(T)
    return out


# ------------------------------------------- falta por janela (efeitos fixos)
def falta_por_janela(logs, janela_s, min_amostras):
    am = []
    for li, lg in enumerate(logs):
        for x in lg.am:
            x['cel'] = (int(x['rpm'] // CEL_RPM), int(x['map'] // CEL_MAP))
            x['jan'] = (li, int(x['t'] // janela_s))
            am.append(x)
    ce, je = defaultdict(float), defaultdict(float)
    for _ in range(40):
        s = defaultdict(lambda: [0.0, 0.0])
        for x in am:
            v = s[x['cel']]
            v[0] += x['w'] * (x['y'] - je[x['jan']])
            v[1] += x['w']
        ce = {k: a / b for k, (a, b) in s.items()}
        s = defaultdict(lambda: [0.0, 0.0])
        for x in am:
            v = s[x['jan']]
            v[0] += x['w'] * (x['y'] - ce[x['cel']])
            v[1] += x['w']
        je = {k: a / b for k, (a, b) in s.items()}
    por = defaultdict(list)
    for x in am:
        por[x['jan']].append(x)
    # célula visitada numa janela só não informa nada: conta só amostra de
    # célula que aparece em mais de um log
    logs_da_cel = defaultdict(set)
    for x in am:
        logs_da_cel[x['cel']].add(x['jan'][0])
    def media_em(serie, a, b):
        """Média dos valores de (t, v) com a <= t < b; None se não houver."""
        ts = [p[0] for p in serie]
        i, f = bisect.bisect_left(ts, a), bisect.bisect_left(ts, b)
        return (sum(p[1] for p in serie[i:f]) / (f - i)) if f > i else None

    jans = []
    for k, xs in por.items():
        util = [x for x in xs if len(logs_da_cel[x['cel']]) > 1]
        if len(util) < min_amostras:
            continue
        W = sum(x['w'] for x in xs)
        lg = logs[k[0]]
        a_, b_ = k[1] * janela_s, (k[1] + 1) * janela_s
        vel = media_em(lg.vel, a_, b_)
        parado = media_em([(p[0], p[3]) for p in lg.tl], a_, b_) if lg.vel else None
        jans.append(dict(
            li=k[0], log=lg, k=k[1], y=je[k], n=len(util), xs=xs,
            t_med=sum(x['w'] * x['t'] for x in xs) / W,
            iat=sum(x['w'] * x['iat'] for x in xs) / W,
            baro=sum(x['w'] * x['baro'] for x in xs) / W,
            pr=sum(x['w'] * x['pr'] for x in xs) / W,
            clt=statistics.median(x['clt'] for x in xs),
            gair=statistics.median(x['gair'] for x in xs),
            gbaro=statistics.median(x['gbaro'] for x in xs),
            vel=vel, parado=parado,
            tgas=media_em(lg.tgas, a_, b_) if lg.tgas else None))
    m = sum(j['y'] for j in jans) / len(jans) if jans else 0.0
    for j in jans:
        j['y'] -= m
    jans.sort(key=lambda j: (j['log'].inicio, j['k']))
    return jans


def anexar_estado(jans, cadeias, pol, chave, serie_por_cadeia, tpts):
    """Média da série (por cadeia) nas amostras de cada janela → j[chave].
    O ponto da cadeia de cada amostra é achado uma vez por política."""
    for j in jans:
        ci, base, _ = j['log'].pos[pol]
        idx = j.setdefault('_idx', {})
        if pol not in idx:
            ts = tpts[ci]
            pares = [(x['w'], min(len(ts) - 1, bisect.bisect_left(ts, base + x['t']))) for x in j['xs']]
            idx[pol] = (pares, sum(w for w, _ in pares))
        pares, W = idx[pol]
        serie = serie_por_cadeia[ci]
        j[chave] = sum(w * serie[i] for w, i in pares) / W


# -------------------------------------------------------- regressão pequena
def resolver(A, b):
    n = len(b)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        if abs(M[c][c]) < 1e-12:
            return None
        for r in range(n):
            if r != c:
                f = M[r][c] / M[c][c]
                for k in range(c, n + 1):
                    M[r][k] -= f * M[c][k]
    return [M[i][n] / M[i][i] for i in range(n)]


def mqo(jans, chaves):
    """y = a0 + Σ b_k z_k (janelas com peso igual). Devolve coeficientes."""
    X = [[1.0] + [j[c] for c in chaves] for j in jans]
    n = len(X[0])
    A = [[sum(r[i] * r[k] for r in X) for k in range(n)] for i in range(n)]
    b = [sum(r[i] * j['y'] for r, j in zip(X, jans)) for i in range(n)]
    return resolver(A, b)


def prever(coef, j, chaves):
    return coef[0] + sum(c * j[k] for c, k in zip(coef[1:], chaves))


def r2(jans, coef, chaves):
    m = sum(j['y'] for j in jans) / len(jans)
    sst = sum((j['y'] - m) ** 2 for j in jans)
    sse = sum((j['y'] - prever(coef, j, chaves)) ** 2 for j in jans)
    return 1 - sse / sst if sst > 0 else 0.0


class Modelo:
    """Família de modelos: termos fixos + (opcional) um termo com grade de
    tempos. A grade é escolhida DENTRO de cada dobra da validação."""
    def __init__(self, nome, fixos, grade=None):
        self.nome, self.fixos, self.grade = nome, fixos, grade or [None]

    def chaves(self, g):
        return self.fixos + ([g] if g else [])

    def ajustar(self, jans):
        melhor = None
        for g in self.grade:
            ch = self.chaves(g)
            c = mqo(jans, ch)
            if c is None:
                continue
            sse = sum((j['y'] - prever(c, j, ch)) ** 2 for j in jans)
            if melhor is None or sse < melhor[0]:
                melhor = (sse, g, c)
        return melhor

    def validar(self, jans):
        """Deixa um log de fora por vez; devolve RMSE da previsão (em ln)."""
        erros = []
        for li in sorted(set(j['li'] for j in jans)):
            treino = [j for j in jans if j['li'] != li]
            teste = [j for j in jans if j['li'] == li]
            if len(set(j['li'] for j in treino)) < 3:
                continue
            aj = self.ajustar(treino)
            if aj is None:
                continue
            _, g, c = aj
            erros += [(j['y'] - prever(c, j, self.chaves(g))) ** 2 for j in teste]
        return math.sqrt(sum(erros) / len(erros)) if erros else float('nan')


def boot_logs(jans, chaves, n=N_BOOT, semente=7):
    """Intervalo de 90% reamostrando LOGS inteiros (janela do mesmo log não
    é independente)."""
    por = defaultdict(list)
    for j in jans:
        por[j['li']].append(j)
    ids = list(por)
    rnd = random.Random(semente)
    res = []
    for _ in range(n):
        amostra = [j for _ in ids for j in por[rnd.choice(ids)]]
        if len(set(j['li'] for j in amostra)) < 3:
            continue
        c = mqo(amostra, chaves)
        if c:
            res.append(c)
    out = []
    for i in range(len(chaves) + 1):
        v = sorted(r[i] for r in res)
        out.append((v[int(0.05 * len(v))], v[int(0.95 * len(v)) - 1]) if v else (float('nan'),) * 2)
    return out


# ------------------------------------------------------------------- tune
def ler_curva(msq, bins, vals):
    if not msq or not os.path.exists(msq):
        return None
    txt = open(msq, encoding='utf-8', errors='replace').read()
    out = []
    for nome in (bins, vals):
        m = re.search(r'name="%s"[^>]*>(.*?)</constant>' % nome, txt, re.S)
        if not m:
            return None
        out.append([float(v) for v in m.group(1).split()])
    return out


# ------------------------------------------------------------------- saída
def pct(v):
    return (math.exp(v) - 1) * 100


def escrever_msl_estado(lg, cadeias, pol, serie_T, coef_corr, saida):
    """Log original + 'T lenta' (°C) e 'Corr est' (%), linha a linha."""
    ci, base, i0 = lg.pos[pol]
    pts = cadeias[ci]['pts']
    serie = serie_T[ci][i0:i0 + len(lg.tl)]
    tempos = [p[0] - base for p in pts[i0:i0 + len(lg.tl)]]
    nome = os.path.join(saida, os.path.splitext(lg.nome)[0] + '_estado.msl')
    with open(nome, 'w', encoding='utf-8') as f:
        for ln in lg.cab:
            f.write(ln + '\n')
        f.write('\t'.join(lg.nomes + ['T lenta', 'Corr est']) + '\n')
        f.write('\t'.join(list(lg.unid) + ['C', '%']) + '\n')
        for r in lg.brutos:
            t = V.num(r.get('Time'))
            if t is None:
                continue
            i = min(len(tempos) - 1, max(0, bisect.bisect_left(tempos, t - lg.t0)))
            T = serie[i] if serie else float('nan')
            iat = V.num(r.get('IAT'), T)
            corr = 100 * math.exp(coef_corr(T, iat))
            vals = [r.get(n, '') for n in lg.nomes]
            vals = [('%g' % v) if isinstance(v, float) else str(v) for v in vals]
            f.write('\t'.join(vals + ['%.1f' % T, '%.1f' % corr]) + '\n')
    return nome


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('logs', nargs='+')
    ap.add_argument('--janela', type=float, default=180, help='s por janela (padrão 180)')
    ap.add_argument('--min-peso', type=float, default=0.05)
    ap.add_argument('--min-amostras', type=int, default=MIN_AMOSTRAS_JANELA)
    ap.add_argument('--lacuna-max', type=float, default=240,
                    help='min entre logs ainda tratados como o mesmo período de carro (padrão 240)')
    ap.add_argument('--lambda', dest='lam', default=None, help='força a coluna de lambda')
    ap.add_argument('--tune', default=None, help='.msq (para mostrar a tabela de IAT atual)')
    ap.add_argument('--saida', default=None, help='pasta: janelas .tsv e logs com T lenta/Corr est')
    a = ap.parse_args()

    logs = []
    for p in a.logs:
        try:
            lg = Log(p, a.min_peso, a.lam)
        except Exception as e:  # log ruim não derruba o relatório
            print(f'!! {os.path.basename(p)}: {e}')
            continue
        logs.append(lg)
    logs.sort(key=lambda x: x.inicio)
    if len(logs) < 3:
        sys.exit('precisa de pelo menos 3 logs')

    jans = falta_por_janela(logs, a.janela, a.min_amostras)
    if len(jans) < 8:
        sys.exit(f'só {len(jans)} janelas utilizáveis — pouco para comparar modelos')

    # séries de estado, nas duas políticas de intervalo
    cad = {pol: montar_cadeias(logs, a.lacuna_max * 60, pol) for pol in POLITICAS}
    chaves_T, chaves_C, chaves_P = [], [], []
    for pol, cadeias in cad.items():
        tpts = [[p[0] for p in cc['pts']] for cc in cadeias]
        for tu in TAUS_MIN:
            for td in TAUS_MIN:
                k = f'T_{pol}_{tu}_{td}'
                anexar_estado(jans, cadeias, pol, k, [filtro_lento(cc['pts'], tu * 60, td * 60) for cc in cadeias], tpts)
                chaves_T.append(k)
        for tc in TAUS_CARGA_MIN:
            k = f'C_{pol}_{tc}'
            anexar_estado(jans, cadeias, pol, k,
                          [filtro_lento(cc['pts'], tc * 60, tc * 60, col=2) for cc in cadeias], tpts)
            chaves_C.append(k)
        for tu in TAUS_PARADO_MIN:
            for td in TAUS_PARADO_MIN:
                k = f'P_{pol}_{tu}_{td}'
                anexar_estado(jans, cadeias, pol, k,
                              [filtro_lento(cc['pts'], tu * 60, td * 60, col=3) for cc in cadeias], tpts)
                chaves_P.append(k)
    for j in jans:
        j['dbaro'] = 100.0 - j['baro']

    # ------------------------------------------------------------ cabeçalho
    print('=' * 100)
    print('ESTADO TÉRMICO — falta = quanto a mistura ficou mais pobre (+) ou mais rica (−) que o normal da célula')
    print('=' * 100)
    print(f'{len(logs)} logs, janelas de {a.janela:.0f} s, {len(jans)} janelas utilizáveis '
          f'(≥{a.min_amostras} amostras em células vistas em mais de um log)\n')
    fim_ant = None
    for lg in logs:
        lac = '' if fim_ant is None else f'  intervalo {(lg.inicio - fim_ant).total_seconds() / 60:5.0f} min'
        iats = [p[1] for p in lg.tl]
        print(f'  {lg.inicio:%d/%m %H:%M}  {lg.nome[:40]:40s} {lg.dur / 60:5.1f} min  '
              f'{len(lg.am):6d} amostras  λ={lg.col_lam:7s} IAT {min(iats):.0f}-{max(iats):.0f}{lac}')
        fim_ant = lg.t_abs(lg.dur)

    # --------------------------------------------------------------- modelos
    modelos = [
        Modelo('só constante (nada explica)', []),
        Modelo('baro', ['dbaro']),
        Modelo('IAT + baro', ['iat', 'dbaro']),
        Modelo('carga acumulada + baro', ['dbaro'], [k for k in chaves_C if '_interp_' in k]),
        Modelo('tempo parado acumulado + baro', ['dbaro'], chaves_P),
        Modelo('tempo parado acumulado + IAT + baro', ['iat', 'dbaro'], chaves_P),
    ]
    for pol, txt in POLITICAS.items():
        modelos.append(Modelo(f'T lenta + baro ({txt})', ['dbaro'], [k for k in chaves_T if f'_{pol}_' in k]))
    for pol, txt in POLITICAS.items():
        modelos.append(Modelo(f'T lenta + IAT + baro ({txt})', ['iat', 'dbaro'], [k for k in chaves_T if f'_{pol}_' in k]))
    print('\n--- modelos: previsão do log deixado de fora (quanto menor o erro, melhor) ---')
    print(f'   {"modelo":56s} {"erro fora":>9s} {"R² dentro":>9s}  tempos escolhidos (todos os logs)')
    resultados = []
    for m in modelos:
        rmse = m.validar(jans)
        aj = m.ajustar(jans)
        if aj is None:
            continue
        _, g, c = aj
        resultados.append((m, rmse, g, c))
        tempos = ''
        if g and g.startswith('T_'):
            _, _, tu, td = g.split('_')
            tempos = f'esquenta {tu} min, esfria {td} min'
        elif g and g.startswith('C_'):
            tempos = f'carga média de {g.split("_")[2]} min'
        elif g and g.startswith('P_'):
            _, pp, tu, td = g.split('_')
            tempos = f'parado: sobe {tu} min, desce {td} min ({POLITICAS[pp]})'
        print(f'   {m.nome:56s} {pct(rmse):8.2f}% {r2(jans, c, m.chaves(g)):9.2f}  {tempos}')
    base = next(r for r in resultados if r[0].nome == 'IAT + baro')
    termicos = [r for r in resultados if r[0].nome.startswith('T lenta')]
    melhor = min(termicos, key=lambda r: r[1])
    m, rmse, g, c = melhor
    ch = m.chaves(g)

    # ------------------------------------------------------- linha do tempo
    for j in jans:
        j['prev'] = prever(c, j, ch)
        j['T'] = j[g]
    com_vel = any(j['vel'] is not None for j in jans)
    com_tg = any(j['tgas'] is not None for j in jans)
    print(f'\n--- linha do tempo (modelo: {m.nome}) ---')
    print('   hora   log                       falta  prevista   IAT  T lenta  baro  CLT  MAP/baro  Gair Gbaro    n'
          + ('   km/h parado' if com_vel else '') + ('  T gas' if com_tg else ''))
    ant = None
    for j in jans:
        lg = j['log']
        nome = lg.nome[:24] if lg is not ant else ''
        ant = lg
        extra = ''
        if com_vel:
            extra += (f'   {j["vel"]:4.0f} {100 * j["parado"]:5.0f}%' if j['vel'] is not None else '      -      -')
        if com_tg:
            extra += (f'  {j["tgas"]:5.1f}' if j['tgas'] is not None else '      -')
        print(f'   {lg.t_abs(j["t_med"]):%H:%M}  {nome:24s} {pct(j["y"]):+6.1f}%  {pct(j["prev"]):+6.1f}%  '
              f'{j["iat"]:5.1f}  {j["T"]:6.1f}  {j["baro"]:4.0f} {j["clt"]:4.0f}  {j["pr"]:6.2f}   '
              f'{j["gair"]:4.0f} {j["gbaro"]:4.0f} {j["n"]:5d}{extra}')

    # ------------------------------------------------- coeficientes e veredito
    ci = boot_logs(jans, ch)
    nomes_t = {'iat': 'IAT (além da tabela de IAT atual)', 'dbaro': 'baro (além do Gbaro atual), por kPa abaixo de 100'}
    print(f'\n--- coeficientes do melhor modelo ({m.nome}), % por unidade, IC 90% reamostrando logs ---')
    for i, k in enumerate(ch, start=1):
        rot = nomes_t.get(k, 'T lenta, por °C')
        print(f'   {rot:52s} {c[i] * 100:+6.2f}   [{ci[i][0] * 100:+6.2f}, {ci[i][1] * 100:+6.2f}]')
    ganho = (base[1] - rmse) / base[1] * 100 if base[1] > 0 else 0
    iT = ch.index(g) + 1
    print(f'\n   erro fora da amostra: IAT+baro {pct(base[1]):.2f}%  →  com T lenta {pct(rmse):.2f}%  ({ganho:+.0f}%)')
    sinal_ok = ci[iT][0] > 0
    if ganho >= 15 and sinal_ok:
        ver = ('A FAVOR nestes logs: prevê logs que não viu e o efeito é positivo com folga '
               '(confirmar com outros dias)')
    elif ganho >= 5 and c[iT] > 0:
        ver = 'FRACA: ajuda um pouco ou o intervalo ainda cruza zero — mais dias de log, com calor e frio'
    else:
        ver = 'CONTRA nestes logs: a temperatura lenta não prevê melhor que o IAT'
    print(f'   teoria da gasolina quente (temperatura lenta): {ver}')

    # ------------------------------------------- gasolina medida (sensor flex)
    jg = [j for j in jans if j['tgas'] is not None]
    n_logs_g = len(set(j['li'] for j in jg))
    if n_logs_g >= 4 and len(jg) >= 8:
        print(f'\n--- temperatura da gasolina MEDIDA (Fuel Temp), só nas {len(jg)} janelas de {n_logs_g} logs que têm ---')
        print(f'   {"modelo":56s} {"erro fora":>9s}  coeficiente da T gasolina (%/°C, IC 90%)')
        for mm in [Modelo('IAT + baro', ['iat', 'dbaro']),
                   Modelo(m.nome, m.fixos, m.grade),
                   Modelo('T gasolina + baro', ['tgas', 'dbaro']),
                   Modelo('T gasolina + IAT + baro', ['tgas', 'iat', 'dbaro'])]:
            rm = mm.validar(jg)
            aj = mm.ajustar(jg)
            if aj is None:
                continue
            _, gg, cc = aj
            txt = ''
            if 'tgas' in mm.fixos:
                i_ = mm.fixos.index('tgas') + 1
                ic = boot_logs(jg, mm.chaves(gg))
                txt = f'{cc[i_] * 100:+.2f} [{ic[i_][0] * 100:+.2f}, {ic[i_][1] * 100:+.2f}]'
            print(f'   {mm.nome:56s} {pct(rm):8.2f}%  {txt}')
        print('   Se "T gasolina" prevê melhor que a T lenta, a correção pode usar o sensor direto (Fuel Temp')
        print('   Correction da Speeduino, que já vale com o flex ligado), sem modelo no firmware.')
    elif jg:
        print(f'\n   Fuel Temp em {n_logs_g} log(s): a comparação com a gasolina medida precisa de 4 ou mais.')

    # ------------------------------------------- perfil dos tempos (τ)
    _, pol, tu, td = g.split('_')
    fixo = Modelo('', m.fixos)
    print(f'\n--- erro fora da amostra (%) por tempo, com a política "{POLITICAS[pol]}" e τ fixo ---')
    print('   esquenta \\ esfria ' + ' '.join(f'{x:5d}' for x in TAUS_MIN) + '   (min)')
    for a_ in TAUS_MIN:
        lin = []
        for b_ in TAUS_MIN:
            fixo.grade = [f'T_{pol}_{a_}_{b_}']
            lin.append(f'{pct(fixo.validar(jans)):5.2f}')
        print(f'   {a_:17d} ' + ' '.join(lin))

    # --------------------------------------------------------- firmware
    Ts = sorted(j['T'] for j in jans)
    t_ref = statistics.median(Ts)
    b = c[iT]
    a_iat = c[ch.index('iat') + 1] if 'iat' in ch else 0.0
    print('\n--- tradução para o firmware (proposta, não aplicar sem revisar) ---')
    print(f'   T lenta = IAT com atraso de 1ª ordem: esquentando τ = {tu} min, esfriando τ = {td} min,')
    print(f'   começando no IAT da partida. Intervalo entre logs que encaixou melhor: {POLITICAS[pol]}.')
    if 'iat' in ch and abs(a_iat + b) < 0.35 * abs(b):
        k = (b - a_iat) / 2
        print(f'   Os dois termos quase se anulam (T lenta {b * 100:+.2f}, IAT {a_iat * 100:+.2f} %/°C): com o carro')
        print('   estável (T lenta = IAT) não há correção nenhuma. O que pesa é o EXCESSO = T lenta − IAT,')
        print('   ou seja, o ar já esfriou e o que esquentou parado (gasolina/bico/coletor) ainda não.')
        print(f'   Correção = exp({k * 100:+.2f}% × excesso). Tabela no formato da Fuel Temp Correction,')
        print('   alimentada com o excesso (não com a temperatura):')
        ex = [0, 5, 10, 15, 20, 25]
        print('      excesso (°C)   ' + ' '.join(f'{x:5d}' for x in ex))
        print('      correção (%)   ' + ' '.join(f'{100 * math.exp(k * x):5.0f}' for x in ex))
        print('      excesso negativo (ar esquentando mais rápido que a T lenta) → abaixo de 100% pela mesma reta;')
        print('      para não empobrecer, a tabela pode parar em 100% abaixo de zero.')
        if abs(a_iat + b) > 0.0005:
            print(f'   Sobra estável de {(a_iat + b) * 100:+.2f}%/°C — pequena; ficaria na tabela de IAT, não na nova.')
    else:
        lo = int(math.floor(Ts[0] / 10.0) * 10)
        bins = [lo + 10 * i for i in range(6)]
        print(f'   Correção = exp({b * 100:+.2f}% × (T lenta − {t_ref:.0f} °C)); centro na mediana da T lenta destes')
        print('   logs. Tabela no formato da Fuel Temp Correction:')
        print('      T lenta (°C) ' + ' '.join(f'{x:5d}' for x in bins))
        print('      correção (%) ' + ' '.join(f'{100 * math.exp(b * (x - t_ref)):5.0f}' for x in bins))
        if 'iat' in ch:
            msq = a.tune or V.achar_tune(logs[-1].caminho)
            if not msq:
                cand = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(logs[-1].caminho))),
                                    'CurrentTune.msq')
                msq = cand if os.path.exists(cand) else None
            curva = ler_curva(msq, 'airDenBins', 'airDenRates')
            print(f'   E a tabela de IAT precisa de {a_iat * 100:+.2f}%/°C além da atual:')
            if curva:
                bb, vv = curva
                print('      IAT (°C)             ' + ' '.join(f'{x:5.0f}' for x in bb))
                print('      atual (%)            ' + ' '.join(f'{x:5.0f}' for x in vv))
                print('      com o termo medido   ' + ' '.join(
                    f'{v * math.exp(a_iat * (x - t_ref)):5.0f}' for x, v in zip(bb, vv)))

    # ---------------------------------------------------------- arquivos
    if a.saida:
        os.makedirs(a.saida, exist_ok=True)
        tsv = os.path.join(a.saida, 'estado_termico_janelas.tsv')
        with open(tsv, 'w', encoding='utf-8') as f:
            f.write('hora\tlog\tfalta_pct\tprevista_pct\tIAT\tT_lenta\tbaro\tCLT\tMAP_baro\tGair\tGbaro\tn'
                    '\tkmh\tparado\tT_gasolina\n')
            opc = lambda v, fmt: (fmt % v) if v is not None else ''  # noqa: E731
            for j in jans:
                f.write(f'{j["log"].t_abs(j["t_med"]):%Y-%m-%d %H:%M:%S}\t{j["log"].nome}\t{pct(j["y"]):.2f}\t'
                        f'{pct(j["prev"]):.2f}\t{j["iat"]:.1f}\t{j["T"]:.1f}\t{j["baro"]:.1f}\t{j["clt"]:.0f}\t'
                        f'{j["pr"]:.3f}\t{j["gair"]:.0f}\t{j["gbaro"]:.0f}\t{j["n"]}\t'
                        f'{opc(j["vel"], "%.1f")}\t{opc(j["parado"], "%.2f")}\t{opc(j["tgas"], "%.1f")}\n')
        cadeias = cad[pol]
        serie = [filtro_lento(cc['pts'], int(tu) * 60, int(td) * 60) for cc in cadeias]
        for lg in logs:
            escrever_msl_estado(lg, cadeias, pol, serie,
                                lambda T, iat: b * (T - t_ref) + a_iat * (iat - t_ref), a.saida)
        print(f'\n>> {tsv} e {len(logs)} logs *_estado.msl (colunas T lenta e Corr est) em {a.saida}')


if __name__ == '__main__':
    main()
