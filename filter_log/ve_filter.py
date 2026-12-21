#!/usr/bin/env python3
"""
Filtra um log .msl deixando só os momentos utilizáveis pra acerto de tabela VE,
e gera um .msl novo com esses momentos (mais uma coluna de peso).

Duas camadas:

1. Corte duro só no que estraga a leitura de vez: corte de combustível, AE/
   enleanment, motor frio, e o TPS mexendo (com uma janela curta antes e
   depois). O resto é PESO de 0 a 1 por amostra — rpmdot, variação do MAP e
   tempo desde o último transitório só classificam, não eliminam.

2. Limite de volume por célula (a lógica do mapa de "hits" do autotune do
   TunerStudio): célula muito passada fica só com as melhores amostras, até
   --max-por-celula segundos; célula pouco passada fica com o que tiver, mesmo
   de peso baixo — acertar com amostra ruim é melhor que não acertar.

Também imprime: quanto sobra por limiar, mapa de amostras por célula usando
os bins REAIS da tune, conselho de bins e o teste subida x descida.

Uso:
    python3 ve_filter.py log.msl [log2.msl ...] [--tune CurrentTune.msq]
                        [--min-peso 0.05] [--max-por-celula 5] [--saida pasta/]

Sem --tune, procura o .mlg de mesmo nome em ~/docs/tuner/*/DataLogs e usa a
CurrentTune.msq daquele projeto; não achando, cai na tune do Omega 3.6.
"""

import argparse
import glob
import math
import os
import re
import sys
from collections import Counter, defaultdict

# ---------------------------------------------------------------- parâmetros
# Todos ajustáveis por linha de comando; estes são os padrões de partida.
CLT_MIN = 70.0              # motor frio tem correção de aquecimento ativa
LAMBDA_VALIDO = (0.6, 1.6)  # fora disso é sonda saturada/corte, não mistura real
SETTLE_APOS_TRANSITORIO = 1.0   # s de descarte total depois de corte/AE/TPS
SETTLE_RAMPA = 2.0              # s adicionais subindo o peso de PESO_SETTLE_MIN a 1
PESO_SETTLE_MIN = 0.2           # peso logo que acaba o descarte total
PRE_TRANSITORIO = 0.5       # s de descarte ANTES de mexer no TPS/corte (incerteza do atraso da sonda)
TPS_MOVIMENTO = 1.0         # %/s acima disso conta como "mexeu no acelerador"
TPS_JANELA_S = 0.5          # e também: TPS mudou mais que TPS_DELTA nessa janela
TPS_DELTA = 1.0             # % — o TPS DOT do TS vem quantizado em 15 %/s e não pega pedal lento
RPMDOT_ESCALA = 150.0       # rpm/s onde o peso cai à metade
MAP_JANELA_S = 1.0          # janela pra medir estabilidade do MAP
MAP_ESTAVEL = 2.0           # kPa de variação na janela onde o peso cai à metade
QUEBRA_S = 1.0              # buraco no Time maior que isso (ou Time voltando) = log emendado

# Atraso da sonda: não é constante, escala com o inverso do fluxo de escape.
# Ancorado em 0,8 s a 1800 rpm / 45 kPa (valor que o ve_map_optimizer estimou
# pelo DFCO nestes mesmos logs).
DELAY_REF_S = 0.8
DELAY_REF_FLUXO = 1800 * 45
DELAY_MIN_S, DELAY_MAX_S = 0.25, 2.0

# Bits do byte "Engine Status" (offset 2 do bloco de status — ver
# SpeeduinoManager.java). Só existem nos logs gerados depois desse decode.
BIT_RUNNING, BIT_CRANK, BIT_ASE, BIT_WARMUP = 0, 1, 2, 3
BIT_AE_TPS, BIT_DECEL_TPS, BIT_AE_MAP, BIT_DECEL_MAP = 4, 5, 6, 7

PASTA_TUNER = '/var/rcaldas/docs/tuner'
TUNE_PADRAO = os.path.join(PASTA_TUNER, 'Omega_3.6_0.3/CurrentTune.msq')


# ------------------------------------------------------------------- leitura
def ler_msl(caminho):
    """Devolve (cabecalho_3_linhas, nomes, unidades, linhas_dict)."""
    with open(caminho, encoding='utf-8', errors='replace') as f:
        linhas = f.read().splitlines()
    cab = linhas[:3]
    nomes = [n.strip().strip('"') for n in linhas[3].split('\t')]
    unid = linhas[4].split('\t')
    dados = []
    for ln in linhas[5:]:
        p = ln.split('\t')
        if len(p) < len(nomes):
            continue
        dados.append(dict(zip(nomes, p)))
    return cab, nomes, unid, dados


def num(v, padrao=None):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return padrao
    return x if math.isfinite(x) else padrao


def pega_alias(r, *nomes):
    """Tenta cada nome possível da mesma coluna, na ordem dada — compat
    entre o nome padrão do TunerStudio e a grafia antiga do nosso MslLogger
    (logs já gravados antes da troca continuam lendo normal)."""
    for n in nomes:
        v = r.get(n)
        if v is not None:
            return v
    return None


def achar_tune(caminho_log):
    """O TunerStudio grava o .mlg em <projeto>/DataLogs; se o .msl convertido
    tem o mesmo nome de um deles, a tune certa é a daquele projeto. Evita
    analisar log de um carro com os bins de outro."""
    base = os.path.splitext(os.path.basename(caminho_log))[0]
    base = re.sub(r'_filtrado$', '', base)
    for mlg in glob.glob(os.path.join(PASTA_TUNER, '*', 'DataLogs', base + '.mlg')):
        msq = os.path.join(os.path.dirname(os.path.dirname(mlg)), 'CurrentTune.msq')
        if os.path.exists(msq):
            return msq
    return None


def ler_bins_tune(caminho_msq):
    """Extrai fuelLoadBins e rpmBins do .msq do TunerStudio."""
    if not caminho_msq or not os.path.exists(caminho_msq):
        return None, None
    txt = open(caminho_msq, encoding='utf-8', errors='replace').read()

    def pega(nome):
        m = re.search(r'name="%s"[^>]*>(.*?)</constant>' % nome, txt, re.S)
        if not m:
            return None
        return [float(x) for x in m.group(1).split()]

    return pega('fuelLoadBins'), pega('rpmBins')


def ler_resolucao_map(caminho_msq):
    """kPa por contagem de ADC, a partir da calibração do sensor na tune.
    É o que define quão perto dois bins de carga podem ficar sem virarem a
    mesma leitura — muda de carro pra carro conforme o sensor."""
    if not caminho_msq or not os.path.exists(caminho_msq):
        return None
    txt = open(caminho_msq, encoding='utf-8', errors='replace').read()

    def esc(nome):
        m = re.search(r'name="%s"[^>]*>\s*([-\d.]+)' % nome, txt)
        return float(m.group(1)) if m else None

    mn, mx = esc('mapMin'), esc('mapMax')
    if mn is None or mx is None:
        return None
    return (mx - mn) / 1023.0  # ADC de 10 bits


# ---------------------------------------------------------------- derivados
def coluna_lambda(dados, forcada=None):
    """Qual coluna é a sonda de referência. 'Lambda2' só existe no log do
    nosso app no Omega 3.6, onde a sonda 1 ('Lambda') tem defeito: lê ~5%
    mais pobre e nem acusa o ar livre do DFCO. Log padrão do TS só tem
    'Lambda' (a sonda da Speeduino), e aí é ela. Lambda2 só se a coluna
    tiver leitura de verdade: o efi chegou a gravar a coluna vazia (até
    12/2026) no Omega 2.2, que não tem OBD2."""
    if forcada:
        return forcada
    if dados and 'Lambda2' in dados[0]:
        amostra = dados[::max(1, len(dados) // 500)]
        ok = sum(1 for r in amostra if num(r.get('Lambda2')) not in (None, 0))
        if ok > 0.5 * len(amostra):
            return 'Lambda2'
    return 'Lambda'


def preparar(dados, col_lambda='Lambda'):
    """Anota cada amostra com o que o filtro precisa: flags, estabilidade,
    tempo desde/até o transitório mais próximo e lambda já casado com o
    atraso da sonda."""
    # Time inválido (NaN aparece na 1a linha de log convertido pelo TS) não
    # dá pra posicionar no tempo — fora. Sem isso a janela do MAP travava no
    # índice 0 e media o log inteiro (peso ~0 em tudo).
    dados = [r for r in dados if num(r.get('Time')) is not None]

    # 'Engine'/'Gammae'/'rpm/s'/'TPS DOT' são os nomes do log padrão do
    # TunerStudio; 'Engine Status'/'GammaE'/'RPMdot'/'TPSdot' são a grafia
    # antiga do nosso MslLogger (logs gravados antes da troca pro nome
    # padrão, ver CLAUDE.md) — pega_alias() aceita as duas.
    tem_flags = ('Engine' in dados[0] or 'Engine Status' in dados[0]) if dados else False
    tem_alvo = 'Lambda Target' in dados[0] if dados else False

    seg = 0
    t_ant = None
    for i, r in enumerate(dados):
        r['_t'] = num(r.get('Time'))
        # Time voltando ou com buraco = trechos emendados (o TS às vezes
        # começa em 0 e pula pra negativo; pausa de gravação deixa buraco).
        # Cada trecho é independente: janela, assentamento e lambda casado
        # não atravessam a emenda.
        if t_ant is not None and (r['_t'] < t_ant or r['_t'] - t_ant > QUEBRA_S):
            seg += 1
        t_ant = r['_t']
        r['_seg'] = seg
        r['_rpm'] = num(r.get('RPM'))
        r['_map'] = num(r.get('MAP'))
        r['_tps'] = num(r.get('TPS'))
        r['_clt'] = num(r.get('CLT'))
        r['_lam'] = num(r.get(col_lambda))
        r['_alvo'] = num(r.get('Lambda Target')) if tem_alvo else None
        r['_ve'] = num(r.get('VE _Current'))
        r['_gammae'] = num(pega_alias(r, 'Gammae', 'GammaE'))
        r['_rpmdot'] = num(pega_alias(r, 'rpm/s', 'RPMdot'), 0.0)
        r['_tpsdot'] = num(pega_alias(r, 'TPS DOT', 'TPSdot'), 0.0)

        # --- transitório ativo? preferir as flags da ECU; sem elas, heurística
        est = int(num(pega_alias(r, 'Engine', 'Engine Status'), 0) or 0) if tem_flags else None
        dfco_flag = num(r.get('DFCO'))
        ae_pct = num(r.get('Accel Enrich'))
        # 'Gwarm' (correção de aquecimento, só existe no log padrão do
        # TunerStudio) é mais confiável que o bit WARMUP do byte de status:
        # num log real o bit ficou LIGADO o tempo todo (100% das amostras)
        # com CLT estável em 87-92°C e Gwarm travado em 100% (sem nenhuma
        # correção de fato acontecendo) — o bit não reflete o que o motor
        # está fazendo nesse firmware/condição. Gwarm!=100% é o sinal
        # direto (o próprio fator aplicado), por isso tem prioridade;
        # sem ele (log antigo do nosso app), cai pro bit de novo.
        gwarm = num(r.get('Gwarm'))

        motivos = []
        if tem_flags and est is not None:
            if not (est >> BIT_RUNNING) & 1:
                motivos.append('parado')
            if (est >> BIT_CRANK) & 1:
                motivos.append('partida')
            if (est >> BIT_ASE) & 1:
                motivos.append('ASE')
            if gwarm is not None:
                if abs(gwarm - 100) > 1:
                    motivos.append('warmup')
            elif (est >> BIT_WARMUP) & 1:
                motivos.append('warmup')
            if (est >> BIT_AE_TPS) & 1 or (est >> BIT_AE_MAP) & 1:
                motivos.append('AE')
            if (est >> BIT_DECEL_TPS) & 1 or (est >> BIT_DECEL_MAP) & 1:
                motivos.append('enleanment')
        if dfco_flag is not None and dfco_flag >= 1:
            motivos.append('DFCO')
        elif dfco_flag is None and r['_gammae'] == 0:
            # log antigo, sem a flag: GammaE==0 é o marcador de corte
            motivos.append('DFCO(gammae)')
        if ae_pct is not None and abs(ae_pct - 100) > 1:
            motivos.append('AE(pct)')

        r['_transitorio'] = motivos

    # --- TPS mexendo: pelo TPS DOT ou pela própria coluna TPS numa janela
    #     curta (o TPS DOT do log padrão do TS é quantizado em 15 %/s — num
    #     log real 7-9% das amostras aprovadas tinham TPS variando >2% em 1 s
    #     com TPS DOT zerado)
    j = 0
    for i, r in enumerate(dados):
        while dados[j]['_seg'] != r['_seg'] or dados[j]['_t'] < r['_t'] - TPS_JANELA_S:
            j += 1
        jan = [x['_tps'] for x in dados[j:i + 1] if x['_tps'] is not None]
        delta = (max(jan) - min(jan)) if jan else 0.0
        r['_tps_mexe'] = abs(r['_tpsdot']) > TPS_MOVIMENTO or delta > TPS_DELTA

    # --- tempo desde o último transitório/movimento de TPS (o começo de um
    #     trecho conta como transitório: não se sabe o que veio antes)
    ult_trans = ult_tps = -1e9
    seg_ant = None
    for r in dados:
        if r['_seg'] != seg_ant:
            ult_trans, seg_ant = r['_t'], r['_seg']
        if r['_transitorio']:
            ult_trans = r['_t']
        if r['_tps_mexe']:
            ult_tps = r['_t']
        r['_desde_trans'] = r['_t'] - ult_trans
        r['_desde_tps'] = r['_t'] - ult_tps

    # --- e o tempo ATÉ o próximo: com o atraso da sonda estimado (não
    #     medido), amostra colada antes do TPS mexer pode casar com lambda já
    #     do transitório
    prox = 1e9
    seg_ant = None
    for r in reversed(dados):
        if r['_seg'] != seg_ant:
            prox, seg_ant = 1e9, r['_seg']
        if r['_transitorio'] or r['_tps_mexe']:
            prox = r['_t']
        r['_ate_trans'] = prox - r['_t']

    # --- estabilidade do MAP numa janela, e tendência (subindo/descendo)
    j = 0
    for i, r in enumerate(dados):
        while dados[j]['_seg'] != r['_seg'] or dados[j]['_t'] < r['_t'] - MAP_JANELA_S:
            j += 1
        jan = [x['_map'] for x in dados[j:i + 1] if x['_map'] is not None]
        if len(jan) >= 2:
            r['_map_var'] = max(jan) - min(jan)
            r['_map_tend'] = jan[-1] - jan[0]
        else:
            r['_map_var'], r['_map_tend'] = 0.0, 0.0

    # --- lambda casado com o atraso da sonda (lambda de agora reflete o que
    #     queimou antes; então a condição de AGORA casa com lambda do FUTURO)
    k = 0
    for i, r in enumerate(dados):
        fluxo = (r['_rpm'] or 0) * (r['_map'] or 0)
        atraso = DELAY_REF_S * (DELAY_REF_FLUXO / fluxo) if fluxo > 0 else DELAY_MAX_S
        atraso = min(max(atraso, DELAY_MIN_S), DELAY_MAX_S)
        r['_atraso'] = atraso
        alvo_t = r['_t'] + atraso
        k = max(k, i)
        while k < len(dados) - 1 and dados[k]['_seg'] == r['_seg'] and dados[k]['_t'] < alvo_t:
            k += 1
        if dados[k]['_seg'] != r['_seg'] or dados[k]['_t'] < alvo_t:
            r['_lam_casado'] = None   # o lambda dessa queima caiu fora do trecho
        else:
            r['_lam_casado'] = dados[k]['_lam']
        r['_idx_lam'] = k

    return dados


# ------------------------------------------------------------------- filtro
def avaliar(r):
    """Devolve (peso, motivo_do_descarte). peso 0 = descartada."""
    if r['_rpm'] is None or r['_map'] is None or r['_lam_casado'] is None:
        return 0.0, 'sem dados'
    if r['_clt'] is not None and r['_clt'] < CLT_MIN:
        return 0.0, 'motor frio'
    lam = r['_lam_casado']
    if not (LAMBDA_VALIDO[0] <= lam <= LAMBDA_VALIDO[1]):
        return 0.0, 'lambda fora de faixa'
    if r['_transitorio']:
        return 0.0, 'transitório: ' + '+'.join(r['_transitorio'])
    if r['_desde_trans'] < SETTLE_APOS_TRANSITORIO:
        return 0.0, 'assentando pós-transitório'
    if r['_desde_tps'] < SETTLE_APOS_TRANSITORIO:
        return 0.0, 'assentando pós-TPS'
    if r['_ate_trans'] < PRE_TRANSITORIO:
        return 0.0, 'colado antes de TPS/transitório'

    # peso contínuo: quanto mais parado e mais tempo assentado, maior. Forma
    # 1/(1+x²) e não gaussiana: cai à metade na escala mas tem cauda longa —
    # rpmdot alto classifica a amostra como pior, não some com ela (quem
    # elimina excesso agora é o limite por célula, escolhendo as melhores).
    w_rpm = 1.0 / (1.0 + (r['_rpmdot'] / RPMDOT_ESCALA) ** 2)
    w_map = 1.0 / (1.0 + (r['_map_var'] / MAP_ESTAVEL) ** 2)
    folga = min(r['_desde_trans'], r['_desde_tps']) - SETTLE_APOS_TRANSITORIO
    rampa = min(1.0, folga / SETTLE_RAMPA) if SETTLE_RAMPA > 0 else 1.0
    w_set = PESO_SETTLE_MIN + (1.0 - PESO_SETTLE_MIN) * rampa
    return w_rpm * w_map * w_set, None


# ---------------------------------------------------------------- células
def bin_de(v, bins):
    """Índice do bin (com clamp nas pontas), estilo tabela do TunerStudio."""
    if v is None or not bins:
        return None
    if v <= bins[0]:
        return 0
    for i in range(len(bins) - 1):
        if bins[i] <= v < bins[i + 1]:
            return i
    return len(bins) - 1


def vertice_de(v, bins):
    """Índice do ponto da tabela mais próximo (com clamp nas pontas). É o
    ponto que mais pesa na interpolação naquela posição, e é onde o autotune
    do TS conta o 'hit' — 2450 rpm é a coluna 2400, não a 2000."""
    if v is None or not bins:
        return None
    return min(range(len(bins)), key=lambda i: abs(bins[i] - v))


def grade_padrao(dados):
    """Sem tune: grade genérica só pra o limite por célula ter onde contar."""
    return [float(m) for m in range(10, 260, 6)], [float(r) for r in range(400, 9000, 400)]


def limitar_por_celula(dados, load_bins, rpm_bins, limiar, max_s):
    """Marca r['_aceito']. Célula com mais de max_s segundos de amostra fica
    só com as melhores; o resto fica com tudo que passou do limiar.

    'Melhores' com desconto por passagem: prioridade = peso × 0,5 a cada
    segundo já usado daquela mesma passagem pela célula. Dez passagens de
    0,5 s valem mais que um cruzeiro longo de 5 s, que é uma condição só
    (mesmo IAT, mesma ladeira) — mas o desconto é suave o bastante pra o
    2o segundo de uma passagem boa ainda ganhar do melhor de uma ruim."""
    cand = [r for r in dados if r['_peso'] > 0 and r['_peso'] >= limiar]
    for r in dados:
        r['_aceito'] = False
        r['_cel'] = None
    if not cand:
        return {}, 0
    dts = sorted(b['_t'] - a['_t'] for a, b in zip(dados, dados[1:])
                 if a['_seg'] == b['_seg'] and b['_t'] > a['_t'])
    dt = dts[len(dts) // 2] if dts else 0.1
    max_n = int(round(max_s / dt)) if max_s and max_s > 0 else None

    # passagens: sequência contínua na mesma célula (buraco > 0,5 s quebra)
    passagens = defaultdict(list)
    ult = {}
    n_pass = 0
    for r in cand:
        cel = (vertice_de(r['_rpm'], rpm_bins), vertice_de(r['_map'], load_bins))
        r['_cel'] = cel
        a = ult.get(cel)
        if a is None or a[0] != r['_seg'] or r['_t'] - a[1] > 0.5:
            n_pass += 1
            ult[cel] = (r['_seg'], r['_t'], n_pass)
        else:
            ult[cel] = (r['_seg'], r['_t'], a[2])
        passagens[(cel, ult[cel][2])].append(r)

    por_cel = defaultdict(list)
    for (cel, _), rs in passagens.items():
        rs.sort(key=lambda x: -x['_peso'])
        for pos, r in enumerate(rs):
            por_cel[cel].append((r['_peso'] * 0.5 ** (pos * dt), r))

    info = {}
    for cel, itens in por_cel.items():
        itens.sort(key=lambda x: -x[0])
        manter = itens if max_n is None else itens[:max_n]
        for _, r in manter:
            r['_aceito'] = True
        info[cel] = (len(itens), len(manter))
    return info, dt


# ------------------------------------------------------------------ relatórios
def relatorio_limiar(dados):
    print('\n--- quanto sobra por limiar de peso (antes do limite por célula) ---')
    pesos = [r['_peso'] for r in dados if r['_peso'] > 0]
    total = len(dados)
    for lim in [0.0, 0.05, 0.1, 0.3, 0.5, 0.7, 0.9]:
        n = sum(1 for p in pesos if p >= lim)
        print(f'   peso >= {lim:.2f}: {n:6d} amostras ({100*n/total:5.1f}% do log)')


def relatorio_celulas(info, load_bins, rpm_bins, dt, max_s):
    """Mapa de amostras mantidas por ponto da tabela (o 'hit count' do
    autotune do TS, em texto). Linha = carga (maior em cima), coluna = rpm."""
    print(f'\n--- amostras mantidas por ponto da tabela (limite {max_s:g} s '
          f'≈ {int(round(max_s/dt)) if max_s else "sem"} amostras) ---')
    if not info:
        print('   nenhuma')
        return
    capadas = sum(1 for n, m in info.values() if m < n)
    antes = sum(n for n, _ in info.values())
    depois = sum(m for _, m in info.values())
    print(f'   pontos com amostra: {len(info)} de {len(rpm_bins)*len(load_bins)}'
          f' | {capadas} no limite | {antes} -> {depois} amostras')
    cols = sorted({c[0] for c in info})
    cols = list(range(min(cols), max(cols) + 1))
    print('   kPa\\rpm ' + ''.join(f'{rpm_bins[c]:>6.0f}' for c in cols))
    for il in sorted({c[1] for c in info}, reverse=True):
        cel = []
        for ir in cols:
            v = info.get((ir, il))
            cel.append(f'{v[1]:>5d}{"*" if v[1] < v[0] else " "}' if v else '     .')
        print(f'   {load_bins[il]:>6.0f}  ' + ''.join(cel))
    print('   (* = célula no limite, ficaram só as melhores)')
    fracas = sum(1 for _, m in info.values() if m * dt < 0.5)
    print(f'   pontos com menos de 0,5 s de amostra (acerto pouco confiável): {fracas}')


def relatorio_bins(dados, load_bins, res_map=None):
    """O 'conselheiro de bins' — serve pra qualquer carro, é só o log."""
    print('\n--- conselho de bins de carga (a partir deste log) ---')
    inj = [r['_map'] for r in dados if not r['_transitorio'] and r['_map'] is not None]
    if not inj:
        print('   sem amostras injetando')
        return
    s = sorted(inj)
    q = lambda p: s[int(p * (len(s) - 1))]
    print(f'   MAP injetando: min={s[0]:.0f}  p1={q(.01):.0f}  p5={q(.05):.0f}  '
          f'mediana={q(.5):.0f}  p95={q(.95):.0f}  max={s[-1]:.0f}')
    print(f'   >> primeiro bin sugerido: {q(.01):.0f} kPa '
          f'(p1 das amostras injetando — abaixo disso é essencialmente corte)')
    if load_bins:
        abaixo = sum(1 for v in inj if v < load_bins[0])
        if abaixo:
            print(f'   !! {abaixo} amostras ({100*abaixo/len(inj):.1f}%) estão ABAIXO do '
                  f'primeiro bin atual ({load_bins[0]:.0f}) — todas grampeiam na 1a linha')
        # bins separados por menos do que o sensor consegue distinguir
        if res_map:
            print(f'   resolução do sensor MAP desta tune: {res_map:.2f} kPa por contagem de ADC')
            for i in range(len(load_bins) - 1):
                d = load_bins[i+1] - load_bins[i]
                if d < 4 * res_map:
                    print(f'   !! bins {load_bins[i]:.0f} e {load_bins[i+1]:.0f} a {d:.0f} kPa '
                          f'(~{d/res_map:.1f} contagens de ADC) — fino demais pra resolver')
    # sugestão por quantis: bins que dividem o tempo de uso em partes iguais
    n_bins = len(load_bins) if load_bins else 16
    sug = sorted({round(q(i / n_bins)) for i in range(n_bins)})
    print(f'   bins por uso igual ({n_bins} faixas): {sug}')


def teste_subida_descida(dados, load_bins, rpm_bins, limiar):
    """Mesma célula, carga subindo x descendo: a mistura difere? Usa todas
    as aprovadas, não só as que sobraram do limite por célula — é análise,
    não saída, e o limite deixaria pouca célula com 20 de cada lado."""
    print(f'\n--- subida x descida na MESMA célula (peso >= {limiar}, antes do limite) ---')
    grupos = defaultdict(lambda: {'sobe': [], 'desce': [], 'plano': []})
    usaveis = 0
    for r in dados:
        if r['_peso'] <= 0 or r['_peso'] < limiar or r['_alvo'] in (None, 0) or r['_lam_casado'] is None:
            continue
        ir = bin_de(r['_rpm'], rpm_bins) if rpm_bins else int((r['_rpm'] or 0) // 500)
        il = bin_de(r['_map'], load_bins) if load_bins else int((r['_map'] or 0) // 10)
        erro = (r['_lam_casado'] - r['_alvo']) / r['_alvo'] * 100
        t = r['_map_tend']
        cls = 'sobe' if t > 0.5 else ('desce' if t < -0.5 else 'plano')
        grupos[(ir, il)][cls].append(erro)
        usaveis += 1
    print(f'   amostras com alvo de lambda disponível: {usaveis}')
    linhas = []
    for (ir, il), g in grupos.items():
        if len(g['sobe']) >= 20 and len(g['desce']) >= 20:
            ms = sum(g['sobe']) / len(g['sobe'])
            md = sum(g['desce']) / len(g['desce'])
            linhas.append((abs(ms - md), ir, il, ms, md, len(g['sobe']), len(g['desce'])))
    if not linhas:
        print('   nenhuma célula tem >=20 amostras dos dois lados — sem conclusão')
        return
    linhas.sort(reverse=True)
    print('   célula (rpm/kPa) | erro% subindo | erro% descendo | diferença | n')
    difs = []
    for d, ir, il, ms, md, ns, nd in linhas[:12]:
        rl = rpm_bins[ir] if rpm_bins else ir * 500
        ll = load_bins[il] if load_bins else il * 10
        print(f'      {rl:5.0f}/{ll:4.0f} | {ms:+8.2f}% | {md:+9.2f}% | {ms-md:+8.2f}pp | {ns}/{nd}')
        difs.append(ms - md)
    med = sum(difs) / len(difs)
    print(f'   >> diferença média (subindo menos descendo): {med:+.2f} pontos percentuais')
    print('      positivo = fica mais POBRE subindo; negativo = mais RICO subindo')


# -------------------------------------------------------------------- saída
def escrever_msl(caminho, cab, nomes, unid, dados):
    aceitos = [r for r in dados if r['_aceito']]
    with open(caminho, 'w', encoding='utf-8') as f:
        for l in cab:
            f.write(l + '\n')
        f.write('\t'.join(nomes + ['FilterWeight']) + '\n')
        f.write('\t'.join(list(unid) + ['']) + '\n')
        for r in aceitos:
            f.write('\t'.join([r.get(n, '') for n in nomes] + [f"{r['_peso']:.3f}"]) + '\n')
    return len(aceitos)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('logs', nargs='+')
    ap.add_argument('--tune', default=None,
                    help='padrão: a do projeto TS que tem o .mlg de mesmo nome; senão Omega 3.6')
    ap.add_argument('--min-peso', type=float, default=0.05,
                    help='piso de peso (só tira o lixo; quem enxuga célula cheia é --max-por-celula)')
    ap.add_argument('--max-por-celula', type=float, default=5.0,
                    help='segundos de amostra por ponto da tabela; 0 = sem limite')
    ap.add_argument('--lambda', dest='col_lambda', default=None,
                    help='coluna da sonda de referência; padrão: Lambda2 se existir, senão Lambda')
    ap.add_argument('--saida', default='.')
    args = ap.parse_args()

    for caminho in args.logs:
        print('\n' + '=' * 72)
        print(f'LOG: {caminho}')
        tune = args.tune or achar_tune(caminho) or TUNE_PADRAO
        load_bins, rpm_bins = ler_bins_tune(tune)
        res_map = ler_resolucao_map(tune)
        if load_bins and rpm_bins:
            print(f'  tune: {tune}')
            print(f'  bins de carga: {[int(b) for b in load_bins]}')
            print(f'  bins de rpm:   {[int(b) for b in rpm_bins]}')
            bins_cel = (load_bins, rpm_bins)
        else:
            print(f'  (tune {tune} sem bins: limite por célula numa grade genérica)')
            bins_cel = grade_padrao(None)

        cab, nomes, unid, dados = ler_msl(caminho)
        if not dados:
            print('  vazio'); continue
        tem_flags = 'Engine' in dados[0] or 'Engine Status' in dados[0]
        n_bruto = len(dados)
        col_lam = coluna_lambda(dados, args.col_lambda)
        dados = preparar(dados, col_lam)
        n_seg = len({r['_seg'] for r in dados})
        print(f'  {n_bruto} amostras ({n_bruto - len(dados)} sem Time válido, {n_seg} trecho(s))'
              f' | flags da ECU: {"sim" if tem_flags else "não (log antigo, usando GammaE)"}'
              f' | sonda: {col_lam}')

        motivos = Counter()
        for r in dados:
            r['_peso'], mot = avaliar(r)
            if mot:
                motivos[mot] += 1

        print('\n--- por que amostras foram descartadas ---')
        for m, n in motivos.most_common(10):
            print(f'   {n:6d}  {m}')

        relatorio_limiar(dados)
        info, dt = limitar_por_celula(dados, bins_cel[0], bins_cel[1],
                                      args.min_peso, args.max_por_celula)
        relatorio_celulas(info, bins_cel[0], bins_cel[1], dt, args.max_por_celula)
        relatorio_bins(dados, load_bins, res_map)
        teste_subida_descida(dados, load_bins, rpm_bins, args.min_peso)

        base = os.path.basename(caminho).replace('.msl', '')
        saida = os.path.join(args.saida, f'{base}_filtrado.msl')
        n = escrever_msl(saida, cab, nomes, unid, dados)
        print(f'\n>> gerado: {saida}  ({n} amostras, peso >= {args.min_peso}, '
              f'até {args.max_por_celula:g} s por célula)')


if __name__ == '__main__':
    main()
