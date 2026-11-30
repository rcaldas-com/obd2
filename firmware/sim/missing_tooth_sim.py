#!/usr/bin/env python3
"""
Simulação do decoder de roda com dente faltante da Speeduino (202501.7),
portado linha a linha de speeduino/decoders.cpp: triggerPri_missingTooth()
e setFilter(). Serve pra validar no PC, antes de gravar, as duas opções de
compilação do patch:

  MISSING_TOOTH_ALWAYS_CHECK_GAP       procura a falha em todo dente
  MISSING_TOOTH_SYNC_LOSS_ON_OVERCOUNT passou do nº de dentes sem achar a
                                       falha = perda de sync, em vez de assumir
                                       dente 1 (só junto com a de cima)

As duas só agem com sync e >= 2000 rpm; abaixo disso (partida, marcha
lenta) o caminho é exatamente o oficial. ALWAYS_CHECK_GAP lá dentro:
  - procura a falha em todo dente;
  - a falha só vale se durar >= (faltam + 0,5) períodos médios de dente da
    última volta (senão é o dente seguinte a um intervalo encurtado pelo
    ruído, e o oficial perde sync à toa e ressincroniza no dente errado);
  - falha plausível com contagem incompleta: conta sync loss e ressincroniza
    ali mesmo (o oficial perde sync e, como não atualiza toothLastToothTime
    nesse ramo, ressincroniza no dente seguinte — errado por mais uma volta).

Cenário: roda girando em rotação constante, sincronizada; injeta UM pulso
espúrio num intervalo entre dentes (cada posição da roda, inclusive o vão da
falha) numa fração do intervalo, e segue N voltas medindo:

  dentes errados  dentes reais rotulados com número diferente do verdadeiro
                  COM sync declarado — ponto e injeção calculados no ângulo
                  errado, em silêncio (em voltas: dentes / dentes reais)
  dentes sem sync dentes reais sem sync (centelha/injeção não agendada)
  sync loss       incrementos de syncLossCounter (o que o TS mostra)
  persistente     ainda errado na última volta simulada

Só o que mexe na contagem/sync foi portado: RPM fica constante (o firmware
recalcula pela volta, e fica ~igual com a roda 1 dente deslocada), ignição
não sequencial (sync vai direto pra hasSync, sem HALFSYNC/came).

Uso:
    python3 missing_tooth_sim.py [--rpm 3500] [--dentes 60] [--faltam 2]
                                 [--voltas 12] [--detalhe]
"""

import argparse

FILTER_OFF, FILTER_LITE, FILTER_MEDIUM, FILTER_AGGRESSIVE = 0, 1, 2, 3
NOMES_FILTRO = {FILTER_OFF: 'Off', FILTER_LITE: 'Lite',
                FILTER_MEDIUM: 'Medium', FILTER_AGGRESSIVE: 'Aggressive'}
MAX_RPM = 18000
MICROS_PER_SEC = 1_000_000
U32 = 0xFFFFFFFF


class Decoder:
    """Estado global do decoders.cpp que o triggerPri_missingTooth usa."""

    def __init__(self, dentes, faltam, filtro, rpm, always_check, overcount, crank_rpm=400):
        self.triggerTeeth = dentes
        self.triggerMissingTeeth = faltam
        self.triggerFilter = filtro
        self.always_check = always_check
        self.overcount = overcount
        # triggerSetup_missingTooth()
        self.triggerActualTeeth = dentes - faltam
        self.triggerFilterTime = MICROS_PER_SEC // (MAX_RPM // 60 * dentes)
        self.toothLastToothTime = 0
        self.toothLastMinusOneToothTime = 0
        self.toothCurrentCount = 0
        self.toothOneTime = 0
        self.toothOneMinusOneTime = 0
        # currentStatus
        self.hasSync = False
        self.syncLossCounter = 0
        self.startRevolutions = 0
        self.RPM = rpm
        self.crankRPM = crank_rpm

    def is_cranking(self):
        return self.RPM < self.crankRPM and self.startRevolutions == 0

    def set_filter(self, curGap):
        f = self.triggerFilter
        if f == FILTER_OFF:
            self.triggerFilterTime = 0
        elif f == FILTER_LITE:
            self.triggerFilterTime = curGap >> 2
        elif f == FILTER_MEDIUM:
            self.triggerFilterTime = curGap >> 1
        elif f == FILTER_AGGRESSIVE:
            self.triggerFilterTime = (curGap * 3) >> 2
        else:
            self.triggerFilterTime = 0

    def falha_plausivel(self, curGap):
        """Só com ALWAYS_CHECK_GAP (com sync, >= 2000 rpm): a falha tem que
        durar pelo menos (faltam + 2)/2 períodos médios de dente da última
        volta (2,0 na 60-2, cuja falha dura 3; 1,5 na 36-1, cuja falha dura 2)
        — senão é o dente seguinte a um intervalo encurtado por ruído, que
        dura ~1. Meio-termo: (faltam + 0,5) rejeitava falha real em
        aceleração forte (a média é da volta anterior).
        Sem divisão (ISR no AVR): curGap*2*dentes >= volta*(faltam+2)."""
        if self.toothOneMinusOneTime == 0:
            return True       # ainda sem uma volta medida: sem base, critério oficial
        volta = (self.toothOneTime - self.toothOneMinusOneTime) & U32
        return curGap * 2 * self.triggerTeeth >= volta * (self.triggerMissingTeeth + 2)

    def pulso(self, curTime):
        """triggerPri_missingTooth(), com curTime = micros()."""
        curGap = (curTime - self.toothLastToothTime) & U32
        if curGap < self.triggerFilterTime:
            return
        self.toothCurrentCount += 1

        if self.toothLastToothTime > 0 and self.toothLastMinusOneToothTime > 0:
            isMissingTooth = False
            # ALWAYS_CHECK_GAP só vale com sync e >= 2000 rpm; fora disso o
            # caminho é exatamente o oficial
            estrito = self.always_check and self.hasSync and self.RPM >= 2000
            checa = estrito or (not self.hasSync) or self.RPM < 2000 or \
                self.toothCurrentCount >= (3 * self.triggerActualTeeth >> 2)
            if checa:
                ult = (self.toothLastToothTime - self.toothLastMinusOneToothTime) & U32
                if self.triggerMissingTeeth == 1:
                    targetGap = (3 * ult) >> 1
                else:
                    targetGap = ult * self.triggerMissingTeeth

                falha = curGap > targetGap and (not estrito or self.falha_plausivel(curGap))
                if estrito and self.overcount and not falha and \
                        self.toothCurrentCount > self.triggerActualTeeth:
                    # passou do nº de dentes sem a falha: a contagem está
                    # errada — perde sync e segue como dente normal; a falha
                    # real (logo adiante) ressincroniza no lugar certo
                    self.hasSync = False
                    self.syncLossCounter += 1
                elif falha or self.toothCurrentCount > self.triggerActualTeeth:
                    isMissingTooth = True
                    if estrito and self.toothCurrentCount < self.triggerActualTeeth:
                        # falha plausível com contagem incompleta: a contagem é
                        # que estava errada — registra e ressincroniza AQUI
                        self.syncLossCounter += 1
                    if self.toothCurrentCount < self.triggerActualTeeth and self.hasSync and not estrito:
                        self.hasSync = False
                        self.syncLossCounter += 1
                    else:
                        if self.hasSync:
                            self.startRevolutions += 1
                        else:
                            self.startRevolutions = 0
                        self.toothCurrentCount = 1
                        self.toothOneMinusOneTime = self.toothOneTime
                        self.toothOneTime = curTime
                        self.hasSync = True   # não sequencial
                        self.triggerFilterTime = 0
                        self.toothLastMinusOneToothTime = self.toothLastToothTime
                        self.toothLastToothTime = curTime

            if not isMissingTooth:
                self.set_filter(curGap)
                self.toothLastMinusOneToothTime = self.toothLastToothTime
                self.toothLastToothTime = curTime
        else:
            self.toothLastMinusOneToothTime = self.toothLastToothTime
            self.toothLastToothTime = curTime


def eventos(dentes, faltam, rpm, voltas, espurio=None, t0=10_000):
    """Gera (tempo_us, dente_real_ou_None, volta). Dente real 1 = primeiro
    depois da falha. espurio = (volta, apos_dente, fracao): um pulso extra
    entre o dente 'apos_dente' e o próximo (apos_dente = ultimo dente real
    = pulso dentro do vão da falha)."""
    T = 60 * MICROS_PER_SEC / (rpm * dentes)   # período de um dente
    reais = dentes - faltam
    ev = []
    for v in range(voltas):
        base = t0 + v * dentes * T
        for k in range(1, reais + 1):
            ev.append((base + (k - 1) * T, k, v))
        if espurio and espurio[0] == v:
            _, apos, frac = espurio
            intervalo = T * (faltam + 1) if apos == reais else T
            ev.append((base + (apos - 1) * T + frac * intervalo, None, v))
    ev.sort(key=lambda e: e[0])
    return [(int(round(t)), k, v) for t, k, v in ev]


def rodar(dentes, faltam, rpm, filtro, always_check, overcount, espurio, voltas, v_esp=4):
    """Devolve (dentes_errados, dentes_sem_sync, sync_loss, errado_na_ultima_volta)."""
    d = Decoder(dentes, faltam, filtro, rpm, always_check, overcount)
    errados, sem_sync = 0, 0
    sl_antes = None
    errada_ultima = False
    for t, real, v in eventos(dentes, faltam, rpm, voltas, espurio):
        d.pulso(t)
        if v < v_esp:
            continue          # aquecimento: ainda sincronizando (espúrio vem na volta v_esp)
        if sl_antes is None:
            sl_antes = d.syncLossCounter
        if real is None:
            continue
        if not d.hasSync:
            sem_sync += 1
        elif d.toothCurrentCount != real:
            errados += 1
            if v == voltas - 1:
                errada_ultima = True
    return errados, sem_sync, d.syncLossCounter - (sl_antes or 0), errada_ultima


def rampa(dentes, faltam, filtro, ac, oc, rpm_ini, rpm_fim, taxa):
    """Sem ruído, rotação variando a `taxa` rpm/s de rpm_ini a rpm_fim. O
    critério de plausibilidade usa o período médio da volta ANTERIOR — aqui
    é onde ele poderia rejeitar uma falha real. Devolve (dentes errados,
    dentes sem sync, sync loss) depois de sincronizar."""
    d = Decoder(dentes, faltam, filtro, rpm_ini, ac, oc)
    reais = dentes - faltam
    t, rpm, k = 10_000.0, float(rpm_ini), 1
    errados = sem_sync = 0
    sl0 = None
    voltas = 0
    sobe = rpm_fim > rpm_ini
    while voltas < 4 or (rpm < rpm_fim if sobe else rpm > rpm_fim):
        d.RPM = int(rpm)
        d.pulso(int(round(t)))
        if voltas >= 3:
            if sl0 is None:
                sl0 = d.syncLossCounter
            if not d.hasSync:
                sem_sync += 1
            elif d.toothCurrentCount != k:
                errados += 1
        T = 60e6 / (rpm * dentes)
        passo = T * (faltam + 1) if k == reais else T
        t += passo
        if voltas >= 3:
            rpm += taxa * passo / 1e6 * (1 if sobe else -1)
        if k == reais:
            k, voltas = 1, voltas + 1
        else:
            k += 1
    return errados, sem_sync, d.syncLossCounter - (sl0 or 0)


def rampas(args):
    print('\n=== sem ruído, rotação variando (falso positivo do critério de plausibilidade?) ===')
    casos = [(2000, 7000, 5000), (2000, 7000, 15000), (2000, 7000, 30000), (2000, 7000, 50000),
             (7000, 2000, 10000), (7000, 2000, 30000), (6500, 1000, 50000)]
    for nome, ac, oc in VARIANTES:
        res = []
        for f in (FILTER_OFF, FILTER_MEDIUM):
            for a, b, tx in casos:
                res.append(rampa(args.dentes, args.faltam, f, ac, oc, a, b, tx))
        tot = tuple(sum(x) for x in zip(*res))
        print(f'{nome:26s} dentes errados {tot[0]}, sem sync {tot[1]}, sync loss {tot[2]} '
              f'({len(res)} rampas: ' + ', '.join(f'{a}->{b}@{tx}' for a, b, tx in casos) + ' rpm/s, Off e Medium)')


VARIANTES = [
    ('oficial', False, False),
    ('ALWAYS_CHECK_GAP', True, False),
    ('ALWAYS_CHECK + OVERCOUNT', True, True),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rpm', type=int, default=3500)
    ap.add_argument('--dentes', type=int, default=60)
    ap.add_argument('--faltam', type=int, default=2)
    ap.add_argument('--voltas', type=int, default=12)
    ap.add_argument('--filtros', default='Off,Medium')
    ap.add_argument('--detalhe', action='store_true', help='lista os piores casos')
    args = ap.parse_args()

    reais = args.dentes - args.faltam
    fracs = [i / 20 for i in range(1, 20)]          # 5% a 95% do intervalo
    v_esp = 4                                        # espúrio na 5a volta (já sincronizado)
    filtros = [k for k, n in NOMES_FILTRO.items() if n in args.filtros.split(',')]

    print(f'roda {args.dentes}-{args.faltam} a {args.rpm} rpm | 1 pulso espúrio por caso, '
          f'{reais} posições x {len(fracs)} frações = {reais*len(fracs)} casos | '
          f'{args.voltas - v_esp} voltas medidas depois do pulso')
    # sanidade: sem espúrio nenhuma variante pode errar
    for nome, ac, oc in VARIANTES:
        for f in filtros:
            r = rodar(args.dentes, args.faltam, args.rpm, f, ac, oc, None, args.voltas)
            assert r == (0, 0, 0, False), (nome, f, r)

    for f in filtros:
        print(f'\n=== filtro {NOMES_FILTRO[f]} ===')
        print(f'{"variante":26s} {"casos c/ erro":>13s} {"pior caso":>16s} {"persistente":>11s} '
              f'{"máx s/sync":>10s} {"máx sync loss":>13s} {"silenciosos":>11s}')
        for nome, ac, oc in VARIANTES:
            ruins, max_e, persist, max_ss, max_sl, silenc = 0, 0, 0, 0, 0, 0
            piores = []
            for apos in range(1, reais + 1):
                for fr in fracs:
                    ne, ss, sl, ult = rodar(args.dentes, args.faltam, args.rpm, f, ac, oc,
                                            (v_esp, apos, fr), args.voltas)
                    ruins += ne > 0
                    max_e = max(max_e, ne)
                    persist += ult
                    max_ss = max(max_ss, ss)
                    max_sl = max(max_sl, sl)
                    silenc += ne > 0 and sl == 0
                    piores.append((ne, ss, apos, fr))
            pior = f'{max_e} dentes={max_e/reais:.2f}v'
            print(f'{nome:26s} {ruins:13d} {pior:>16s} {persist:11d} {max_ss:10d} {max_sl:13d} {silenc:11d}')
            if args.detalhe:
                piores.sort(reverse=True)
                for ne, ss, apos, fr in piores[:3]:
                    print(f'      pior: espúrio após dente {apos} a {fr:.0%} do intervalo -> '
                          f'{ne} dentes com ângulo errado, {ss} sem sync')
    print('\n"pior caso" = máximo de dentes reais rotulados errado COM sync (ângulo errado em '
          'silêncio), em voltas de roda; "persistente" = casos ainda errados na última volta;\n'
          '"silenciosos" = casos com ângulo errado e NENHUM sync loss contado (invisível no TS)')
    rampas(args)

if __name__ == '__main__':
    main()
