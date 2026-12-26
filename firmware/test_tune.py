"""Testes do tune.py (rodar: python3 -m unittest test_tune, de firmware/).

Um ini e um .msq mínimos cobrem as armadilhas do ini da Speeduino; com os
arquivos reais presentes, confere também contra a EEPROM lida da ECU."""
import base64
import os
import struct
import tempfile
import unittest

import tune

INI = r"""
[Constants]
    endianness = little
    nPages = 2
    pageSize = 8, 6
page = 1
#if CELSIUS
      fanSP     = scalar, U08, 0, "C", 1.0, -40, -40, 215, 0
#else
      fanSP     = scalar, U08, 0, "F", 1.8, -22.23, -40, 419, 0
#endif
      fanEnable      = bits, U08, 1, [0:1], "Off", "On/Off", "PWM", "INVALID"
      proto     = bits, U08, 1, [2:4], "A (x)". "B (y)". "C", "D", "E", "F"
      stoich    = scalar, U08, 2, ":1", 0.1, 0.0, 0.0, 25.5, 1
      lambdaVal = scalar, U08, 3, "Lambda", {0.1 / stoich}, 0, 0, 2, 3
      afrVal    = scalar, U08, lastOffset, "AFR", 0.1, 0, 7, 25.5, 1
      ponto     = scalar, S08, 4, "deg", 1, 0, -40, 70, 0
      rpmLim    = scalar, U16, 6, "rpm", 1, 0, 0, 9000, 0
page = 2
      eixo      = array, U08, 0, [3], "kPa", {res}, 0, 0, 511, 0
      tabela    = array, U08, 3, [1x3], "%", 1, 0, 0, 255, 0
[OutputChannels]
   res = { (fanEnable == 0 || fanEnable == 2) ? 2.0 : 0.5 }
"""

MSQ = """<?xml version="1.0" encoding="ISO-8859-1"?>
<msq xmlns="http://www.msefi.com/:msq">
  <versionInfo fileFormat="5.0" nPages="2" signature="speeduino 202501"/>
  <page number="0" size="8">
    <constant digits="0" name="fanSP" units="C">96.0</constant>
    <constant name="fanEnable">"On/Off"</constant>
    <constant name="proto">"D"</constant>
    <constant digits="1" name="stoich" units=":1">14.7</constant>
    <constant digits="3" name="lambdaVal" units="Lambda">0.952</constant>
    <constant digits="1" name="afrVal" units="AFR">14.0</constant>
    <constant digits="0" name="ponto" units="deg">-10.0</constant>
    <constant digits="0" name="rpmLim" units="rpm">6500.0</constant>
  </page>
  <page number="1" size="6">
    <constant cols="1" digits="0" name="eixo" rows="3" units="kPa"> 20.0 40.5 100.0 </constant>
    <constant cols="3" digits="0" name="tabela" rows="1" units="%"> 50 60 70 </constant>
  </page>
</msq>
"""


def escreve(conteudo):
    f = tempfile.NamedTemporaryFile('w', delete=False, suffix='.tmp',
                                    encoding='latin-1')
    f.write(conteudo)
    f.close()
    return f.name


class TuneSintetico(unittest.TestCase):
    def setUp(self):
        self.ini = escreve(INI)
        self.msq = escreve(MSQ)

    def tearDown(self):
        os.unlink(self.ini)
        os.unlink(self.msq)

    def pagina(self, pac, n):
        p = pac['paginas'][n - 1]
        return base64.b64decode(p['dados']), base64.b64decode(p['mascara'])

    def test_bytes(self):
        pac, res = tune.compilar(self.msq, self.ini, ['CELSIUS'])
        d, m = self.pagina(pac, 1)
        self.assertEqual(d[0], 136)                     # 96 °C − (−40)
        self.assertEqual(d[1] & 0b11, 1)                # On/Off
        self.assertEqual((d[1] >> 2) & 0b111, 3)        # "D": ponto no lugar de vírgula não desloca
        self.assertEqual(d[2], 147)                     # 14.7 / 0.1
        self.assertEqual(d[3], 140)                     # 0.952 / (0.1/14.7) = 140 = AFR 14.0
        self.assertEqual(struct.unpack('<b', d[4:5])[0], -10)
        self.assertEqual(struct.unpack('<H', d[6:8])[0], 6500)
        self.assertEqual(m[5], 0)                       # byte 5 ninguém define: fica o da ECU
        self.assertEqual(m[1], 0b11111)                 # só os bits das duas opções
        d2, _ = self.pagina(pac, 2)
        self.assertEqual(list(d2[:3]), [40, 81, 200])   # res = 0.5 (fanEnable On/Off) → kPa / 0.5
        self.assertEqual(res['avisos'], [])

    def test_fahrenheit_avisa_unidade(self):
        pac, res = tune.compilar(self.msq, self.ini, [])
        self.assertTrue(any('fanSP' in a for a in res['avisos']))

    def test_apelido_conflitante(self):
        msq = escreve(MSQ.replace('>14.0<', '>15.0<'))
        try:
            with self.assertRaises(tune.ErroTune):
                tune.compilar(msq, self.ini, ['CELSIUS'])
        finally:
            os.unlink(msq)

    def test_ajuste_so_com_a_funcao_ligada(self):
        t = tune.Tune(self.ini, self.msq, ['CELSIUS'])
        aj, _ = t.ajustes()
        self.assertIn('fanSP', aj)
        self.assertEqual(aj['fanSP']['base'], 96)
        self.assertEqual((aj['fanSP']['pagina'], aj['fanSP']['offset']), (1, 0))
        msq = escreve(MSQ.replace('"On/Off"', '"Off"'))
        try:
            aj2, _ = tune.Tune(self.ini, msq, ['CELSIUS']).ajustes()
            self.assertNotIn('fanSP', aj2)
        finally:
            os.unlink(msq)


# Contra a ECU de verdade (Omega 2.2, 12/12/2026): o .msq salvo às 11:11 e a
# EEPROM lida às 11:30. Páginas de config ficam na EEPROM como na RAM; nas
# tabelas o eixo de carga é guardado invertido.
REAL_MSQ = os.environ.get('TUNE_MSQ', '/var/rcaldas/docs/tuner/Omega_2.2_0.4/2026-12-12_11.11.47.msq')
REAL_EEPROM = os.path.join(os.path.dirname(__file__), 'eeprom', '2026-12-12_11.30.37_antes-de-apagar.bin')
REAL_INI = os.path.join(os.path.dirname(__file__), 'publicados', '2026-12-20_omega22-v04_cab30910', 'speeduino.ini')
EEPROM_OFF = {1: 291, 2: 3, 3: 421, 4: 709, 5: 839, 6: 1127, 9: 1710, 10: 1902, 11: 2096, 13: 2580, 14: 2710}
TABELAS = {2, 3, 5, 11, 14}


@unittest.skipUnless(all(os.path.exists(p) for p in (REAL_MSQ, REAL_EEPROM, REAL_INI)), 'arquivos reais ausentes')
class TuneContraEcu(unittest.TestCase):
    def test_paginas_batem_com_a_eeprom(self):
        st = tune.settings_do_projeto(os.path.dirname(REAL_MSQ))
        pac, _ = tune.compilar(REAL_MSQ, REAL_INI, st)
        with open(REAL_EEPROM, 'rb') as f:
            ee = f.read()
        for p in pac['paginas']:
            n = p['n']
            if n not in EEPROM_OFF:
                continue
            d, m = base64.b64decode(p['dados']), base64.b64decode(p['mascara'])
            e = ee[EEPROM_OFF[n]:EEPROM_OFF[n] + len(d)]
            if n in TABELAS:
                e = e[:272] + e[272:288][::-1] + e[288:]
            dif = [i for i in range(len(d)) if (d[i] & m[i]) != (e[i] & m[i])]
            self.assertEqual(dif, [], f'página {n}')


if __name__ == '__main__':
    unittest.main()
