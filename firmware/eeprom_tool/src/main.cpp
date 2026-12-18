// Ferramenta de EEPROM pro fw.py: grava-se no lugar da Speeduino, manda a
// EEPROM pela serial e, se pedido, apaga (0xFF = chip novo). Não mexe em
// nenhum pino: tudo fica entrada (alta impedância), bicos e bobinas parados.
//
// Protocolo (115200, linhas terminadas em \n):
//   ao iniciar e no comando DUMP:  "EEPROM-TOOL 1 <tamanho>", depois uma
//     linha "AAAA:<64 hex>" por bloco de 32 bytes e "FIM <soma>" (soma dos
//     bytes, 16 bits, decimal);
//   comando APAGAR: grava 0xFF onde não for 0xFF, responde "APAGADA" e
//     faz um DUMP.
#include <Arduino.h>
#include <EEPROM.h>

#ifdef TESTE_SIM
#include <avr/eeprom.h>
// padrão conhecido nos primeiros 64 bytes (o simavr carrega a seção .eeprom)
uint8_t EEMEM padrao[64] = {
  0x00, 0x01, 0x02, 0x03, 0x10, 0x20, 0x30, 0x40, 0x55, 0xAA, 0x7F, 0x80, 0xFE, 0xFF, 0x12, 0x34,
  0x00, 0x01, 0x02, 0x03, 0x10, 0x20, 0x30, 0x40, 0x55, 0xAA, 0x7F, 0x80, 0xFE, 0xFF, 0x12, 0x34,
  0x00, 0x01, 0x02, 0x03, 0x10, 0x20, 0x30, 0x40, 0x55, 0xAA, 0x7F, 0x80, 0xFE, 0xFF, 0x12, 0x34,
  0x00, 0x01, 0x02, 0x03, 0x10, 0x20, 0x30, 0x40, 0x55, 0xAA, 0x7F, 0x80, 0xFE, 0xFF, 0x12, 0x34};
#endif

static void hex2(uint8_t v) {
  const char *d = "0123456789ABCDEF";
  Serial.write(d[v >> 4]);
  Serial.write(d[v & 15]);
}

static void dump() {
  const uint16_t tam = EEPROM.length();
  uint16_t soma = 0;
  Serial.print(F("EEPROM-TOOL 1 "));
  Serial.println(tam);
  for (uint16_t a = 0; a < tam; a += 32) {
    hex2(a >> 8); hex2(a & 0xFF);
    Serial.write(':');
    for (uint8_t i = 0; i < 32; i++) {
      uint8_t v = EEPROM.read(a + i);
      soma += v;
      hex2(v);
    }
    Serial.println();
  }
  Serial.print(F("FIM "));
  Serial.println(soma);
}

static void apagar() {
  for (uint16_t a = 0; a < EEPROM.length(); a++) EEPROM.update(a, 0xFF);
  Serial.println(F("APAGADA"));
  dump();
}

void setup() {
  Serial.begin(115200);
  delay(200);
  dump();
#ifdef TESTE_SIM
  apagar();
#endif
}

void loop() {
  static char cmd[16];
  static uint8_t n = 0;
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\r') continue;
    if (c != '\n') {
      if (n < sizeof(cmd) - 1) cmd[n++] = c;
      continue;
    }
    cmd[n] = 0;
    n = 0;
    if (!strcmp(cmd, "APAGAR")) {
      apagar();
    } else if (!strcmp(cmd, "DUMP")) {
      dump();
    }
  }
}
