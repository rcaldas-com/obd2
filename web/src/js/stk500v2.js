// Gravação de firmware no Arduino Mega 2560 pelo bootloader de fábrica
// (STK500v2, o "-c wiring" do avrdude que o SpeedyLoader usa), direto do
// navegador via WebSerial. Fala com a mesma SerialSession do resto do app.
//
// Conferido contra o código do bootloader (framework-arduino-avr,
// bootloaders/stk500v2/stk500boot.c) e testado contra um emulador dele que
// por sua vez foi validado com o avrdude real — ver firmware/sim/ no repo.
//
// Detalhe que manda na forma de gravar: o bootloader NÃO apaga a página do
// endereço que recebe — apaga uma página `eraseAddress` que começa em 0 e
// anda 256 bytes a cada comando de gravação. Então a imagem vai inteira, em
// ordem, da página 0 até a última, sem pular página vazia (pular dessincroniza
// apagar/escrever e corrompe o que vem depois).

const MESSAGE_START = 0x1b;
const TOKEN = 0x0e;
const CMD_SIGN_ON = 0x01;
const CMD_LOAD_ADDRESS = 0x06;
const CMD_ENTER_PROGMODE_ISP = 0x10;
const CMD_LEAVE_PROGMODE_ISP = 0x11;
const CMD_PROGRAM_FLASH_ISP = 0x13;
const CMD_READ_FLASH_ISP = 0x14;
const CMD_READ_SIGNATURE_ISP = 0x1b;
const STATUS_CMD_OK = 0x00;

export const PAGINA = 256;
export const APP_END = 0x3e000; // 256 KB menos o bootloader de 8 KB
const ASSINATURA_2560 = [0x1e, 0x98, 0x01];

/** Intel HEX -> { dados: Uint8Array (a partir do endereço 0, preenchido
 * com 0xFF), tamanho: último endereço usado + 1 }. Confere checksum. */
export function lerIntelHex(texto) {
  const img = new Uint8Array(APP_END).fill(0xff);
  let base = 0;
  let tamanho = 0;
  let fim = false;
  for (const [n, bruta] of texto.split(/\r?\n/).entries()) {
    const ln = bruta.trim();
    if (!ln) continue;
    if (ln[0] !== ':') throw new Error(`linha ${n + 1} não é Intel HEX`);
    const b = new Uint8Array(ln.slice(1).match(/../g).map((h) => parseInt(h, 16)));
    const soma = b.reduce((a, x) => (a + x) & 0xff, 0);
    if (soma !== 0) throw new Error(`checksum errado na linha ${n + 1}`);
    const qtd = b[0];
    const ender = (b[1] << 8) | b[2];
    const tipo = b[3];
    if (tipo === 0x00) {
      const a = base + ender;
      if (a + qtd > APP_END) throw new Error(`dados em 0x${a.toString(16)} invadem o bootloader`);
      img.set(b.subarray(4, 4 + qtd), a);
      tamanho = Math.max(tamanho, a + qtd);
    } else if (tipo === 0x01) {
      fim = true;
      break;
    } else if (tipo === 0x02) {
      base = ((b[4] << 8) | b[5]) << 4;
    } else if (tipo === 0x04) {
      base = ((b[4] << 8) | b[5]) << 16;
    } // 03/05 (endereço de início) não interessam pra gravar
  }
  if (!fim) throw new Error('arquivo .hex sem registro de fim (truncado?)');
  if (!tamanho) throw new Error('arquivo .hex vazio');
  return { dados: img, tamanho };
}

const espera = (ms) => new Promise((r) => setTimeout(r, ms));

export class Stk500v2 {
  /** session: SerialSession aberta (115200 8N1). onProgresso(fase, feito,
   * total) e log(texto) são opcionais. */
  constructor(session, { onProgresso = () => {}, log = () => {} } = {}) {
    this.s = session;
    this.onProgresso = onProgresso;
    this.log = log;
    this.seq = 1; // o bootloader só aceita a 1a mensagem com seq 1
  }

  /** Reset pelo DTR/RTS, como o "-c wiring" do avrdude: o 16U2 da placa
   * puxa o RESET do 2560 na borda de descida do DTR (capacitor de 100 nF),
   * e o bootloader fica escutando por um instante antes de pular pro
   * firmware. */
  async resetar() {
    const porta = this.s.port;
    if (!porta || !porta.setSignals) return; // teste em Node / porta sem sinais
    await porta.setSignals({ dataTerminalReady: false, requestToSend: false });
    await espera(250);
    await porta.setSignals({ dataTerminalReady: true, requestToSend: true });
    await espera(50);
    this.s.clearBytes();
  }

  async _comando(corpo, timeoutMs = 1000) {
    const msg = new Uint8Array(corpo.length + 6);
    msg.set([MESSAGE_START, this.seq, corpo.length >> 8, corpo.length & 0xff, TOKEN]);
    msg.set(corpo, 5);
    msg[msg.length - 1] = msg.subarray(0, msg.length - 1).reduce((a, x) => a ^ x, 0);
    await this.s.write(msg);

    const prazo = Date.now() + timeoutMs;
    const resta = () => Math.max(1, prazo - Date.now());
    // descarta lixo antes do início da mensagem (ex.: sobra do firmware
    // antigo mandando dado logo antes do reset)
    for (;;) {
      await this.s.waitForBytes(1, resta());
      if (!this.s.byteLength()) throw new Error('sem resposta do bootloader');
      if (this.s.peekBytes(1)[0] === MESSAGE_START) break;
      this.s.takeBytes(1);
    }
    await this.s.waitForBytes(5, resta());
    const cab = this.s.peekBytes(5);
    if (cab.length < 5) throw new Error('resposta incompleta do bootloader');
    const tam = (cab[2] << 8) | cab[3];
    await this.s.waitForBytes(5 + tam + 1, resta());
    if (this.s.byteLength() < 5 + tam + 1) throw new Error('resposta incompleta do bootloader');
    const resp = this.s.takeBytes(5 + tam + 1);
    const ck = resp.subarray(0, resp.length - 1).reduce((a, x) => a ^ x, 0);
    if (resp[4] !== TOKEN || ck !== resp[resp.length - 1]) throw new Error('resposta corrompida (checksum)');
    if (resp[1] !== this.seq) throw new Error(`resposta fora de sequência (${resp[1]} != ${this.seq})`);
    const r = resp.subarray(5, 5 + tam);
    if (r[0] !== corpo[0]) throw new Error(`resposta a outro comando (0x${r[0].toString(16)})`);
    if (r[1] !== STATUS_CMD_OK) throw new Error(`bootloader recusou o comando 0x${corpo[0].toString(16)}`);
    this.seq = (this.seq + 1) & 0xff;
    return r;
  }

  /** Reseta e sincroniza. Tenta algumas vezes: o firmware antigo pode
   * estar mandando dado na serial bem na hora. */
  async conectar(tentativas = 8) {
    let ultimoErro;
    for (let i = 0; i < tentativas; i++) {
      if (i % 4 === 0) await this.resetar();
      this.seq = 1;
      try {
        const r = await this._comando([CMD_SIGN_ON], 300);
        const nome = new TextDecoder().decode(r.subarray(3, 3 + r[2]));
        this.log(`bootloader respondeu: ${nome}`);
        return nome;
      } catch (e) {
        ultimoErro = e;
        this.s.clearBytes();
        await espera(100);
      }
    }
    throw new Error(`não achei o bootloader (${ultimoErro.message}). A placa é um Mega 2560 com bootloader? O TunerStudio está fechado?`);
  }

  async assinatura() {
    const sig = [];
    for (let i = 0; i < 3; i++) {
      const r = await this._comando([CMD_READ_SIGNATURE_ISP, 0x04, 0x30, 0x00, i, 0x00]);
      sig.push(r[2]);
    }
    return sig;
  }

  async _endereco(byteAddr) {
    const w = byteAddr >>> 1; // endereço em palavras de 16 bits
    // bit 31 ligado = "endereço estendido", como o avrdude manda pra chips
    // com mais de 64 K palavras; o bootloader descarta no << 1
    await this._comando([CMD_LOAD_ADDRESS, 0x80 | ((w >>> 24) & 0x7f), (w >>> 16) & 0xff, (w >>> 8) & 0xff, w & 0xff]);
  }

  /** Grava e confere. imagem = retorno de lerIntelHex(). */
  async gravar(imagem, { verificar = true } = {}) {
    await this.conectar();
    const sig = await this.assinatura();
    if (sig.some((b, i) => b !== ASSINATURA_2560[i])) {
      throw new Error(`assinatura ${sig.map((b) => b.toString(16)).join(' ')} não é de ATmega2560`);
    }
    await this._comando([CMD_ENTER_PROGMODE_ISP, 200, 100, 25, 32, 0, 0x53, 3, 0xac, 0x53, 0, 0]);

    const paginas = Math.ceil(imagem.tamanho / PAGINA);
    await this._endereco(0);
    for (let p = 0; p < paginas; p++) {
      const dados = imagem.dados.subarray(p * PAGINA, (p + 1) * PAGINA);
      // cabeçalho igual ao do avrdude pro m2560 (o bootloader só usa o tamanho)
      const corpo = new Uint8Array(10 + PAGINA);
      corpo.set([CMD_PROGRAM_FLASH_ISP, PAGINA >> 8, PAGINA & 0xff, 0xc1, 0x0a, 0x40, 0x4c, 0x20, 0x00, 0x00]);
      corpo.set(dados, 10);
      await this._comando(corpo, 2000);
      this.onProgresso('gravando', p + 1, paginas);
    }

    if (verificar) {
      await this._endereco(0);
      for (let p = 0; p < paginas; p++) {
        const r = await this._comando([CMD_READ_FLASH_ISP, PAGINA >> 8, PAGINA & 0xff, 0x20], 2000);
        const lido = r.subarray(2, 2 + PAGINA);
        const esperado = imagem.dados.subarray(p * PAGINA, (p + 1) * PAGINA);
        for (let i = 0; i < PAGINA; i++) {
          if (lido[i] !== esperado[i]) {
            throw new Error(`verificação falhou em 0x${(p * PAGINA + i).toString(16)}: gravado ${lido[i]}, esperado ${esperado[i]}. Gravar de novo — o bootloader continua lá.`);
          }
        }
        this.onProgresso('conferindo', p + 1, paginas);
      }
    }
    // sai do bootloader e pula pro firmware novo
    await this._comando([CMD_LEAVE_PROGMODE_ISP, 0x01, 0x01]);
    return { paginas, bytes: imagem.tamanho };
  }
}
