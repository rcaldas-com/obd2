// Roda o gravador do app web (web/src/js/stk500v2.js) em Node, falando com o
// emulador do bootloader por stdin/stdout. Chamado por teste_gravacao.py
// dentro de um container node (montagens /js, /sim e /fw.hex).
//
// A sessão abaixo imita a SerialSession do app (mesmos métodos que o
// gravador usa), trocando o WebSerial por stdin/stdout.
import { readFileSync } from 'node:fs';
import { Stk500v2, lerIntelHex } from '/js/stk500v2.js';

class SessaoStdio {
  constructor() {
    this.port = null; // sem DTR/RTS aqui: resetar() pula
    this._bytes = new Uint8Array(0);
    this._waiters = [];
    process.stdin.on('data', (b) => {
      const m = new Uint8Array(this._bytes.length + b.length);
      m.set(this._bytes, 0);
      m.set(b, this._bytes.length);
      this._bytes = m;
      const w = this._waiters; this._waiters = []; w.forEach((f) => f());
    });
  }
  async write(d) { await new Promise((r) => process.stdout.write(Buffer.from(d), r)); }
  byteLength() { return this._bytes.length; }
  peekBytes(n) { return this._bytes.slice(0, Math.min(n, this._bytes.length)); }
  takeBytes(n) { const o = this._bytes.slice(0, n); this._bytes = this._bytes.slice(o.length); return o; }
  clearBytes() { this._bytes = new Uint8Array(0); }
  async waitForBytes(min, timeoutMs) {
    const prazo = Date.now() + timeoutMs;
    while (this._bytes.length < min && Date.now() < prazo) {
      await new Promise((r) => { this._waiters.push(r); setTimeout(r, Math.min(50, prazo - Date.now())); });
    }
  }
}

const img = lerIntelHex(readFileSync(process.argv[2], 'utf8'));
const s = new SessaoStdio();
let ultimo = '';
const g = new Stk500v2(s, {
  log: (t) => process.stderr.write(`js: ${t}\n`),
  onProgresso: (fase, feito, total) => {
    if (feito === total && fase !== ultimo) { ultimo = fase; process.stderr.write(`js: ${fase} ${feito}/${total} páginas\n`); }
  },
});
const t0 = Date.now();
const r = await g.gravar(img);
process.stderr.write(`js: ok, ${r.bytes} bytes em ${r.paginas} páginas, ${((Date.now() - t0) / 1000).toFixed(1)} s\n`);
process.stdin.destroy();
