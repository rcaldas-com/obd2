// Tela de firmware: versões oficiais, branches, builds, gravação e
// inventário. Tudo que mexe em repo/arquivo vai pelo backend local
// (/api/fw/, firmware/server.py); a GRAVAÇÃO é aqui no navegador, via
// WebSerial + bootloader STK500v2 (stk500v2.js) — a placa fica ligada na
// USB desta máquina, como no TunerStudio.
import { SerialSession } from './serial.js';
import { Stk500v2, lerIntelHex } from './stk500v2.js';

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const hoje = () => new Date().toLocaleDateString('sv'); // AAAA-MM-DD no fuso local

let estado = null;

async function api(caminho, corpo) {
  const r = await fetch(`/api/fw/${caminho}`, corpo === undefined ? {} : {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(corpo),
  });
  const tipo = r.headers.get('Content-Type') || '';
  const dados = tipo.includes('json') ? await r.json() : await r.text();
  if (!r.ok) throw new Error(dados.erro || `HTTP ${r.status}${r.status === 502 ? ' — o container obd2-fw está rodando?' : ''}`);
  return dados;
}

function aviso(texto, ok = false) {
  const el = $('aviso');
  el.hidden = !texto;
  el.textContent = texto || '';
  el.classList.toggle('ok', ok);
}

// ------------------------------------------------------------------ estado
async function carregar() {
  try {
    estado = await api('estado');
    desenhar();
    if (estado.job_ativo) acompanharJob(estado.job_ativo);
  } catch (e) {
    aviso(`Não consegui falar com o backend de firmware: ${e.message}`);
  }
}

function desenhar() {
  desenharVersoes();
  desenharBranches();
  desenharBuilds();
  desenharInventario();
}

function desenharVersoes() {
  const v = estado.versoes;
  if (!v.ultima) {
    $('versoes').innerHTML = '<p class="dica">Sem acesso à lista oficial (speeduino.com/fw/versions) agora.</p>';
    return;
  }
  const ult = v.versoes[0];
  let html = `<p>Última lançada: <b>${esc(v.ultima)}</b> `;
  html += ult.base ? '<span class="tag ok">tem base/</span>' : '<span class="tag alerta">sem base/</span>';
  html += '</p>';
  if (!ult.base) {
    html += `<p class="destaque">Saiu a ${esc(v.ultima)} e os branches ainda estão numa versão anterior. Pela linha de comando:
      <code>cd firmware && ./rebase ${esc(v.ultima)}</code> — leva base/ e car/ pra ela e relata conflitos.</p>`;
  }
  html += '<div class="tabela-rolagem"><table><tr><th>Versão</th><th></th><th>Oficial (.hex/.ini)</th></tr>';
  for (const x of v.versoes.slice(0, 6)) {
    const marcas = [x.tag && 'tag no clone', x.base && 'base/'].filter(Boolean).map((m) => `<span class="tag">${m}</span>`).join('');
    const arquivos = x.baixada
      ? `<a href="/api/fw/releases/${esc(x.versao)}/firmware.hex" download="${esc(x.versao)}.hex">.hex</a> ·
         <a href="/api/fw/releases/${esc(x.versao)}/speeduino.ini" download="${esc(x.versao)}.ini">.ini</a> ·
         <a href="#" data-texto="/api/fw/releases/${esc(x.versao)}/FONTE.md">origem</a>`
      : `<button class="sec" data-fetch="${esc(x.versao)}">Baixar</button>`;
    html += `<tr><td>${esc(x.versao)}</td><td>${marcas}</td><td>${arquivos}</td></tr>`;
  }
  $('versoes').innerHTML = html + '</table></div>';
}

function desenharBranches() {
  $('branches').innerHTML = '<div class="cards">' + estado.branches.map((b) => {
    const patches = b.patches.map((p) => `<li><span class="mono">${esc(p.commit)}</span> ${esc(p.assunto)}</li>`).join('');
    return `<div class="card">
      <div class="titulo">${esc(b.branch)}</div>
      <div class="meta">${b.carro ? `${esc(b.carro)} — ${esc(b.placa)}` : 'base comum (sem carro)'}</div>
      ${b.pin_layout ? `<div>Layout de placa na tune: <b>${esc(b.pin_layout)}</b></div>` : ''}
      ${b.notas ? `<div class="meta">${esc(b.notas)}</div>` : ''}
      <div>sobre <b>${esc(b.base_tag)}</b> · @<span class="mono">${esc(b.commit)}</span> (${esc(b.data)})</div>
      <div>${b.flags.map((f) => `<span class="tag">${esc(f.replace(/^-D/, ''))}</span>`).join('') || '<span class="tag">sem opções</span>'}</div>
      <details><summary>${b.patches.length} commits sobre a oficial</summary><ol>${patches}</ol></details>
      <div class="acoes"><button data-build="${esc(b.branch)}">Compilar</button></div>
    </div>`;
  }).join('') + '</div>';
}

function desenharBuilds() {
  if (!estado.builds.length) {
    $('builds').innerHTML = '<p class="dica">Nenhuma build ainda — compile um branch acima.</p>';
    return;
  }
  let html = '<div class="tabela-rolagem"><table><tr><th>Build</th><th>Carro / placa</th><th>Flash</th><th>Arquivos</th><th></th></tr>';
  for (const b of estado.builds) {
    const base = `/api/fw/builds/${encodeURIComponent(b.id)}`;
    html += `<tr>
      <td><span class="mono">${esc(b.id)}</span><br><span class="dica">${esc(b.base_tag)} + ${b.patches.length} commits</span></td>
      <td>${esc(b.carro || 'base')}<br><span class="dica">${esc(b.placa || '')}</span></td>
      <td class="mono">${esc((b.uso.Flash || '').split(' ')[0])}</td>
      <td><div class="acoes">
        <a href="#" data-texto="${base}/BUILD.md">BUILD.md</a>
        <a href="${base}/firmware.hex" download="${esc(b.id)}.hex">.hex</a>
        <a href="${base}/speeduino.ini" download="${esc(b.id)}.ini">.ini</a>
      </div></td>
      <td><button data-gravar="${esc(b.id)}">Gravar</button></td>
    </tr>`;
  }
  $('builds').innerHTML = html + '</table></div>';
}

function desenharInventario() {
  const hist = estado.inventario;
  const atual = new Map();
  // último registro de cada CARRO (a versão da placa se repete entre carros)
  for (const r of [...hist].sort((a, b) => a.data.localeCompare(b.data))) atual.set(r.carro, r);
  const linha = (r, comObs) => `<tr><td>${esc(r.data)}</td><td>${esc(r.carro)}</td><td>${esc(r.placa)}</td>
    <td class="mono">${esc(r.build)}</td><td>${esc(r.firmware)}</td>${comObs ? `<td>${esc(r.obs)}</td>` : ''}</tr>`;
  $('inv-atual').innerHTML = atual.size
    ? `<div class="tabela-rolagem"><table><tr><th>Desde</th><th>Carro</th><th>Versão da placa</th><th>Build</th><th>Firmware</th></tr>
       ${[...atual.values()].map((r) => linha(r, false)).join('')}</table></div>`
    : '<p class="dica">Nada registrado ainda.</p>';
  $('inv-historico').innerHTML = hist.length
    ? `<div class="tabela-rolagem"><table><tr><th>Data</th><th>Carro</th><th>Versão da placa</th><th>Build</th><th>Firmware</th><th>Obs</th></tr>
       ${hist.map((r) => linha(r, true)).join('')}</table></div>`
    : '<p class="dica">vazio</p>';
  const sel = document.querySelector('#form-inv select[name=build]');
  const atualSel = sel.value;
  sel.innerHTML = '<option value="">— (sem build daqui)</option>' +
    estado.builds.map((b) => `<option value="${esc(b.id)}">${esc(b.id)}</option>`).join('');
  sel.value = atualSel;
  const data = document.querySelector('#form-inv input[name=data]');
  if (!data.value) data.value = hoje();
}

// --------------------------------------------------------------------- jobs
async function acompanharJob(id) {
  $('sec-job').hidden = false;
  document.querySelectorAll('[data-build],[data-fetch]').forEach((b) => { b.disabled = true; });
  for (;;) {
    let job;
    try {
      job = await api(`job/${id}`);
    } catch (e) {
      aviso(e.message);
      break;
    }
    $('job-titulo').textContent = `${job.tipo} ${job.alvo} — ${job.status}`;
    $('job-log').textContent = job.log.join('\n') + (job.erro ? `\n\nERRO: ${job.erro}` : '');
    $('job-log').scrollTop = $('job-log').scrollHeight;
    if (job.status !== 'rodando') {
      aviso(job.status === 'ok' ? `${job.tipo} ${job.alvo}: ok` : `${job.tipo} ${job.alvo} falhou — ver log`, job.status === 'ok');
      break;
    }
    await new Promise((r) => setTimeout(r, 700));
  }
  await carregar();
}

// ------------------------------------------------------------------ gravar
let gravando = false;
// id da build aberta no diálogo — numa variável e não em data-* do diálogo:
// o handler de cliques global reconhece botões por data-build/data-gravar,
// e um data-build no <dialog> fazia todo clique lá dentro virar "Compilar"
// (preventDefault cancelava a marcação das caixas)
let buildDoDialogo = null;

function abrirGravar(id) {
  const b = estado.builds.find((x) => x.id === id);
  if (!b) return;
  const dlg = $('dlg-gravar');
  buildDoDialogo = id;
  $('grv-info').innerHTML = `<dl class="info-build">
    <dt>Build</dt><dd class="mono">${esc(b.id)}</dd>
    <dt>Carro</dt><dd>${esc(b.carro || 'base (sem carro específico)')}</dd>
    <dt>Placa da ECU</dt><dd>${esc(b.placa || '—')}</dd>
    ${b.pin_layout ? `<dt>Layout na tune</dt><dd class="destaque">${esc(b.pin_layout)}</dd>` : ''}
    <dt>Versão</dt><dd>${esc(b.base_tag)} + ${b.patches.length} commits · ${esc(b.flags.join(' ') || 'sem opções')}</dd>
    <dt>sha256</dt><dd class="mono">${esc(b.hex_sha256.slice(0, 16))}…</dd></dl>`;
  dlg.querySelectorAll('#grv-checklist input').forEach((c) => { c.checked = false; c.disabled = false; });
  dlg.querySelector('.grv-progresso').hidden = true;
  $('grv-log').textContent = '';
  const semSerial = !('serial' in navigator);
  $('btn-grv-iniciar').disabled = semSerial;
  $('btn-grv-iniciar').textContent = 'Escolher porta e gravar';
  if (semSerial) {
    logGravar('Este navegador não tem WebSerial (Firefox não tem). Gravar: Chrome/Chromium/Edge em http://localhost:8420, ou ./flash no terminal.');
  }
  dlg.showModal();
}

function logGravar(t) {
  $('grv-log').textContent += t + '\n';
  $('grv-log').scrollTop = $('grv-log').scrollHeight;
}

async function gravar() {
  const dlg = $('dlg-gravar');
  const marcados = [...dlg.querySelectorAll('#grv-checklist input')];
  if (!marcados.every((c) => c.checked)) {
    logGravar('Marque os três itens antes de gravar.');
    return;
  }
  const id = buildDoDialogo;
  const b = estado.builds.find((x) => x.id === id);
  const sessao = new SerialSession();
  gravando = true;
  $('btn-grv-iniciar').disabled = true;
  marcados.forEach((c) => { c.disabled = true; });
  try {
    const texto = await api(`builds/${encodeURIComponent(id)}/firmware.hex`);
    const imagem = lerIntelHex(texto);
    logGravar(`imagem: ${imagem.tamanho} bytes`);
    await sessao.open(115200);
    dlg.querySelector('.grv-progresso').hidden = false;
    const g = new Stk500v2(sessao, {
      log: logGravar,
      onProgresso: (fase, feito, total) => {
        $('grv-barra').style.width = `${(100 * feito) / total}%`;
        $('grv-fase').textContent = `${fase} ${feito}/${total}`;
      },
    });
    const t0 = Date.now();
    const r = await g.gravar(imagem);
    logGravar(`gravado e conferido: ${r.paginas} páginas em ${((Date.now() - t0) / 1000).toFixed(1)} s`);

    // confere que o firmware novo subiu: comando 'S' (versão, protocolo legado)
    logGravar('esperando o firmware subir…');
    await new Promise((res) => setTimeout(res, 3000));
    sessao.clearBytes();
    await sessao.write('S');
    await sessao.waitForBytes(4, 1500);
    await new Promise((res) => setTimeout(res, 200));
    const resp = new TextDecoder().decode(sessao.takeBytes(64)).trim();
    logGravar(resp ? `firmware respondeu: ${resp}` : 'firmware não respondeu ao "S" (a gravação foi conferida; conferir no TunerStudio)');

    $('btn-grv-iniciar').textContent = 'Gravado';
    prepararRegistro(b);
  } catch (e) {
    logGravar(`ERRO: ${e.message}`);
    $('btn-grv-iniciar').disabled = false;
    marcados.forEach((c) => { c.disabled = false; });
  } finally {
    await sessao.close();
    gravando = false;
  }
}

function prepararRegistro(b) {
  const f = $('form-inv');
  f.data.value = hoje();
  f.build.value = b.id;
  if (b.carro) f.carro.value = b.carro;
  f.obs.value = '';
  logGravar('Formulário do inventário preenchido com esta build — falta a versão da placa (lá embaixo).');
}

// ---------------------------------------------------------------- eventos
document.addEventListener('click', async (ev) => {
  const t = ev.target.closest('[data-build],[data-fetch],[data-gravar],[data-texto]');
  if (!t) return;
  ev.preventDefault();
  try {
    if (t.dataset.build) {
      aviso('');
      const job = await api('build', { branch: t.dataset.build });
      acompanharJob(job.id);
    } else if (t.dataset.fetch) {
      const job = await api('fetch', { versao: t.dataset.fetch });
      acompanharJob(job.id);
    } else if (t.dataset.gravar) {
      abrirGravar(t.dataset.gravar);
    } else if (t.dataset.texto) {
      $('dlg-texto-conteudo').textContent = await (await fetch(t.dataset.texto)).text();
      $('dlg-texto').showModal();
    }
  } catch (e) {
    aviso(e.message);
  }
});

$('btn-grv-iniciar').addEventListener('click', gravar);
$('btn-grv-fechar').addEventListener('click', () => { if (!gravando) $('dlg-gravar').close(); });
$('dlg-gravar').addEventListener('cancel', (ev) => { if (gravando) ev.preventDefault(); });
$('btn-atualizar').addEventListener('click', carregar);

$('form-inv').addEventListener('submit', async (ev) => {
  ev.preventDefault();
  const f = ev.target;
  try {
    const reg = await api('inventario', {
      data: f.data.value, carro: f.carro.value, placa: f.placa.value, build: f.build.value, obs: f.obs.value,
    });
    aviso(`registrado: ${reg.carro} / ${reg.placa} → ${reg.build}`, true);
    f.placa.value = '';
    f.obs.value = '';
    await carregar();
  } catch (e) {
    aviso(e.message);
  }
});

if (!('serial' in navigator)) {
  aviso('WebSerial indisponível neste navegador: dá pra compilar e registrar, mas gravar precisa de Chrome/Edge em http://localhost.');
}
carregar();
