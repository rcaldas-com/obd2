#!/usr/bin/env python3
"""
Backend local da tela de firmware do app efi (repo rcaldas-com/efi,
src/firmware.html). Só stdlib; roda na imagem speeduino-fw (git +
PlatformIO), sobe como serviço efi-fw no docker-compose da stack rcaldas e
fica atrás do nginx do efi em /api/fw/.

Expõe o fw.py: estado (versões, branches, builds, inventário), baixar
release oficial, compilar (job em segundo plano com log), arquivos de
build/release e registrar no inventário. Gravar NÃO passa por aqui — é no
navegador, via WebSerial (efi: src/js/stk500v2.js). Rebase também não: é
operação de revisar conflito, fica na linha de comando (./rebase).

    python3 server.py [--porta 8421]
"""

import argparse
import json
import os
import re
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import fw

ARQUIVOS_BUILD = {'firmware.hex': 'text/plain', 'speeduino.ini': 'text/plain',
                  'BUILD.md': 'text/markdown', 'build.json': 'application/json'}
ARQUIVOS_RELEASE = {'firmware.hex': 'text/plain', 'speeduino.ini': 'text/plain',
                    'FONTE.md': 'text/markdown', 'release.json': 'application/json'}

_jobs = {}
_job_lock = threading.Lock()      # um job por vez (build/fetch mexem no mesmo repo)
_ativo = {'id': None}
_cache_versoes = {'t': 0, 'v': None}
_log_local = threading.local()


def _log(msg=''):
    print(msg, flush=True)
    job = getattr(_log_local, 'job', None)
    if job is not None:
        job['log'].append(str(msg))


fw.log = _log   # o fw.py escreve progresso por aqui


def versoes_cache():
    if time.time() - _cache_versoes['t'] > 600 or _cache_versoes['v'] is None:
        _cache_versoes['v'] = fw.versoes()
        _cache_versoes['t'] = time.time()
    return _cache_versoes['v']


def iniciar_job(tipo, alvo, func):
    if not _job_lock.acquire(blocking=False):
        raise fw.Erro(f'já tem um job rodando ({_ativo["id"]})')
    jid = uuid.uuid4().hex[:10]
    job = {'id': jid, 'tipo': tipo, 'alvo': alvo, 'status': 'rodando', 'log': [],
           'resultado': None, 'erro': None, 'inicio': time.time()}
    _jobs[jid] = job
    _ativo['id'] = jid

    def corre():
        _log_local.job = job
        try:
            job['resultado'] = func()
            job['status'] = 'ok'
        except fw.Erro as e:
            job['erro'], job['status'] = str(e), 'erro'
        except Exception as e:  # noqa: BLE001 — vai pro log do job, não derruba o servidor
            job['erro'], job['status'] = f'{type(e).__name__}: {e}', 'erro'
            job['log'].append(traceback.format_exc())
        finally:
            job['fim'] = time.time()
            _cache_versoes['t'] = 0
            _ativo['id'] = None
            _log_local.job = None
            _job_lock.release()

    threading.Thread(target=corre, daemon=True).start()
    return job


class Handler(BaseHTTPRequestHandler):
    server_version = 'rcaldas-fw/1'

    def log_message(self, fmt, *args):
        pass  # o nginx já loga as requisições

    def _json(self, obj, status=200):
        dados = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(dados)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(dados)

    def _corpo(self):
        n = int(self.headers.get('Content-Length') or 0)
        if n > 64 * 1024:
            raise fw.Erro('requisição grande demais')
        return json.loads(self.rfile.read(n) or b'{}')

    def _arquivo(self, caminho, tipo):
        dados = open(caminho, 'rb').read()
        self.send_response(200)
        self.send_header('Content-Type', f'{tipo}; charset=utf-8')
        self.send_header('Content-Length', str(len(dados)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(dados)

    def do_GET(self):
        try:
            p = self.path.split('?', 1)[0]
            if p == '/api/fw/estado':
                return self._json({
                    'versoes': versoes_cache(), 'branches': fw.branches(), 'builds': fw.builds(),
                    'inventario': fw.ler_inventario(), 'job_ativo': _ativo['id'],
                })
            m = re.fullmatch(r'/api/fw/job/(\w+)', p)
            if m:
                job = _jobs.get(m.group(1))
                return self._json(job) if job else self._json({'erro': 'job não encontrado'}, 404)
            m = re.fullmatch(r'/api/fw/builds/([\w.\-]+)/([\w.]+)', p)
            if m and m.group(2) in ARQUIVOS_BUILD:
                pasta = fw.caminho_build(m.group(1))
                return self._arquivo(os.path.join(pasta, m.group(2)), ARQUIVOS_BUILD[m.group(2)])
            m = re.fullmatch(r'/api/fw/releases/([\w.\-]+)/([\w.]+)', p)
            if m and m.group(2) in ARQUIVOS_RELEASE:
                cam = os.path.join(fw.RELEASES, m.group(1), m.group(2))
                if os.path.isfile(cam):
                    return self._arquivo(cam, ARQUIVOS_RELEASE[m.group(2)])
            self._json({'erro': 'não encontrado'}, 404)
        except fw.Erro as e:
            self._json({'erro': str(e)}, 400)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self._json({'erro': f'{type(e).__name__}: {e}'}, 500)

    def do_POST(self):
        try:
            p = self.path.split('?', 1)[0]
            corpo = self._corpo()
            if p == '/api/fw/build':
                branch = corpo.get('branch', '')
                if branch not in fw.branches_locais('base/') + fw.branches_locais('car/'):
                    raise fw.Erro(f'branch desconhecido: {branch!r}')
                return self._json(iniciar_job('build', branch, lambda: fw.build(branch)), 202)
            if p == '/api/fw/fetch':
                versao = corpo.get('versao', '')
                if not re.fullmatch(r'\d{6}(\.\d+)?', versao):
                    raise fw.Erro(f'versão inválida: {versao!r}')
                return self._json(iniciar_job('fetch', versao, lambda: fw.fetch_release(versao)), 202)
            if p == '/api/fw/inventario':
                campos = {k: str(corpo.get(k) or '').strip()[:200] for k in ('carro', 'placa', 'build', 'obs', 'data')}
                if campos['data'] and not re.fullmatch(r'\d{4}-\d{2}-\d{2}', campos['data']):
                    raise fw.Erro('data no formato AAAA-MM-DD')
                reg = fw.registrar(campos['carro'], campos['placa'], campos['build'] or None,
                                   campos['obs'], campos['data'] or None)
                return self._json(reg, 201)
            self._json({'erro': 'não encontrado'}, 404)
        except fw.Erro as e:
            self._json({'erro': str(e)}, 400)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self._json({'erro': f'{type(e).__name__}: {e}'}, 500)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--porta', type=int, default=8421)
    a = ap.parse_args()
    print(f'firmware backend em :{a.porta} (firmware em {fw.FW})', flush=True)
    ThreadingHTTPServer(('0.0.0.0', a.porta), Handler).serve_forever()


if __name__ == '__main__':
    main()
