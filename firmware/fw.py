#!/usr/bin/env python3
"""
Gerência do firmware Speeduino das injeções: versões oficiais, branches com
patches, build, gravação e inventário de qual firmware está em qual carro.

    fw.py versoes                      versões oficiais (speeduino.com) e locais
    fw.py fetch_release <versão>       baixa .hex e .ini oficiais pra releases/<versão>/
    fw.py branches                     base/* e car/* com carro, placa e patches
    fw.py build <branch>               compila -> builds/<data>_<branch>_<commit>/
    fw.py flash [build|arquivo.hex]    lista portas, confirma e grava (avrdude)
    fw.py eeprom ler|apagar            backup da EEPROM em eeprom/ | backup + tudo 0xFF
                                      (via eeprom_tool/; depois gravar a Speeduino de novo)
    fw.py rebase <nova_tag>            leva base/* e car/* pra uma tag nova
    fw.py inventario [registrar ...]   mostra / registra no INVENTARIO.md
    fw.py push                         manda base/*, car/*, archive/* e tags build/*, pub/* pro origin
    fw.py publicar <car/...> --variar A,B   compila todas as combinações das opções
                                      liberadas -> publicados/<id>/ (gravador online)
    fw.py publicados                   lista as publicações locais
    fw.py enviar <id>                  manda uma publicação pro car app (EFI_PUBLISH_URL/TOKEN)
    fw.py tune compilar <msq>          .msq do TunerStudio -> páginas da ECU (tune.py), pelo
                                      speeduino.ini da publicação (--release, padrão a última)
    fw.py tune enviar <carro> <msq>    compila e manda como base aprovada do carro (id do car app)

O clone do firmware fica em speeduino/ (repo próprio, remote "upstream" =
github.com/speeduino/speeduino). Só o `pio run` roda em container (imagem
docker/Dockerfile) — o resto é git e arquivos, direto no host. O backend do
app web (server.py) importa este módulo e roda dentro da mesma imagem.

As funções públicas devolvem dados (dict/list) e escrevem progresso via
`log` — a CLI imprime, o backend guarda no log do job.
"""

import argparse
import datetime as dt
import glob
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import urllib.error
import urllib.request

FW = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(FW, 'speeduino')
WORK = os.path.join(FW, '.work')
BUILDS = os.path.join(FW, 'builds')
PUBLICADOS = os.path.join(FW, 'publicados')
OPCOES = os.path.join(FW, 'opcoes.json')
MAX_VARIAR = 5  # 2^5 = 32 compilações de ~1 min — mais que isso não é opção, é outro perfil
URL_PUBLICAR = 'https://car.rcaldas.com/api/efi/releases'
RELEASES = os.path.join(FW, 'releases')
PIO_CORE = os.path.join(FW, '.pio-core')
INVENTARIO = os.path.join(FW, 'INVENTARIO.md')
IMAGEM = 'speeduino-fw:local'
# -c wiring = stk500v2 + pulso de DTR pra resetar a placa (SpeedyLoader). Os
# testes com o emulador (pty, sem DTR) trocam por 'stk500v2'.
PROGRAMADOR = 'wiring'
DENTRO_DO_DOCKER = os.environ.get('FW_IN_DOCKER') == '1'

# De onde o SpeedyLoader (github.com/speeduino/SpeedyLoader, renderer.js)
# baixa: lista de versões, .hex do Mega 2560 e .ini — mesmo servidor.
URL_VERSOES = 'https://speeduino.com/fw/versions'
URL_HEX = 'https://speeduino.com/fw/bin/{v}.hex'
URL_INI = 'https://speeduino.com/fw/{v}.ini'


def log(msg=''):
    print(msg, flush=True)


class Erro(Exception):
    pass


# ----------------------------------------------------------------- git/shell
def sh(cmd, cwd=None, ok=(0,), captura=True, env=None):
    r = subprocess.run(cmd, cwd=cwd, env=env, text=True,
                       stdout=subprocess.PIPE if captura else None,
                       stderr=subprocess.STDOUT if captura else None)
    if r.returncode not in ok:
        raise Erro(f'falhou ({r.returncode}): {" ".join(shlex.quote(c) for c in cmd)}\n{r.stdout or ""}')
    return (r.stdout or '').strip(), r.returncode


def git(*args, cwd=REPO, ok=(0,)):
    return sh(['git', *args], cwd=cwd, ok=ok)[0]


def git_rc(*args, cwd=REPO):
    return sh(['git', *args], cwd=cwd, ok=(0, 1, 128))


def baixar(url, destino=None):
    req = urllib.request.Request(url, headers={'User-Agent': 'rcaldas-fw/1'})
    with urllib.request.urlopen(req, timeout=60) as r:
        dados = r.read()
    if destino:
        with open(destino, 'wb') as f:
            f.write(dados)
    return dados


def sha256(caminho):
    return hashlib.sha256(open(caminho, 'rb').read()).hexdigest()


def ler_conf(texto):
    """KEY=valor / KEY="valor" (subconjunto de shell, sem expansão)."""
    conf = {}
    for ln in texto.splitlines():
        ln = ln.strip()
        if not ln or ln.startswith('#') or '=' not in ln:
            continue
        k, v = ln.split('=', 1)
        v = v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in '"\'':
            v = v[1:-1]
        conf[k.strip()] = v
    return conf


def conf_do_commit(ref):
    """base.conf + car.conf (se houver) como estão no commit `ref`."""
    conf = {}
    for nome in ('base.conf', 'car.conf'):
        txt, rc = git_rc('show', f'{ref}:rcaldas/{nome}')
        if rc == 0:
            conf.update(ler_conf(txt))
    return conf


# ------------------------------------------------------------------ versões
def assinatura_ini(texto):
    m = re.search(r'^\s*signature\s*=\s*"([^"]+)"', texto, re.M)
    return m.group(1) if m else None


def versoes():
    """Versões oficiais (lista do site, mesma do SpeedyLoader), tags locais,
    releases baixadas e se há base/ pra cada uma."""
    try:
        oficiais = [v.strip() for v in baixar(URL_VERSOES).decode().splitlines() if v.strip()]
    except Exception as e:  # sem rede: segue com o que tem local
        log(f'!! não consegui ler {URL_VERSOES}: {e}')
        oficiais = []
    tags = set(git('tag').split())
    bases = {b.split('/', 1)[1] for b in branches_locais('base/')}
    baixadas = {os.path.basename(p) for p in glob.glob(os.path.join(RELEASES, '*'))}
    lista = []
    for v in oficiais:
        lista.append({'versao': v, 'oficial': True, 'tag': v in tags,
                      'baixada': v in baixadas, 'base': v in bases})
    return {'ultima': oficiais[0] if oficiais else None, 'versoes': lista}


def fetch_release(versao):
    """Baixa o .hex (Mega 2560) e o .ini oficiais de `versao` pra
    releases/<versao>/, pra referência e pra voltar atrás se precisar."""
    destino = os.path.join(RELEASES, versao)
    os.makedirs(destino, exist_ok=True)
    hexp, inip = os.path.join(destino, 'firmware.hex'), os.path.join(destino, 'speeduino.ini')
    log(f'baixando {URL_HEX.format(v=versao)}')
    baixar(URL_HEX.format(v=versao), hexp)
    log(f'baixando {URL_INI.format(v=versao)}')
    baixar(URL_INI.format(v=versao), inip)
    if not open(hexp, 'rb').read(1) == b':':
        raise Erro(f'{hexp} não parece Intel HEX (versão {versao} existe no site?)')
    sig = assinatura_ini(open(inip, encoding='utf-8', errors='replace').read())
    # confere contra o reference/speeduino.ini da tag, se ela existir aqui
    confere = 'tag não existe no clone local'
    txt, rc = git_rc('show', f'{versao}:reference/speeduino.ini')
    if rc == 0:
        igual = txt.strip() == open(inip, encoding='utf-8', errors='replace').read().strip()
        confere = 'idêntico ao reference/speeduino.ini da tag' if igual else \
            '!! DIFERENTE do reference/speeduino.ini da tag'
    info = {
        'versao': versao, 'baixado_em': dt.datetime.now().isoformat(timespec='seconds'),
        'hex': {'url': URL_HEX.format(v=versao), 'sha256': sha256(hexp)},
        'ini': {'url': URL_INI.format(v=versao), 'sha256': sha256(inip), 'assinatura': sig,
                'confere': confere},
    }
    json.dump(info, open(os.path.join(destino, 'release.json'), 'w'), indent=2, ensure_ascii=False)
    with open(os.path.join(destino, 'FONTE.md'), 'w') as f:
        f.write(f'# Release oficial {versao}\n\nBaixado em {info["baixado_em"]} das mesmas URLs que o '
                f'SpeedyLoader usa (Arduino Mega 2560):\n\n'
                f'- `firmware.hex` ← {info["hex"]["url"]}  \n  sha256 `{info["hex"]["sha256"]}`\n'
                f'- `speeduino.ini` ← {info["ini"]["url"]}  \n  sha256 `{info["ini"]["sha256"]}`, '
                f'assinatura `{sig}`, {confere}\n')
    log(f'ok: {destino} (assinatura do .ini: {sig}; {confere})')
    return info


# ----------------------------------------------------------------- branches
def branches_locais(prefixo):
    out = git('for-each-ref', '--format=%(refname:short)', f'refs/heads/{prefixo}')
    return [b for b in out.split() if b]


def branches():
    """base/* e car/* com metadados e patches desde a tag oficial."""
    res = []
    for b in branches_locais('base/') + branches_locais('car/'):
        conf = conf_do_commit(b)
        tag = conf.get('BASE_TAG')
        patches = []
        if tag:
            out = git('log', '--reverse', '--format=%h%x09%s', f'{tag}..{b}')
            patches = [dict(zip(('commit', 'assunto'), ln.split('\t', 1))) for ln in out.splitlines()]
        res.append({'branch': b, 'commit': git('rev-parse', '--short', b),
                    'data': git('log', '-1', '--format=%cs', b), 'base_tag': tag,
                    'carro': conf.get('CARRO'), 'placa': conf.get('PLACA'),
                    'pin_layout': conf.get('PIN_LAYOUT'), 'notas': conf.get('NOTAS'),
                    'flags': (conf.get('BUILD_FLAGS', '') + ' ' + conf.get('EXTRA_FLAGS', '')).split(),
                    'patches': patches})
    return res


# -------------------------------------------------------------------- build
def assinaturas_fonte(raiz):
    """Assinaturas gravadas no firmware: codeVersion (protocolo novo) e a
    resposta ao 'Q' do protocolo legado. O TunerStudio compara com o .ini."""
    achadas = {}
    c = open(os.path.join(raiz, 'speeduino', 'comms.cpp'), encoding='utf-8', errors='replace').read()
    for ln in c.splitlines():
        if 'codeVersion[]' in ln and not ln.lstrip().startswith('//'):
            achadas['comms.cpp codeVersion'] = ''.join(re.findall(r"'(.)'", ln))
    cl = open(os.path.join(raiz, 'speeduino', 'comms_legacy.cpp'), encoding='utf-8', errors='replace').read()
    m = re.search(r"case 'Q':[^\n]*\n\s*\w+\.print\(F\(\"([^\"]+)\"\)\)", cl)
    if m:
        achadas["comms_legacy.cpp 'Q'"] = m.group(1)
    return achadas


def _pio(raiz, env_pio, flags):
    """Roda o pio run: direto se já estamos no container, senão via docker
    com o firmware montado no MESMO caminho (os worktrees do git guardam
    caminho absoluto)."""
    os.makedirs(PIO_CORE, exist_ok=True)
    pio_env = {'PLATFORMIO_BUILD_FLAGS': flags,
               'PLATFORMIO_LIBDEPS_DIR': os.path.join(PIO_CORE, 'libdeps')}
    if DENTRO_DO_DOCKER:
        cmd = ['pio', 'run', '-e', env_pio]
        env = dict(os.environ, PLATFORMIO_CORE_DIR=PIO_CORE, **pio_env)
    else:
        cmd = ['docker', 'run', '--rm', '--user', f'{os.getuid()}:{os.getgid()}', '-e', 'HOME=/tmp',
               '-e', f'PLATFORMIO_CORE_DIR={PIO_CORE}', '-v', f'{FW}:{FW}', '-w', raiz]
        for k, v in pio_env.items():
            cmd += ['-e', f'{k}={v}']
        cmd += [IMAGEM, 'pio', 'run', '-e', env_pio]
        env = None
    proc = subprocess.Popen(cmd, cwd=raiz, env=env, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    saida = []
    for ln in proc.stdout:
        saida.append(ln.rstrip())
        if re.search(r'RAM:|Flash:|SUCCESS|FAILED|[Ee]rror|warning: #warning', ln):
            log('   ' + ln.rstrip())
    if proc.wait() != 0:
        raise Erro('pio run falhou:\n' + '\n'.join(saida[-40:]))
    return '\n'.join(saida)


def build(branch):
    """Compila `branch` num worktree limpo (só o que está commitado) e gera
    builds/<data>_<branch>_<commit>/ com firmware.hex, speeduino.ini,
    BUILD.md e build.json. Marca o commit com a tag build/<id> pra ele
    continuar alcançável depois de rebases."""
    commit = git('rev-parse', '--verify', f'{branch}^{{commit}}')
    curto = commit[:8]
    conf = conf_do_commit(commit)
    if not conf.get('BASE_TAG'):
        raise Erro(f'{branch} não tem rcaldas/base.conf — é um base/* ou car/*?')
    env_pio = conf.get('PIO_ENV', 'megaatmega2560')
    flags = ' '.join((conf.get('BUILD_FLAGS', '') + ' ' + conf.get('EXTRA_FLAGS', '')).split())
    sujo = git('status', '--porcelain', '--untracked-files=no')
    if sujo and git('rev-parse', '--abbrev-ref', 'HEAD') == branch:
        log('!! há mudanças não commitadas no clone — a build usa só o que está commitado')

    data = dt.date.today().isoformat()
    bid = f'{data}_{branch.replace("/", "-")}_{curto}'
    raiz = os.path.join(WORK, bid)
    if os.path.exists(raiz):
        git('worktree', 'remove', '--force', raiz, ok=(0, 128))
        shutil.rmtree(raiz, ignore_errors=True)
    os.makedirs(WORK, exist_ok=True)
    git('worktree', 'add', '--detach', raiz, commit)
    log(f'build {bid}: {branch} @ {curto}, env {env_pio}, flags [{flags or "nenhuma"}]')

    # assinatura do firmware tem que bater com a do .ini, senão o TS recusa
    ini_txt = open(os.path.join(raiz, 'reference', 'speeduino.ini'), encoding='utf-8', errors='replace').read()
    sig_ini = assinatura_ini(ini_txt)
    sigs = assinaturas_fonte(raiz)
    if not sigs or any(s != sig_ini for s in sigs.values()):
        raise Erro(f'assinatura do firmware não bate com o .ini ({sig_ini}): {sigs}')

    saida_pio = _pio(raiz, env_pio, flags)
    hexsrc = os.path.join(raiz, '.pio', 'build', env_pio, 'firmware.hex')
    destino = os.path.join(BUILDS, bid)
    if os.path.exists(destino):
        log(f'!! {destino} já existia (mesmo commit hoje) — sobrescrevendo')
        shutil.rmtree(destino)
    os.makedirs(destino)
    shutil.copy2(hexsrc, os.path.join(destino, 'firmware.hex'))
    shutil.copy2(os.path.join(raiz, 'reference', 'speeduino.ini'), os.path.join(destino, 'speeduino.ini'))

    uso = dict(re.findall(r'(RAM|Flash):\s+\[.*?\]\s+(.*)', saida_pio))
    tag = conf['BASE_TAG']
    patches = git('log', '--reverse', '--format=%h %s', f'{tag}..{commit}').splitlines()
    try:
        plataforma = json.load(open(os.path.join(PIO_CORE, 'platforms', 'atmelavr', 'platform.json')))['version']
        gcc = json.load(open(os.path.join(PIO_CORE, 'packages', 'toolchain-atmelavr', 'package.json')))['version']
    except (OSError, KeyError, ValueError):
        plataforma = gcc = '?'
    info = {
        'id': bid, 'data': data, 'branch': branch, 'commit': commit, 'base_tag': tag,
        'describe': git('describe', '--tags', '--match', '[0-9]*', '--always', commit),
        'carro': conf.get('CARRO'), 'placa': conf.get('PLACA'), 'pin_layout': conf.get('PIN_LAYOUT'),
        'notas': conf.get('NOTAS'), 'pio_env': env_pio, 'flags': flags.split(),
        'patches': patches, 'assinatura': sig_ini, 'uso': uso,
        'hex_sha256': sha256(os.path.join(destino, 'firmware.hex')),
        'ini_sha256': sha256(os.path.join(destino, 'speeduino.ini')),
        'toolchain': f'PlatformIO atmelavr {plataforma}, toolchain-atmelavr {gcc}',
    }
    json.dump(info, open(os.path.join(destino, 'build.json'), 'w'), indent=2, ensure_ascii=False)
    with open(os.path.join(destino, 'BUILD.md'), 'w') as f:
        f.write(render_build_md(info))
    git('tag', '-f', f'build/{bid}', commit)
    git('worktree', 'remove', '--force', raiz)
    log(f'ok: {destino}')
    return info


def render_build_md(i):
    linhas = [
        f'# Build {i["id"]}', '',
        f'- **Versão base:** {i["base_tag"]} (oficial) — `{i["describe"]}`',
        f'- **Branch / commit:** `{i["branch"]}` @ `{i["commit"][:12]}` (tag `build/{i["id"]}`)',
        f'- **Carro:** {i["carro"] or "— (base, sem carro)"}',
        f'- **Placa da ECU:** {i["placa"] or "—"}',
    ]
    if i.get('pin_layout'):
        linhas.append(f'- **Layout de placa no TunerStudio:** `{i["pin_layout"]}` (a tune TEM que usar esse)')
    if i.get('notas'):
        linhas.append(f'- **Notas:** {i["notas"]}')
    linhas += [
        f'- **Opções de compilação:** {" ".join(f"`{x}`" for x in i["flags"]) or "nenhuma"}',
        f'- **Assinatura:** `{i["assinatura"]}` — igual à do .ini oficial (TunerStudio aceita o .ini da {i["base_tag"]})',
        f'- **Uso:** Flash {i["uso"].get("Flash", "?")}; RAM {i["uso"].get("RAM", "?")}',
        f'- **Toolchain:** {i["toolchain"]} (env `{i["pio_env"]}`)', '',
        f'## Patches sobre a {i["base_tag"]}', '',
    ]
    linhas += [f'- {p}' for p in i['patches']] or ['- nenhum']
    linhas += ['', '## Arquivos', '',
               f'- `firmware.hex` — sha256 `{i["hex_sha256"]}`',
               f'- `speeduino.ini` — sha256 `{i["ini_sha256"]}` (reference/speeduino.ini do mesmo commit)', '']
    return '\n'.join(linhas)


# ------------------------------------------------------------- publicação
# Gravador online (efi + car app): o dono do carro escolhe, entre as opções
# que o admin liberou, quais vão ligadas; o .hex já vem pronto. Compilar fica
# só aqui no dev: publicar compila TODAS as combinações das opções que vão
# variar, e o car app guarda cada uma. Ver README, "Gravador online".
def catalogo_opcoes():
    try:
        return {o['flag']: o for o in json.load(open(OPCOES, encoding='utf-8'))['opcoes']}
    except (OSError, ValueError, KeyError) as e:
        raise Erro(f'opcoes.json ilegível: {e}')


def combinacoes(variar, fixas, catalogo):
    """Conjuntos de flags ligadas (entre as que variam) a compilar, na ordem
    de bits. Pula combinação que deixa uma opção ligada sem o que ela requer
    (contando as fixas)."""
    out = []
    for n in range(1 << len(variar)):
        ligadas = [f for i, f in enumerate(variar) if n >> i & 1]
        todas = set(fixas) | set(ligadas)
        if all(set(catalogo[f].get('requer', [])) <= todas for f in todas if f in catalogo):
            out.append(ligadas)
    return out


def _flag(x):
    return x[2:] if x.startswith('-D') else x


def publicar(branch, variar, notas=''):
    """Compila `branch` com cada combinação das opções em `variar` (as demais
    flags do base.conf/car.conf ficam fixas) e gera publicados/<id>/ com
    release.json, um .hex por combinação e o speeduino.ini. Marca o commit
    com pub/<id>. Não envia nada: isso é `enviar`."""
    catalogo = catalogo_opcoes()
    variar = [_flag(v) for v in variar if v]
    if not variar:
        raise Erro('nada pra variar: --variar FLAG[,FLAG...] (sem opção liberada, use build)')
    if len(set(variar)) != len(variar):
        raise Erro('flag repetida em --variar')
    if len(variar) > MAX_VARIAR:
        raise Erro(f'no máximo {MAX_VARIAR} opções por publicação (2^{MAX_VARIAR} compilações)')
    fora = [v for v in variar if v not in catalogo]
    if fora:
        raise Erro(f'fora do opcoes.json: {", ".join(fora)}')
    commit = git('rev-parse', '--verify', f'{branch}^{{commit}}')
    conf = conf_do_commit(commit)
    if not branch.startswith('car/') or not conf.get('BASE_TAG'):
        raise Erro(f'{branch}: publicação é de car/* (perfil de carro com base.conf e car.conf)')
    env_pio = conf.get('PIO_ENV', 'megaatmega2560')
    conf_flags = [_flag(x) for x in (conf.get('BUILD_FLAGS', '') + ' ' + conf.get('EXTRA_FLAGS', '')).split()]
    fixas = [f for f in conf_flags if f not in variar]
    layout = conf.get('PIN_LAYOUT') or ''
    for v in variar:
        placas = catalogo[v].get('placas') or []
        if placas and layout not in placas:
            raise Erro(f'{v} é só pra placa {"/".join(placas)}; {branch} usa {layout or "?"}')
    combos = combinacoes(variar, fixas, catalogo)

    perfil = branch[len('car/'):]
    curto = commit[:8]
    data = dt.date.today().isoformat()
    pid = f'{data}_{perfil}_{curto}'
    destino = os.path.join(PUBLICADOS, pid)
    if os.path.exists(destino):
        raise Erro(f'{destino} já existe (mesmo commit hoje) — apague se quiser refazer')
    raiz = os.path.join(WORK, f'pub-{pid}')
    if os.path.exists(raiz):
        git('worktree', 'remove', '--force', raiz, ok=(0, 128))
        shutil.rmtree(raiz, ignore_errors=True)
    os.makedirs(WORK, exist_ok=True)
    git('worktree', 'add', '--detach', raiz, commit)
    log(f'publicação {pid}: {branch} @ {curto}; fixas [{" ".join(fixas) or "-"}]; '
        f'variando [{" ".join(variar)}] = {len(combos)} compilações')
    try:
        ini_txt = open(os.path.join(raiz, 'reference', 'speeduino.ini'), encoding='utf-8', errors='replace').read()
        sig_ini = assinatura_ini(ini_txt)
        sigs = assinaturas_fonte(raiz)
        if not sigs or any(x != sig_ini for x in sigs.values()):
            raise Erro(f'assinatura do firmware não bate com o .ini ({sig_ini}): {sigs}')
        tmp = destino + '.parcial'
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        variantes = []
        for n, ligadas in enumerate(combos, 1):
            flags = fixas + ligadas
            log(f'[{n}/{len(combos)}] {" ".join(ligadas) or "(nenhuma opção ligada)"}')
            saida = _pio(raiz, env_pio, ' '.join(f'-D{f}' for f in flags))
            arq = f'v{n:02d}.hex'
            shutil.copy2(os.path.join(raiz, '.pio', 'build', env_pio, 'firmware.hex'), os.path.join(tmp, arq))
            variantes.append({'ligadas': sorted(ligadas), 'flags': flags, 'arquivo': arq,
                              'sha256': sha256(os.path.join(tmp, arq)),
                              'uso': dict(re.findall(r'(RAM|Flash):\s+\[.*?\]\s+(.*)', saida))})
        shutil.copy2(os.path.join(raiz, 'reference', 'speeduino.ini'), os.path.join(tmp, 'speeduino.ini'))
        tag = conf['BASE_TAG']
        info = {
            'id': pid, 'data': data, 'perfil': perfil, 'branch': branch, 'commit': commit, 'base_tag': tag,
            'describe': git('describe', '--tags', '--match', '[0-9]*', '--always', commit),
            'carro': conf.get('CARRO'), 'placa': conf.get('PLACA'), 'pin_layout': layout,
            'notas_perfil': conf.get('NOTAS'), 'notas': notas, 'pio_env': env_pio,
            'assinatura': sig_ini, 'fixas': fixas,
            'opcoes': [dict(catalogo[v], padrao=v in conf_flags) for v in variar],
            'fixas_info': [catalogo[f] for f in fixas if f in catalogo],
            'patches': git('log', '--reverse', '--format=%h %s', f'{tag}..{commit}').splitlines(),
            'variantes': variantes,
            'ini_sha256': sha256(os.path.join(tmp, 'speeduino.ini')),
        }
        json.dump(info, open(os.path.join(tmp, 'release.json'), 'w'), indent=2, ensure_ascii=False)
        os.rename(tmp, destino)
    finally:
        git('worktree', 'remove', '--force', raiz, ok=(0, 128))
    git('tag', '-f', f'pub/{pid}', commit)
    log(f'ok: {destino} ({len(variantes)} variantes). Enviar pro car app: fw.py enviar {pid}')
    return info


def publicados():
    out = []
    for d in sorted(glob.glob(os.path.join(PUBLICADOS, '*', 'release.json')), reverse=True):
        try:
            out.append(json.load(open(d, encoding='utf-8')))
        except (OSError, ValueError):
            pass
    return out


def pacote_envio(pid):
    """Corpo do POST pro car app: release.json + cada .hex (gzip, base64)."""
    import base64
    import gzip
    pasta = os.path.join(PUBLICADOS, pid)
    try:
        info = json.load(open(os.path.join(pasta, 'release.json'), encoding='utf-8'))
    except OSError:
        raise Erro(f'publicação {pid} não existe em {PUBLICADOS}')
    hexes = {}
    for v in info['variantes']:
        dados = open(os.path.join(pasta, v['arquivo']), 'rb').read()
        if hashlib.sha256(dados).hexdigest() != v['sha256']:
            raise Erro(f'{v["arquivo"]} não confere com o sha256 do release.json')
        hexes[v['arquivo']] = base64.b64encode(gzip.compress(dados, mtime=0)).decode()
    return {'release': info, 'hex': hexes}


def enviar(pid, url=None):
    """Manda a publicação pro car app (rota admin, token EFI_PUBLISH_TOKEN).
    Repetir é seguro: o car app recusa id que já tem."""
    token = os.environ.get('EFI_PUBLISH_TOKEN')
    if not token:
        raise Erro('defina EFI_PUBLISH_TOKEN (o mesmo do car app)')
    url = url or os.environ.get('EFI_PUBLISH_URL') or URL_PUBLICAR
    corpo = json.dumps(pacote_envio(pid)).encode()
    # User-Agent próprio: a Cloudflare barra o padrão "Python-urllib/x.y"
    # (erro 1010, 403 antes de chegar no car app).
    req = urllib.request.Request(url, data=corpo, method='POST', headers={
        'Content-Type': 'application/json', 'Authorization': f'Bearer {token}',
        'User-Agent': 'fw.py-enviar/1'})
    log(f'enviando {pid} pra {url} ({len(corpo) // 1024} kB)…')
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            resp = json.loads(r.read() or b'{}')
    except urllib.error.HTTPError as e:
        raise Erro(f'car app recusou ({e.code}): {e.read().decode(errors="replace")[:300]}')
    log(f'ok: {resp}')
    return resp


# ------------------------------------------------------------------ tune
TUNES = os.path.join(FW, 'tunes')


def _ini_da_publicacao(release):
    pubs = publicados()
    if not pubs:
        raise Erro('nenhuma publicação local (fw.py publicar)')
    if release is None:
        release = pubs[0]['id']
    ini = os.path.join(PUBLICADOS, release, 'speeduino.ini')
    if not re.fullmatch(r'[\w.\-]+', release) or not os.path.exists(ini):
        raise Erro(f'publicação {release} sem speeduino.ini em {PUBLICADOS}')
    return release, ini


def tune_compilar(msq, release=None, ini=None, projeto=None, settings=None):
    """Compila o .msq (tune.py) e salva o pacote em tunes/. Devolve
    (pacote, resumo, caminho)."""
    import tune as tunelib
    if not os.path.exists(msq):
        raise Erro(f'{msq} não existe')
    if ini:
        release = release or None
    else:
        release, ini = _ini_da_publicacao(release)
    if settings is None:
        pasta = projeto or os.path.dirname(os.path.abspath(msq))
        settings = tunelib.settings_do_projeto(pasta)
        if settings is None:
            raise Erro(f'sem projectCfg/project.properties em {pasta}: passe --projeto <pasta do projeto do '
                       'TunerStudio> ou --settings CELSIUS,LAMBDA')
    try:
        pacote, resumo = tunelib.compilar(msq, ini, settings)
    except tunelib.ErroTune as e:
        raise Erro(str(e))
    pacote['release'] = release
    os.makedirs(TUNES, exist_ok=True)
    stem = os.path.splitext(os.path.basename(msq))[0]
    caminho = os.path.join(TUNES, f'{stem}_{pacote["msq"]["sha256"][:8]}.json')
    with open(caminho, 'w', encoding='utf-8') as f:
        json.dump(pacote, f, ensure_ascii=False)
    log(f'{os.path.basename(msq)} ({pacote["assinatura"]}, gravado {pacote["msq"]["gravado"]})')
    log(f'  ini: {release or ini} | settings: {"|".join(settings)}')
    log(f'  {resumo["constantes_usadas"]} constantes; bytes definidos por página: '
        f'{" ".join(map(str, resumo["bytes_definidos"]))}')
    if resumo['constantes_sem_valor_no_msq']:
        log(f'  sem valor no msq (ficam como estão na ECU): {", ".join(resumo["constantes_sem_valor_no_msq"])}')
    for a in resumo['avisos']:
        log(f'  AVISO: {a}')
    for k, v in pacote['ajustes'].items():
        log(f'  ajuste {k:11s} {v["nome"]}: base {v["base"]:g} {v["unidade"]} '
            f'(padrão {v["padrao"]["min"]:g}–{v["padrao"]["max"]:g}, absoluto {v["limite"]["min"]:g}–{v["limite"]["max"]:g})')
    log(f'  pacote: {caminho}')
    return pacote, resumo, caminho


def tune_enviar(carro, msq, release=None, ini=None, projeto=None, settings=None, url=None):
    """Manda a tune como base aprovada do carro (POST /api/efi/tunes, mesmo
    token das publicações). Os ajustes do dono que ainda existirem continuam
    valendo por cima da base nova."""
    if not re.fullmatch(r'[0-9a-f]{24}', carro or ''):
        raise Erro('carro = id do carro no car app (24 caracteres hex, está na URL da página do carro)')
    token = os.environ.get('EFI_PUBLISH_TOKEN')
    if not token:
        raise Erro('defina EFI_PUBLISH_TOKEN (o mesmo do car app)')
    pacote, _, _ = tune_compilar(msq, release, ini, projeto, settings)
    if not url:
        url = os.environ.get('EFI_TUNE_URL') or \
            (os.environ.get('EFI_PUBLISH_URL') or URL_PUBLICAR).rsplit('/releases', 1)[0] + '/tunes'
    corpo = json.dumps({'carro': carro, 'pacote': pacote}).encode()
    req = urllib.request.Request(url, data=corpo, method='POST', headers={
        'Content-Type': 'application/json', 'Authorization': f'Bearer {token}',
        'User-Agent': 'fw.py-enviar/1'})
    log(f'enviando pra {url} ({len(corpo) // 1024} kB)…')
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            resp = json.loads(r.read() or b'{}')
    except urllib.error.HTTPError as e:
        raise Erro(f'car app recusou ({e.code}): {e.read().decode(errors="replace")[:300]}')
    log(f'ok: {resp}')
    return resp


def builds():
    res = []
    for p in sorted(glob.glob(os.path.join(BUILDS, '*', 'build.json')), reverse=True):
        try:
            res.append(json.load(open(p)))
        except ValueError:
            pass
    return res


def caminho_build(bid):
    """Valida o id (vem da web também) e devolve a pasta."""
    if not re.fullmatch(r'[\w.\-]+', bid or ''):
        raise Erro(f'id de build inválido: {bid!r}')
    p = os.path.join(BUILDS, bid)
    if not os.path.isfile(os.path.join(p, 'build.json')):
        raise Erro(f'build não encontrada: {bid}')
    return p


# -------------------------------------------------------------------- flash
def portas():
    vistas = []
    for p in sorted(glob.glob('/dev/serial/by-id/*')):
        vistas.append((os.path.realpath(p), os.path.basename(p)))
    reais = {r for r, _ in vistas}
    for p in sorted(glob.glob('/dev/ttyACM*') + glob.glob('/dev/ttyUSB*')):
        if p not in reais:
            vistas.append((p, ''))
    return vistas


def avrdude():
    """avrdude do pacote tool-avrdude do PlatformIO (o mesmo que o
    SpeedyLoader embute), instalado no .pio-core na primeira vez."""
    achados = glob.glob(os.path.join(PIO_CORE, 'packages', 'tool-avrdude*', 'avrdude'))
    if not achados:
        log('instalando tool-avrdude no .pio-core (só na primeira vez)...')
        cmd = ['pio', 'pkg', 'install', '-g', '-t', 'platformio/tool-avrdude@~1.60300.0']
        if not DENTRO_DO_DOCKER:
            cmd = ['docker', 'run', '--rm', '--user', f'{os.getuid()}:{os.getgid()}', '-e', 'HOME=/tmp',
                   '-e', f'PLATFORMIO_CORE_DIR={PIO_CORE}', '-v', f'{FW}:{FW}', IMAGEM] + cmd
        sh(cmd)
        achados = glob.glob(os.path.join(PIO_CORE, 'packages', 'tool-avrdude*', 'avrdude'))
    if not achados:
        raise Erro('avrdude não encontrado no .pio-core')
    exe = achados[0]
    return exe, os.path.join(os.path.dirname(exe), 'avrdude.conf')


def flash(alvo, porta=None, sim=False):
    """Grava um build (id) ou .hex no Mega 2560 pelo bootloader (avrdude
    -c wiring, mesmos parâmetros do SpeedyLoader). Interativo: lembra do
    TunerStudio/.msq, lista portas e pede confirmação."""
    if os.path.isfile(alvo):
        hexp, desc = os.path.abspath(alvo), alvo
    else:
        pasta = caminho_build(alvo)
        hexp = os.path.join(pasta, 'firmware.hex')
        i = json.load(open(os.path.join(pasta, 'build.json')))
        desc = f'{i["id"]} — {i["carro"] or "base"} / {i["placa"] or "?"}'
        if i.get('pin_layout'):
            desc += f'\n   layout de placa na tune: {i["pin_layout"]}'
    log('ANTES DE GRAVAR:')
    log('  1. Feche o TunerStudio (a porta serial é uma só).')
    log('  2. Salve o .msq do carro (File > Save Tune As) — gravar firmware pode')
    log('     zerar/reescrever a EEPROM, e a tune do carro é a única cópia que importa.')
    log(f'\nfirmware: {desc}\n          {hexp}')
    porta = escolher_porta(porta)
    if input(f'gravar em {porta}? digite "sim": ').strip().lower() != 'sim':
        raise Erro('cancelado')
    _avrdude(porta, '-Uflash:w:' + hexp + ':i', sim)
    if not sim:
        log('gravado e verificado pelo avrdude.')


def escolher_porta(porta=None):
    if porta:
        return porta
    ps = portas()
    if not ps:
        raise Erro('nenhuma porta serial (/dev/ttyACM*, /dev/ttyUSB*) — a placa está ligada na USB?')
    for n, (p, nome) in enumerate(ps, 1):
        log(f'  [{n}] {p}  {nome}')
    esc = input('porta (número): ').strip()
    if not esc.isdigit() or not 1 <= int(esc) <= len(ps):
        raise Erro('cancelado')
    return ps[int(esc) - 1][0]


def _avrdude(porta, operacao, sim=False):
    exe, conf = avrdude()
    cmd = [exe, '-v', '-patmega2560', '-C', conf, '-c' + PROGRAMADOR, '-b115200', '-P', porta, '-D',
           operacao]
    log(' '.join(shlex.quote(c) for c in cmd))
    if sim:
        log('(--simular: não executou)')
        return
    rc = subprocess.run(cmd).returncode
    if rc != 0:
        raise Erro(f'avrdude falhou ({rc}). A placa continua com o bootloader; dá pra tentar de novo.')


# ------------------------------------------------------------------- EEPROM
# A EEPROM (4 KB) guarda a tune (páginas de configuração) e as tabelas de
# calibração de CLT/IAT/O2, que não vão no .msq. Gravar firmware não mexe nela
# (-D, e o bootloader do Mega não apaga EEPROM). Tudo 0xFF = chip novo: a
# 202501 detecta (pinMapping 255 -> resetConfigPages + layout v0.4) e o
# TunerStudio manda a tune inteira de novo.
#
# Não dá pra usar o avrdude (-U eeprom): no stk500boot.c do Mega a escrita de
# EEPROM usa address>>1 e a leitura usa address sem dividir, então toda
# leitura depois do primeiro LOAD_ADDRESS sai do endereço dobrado (o
# emulador em sim/ reproduz). Em vez disso grava-se eeprom_tool/ (mini
# firmware que manda a EEPROM pela serial e apaga sob comando, sem tocar em
# pino nenhum) e depois a Speeduino de volta.
EEPROM_DIR = os.path.join(FW, 'eeprom')
EEPROM_TAM = 4096
EEPROM_TOOL = os.path.join(FW, 'eeprom_tool')


def _eeprom_tool_hex():
    hexp = os.path.join(EEPROM_TOOL, '.pio', 'build', 'megaatmega2560', 'firmware.hex')
    fonte = os.path.join(EEPROM_TOOL, 'src', 'main.cpp')
    if not os.path.exists(hexp) or os.path.getmtime(hexp) < os.path.getmtime(fonte):
        log('compilando eeprom_tool...')
        _pio(EEPROM_TOOL, 'megaatmega2560', '')
    return hexp


def _serial(porta):
    """Abre a porta crua a 115200. Abrir liga o DTR, que reseta o Mega."""
    import termios
    fd = os.open(porta, os.O_RDWR | os.O_NOCTTY)
    a = termios.tcgetattr(fd)
    a[0] = 0                                                          # iflag
    a[1] = 0                                                          # oflag
    a[2] = termios.CS8 | termios.CREAD | termios.CLOCAL | termios.HUPCL
    a[3] = 0                                                          # lflag
    a[4] = a[5] = termios.B115200
    a[6][termios.VMIN], a[6][termios.VTIME] = 0, 1                    # 0,1 s
    termios.tcsetattr(fd, termios.TCSANOW, a)
    termios.tcflush(fd, termios.TCIOFLUSH)
    return fd


class _Linhas:
    def __init__(self, fd):
        self.fd, self.buf = fd, b''

    def proxima(self, prazo):
        import time
        fim = time.monotonic() + prazo
        while b'\n' not in self.buf:
            if time.monotonic() > fim:
                return None
            self.buf += os.read(self.fd, 4096)
        ln, self.buf = self.buf.split(b'\n', 1)
        return ln.decode('ascii', 'replace').strip()

    def espera(self, inicio, prazo):
        import time
        fim = time.monotonic() + prazo
        while time.monotonic() < fim:
            ln = self.proxima(fim - time.monotonic())
            if ln is not None and ln.startswith(inicio):
                return ln
        return None


def _ler_dump(ls, fd, prazo=8):
    cab = ls.espera('EEPROM-TOOL 1 ', prazo)
    if cab is None:                       # placa já estava rodando: pede de novo
        os.write(fd, b'DUMP\n')
        cab = ls.espera('EEPROM-TOOL 1 ', prazo)
    if cab is None:
        raise Erro('eeprom_tool não respondeu pela serial')
    tam = int(cab.split()[2])
    d = bytearray()
    for a in range(0, tam, 32):
        ln = ls.proxima(5) or ''
        if not re.fullmatch(r'[0-9A-F]{4}:[0-9A-F]{64}', ln) or int(ln[:4], 16) != a:
            raise Erro(f'linha inválida no endereço {a:04X}: {ln[:80]!r}')
        d += bytes.fromhex(ln[5:])
    fim = ls.proxima(5) or ''
    if fim != f'FIM {sum(d) & 0xFFFF}':
        raise Erro(f'soma não confere ({fim!r}, calculada {sum(d) & 0xFFFF})')
    return bytes(d)


def _salvar_eeprom(d, rotulo):
    os.makedirs(EEPROM_DIR, exist_ok=True)
    saida = os.path.join(EEPROM_DIR, f'{dt.datetime.now():%Y-%m-%d_%H.%M.%S}_{rotulo}.bin')
    open(saida, 'wb').write(d)
    log(f'EEPROM ({len(d)} bytes, {d.count(0xFF)} em 0xFF) salva em {saida}')
    return saida


def eeprom(acao, porta=None):
    """acao 'ler': backup da EEPROM em eeprom/<data>_backup.bin.
    acao 'apagar': backup e depois tudo 0xFF, conferido lendo de volta.
    Nos dois casos a placa fica com o eeprom_tool: gravar a Speeduino depois."""
    if acao not in ('ler', 'apagar'):
        raise Erro(f'ação desconhecida: {acao}')
    hexp = _eeprom_tool_hex()
    log('ANTES:')
    log('  1. Feche o TunerStudio (a porta serial é uma só) e salve o .msq.')
    log('  2. A Speeduino sai da placa até você gravá-la de novo (./flash): o motor não liga.')
    if acao == 'apagar':
        log('  3. A tune e as calibrações de CLT/IAT/O2 saem da EEPROM. Anote as calibrações')
        log('     (Tools > Calibrate Thermistor Tables / Calibrate AFR Table) antes.')
    porta = escolher_porta(porta)
    if input(f'{"apagar" if acao == "apagar" else "ler"} a EEPROM em {porta}? digite "sim": '
             ).strip().lower() != 'sim':
        raise Erro('cancelado')
    _avrdude(porta, '-Uflash:w:' + hexp + ':i')
    import time
    time.sleep(1)
    fd = _serial(porta)
    try:
        ls = _Linhas(fd)
        antes = _ler_dump(ls, fd)
        backup = _salvar_eeprom(antes, 'backup' if acao == 'ler' else 'antes-de-apagar')
        if acao == 'apagar':
            os.write(fd, b'APAGAR\n')
            if ls.espera('APAGADA', 30) is None:
                raise Erro('eeprom_tool não confirmou o apagamento')
            depois = _ler_dump(ls, fd)
            if depois != b'\xff' * len(depois):
                raise Erro(f'EEPROM não ficou toda 0xFF ({len(depois) - depois.count(0xFF)} bytes)')
            log('EEPROM apagada e conferida (toda 0xFF).')
    finally:
        os.close(fd)
    log('Agora grave a Speeduino de volta: ./flash <build> (a do carro está no INVENTARIO.md).')
    if acao == 'apagar':
        log('Depois: TunerStudio, File > Open o .msq, grave (Ctrl+B), desligue/ligue a placa e')
        log('refaça as calibrações (thermistores, AFR, TPS). Confira MAP = baro com o motor parado.')
    return backup


# ---------------------------------------------------------------- inventário
# 'placa' nos dicts/API = versão da placa da ECU (v0.4.4d SMD...), não placa
# do veículo — por isso o título visível é "Versão da placa"
CAB_HIST = '| Data | Carro | Versão da placa | Build | Firmware | Obs |'


def ler_inventario():
    """Linhas do histórico (tabela depois de '## Histórico')."""
    if not os.path.exists(INVENTARIO):
        return []
    txt = open(INVENTARIO, encoding='utf-8').read()
    parte = txt.split('## Histórico', 1)[-1] if '## Histórico' in txt else ''
    regs = []
    for ln in parte.splitlines():
        if not ln.startswith('|') or re.match(r'\|\s*-', ln):
            continue
        cel = [c.strip() for c in ln.strip().strip('|').split('|')]
        if cel[0] == 'Data':   # cabeçalho (qualquer versão do título das colunas)
            continue
        if len(cel) >= 6:
            regs.append(dict(zip(('data', 'carro', 'placa', 'build', 'firmware', 'obs'), cel[:6])))
    return regs


def escrever_inventario(regs):
    """Reescreve o arquivo: 'Atual' (último registro de cada carro) gerado
    do histórico, que é a fonte. Editar à mão é ok — só manter a tabela.
    Agrupa por carro e não pela placa: a coluna é a VERSÃO da placa, que se
    repete entre carros."""
    regs = sorted(regs, key=lambda r: r['data'])
    atual = {}
    for r in regs:
        atual[r['carro']] = r
    lin = ['# Inventário de firmware', '',
           'Qual firmware está em qual carro, em qual versão de placa. A fonte é o **Histórico** (uma linha '
           'por gravação, mais nova embaixo); **Atual** é gerado dele — último registro de cada carro. '
           'Registrar com `./fw.py inventario registrar ...` ou pela tela de firmware do app web, ou à mão '
           'mantendo o formato da tabela.', '',
           '## Atual', '', '| Carro | Versão da placa | Build | Firmware | Desde |', '|---|---|---|---|---|']
    for r in sorted(atual.values(), key=lambda r: r['carro']):
        lin.append(f'| {r["carro"]} | {r["placa"]} | {r["build"]} | {r["firmware"]} | {r["data"]} |')
    lin += ['', '## Histórico', '', CAB_HIST, '|---|---|---|---|---|---|']
    for r in regs:
        lin.append('| ' + ' | '.join(r[k].replace('|', '/') for k in
                                      ('data', 'carro', 'placa', 'build', 'firmware', 'obs')) + ' |')
    open(INVENTARIO, 'w', encoding='utf-8').write('\n'.join(lin) + '\n')


def registrar(carro, placa, build_id, obs='', data=None):
    if not carro or not placa:
        raise Erro('carro e versão da placa são obrigatórios')
    firmware = '—'
    if build_id and build_id != '—':
        i = json.load(open(os.path.join(caminho_build(build_id), 'build.json')))
        firmware = f'{i["base_tag"]} + {len(i["patches"])} commits ({i["branch"]})'
    reg = {'data': data or dt.date.today().isoformat(), 'carro': carro, 'placa': placa,
           'build': build_id or '—', 'firmware': firmware, 'obs': obs or ''}
    regs = ler_inventario() + [reg]
    escrever_inventario(regs)
    log(f'registrado: {reg}')
    return reg


# ------------------------------------------------------------------- rebase
def rebase(nova_tag, antiga=None):
    """Leva base/<antiga> pra base/<nova_tag> (cherry-pick dos patches em
    cima da tag nova) e cada car/* pra cima do novo base. Nada fica pela
    metade: conflito = aborta aquele branch e relata arquivos/commit. Os
    car/* antigos ficam em archive/<antiga>/car/*."""
    git('fetch', '--tags', 'upstream')
    git('rev-parse', '--verify', f'refs/tags/{nova_tag}')
    versao = lambda v: [int(x) if x.isdigit() else x for x in re.split(r'[.\-]', v)]
    bases = sorted((b.split('/', 1)[1] for b in branches_locais('base/')), key=versao)
    antiga = antiga or (bases[-1] if bases else None)
    if not antiga:
        raise Erro('nenhum base/* existente pra levar adiante')
    if f'base/{nova_tag}' in branches_locais('base/'):
        raise Erro(f'base/{nova_tag} já existe')
    # o git não move branch com checkout ativo: se o clone principal estiver
    # num car/*, desanexa durante o rebase e volta no fim (só se estiver limpo)
    atual = git('symbolic-ref', '-q', '--short', 'HEAD', ok=(0, 1))
    if atual.startswith('car/') and git('status', '--porcelain', '--untracked-files=no'):
        raise Erro(f'o clone está em {atual} com mudanças não commitadas — commit ou stash antes do rebase')
    tag_antiga = conf_do_commit(f'base/{antiga}').get('BASE_TAG', antiga)
    rel = {'de': antiga, 'para': nova_tag, 'base': None, 'carros': []}
    raiz = os.path.join(WORK, f'rebase-{nova_tag}')
    shutil.rmtree(raiz, ignore_errors=True)
    git('worktree', 'prune')
    git('worktree', 'add', '-b', f'base/{nova_tag}', raiz, nova_tag)
    try:
        commits = git('rev-list', '--reverse', f'{tag_antiga}..base/{antiga}').split()
        aplicados, vazios = [], []
        for c in commits:
            assunto = git('log', '-1', '--format=%h %s', c)
            # correção que o oficial pode ter feito do jeito dele: o commit
            # declara um padrão (trailer Upstream-Fix) que só existe no código
            # corrigido; achou na tag nova = pula, em vez de dar conflito
            padrao = git('log', '-1', '--format=%(trailers:key=Upstream-Fix,valueonly)', c).strip()
            if padrao and git_rc('grep', '-q', '-E', padrao, nova_tag, '--', 'speeduino')[1] == 0:
                vazios.append(assunto)
                log(f'   = {assunto}  (já no oficial: "{padrao}" existe na {nova_tag} — conferir e descartar)')
                continue
            out, rc = git_rc('cherry-pick', '-x', c, cwd=raiz)
            if rc != 0:
                if 'empty' in out or 'nothing to commit' in out:
                    git('cherry-pick', '--skip', cwd=raiz)
                    vazios.append(assunto)
                    log(f'   = {assunto}  (vazio: a {nova_tag} já tem essa mudança)')
                    continue
                arquivos = git('diff', '--name-only', '--diff-filter=U', cwd=raiz).split()
                git('cherry-pick', '--abort', cwd=raiz)
                raise Erro(f'conflito aplicando "{assunto}" na {nova_tag}: {", ".join(arquivos)}\n'
                           f'nada foi alterado (base/{nova_tag} removido). Resolver à mão:\n'
                           f'  cd {REPO} && git checkout -b base/{nova_tag} {nova_tag} && '
                           f'git cherry-pick -x {tag_antiga}..base/{antiga}')
            aplicados.append(assunto)
            log(f'   + {assunto}')
        # BASE_TAG do base.conf pra tag nova
        bc = os.path.join(raiz, 'rcaldas', 'base.conf')
        if os.path.exists(bc):
            txt = re.sub(r'^BASE_TAG=.*$', f'BASE_TAG={nova_tag}', open(bc).read(), flags=re.M)
            open(bc, 'w').write(txt)
            git('commit', '-q', '-am', f'build: base.conf aponta pra {nova_tag}', cwd=raiz, ok=(0, 1))
        rel['base'] = {'branch': f'base/{nova_tag}', 'aplicados': aplicados, 'vazios': vazios}
    except Erro:
        git('worktree', 'remove', '--force', raiz, ok=(0, 128))
        git('branch', '-D', f'base/{nova_tag}', ok=(0, 1))
        raise
    git('worktree', 'remove', '--force', raiz)

    if atual.startswith('car/'):
        git('checkout', '-q', '--detach')
    try:
        _rebase_carros(antiga, nova_tag, rel)
    finally:
        if atual.startswith('car/'):
            git('checkout', '-q', atual)
    return rel


def _rebase_carros(antiga, nova_tag, rel):
    for car in branches_locais('car/'):
        if git_rc('merge-base', '--is-ancestor', f'base/{antiga}', car)[1] != 0:
            continue
        arq = f'archive/{antiga}/{car}'
        raiz = os.path.join(WORK, f'rebase-{car.replace("/", "-")}')
        shutil.rmtree(raiz, ignore_errors=True)
        git('worktree', 'prune')
        git('worktree', 'add', '--detach', raiz, car)
        out, rc = git_rc('rebase', '--onto', f'base/{nova_tag}', f'base/{antiga}', cwd=raiz)
        if rc != 0:
            arquivos = git('diff', '--name-only', '--diff-filter=U', cwd=raiz).split()
            parado = git('log', '-1', '--format=%h %s', 'REBASE_HEAD', cwd=raiz, ok=(0, 128))
            git('rebase', '--abort', cwd=raiz, ok=(0, 128))
            rel['carros'].append({'branch': car, 'ok': False, 'conflito': arquivos, 'commit': parado})
            log(f'!! {car}: conflito em {", ".join(arquivos)} ({parado}) — branch intocado')
        else:
            novo = git('rev-parse', 'HEAD', cwd=raiz)
            git('branch', '-f', arq, car)
            git('branch', '-f', car, novo)
            rel['carros'].append({'branch': car, 'ok': True, 'arquivo': arq})
            log(f'ok {car} sobre base/{nova_tag} (anterior em {arq})')
        git('worktree', 'remove', '--force', raiz)


# --------------------------------------------------------------------- push
def push():
    """Manda pro nosso remote (origin, repo privado) tudo que é nosso:
    branches base/*, car/*, archive/*, tags build/* (o commit exato de cada
    build gravada) e as tags oficiais em que os base/* se apoiam. Sem isso
    os branches só existem neste disco. Não mexe no upstream."""
    if git_rc('remote', 'get-url', 'origin')[1] != 0:
        raise Erro('sem remote origin no clone (git -C firmware/speeduino remote add origin ...)')
    refs = [f'refs/heads/{b}:refs/heads/{b}' for b in
            branches_locais('base/') + branches_locais('car/') + branches_locais('archive/')]
    tags = {t for t in git('tag', '-l', 'build/*').split() + git('tag', '-l', 'pub/*').split()}
    tags |= {conf_do_commit(b).get('BASE_TAG') for b in branches_locais('base/')} - {None}
    refs += [f'refs/tags/{t}:refs/tags/{t}' for t in sorted(tags)]
    # --force-with-lease: rebase reescreve car/*; só sobrescreve no remote se
    # ele estiver como o último push deixou (ninguém mexeu por fora)
    out = git('push', '--force-with-lease', 'origin', *refs)
    log(out or 'nada novo')
    return {'refs': refs}


# ---------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('versoes')
    p = sub.add_parser('fetch_release'); p.add_argument('versao')
    sub.add_parser('branches')
    p = sub.add_parser('build'); p.add_argument('branch')
    p = sub.add_parser('builds')
    p = sub.add_parser('flash'); p.add_argument('alvo', nargs='?')
    p.add_argument('--porta'); p.add_argument('--simular', action='store_true')
    p = sub.add_parser('eeprom'); p.add_argument('acao', choices=['ler', 'apagar'])
    p.add_argument('--porta')
    p = sub.add_parser('rebase'); p.add_argument('nova_tag'); p.add_argument('--de')
    p = sub.add_parser('inventario')
    p.add_argument('acao', nargs='?', choices=['registrar'])
    p.add_argument('--carro')
    p.add_argument('--placa', help='versão da placa da ECU (ex.: v0.4.4d SMD)')
    p.add_argument('--build')
    p.add_argument('--obs', default=''); p.add_argument('--data')
    sub.add_parser('push')
    p = sub.add_parser('publicar'); p.add_argument('branch')
    p.add_argument('--variar', required=True, help='flags separadas por vírgula (ver opcoes.json)')
    p.add_argument('--notas', default='')
    sub.add_parser('publicados')
    p = sub.add_parser('enviar'); p.add_argument('id'); p.add_argument('--url')
    p = sub.add_parser('tune'); p.add_argument('acao', choices=['compilar', 'enviar'])
    p.add_argument('args', nargs='+', help='compilar: <msq> | enviar: <carro> <msq>')
    p.add_argument('--release', help='publicação cujo speeduino.ini vale (padrão: a última)')
    p.add_argument('--ini', help='speeduino.ini avulso (em vez da publicação)')
    p.add_argument('--projeto', help='pasta do projeto do TunerStudio (padrão: a do .msq)')
    p.add_argument('--settings', help='ecuSettings à mão, ex.: CELSIUS,LAMBDA')
    p.add_argument('--url')
    a = ap.parse_args()
    try:
        if a.cmd == 'versoes':
            v = versoes()
            log(f'última oficial: {v["ultima"]}')
            for x in v['versoes']:
                marcas = [m for m, ok in (('tag', x['tag']), ('baixada', x['baixada']), ('base/', x['base'])) if ok]
                log(f'  {x["versao"]:12s} {" ".join(marcas)}')
        elif a.cmd == 'fetch_release':
            fetch_release(a.versao)
        elif a.cmd == 'branches':
            for b in branches():
                log(f'{b["branch"]}  @{b["commit"]} ({b["data"]})  base {b["base_tag"]}')
                if b['carro']:
                    log(f'   carro: {b["carro"]} | placa: {b["placa"]} | layout: {b["pin_layout"]}')
                log(f'   flags: {" ".join(b["flags"]) or "-"}')
                for p in b['patches']:
                    log(f'   - {p["commit"]} {p["assunto"]}')
        elif a.cmd == 'build':
            build(a.branch)
        elif a.cmd == 'builds':
            for b in builds():
                log(f'{b["id"]}  {b["carro"] or "base"}  sha256 {b["hex_sha256"][:12]}')
        elif a.cmd == 'flash':
            alvo = a.alvo
            if not alvo:
                bs = builds()
                for n, b in enumerate(bs, 1):
                    log(f'  [{n}] {b["id"]}  {b["carro"] or "base"}')
                esc = input('build (número): ').strip()
                if not esc.isdigit() or not 1 <= int(esc) <= len(bs):
                    raise Erro('cancelado')
                alvo = bs[int(esc) - 1]['id']
            flash(alvo, a.porta, a.simular)
            if not a.simular and os.path.isdir(os.path.join(BUILDS, alvo)) and \
                    input('registrar no INVENTARIO.md? [s/N] ').strip().lower() == 's':
                registrar(input('carro: ').strip(), input('versão da placa (ex.: v0.4.4d SMD): ').strip(), alvo,
                          input('obs: ').strip())
        elif a.cmd == 'eeprom':
            eeprom(a.acao, a.porta)
        elif a.cmd == 'rebase':
            r = rebase(a.nova_tag, a.de)
            log(json.dumps(r, indent=2, ensure_ascii=False))
        elif a.cmd == 'push':
            push()
        elif a.cmd == 'publicar':
            publicar(a.branch, a.variar.split(','), a.notas)
        elif a.cmd == 'publicados':
            for r in publicados():
                ops = ', '.join(o['flag'] for o in r['opcoes'])
                log(f'{r["id"]}  {r["carro"]}  {len(r["variantes"])} variantes  [{ops}]')
        elif a.cmd == 'enviar':
            enviar(a.id, a.url)
        elif a.cmd == 'tune':
            st = a.settings.split(',') if a.settings else None
            if a.acao == 'compilar':
                if len(a.args) != 1:
                    raise Erro('uso: fw.py tune compilar <msq>')
                tune_compilar(a.args[0], a.release, a.ini, a.projeto, st)
            else:
                if len(a.args) != 2:
                    raise Erro('uso: fw.py tune enviar <carro> <msq>')
                tune_enviar(a.args[0], a.args[1], a.release, a.ini, a.projeto, st, a.url)
        elif a.cmd == 'inventario':
            if a.acao == 'registrar':
                registrar(a.carro, a.placa, a.build, a.obs, a.data)
            else:
                log(open(INVENTARIO, encoding='utf-8').read() if os.path.exists(INVENTARIO) else '(vazio)')
    except Erro as e:
        log(f'ERRO: {e}')
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == '__main__':
    main()
