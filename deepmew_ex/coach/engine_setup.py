"""Install the GitHub CABT runtime with PokéCoach's own cg.api adapter."""

import hashlib
import platform
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from deepmew_ex.datasets.v2.contract import engine_api_path
from deepmew_ex.experiments.config import PROJECT_ROOT

NATIVE_URL = 'https://raw.githubusercontent.com/Kaggle/kaggle-environments/03ab2cc235b719e5a3bd0d19e2d2c62c65a4c303/kaggle_environments/envs/cabt/cg'
ADAPTER = Path(__file__).with_name('cabt') / 'api.py'
PYTHON_HASHES = {
    '__init__.py': 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
    'game.py': 'c4699ecbe617013349895992ae493d17486de72fec85c798cdfabc06d7260e41',
    'sim.py': 'a5aee75dfe3d70a9622a5e8369ff01b79b22d4b7d026ca44027143ce4672b048',
}
NATIVE_HASHES = {
    'cg.dll': 'eae88634e26dc31d94150a4d8202fc9d32596b8c688ef67e14cb4088cd4d5771',
    'libcg.so': 'd16244a3157fc55c3314f08dcc7c5179168697d78c105b95c7debd556b764bb7',
    'libcg-arm64.so': '1670740b73fab46586fd25c0a1f96608ea75b1f39381d66a0b8d9486bea6d4a2',
    'libcg.dylib': '7a157f045d333f99d1996d49c12bdbdd148072a619af246385c7295518776e30',
}


def native_library(system: str, machine: str) -> str:
    arch = {'amd64': 'x86_64', 'arm64': 'aarch64'}.get(machine.lower(), machine.lower())
    libraries = {('Windows', 'x86_64'): 'cg.dll', ('Linux', 'x86_64'): 'libcg.so', ('Linux', 'aarch64'): 'libcg-arm64.so', ('Darwin', 'aarch64'): 'libcg.dylib'}
    if (system, arch) not in libraries:
        raise RuntimeError(f'No CABT binary in this release for {system} {machine}. Use Windows x64, Linux x86-64/ARM64, or Apple Silicon Python.')
    return libraries[system, arch]


def download(url: str) -> bytes:
    limit = 8 * 1024 * 1024
    with urlopen(url, timeout=45) as response:
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError('CABT download exceeds expected size')
    return data


def verify(package: Path, hashes: dict[str, str]) -> None:
    for name, expected in hashes.items():
        if hashlib.sha256((package / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'CABT checksum mismatch for {package / name}')


def coach_sdk(cache: Path, *, install: bool) -> Path:
    library = native_library(platform.system(), platform.machine())
    adapter = ADAPTER.read_bytes()
    adapter_hash = hashlib.sha256(adapter).hexdigest()
    root = cache / 'github-03ab2cc2' / library / adapter_hash[:16]
    package = root / 'cg'
    hashes = {**PYTHON_HASHES, library: NATIVE_HASHES[library], 'api.py': adapter_hash}
    if not package.exists() and install:
        print('Downloading the public CABT game engine for first use...', file=sys.stderr, flush=True)
        root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=root) as temp:
            staged = Path(temp) / 'cg'
            staged.mkdir()
            for name in hashes:
                data = adapter if name == 'api.py' else download(f'{NATIVE_URL}/{name}')
                (staged / name).write_bytes(data)
            verify(staged, hashes)
            try:
                staged.rename(package)
            except OSError:
                if not package.is_dir():
                    raise
    if not package.is_dir():
        raise ModuleNotFoundError('Install CABT first: python -m deepmew_ex.coach.engine_setup')
    verify(package, hashes)
    return root


def activate_engine(*, install: bool) -> Path:
    sys.path.insert(0, str(PROJECT_ROOT / 'source'))
    try:
        root = coach_sdk(PROJECT_ROOT / 'outputs/cabt-sdk', install=install)
    except ModuleNotFoundError as missing:
        try:
            return engine_api_path().resolve().parents[1]
        except ModuleNotFoundError:
            raise missing from None
    sys.path.insert(0, str(root))
    return root


if __name__ == '__main__':
    print(f'CABT ready in {activate_engine(install=True)}')
