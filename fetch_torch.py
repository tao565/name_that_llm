"""Resume an official wheel in verified byte ranges; verify publisher SHA256."""
import concurrent.futures
import hashlib
import time
import urllib.request
from pathlib import Path

URL = 'https://download.pytorch.org/whl/cu128/torch-2.7.1%2Bcu128-cp312-cp312-win_amd64.whl'
SIZE = 3273024349
SHA256 = '2bb8c05d48ba815b316879a18195d53a6472a03e297d971e916753f8e1053d30'
CHUNK = 16 * 1024 * 1024
folder = Path('data/wheels/torch_parts')
folder.mkdir(parents=True, exist_ok=True)


def fetch(index):
    start = index * CHUNK
    end = min(SIZE, start + CHUNK) - 1
    target = folder / f'{index:04d}.part'
    if target.exists() and target.stat().st_size == end - start + 1:
        return target
    for attempt in range(10):
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            url = URL if attempt % 2 == 0 else URL.replace('download.pytorch.org', 'download-r2.pytorch.org')
            request = urllib.request.Request(url, headers={'Range': f'bytes={start}-{end}'})
            with opener.open(request, timeout=45) as response:
                if response.status != 206 or response.headers.get('Content-Range') != f'bytes {start}-{end}/{SIZE}':
                    raise ValueError('Server did not honor byte range')
                data = response.read()
            if len(data) != end - start + 1:
                raise ValueError('Truncated range')
            target.write_bytes(data)
            return target
        except Exception:
            if attempt == 9:
                raise
            time.sleep(attempt + 1)


if __name__ == '__main__':
    count = (SIZE + CHUNK - 1) // CHUNK
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        pending = [pool.submit(fetch, index) for index in range(count)]
        for done, future in enumerate(concurrent.futures.as_completed(pending), 1):
            future.result()
            if done % 10 == 0 or done == count:
                print(f'Wheel chunks: {done}/{count}', flush=True)
    output = folder.parent / 'torch-2.7.1+cu128-cp312-cp312-win_amd64.whl'
    digest = hashlib.sha256()
    with output.open('wb') as stream:
        for index in range(count):
            with (folder / f'{index:04d}.part').open('rb') as part:
                while data := part.read(1024 * 1024):
                    digest.update(data)
                    stream.write(data)
    if digest.hexdigest() != SHA256:
        raise RuntimeError('Publisher SHA256 mismatch; do not install this wheel')
    print('Publisher SHA256 verified:', output, flush=True)
