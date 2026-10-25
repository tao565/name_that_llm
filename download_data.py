"""Download official data through the authenticated Kaggle CLI."""
import subprocess
import sys
import zipfile
from pathlib import Path

folder = Path('data')
folder.mkdir(exist_ok=True)
result = subprocess.run([sys.executable, '-m', 'kaggle', 'competitions', 'download', '-c', 'name-that-llm', '-p', str(folder)])
if result.returncode:
    raise SystemExit('Download failed. Configure Kaggle authentication and accept competition rules, or manually put train.csv and test.csv in data/.')
with zipfile.ZipFile(folder / 'name-that-llm.zip') as archive:
    root = folder.resolve()
    for item in archive.infolist():
        target = (root / item.filename).resolve()
        if not target.is_relative_to(root):
            raise ValueError('Unsafe archive path')
    archive.extractall(folder)
print('Downloaded data to', folder.resolve())
