"""Download CC BY 4.0 independent passages, keep new complete prompt blocks."""
import hashlib
import json
import urllib.request
from pathlib import Path

import pandas as pd

SOURCE = 'https://www.kaggle.com/datasets/prvsiyan/prvsiyans-extended-name-that-llm-dataset'
URL = 'https://www.kaggle.com/api/v1/datasets/download/prvsiyan/prvsiyans-extended-name-that-llm-dataset/passages_clean.csv'


def main():
    source = Path('data/external/prvsiyan/passages_clean.csv')
    source.parent.mkdir(parents=True, exist_ok=True)
    if not source.exists():
        with urllib.request.urlopen(URL, timeout=60) as response:
            temporary = source.with_suffix('.tmp')
            with temporary.open('wb') as stream:
                while chunk := response.read(1024 * 1024):
                    stream.write(chunk)
            # Read successfully before promoting a potentially truncated download.
            pd.read_csv(temporary)
            temporary.replace(source)
    data = pd.read_csv(source)
    data = data.loc[data['split'].eq('new'), ['id', 'prompt_id', 'text', 'model']].copy()
    if data.model.nunique() != 18 or not data.groupby('prompt_id').model.nunique().eq(18).all():
        raise ValueError('Expected complete 18-model new prompt blocks.')
    if data.text.isna().any() or data.text.duplicated().any() or data.id.duplicated().any():
        raise ValueError('Unexpected missing or duplicate passages.')
    output = Path('data/public_train')
    output.mkdir(parents=True, exist_ok=True)
    data.to_csv(output / 'train.csv', index=False)
    provenance = {'source': SOURCE, 'author': 'prvsiyan', 'license': 'CC BY 4.0',
                  'selection': 'passages_clean.csv split=new only; complete 18-model prompt blocks',
                  'rows': len(data), 'prompts': int(data.prompt_id.nunique()), 'classes': 18,
                  'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(), 'official_competition_data': False}
    (output / 'provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    print(json.dumps(provenance, indent=2))


if __name__ == '__main__':
    main()
