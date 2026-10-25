"""Predict one text or a test table with the selected local model."""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--text')
    source.add_argument('--input', type=Path)
    parser.add_argument('--model', type=Path, default=Path('outputs/baseline.joblib'))
    parser.add_argument('--output', type=Path, default=Path('outputs/submission.parquet'))
    args = parser.parse_args()
    model = joblib.load(args.model)
    if args.text is not None:
        if not args.text.strip():
            parser.error('Text must not be empty.')
        scores = model.predict_proba([args.text])[0]
        result = [{'model': str(model.classes_[i]), 'score': float(scores[i])} for i in scores.argsort()[::-1][:5]]
        print(json.dumps(result, indent=2))
        return
    data = pd.read_parquet(args.input) if args.input.suffix == '.parquet' else pd.read_csv(args.input, dtype={'id': str})
    if not {'id', 'text'}.issubset(data.columns) or data.id.isna().any() or data.id.duplicated().any():
        parser.error('Input requires unique non-null id and text columns.')
    if not len(data):
        parser.error('Input table is empty.')
    result = pd.DataFrame({'id': data.id, 'model': model.predict(data.text.fillna('').astype(str))})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix == '.parquet':
        result.to_parquet(args.output, index=False)
    else:
        result.to_csv(args.output, index=False)
    print(f'Saved {len(result)} predictions to {args.output}')


if __name__ == '__main__':
    main()
