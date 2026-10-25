"""Train a prompt-grouped baseline, persist metrics/model, and predict test data."""
import argparse
import json
import time
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report
from sklearn.model_selection import GroupKFold


def read_table(path):
    path = Path(path)
    return pd.read_parquet(path) if path.suffix == '.parquet' else pd.read_csv(path)


def find_table(folder, name):
    for suffix in ('.csv', '.parquet'):
        path = Path(folder) / (name + suffix)
        if path.exists():
            return path
    raise FileNotFoundError(f'Missing {folder}/{name}.csv or .parquet. Download competition data first.')


def make_model(backend='cpu', epochs=30):
    if backend == 'cuda':
        from gpu_model import CudaClassifier
        classifier = CudaClassifier(epochs=epochs)
    elif backend == 'svm':
        from linear_model import RankedLinearSVC
        classifier = RankedLinearSVC(C=0.8, class_weight='balanced', random_state=42, max_iter=3000)
    else:
        classifier = LogisticRegression(C=2, max_iter=1000)
    return Pipeline([
        ('features', FeatureUnion([
            ('word', TfidfVectorizer(ngram_range=(1, 2), max_features=25000, sublinear_tf=True, dtype=np.float32)),
            ('char', TfidfVectorizer(analyzer='char', ngram_range=(3, 5), max_features=35000, sublinear_tf=True, dtype=np.float32)),
        ])),
        ('classifier', classifier),
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', default='data')
    parser.add_argument('--output-dir', default='outputs')
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--backend', choices=['cpu', 'cuda', 'svm'], default='cpu')
    parser.add_argument('--epochs', type=int, default=30)
    args = parser.parse_args()
    started = time.time()
    train_path = find_table(args.data_dir, 'train')
    train = read_table(train_path)
    try:
        test = read_table(find_table(args.data_dir, 'test'))
    except FileNotFoundError:
        test = pd.DataFrame(columns=['id', 'text'])
    for frame, required in [(train, {'text', 'model', 'prompt_id'}), (test, {'id', 'text'})]:
        if not required.issubset(frame.columns):
            raise ValueError(f'Missing columns: {required - set(frame.columns)}')
    if train[['model', 'prompt_id']].isna().any().any():
        raise ValueError('Labels and prompt IDs must not be missing.')
    if train.model.nunique() < 2 or train.prompt_id.nunique() < args.folds or args.folds < 2:
        raise ValueError('Need at least two classes and enough prompt groups for the requested folds.')
    if test.id.isna().any() or test.id.duplicated().any():
        raise ValueError('Test IDs must be present and unique.')
    if train.text.fillna('').str.strip().eq('').any():
        raise ValueError('Training text must not be empty.')
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    text = train.text.fillna('').astype(str)
    predictions = np.empty(len(train), dtype=object)
    scores = []
    for fold, (fit, valid) in enumerate(GroupKFold(args.folds).split(text, train.model, train.prompt_id), 1):
        model = make_model(args.backend, args.epochs)
        if set(train.model.iloc[fit]) != set(train.model):
            raise ValueError('A training fold is missing classes; use more prompt groups.')
        assert not set(train.prompt_id.iloc[fit]) & set(train.prompt_id.iloc[valid])
        model.fit(text.iloc[fit], train.model.iloc[fit])
        pred = model.predict(text.iloc[valid])
        predictions[valid] = pred
        score = balanced_accuracy_score(train.model.iloc[valid], pred)
        scores.append(float(score))
        print(f'Fold {fold}: balanced accuracy={score:.4f}', flush=True)
    metrics = {
        'backend': args.backend, 'rows': len(train), 'classes': int(train.model.nunique()), 'prompts': int(train.prompt_id.nunique()),
        'validation': 'GroupKFold by prompt_id; vocabulary fitted separately in each fold',
        'fold_balanced_accuracy': scores, 'mean_balanced_accuracy': float(np.mean(scores)),
        'std_balanced_accuracy': float(np.std(scores)),
        'oof_accuracy': accuracy_score(train.model, predictions),
        'oof_balanced_accuracy': balanced_accuracy_score(train.model, predictions),
        'per_class': classification_report(train.model, predictions, output_dict=True, zero_division=0),
        'train_sha256': hashlib.sha256(train_path.read_bytes()).hexdigest(),
        'epochs': args.epochs if args.backend == 'cuda' else None,
    }
    provenance = Path(args.data_dir) / 'provenance.json'
    if provenance.exists():
        metrics['data_provenance'] = json.loads(provenance.read_text(encoding='utf-8'))
    oof = train[['prompt_id', 'model']].copy()
    oof['prediction'] = predictions
    oof.to_csv(output / 'validation_predictions.csv', index=False)
    print('Fitting final model...', flush=True)
    model = make_model(args.backend, args.epochs).fit(text, train.model)
    if args.backend == 'cuda':
        import torch
        metrics['gpu'] = torch.cuda.get_device_name(0)
        metrics['torch_version'] = torch.__version__
        metrics['cuda_version'] = torch.version.cuda
        metrics['final_training_loss_history'] = model.named_steps['classifier'].loss_history_
    joblib.dump(model, output / 'baseline.tmp.joblib')
    (output / 'baseline.tmp.joblib').replace(output / 'baseline.joblib')
    if len(test):
        submission = pd.DataFrame({'id': test.id, 'model': model.predict(test.text.fillna('').astype(str))})
        submission.to_parquet(output / 'submission.parquet', index=False)
        submission.to_csv(output / 'submission.csv', index=False)
    metrics['test_rows'] = len(test)
    metrics['elapsed_seconds'] = round(time.time() - started, 2)
    (output / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in metrics.items() if k != 'per_class'}, indent=2))


if __name__ == '__main__':
    main()
