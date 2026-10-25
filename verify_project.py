"""Audit persisted training results and exercise the running local app."""
import argparse
import hashlib
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--url', default='http://127.0.0.1:7862')
    args = parser.parse_args()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    status = json.load(opener.open(args.url + '/status', timeout=30))
    assert status['ready'] and len(status['classes']) == 18
    metrics = status['metrics']
    train_path = Path('data/public_train/train.csv')
    assert metrics['train_sha256'] == hashlib.sha256(train_path.read_bytes()).hexdigest()
    train = pd.read_csv(train_path)
    candidate = metrics['selection']['candidate']
    oof = pd.read_csv(Path('outputs') / candidate / 'validation_predictions.csv')
    assert len(oof) == len(train)
    assert list(oof.model) == list(train.model)
    assert list(oof.prompt_id) == list(train.prompt_id)
    score = balanced_accuracy_score(oof.model, oof.prediction)
    assert np.isclose(score, metrics['oof_balanced_accuracy'])
    for i, (fit, valid) in enumerate(GroupKFold(5).split(train, groups=train.prompt_id)):
        assert not set(train.prompt_id.iloc[fit]) & set(train.prompt_id.iloc[valid])
        assert np.isclose(balanced_accuracy_score(oof.model.iloc[valid], oof.prediction.iloc[valid]), metrics['fold_balanced_accuracy'][i])
    example = 'A rainbow forms when sunlight is refracted and reflected inside water droplets. The different wavelengths bend by different amounts, separating white light into colours. An observer sees those colours at a particular angle relative to the direction opposite the Sun. Many droplets together produce the familiar arc in the sky.'

    def request(body):
        req = urllib.request.Request(args.url + '/predict', data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
        return json.load(opener.open(req, timeout=10))

    start = time.perf_counter()
    prediction = request({'text': example})
    latency = round((time.perf_counter() - start) * 1000, 2)
    assert len(prediction['predictions']) == 5
    scores = [x['score'] for x in prediction['predictions']]
    assert scores == sorted(scores, reverse=True)
    assert all(x['model'] in status['classes'] for x in prediction['predictions'])
    for body in ({'text': ''}, [], {'text': 'x' * 50001}):
        try:
            request(body)
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        else:
            raise AssertionError('Invalid input accepted')
    warnings = request({'text': '这是一段中文测试文本。'})['warnings']
    assert len(warnings) >= 1
    report = {'passed': True, 'selected': candidate, 'rows': len(train), 'classes': 18,
              'oof_metrics_recomputed': True, 'prompt_groups_disjoint': True,
              'api_prediction_and_input_validation': True, 'example_latency_ms': latency,
              'balanced_accuracy': score}
    Path('outputs/verification.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
