"""Publish the best completed candidate on the same prompt-grouped CV data."""
import json
import shutil
from pathlib import Path


def main():
    candidates = []
    for name in ('public_cpu', 'public_svm', 'public_cuda'):
        folder = Path('outputs') / name
        if not (folder / 'metrics.json').exists() or not (folder / 'baseline.joblib').exists():
            continue
        metrics = json.loads((folder / 'metrics.json').read_text(encoding='utf-8'))
        candidates.append((folder, metrics))
    if not candidates:
        raise SystemExit('No completed candidates. Run train.py first.')
    if len({metrics['train_sha256'] for _, metrics in candidates}) != 1:
        raise ValueError('Candidates were trained on different data; do not compare directly.')
    winner, metrics = max(candidates, key=lambda item: item[1]['mean_balanced_accuracy'])
    metrics['selection'] = {'candidate': winner.name, 'criterion': 'highest mean prompt-grouped CV balanced accuracy',
                            'note': 'Model selection uses the same CV folds; this is not an independent test score.'}
    output = Path('outputs')
    shutil.copyfile(winner / 'baseline.joblib', output / 'baseline.tmp.joblib')
    (output / 'baseline.tmp.joblib').replace(output / 'baseline.joblib')
    (output / 'metrics.tmp.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    (output / 'metrics.tmp.json').replace(output / 'metrics.json')
    comparison = [{'candidate': f.name, 'backend': m['backend'], 'mean_balanced_accuracy': m['mean_balanced_accuracy'],
                   'std_balanced_accuracy': m['std_balanced_accuracy'], 'elapsed_seconds': m['elapsed_seconds']} for f, m in candidates]
    (output / 'comparison.json').write_text(json.dumps(comparison, indent=2), encoding='utf-8')
    lines = ['# 本地训练结果', '', f'当前模型：`{winner.name}`。', '',
             f'公开语料：{metrics["rows"]:,} 条回答，{metrics["prompts"]} 道题目，{metrics["classes"]} 类模型。', '',
             '| 候选 | 五折平衡准确率 | 标准差 | 训练与验证耗时 |', '|---|---:|---:|---:|']
    for row in comparison:
        lines.append(f'| {row["candidate"]} | {row["mean_balanced_accuracy"]:.2%} | {row["std_balanced_accuracy"]:.2%} | {row["elapsed_seconds"]:.0f} 秒 |')
    lines += ['', '验证方式：五折 GroupKFold，按 prompt_id 隔离，各折独立拟合词表。选择模型使用了同样五折，因此这里是开发交叉验证成绩，不是独立测试成绩。', '',
              '来源：[prvsiyan, Extended Name That LLM Dataset](https://www.kaggle.com/datasets/prvsiyan/prvsiyans-extended-name-that-llm-dataset)，CC BY 4.0，仅使用新题目的完整样本组。', '',
              '**不是 Kaggle 官方测试成绩，尚未提交比赛。** 当前主要适用于英文模型回答。', '',
              '## 已选模型各类别召回率', '', '| 模型 | 召回率 |', '|---|---:|']
    for label, stats in metrics['per_class'].items():
        if isinstance(stats, dict) and label not in {'macro avg', 'weighted avg'}:
            lines.append(f'| {label} | {stats["recall"]:.1%} |')
    cuda_metrics = next((m for _, m in candidates if m['backend'] == 'cuda'), None)
    if cuda_metrics:
        lines += ['', '## 显卡环境', '', f'{cuda_metrics["gpu"]} · PyTorch {cuda_metrics["torch_version"]} · CUDA {cuda_metrics["cuda_version"]}。',
                  f'GPU 分类器训练 {cuda_metrics["epochs"]} epoch / 折，完成全部五折及全量最终训练。']
    (output / 'training_report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps({'selected': winner.name, 'comparison': comparison}, indent=2))


if __name__ == '__main__':
    main()
