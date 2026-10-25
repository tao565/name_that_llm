# 本地训练结果

当前模型：`public_cuda`。

公开语料：4,158 条回答，231 道题目，18 类模型。

| 候选 | 五折平衡准确率 | 标准差 | 训练与验证耗时 |
|---|---:|---:|---:|
| public_cpu | 29.80% | 1.10% | 155 秒 |
| public_svm | 27.83% | 0.32% | 105 秒 |
| public_cuda | 30.07% | 0.67% | 191 秒 |

验证方式：五折 GroupKFold，按 prompt_id 隔离，各折独立拟合词表。选择模型使用了同样五折，因此这里是开发交叉验证成绩，不是独立测试成绩。

来源：[prvsiyan, Extended Name That LLM Dataset](https://www.kaggle.com/datasets/prvsiyan/prvsiyans-extended-name-that-llm-dataset)，CC BY 4.0，仅使用新题目的完整样本组。

**不是 Kaggle 官方测试成绩，尚未提交比赛。** 当前主要适用于英文模型回答。

## 已选模型各类别召回率

| 模型 | 召回率 |
|---|---:|
| claude-fable-5 | 6.1% |
| claude-opus-4-6 | 36.8% |
| claude-opus-4-8 | 19.5% |
| claude-opus-5 | 41.6% |
| claude-sonnet-5 | 39.0% |
| gemini-3.1-pro-preview | 65.8% |
| gemini-3.6-flash | 32.9% |
| gemini-3.7-flash | 18.6% |
| gemini-3.8-flash | 36.4% |
| glm-5.3 | 16.5% |
| glm-5.3-flash | 29.0% |
| gpt-5.5 | 41.1% |
| gpt-5.6-luna | 30.7% |
| gpt-5.6-sol | 16.9% |
| gpt-5.6-terra | 19.5% |
| gpt-6-astra | 43.7% |
| kimi-k3 | 6.9% |
| qwen3.8-max | 40.3% |

## 显卡环境

NVIDIA GeForce RTX 5060 Laptop GPU · PyTorch 2.7.1+cu128 · CUDA 12.8。
GPU 分类器训练 30 epoch / 折，完成全部五折及全量最终训练。
