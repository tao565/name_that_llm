# Name That LLM 本地识别项目

输入一段英文 AI 回答，识别它最可能来自 18 个候选模型中的哪一个。项目包含真实语料训练、按题目分组的五折验证、GPU 分类器、本地浏览器界面和官方数据提交文件生成入口。

## 初版说明：训练了什么、提交什么

本项目训练的是一个 **18 分类的文本来源识别器**，不是训练或微调这 18 个大语言模型。输入是回答文本，训练标签是生成它的模型名称。词语和字符 TF-IDF 把文本变为数值特征，分类器学习用词、字符组合等统计差异，再输出最可能的来源。训练的目的就是让分类器从有标签的例子学会识别未知回答。

RTX 5060 Laptop 8GB 已完成这版小型线性分类器的五折验证和全量最终训练；GPU 完整运行约 191 秒。它只有最多 60,000 个文本特征到 18 个类别的线性映射，因此不需要大模型训练的显存和时间。30.07% 是公开额外语料上的五折平均平衡准确率，18 类均匀随机猜测的期望约为 5.56%；当前仍是基线，不能据此推断官方隐藏测试成绩。

这 18 个名称是比赛规定的输出标签，按官方列表分为：

| 提供方 | 模型标签 |
|---|---|
| OpenAI | `gpt-5.5`、`gpt-5.6-luna`、`gpt-5.6-sol`、`gpt-5.6-terra`、`gpt-6-astra` |
| Google | `gemini-3.1-pro-preview`、`gemini-3.6-flash`、`gemini-3.7-flash`、`gemini-3.8-flash` |
| Anthropic | `claude-fable-5`、`claude-opus-4-6`、`claude-opus-4-8`、`claude-opus-5`、`claude-sonnet-5` |
| Qwen | `qwen3.8-max` |
| ZAI | `glm-5.3`、`glm-5.3-flash` |
| Moonshot AI | `kimi-k3` |

正式参赛提交的是 **Kaggle Notebook 版本**：挂载比赛数据及需要的模型/代码资源，关闭互联网，在运行中读取 `/kaggle/input/competitions/name-that-llm/test.csv`，生成 `/kaggle/working/submission.parquet`，包含 `id`、`model` 两列，每个测试 ID 恰好一行。官方会用完整隐藏测试集重跑 Notebook；交互模式的一条示例不能当作完整测试集。不要提交 GitHub 地址、网页或本地 `baseline.joblib` 代替 Notebook。具体以[官方比赛说明](https://www.kaggle.com/competitions/name-that-llm/overview/description)为准。

当前版本已有本地预测和文件生成入口，尚未完成可正式参赛的 Kaggle Notebook 集成、隐藏测试重跑或官方评分。后续需获取官方授权数据，验证其标签与输入格式，再把训练/推理流程适配到 Kaggle 离线环境。

仓库包含代码、依赖、界面和 [初版训练报告](reports/initial_training_report.md)，不包含本机虚拟环境、原始数据、模型权重和浏览器缓存。克隆后需按下方步骤准备数据和重新训练。训练对比与本次复核结果保存在 `reports/`，便于在 GitHub 查看。

## 查看效果

双击 `start_demo.cmd`，然后在浏览器打开 **http://127.0.0.1:7862**。如果服务已经启动，直接打开地址即可。

界面显示已训练模型的验证成绩、数据规模和前五个候选结果，可以点击“填入示例”体验。结果分数用于排名，未经概率校准。文本只在本机处理。模型在英文短回答上训练，对中文、纯代码、人工文本的表现未经验证。

## 已完成的训练

自行获取公开许可的 18 模型回答语料：**4,158 条回答、231 道题目**，选用每题覆盖全部 18 模型的新题目样本。原始作者为 prvsiyan，CC BY 4.0，完整归属与选择条件见 [DATA_SOURCES.md](DATA_SOURCES.md)。这些是对应 API 模型真实生成的回答，不是用来检查流程的两类合成样例。

每次运行的真实成绩保存在 `outputs/public_*/metrics.json`，不同训练器对比见 `outputs/comparison.json`。`select_model.py` 按同样五折的平均平衡准确率选择当前界面使用的模型，结果写入 `outputs/metrics.json`。

可读训练报告见 `outputs/training_report.md`。本机依赖版本已锁定在 `requirements-lock.txt`；基本安装使用 `requirements.txt` 和 `requirements-gpu.txt`，完整复现可使用锁文件。

本次实测结果：

| 训练器 | 五折平衡准确率 | 完整运行耗时 |
|---|---:|---:|
| RTX 5060 CUDA 线性分类器（当前模型） | 30.07% | 191 秒 |
| CPU 逻辑回归 | 29.80% | 155 秒 |
| CPU 线性 SVM | 27.83% | 105 秒 |

CUDA 环境已实测可用：RTX 5060 Laptop GPU 8GB、PyTorch 2.7.1+cu128、CUDA 12.8。所有候选完成五折和全量训练。GPU 版本只略高于 CPU，差异未做统计显著性检验。最终模型的本机单条 API 预测约 24 毫秒（示例测量）。

**这些是公开额外语料上的开发交叉验证成绩，不是 Kaggle 官方成绩。** 官方训练集仍需 Kaggle 授权；未自动报名、上传或提交比赛。没有官方 test 时不会伪造提交结果。

## 重新训练

在项目目录的 PowerShell 中运行：

```powershell
# 使用现有虚拟环境；新环境先安装依赖
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-gpu.txt

# 重新下载/准备公开语料（已有文件将复用）
.\run.ps1 prepare
# GPU 五折训练，再在全部样本训练；完成后自动选择已完成候选中的最佳模型
.\run.ps1 train -Backend cuda
# CPU 逻辑回归 / 线性 SVM 对照
.\run.ps1 train -Backend cpu
.\run.ps1 train -Backend svm
# 本地界面
.\run.ps1 demo
```

RTX 5060 使用 CUDA 12.8 版 PyTorch。若网络使大文件下载反复截断，可以执行 `.\.venv\Scripts\python.exe fetch_torch.py`，按块续传并校验官方 SHA256，通过后再安装 `data/wheels/torch-2.7.1+cu128-cp312-cp312-win_amd64.whl`。下载器固定针对本项目 Windows/Python 3.12 环境。

训练特征是词语和字符 TF-IDF。GPU 训练器为小型线性 softmax 分类器，默认 30 epoch、batch size 64；每批单独转入 GPU，适合 8GB 显存。特征提取仍在 CPU。每折独立拟合词表，训练和验证 prompt_id 严格隔离。所有候选使用相同五折；模型比较后的成绩不是独立测试成绩。

## 目录和输出

| 路径 | 内容 |
|---|---|
| `prepare_public_data.py` | 公开语料下载、清理、来源与哈希记录 |
| `train.py` | 五折验证、最终训练、可选测试集预测 |
| `gpu_model.py` / `linear_model.py` | CUDA 分类器 / SVM 分类器 |
| `select_model.py` | 比较已完成候选并发布本地模型 |
| `app.py` / `web/index.html` | 本机识别接口和中文界面 |
| `predict.py` | 命令行单条识别或 CSV/parquet 批量预测 |
| `verify_project.py` / `browser_check.mjs` | 验证指标与接口 / 实际浏览器交互检查 |
| `data/public_train/` | 处理后的公开训练数据及来源信息 |
| `outputs/public_cpu/`、`outputs/public_svm/`、`outputs/public_cuda/` | 各候选的模型、折外预测和完整指标 |
| `outputs/baseline.joblib` / `outputs/metrics.json` | 当前使用的模型与指标，界面自动重新加载 |
| `reference/starter.ipynb` | 原始公开 starter notebook，仅作参考 |

五折指标包含平均平衡准确率、标准差、普通准确率和每个模型的 precision/recall/F1。`validation_predictions.csv` 保存折外预测，便于检查薄弱类别。数据和模型均已被 gitignore 排除。

## 接入官方比赛数据

从 [比赛 Data 页面](https://www.kaggle.com/competitions/name-that-llm/data) 获取授权文件，放在 `data/train.csv`、`data/test.csv`（也支持同名 parquet）。也可以配置 Kaggle 官方 API 凭据后运行 `run.ps1 download`。此后 `run.ps1 train` 将优先使用官方数据，并生成 `outputs/submission.parquet` 和 CSV 预览，保留测试 ID 和行顺序。

这是代码比赛，正式评分需要在 Kaggle Notebook 的隐藏测试集重跑中生成 `submission.parquet`；本地示例 test 的预测不等于正式提交。参考 [官方介绍](https://www.kaggle.com/competitions/name-that-llm/overview/description) 和 [Martyna Plomecka 的教程](https://www.kaggle.com/code/martynaplomecka/starter-notebook-for-name-that-llm-competition)。

## Original project introduction

# name_that_llm
Ask different language models the same question, and no two answers read quite the same. Even in a single short paragraph, every model leaves subtle clues in its word choice, tone, and sentence structure.We will sharpen methods for AI provenance and benchmark auditing.
