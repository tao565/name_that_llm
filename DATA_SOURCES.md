# 数据来源与验证范围

本地模型使用 **prvsiyan (2026), prvsiyan's Extended Name That LLM Dataset**，Kaggle，许可 **CC BY 4.0**。

来源：https://www.kaggle.com/datasets/prvsiyan/prvsiyans-extended-name-that-llm-dataset

使用 `passages_clean.csv` 的 `split=new`：4,158 条回答、231 道独立题目、每题 18 个候选模型各一条。根据作者数据卡，这些是通过对应模型 API 收集的模型回答，并记录了请求与实际返回的模型身份。项目没有自行调用收费 API。

不使用官方题目重建、`train_regen`、旧代理数据和不完整样本组。训练输入仅使用 `text`，不使用来源模型 ID、API 路由、采集时间等标签泄漏字段。每折的训练和验证 `prompt_id` 完全隔离，TF-IDF 在当前训练折内拟合。

原始作者说明保留在本机 `data/external/prvsiyan/README.md`。原始和处理后文件的 SHA256 记录在 `data/public_train/provenance.json` 和每次训练的 `metrics.json` 中。

数据由候选模型生成，但不同于此前为检查流程而编造的两类 `synthetic_*` 小样本。此处五折成绩仅反映该公开额外语料，**不是 Kaggle 官方测试成绩，也没有完成官方提交**。在相同五折上比较并选择模型，因此选择后的成绩属于开发交叉验证成绩，不是独立留出集成绩。

参考实现：Martyna Plomecka, [Starter Notebook for Name That LLM Competition](https://www.kaggle.com/code/martynaplomecka/starter-notebook-for-name-that-llm-competition)，原始公开 notebook 留存于 `reference/starter.ipynb`。
