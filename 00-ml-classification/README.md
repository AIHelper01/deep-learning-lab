# 机器学习 · 分类问题

中文课程 · **本课的中文课件是母本** · [English mirror](../english/00-ml-classification/README.md) · [中文总览](../README.zh-CN.md)

经典机器学习入门课。一本 Notebook 走完一个完整项目，与其余课程共用仓库根 `uv sync` 出来的同一个内核：
数据准备、EDA、预处理、特征工程，六种经典分类器 + XGBoost/LightGBM 对比、GridSearchCV 超参寻优、
pickle/joblib/ONNX 模型保存，直到可复用的 Pipeline 工作流。

## 从 Notebook 开始

[01 泰坦尼克号生存预测](notebooks/01_Titanic-Case.ipynb)是二分类案例，预测乘客生存与否。Notebook 保留了真实运行的「预期输出」，包括指标和 `assets/` 中的配图。

- [数据准备](data/README.md) · [运行产物](outputs/README.md) · [参考图片](assets/README.md)

## 运行

从仓库根目录执行，或用 PowerShell 启动器打开 Notebook。

```bash
uv run python english/scripts/execute_and_save.py --group ml --language zh-CN
uv run python scripts/embed_expected_outputs.py --module 00-ml-classification
```

```powershell
./start-notebooks.ps1 -Language zh-CN -Module ml
```

## 改课件

**只改这一侧**，然后按序刷新英文镜像（否则 `check_parity.py` 会报单元数不对齐）：

```bash
uv run python scripts/build_english_course.py --force   # 中文 -> 英文派生
uv run python english/scripts/execute_and_save.py --group ml --language en
uv run python scripts/embed_expected_outputs.py --module 00-ml-classification
```

新增中文单元或中文注释行时，`scripts/titanic_en.py` 的译文表必须同步补上，否则派生直接报错，
不会留下过期英文。两侧各自的「预期输出」由执行 + 内嵌脚本按语言重新生成。
