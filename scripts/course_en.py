#!/usr/bin/env python3
# 集中维护英文课的文案转换，让同一个术语在不同单元里用法一致。
"""中文母本 -> 英文镜像的译文表（`scripts/build_chinese_course.py` 的数据文件）。

课程方向：仓库根的中文课件是母本，`english/` 的视觉与 NLP 镜像由本表的译文派生。
键是中文母本里的精确原文（Markdown 取单元首行、代码取去掉缩进后的整行）；
母本一改而本表没跟上，构建直接报错，不会静默留下过期英文；本表里没用上的条目同样报错。

- `BOOT_BLOCK`：中文课程引导单元 -> 英文课程引导单元（整元替换）。
- `FONT_BLOCK_LINES`：中文课件注入的字体三行；英文侧删除，命中一次即算使用。
- `MD_EN` / `MD_EN_BY_FILE`：含中文的 Markdown 单元 -> 英文原文（整元译文）。
- `LINE_EN` / `LINE_EN_BY_FILE`：母本与英文行不一致的代码行 -> 英文行（保留缩进）。
  同一中文行在不同课程里译法不同时（如训练日志行），文件级表优先。
- `BLOCKS_EN_BY_FILE`：行数不同的结构性单元（数据集/类别名语言不同），整元精确替换。

用 `uv run python scripts/build_chinese_course.py --check` 校验；不加参数则同步英文镜像。
"""

BOOT_BLOCK = {
    "from pathlib import Path\nimport os\nimport sys\n\n# 不依赖当前工作目录，向上找到中文课程根目录。\nstart = Path.cwd().resolve()\nCOURSE = next((p for p in [start, *start.parents]\n               if (p / \"CHINESE_COURSE_ROOT\").is_file()), None)\nif COURSE is None:\n    raise RuntimeError(\"请在项目根目录（中文课程）中启动 Jupyter。\")\nENGLISH = COURSE / \"english\"\n# 中文专用模块在仓库根 common/，与英文课程共享的数据与检测模块在 english/common。\nsys.path.insert(0, str(ENGLISH / \"common\"))\nsys.path.insert(0, str(COURSE / \"common\"))\n# 模型权重缓存与英文课程共用一份，避免同一份权重重复下载。\nos.environ.setdefault(\"HF_HOME\", str(COURSE / \"data\" / \"huggingface\"))\nos.environ.setdefault(\"TORCH_HOME\", str(ENGLISH / \"data\" / \"torch-cache\"))": "from pathlib import Path\nimport os\nimport sys\n\n# Find the English course root without relying on a specific working directory.\nstart = Path.cwd().resolve()\nCOURSE = next((p for p in [start, *start.parents]\n               if (p / \"COURSE_ROOT\").is_file()), None)\nif COURSE is None and (start / \"english\" / \"COURSE_ROOT\").is_file():\n    COURSE = start / \"english\"\nif COURSE is None:\n    raise RuntimeError(\"Start Jupyter inside the project or the english directory.\")\nsys.path.insert(0, str(COURSE / \"common\"))\nos.environ.setdefault(\"HF_HOME\", str(COURSE.parent / \"data\" / \"huggingface\"))\nos.environ.setdefault(\"TORCH_HOME\", str(COURSE / \"data\" / \"torch-cache\"))",
}

FONT_BLOCK_LINES = [
    "from course_zh import setup_chinese_fonts",
    "setup_chinese_fonts(plt)",
    "print(\"图表中文字体：\", setup_chinese_fonts(plt))",
]

MD_EN = {
    '### 8.1 测试集整体表现': '### 8.1 Overall test performance\n\nReload the best weights. Check the total, correct and incorrect counts against accuracy.',
    '### 8.2 怎样读混淆矩阵': '### 8.2 Read the confusion matrix\n\nPick a true class on the left and read across its row. Green diagonal cells count correct predictions. Red cells count errors. Blanks mean zero. Each color has its own scale, so compare the numbers. Recall is the diagonal count divided by the row total. A dash means no samples.',
    '### 8.3 各类别识别表现': '### 8.3 Per-class performance\n\nPrecision asks how many predictions of a class were correct. Recall asks how many actual examples were found. F1 is their harmonic mean.',
    '### 8.4 最常见的五种错判': '### 8.4 Top five error pairs\n\nRank errors by count. Arrows point from true to predicted class. The reverse direction counts separately.',
    '### 8.5 高置信度错判样本': '### 8.5 High-confidence errors\n\nUndo normalization and inspect up to six mistakes. Confidence is the score for the predicted class. Even high scores can be wrong.',
    '### 8.6 结果分析与改进方向': '### 8.6 Interpret results and plan improvements\n\nCounts depend on class size. The most frequent error may come from a class other than the one with lowest recall. Use validation data for changes and reserve independent test data for final evaluation.',
    '### 10.1 批量图片推理': '### 10.1 Predict a folder of images\n\nBy default, export six held-out test images as PNGs. Set `IMAGE_DIR` to use your own directory. Sort files by name, process up to 32 at a time, and write `batch_predictions.csv`. Confidence is the model softmax score. Use labeled test data to measure accuracy.\n\nEach page shows up to six images. Compare the test label with the prediction and confidence from the same batch. Red borders and text mark errors. For your own images, map filenames to class names in `LABELS_BY_FILE`. Missing labels appear as unknown and are not scored. Pages are saved as `batch_predictions_01.png`, `batch_predictions_02.png`, and so on.',
    '本课的「预期输出」来自同一次本地课堂默认参数实跑。': 'The expected outputs come from a single local run with classroom defaults.',
    '## 10. 单张图片推理': '## 10. Predict one image\n\nPredict a labeled test tensor first. Then export its original pixels to a PNG and use the reloaded model to read the file back, preprocess it, and predict its label. Change `IMAGE_PATH` to try your own file. The left panel shows the original image. The bars on the right follow the model class order. The tallest bar gives the predicted class and its probability.',
    '# 图像分类训练工作台：MNIST': '# Image Classification Training Studio: MNIST\n\nRun this standalone LeNet experiment from a fresh kernel. Follow batch progress and compare the training and validation curves in the dashboard. This notebook writes its own run artifacts.',
    '## 13. 训练面板与可选继续训练': '## 13. Dashboard and optional continued training\n\nThe dashboard shows loss, accuracy, and the best validation epoch. Set `COURSE_DASHBOARD_TRAINING=1` before starting the kernel to continue from a copy of the best model. The extra run selects its own checkpoint using validation accuracy.',
    "## 1. 项目设定与依赖导入": "## 1. Project setup and imports\n\nLocate the course root, then set the random seed, device, and experiment output paths. The classroom defaults match the recorded setup. Smoke mode checks the workflow.",
    "## 2. 数据准备": "## 2. Data preparation\n\nUse training data to update weights, validation data to select a checkpoint, and the held-out test set for final evaluation.\n\nThe validation split comes from the official training set with a fixed seed. The classroom run uses fixed subsets, so evaluate the full dataset separately.",
    "## 2. 数据准备：构造自定义图像文件夹": "## 2. Data preparation with custom image folders\n\nExport MNIST into `train/class`, `validation/class`, and `test/class` folders and save CSV indexes. ImageFolder sorts folder names. Each class must have the same index across the three splits.\n\nThis lesson uses handwritten digits to demonstrate folder-based loading and classification. When using your own images, split by author or collection source first.",
    "## 3. 图像 EDA": "## 3. Explore the images\n\nInspect classes, image orientation, and batch shape before training. Grayscale images have one channel and RGB images have three.",
    "## 4. LeNet-5 模型结构": "## 4. LeNet-5 architecture\n\nConvolutions extract local features and pooling reduces spatial resolution. The classifier turns the flattened features into class logits. CrossEntropyLoss takes logits directly. Apply softmax when displaying prediction probabilities.",
    "## 4. ResNet18 迁移学习": "## 4. ResNet18 transfer learning\n\nLoad the pretrained backbone, freeze its parameters, and replace the classification head with a ten-class head for CIFAR-10. Smoke mode uses random weights to test the workflow.\n\nResidual shortcuts add the input features back to the convolutional block output. Inputs are resized to 224×224 and normalized with the ImageNet statistics.",
    "### 4.1 用一次前向传播检查维度": "### 4.1 Check dimensions with a forward pass\n\nUse two preprocessed images and inspect the shape at key layers. Disable gradients and temporarily switch to evaluation mode so the check does not affect training.",
    "## 5. 训练循环": "## 5. Training loop\n\nEach training batch clears gradients, runs the forward pass, computes loss, backpropagates, and updates weights. Validation computes loss and accuracy. With ResNet, the frozen backbone keeps its BatchNorm statistics fixed.\n\nFollow one batch. Inputs have shape [batch, channels, height, width]. Each output row represents one image and each column a class. Compute the loss against the labels and backpropagate to update trainable weights. Disable gradients during validation.",
    "## 6. 训练模型并保存最佳检查点": "## 6. Train and save the best checkpoint\n\nRecord training and validation metrics each epoch and select the weights with the best validation accuracy. Keep the test set for Section 8.\n\nCompare training loss and validation accuracy after each epoch. Replace best_model.pt only when validation accuracy improves. If training loss falls while validation performance worsens, check for overfitting.",
    "## 7. 可视化训练过程": "## 7. Visualize training\n\nPlot training and validation loss and accuracy side by side. Look for divergence between the curves and check whether validation accuracy keeps improving.",
    "## 8. 评估模型：留出测试集与混淆矩阵": "## 8. Evaluate on the held-out test set\n\nReload the best checkpoint and evaluate it on the test set. The confusion matrix uses true classes as rows and predicted classes as columns. Diagonal cells count correct predictions.",
    "## 9. 保存、加载与部署": "## 9. Save, load, and prepare for deployment\n\nThe checkpoint stores weights. Inference also requires the same architecture, preprocessing, and class order. Reload the weights into a separate model on the selected device and write the inference settings.\n\nRead the weights into memory, move the model to the selected device and call eval(). Use the same preprocessing for one image and a batch. Copy probabilities back to the CPU before plotting with NumPy.",
    "## 11. 实验扩展建议": "## 11. Extend the experiment\n\n- Keep the random seed and data split fixed. Change one variable, such as learning rate or batch size.\n- Compare training and validation curves, then inspect the two classes that are most often confused.\n- Before switching datasets, verify the class mapping and split by source so related images stay out of both training and test sets.",
    "## 12. 项目总结": "## 12. Project summary\n\nThe workflow covers splitting and inspecting images, checking model dimensions, selecting weights with validation data, and evaluating on the test set. Keep the preprocessing and class list with the checkpoint when reusing the model.",
    "## 13. 附录：训练面板与可选继续训练": "## 13. Appendix: Training dashboard and optional continued training\n\nThe dashboard shows loss, accuracy, and the best validation epoch for this run. Set `COURSE_DASHBOARD_TRAINING` to `1` to copy the best model and continue training with batch progress. The appendix selects its own checkpoint using validation accuracy and leaves the main model intact.",
    "本 Notebook 的正文与补充单元（4.1 前向维度检查、8.1 错分样本、9 重新加载与推理设置、13 训练面板）出自同一次课堂默认参数实跑，「预期输出」逐字摘录自这一次执行。": "The main body and the added diagnostics (4.1 forward-pass shapes, 8.1 misclassified images, 9 reload and inference settings, 13 training dashboard) come from one classroom-defaults run; the expected-output cells quote that single run verbatim.",
    "# LeNet：手写数字识别": "# LeNet: handwritten digit classification\n\n**Learning outcomes:** prepare a reproducible dataset, inspect tensor shapes,\ntrain a classifier, select a checkpoint using validation data, and evaluate on\na separate test set. All class names and plots in this edition are in English.\n\nRun cells from top to bottom. The first dataset/model download requires internet.\nCPU mode works; set `COURSE_SMOKE=1` before starting the kernel for a short pipeline check.\nA smoke-test score is not a measure of model quality.",
    "# LeNet：CIFAR-10 图像分类": "# LeNet: CIFAR-10 image classification\n\n**Learning outcomes:** prepare a reproducible dataset, inspect tensor shapes,\ntrain a classifier, select a checkpoint using validation data, and evaluate on\na separate test set. All class names and plots in this edition are in English.\n\nRun cells from top to bottom. The first dataset/model download requires internet.\nCPU mode works; set `COURSE_SMOKE=1` before starting the kernel for a short pipeline check.\nA smoke-test score is not a measure of model quality.",
    "# ResNet18：在 CIFAR-10 上做迁移学习": "# ResNet18: transfer learning on CIFAR-10\n\n**Learning outcomes:** prepare a reproducible dataset, inspect tensor shapes,\ntrain a classifier, select a checkpoint using validation data, and evaluate on\na separate test set. All class names and plots in this edition are in English.\n\nRun cells from top to bottom. The first dataset/model download requires internet.\nCPU mode works; set `COURSE_SMOKE=1` before starting the kernel for a short pipeline check.\nA smoke-test score is not a measure of model quality.",
    "# 用 ImageFolder 做自定义手写数字分类": "# Custom digit classification with ImageFolder\n\n**Learning outcomes:** prepare a reproducible dataset, inspect tensor shapes,\ntrain a classifier, select a checkpoint using validation data, and evaluate on\na separate test set. All class names and plots in this edition are in English.\n\nRun cells from top to bottom. The first dataset/model download requires internet.\nCPU mode works; set `COURSE_SMOKE=1` before starting the kernel for a short pipeline check.\nA smoke-test score is not a measure of model quality.",
    "# 自然语言处理：中文入门": "# Natural Language Processing: an English-language introduction\n\n**Learning outcomes:** distinguish NLP tasks, explain tokenization and ambiguity,\nand define a binary sentiment-classification experiment.\n\n| Task | English example | Output |\n|---|---|---|\n| Sentiment analysis | \"The film was surprisingly good.\" | positive |\n| Named-entity recognition | \"Alex visited London.\" | person, location |\n| Semantic similarity | \"A lovely film\" / \"An excellent movie\" | similarity score |\n| Question answering | \"Who directed the film?\" | an answer span |\n| Text generation | \"Write a short review.\" | generated text |",
    "## 语言为什么难": "## Why language is difficult\n\n\"Not bad\" is not the same as \"bad\". \"Great, another delay\" may be sarcastic.\n\"The bank is closed\" needs context. Word order, negation, domain, and document\nlength all affect meaning. Positive and negative are dataset labels, not a\ncomplete description of every real review; mixed and neutral cases still exist.\n\nEnglish words are separated by spaces much of the time, but contractions,\npunctuation, and names still need a tokenization policy. This course preserves\napostrophes and negation using a small regular-expression tokenizer. Production\ntransformer models use their own subword tokenizer instead.",
    "## 本课程的实验": "## Our experiment\n\nWe use the [Stanford IMDb movie-review dataset](https://ai.stanford.edu/~amaas/data/sentiment/).\nLabels are `negative=0` and `positive=1`. A validation split is drawn from the\nofficial training data; the official test split is reserved for final evaluation.\nThe preparation code filters reviews containing CJK characters and removes exact\nduplicate text across splits, so prepared counts can differ from published counts.\n\nVocabulary construction and Word2Vec fitting use training text only. Validation\nand test words outside that vocabulary map to an unknown token. A pretrained\nsentiment model is an optional separate comparison, not the LSTM being trained.\n\n**Discuss:** How would you label a mixed review? Why should a negation word remain\nin the input? Why is accuracy on a tiny classroom subset not a benchmark result?",
    "# 词向量：从中文词到向量": "# Word embeddings: from English words to vectors\n\n**Learning outcomes:** compare one-hot vectors and dense embeddings, train Skip-gram\nvectors using training reviews only, and compute word/sentence similarity.\n\nOne-hot vectors identify words but do not express similarity. Word2Vec learns from\nnearby words: CBOW predicts a center word from context; Skip-gram predicts context\nfrom a center word. Similar context can make antonyms close, so cosine similarity\nis not a sentiment classifier. Small training subsets give unstable neighbors.",
    "## 1. 用训练集评论训练 Word2Vec": "## 1. Train Word2Vec on training reviews\n\nTokenize the training reviews and count words. Learn vectors from context, then inspect vocabulary size and vector width. Word2Vec trains on CPU. The next step looks up vectors on the selected framework device.",
    "## 2. 把向量装进框架的嵌入层": "## 2. Load vectors into the framework's embedding layer\n\nThe row index is the token ID. We copy the learned vectors and freeze them for this\ndemonstration. In a downstream classifier you can choose to fine-tune them.",
    "## 3. 探索词与句子的相似度": "## 3. Explore word and sentence similarity",
    "## 4. 可视化一个投影": "## 4. Visualize a projection\n\nThis two-dimensional PCA projection is a lossy view of the embedding space.\nNearby points on the chart do not prove semantic equivalence.",
    "# 用双向 LSTM 做中文电影评论情感分类": "# English movie-review sentiment classification with a bidirectional LSTM\n\n**Learning outcomes:** build a vocabulary from training data, encode and pad reviews,\ntrain an order-sensitive model, select a validation checkpoint, and predict English labels.\n\nThis lesson uses IMDb movie reviews instead of Chinese hotel reviews. It uses an\nEnglish tokenizer rather than Chinese word segmentation. Both framework editions\nshare the same prepared data and label mapping, but have separate environments and outputs.",
    "## 1. 构建不泄漏测试信息的词表": "## 1. Build a vocabulary without test leakage\n\n`<pad>` is ID 0; `<unk>` is ID 1. Truncate very long reviews for the classroom\nexperiment and track true lengths. The vocabulary is fitted on training text only.\nDo not remove \"not\" or other negation words as stopwords.",
    "## 2. 定义模型与训练步骤": "## 2. Define the model and training step\n\nEmbedding maps IDs to vectors. A bidirectional LSTM summarizes the review in both\ndirections. Concatenated final states feed a two-class linear layer. Sequence lengths\nare passed to the recurrent computation so padding does not contaminate final states.\nGradient clipping limits unusually large updates.",
    "## 3. 训练并按验证准确率挑选检查点": "## 3. Train and select by validation accuracy\n\nUse token IDs and valid sequence lengths to compute two class scores per review. Compute cross-entropy, clear stale gradients, backpropagate and update the weights. Compare validation accuracy after each epoch and retain the best checkpoint.",
    "## 4. 重新加载并在留出测试集上评估": "## 4. Reload and evaluate on held-out test reviews\n\nRestore the best weights and switch to evaluation mode. Check the sample count and held-out accuracy. Test labels are used only for scoring.",
    "## 5. 预测新的中文评论": "## 5. Predict new English reviews\n\nTokenize a new review, map words with the training vocabulary, then pad or truncate. Softmax gives negative and positive probabilities in that order. Select the larger one and compare the single prediction with the first batch row.",
    "# 可选：一个已经微调好的中文情感模型": "# Optional: an already fine-tuned English sentiment model\n\nUse the PyTorch environment. This checkpoint was fine-tuned on SST-2; it is not an\nuntrained classification head attached to a base language model. Its scores cannot\nbe substituted for the IMDb LSTM experiment. The first run downloads model files.",
    "## 讨论": "## Discuss\n\nWhat happens to a review longer than the model limit? How do movie-review and SST-2\nexamples differ? Why can a high confidence score still be wrong?\n\n[Model card and provenance](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english).",
}

MD_EN_BY_FILE = {
}

LINE_EN = {
    'digits = list("零一二三四五六七八九")': 'digits = "zero one two three four five six seven eight nine".split()',
    'print(f"测试图片 {total} 张  |  正确 {correct}  |  错误 {errors}  |  准确率 {correct / total:.2%}")': 'print(f"Test images: {total}  |  Correct: {correct}  |  Errors: {errors}  |  Accuracy: {correct / total:.2%}")',
    'ax.set_xticks([*range(n), n + .25], names + ["召回率"])': 'ax.set_xticks([*range(n), n + .25], names + ["Recall"])',
    'ax.set_xlabel("预测类别")': 'ax.set_xlabel("Predicted class")',
    'ax.set_ylabel("真实类别")': 'ax.set_ylabel("True class")',
    'ax.set_title("测试集混淆矩阵    绿色 = 正确    红色 = 错误    空白 = 0", pad=15)': 'ax.set_title("Test confusion matrix    Green = correct    Red = error    Blank = 0", pad=15)',
    'print(f"真实类别为 {names[i]} 的 {row_counts[i]} 张图中，{confusion[i,i]} 张预测正确，{confusion[i,j]} 张被误判为 {names[j]}。")': 'print(f"Of {row_counts[i]} images of {names[i]}, {confusion[i,i]} were correct and {confusion[i,j]} were mistaken for {names[j]}.")',
    'print("本次测试没有错判。")': 'print("No errors on this test set.")',
    'ax.set_title("最常见的错判（真实类别 → 预测类别）及张数")': 'ax.set_title("Most frequent errors (true → predicted), by image count")',
    'ax.set_title(f"真实：{names[true]}   预测：{names[pred]}\\n置信度：{score:.2%}", color="#b62332")': 'ax.set_title(f"True: {names[true]}   Pred: {names[pred]}\\nConfidence: {score:.2%}", color="#b62332")',
    'print(f"共 {errors} 张错判，按置信度从高到低展示前 {len(mistakes)} 张。")': 'print(f"Showing the {len(mistakes)} highest-confidence errors out of {errors}.")',
    'print(f"最低召回率：{names[weakest]}，{confusion[weakest,weakest]}/{support[weakest]} = {recall[weakest]:.1%}。")': 'print(f"Lowest recall: {names[weakest]}, {confusion[weakest,weakest]}/{support[weakest]} = {recall[weakest]:.1%}.")',
    'print(f"对比训练集中 {names[i]} 和 {names[j]} 的样本，检查标签和相似特征。在验证集上比较改进前后的召回率。")': 'print(f"Compare training examples of {names[i]} and {names[j]}. Check labels and shared features. Compare recall on validation data before and after changes.")',
    'print("本次测试全部正确。可用更多独立样本检查泛化能力。")': 'print("All predictions were correct. Check generalization with more independent samples.")',
    'truth = actual if actual is not None else "未知"': 'truth = actual if actual is not None else "unknown"',
    'status = "错判 · " if wrong else ""': 'status = "Error · " if wrong else ""',
    'ax.set_title(f"{status}真实类别：{truth}\\n预测类别：{predicted}  |  置信度：{score:.2%}",': 'ax.set_title(f"{status}True: {truth}\\nPred: {predicted}  |  Confidence: {score:.2%}",',
    'print(f"预测类别：{label}")': 'print(f"Prediction: {label}")',
    'print(f"置信度：{confidence:.4f}")': 'print(f"Confidence: {confidence:.4f}")',
    'print("各类别概率：", scores.numpy().round(4))': 'print("Probabilities:", scores.numpy().round(4))',
    'left.set_title("输入图像")': 'left.set_title("Input image")',
    'right.set_title(f"预测：{label}，置信度：{confidence:.2%}")': 'right.set_title(f"Pred: {label}, conf: {confidence:.2%}")',
    'right.set_ylabel("概率")': 'right.set_ylabel("Probability")',
    'raise FileNotFoundError(f"未找到图片：{image_path}")': 'raise FileNotFoundError(f"Image not found: {image_path}")',
    'raise ValueError("指定目录中没有支持的图像文件。")': 'raise ValueError("The selected directory contains no supported image files.")',
    'print(f"批量推理：{len(rows)} 张 | 结果：{csv_path.name}")': 'print(f"Batch inference: {len(rows)} images | results: {csv_path.name}")',
    'print(f"训练配置：种子={SEED}，轮次={EPOCHS}，批大小={BATCH_SIZE}")': 'print(f"Training configuration: seed={SEED}, epochs={EPOCHS}, batch size={BATCH_SIZE}")',
    'print(f"最佳验证准确率：{best_accuracy:.3f} | 权重：{checkpoint.name}")': 'print(f"Best validation accuracy: {best_accuracy:.3f} | weights: {checkpoint.name}")',
    'print("测试集分类报告（类别、精确率、召回率、F1、样本数）")': 'print("Test classification report (class, precision, recall, F1, support)")',
    'print(f"平均 F1（宏平均）：{metrics[\'macro_f1\']:.3f} | 指标：metrics.json")': 'print(f"Macro F1: {metrics[\'macro_f1\']:.3f} | metrics: metrics.json")',
    'print(f"输入文件：{IMAGE_PATH.name}")': 'print(f"Input file: {IMAGE_PATH.name}")',
    'batches = tqdm(train_loader, desc=f"训练 {epoch + 1}/{EPOCHS}", mininterval=0.2)': 'batches = tqdm(train_loader, desc=f"Training {epoch + 1}/{EPOCHS}", mininterval=0.2)',
    "print(f\"已在 {DEVICE} 加载 {checkpoint.name}；类别数：{len(CLASS_NAMES)}\")": "print(f\"Loaded {checkpoint.name} on {DEVICE}. Classes: {len(CLASS_NAMES)}\")",
    "print(\"推理配置：inference_settings.json\")": "print(\"Inference settings: inference_settings.json\")",
    "print(f\"文件预测：{label} | 置信度：{confidence:.3f}\")": "print(f\"File prediction: {label} | confidence: {confidence:.3f}\")",
    "batches = tqdm(train_loader, desc=f\"继续训练 {epoch + 1}/{EPOCHS}\")": "batches = tqdm(train_loader, desc=f\"Continue training {epoch + 1}/{EPOCHS}\")",
    "for axis, columns, title in zip(axes, ((0, 1), (2, 3)), (\"损失\", \"准确率\")):": "for axis, columns, title in zip(axes, ((0, 1), (2, 3)), (\"Loss\", \"Accuracy\")):",
    "axis.plot(epochs, values[:, columns[0]], \"o-\", label=\"训练\")": "axis.plot(epochs, values[:, columns[0]], \"o-\", label=\"Training\")",
    "axis.plot(epochs, values[:, columns[1]], \"o-\", label=\"验证\")": "axis.plot(epochs, values[:, columns[1]], \"o-\", label=\"Validation\")",
    "axis.set(title=title, xlabel=\"轮次\", xticks=epochs)": "axis.set(title=title, xlabel=\"Epoch\", xticks=epochs)",
    "fig.suptitle(\"训练面板\")": "fig.suptitle(\"Training dashboard\")",
    "print(f\"验证最佳轮次：{best_epoch} | 验证准确率：{values[best_epoch - 1, 3]:.3f}\")": "print(f\"Best validation epoch: {best_epoch} | validation accuracy: {values[best_epoch - 1, 3]:.3f}\")",
    "print(\"输入批次：\", tuple(sample.shape))": "print(\"Input batch: \", tuple(sample.shape))",
    "print(f\"计算设备：{DEVICE}；实验：{EXPERIMENT}；冒烟测试：{SMOKE}\")": "print(f\"Device: {DEVICE}; experiment: {EXPERIMENT}; smoke test: {SMOKE}\")",
    "CLASS_NAMES = [\"零\", \"一\", \"二\", \"三\", \"四\", \"五\", \"六\", \"七\", \"八\", \"九\"]": "CLASS_NAMES = [\"zero\", \"one\", \"two\", \"three\", \"four\", \"five\", \"six\", \"seven\", \"eight\", \"nine\"]",
    "print(\"批次形状：\", tuple(images.shape), \"标签形状：\", tuple(labels.shape))": "print(\"Batch shape:\", tuple(images.shape), \"Label shape:\", tuple(labels.shape))",
    "print(\"数据集划分规模：\", len(train_set), len(val_set), len(test_set))": "print(\"Split sizes:\", len(train_set), len(val_set), len(test_set))",
    "fig.suptitle(\"训练样本示例\")": "fig.suptitle(\"Training examples\")",
    "print(\"模型输出形状：\", tuple(model(torch.zeros(2, CHANNELS, IMAGE_SIZE, IMAGE_SIZE, device=DEVICE)).shape))": "print(\"Logit shape:\", tuple(model(torch.zeros(2, CHANNELS, IMAGE_SIZE, IMAGE_SIZE, device=DEVICE)).shape))",
    "f\"验证损失 {val_loss:.4f} | 验证准确率 {val_accuracy:.3f}\")": "f\"validation loss {val_loss:.4f} | validation accuracy {val_accuracy:.3f}\")",
    "print(f\"留出测试集准确率：{test_accuracy:.3f}\")": "print(f\"Held-out test accuracy: {test_accuracy:.3f}\")",
    "axes[0].plot(epoch_numbers, values[:, 0], label=\"训练集\")": "axes[0].plot(epoch_numbers, values[:, 0], label=\"Training\")",
    "axes[0].plot(epoch_numbers, values[:, 1], label=\"验证集\")": "axes[0].plot(epoch_numbers, values[:, 1], label=\"Validation\")",
    "axes[0].set(title=\"交叉熵损失\", xlabel=\"轮次\", ylabel=\"损失\")": "axes[0].set(title=\"Cross-entropy loss\", xlabel=\"Epoch\", ylabel=\"Loss\")",
    "axes[1].plot(epoch_numbers, values[:, 2], label=\"训练集\")": "axes[1].plot(epoch_numbers, values[:, 2], label=\"Training\")",
    "axes[1].plot(epoch_numbers, values[:, 3], label=\"验证集\")": "axes[1].plot(epoch_numbers, values[:, 3], label=\"Validation\")",
    "axes[1].set(title=\"分类准确率\", xlabel=\"轮次\", ylabel=\"准确率\")": "axes[1].set(title=\"Classification accuracy\", xlabel=\"Epoch\", ylabel=\"Accuracy\")",
    "print(f\"预测结果：{CLASS_NAMES[prediction]} | 置信度：{probabilities[prediction]:.3f} | \"": "print(f\"Prediction: {CLASS_NAMES[prediction]} | confidence: {probabilities[prediction]:.3f} | \"",
    "f\"真实标签：{CLASS_NAMES[int(true_label)]}\")": "f\"true label: {CLASS_NAMES[int(true_label)]}\")",
    "CLASS_NAMES = [\"飞机\", \"汽车\", \"鸟\", \"猫\", \"鹿\", \"狗\", \"青蛙\", \"马\", \"船\", \"卡车\"]": "CLASS_NAMES = [\"airplane\", \"automobile\", \"bird\", \"cat\", \"deer\", \"dog\", \"frog\", \"horse\", \"ship\", \"truck\"]",
    "print(\"可训练参数量：\", sum(p.numel() for p in model.parameters() if p.requires_grad))": "print(\"Trainable parameters:\", sum(p.numel() for p in model.parameters() if p.requires_grad))",
    "from sentiment_cn import tokenize": "from course_data import tokenize",
    "examples = [\"我很喜欢这段表演，但结局令人失望。\",": "examples = [\"I loved the acting, but the ending was disappointing.\",",
    "\"这部电影一点也不差。\", \"真棒，又是一个能猜到的结局。\"]": "\"The movie isn't bad at all.\", \"Great, another predictable ending.\"]",
    "print(\"原文：\", text)": "print(\"Text:\", text)",
    "print(\"分词：\", tokenize(text))": "print(\"Tokens:\", tokenize(text))",
    "from sentiment_cn import load_reviews, tokenize, build_vocab, encode, LABELS": "from course_data import load_reviews, tokenize, build_vocab, encode, LABELS",
    "print(\"数据集划分规模：\", len(train_rows), len(validation_rows), len(test_rows))": "print(\"Split sizes:\", len(train_rows), len(validation_rows), len(test_rows))",
    "print(\"标签：\", LABELS)": "print(\"Labels:\", LABELS)",
    "print(\"词表规模：\", len(words), \"向量形状：\", vectors.shape)": "print(\"Vocabulary size:\", len(words), \"Vector shape:\", vectors.shape)",
    "word2vec.save(str(OUTPUT / \"chinese_word2vec.model\"))": "word2vec.save(str(OUTPUT / \"english_word2vec.model\"))",
    "example_word = \"酒店\" if \"酒店\" in word_to_id else words[0]": "example_word = \"movie\" if \"movie\" in word_to_id else words[0]",
    "print(f\"词向量“{example_word}”：形状={vector.shape}\")": "print(f\"Embedding for '{example_word}': shape={vector.shape}\")",
    "print(\"最相近的词：\", word2vec.wv.most_similar(example_word, topn=min(5, len(words)-1)))": "print(\"Nearest words:\", word2vec.wv.most_similar(example_word, topn=min(5, len(words)-1)))",
    "first = \"这部电影很好看，演技也十分出色。\"": "first = \"The movie was enjoyable and the acting was excellent.\"",
    "second = \"我喜欢这部片子，也喜欢里面的表演。\"": "second = \"I liked the film and its performances.\"",
    "print(\"句子相似度：\", cosine(sentence_vector(first), sentence_vector(second)))": "print(\"Sentence similarity:\", cosine(sentence_vector(first), sentence_vector(second)))",
    "print(\"可以对比“很好”和“不太好”：取平均向量会丢掉语序信息。\")": "print(\"Try comparing 'good' and 'not good'; average vectors can lose word order.\")",
    "axis.set(title=\"中文词向量：PCA 投影\", xlabel=\"第一主成分\",": "axis.set(title=\"English word vectors: PCA projection\", xlabel=\"Principal component 1\",",
    "ylabel=\"第二主成分\")": "ylabel=\"Principal component 2\")",
    "ids, length = encode(\"演技没什么说服力，但我倒是喜欢配乐。\", vocab, MAX_LENGTH)": "ids, length = encode(\"The acting wasn't convincing, but I liked the music.\", vocab, MAX_LENGTH)",
    "print(\"词表规模：\", len(vocab), \"真实长度：\", length)": "print(\"Vocabulary size:\", len(vocab), \"True length:\", length)",
    "print(\"前若干个 token ID：\", ids[:12])": "print(\"First token IDs:\", ids[:12])",
    "print(\"中文标签映射：\", dict(enumerate(LABELS)))": "print(\"English label mapping:\", dict(enumerate(LABELS)))",
    "print(f\"测试集准确率：{test_accuracy:.3f}；测试集损失：{test_loss:.4f}\")": "print(f\"Test accuracy: {test_accuracy:.3f}; test loss: {test_loss:.4f}\")",
    "axis.plot(values[:, 2], label=\"训练集\")": "axis.plot(values[:, 2], label=\"Training\")",
    "axis.plot(values[:, 3], label=\"验证集\")": "axis.plot(values[:, 3], label=\"Validation\")",
    "axis.set(title=\"中文情感分类准确率\", xlabel=\"轮次\", ylabel=\"准确率\")": "axis.set(title=\"English sentiment classification\", xlabel=\"Epoch\", ylabel=\"Accuracy\")",
    "reviews = [\"这部电影非常精彩，表演也可圈可点。\",": "reviews = [\"The movie was wonderful and the acting was excellent.\",",
    "\"剧情很无聊，结局让人失望。\",": "\"The plot was boring and the ending was disappointing.\",",
    "\"本以为会讨厌它，结果竟然还不错。\"]": "\"I expected to hate it, but it was not bad at all.\"]",
    "print(\"预测是会出错的，尤其是在课堂这种短时训练之后。\")": "print(\"Predictions can be wrong, especially after a short classroom run.\")",
}

LINE_EN_BY_FILE = {
    "01-cv-image-classification/notebooks/05-image-classification-studio.ipynb": {
        "print(f\"第 {epoch + 1}/{EPOCHS} 轮 | 训练损失 {train_loss:.4f} | \"": "print(f\"Epoch {epoch + 1}/{EPOCHS} | train loss {train_loss:.4f} | \"",
    },
    "01-cv-image-classification/notebooks/01-lenet-mnist.ipynb": {
        "print(f\"第 {epoch + 1}/{EPOCHS} 轮 | 训练损失 {train_loss:.4f} | \"": "print(f\"Epoch {epoch + 1}/{EPOCHS} | train loss {train_loss:.4f} | \"",
    },
    "01-cv-image-classification/notebooks/02-lenet-cifar10.ipynb": {
        "print(f\"第 {epoch + 1}/{EPOCHS} 轮 | 训练损失 {train_loss:.4f} | \"": "print(f\"Epoch {epoch + 1}/{EPOCHS} | train loss {train_loss:.4f} | \"",
    },
    "01-cv-image-classification/notebooks/03-resnet-cifar10.ipynb": {
        "print(f\"第 {epoch + 1}/{EPOCHS} 轮 | 训练损失 {train_loss:.4f} | \"": "print(f\"Epoch {epoch + 1}/{EPOCHS} | train loss {train_loss:.4f} | \"",
    },
    "01-cv-image-classification/notebooks/04-lenet-custom-data.ipynb": {
        "print(f\"第 {epoch + 1}/{EPOCHS} 轮 | 训练损失 {train_loss:.4f} | \"": "print(f\"Epoch {epoch + 1}/{EPOCHS} | train loss {train_loss:.4f} | \"",
    },
    "03-nlp-sentiment-analysis/notebooks/03-lstm-sentiment.ipynb": {
        "print(f\"第 {epoch + 1}/{EPOCHS} 轮 | 训练损失 {train_loss:.4f} | \"": "print(f\"Epoch {epoch + 1}/{EPOCHS} | training loss {train_loss:.4f} | \"",
    },
}

BLOCKS_EN_BY_FILE = {
    "01-cv-image-classification/notebooks/04-lenet-custom-data.ipynb": {
        "DIGIT_CN = {\"zero\": \"零\", \"one\": \"一\", \"two\": \"二\", \"three\": \"三\", \"four\": \"四\",\n            \"five\": \"五\", \"six\": \"六\", \"seven\": \"七\", \"eight\": \"八\", \"nine\": \"九\"}\n# 文件夹名保持英文，ImageFolder 按字母序编号；下面的中文类别名按同一顺序对齐。\nCLASS_NAMES = [\"zero\", \"one\", \"two\", \"three\", \"four\", \"five\", \"six\", \"seven\", \"eight\", \"nine\"]\nCHANNELS, IMAGE_SIZE = 1, 28\nsource_train = datasets.MNIST(DATA, train=True, download=True)\nsource_test = datasets.MNIST(DATA, train=False, download=True)\nfolder = DATA / (\"custom-digits-balanced-smoke\" if SMOKE else \"custom-digits-balanced\")\nimport csv\n# Stable source indices keep exported train and validation images disjoint.\nfor split, source, start_index, end_index, per_class in [\n    (\"train\", source_train, 0, 50000, 6 if SMOKE else 200),\n    (\"validation\", source_train, 50000, 60000, 3 if SMOKE else 50),\n    (\"test\", source_test, 0, 10000, 3 if SMOKE else 50)]:\n    for name in CLASS_NAMES:\n        (folder / split / name).mkdir(parents=True, exist_ok=True)\n    rows = []\n    # Select every class explicitly, including in a tiny smoke run.\n    selected = []\n    for category in range(len(CLASS_NAMES)):\n        candidates = [i for i in range(start_index, end_index)\n                      if int(source.targets[i]) == category]\n        selected.extend(candidates[:per_class])\n    for index in selected:\n        image, label = source[index]\n        target = folder / split / CLASS_NAMES[label] / f\"digit_{index:05d}.png\"\n        if not target.exists():\n            image.save(target)\n        rows.append([target.relative_to(folder).as_posix(), CLASS_NAMES[label]])\n    with (folder / f\"{split}.csv\").open(\"w\", newline=\"\", encoding=\"utf-8\") as handle:\n        writer = csv.writer(handle)\n        writer.writerow([\"image_path\", \"label\"])\n        writer.writerows(rows)\n\ntransform = transforms.Compose([transforms.Grayscale(), transforms.ToTensor(),\n                                transforms.Normalize((0.1307,), (0.3081,))])\ntrain_set = datasets.ImageFolder(folder / \"train\", transform=transform)\nval_set = datasets.ImageFolder(folder / \"validation\", transform=transform)\ntest_set = datasets.ImageFolder(folder / \"test\", transform=transform)\n# ImageFolder 按文件夹名的字母顺序编号，不要假设按数字顺序排列。\nFOLDER_CLASSES = train_set.classes\nassert train_set.class_to_idx == val_set.class_to_idx == test_set.class_to_idx\nCLASS_NAMES = [DIGIT_CN[name] for name in FOLDER_CLASSES]\nprint(\"文件夹与类别编号映射：\", {DIGIT_CN[name]: index for name, index in train_set.class_to_idx.items()})": "CLASS_NAMES = [\"zero\", \"one\", \"two\", \"three\", \"four\", \"five\", \"six\", \"seven\", \"eight\", \"nine\"]\nCHANNELS, IMAGE_SIZE = 1, 28\nsource_train = datasets.MNIST(DATA, train=True, download=True)\nsource_test = datasets.MNIST(DATA, train=False, download=True)\nfolder = DATA / (\"custom-digits-balanced-smoke\" if SMOKE else \"custom-digits-balanced\")\nimport csv\n# Stable source indices keep exported train and validation images disjoint.\nfor split, source, start_index, end_index, per_class in [\n    (\"train\", source_train, 0, 50000, 6 if SMOKE else 200),\n    (\"validation\", source_train, 50000, 60000, 3 if SMOKE else 50),\n    (\"test\", source_test, 0, 10000, 3 if SMOKE else 50)]:\n    for name in CLASS_NAMES:\n        (folder / split / name).mkdir(parents=True, exist_ok=True)\n    rows = []\n    # Select every class explicitly, including in a tiny smoke run.\n    selected = []\n    for category in range(len(CLASS_NAMES)):\n        candidates = [i for i in range(start_index, end_index)\n                      if int(source.targets[i]) == category]\n        selected.extend(candidates[:per_class])\n    for index in selected:\n        image, label = source[index]\n        target = folder / split / CLASS_NAMES[label] / f\"digit_{index:05d}.png\"\n        if not target.exists():\n            image.save(target)\n        rows.append([target.relative_to(folder).as_posix(), CLASS_NAMES[label]])\n    with (folder / f\"{split}.csv\").open(\"w\", newline=\"\", encoding=\"utf-8\") as handle:\n        writer = csv.writer(handle)\n        writer.writerow([\"image_path\", \"label\"])\n        writer.writerows(rows)\n\ntransform = transforms.Compose([transforms.Grayscale(), transforms.ToTensor(),\n                                transforms.Normalize((0.1307,), (0.3081,))])\ntrain_set = datasets.ImageFolder(folder / \"train\", transform=transform)\nval_set = datasets.ImageFolder(folder / \"validation\", transform=transform)\ntest_set = datasets.ImageFolder(folder / \"test\", transform=transform)\n# ImageFolder sorts folder names alphabetically; do not assume numeric order.\nCLASS_NAMES = train_set.classes\nassert train_set.class_to_idx == val_set.class_to_idx == test_set.class_to_idx\nprint(\"Folder label mapping:\", train_set.class_to_idx)",
    },
    "03-nlp-sentiment-analysis/notebooks/04-pretrained-chinese-sentiment.ipynb": {
        "from transformers import pipeline\nimport torch\nmodel_id = \"uer/roberta-base-finetuned-jd-binary-chinese\"\nDEVICE = (\"cuda\" if torch.cuda.is_available()\n          else \"mps\" if torch.backends.mps.is_available()\n          else \"cpu\")\nclassifier = pipeline(\"sentiment-analysis\", model=model_id, device=DEVICE)\nLABEL_CN = {\"negative\": \"负面\", \"positive\": \"正面\", \"0\": \"负面\", \"1\": \"正面\",\n            \"LABEL_0\": \"负面\", \"LABEL_1\": \"正面\",\n            \"positive (stars 4 and 5)\": \"正面\", \"negative (stars 1, 2 and 3)\": \"负面\"}\nreviews = [\"房间干净，位置方便，前台服务也很热情。\",\n           \"隔音很差，房间又小，下次不会再来住了。\"]\nfor text, result in zip(reviews, classifier(reviews, truncation=True, max_length=512)):\n    label = LABEL_CN.get(result[\"label\"].lower(), result[\"label\"])\n    print(f\"{label}（{result['score']:.3f}）：{text}\")": "from transformers import pipeline\nimport torch\nmodel_id = \"distilbert/distilbert-base-uncased-finetuned-sst-2-english\"\nDEVICE = (\"cuda\" if torch.cuda.is_available()\n          else \"mps\" if torch.backends.mps.is_available()\n          else \"cpu\")\nclassifier = pipeline(\"sentiment-analysis\", model=model_id, device=DEVICE)\nreviews = [\"The movie was engaging and beautifully acted.\",\n           \"The story was dull and the ending made no sense.\"]\nfor text, result in zip(reviews, classifier(reviews, truncation=True, max_length=512)):\n    print(f\"{result['label'].lower()} ({result['score']:.3f}): {text}\")",
    },
}

# Vision lesson reading routes and run checks.
MD_EN_BY_FILE.setdefault('01-cv-image-classification/notebooks/01-lenet-mnist.ipynb', {})['# LeNet：手写数字识别'] = '# LeNet: handwritten digit classification\n\n**Learning outcomes:** prepare a reproducible dataset, inspect tensor shapes,\ntrain a classifier, select a checkpoint using validation data, and evaluate on\na separate test set. All class names and plots in this edition are in English.\n\nRun cells from top to bottom. The first dataset/model download requires internet.\nCPU mode works; set `COURSE_SMOKE=1` before starting the kernel for a short pipeline check.\nA smoke-test score is not a measure of model quality.\n\n**How to read this lesson:** First, follow one complete route from a 28 × 28 grayscale digit to a ten-class prediction. Read Sections 1–7, 8.1–8.2 and 9–10 on your first pass. Leave the deeper error analysis, batch inference and extensions for later. Guess one prediction before checking the true label.\n'
MD_EN_BY_FILE.setdefault('01-cv-image-classification/notebooks/02-lenet-cifar10.ipynb', {})['# LeNet：CIFAR-10 图像分类'] = '# LeNet: CIFAR-10 image classification\n\n**Learning outcomes:** prepare a reproducible dataset, inspect tensor shapes,\ntrain a classifier, select a checkpoint using validation data, and evaluate on\na separate test set. All class names and plots in this edition are in English.\n\nRun cells from top to bottom. The first dataset/model download requires internet.\nCPU mode works; set `COURSE_SMOKE=1` before starting the kernel for a short pipeline check.\nA smoke-test score is not a measure of model quality.\n\n**How to read this lesson:** Focus on one change: the input goes from grayscale digits to RGB object photos. Compare `1×28×28` with `3×32×32`, then inspect the classes the model confuses. Do not rank the architectures by comparing accuracy on these two different datasets.\n'
MD_EN_BY_FILE.setdefault('01-cv-image-classification/notebooks/03-resnet-cifar10.ipynb', {})['# ResNet18：在 CIFAR-10 上做迁移学习'] = '# ResNet18: transfer learning on CIFAR-10\n\n**Learning outcomes:** prepare a reproducible dataset, inspect tensor shapes,\ntrain a classifier, select a checkpoint using validation data, and evaluate on\na separate test set. All class names and plots in this edition are in English.\n\nRun cells from top to bottom. The first dataset/model download requires internet.\nCPU mode works; set `COURSE_SMOKE=1` before starting the kernel for a short pipeline check.\nA smoke-test score is not a measure of model quality.\n\n**How to read this lesson:** Focus on transfer learning. Use pretrained ResNet18 on CIFAR-10 and train only a new classification head. Input size and normalization also change, so the comparison with 02 is between two complete setups, not architecture alone.\n'
MD_EN_BY_FILE.setdefault('01-cv-image-classification/notebooks/04-lenet-custom-data.ipynb', {})['# 用 ImageFolder 做自定义手写数字分类'] = '# Custom digit classification with ImageFolder\n\n**Learning outcomes:** prepare a reproducible dataset, inspect tensor shapes,\ntrain a classifier, select a checkpoint using validation data, and evaluate on\na separate test set. All class names and plots in this edition are in English.\n\nRun cells from top to bottom. The first dataset/model download requires internet.\nCPU mode works; set `COURSE_SMOKE=1` before starting the kernel for a short pipeline check.\nA smoke-test score is not a measure of model quality.\n\n**How to read this lesson:** Focus on bringing an image folder into training. Check `class_to_idx` and the three CSV manifests first. Stop if a folder has extra images, missing images or wrong labels; do not mistake a data-layout problem for a weak model.\n'
del BLOCKS_EN_BY_FILE['01-cv-image-classification/notebooks/04-lenet-custom-data.ipynb']['DIGIT_CN = {"zero": "零", "one": "一", "two": "二", "three": "三", "four": "四",\n            "five": "五", "six": "六", "seven": "七", "eight": "八", "nine": "九"}\n# 文件夹名保持英文，ImageFolder 按字母序编号；下面的中文类别名按同一顺序对齐。\nCLASS_NAMES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]\nCHANNELS, IMAGE_SIZE = 1, 28\nsource_train = datasets.MNIST(DATA, train=True, download=True)\nsource_test = datasets.MNIST(DATA, train=False, download=True)\nfolder = DATA / ("custom-digits-balanced-smoke" if SMOKE else "custom-digits-balanced")\nimport csv\n# Stable source indices keep exported train and validation images disjoint.\nfor split, source, start_index, end_index, per_class in [\n    ("train", source_train, 0, 50000, 6 if SMOKE else 200),\n    ("validation", source_train, 50000, 60000, 3 if SMOKE else 50),\n    ("test", source_test, 0, 10000, 3 if SMOKE else 50)]:\n    for name in CLASS_NAMES:\n        (folder / split / name).mkdir(parents=True, exist_ok=True)\n    rows = []\n    # Select every class explicitly, including in a tiny smoke run.\n    selected = []\n    for category in range(len(CLASS_NAMES)):\n        candidates = [i for i in range(start_index, end_index)\n                      if int(source.targets[i]) == category]\n        selected.extend(candidates[:per_class])\n    for index in selected:\n        image, label = source[index]\n        target = folder / split / CLASS_NAMES[label] / f"digit_{index:05d}.png"\n        if not target.exists():\n            image.save(target)\n        rows.append([target.relative_to(folder).as_posix(), CLASS_NAMES[label]])\n    with (folder / f"{split}.csv").open("w", newline="", encoding="utf-8") as handle:\n        writer = csv.writer(handle)\n        writer.writerow(["image_path", "label"])\n        writer.writerows(rows)\n\ntransform = transforms.Compose([transforms.Grayscale(), transforms.ToTensor(),\n                                transforms.Normalize((0.1307,), (0.3081,))])\ntrain_set = datasets.ImageFolder(folder / "train", transform=transform)\nval_set = datasets.ImageFolder(folder / "validation", transform=transform)\ntest_set = datasets.ImageFolder(folder / "test", transform=transform)\n# ImageFolder 按文件夹名的字母顺序编号，不要假设按数字顺序排列。\nFOLDER_CLASSES = train_set.classes\nassert train_set.class_to_idx == val_set.class_to_idx == test_set.class_to_idx\nCLASS_NAMES = [DIGIT_CN[name] for name in FOLDER_CLASSES]\nprint("文件夹与类别编号映射：", {DIGIT_CN[name]: index for name, index in train_set.class_to_idx.items()})']
BLOCKS_EN_BY_FILE['01-cv-image-classification/notebooks/04-lenet-custom-data.ipynb']['DIGIT_CN = {"zero": "零", "one": "一", "two": "二", "three": "三", "four": "四",\n            "five": "五", "six": "六", "seven": "七", "eight": "八", "nine": "九"}\n# 文件夹名保持英文，ImageFolder 按字母序编号；下面的中文类别名按同一顺序对齐。\nCLASS_NAMES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]\nCHANNELS, IMAGE_SIZE = 1, 28\nsource_train = datasets.MNIST(DATA, train=True, download=True)\nsource_test = datasets.MNIST(DATA, train=False, download=True)\nfolder = DATA / ("custom-digits-balanced-smoke" if SMOKE else "custom-digits-balanced")\nimport csv\n# Stable source indices keep exported train and validation images disjoint.\nfor split, source, start_index, end_index, per_class in [\n    ("train", source_train, 0, 50000, 6 if SMOKE else 200),\n    ("validation", source_train, 50000, 60000, 3 if SMOKE else 50),\n    ("test", source_test, 0, 10000, 3 if SMOKE else 50)]:\n    for name in CLASS_NAMES:\n        (folder / split / name).mkdir(parents=True, exist_ok=True)\n    rows = []\n    # Select every class explicitly, including in a tiny smoke run.\n    selected = []\n    for category in range(len(CLASS_NAMES)):\n        candidates = [i for i in range(start_index, end_index)\n                      if int(source.targets[i]) == category]\n        selected.extend(candidates[:per_class])\n    for index in selected:\n        image, label = source[index]\n        target = folder / split / CLASS_NAMES[label] / f"digit_{index:05d}.png"\n        if not target.exists():\n            image.save(target)\n        rows.append([target.relative_to(folder).as_posix(), CLASS_NAMES[label]])\n    with (folder / f"{split}.csv").open("w", newline="", encoding="utf-8") as handle:\n        writer = csv.writer(handle)\n        writer.writerow(["image_path", "label"])\n        writer.writerows(rows)\n\ntransform = transforms.Compose([transforms.Grayscale(), transforms.ToTensor(),\n                                transforms.Normalize((0.1307,), (0.3081,))])\ntrain_set = datasets.ImageFolder(folder / "train", transform=transform)\nval_set = datasets.ImageFolder(folder / "validation", transform=transform)\ntest_set = datasets.ImageFolder(folder / "test", transform=transform)\n\n# Match the files and labels that ImageFolder will actually load to the export manifest.\nfor split_name, image_set in (("train", train_set), ("validation", val_set), ("test", test_set)):\n    with (folder / f"{split_name}.csv").open(newline="", encoding="utf-8") as handle:\n        manifest_rows = list(csv.DictReader(handle))\n    expected = {(row["image_path"], row["label"]) for row in manifest_rows}\n    observed = {(Path(path).relative_to(folder).as_posix(), image_set.classes[label])\n                for path, label in image_set.samples}\n    if expected != observed or len(expected) != len(manifest_rows):\n        raise ValueError(f"ImageFolder {split_name} manifest mismatch: "\n                         f"{len(observed - expected)} unexpected, {len(expected - observed)} missing. "\n                         "Check the exported folder; no files were removed.")\n    print(f"ImageFolder {split_name}: verified {len(observed)} image paths and labels.")\n# ImageFolder 按文件夹名的字母顺序编号，不要假设按数字顺序排列。\nFOLDER_CLASSES = train_set.classes\nassert train_set.class_to_idx == val_set.class_to_idx == test_set.class_to_idx\nCLASS_NAMES = [DIGIT_CN[name] for name in FOLDER_CLASSES]\nprint("文件夹与类别编号映射：", {DIGIT_CN[name]: index for name, index in train_set.class_to_idx.items()})'] = 'CLASS_NAMES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]\nCHANNELS, IMAGE_SIZE = 1, 28\nsource_train = datasets.MNIST(DATA, train=True, download=True)\nsource_test = datasets.MNIST(DATA, train=False, download=True)\nfolder = DATA / ("custom-digits-balanced-smoke" if SMOKE else "custom-digits-balanced")\nimport csv\n# Stable source indices keep exported train and validation images disjoint.\nfor split, source, start_index, end_index, per_class in [\n    ("train", source_train, 0, 50000, 6 if SMOKE else 200),\n    ("validation", source_train, 50000, 60000, 3 if SMOKE else 50),\n    ("test", source_test, 0, 10000, 3 if SMOKE else 50)]:\n    for name in CLASS_NAMES:\n        (folder / split / name).mkdir(parents=True, exist_ok=True)\n    rows = []\n    # Select every class explicitly, including in a tiny smoke run.\n    selected = []\n    for category in range(len(CLASS_NAMES)):\n        candidates = [i for i in range(start_index, end_index)\n                      if int(source.targets[i]) == category]\n        selected.extend(candidates[:per_class])\n    for index in selected:\n        image, label = source[index]\n        target = folder / split / CLASS_NAMES[label] / f"digit_{index:05d}.png"\n        if not target.exists():\n            image.save(target)\n        rows.append([target.relative_to(folder).as_posix(), CLASS_NAMES[label]])\n    with (folder / f"{split}.csv").open("w", newline="", encoding="utf-8") as handle:\n        writer = csv.writer(handle)\n        writer.writerow(["image_path", "label"])\n        writer.writerows(rows)\n\ntransform = transforms.Compose([transforms.Grayscale(), transforms.ToTensor(),\n                                transforms.Normalize((0.1307,), (0.3081,))])\ntrain_set = datasets.ImageFolder(folder / "train", transform=transform)\nval_set = datasets.ImageFolder(folder / "validation", transform=transform)\ntest_set = datasets.ImageFolder(folder / "test", transform=transform)\n\n# Match the files and labels that ImageFolder will actually load to the export manifest.\nfor split_name, image_set in (("train", train_set), ("validation", val_set), ("test", test_set)):\n    with (folder / f"{split_name}.csv").open(newline="", encoding="utf-8") as handle:\n        manifest_rows = list(csv.DictReader(handle))\n    expected = {(row["image_path"], row["label"]) for row in manifest_rows}\n    observed = {(Path(path).relative_to(folder).as_posix(), image_set.classes[label])\n                for path, label in image_set.samples}\n    if expected != observed or len(expected) != len(manifest_rows):\n        raise ValueError(f"ImageFolder {split_name} manifest mismatch: "\n                         f"{len(observed - expected)} unexpected, {len(expected - observed)} missing. "\n                         "Check the exported folder; no files were removed.")\n    print(f"ImageFolder {split_name}: verified {len(observed)} image paths and labels.")\n# ImageFolder sorts folder names alphabetically; do not assume numeric order.\nCLASS_NAMES = train_set.classes\nassert train_set.class_to_idx == val_set.class_to_idx == test_set.class_to_idx\nprint("Folder label mapping:", train_set.class_to_idx)'
MD_EN_BY_FILE.setdefault('01-cv-image-classification/notebooks/05-image-classification-studio.ipynb', {})['# 图像分类训练工作台：MNIST'] = '# Image Classification Training Studio: MNIST\n\nRun this standalone LeNet experiment from a fresh kernel. Follow batch progress and compare the training and validation curves in the dashboard. This notebook writes its own run artifacts.\n\n**How to read this lesson:** Use this notebook to observe training, not to learn another model. Watch batch progress, compare the training and validation curves, then find the epoch that provided the saved checkpoint. Optional continuation is not part of the default route.\n'

# Measured LeNet-to-ResNet teaching bridge.
MD_EN_BY_FILE.setdefault('01-cv-image-classification/notebooks/02-lenet-cifar10.ipynb', {})['# LeNet：CIFAR-10 图像分类'] = '# LeNet: CIFAR-10 image classification\n\n**Learning outcomes:** prepare a reproducible dataset, inspect tensor shapes,\ntrain a classifier, select a checkpoint using validation data, and evaluate on\na separate test set. All class names and plots in this edition are in English.\n\nRun cells from top to bottom. The first dataset/model download requires internet.\nCPU mode works; set `COURSE_SMOKE=1` before starting the kernel for a short pipeline check.\nA smoke-test score is not a measure of model quality.\n\n**How to read this lesson:** Take the LeNet approach from Lesson 01 to the more complex CIFAR-10 task. This is a baseline for an older approach, not an experiment on color alone: the images, classes and scenes all changed. Look at the errors and the holdout score of **37.10%**. In Lesson 03, keep the same CIFAR-10 images and try pretrained ResNet18.\n'
MD_EN_BY_FILE.setdefault('01-cv-image-classification/notebooks/02-lenet-cifar10.ipynb', {})['## 12. 项目总结'] = '## 12. Project summary\n\nThe workflow covers splitting and inspecting images, checking model dimensions, selecting weights with validation data, and evaluating on the test set. Keep the preprocessing and class list with the checkpoint when reusing the model.\n\n**Bridge to 03:** LeNet reached **37.10%** on this CIFAR-10 holdout. Keep this baseline, not a new dataset. Lesson 03 uses the same holdout examples and reaches **83.60%** with pretrained ResNet18, then asks why the updated setup helped.\n'
MD_EN_BY_FILE.setdefault('01-cv-image-classification/notebooks/03-resnet-cifar10.ipynb', {})['# ResNet18：在 CIFAR-10 上做迁移学习'] = '# ResNet18: transfer learning on CIFAR-10\n\n**Learning outcomes:** prepare a reproducible dataset, inspect tensor shapes,\ntrain a classifier, select a checkpoint using validation data, and evaluate on\na separate test set. All class names and plots in this edition are in English.\n\nRun cells from top to bottom. The first dataset/model download requires internet.\nCPU mode works; set `COURSE_SMOKE=1` before starting the kernel for a short pipeline check.\nA smoke-test score is not a measure of model quality.\n\n**How to read this lesson:** LeNet set the CIFAR-10 baseline in Lesson 02. Keep the same split and holdout examples, but change the setup: use pretrained ResNet18, train only the new head, and match its input size and normalization. Accuracy went from **37.10% to 83.60%** in this run. The revised setup helped; the result does not isolate the ResNet architecture.\n'




MD_EN_BY_FILE['02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb'] = {'# YOLO26：从图片数车到视频过线': '# YOLO26: from counting boxes to counting crossings\n'
                        '\n'
                        'One car appears in 30 consecutive frames. Is that 30 cars, or one? This lesson '
                        'separates three questions:\n'
                        '\n'
                        '| Step | Question | What to look at |\n'
                        '| --- | --- | --- |\n'
                        '| 1. Detect | What vehicles are in this frame? | A box and class for each vehicle '
                        '|\n'
                        '| 2. Track | Is it the same vehicle in the next frame? | The track ID carried '
                        'across frames |\n'
                        '| 3. Count crossings | Which vehicle passed, and in which direction? | The first '
                        'valid crossing for each ID |\n'
                        '\n'
                        '**Classroom walkthrough:** No need to run anything. Read the saved image counts in '
                        'Section 5 and the video check in Section 6. **Hands-on run:** Import the data using '
                        'the [module guide](../README.md#start-with-the-notebooks). Reuse an existing '
                        'checkpoint to skip training. With no checkpoint specified, the notebook trains for '
                        'five epochs.',
 '## 1. 数据集介绍：照片练检测，视频验过线': '## 1. Dataset: photos for detection, video for crossings\n'
                            '\n'
                            '| Data | What it is for |\n'
                            '| --- | --- |\n'
                            '| 6,565 real photos from [Vehicle-counting '
                            'v4](https://universe.roboflow.com/vehicle-counting-rtvul/vehicle-counting-tksu5/dataset/4) '
                            '| Boxes for five vehicle classes: 4,708 training, 1,661 validation and 196 test '
                            'images. |\n'
                            '| A nine-second synthetic clip with known directions | Made from real vehicle '
                            'crops. We know how many should cross each way. It is **not road footage**. |\n'
                            '\n'
                            'Training images update the weights. Validation images track training and '
                            'support the paired count comparison. Test images check the final detections. '
                            'The splits serve different purposes.',
 '## 2. 数据准备：导入并核对标注': '## 2. Data preparation: import and inspect the labels\n'
                       '\n'
                       'Use the [data guide](../data/README.md) to import the dataset. Then check two '
                       'things: **how many images are in each split**, and **whether the sample boxes fit '
                       'the right vehicles**. A YOLO label row contains class ID, center x, center y, width '
                       'and height. The last four are relative to the image size.\n'
                       '\n'
                       'See `provenance.json` for the source and conversion notes. The original splits may '
                       'still contain near duplicates. A test score here is not evidence for a new road.',
 '## 3. 模型训练：先看起点，再微调': '## 3. Model training: check the baseline, then fine-tune\n'
                        '\n'
                        '### 3.1 The pretrained model already recognizes vehicles\n'
                        '\n'
                        'The COCO weights in `yolo26n.pt` already recognize bicycles, cars, buses, trucks '
                        "and motorcycles. Fine-tuning adapts the model to this dataset's viewpoints, small "
                        'distant vehicles and occlusion. Match COCO and course labels by **name**, not by '
                        'numeric ID.\n'
                        '\n'
                        'Use the same 12 validation images before and after fine-tuning, both at 320 pixels '
                        'and a confidence threshold of 0.25. Section 5 compares the results.',
 '### 3.2 选择怎么跑：重载或训练': '### 3.2 Choose a run: reuse weights or train\n'
                        '\n'
                        '- **Classroom replay:** Set `VEHICLE_CHECKPOINT` to a trained `best.pt` before '
                        'running. Keep `args.yaml` in its original run folder. The notebook reloads the '
                        'model and proceeds to evaluation and counting. The saved outputs below use this '
                        'route.\n'
                        '- **Hands-on fine-tuning:** Leave `VEHICLE_CHECKPOINT` unset to start from the same '
                        'COCO weights and train for five epochs by default.\n'
                        '- **Environment check only:** `COURSE_SMOKE=1` uses COCO8 and produces no vehicle '
                        'test or crossing scores.\n'
                        '\n'
                        'If you reload weights, the training curve belongs to the original run, not the '
                        'current one.',
 '## 4. 检测验收：类别对不对，框准不准？': '## 4. Check detection: are the classes and boxes right?\n'
                           '\n'
                           'Evaluate the final model on the 196 test images. AP50 uses a box overlap '
                           'threshold of 0.50 IoU; AP50–95 averages across several overlap thresholds, '
                           'including stricter ones. These scores evaluate **detections**, not the number of '
                           'cars in one image or the accuracy of video crossing counts.',
 '## 5. 单帧计数：总数对，不代表类别也对': '## 5. Count one frame: the total can be right while the classes are wrong\n'
                           '\n'
                           'There is one car and one bicycle. The model reports two cars. The **total error '
                           'is zero**. But there is one extra car and one missing bicycle, so the **sum of '
                           'the absolute class errors is two**.\n'
                           '\n'
                           'Use the same 12 validation images and threshold for both models. In the saved '
                           'run, the mean absolute total error fell from **1.00 to 0.83 vehicles per '
                           'image**. The mean per-image sum of absolute class errors fell from **1.50 to '
                           '1.00**. These results describe these images, not the video or real roads.',
 '## 6. 视频：先跟踪同一辆车，再判断是否过线': '## 6. Video: track the same vehicle, then check whether it crosses\n'
                             '\n'
                             '**Tracking tells us which vehicle it is.** ByteTrack links boxes across frames '
                             'and assigns a track ID. A box is one observation. Seeing the same ID again '
                             'does not increase the count.\n'
                             '\n'
                             '**Line crossing tells us whether it passed.** Use the bottom center of the box '
                             'as the vehicle position. Treat points within one pixel of the line as neutral. '
                             'Count only a change from one side to the other, once per ID. For example:\n'
                             '\n'
                             '| Positions of ID 7 | Count |\n'
                             '| --- | --- |\n'
                             '| Below → touches the line → below | 0: no crossing |\n'
                             '| Below → touches the line → above | 1: moved to the other side |\n'
                             '| Above → back below (still ID 7) | No extra count |\n'
                             '\n'
                             'Start with the synthetic clip and its known counts. Inspect the yellow line '
                             'and tracks, then compare direction, class and total. An invalid video you '
                             'explicitly select raises an error rather than falling back to the demo.',
 '## 7. 读懂验收结果，再换真实道路视频': '## 7. Read the acceptance check, then try road footage\n'
                          '\n'
                          '| Direction | Ground truth | Predicted | Difference |\n'
                          '| --- | ---: | ---: | ---: |\n'
                          '| Forward | 4 | 5 | +1 |\n'
                          '| Backward | 2 | 1 | −1 |\n'
                          '| Total | 6 | 6 | 0 |\n'
                          '\n'
                          '**The total is correct, but the direction check fails.** The class breakdown puts '
                          'the error in bus directions. Six vehicles divided by nine seconds in minutes '
                          'gives 40 vehicles per minute. That is just a rate for this synthetic clip, not '
                          'measured road traffic.\n'
                          '\n'
                          '**Use your own video:** Set `TRAFFIC_VIDEO` before running. The default line '
                          'spans the frame at 55% of the frame height from the top. Set '
                          '`TRAFFIC_LINE_RATIO=0.4` to move it to 40%. Hand-label direction and class for a '
                          'short segment, then compare. With no manual labels, the report contains '
                          'predictions only.',
 '## 练习：改一个条件，再验一次': '## Exercise: change one thing and check again\n'
                     '\n'
                     '1. Before running any code, explain how a forward overcount of one and a backward '
                     'undercount of one can cancel.\n'
                     '2. Pick one check: identify the class with the directional error, or move the line on '
                     'a short clip of your own. Change one thing at a time. Compare direction and class with '
                     'the same manually verified events. The synthetic line is tied to its labels, so '
                     '`TRAFFIC_LINE_RATIO` only affects a video you supply. Label the new crossing line if '
                     'you move it.\n'
                     '\n'
                     'References: [YOLO26](https://docs.ultralytics.com/models/yolo26/) · '
                     '[ByteTrack](https://docs.ultralytics.com/modes/track/).'}
LINE_EN_BY_FILE['02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb'] = {}


# Original PaddleYOLO YOLO11-s lesson, paired with the Chinese master.
MD_EN_BY_FILE['02-cv-object-detection/notebooks/01-yolo11-rock-paper-scissors.ipynb'] = {'# 石头剪刀布目标检测：Ultralytics YOLO11': '# Rock, Paper, Scissors Detection: Ultralytics YOLO11\n'
                                   '\n'
                                   '**Goal:** Draw a box around each hand gesture and label it Rock, Paper '
                                   'or Scissors. Keep the original `Rock-Paper-Scissors.zip`. This lesson '
                                   'uses Ultralytics YOLO11, not YOLO26 or PaddleYOLO.\n'
                                   '\n'
                                   '1. **Data preparation:** Inspect three labeled examples and convert the '
                                   'original VOC annotations to Ultralytics YOLO labels.\n'
                                   '2. **Model training:** Start with COCO-pretrained YOLO11n, fine-tune on '
                                   'labeled gestures, then reload the weights, evaluate, and inspect the '
                                   'same three photos.\n'
                                   '\n'
                                   'Running the notebook loads and **displays real saved results** from this '
                                   'run. Run the terminal commands from the repository root if you want to '
                                   'train it yourself.',
 '## 1. 数据准备': '## 1. Data Preparation\n'
               '\n'
               '### 1.1 Look at three examples: labels and boxes\n'
               '\n'
               'Classification answers “What is it?” Detection also answers “Where is it?” The next cell '
               'loads one labeled validation photo for each class: **Rock, Paper and Scissors**. The green '
               'box marks the hand making the gesture, not the whole person.\n'
               '\n'
               'Rock is the photo used in the original notes. Paper and Scissors are selected by filename '
               'and ground-truth label, with three distinct capture groups and no selection by model '
               'predictions. Look at the same photos after training.',
 '### 1.2 转换标注，准备 `data.yaml`': '### 1.2 Convert the labels and build `data.yaml`\n'
                                '\n'
                                'The original VOC XML stores two corners in pixels. The original 640 × 640 '
                                'Rock photo has the box **(444, 152) → (546, 278)**. The intermediate COCO '
                                'record is `[444, 152, 102, 126]` (left, top, width, height). Ultralytics '
                                'reads a class ID and **normalized center x, center y, width and height**. '
                                'The YOLO label for this box is:\n'
                                '\n'
                                '```text\n'
                                '0 0.773437500 0.335937500 0.159375000 0.196875000\n'
                                '```\n'
                                '\n'
                                'IDs start at zero: **0=Rock, 1=Paper, 2=Scissors**. From 6,455 original '
                                'file pairs, keep 3,939 images with boxes. Clip 709 boxes at image '
                                'boundaries and do not treat unverified empty XMLs as background. Group by '
                                'source: **3,127 train / 413 validation / 399 test**. The converter writes a '
                                'separate directory without changing the source split.\n'
                                '\n'
                                '```bash\n'
                                'uv sync --locked\n'
                                'uv run python 02-cv-object-detection/scripts/prepare_original_rps.py '
                                '/workspace/DataSet/yolo/Rock-Paper-Scissors.zip\n'
                                'uv run python 02-cv-object-detection/scripts/prepare_grouped_rps.py\n'
                                'uv run python '
                                '02-cv-object-detection/scripts/prepare_ultralytics_yolo11_rps.py\n'
                                '```\n'
                                '\n'
                                '[Conversion '
                                'script](../../../02-cv-object-detection/scripts/prepare_ultralytics_yolo11_rps.py) '
                                'writes paired `images/` and `labels/` directories and places their paths '
                                'and class names in '
                                '`02-cv-object-detection/data/rock-paper-scissors-ultralytics/data.yaml`. '
                                '[Ultralytics label format](https://docs.ultralytics.com/datasets/detect/)',
 '## 2. 模型训练': '## 2. Model Training\n'
               '\n'
               '### 2.1 What does pretraining give us, and how do we learn the new task?\n'
               '\n'
               'The COCO checkpoint `yolo11n.pt` has learned to detect objects such as people and buses. '
               '**COCO scissors are a physical tool, not the scissors gesture.** Knowing general objects '
               'does not mean the model already knows the three hand gestures.\n'
               '\n'
               '![Physical scissors compared with the scissors gesture](../assets/scissors-meaning-1.png)\n'
               '\n'
               '**Transfer learning** reuses compatible pretrained weights instead of starting at random. '
               '**Fine-tuning** uses the labeled hand-gesture boxes to learn where to draw a box and which '
               'class to predict. This run uses `cls_remap=False` so that a class-name match does not copy '
               'over the physical-scissors classifier. Other compatible weights can still transfer.\n'
               '\n'
               'Figure: physical scissors from [Wikimedia Commons / '
               'Evan-Amos](https://commons.wikimedia.org/wiki/File:Fiskars-scissors.jpg); gesture from [RPS '
               'v1](https://universe.roboflow.com/melikeavan/rock-paper-scissors-ishcs/dataset/1), for '
               'illustration only and not used in this run.',
 '### 2.2 微调：训练集更新权重，验证集观察过程': '### 2.2 Fine-tune: update weights on train and monitor validation\n'
                               '\n'
                               'This classroom run uses **Ultralytics YOLO11n, one epoch, 192 pixels and '
                               'batch size eight**. It shows the workflow, not the highest accuracy. The '
                               'script calls `YOLO(weights).train(...)` internally. If the weights are '
                               'missing, let Ultralytics fetch the official `yolo11n.pt` first.\n'
                               '\n'
                               '```bash\n'
                               'mkdir -p 02-cv-object-detection/outputs/weights\n'
                               "uv run python -c 'from ultralytics import YOLO; "
                               'YOLO("02-cv-object-detection/outputs/weights/yolo11n.pt")\'\n'
                               'uv run python 02-cv-object-detection/scripts/train_ultralytics_yolo11_rps.py '
                               '\\\n'
                               '  --run-dir 02-cv-object-detection/outputs/ultralytics-yolo11-rps/my-run \\\n'
                               '  --epochs 1 --imgsz 192 --batch 8\n'
                               '```\n'
                               '\n'
                               'Use a fresh output directory. Training writes `train/results.csv` for loss '
                               'and validation metrics, and `train/weights/best.pt` for the model. The next '
                               'cell reads the measured training record rather than training again.',
 '### 2.3 重载并评估：先看同图，再看整套成绩': '### 2.3 Reload and evaluate: read the examples, then the full metrics\n'
                              '\n'
                              'Load the same three **validation photos** as in Part 1. Each row shows the '
                              '**human annotation → COCO baseline → fine-tuned gesture model**. Both models '
                              'use the same image size and a display threshold of 0.25. The figures and text '
                              'keep the actual results, including misses and extra detections.\n'
                              '\n'
                              'The evaluation is separate: freeze `best.pt`, reload it, and evaluate on the '
                              '399 held-out test images. Do not select weights or thresholds using the test '
                              'scores. **mAP50** uses a box IoU threshold of 0.50; **mAP50–95** also '
                              'includes stricter overlap thresholds. The holdout has only five capture '
                              'groups and is not external validation.',
 '### 2.4 这次学会了多少？': '### 2.4 How much did the model learn?\n'
                     '\n'
                     'The original model mainly draws boxes around people. The fine-tuned model detects '
                     '**Rock and Scissors** on two of these photos, but **misses Paper** at the fixed '
                     'threshold. Three pictures do not give an overall accuracy score.\n'
                     '\n'
                     'The held-out scores are low. The workflow ran and the new behavior appears on some '
                     'examples, but the one-epoch model is **not reliable yet**. Use validation to compare '
                     'more epochs, higher resolution or additional difficult examples. Use new independent '
                     'data for a final comparison. Public redistribution rights for the original photos have '
                     'not been confirmed; keep the pictures in local classroom materials.'}
LINE_EN_BY_FILE['02-cv-object-detection/notebooks/01-yolo11-rock-paper-scissors.ipynb'] = {'assets = root / "02-cv-object-detection/assets"': 'assets = root / "english/02-cv-object-detection/assets"',
 'print("固定验证样例：人工标签 → YOLO 标注")': 'print("Fixed validation examples: source class → YOLO annotation")',
 'for source, label in (("train", "训练"), ("valid", "验证"), ("test", "留出测试")):': 'for source, label in '
                                                                               '(("train", "Train"), '
                                                                               '("valid", "Validation"), '
                                                                               '("test", "Held-out test")):',
 'print(f"{label}: {row[\'images\']:,} 张图 / {sum(row[\'boxes\'].values()):,} 个标注框")': 'print(f"{label}: '
                                                                                      "{row['images']:,} "
                                                                                      'images / '
                                                                                      "{sum(row['boxes'].values()):,} "
                                                                                      'boxes")',
 'print(f"跨划分近似图候选对：{report[\'dataset\'][\'cross_split_near_match_pairs\']}")': 'print(f"Cross-split '
                                                                                'near-match candidates: '
                                                                                '{report[\'dataset\'][\'cross_split_near_match_pairs\']}")',
 'print(f"训练 {settings[\'epochs\']} 轮 | imgsz {settings[\'imgsz\']} | batch {settings[\'batch\']}")': 'print(f"Train '
                                                                                                      "{settings['epochs']} "
                                                                                                      'epoch(s) '
                                                                                                      '| '
                                                                                                      'imgsz '
                                                                                                      "{settings['imgsz']} "
                                                                                                      '| '
                                                                                                      'batch '
                                                                                                      '{settings[\'batch\']}")',
 'print(f"第 {epoch[\'epoch\']} 轮：box loss {float(epoch[\'train/box_loss\']):.3f} | "': 'print(f"Epoch '
                                                                                       "{epoch['epoch']}: "
                                                                                       'box loss '
                                                                                       "{float(epoch['train/box_loss']):.3f} "
                                                                                       '| "',
 'f"训练日志中的验证 mAP50 {float(epoch[\'metrics/mAP50(B)\']):.1%}")': 'f"Logged validation mAP50 '
                                                                '{float(epoch[\'metrics/mAP50(B)\']):.1%}")',
 'print("已保存：train/weights/best.pt")': 'print("Saved: train/weights/best.pt")',
 'return ", ".join(f"{box[\'class\']} {box[\'confidence\']:.3f}" for box in rows) or "无框"': 'return ", '
                                                                                            '".join(f"{box[\'class\']} '
                                                                                            '{box[\'confidence\']:.3f}" '
                                                                                            'for box in '
                                                                                            'rows) or "no '
                                                                                            'boxes"',
 'print(f"固定显示阈值：{report[\'comparison\'][\'confidence\']:.2f}")': 'print(f"Fixed display threshold: '
                                                                  '{report[\'comparison\'][\'confidence\']:.2f}")',
 'print(f"{truth[\'class\']}: {summary(sample[\'pretrained\'])} → {summary(sample[\'fine_tuned\'])} | 同类最佳 IoU {overlap:.3f}")': 'print(f"{truth[\'class\']}: '
                                                                                                                                 "{summary(sample['pretrained'])} "
                                                                                                                                 '→ '
                                                                                                                                 "{summary(sample['fine_tuned'])} "
                                                                                                                                 '| '
                                                                                                                                 'Best '
                                                                                                                                 'same-class '
                                                                                                                                 'IoU '
                                                                                                                                 '{overlap:.3f}")',
 'for subset, label in (("validation", "验证"), ("test", "留出测试")):': 'for subset, label in (("validation", '
                                                                   '"Validation"), ("test", "Held-out '
                                                                   'test")):',
 'print(f"{label} ({row[\'images\']} 张): mAP50 {row[\'AP50\']:.1%} | mAP50–95 {row[\'AP50_95\']:.1%}")': 'print(f"{label} '
                                                                                                         "({row['images']} "
                                                                                                         'images): '
                                                                                                         'mAP50 '
                                                                                                         "{row['AP50']:.1%} "
                                                                                                         '| '
                                                                                                         'mAP50–95 '
                                                                                                         '{row[\'AP50_95\']:.1%}")'}

# Detect edits to translated prose even when its heading is unchanged.
MD_SOURCE_SHA_BY_FILE = {'02-cv-object-detection/notebooks/01-yolo11-rock-paper-scissors.ipynb': {'# 石头剪刀布目标检测：Ultralytics YOLO11': '3dec9785871348ba1af4867981edd990f38f1f9bdbf885f8c8261184d67a426e',
                                                                          '## 1. 数据准备': '80e28853aa13ca6c09295d710ce7358b28231564c8d785a3dc4dd008884c6748',
                                                                          '### 1.2 转换标注，准备 `data.yaml`': '5d678ce3eca01859079a1f53bb6df0eed4cd23ed1ad1028f1230c54d48e41816',
                                                                          '## 2. 模型训练': '5affe56816b75aca78892076d9d311f4f88a366af70a16c1c0073997454471a9',
                                                                          '### 2.2 微调：训练集更新权重，验证集观察过程': 'b9c93ce0568244a26ff6dc8b8bf9a65a4ac2fc04e8023fda46a283684cdc1639',
                                                                          '### 2.3 重载并评估：先看同图，再看整套成绩': 'b414b49d4f6cb8ffe040a2ff8e3d1d23a43ccecec90f0b4cfcf66c9de660b852',
                                                                          '### 2.4 这次学会了多少？': '61bc97ceea38c612b8b882c82e621de7c82c4a091f4b5c428a450345eb55d8ac'}}

MD_SOURCE_SHA_BY_FILE['02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb'] = {'# YOLO26：从图片数车到视频过线': 'ab12e530b4f340df8e6e25a197d3e34c37a48f44e5ba8d5a24e364e3c83cb959',
 '## 1. 数据集介绍：照片练检测，视频验过线': '91f39b95f5fe5526319c3af29730bf6adb0b6d4528042584d2cb726fb53226cc',
 '## 2. 数据准备：导入并核对标注': 'ed6f2e4db1a15c647f2a52b3eaeda63f6329320f30b1f844053bdeda6b865b56',
 '## 3. 模型训练：先看起点，再微调': 'b76f5c735b057fd0dee1133d73d0aa9cd36b545115e2dcd4b2e14196f24efa88',
 '### 3.2 选择怎么跑：重载或训练': '18fbd0fd2b07b7b91048b5bbbf5a980810b12d5d28657156dd2c819cc9706550',
 '## 4. 检测验收：类别对不对，框准不准？': 'f4a887545c7fbc05842dd82be8841ee7f86f10029ba8064c461f8cdf77c51d44',
 '## 5. 单帧计数：总数对，不代表类别也对': '4e48d3f10e8922466913f5ed4696151fa2aebe6ea5c5ddf20e64a07eb09aff59',
 '## 6. 视频：先跟踪同一辆车，再判断是否过线': '792e5f1a01fd8f5faafa52d8602139cf4dd83b51a99e18af33882b40740fb00a',
 '## 7. 读懂验收结果，再换真实道路视频': '7b814708f75791c878762dae0e53649b487e14ac730f39f8d1fcc82a08668cb1',
 '## 练习：改一个条件，再验一次': 'f52ed3df741c73c4a4d3d5365696a3ec906057af9aa7e20514ed317498c40e12'}

# PyTorch sentiment lessons: word vectorization, then contextual encoding.
MD_EN_BY_FILE['03-nlp-sentiment-analysis/notebooks/01-nlp-overview.ipynb'] = {'# 情感分类导读：从一条评论开始': '# Sentiment classification: start with one review\n'
                     '\n'
                     '“The acting was great, but the plot was dull” contains praise and criticism. The goal '
                     'is to label the **whole review**, not each word. Start by tokenizing it, keeping words '
                     'such as “not” and preserving word order. Then take two steps: **02 Word '
                     'vectorization** gives each token a vector. **03 Contextual encoding** reads the '
                     'sequence and classifies the review.',
 '## 分词是准备，不是理解': '## Tokenization prepares the text; it does not interpret it\n'
                  '\n'
                  'Split a review into tokens and keep their order. In particular, do not drop negation '
                  'words: “not bad” can mean the opposite of “bad.” Tokens alone do not tell us whether the '
                  'reviewer liked the whole thing. The next three lines are examples, not test results.'}
MD_SOURCE_SHA_BY_FILE['03-nlp-sentiment-analysis/notebooks/01-nlp-overview.ipynb'] = {'# 情感分类导读：从一条评论开始': '433310442b07391d5017559961518e2ee94f493ac1d40ce91856cfebce08f94e',
 '## 分词是准备，不是理解': 'f7c7c4125a191cf462e7e0d0f85cbf205c317f9879df3acfe1f360884698a48b'}

MD_EN_BY_FILE['03-nlp-sentiment-analysis/notebooks/02-word-embeddings.ipynb'] = {'# 第一段：词向量化，把词变成数字': '# Stage 1: word vectorization, from tokens to numbers\n'
                      '\n'
                      '**Question:** The model cannot read the word “acting” directly. What goes in? '
                      'Tokenize the review, then use a vocabulary to assign IDs. An ID is a row number, not '
                      'a measure of meaning. Looking up that row gives a **64-dimensional vector**.\n'
                      '\n'
                      'Word2Vec learns a static table from the training text. A given word looks up **the '
                      'same row** in two different sentences. The next lesson builds a representation that '
                      'depends on the rest of the sentence.',
 '## 1. 用训练集训练 Word2Vec：从邻词学习': '## 1. Train Word2Vec on training text: learn from neighbors\n'
                                '\n'
                                'This lesson uses Skip-gram: given a center word, learn to predict nearby '
                                'words. CBOW goes the other way, predicting the center word from nearby '
                                'words. Word2Vec trains on the CPU without sentiment labels. Words used in '
                                'similar contexts can be close, even when they are opposites.',
 '## 2. 把词 ID 当作行号：在 PyTorch 里查表': '## 2. Use the token ID as a row number in PyTorch\n'
                                   '\n'
                                   'One-hot marks a single coordinate for a word. A dense vector is a whole '
                                   'learned row in the embedding table. Here PyTorch loads and freezes the '
                                   'Word2Vec table just to show lookup. **The LSTM in Lesson 03 does not '
                                   'load this table.** It builds its own vocabulary and trains its own '
                                   'embedding layer with the classifier.',
 '## 3. 相似不等于同义，平均也不保留语序': '## 3. Similarity is not agreement, and averaging loses word order\n'
                           '\n'
                           'First read the neighbors of “movie.” Then compare **“I liked the acting but not '
                           'the plot.”** with **“I liked the plot but not the acting.”** The tokens and '
                           'their counts match; only their positions change. Averaging their word vectors '
                           'gives the same result.\n'
                           '\n'
                           'What the reviewer likes has changed, but the mean cannot show it. The next '
                           'section measures the largest difference across the 64 dimensions and plots both '
                           'vectors as color strips. This checks word-order information, not sentiment '
                           'accuracy.',
 '## 练习：为什么平均法看不出这两句不同？': '## Exercise: why does averaging miss the difference?\n'
                          '\n'
                          'Pass the two reviews in Section 3 to `sentence_vector()` and check the result '
                          'with `np.allclose(a, b, atol=1e-6)`. What does the code do if you replace one '
                          'word with an unfamiliar one?\n'
                          '\n'
                          'Next: [contextual encoding](03-lstm-sentiment.ipynb). Use the same pair of '
                          'sentences to see whether the bidirectional LSTM still gives them the same review '
                          'representation.',
 '## 4. 可视化一个投影': '## 4. Visualize a projection\n'
                  '\n'
                  'This two-dimensional PCA projection is a lossy view of the embedding space.\n'
                  'Nearby points on the chart do not prove semantic equivalence.\n'
                  '\n'
                  '**Read the second chart:** Each tile is one vector component, and both rows share a '
                  'scale. A and B only change word order. If the rows look nearly identical, averaging has '
                  'lost that order.'}
MD_SOURCE_SHA_BY_FILE['03-nlp-sentiment-analysis/notebooks/02-word-embeddings.ipynb'] = {'# 第一段：词向量化，把词变成数字': '97606b519d98ca05338fc9f367b4512ceebbf99f798e6702bf00f8f733c1a826',
 '## 1. 用训练集训练 Word2Vec：从邻词学习': '64a245f11d9beefd1d75e612ef01c4e6f1578db5b47bc79c6de5d4f0f53c6338',
 '## 2. 把词 ID 当作行号：在 PyTorch 里查表': 'df63c3f79a2059ac83b5095e6cce8b3e966519eb8192da1d0298057efb389f31',
 '## 3. 相似不等于同义，平均也不保留语序': '52ca4711cd1ef68dfecbcba13b3cbf1284e475995b8f1cd361302ab2d4344e9c',
 '## 练习：为什么平均法看不出这两句不同？': '56523ef73eeb39e11b94cbe3ff382a326deae397a0364fa06dc3ab4afd6b26de',
 '## 4. 可视化一个投影': '036a622612eba67b0df583e8011c2557584a2331403592c564cc2073a1c89bea'}

MD_EN_BY_FILE['03-nlp-sentiment-analysis/notebooks/03-lstm-sentiment.ipynb'] = {'# 第二段：上下文编码，用双向 LSTM 判断情感': '# Stage 2: contextual encoding and sentiment with a bidirectional LSTM\n'
                              '\n'
                              '[Lesson 02](02-word-embeddings.ipynb) looked up vectors for individual words, '
                              'but averaging forgot their order. Now pass the **ordered sequence of word '
                              'vectors** to a bidirectional LSTM. It summarizes the review using its '
                              'context, and the classifier predicts negative or positive sentiment.\n'
                              '\n'
                              'This lesson trains on IMDb movie reviews. The final prediction examples are '
                              'separate from the test score. The embedding layer is trained from scratch; it '
                              'does not load the previous lesson’s Word2Vec table.\n'
                              '\n'
                              '### Same words, different order: why does it matter?\n'
                              '\n'
                              '| Step | A: I liked the acting but not the plot. | B: I liked the plot but '
                              'not the acting. |\n'
                              '| --- | --- | --- |\n'
                              '| Look up Word2Vec vectors | “Acting” and “plot” have fixed vectors | The '
                              'same vectors appear in different positions |\n'
                              '| Average those vectors | One 64-dimensional vector | Nearly identical to A '
                              '|\n'
                              '| Read in order with a bidirectional LSTM | One 128-dimensional review '
                              'representation | Different from A; see the measured heatmap in Section 5 |\n'
                              '| Predict the final label | Negative | Negative |\n'
                              '\n'
                              'The saved Word2Vec and LSTM checkpoints were used for this comparison. '
                              '**Changing word order can change the representation without changing the '
                              'predicted label.** These mixed reviews are not labeled test samples.',
 '## 1. 准备输入：编号、补齐、保留有效长度': '## 1. Prepare input: IDs, padding and valid lengths\n'
                            '\n'
                            'Build the vocabulary from training reviews only. `<pad>` (ID 0) makes different '
                            'sequences the same length. `<unk>` (ID 1) stands for unseen words. Keep up to '
                            '200 tokens per review in the classroom run and store the valid length after '
                            'truncation. Keep negation words, and never expand the vocabulary using test '
                            'reviews.',
 '## 2. 用上下文编码整条评论：向量 → 双向 LSTM → 情感': '## 2. Encode the whole review: vectors → bidirectional LSTM → '
                                       'sentiment\n'
                                       '\n'
                                       '1. **Look up:** Get a 64-dimensional vector for each token ID, '
                                       'without reordering the tokens.\n'
                                       '2. **Encode:** Read left to right and right to left. Valid lengths '
                                       'let the LSTM skip padding. Join the two final 64-dimensional states '
                                       'into one **128-dimensional review representation**.\n'
                                       '3. **Classify:** A linear layer produces two scores, one for '
                                       'negative and one for positive. Training uses cross-entropy.\n'
                                       '\n'
                                       'The opening table compares the joined 128-dimensional '
                                       'representations, not the final two class scores.',
 '## 3. 训练：训练集更新参数，验证集选权重': '## 3. Train on one split and choose weights on another\n'
                            '\n'
                            'Compute two scores per review, then cross-entropy and gradients to update the '
                            'parameters. Select the checkpoint using validation accuracy after each epoch. '
                            'Use the labeled holdout only for final scoring, not for choosing the epoch.',
 '## 4. 测试：先重载最佳权重，再看留出集': '## 4. Test: reload the best checkpoint, then evaluate the holdout\n'
                           '\n'
                           "The output below reports the retrained model's accuracy on **1,000 labeled "
                           'holdout reviews**. A training curve is not a substitute for this check. Do not '
                           'compare the number directly with the Chinese course, which uses a different '
                           'corpus.',
 '## 5. 预测：能读顺序，也会读错转折': '## 5. Predict: word order helps, but the model can still miss a turn\n'
                         '\n'
                         'Read the examples before looking at the labels and scores. The third review ends '
                         'on “not bad at all,” but the saved English run still predicts **negative '
                         '(0.989)**. This is a useful error to discuss, not a labeled test result. A large '
                         'softmax score does not guarantee the prediction is correct.\n'
                         '\n'
                         '**Read the heatmap:** The rows are the review representations for A and B from the '
                         'opening table. The divider separates the 64 dimensions from each direction. A '
                         'color change means a component changed, not that the sentiment label changed.',
 '## 6. 动手练习：只加一个「不」': '## 6. Hands-on exercise: add just one “not”\n'
                       '\n'
                       'First predict what will happen to the positive score when “This movie is good” '
                       'becomes “This movie is not good.” Run the cell and compare both scores. If the label '
                       'does not flip, check how much the scores move. If they move in the opposite '
                       'direction, treat it as a result worth investigating. Both sentences share a 0–1 '
                       'scale. Compare bars of the same color before checking whether the predicted label '
                       'flips.\n'
                       '\n'
                       'This probes how the model reacts; it is not an accuracy test. Keep the vocabulary, '
                       'maximum length, architecture, class mapping and weights together to reproduce '
                       'predictions. The optional SST-2 checkpoint is a separate model, not another epoch of '
                       'this LSTM.'}
MD_SOURCE_SHA_BY_FILE['03-nlp-sentiment-analysis/notebooks/03-lstm-sentiment.ipynb'] = {'# 第二段：上下文编码，用双向 LSTM 判断情感': '91423bcac18b461fb851d240997871f367a4b8b2a7b43a698f8f8345eddc2225',
 '## 1. 准备输入：编号、补齐、保留有效长度': 'f6e024aa404abcfb070ea7a01493a5716ff1cfa890dec55f72e68ab9e3d729c3',
 '## 2. 用上下文编码整条评论：向量 → 双向 LSTM → 情感': '0ecd5e996f837636a616d1822909a4515ee38deaccd9a2dbef48958ded609814',
 '## 3. 训练：训练集更新参数，验证集选权重': '237843990d8c31c2b43c846b5b061fea0e11567576d08de0f71a9383911b673f',
 '## 4. 测试：先重载最佳权重，再看留出集': '57057da95e5b2c20101c4ca545cb7dba45d72a9fe121f1c2dabf60483d5af54b',
 '## 5. 预测：能读顺序，也会读错转折': '6297a087fe0ae7dd2aa32ed57c36fd4f42db64d683410f3c98138b0cace00154',
 '## 6. 动手练习：只加一个「不」': '7c1b1ef20f13fcd0cf3c0275eef0aa3e5c13e80ba0e130c8ba615c46061fa927'}

LINE_EN_BY_FILE['03-nlp-sentiment-analysis/notebooks/03-lstm-sentiment.ipynb']['negation_examples = ["房间干净。", "房间不干净。"]'] = 'negation_examples = ["This movie is good.", "This movie is not good."]'

# Visualization labels for the matched sentiment lessons.
LINE_EN_BY_FILE.setdefault('03-nlp-sentiment-analysis/notebooks/02-word-embeddings.ipynb', {}).update({'order_examples = ["我喜欢房间，不喜欢服务。", "我喜欢服务，不喜欢房间。"]': 'order_examples = ["I liked the acting but not the '
                                                      'plot.", "I liked the plot but not the acting."]',
 'order_title = "词相同、语序不同：取平均后的 64 维向量"': 'order_title = "Same words, different order: 64-dimensional means"',
 'order_dimension = "向量维度"': 'order_dimension = "Vector dimension"',
 'order_scale = "分量值"': 'order_scale = "Component value"',
 'order_error = "A、B 均值向量最大分量差："': 'order_error = "Maximum component difference between A and B:"'})
LINE_EN_BY_FILE.setdefault('03-nlp-sentiment-analysis/notebooks/03-lstm-sentiment.ipynb', {}).update({'context_examples = ["我喜欢房间，不喜欢服务。", "我喜欢服务，不喜欢房间。"]': 'context_examples = ["I liked the acting but not the '
                                                        'plot.", "I liked the plot but not the acting."]',
 'context_title = "词相同、语序不同：LSTM 的 128 维评论表示"': 'context_title = "Same words, different order: LSTM review '
                                                'representations"',
 'context_axis = "向前 64 维  |  向后 64 维"': 'context_axis = "64 forward dimensions  |  64 backward dimensions"',
 'context_scale = "状态分量值"': 'context_scale = "State component value"',
 'context_distance = "A、B 评论表示的 L2 距离："': 'context_distance = "L2 distance between review representations A '
                                          'and B:"',
 'negation_title = "只加一个「不」：模型分数怎么变？"': 'negation_title = "Add one word: how does “not” change the scores?"',
 'negation_axis = "模型分数（不是准确率）"': 'negation_axis = "Model score (not accuracy)"'})

MD_EN_BY_FILE['02-cv-object-detection/notebooks/01-yolo11-rock-paper-scissors.ipynb']['### 1.3 打印样例：同一张图经过三种标注格式'] = ('### 1.3 Print a Real Example Across the Three Label Formats\n'
 '\n'
 'Compare the **same Rock validation photo** in the original ZIP and the converted files. The VOC excerpt '
 'shows the size, class and box. COCO joins records with `image_id` and `category_id`. The YOLO label shares '
 'its filename stem with the JPG. In `data.yaml`, `<dataset-root>` masks only the local path. The real '
 'training config is unchanged. The display cell reads a saved excerpt, so it does not need the ZIP.')
MD_SOURCE_SHA_BY_FILE['02-cv-object-detection/notebooks/01-yolo11-rock-paper-scissors.ipynb']['### 1.3 打印样例：同一张图经过三种标注格式'] = '7bc4681e8d62994b1f7fa28c318c676ae964a2746b27964b468928a0f0a53d3b'
LINE_EN_BY_FILE['02-cv-object-detection/notebooks/01-yolo11-rock-paper-scissors.ipynb'].update({'print("1. 原始 VOC XML（节选）")': 'print("1. Original VOC XML (excerpt)")',
 'print("2. 中间 COCO JSON（同一张图的记录）")': 'print("2. Intermediate COCO JSON (records for the same image)")',
 'print("3. YOLO 标签（类别、归一化中心 x/y、宽/高）")': 'print("3. YOLO label (class, normalized center x/y, '
                                          'width/height)")',
 'print("4. 训练入口 data.yaml（隐藏本机根目录）")': 'print("4. Training data.yaml (local root masked)")'})

MD_EN_BY_FILE['02-cv-object-detection/notebooks/01-yolo11-rock-paper-scissors.ipynb']['### 2.5 多训练几轮：1 轮与 5 轮对比'] = ('### 2.5 Train longer: one epoch versus five\n'
 '\n'
 'Both runs start **from the same official COCO checkpoint**, not from the one-epoch result. The split, '
 '192-pixel input, batch size eight, seed and model are unchanged. The learning-rate schedule follows the '
 'total epoch budget, so its trajectory also changes. The five-epoch run saves `best.pt` by validation '
 'performance, not by the test set.\n'
 '\n'
 '```bash\n'
 'uv run python 02-cv-object-detection/scripts/train_ultralytics_yolo11_rps.py \\\n'
 '  --run-dir 02-cv-object-detection/outputs/ultralytics-yolo11-rps/my-5ep-run \\\n'
 '  --epochs 5 --imgsz 192 --batch 8\n'
 '```\n'
 '\n'
 '**Start with the Paper row.** The same three validation photos and 0.25 display threshold are used. Count '
 'a match only if the predicted class is correct and the box has at least 0.50 IoU with the label. Extra '
 'boxes are counted separately. Then read the full validation scores, not just the pictures. Held-out scores '
 'are a retrospective comparison, not a way to choose the epoch budget or a substitute for a new independent '
 'test set.\n'
 '\n'
 '**Result:** The one-epoch model misses Paper; the five-epoch model matches the label on the same photo '
 '(confidence 0.910, IoU 0.914). This example improved, but it does not prove reliable detection of every '
 'Paper gesture. The same set also contains a regression: Scissors is correct after one epoch but mislabeled '
 'as Paper after five. Higher overall scores do not mean each prediction improved.\n'
 '\n'
 '**Borrow the vehicle lesson’s acceptance check: the box can be right even when the class is wrong.** The '
 'output also shows the best box IoU regardless of class. If it passes the threshold but same-class IoU is '
 'zero, check for a class error rather than just a missed box.')
MD_SOURCE_SHA_BY_FILE['02-cv-object-detection/notebooks/01-yolo11-rock-paper-scissors.ipynb']['### 2.5 多训练几轮：1 轮与 5 轮对比'] = '3bd5d02bcf598375e5350081bfcbf168a548d366fee49ec769cfd959f30db18e'
LINE_EN_BY_FILE['02-cv-object-detection/notebooks/01-yolo11-rock-paper-scissors.ipynb'].update({'print(f"显示阈值 {budget[\'confidence\']:.2f} | 同类匹配 IoU ≥ {budget[\'match_iou\']:.2f}")': 'print(f"Display '
                                                                                         'threshold '
                                                                                         "{budget['confidence']:.2f} "
                                                                                         '| same-class match '
                                                                                         'IoU ≥ '
                                                                                         '{budget[\'match_iou\']:.2f}")',
 'match = "命中" if result["correct_match"] else "未命中"': 'match = "match" if result["correct_match"] else '
                                                       '"miss"',
 'return f"{match}，置信度 {conf}，IoU {result[\'best_same_class_iou\']:.3f}，额外框 {result[\'extra_detections\']}"': 'return '
                                                                                                              'f"{match}, '
                                                                                                              'conf '
                                                                                                              '{conf}, '
                                                                                                              'IoU '
                                                                                                              "{result['best_same_class_iou']:.3f}, "
                                                                                                              'extra '
                                                                                                              'boxes '
                                                                                                              '{result[\'extra_detections\']}"',
 'print(f"{row[\'class\']}: 1 轮 [{format_example(row[\'one\'])}] → 5 轮 [{format_example(row[\'five\'])}]")': 'print(f"{row[\'class\']}: '
                                                                                                             '1 '
                                                                                                             'epoch '
                                                                                                             "[{format_example(row['one'])}] "
                                                                                                             '→ '
                                                                                                             '5 '
                                                                                                             'epochs '
                                                                                                             '[{format_example(row[\'five\'])}]")',
 'for split, label in (("validation", "验证"), ("test", "留出测试")):': 'for split, label in (("validation", '
                                                                  '"Validation"), ("test", "Held-out '
                                                                  'test")):',
 'print(f"{label} ({b[\'images\']} 张): mAP50 {a[\'AP50\']:.1%} → {b[\'AP50\']:.1%} | "': 'print(f"{label} '
                                                                                         "({b['images']} "
                                                                                         'images): mAP50 '
                                                                                         "{a['AP50']:.1%} → "
                                                                                         "{b['AP50']:.1%} | "
                                                                                         '"'})

MD_EN_BY_FILE['02-cv-object-detection/notebooks/01-yolo11-rock-paper-scissors.ipynb']['### 2.6 换自己的照片：只推理，不重训'] = ('### 2.6 Try your own photo: predict without retraining\n'
 '\n'
 'Run the local-photo helper from the repository root. Replace the example photo path. The script defaults '
 'to the saved five-epoch `best.pt`. If you trained to another path, pass your checkpoint with `--weights`. '
 'The script does not download a model or train it.\n'
 '\n'
 '```bash\n'
 'uv run python 02-cv-object-detection/scripts/predict_yolo11_rps_image.py \\\n'
 '  "/path/to/your-photo.jpg" --conf 0.25 \\\n'
 '  --out 02-cv-object-detection/outputs/ultralytics-yolo11-rps/my-photo.jpg\n'
 '```\n'
 '\n'
 'Find the annotated photo in the output directory printed by the command. **First ask whether the box lands '
 'on the hand, then check the class.** To compare thresholds, change only `conf`. Without human labels for '
 'your photo, these are predictions, not an accuracy estimate.')
MD_SOURCE_SHA_BY_FILE['02-cv-object-detection/notebooks/01-yolo11-rock-paper-scissors.ipynb']['### 2.6 换自己的照片：只推理，不重训'] = '4861c0bcd4dabe63dc7895693b959377ba5dddeb3eefe37f05eff1cd9dc0b02c'
LINE_EN_BY_FILE['02-cv-object-detection/notebooks/01-yolo11-rock-paper-scissors.ipynb']['print(f"  {state} {row[\'class\']}: 预测={classes} | 不看类别的最佳框 IoU {any_class_iou:.3f}")'] = 'print(f"  {state} {row[\'class\']}: predicted={classes} | Best box IoU regardless of class {any_class_iou:.3f}")'

# Vehicle notebook: group the three stages and show one checked label.
MD_EN_BY_FILE['02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb']['# YOLO26：从图片数车到视频过线'] = ('# YOLO26: from counting boxes to counting crossings\n'
 '\n'
 'One car appears in 30 consecutive frames. Is that 30 cars, or one? The lesson has three parts: data, '
 'model, and crossing counts.\n'
 '\n'
 '| Part | What to do | What comes out |\n'
 '| --- | --- | --- |\n'
 '| **1. Data preparation** | Inspect real photos and labels; check classes, coordinates and splits | YOLO '
 'labels and a `data.yaml` the model can read |\n'
 '| **2. Model training and single-image checks** | Inspect the COCO baseline, fine-tune or reload weights, '
 'then check boxes and counts | Saved weights, test detection scores and paired image count errors |\n'
 '| **3. Tracking and line-crossing counts** | Follow the same vehicle across frames, detect crossings and '
 'check total, direction and class | A crossing report that shows where the count went wrong |\n'
 '\n'
 '**Classroom walkthrough:** Read the saved single-image counts in 2.4 and the direction check in 3.2. '
 '**Hands-on run:** Import data using the [module guide](../README.md#start-with-the-notebooks). You can '
 'reload an existing checkpoint; leaving it unset starts five training epochs by default.')
MD_SOURCE_SHA_BY_FILE['02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb']['# YOLO26：从图片数车到视频过线'] = 'e79e951b9437be66671a94a3181780b6bf3a1ae3a587cbdef42ec1c2aa1f6a83'
MD_EN_BY_FILE['02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb'].pop('## 1. 数据集介绍：照片练检测，视频验过线')
MD_SOURCE_SHA_BY_FILE['02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb'].pop('## 1. 数据集介绍：照片练检测，视频验过线')
MD_EN_BY_FILE['02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb']['## 1. 数据准备'] = ('## 1. Data Preparation\n'
 '\n'
 '### 1.1 Photos for detection, video for crossings\n'
 '\n'
 '| Data | What it is for |\n'
 '| --- | --- |\n'
 '| 6,565 real photos from [Vehicle-counting '
 'v4](https://universe.roboflow.com/vehicle-counting-rtvul/vehicle-counting-tksu5/dataset/4) | Boxes for '
 'five vehicle classes: 4,708 training, 1,661 validation and 196 test images. |\n'
 '| A nine-second synthetic clip with known directions | Made from real vehicle crops. We know how many '
 'should cross each way. It is **not road footage**. |\n'
 '\n'
 'Training images update the weights. Validation images track training and support the paired count '
 'comparison. Test images check the final detections. The splits serve different purposes.')
MD_SOURCE_SHA_BY_FILE['02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb']['## 1. 数据准备'] = '98490b499d2a46c71c6ce59e27df1f37ff6c56c13229850412bfcac4cbe2e4d7'
MD_EN_BY_FILE['02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb'].pop('## 2. 数据准备：导入并核对标注')
MD_SOURCE_SHA_BY_FILE['02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb'].pop('## 2. 数据准备：导入并核对标注')
MD_EN_BY_FILE['02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb']['### 1.2 导入并核对标注'] = ('### 1.2 Import and inspect the labels\n'
 '\n'
 'Use the [data guide](../data/README.md) to import the dataset. Then check two things: **how many images '
 'are in each split**, and **whether the sample boxes fit the right vehicles**. A YOLO label row contains '
 'class ID, center x, center y, width and height. The last four are relative to the image size.\n'
 '\n'
 'See `provenance.json` for the source and conversion notes. The original splits may still contain near '
 'duplicates. A test score here is not evidence for a new road.')
MD_SOURCE_SHA_BY_FILE['02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb']['### 1.2 导入并核对标注'] = '94fe0400a8bdca17fb7624c0f6201e6d37c74fd5d34c7efd319aea325ad04d54'
MD_EN_BY_FILE['02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb'].pop('## 3. 模型训练：先看起点，再微调')
MD_SOURCE_SHA_BY_FILE['02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb'].pop('## 3. 模型训练：先看起点，再微调')
MD_EN_BY_FILE['02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb']['## 2. 模型训练与单帧验收'] = ('## 2. Model Training and Single-Image Checks\n'
 '\n'
 '### 2.1 The pretrained model already recognizes vehicles\n'
 '\n'
 'The COCO weights in `yolo26n.pt` already recognize bicycles, cars, buses, trucks and motorcycles. '
 "Fine-tuning adapts the model to this dataset's viewpoints, small distant vehicles and occlusion. Match "
 'COCO and course labels by **name**, not by numeric ID.\n'
 '\n'
 'Use the same 12 validation images before and after fine-tuning, both at 320 pixels and a confidence '
 'threshold of 0.25. Section 2.4 compares the results.')
MD_SOURCE_SHA_BY_FILE['02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb']['## 2. 模型训练与单帧验收'] = '34b5f1cbd5a792095f6264520753d7ead1f589d8aca31469975d48bf77e9fca1'
MD_EN_BY_FILE['02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb'].pop('### 3.2 选择怎么跑：重载或训练')
MD_SOURCE_SHA_BY_FILE['02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb'].pop('### 3.2 选择怎么跑：重载或训练')
MD_EN_BY_FILE['02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb']['### 2.2 选择怎么跑：重载或训练'] = ('### 2.2 Choose a run: reuse weights or train\n'
 '\n'
 '- **Classroom replay:** Set `VEHICLE_CHECKPOINT` to a trained `best.pt` before running. Keep `args.yaml` '
 'in its original run folder. The notebook reloads the model and proceeds to evaluation and counting. The '
 'saved outputs below use this route.\n'
 '- **Hands-on fine-tuning:** Leave `VEHICLE_CHECKPOINT` unset to start from the same COCO weights and train '
 'for five epochs by default.\n'
 '- **Environment check only:** `COURSE_SMOKE=1` uses COCO8 and produces no vehicle test or crossing '
 'scores.\n'
 '\n'
 'If you reload weights, the training curve belongs to the original run, not the current one.')
MD_SOURCE_SHA_BY_FILE['02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb']['### 2.2 选择怎么跑：重载或训练'] = 'b054d92889ad2d100cc3256001a938ed2e8890145b46850d203b2c2e5fdd34f6'
MD_EN_BY_FILE['02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb'].pop('## 4. 检测验收：类别对不对，框准不准？')
MD_SOURCE_SHA_BY_FILE['02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb'].pop('## 4. 检测验收：类别对不对，框准不准？')
MD_EN_BY_FILE['02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb']['### 2.3 检测验收：类别对不对，框准不准？'] = ('### 2.3 Check detection: are the classes and boxes right?\n'
 '\n'
 'Evaluate the final model on the 196 test images. AP50 uses a box overlap threshold of 0.50 IoU; AP50–95 '
 'averages across several overlap thresholds, including stricter ones. These scores evaluate **detections**, '
 'not the number of cars in one image or the accuracy of video crossing counts.')
MD_SOURCE_SHA_BY_FILE['02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb']['### 2.3 检测验收：类别对不对，框准不准？'] = '9cadb62bb59813953f10aec6f89db867043c73e3c2304cfaa96531a45d0632b3'
MD_EN_BY_FILE['02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb'].pop('## 5. 单帧计数：总数对，不代表类别也对')
MD_SOURCE_SHA_BY_FILE['02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb'].pop('## 5. 单帧计数：总数对，不代表类别也对')
MD_EN_BY_FILE['02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb']['### 2.4 单帧计数：总数对，不代表类别也对'] = ('### 2.4 Count one frame: the total can be right while the classes are wrong\n'
 '\n'
 'There is one car and one bicycle. The model reports two cars. The **total error is zero**. But there is '
 'one extra car and one missing bicycle, so the **sum of the absolute class errors is two**.\n'
 '\n'
 'Use the same 12 validation images and threshold for both models. In the saved run, the mean absolute total '
 'error fell from **1.00 to 0.83 vehicles per image**. The mean per-image sum of absolute class errors fell '
 'from **1.50 to 1.00**. These results describe these images, not the video or real roads.')
MD_SOURCE_SHA_BY_FILE['02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb']['### 2.4 单帧计数：总数对，不代表类别也对'] = 'ebaf5bf2aad1459eeec9de0d0456032a1d2eadd95a0d85c9caa50f136b9ce031'
MD_EN_BY_FILE['02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb'].pop('## 6. 视频：先跟踪同一辆车，再判断是否过线')
MD_SOURCE_SHA_BY_FILE['02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb'].pop('## 6. 视频：先跟踪同一辆车，再判断是否过线')
MD_EN_BY_FILE['02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb']['## 3. 跟踪与过线计数'] = ('## 3. Tracking and Line-Crossing Counts\n'
 '\n'
 '### 3.1 Follow an ID and count a change of side\n'
 '\n'
 '**Tracking tells us which vehicle it is.** ByteTrack links boxes across frames and assigns a track ID. A '
 'box is one observation. Seeing the same ID again does not increase the count.\n'
 '\n'
 '**Line crossing tells us whether it passed.** Use the bottom center of the box as the vehicle position. '
 'Treat points within one pixel of the line as neutral. Count only a change from one side to the other, once '
 'per ID. For example:\n'
 '\n'
 '| Positions of ID 7 | Count |\n'
 '| --- | --- |\n'
 '| Below → touches the line → below | 0: no crossing |\n'
 '| Below → touches the line → above | 1: moved to the other side |\n'
 '| Above → back below (still ID 7) | No extra count |\n'
 '\n'
 'Start with the synthetic clip and its known counts. Inspect the yellow line and tracks, then compare '
 'direction, class and total. An invalid video you explicitly select raises an error rather than falling '
 'back to the demo.')
MD_SOURCE_SHA_BY_FILE['02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb']['## 3. 跟踪与过线计数'] = 'ed5aadfee839a9eb58bd409a9dd7a5de2e656e51f39e810237f9e29ee2e990bd'
MD_EN_BY_FILE['02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb'].pop('## 7. 读懂验收结果，再换真实道路视频')
MD_SOURCE_SHA_BY_FILE['02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb'].pop('## 7. 读懂验收结果，再换真实道路视频')
MD_EN_BY_FILE['02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb']['### 3.2 读懂验收结果：总数和方向分别看'] = ('### 3.2 Check total and direction separately\n'
 '\n'
 '| Direction | Ground truth | Predicted | Difference |\n'
 '| --- | ---: | ---: | ---: |\n'
 '| Forward | 4 | 5 | +1 |\n'
 '| Backward | 2 | 1 | −1 |\n'
 '| Total | 6 | 6 | 0 |\n'
 '\n'
 '**The total is correct, but the direction check fails.** The class breakdown puts the error in bus '
 'directions. Six vehicles divided by nine seconds in minutes gives 40 vehicles per minute. That is just a '
 'rate for this synthetic clip, not measured road traffic.\n'
 '\n'
 '### 3.3 Use your own video\n'
 '\n'
 ' Set `TRAFFIC_VIDEO` before running. The default line spans the frame at 55% of the frame height from the '
 'top. Set `TRAFFIC_LINE_RATIO=0.4` to move it to 40%. Hand-label direction and class for a short segment, '
 'then compare. With no manual labels, the report contains predictions only.')
MD_SOURCE_SHA_BY_FILE['02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb']['### 3.2 读懂验收结果：总数和方向分别看'] = '149762dea688a853e5d13cc37ca593224b7c1cfdd642f0bb726fc197f3a761cd'
MD_EN_BY_FILE['02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb']['### 1.3 打印一条真实标签：从比例还原到像素框'] = ('### 1.3 Print a real label and recover the pixel box\n'
 '\n'
 'This export already uses YOLO format, so unlike the gesture lesson in 01 it does not need a VOC '
 'conversion. The cell takes the first validation JPG with a `car` label and prints one row from its '
 'matching `.txt` file. The first number is the class ID. The next four are the normalized center and size. '
 'Multiply by the image dimensions and convert the center and size to two corners. **A photo can have a '
 'separate label row for each vehicle; this cell shows one box only.**')
MD_SOURCE_SHA_BY_FILE['02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb']['### 1.3 打印一条真实标签：从比例还原到像素框'] = '74f5d7445f9e8d5e57135981fcbd5e4c12d77be6b431e0b3cc38c2db589eab18'
LINE_EN_BY_FILE['02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb'].update({'print("COCO8 诊断不读取车辆标注。")': 'print("COCO8 diagnostics skip vehicle labels.")',
 'print("像素框 [左, 上, 右, 下]：", [round(p, 1) for p in corners])': 'print("Pixel box [left, top, right, '
                                                               'bottom]:", [round(p, 1) for p in corners])',
 'print(f"原始 YOLO 行：{row}")': 'print(f"YOLO label line: {row}")',
 'print(f"同名标签：{txt.name}")': 'print(f"Matching label file: {txt.name}")',
 'print(f"类别：{category} = {config[\'names\'][int(category)]}")': 'print(f"Class: {category} = '
                                                                 '{config[\'names\'][int(category)]}")',
 'print(f"验证图：{img.name} | {width} × {height} 像素")': 'print(f"Validation image: {img.name} | {width} × '
                                                     '{height} pixels")'})

# Vision input and comparison clarifications.
MD_EN_BY_FILE.setdefault('01-cv-image-classification/notebooks/01-lenet-mnist.ipynb', {})['### 从白底照片式输入到模型能读的图'] = '### From a light-background image to model input\n\n![Off-center input, preprocessing, and measured prediction](../assets/digit-inference-1.png)\n\nThis [off-center fixture](../assets/digit-off-center-1.png) is derived from item 0 of the official MNIST test set. Its label is **7**. It is a reproducible synthetic input, not an external photo or a generalization benchmark.\n\n**Input contract:** one dark digit on a plain light background. Convert to grayscale and invert, threshold to find the strokes, resize the longer side to 20 pixels without stretching, and center the digit on a 28 × 28 black canvas. Apply the training normalization to produce a tensor of shape `[1, 1, 28, 28]` (batch, channels, height, width). Do not reinvert the original black-background MNIST inputs.\n\nActual CPU run with the saved checkpoint from section 9: **prediction 7, softmax score 0.3248**. The model was right here, but its score was only about one third; this is not a calibrated guarantee. Blank images fail explicitly. Multiple digits, shadows, and clutter are outside this simple workflow’s scope.\n\nRun from the repository root without retraining; add `--input /path/to/image.png` to try another image:\n\n```bash\nuv run --locked python 01-cv-image-classification/scripts/digit_input_demo.py --output /tmp/digit-input-demo.png\n```'
MD_SOURCE_SHA_BY_FILE.setdefault('01-cv-image-classification/notebooks/01-lenet-mnist.ipynb', {})['### 从白底照片式输入到模型能读的图'] = '4c02013b27089ab8a6d4dc10389c6f767a5098af834c6f9feb8d610b43f1ab4b'
MD_EN_BY_FILE.setdefault('01-cv-image-classification/notebooks/02-lenet-cifar10.ipynb', {})['### 从 01 的灰度数字走向彩色物体'] = '### From grayscale digits to color objects\n\nMNIST has ten digit classes and one grayscale channel. CIFAR-10 has classes such as airplanes, cars, and birds, and uses 32 × 32 RGB images. We keep the LeNet workflow, but content, channels, and variation within each class all change. **The two accuracy scores do not isolate the effect of color.** To test that effect, compare the same CIFAR-10 images in RGB and as grayscale copied to three channels, holding the rest fixed. The next lesson tries a new recipe on CIFAR-10 rather than changing the task again.'
MD_SOURCE_SHA_BY_FILE.setdefault('01-cv-image-classification/notebooks/02-lenet-cifar10.ipynb', {})['### 从 01 的灰度数字走向彩色物体'] = 'd78a9326e5d848f0a8d615d04256eac8ea664b5762ac27ae0c0f874497c99351'
MD_EN_BY_FILE.setdefault('01-cv-image-classification/notebooks/03-resnet-cifar10.ipynb', {})['### 如何公平解释 LeNet 与 ResNet18 的差距'] = '### How to interpret the LeNet–ResNet18 difference fairly\n\n| Classroom comparison | 02 LeNet | 03 ResNet18 |\n| --- | --- | --- |\n| Test task | First 1,000 images of the official CIFAR-10 test set | The same images |\n| Input and normalization | 32 × 32 RGB with this lesson’s normalization | RGB resized to 224 × 224 with ImageNet normalization |\n| Initialization and training | Random initialization; train every layer | ImageNet pretrained; freeze the backbone and train the head |\n| Measured classroom accuracy | 37.10% | 83.60% |\n\nThis shows that the **whole transfer-learning recipe** worked better in this run. It does not show that network architecture alone added 46.5 percentage points.\n\n**Optional controlled experiment (not required to complete the lesson):** Hold the train and validation indices, input, normalization, optimizer settings, budget, and checkpoint rule fixed. Compare the same ResNet18 initialized at random or from ImageNet. Fine-tune every layer in both variants so freezing does not become another variable. Make choices on validation and record results across multiple seeds. Once the recipe is fixed, report on the untouched test set; do not tune by repeatedly checking its scores.'
MD_SOURCE_SHA_BY_FILE.setdefault('01-cv-image-classification/notebooks/03-resnet-cifar10.ipynb', {})['### 如何公平解释 LeNet 与 ResNet18 的差距'] = '320d078742391029b9ce175fdf91e574e551e184a1110db2629ff3f622094728'

# Sentiment evaluation, isolation and model revision lessons.
# Apply after existing course_en.py translations.
MD_EN_BY_FILE.setdefault('03-nlp-sentiment-analysis/notebooks/03-lstm-sentiment.ipynb', {})['## 7. 读懂留出集：对照基线，再找错例'] = '## 7. Read the holdout: compare a baseline and inspect mistakes\n\nReload the checkpoint selected on validation, and score **the same labeled holdout**, without retraining. Compare the accuracy with the always-majority reference, then read precision, recall and F1 for each class. Macro-F1 gives equal weight to both class F1 scores, so the larger class does not dominate it.\n\n**Read the plot:** rows are true labels and columns are predicted labels. Percentages are calculated within each row, so the diagonal gives per-class recall. Then read the two highest-scoring mistakes. Rounded softmax scores do not guarantee correctness; some actual reviews also express mixed feelings. Use these errors to understand limitations, not to tune repeatedly on the holdout.'
MD_SOURCE_SHA_BY_FILE.setdefault('03-nlp-sentiment-analysis/notebooks/03-lstm-sentiment.ipynb', {})['## 7. 读懂留出集：对照基线，再找错例'] = 'fd34589601af083f816d1b980e563f7328f6976ced2afd27868ddb0c05393424'
BLOCKS_EN_BY_FILE.setdefault('03-nlp-sentiment-analysis/notebooks/03-lstm-sentiment.ipynb', {})['T = {"baseline": "始终猜留出集中多数类的参考线", "accuracy": "留出准确率",\n     "errors": "最高分的两条错判（截取原评论）", "true": "真实标签", "pred": "预测标签",\n     "matrix": "留出集混淆矩阵：格内百分比按真实类别行计算"}\n\nfrom collections import Counter\nimport matplotlib.pyplot as plt\nfrom sklearn.metrics import classification_report, confusion_matrix\n\nmodel.eval()\nscores_batches, truth_batches = [], []\nwith torch.inference_mode():\n    for ids, lengths, truth in test_loader:\n        scores_batches.append(model(ids.to(DEVICE), lengths).softmax(dim=1).cpu().numpy())\n        truth_batches.append(truth.numpy())\nscore_matrix = np.concatenate(scores_batches)\ntruth = np.concatenate(truth_batches)\nassert truth.tolist() == [row["label"] for row in test_rows]\npredicted = score_matrix.argmax(axis=1)\nconfidence = score_matrix.max(axis=1)\ncounts = Counter(truth.tolist())\nbaseline = max(counts.values()) / len(truth)\nreport = classification_report(truth, predicted, labels=[0, 1], target_names=LABELS,\n                               output_dict=True, zero_division=0)\ncm = confusion_matrix(truth, predicted, labels=[0, 1])\nassert abs(report["accuracy"] - test_accuracy) < 1e-9\nprint(f"{T[\'baseline\']}: {max(counts.values())}/{len(truth)} = {baseline:.1%}")\nprint(f"{T[\'accuracy\']}: {report[\'accuracy\']:.1%} | Macro-F1: {report[\'macro avg\'][\'f1-score\']:.3f}")\nfor label in LABELS:\n    row = report[label]\n    print(f"{label}: precision={row[\'precision\']:.3f} | recall={row[\'recall\']:.3f} | "\n          f"F1={row[\'f1-score\']:.3f} | n={int(row[\'support\'])}")\nprint(T["errors"])\nwrong = np.flatnonzero(predicted != truth)\nfor i in wrong[np.argsort(-confidence[wrong], kind="stable")[:2]]:\n    # Use the stable evaluation row, never the predicted score as a correctness claim.\n    excerpt = " ".join(test_rows[i]["text"].split())\n    excerpt = excerpt[:96] + ("…" if len(excerpt) > 96 else "")\n    print(f"#{i + 1}: {T[\'true\']}={LABELS[truth[i]]} | {T[\'pred\']}={LABELS[predicted[i]]} "\n          f"| softmax={confidence[i]:.3f} | {excerpt}")\n\nfig, ax = plt.subplots(figsize=(5.5, 4), layout="constrained")\nax.imshow(cm, cmap="Blues")\nax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=LABELS, yticklabels=LABELS,\n       xlabel=T["pred"], ylabel=T["true"], title=T["matrix"])\nfor true_idx, pred_idx in np.ndindex(cm.shape):\n    support = cm[true_idx].sum()\n    rate = cm[true_idx, pred_idx] / support if support else 0\n    ax.text(pred_idx, true_idx, f"{cm[true_idx, pred_idx]}\\n{rate:.1%}",\n            va="center", ha="center", color="white" if cm[true_idx, pred_idx] > cm.max()/2 else "#152844")\nfig.savefig(OUTPUT / "holdout_confusion_matrix.png", dpi=160)\nplt.show()'] = 'T = {"baseline": "Holdout majority-class reference", "accuracy": "Holdout accuracy",\n     "errors": "Two highest-scoring errors (review excerpts)", "true": "True label",\n     "pred": "Predicted label", "matrix": "Holdout confusion matrix (percentages by true-label row)"}\n\nfrom collections import Counter\nimport matplotlib.pyplot as plt\nfrom sklearn.metrics import classification_report, confusion_matrix\n\nmodel.eval()\nscores_batches, truth_batches = [], []\nwith torch.inference_mode():\n    for ids, lengths, truth in test_loader:\n        scores_batches.append(model(ids.to(DEVICE), lengths).softmax(dim=1).cpu().numpy())\n        truth_batches.append(truth.numpy())\nscore_matrix = np.concatenate(scores_batches)\ntruth = np.concatenate(truth_batches)\nassert truth.tolist() == [row["label"] for row in test_rows]\npredicted = score_matrix.argmax(axis=1)\nconfidence = score_matrix.max(axis=1)\ncounts = Counter(truth.tolist())\nbaseline = max(counts.values()) / len(truth)\nreport = classification_report(truth, predicted, labels=[0, 1], target_names=LABELS,\n                               output_dict=True, zero_division=0)\ncm = confusion_matrix(truth, predicted, labels=[0, 1])\nassert abs(report["accuracy"] - test_accuracy) < 1e-9\nprint(f"{T[\'baseline\']}: {max(counts.values())}/{len(truth)} = {baseline:.1%}")\nprint(f"{T[\'accuracy\']}: {report[\'accuracy\']:.1%} | Macro-F1: {report[\'macro avg\'][\'f1-score\']:.3f}")\nfor label in LABELS:\n    row = report[label]\n    print(f"{label}: precision={row[\'precision\']:.3f} | recall={row[\'recall\']:.3f} | "\n          f"F1={row[\'f1-score\']:.3f} | n={int(row[\'support\'])}")\nprint(T["errors"])\nwrong = np.flatnonzero(predicted != truth)\nfor i in wrong[np.argsort(-confidence[wrong], kind="stable")[:2]]:\n    # Use the stable evaluation row, never the predicted score as a correctness claim.\n    excerpt = " ".join(test_rows[i]["text"].split())\n    excerpt = excerpt[:96] + ("…" if len(excerpt) > 96 else "")\n    print(f"#{i + 1}: {T[\'true\']}={LABELS[truth[i]]} | {T[\'pred\']}={LABELS[predicted[i]]} "\n          f"| softmax={confidence[i]:.3f} | {excerpt}")\n\nfig, ax = plt.subplots(figsize=(5.5, 4), layout="constrained")\nax.imshow(cm, cmap="Blues")\nax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=LABELS, yticklabels=LABELS,\n       xlabel=T["pred"], ylabel=T["true"], title=T["matrix"])\nfor true_idx, pred_idx in np.ndindex(cm.shape):\n    support = cm[true_idx].sum()\n    rate = cm[true_idx, pred_idx] / support if support else 0\n    ax.text(pred_idx, true_idx, f"{cm[true_idx, pred_idx]}\\n{rate:.1%}",\n            va="center", ha="center", color="white" if cm[true_idx, pred_idx] > cm.max()/2 else "#152844")\nfig.savefig(OUTPUT / "holdout_confusion_matrix.png", dpi=160)\nplt.show()'
BLOCKS_EN_BY_FILE['03-nlp-sentiment-analysis/notebooks/04-pretrained-chinese-sentiment.ipynb'].pop('from transformers import pipeline\nimport torch\nmodel_id = "uer/roberta-base-finetuned-jd-binary-chinese"\nDEVICE = ("cuda" if torch.cuda.is_available()\n          else "mps" if torch.backends.mps.is_available()\n          else "cpu")\nclassifier = pipeline("sentiment-analysis", model=model_id, device=DEVICE)\nLABEL_CN = {"negative": "负面", "positive": "正面", "0": "负面", "1": "正面",\n            "LABEL_0": "负面", "LABEL_1": "正面",\n            "positive (stars 4 and 5)": "正面", "negative (stars 1, 2 and 3)": "负面"}\nreviews = ["房间干净，位置方便，前台服务也很热情。",\n           "隔音很差，房间又小，下次不会再来住了。"]\nfor text, result in zip(reviews, classifier(reviews, truncation=True, max_length=512)):\n    label = LABEL_CN.get(result["label"].lower(), result["label"])\n    print(f"{label}（{result[\'score\']:.3f}）：{text}")')
BLOCKS_EN_BY_FILE.setdefault('03-nlp-sentiment-analysis/notebooks/04-pretrained-chinese-sentiment.ipynb', {})['from transformers import pipeline\nimport torch\nmodel_id = "uer/roberta-base-finetuned-jd-binary-chinese"\nDEVICE = ("cuda" if torch.cuda.is_available()\n          else "mps" if torch.backends.mps.is_available()\n          else "cpu")\nclassifier = pipeline("sentiment-analysis", model=model_id, device=DEVICE, revision=\'133367c1beb2d5b04e6df3e7ec218a49575bc437\')\nLABEL_CN = {"negative": "负面", "positive": "正面", "0": "负面", "1": "正面",\n            "label_0": "负面", "label_1": "正面",\n            "positive (stars 4 and 5)": "正面", "negative (stars 1, 2 and 3)": "负面"}\nreviews = ["房间干净，位置方便，前台服务也很热情。",\n           "隔音很差，房间又小，下次不会再来住了。"]\nfor text, result in zip(reviews, classifier(reviews, truncation=True, max_length=512)):\n    label = LABEL_CN.get(result["label"].lower(), result["label"])\n    print(f"{label}（{result[\'score\']:.3f}）：{text}")'] = 'from transformers import pipeline\nimport torch\nmodel_id = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"\nDEVICE = ("cuda" if torch.cuda.is_available()\n          else "mps" if torch.backends.mps.is_available()\n          else "cpu")\nclassifier = pipeline("sentiment-analysis", model=model_id, device=DEVICE, revision=\'714eb0fa89d2f80546fda750413ed43d93601a13\')\nreviews = ["The movie was engaging and beautifully acted.",\n           "The story was dull and the ending made no sense."]\nfor text, result in zip(reviews, classifier(reviews, truncation=True, max_length=512)):\n    print(f"{result[\'label\'].lower()} ({result[\'score\']:.3f}): {text}")'

# Detection error audit and finite-segment event timeline.
BLOCKS_EN_BY_FILE.setdefault('02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb', {})['import json\nimport warnings\n\nfrom collections import Counter\n\nimport numpy\n\nMODULE = COURSE / "02-cv-object-detection"\nOUTPUT = MODULE / "outputs"\nCOURSE_LANGUAGE = "zh-CN"\nif COURSE_LANGUAGE == "zh-CN":\n    OUTPUT = COURSE.parent / "02-cv-object-detection" / "outputs"\nSMOKE = os.environ.get("COURSE_SMOKE") == "1"\nREPLAY = os.environ.get("VEHICLE_CHECKPOINT")\nif SMOKE and REPLAY:\n    raise ValueError("COCO8 diagnostics cannot use a vehicle checkpoint.")\nOUTPUT = OUTPUT / "vehicle-v2" / ("coco8" if SMOKE else "replay" if REPLAY else "train")\n# Keep Ultralytics settings local to this edition, before importing the package.\nconfig_dir = OUTPUT / "ultralytics-config"\nconfig_dir.mkdir(parents=True, exist_ok=True)\nos.environ["YOLO_CONFIG_DIR"] = str(config_dir)\nimport cv2\nimport torch\nfrom ultralytics import YOLO, settings\nimport ultralytics\nfrom ultralytics.utils import set_logging\nimport matplotlib.pyplot as plt\nimport yaml\nfrom detection_data import (prepare_vehicle_counting, VEHICLE_CLASSES, VEHICLE_DIRECTORY,\n                            VEHICLE_SOURCE)\nfrom traffic_counting import (count_video, ground_truth_counts, tally_predictions,\n                              select_traffic_video, crossing_comparison, image_count_errors,\n                              load_crossing_annotations, match_crossing_events)\nfrom build_traffic_demo_video import build as build_demo_video\n\nOUTPUT.mkdir(parents=True, exist_ok=True)\nsettings.update({"datasets_dir": str(MODULE / "data"),\n                 "weights_dir": str(OUTPUT / "weights"),\n                 "runs_dir": str(OUTPUT / "runs")})\n# Ultralytics redraws a per-iteration progress bar; inside a saved notebook every redraw\n# becomes a stored output record, so raise its log level and read the curve from results.png.\nset_logging(verbose=False)\ntorch.set_num_threads(4)\nDEVICE = ("cuda" if torch.cuda.is_available()\n          else "mps" if torch.backends.mps.is_available()\n          else "cpu")\n\n# Ultralytics turns on warn-only determinism (seed plus torch.use_deterministic_algorithms).\n# On Apple Silicon the autograd kernel index_put_with_accumulate_mps has no deterministic\n# implementation, so that warning repeats once per epoch and buries the training log. It is\n# silenced here; the caveat stays real: on MPS a rerun matches in aggregate, not bit-for-bit.\nwarnings.filterwarnings(\n    "ignore",\n    message="index_put_with_accumulate_mps does not have a deterministic implementation")\nWEIGHTS = MODULE / "outputs" / "weights" / "yolo26n.pt"\nCONF = 0.25\nEPOCHS = int(os.environ.get("COURSE_EPOCHS", 1 if SMOKE else 5))\nIMGSZ = 64 if SMOKE else 320\nBATCH = 2 if SMOKE else 8\nprint("Ultralytics version:", ultralytics.__version__)\nprint("Device:", DEVICE, "| epochs:", EPOCHS, "| imgsz:", IMGSZ, "| smoke:", SMOKE)'] = 'import json\nimport warnings\n\nfrom collections import Counter\n\nimport numpy\n\nMODULE = COURSE / "02-cv-object-detection"\nOUTPUT = MODULE / "outputs"\nCOURSE_LANGUAGE = "en"\nif COURSE_LANGUAGE == "zh-CN":\n    OUTPUT = COURSE.parent / "02-cv-object-detection" / "outputs"\nSMOKE = os.environ.get("COURSE_SMOKE") == "1"\nREPLAY = os.environ.get("VEHICLE_CHECKPOINT")\nif SMOKE and REPLAY:\n    raise ValueError("COCO8 diagnostics cannot use a vehicle checkpoint.")\nOUTPUT = OUTPUT / "vehicle-v2" / ("coco8" if SMOKE else "replay" if REPLAY else "train")\n# Keep Ultralytics settings local to this edition, before importing the package.\nconfig_dir = OUTPUT / "ultralytics-config"\nconfig_dir.mkdir(parents=True, exist_ok=True)\nos.environ["YOLO_CONFIG_DIR"] = str(config_dir)\nimport cv2\nimport torch\nfrom ultralytics import YOLO, settings\nimport ultralytics\nfrom ultralytics.utils import set_logging\nimport matplotlib.pyplot as plt\nimport yaml\nfrom detection_data import (prepare_vehicle_counting, VEHICLE_CLASSES, VEHICLE_DIRECTORY,\n                            VEHICLE_SOURCE)\nfrom traffic_counting import (count_video, ground_truth_counts, tally_predictions,\n                              select_traffic_video, crossing_comparison, image_count_errors,\n                              load_crossing_annotations, match_crossing_events)\nfrom build_traffic_demo_video import build as build_demo_video\n\nOUTPUT.mkdir(parents=True, exist_ok=True)\nsettings.update({"datasets_dir": str(MODULE / "data"),\n                 "weights_dir": str(OUTPUT / "weights"),\n                 "runs_dir": str(OUTPUT / "runs")})\n# Ultralytics redraws a per-iteration progress bar; inside a saved notebook every redraw\n# becomes a stored output record, so raise its log level and read the curve from results.png.\nset_logging(verbose=False)\ntorch.set_num_threads(4)\nDEVICE = ("cuda" if torch.cuda.is_available()\n          else "mps" if torch.backends.mps.is_available()\n          else "cpu")\n\n# Ultralytics turns on warn-only determinism (seed plus torch.use_deterministic_algorithms).\n# On Apple Silicon the autograd kernel index_put_with_accumulate_mps has no deterministic\n# implementation, so that warning repeats once per epoch and buries the training log. It is\n# silenced here; the caveat stays real: on MPS a rerun matches in aggregate, not bit-for-bit.\nwarnings.filterwarnings(\n    "ignore",\n    message="index_put_with_accumulate_mps does not have a deterministic implementation")\nWEIGHTS = MODULE / "outputs" / "weights" / "yolo26n.pt"\nCONF = 0.25\nEPOCHS = int(os.environ.get("COURSE_EPOCHS", 1 if SMOKE else 5))\nIMGSZ = 64 if SMOKE else 320\nBATCH = 2 if SMOKE else 8\nprint("Ultralytics version:", ultralytics.__version__)\nprint("Device:", DEVICE, "| epochs:", EPOCHS, "| imgsz:", IMGSZ, "| smoke:", SMOKE)'
MD_EN_BY_FILE.setdefault('02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb', {})['## 3. 跟踪与过线计数'] = '## 3. Tracking and Line-Crossing Counts\n\n### 3.1 Follow an ID and count a change of side\n\n**Tracking tells us which vehicle it is.** ByteTrack links boxes across frames and assigns a track ID. A box is one observation. Seeing the same ID again does not increase the count.\n\n**Line crossing tells us whether it passed.** Use the bottom center of the box as the vehicle position. Treat points within one pixel of the line as neutral. Count only a change from one side to the other, once per ID. For example:\n\n| Positions of ID 7 | Count |\n| --- | --- |\n| Below → touches the line → below | 0: no crossing |\n| Below → touches the line → above | 1: moved to the other side |\n| Above → back below (still ID 7) | No extra count |\n\nStart with the synthetic clip and its known counts. Inspect the yellow line and tracks, then compare direction, class and total. An invalid video you explicitly select raises an error rather than falling back to the demo.\n\nCrossing the imaginary extension beyond the yellow segment does not count. Occlusion may assign a new ID to the same vehicle and still cause double-counting.'
MD_SOURCE_SHA_BY_FILE.setdefault('02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb', {})['## 3. 跟踪与过线计数'] = 'c24b3033b1601719c0a2d975d921b2708f9825fe05567a6dfc929bcc62eefd52'
MD_EN_BY_FILE.setdefault('02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb', {})['### 3.2 读懂验收结果：总数和方向分别看'] = "### 3.2 Check total and direction separately\n\n| Direction | Ground truth | Predicted | Difference |\n| --- | ---: | ---: | ---: |\n| Forward | 4 | 5 | +1 |\n| Backward | 2 | 1 | −1 |\n| Total | 6 | 6 | 0 |\n\n**The total is correct, but the direction check fails.** The class breakdown puts the error in bus directions. Six vehicles divided by nine seconds in minutes gives 40 vehicles per minute. That is just a rate for this synthetic clip, not measured road traffic.\n\n### 3.3 Use your own video and audit each crossing\n\nSet `TRAFFIC_VIDEO`. The line spans the frame and sits 55% down from the top by default; set `TRAFFIC_LINE_RATIO=0.4` to move it to 40%. For the horizontal line drawn left to right, moving down the image is `forward`, and moving up is `backward`.\n\nBefore looking at predictions, manually record each vehicle's first crossing of that line using a zero-based frame number, a direction, and a class. Save a CSV:\n\n```text\nframe,direction,class\n```\n\nSet `TRAFFIC_GROUND_TRUTH` to the CSV path. A header-only CSV means you checked the video and found zero events; it does not mean unlabeled. The code matches each event at most once, requiring the same direction and class within about 0.25 seconds. The report keeps matches, missed and extra events, and frame offsets. Without a CSV, these are predictions only. Re-label after moving the line. Keep adjacent clips from the same road or recording out of separate training and independent audit sets."
MD_SOURCE_SHA_BY_FILE.setdefault('02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb', {})['### 3.2 读懂验收结果：总数和方向分别看'] = 'b034ba09642cf01dad2b9abb3cf5f6c71ede8ae0f8619630c6d0383f942be661'
MD_EN_BY_FILE.setdefault('02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb', {})['### 3.4 用时间轴回放预测'] = '### 3.4 Replay predictions on a timeline\n\nEach dot is a recorded crossing. The number after `#` is a tracking ID, not a vehicle identity. The synthetic clip has reference counts by class and direction; its spawn frames are not annotated crossing frames, so do not compare those two times.'
MD_SOURCE_SHA_BY_FILE.setdefault('02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb', {})['### 3.4 用时间轴回放预测'] = 'cb9170cfcf9f5f31c38ed19afd11c0dd96b7a72379af53836179ef59249a36c5'
MD_EN_BY_FILE.setdefault('02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb', {})['**预期输出（过线时间轴）：**'] = '**Expected output (crossing timeline):**\n\n![Predicted crossing events over 108 frames of the synthetic clip](../assets/vehicle-counting-events-1.png)\n\nPredicted frames: forward 24, 25, 34, 60, and 78; backward 53. Replayed on Mac MPS with an existing checkpoint and the same threshold; no retraining.'
MD_SOURCE_SHA_BY_FILE.setdefault('02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb', {})['**预期输出（过线时间轴）：**'] = '63da5b2c07471c42a63210540c83e4e1db39ce7ffdeabba813fd18202826267c'
MD_EN_BY_FILE.setdefault('02-cv-object-detection/notebooks/01-yolo11-rock-paper-scissors.ipynb', {})['### 2.6 看错在哪里：漏检、判错类和误报'] = '### 2.6 See what went wrong: misses, wrong classes, and false alarms\n\nThe three examples above illustrate errors, not a new independent test. Validation chooses checkpoints; the holdout contains only five source groups and no images without a gesture. Do not tune confidence by repeatedly inspecting the holdout. For a formal audit, collect new images across people, backgrounds and lighting, plus real images without a target gesture.\n\nThe comparison uses **fixed 1- and 5-epoch checkpoints**. The first row reuses the three labeled images above to classify errors at the same 0.25 confidence and 0.50 IoU. The second row uses two generated images without a gesture: a flat field and a geometric ring. They are not training data or representative photos. Any gesture box on either image is a false alarm on that image.'
MD_SOURCE_SHA_BY_FILE.setdefault('02-cv-object-detection/notebooks/01-yolo11-rock-paper-scissors.ipynb', {})['### 2.6 看错在哪里：漏检、判错类和误报'] = 'd32b43d63ae05e84d63d985823b5ce1f2097a104bb6aa20add994b4571d6688d'
MD_EN_BY_FILE.setdefault('02-cv-object-detection/notebooks/01-yolo11-rock-paper-scissors.ipynb', {})['**预期输出（错误对照）：**'] = '**Expected output (error comparison):**\n\n![Error comparison for gesture examples and generated negative controls](../assets/yolo11-rps-error-audit-1.png)\n\nNeither checkpoint returned a box on the blank control. The 1-epoch model returned no box on the ring, but the 5-epoch model produced one false alarm. There is no real negative test set here, so this cannot estimate a real-world false positive rate.'
MD_SOURCE_SHA_BY_FILE.setdefault('02-cv-object-detection/notebooks/01-yolo11-rock-paper-scissors.ipynb', {})['**预期输出（错误对照）：**'] = 'a40fa3232792eafec79a62e11067c3bbad9bfbacdf9850e4a69a0fca4388ed82'
MD_EN_BY_FILE.setdefault('02-cv-object-detection/notebooks/01-yolo11-rock-paper-scissors.ipynb', {})['### 2.7 换自己的照片：只推理，不重训'] = '### 2.7 Try your own photo: predict without retraining\n\nRun the local-photo helper from the repository root. Replace the example photo path. The script defaults to the saved five-epoch `best.pt`. If you trained to another path, pass your checkpoint with `--weights`. The script does not download a model or train it.\n\n```bash\nuv run python 02-cv-object-detection/scripts/predict_yolo11_rps_image.py \\\n  "/path/to/your-photo.jpg" --conf 0.25 \\\n  --out 02-cv-object-detection/outputs/ultralytics-yolo11-rps/my-photo.jpg\n```\n\nFind the annotated photo in the output directory printed by the command. **First ask whether the box lands on the hand, then check the class.** To compare thresholds, change only `conf`. Without human labels for your photo, these are predictions, not an accuracy estimate.'
MD_SOURCE_SHA_BY_FILE.setdefault('02-cv-object-detection/notebooks/01-yolo11-rock-paper-scissors.ipynb', {})['### 2.7 换自己的照片：只推理，不重训'] = '0c1fee45745e56c4383bdecf515dca634ed161f134953f37f0ae470b6b18badb'
MD_EN_BY_FILE['02-cv-object-detection/notebooks/01-yolo11-rock-paper-scissors.ipynb'].pop("### 2.6 换自己的照片：只推理，不重训", None)
MD_SOURCE_SHA_BY_FILE['02-cv-object-detection/notebooks/01-yolo11-rock-paper-scissors.ipynb'].pop("### 2.6 换自己的照片：只推理，不重训", None)

# Public figure treatment follows the bilingual YOLO11 notebook.
MD_EN_BY_FILE['02-cv-object-detection/notebooks/01-yolo11-rock-paper-scissors.ipynb']['# 石头剪刀布目标检测：Ultralytics YOLO11'] = '# Rock, Paper, Scissors Detection: Ultralytics YOLO11\n\n**Goal:** Draw a box around each hand gesture and label it Rock, Paper or Scissors. Keep the original `Rock-Paper-Scissors.zip`. This lesson uses Ultralytics YOLO11, not YOLO26 or PaddleYOLO.\n\n1. **Data preparation:** Inspect three labeled examples and convert the original VOC annotations to Ultralytics YOLO labels.\n2. **Model training:** Start with COCO-pretrained YOLO11n, fine-tune on labeled gestures, then reload the weights, evaluate, and inspect the same three photos.\n\nRunning the notebook loads and **displays real saved results** from this run. Run the terminal commands from the repository root if you want to train it yourself.\n\n**Public edition:** The actual training metrics and box coordinates are unchanged. For the data, before/after and epoch comparisons, blank canvases show the measured box positions; the original photographs stay local because redistribution rights were not verified.'
MD_SOURCE_SHA_BY_FILE['02-cv-object-detection/notebooks/01-yolo11-rock-paper-scissors.ipynb']['# 石头剪刀布目标检测：Ultralytics YOLO11'] = '86648fefbc9506d15cfad707581fd5bd4eaa4b8d9f7680c3c391c4b35a8a3814'
