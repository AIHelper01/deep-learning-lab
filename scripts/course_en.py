#!/usr/bin/env python3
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
    "from pathlib import Path\nimport os\nimport sys\n\n# 不依赖当前工作目录，向上找到中文课程根目录。\nstart = Path.cwd().resolve()\nCOURSE = next((p for p in [start, *start.parents]\n               if (p / \"CHINESE_COURSE_ROOT\").is_file()), None)\nif COURSE is None:\n    raise RuntimeError(\"请在项目根目录（中文课程）中启动 Jupyter。\")\nENGLISH = COURSE / \"english\"\n# 中文专用模块在仓库根 common/，与英文课程共享的数据与检测模块在 english/common。\nsys.path.insert(0, str(ENGLISH / \"common\"))\nsys.path.insert(0, str(COURSE / \"common\"))\n# 模型权重缓存与英文课程共用一份，避免同一份权重重复下载。\nos.environ.setdefault(\"HF_HOME\", str(ENGLISH / \"data\" / \"huggingface\"))\nos.environ.setdefault(\"TORCH_HOME\", str(ENGLISH / \"data\" / \"torch-cache\"))": "from pathlib import Path\nimport os\nimport sys\n\n# Find the English course root without relying on a specific working directory.\nstart = Path.cwd().resolve()\nCOURSE = next((p for p in [start, *start.parents]\n               if (p / \"COURSE_ROOT\").is_file()), None)\nif COURSE is None and (start / \"english\" / \"COURSE_ROOT\").is_file():\n    COURSE = start / \"english\"\nif COURSE is None:\n    raise RuntimeError(\"Start Jupyter inside the project or the english directory.\")\nsys.path.insert(0, str(COURSE / \"common\"))\nos.environ.setdefault(\"HF_HOME\", str(COURSE / \"data\" / \"huggingface\"))\nos.environ.setdefault(\"TORCH_HOME\", str(COURSE / \"data\" / \"torch-cache\"))",
}

FONT_BLOCK_LINES = [
    "from course_zh import setup_chinese_fonts",
    "setup_chinese_fonts(plt)",
    "print(\"图表中文字体：\", setup_chinese_fonts(plt))",
]

MD_EN = {
    "## 1. 项目设定与依赖导入": "## 1. Project setup and imports\n\nLocate the course root, then set the random seed, device, and experiment output paths. The classroom defaults match the recorded setup. Smoke mode checks the workflow.",
    "## 2. 数据准备": "## 2. Data preparation\n\nUse training data to update weights, validation data to select a checkpoint, and the held-out test set for final evaluation.\n\nThe validation split comes from the official training set with a fixed seed. The classroom run uses fixed subsets, so evaluate the full dataset separately.",
    "## 2. 数据准备：构造自定义图像文件夹": "## 2. Data preparation with custom image folders\n\nExport MNIST into `train/class`, `validation/class`, and `test/class` folders and save CSV indexes. ImageFolder sorts folder names. Each class must have the same index across the three splits.\n\nThis lesson uses handwritten digits to demonstrate folder-based loading and classification. When using your own images, split by author or collection source first.",
    "## 3. 图像 EDA": "## 3. Explore the images\n\nInspect classes, image orientation, and batch shape before training. Grayscale images have one channel and RGB images have three.",
    "## 4. LeNet-5 模型结构": "## 4. LeNet-5 architecture\n\nConvolutions extract local features and pooling reduces spatial resolution. The classifier turns the flattened features into class logits. CrossEntropyLoss takes logits directly. Apply softmax when displaying prediction probabilities.",
    "## 4. ResNet18 迁移学习": "## 4. ResNet18 transfer learning\n\nLoad the pretrained backbone, freeze its parameters, and replace the classification head with a ten-class head for CIFAR-10. Smoke mode uses random weights to test the workflow.\n\nResidual shortcuts add the input features back to the convolutional block output. Inputs are resized to 224×224 and normalized with the ImageNet statistics.",
    "### 4.1 用一次前向传播检查维度": "### 4.1 Check dimensions with a forward pass\n\nUse two preprocessed images and inspect the shape at key layers. Disable gradients and temporarily switch to evaluation mode so the check does not affect training.",
    "## 5. 训练循环": "## 5. Training loop\n\nEach training batch clears gradients, runs the forward pass, computes loss, backpropagates, and updates weights. Validation computes loss and accuracy. With ResNet, the frozen backbone keeps its BatchNorm statistics fixed.",
    "## 6. 训练模型并保存最佳检查点": "## 6. Train and save the best checkpoint\n\nRecord training and validation metrics each epoch and select the weights with the best validation accuracy. Keep the test set for Section 8.",
    "## 7. 可视化训练过程": "## 7. Visualize training\n\nPlot training and validation loss and accuracy side by side. Look for divergence between the curves and check whether validation accuracy keeps improving.",
    "## 8. 评估模型：留出测试集与混淆矩阵": "## 8. Evaluate on the held-out test set\n\nReload the best checkpoint and evaluate it on the test set. The confusion matrix uses true classes as rows and predicted classes as columns. Diagonal cells count correct predictions.",
    "### 8.1 查看错分样本": "### 8.1 Inspect misclassified images\n\nShow up to six misclassified images with their true and predicted labels. Undo normalization for viewing. Errors may vary across training runs, devices, and smoke configurations.",
    "## 9. 保存、加载与部署": "## 9. Save, load, and prepare for deployment\n\nThe checkpoint stores weights. Inference also requires the same architecture, preprocessing, and class order. Reload the weights into a separate CPU model and write the inference settings.",
    "## 10. 单张图片推理": "## 10. Predict one image\n\nStart with one labeled test image, then apply the same preprocessing to a local image file. Set `IMAGE_PATH` to try your own file.",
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
    "## 1. 用训练集评论训练 Word2Vec": "## 1. Train Word2Vec on training reviews",
    "## 2. 把向量装进框架的嵌入层": "## 2. Load vectors into the framework's embedding layer\n\nThe row index is the token ID. We copy the learned vectors and freeze them for this\ndemonstration. In a downstream classifier you can choose to fine-tune them.",
    "## 3. 探索词与句子的相似度": "## 3. Explore word and sentence similarity",
    "## 4. 可视化一个投影": "## 4. Visualize a projection\n\nThis two-dimensional PCA projection is a lossy view of the embedding space.\nNearby points on the chart do not prove semantic equivalence.",
    "# 用双向 LSTM 做中文电影评论情感分类": "# English movie-review sentiment classification with a bidirectional LSTM\n\n**Learning outcomes:** build a vocabulary from training data, encode and pad reviews,\ntrain an order-sensitive model, select a validation checkpoint, and predict English labels.\n\nThis lesson uses IMDb movie reviews instead of Chinese hotel reviews. It uses an\nEnglish tokenizer rather than Chinese word segmentation. Both framework editions\nshare the same prepared data and label mapping, but have separate environments and outputs.",
    "## 1. 构建不泄漏测试信息的词表": "## 1. Build a vocabulary without test leakage\n\n`<pad>` is ID 0; `<unk>` is ID 1. Truncate very long reviews for the classroom\nexperiment and track true lengths. The vocabulary is fitted on training text only.\nDo not remove \"not\" or other negation words as stopwords.",
    "## 2. 定义模型与训练步骤": "## 2. Define the model and training step\n\nEmbedding maps IDs to vectors. A bidirectional LSTM summarizes the review in both\ndirections. Concatenated final states feed a two-class linear layer. Sequence lengths\nare passed to the recurrent computation so padding does not contaminate final states.\nGradient clipping limits unusually large updates.",
    "## 3. 训练并按验证准确率挑选检查点": "## 3. Train and select by validation accuracy",
    "## 4. 重新加载并在留出测试集上评估": "## 4. Reload and evaluate on held-out test reviews",
    "## 5. 预测新的中文评论": "## 5. Predict new English reviews",
    "# 可选：一个已经微调好的中文情感模型": "# Optional: an already fine-tuned English sentiment model\n\nUse the PyTorch environment. This checkpoint was fine-tuned on SST-2; it is not an\nuntrained classification head attached to a base language model. Its scores cannot\nbe substituted for the IMDb LSTM experiment. The first run downloads model files.",
    "## 讨论": "## Discuss\n\nWhat happens to a review longer than the model limit? How do movie-review and SST-2\nexamples differ? Why can a high confidence score still be wrong?\n\n[Model card and provenance](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english).",
}

MD_EN_BY_FILE = {
    "03-nlp-sentiment-analysis/notebooks/pytorch/02-word-embeddings.ipynb": {
        "## 练习": "## Exercises\n\nCompare CBOW (`sg=0`) and Skip-gram (`sg=1`). Increase training data before interpreting\nneighbors. Test an unknown word and explain why it has no trained vector. Compare\nsentence averaging with an order-sensitive LSTM in the next lesson.",
    },
    "03-nlp-sentiment-analysis/notebooks/pytorch/03-lstm-sentiment.ipynb": {
        "## 练习": "## Exercises\n\nCompare a unidirectional and bidirectional model. Change the maximum length and\nmeasure truncation frequency. Inspect negation and mixed reviews. Keep all tuning\non the validation set. To reproduce predictions later, restore the vocabulary,\nmaximum length, architecture, class mapping, and weights together.\n\nFor an already fine-tuned English transformer, use the optional pretrained-model\nlesson in the PyTorch route. Its SST-2 training task differs from this IMDb experiment;\nits published scores are not this course's results.",
    },
    "03-nlp-sentiment-analysis/notebooks/paddle/02-word-embeddings.ipynb": {
        "## 练习": "## Exercises\n\nCompare CBOW (`sg=0`) and Skip-gram (`sg=1`). Increase training data before interpreting\nneighbors. Test an unknown word and explain why it has no trained vector. Compare\nsentence averaging with an order-sensitive LSTM in the next lesson.",
    },
    "03-nlp-sentiment-analysis/notebooks/paddle/03-lstm-sentiment.ipynb": {
        "## 练习": "## Exercises\n\nCompare a unidirectional and bidirectional model. Change the maximum length and\nmeasure truncation frequency. Inspect negation and mixed reviews. Keep all tuning\non the validation set. To reproduce predictions later, restore the vocabulary,\nmaximum length, architecture, class mapping, and weights together.\n\nFor an already fine-tuned English transformer, use the optional pretrained-model\nlesson in the PyTorch route. Its SST-2 training task differs from this IMDb experiment;\nits published scores are not this course's results.",
    },
}

LINE_EN = {
    "axis.set_title(f\"真实：{CLASS_NAMES[true]}\\n预测：{CLASS_NAMES[predicted]}\")": "axis.set_title(f\"True: {CLASS_NAMES[true]}\\nPredicted: {CLASS_NAMES[predicted]}\")",
    "fig.suptitle(\"错分样本\" if mistakes else \"本次测试没有错分样本\")": "fig.suptitle(\"Misclassified examples\" if mistakes else \"No misclassified test examples\")",
    "print(f\"展示 {len(mistakes)} 张，错分总数 {int(confusion.sum() - confusion.trace())}。\")": "print(f\"Showing {len(mistakes)} of {int(confusion.sum() - confusion.trace())} misclassified examples.\")",
    "print(f\"已在 CPU 加载 {checkpoint.name}；类别数：{len(CLASS_NAMES)}\")": "print(f\"Loaded {checkpoint.name} on CPU. Classes: {len(CLASS_NAMES)}\")",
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
    "axes[0].plot(values[:, 0], label=\"训练集\")": "axes[0].plot(values[:, 0], label=\"Training\")",
    "axes[0].plot(values[:, 1], label=\"验证集\")": "axes[0].plot(values[:, 1], label=\"Validation\")",
    "axes[0].set(title=\"交叉熵损失\", xlabel=\"轮次\", ylabel=\"损失\")": "axes[0].set(title=\"Cross-entropy loss\", xlabel=\"Epoch\", ylabel=\"Loss\")",
    "axes[1].plot(values[:, 2], label=\"训练集\")": "axes[1].plot(values[:, 2], label=\"Training\")",
    "axes[1].plot(values[:, 3], label=\"验证集\")": "axes[1].plot(values[:, 3], label=\"Validation\")",
    "axes[1].set(title=\"分类准确率\", xlabel=\"轮次\", ylabel=\"准确率\")": "axes[1].set(title=\"Classification accuracy\", xlabel=\"Epoch\", ylabel=\"Accuracy\")",
    "xlabel=\"预测类别\", ylabel=\"真实类别\", title=\"测试集混淆矩阵\")": "xlabel=\"Predicted class\", ylabel=\"True class\", title=\"Test confusion matrix\")",
    "print(f\"错分样本：真实={CLASS_NAMES[true]}，预测={CLASS_NAMES[predicted]}\")": "print(f\"Misclassified example: true={CLASS_NAMES[true]}, predicted={CLASS_NAMES[predicted]}\")",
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
    "03-nlp-sentiment-analysis/notebooks/pytorch/03-lstm-sentiment.ipynb": {
        "print(f\"第 {epoch + 1}/{EPOCHS} 轮 | 训练损失 {train_loss:.4f} | \"": "print(f\"Epoch {epoch + 1}/{EPOCHS} | training loss {train_loss:.4f} | \"",
    },
    "03-nlp-sentiment-analysis/notebooks/paddle/03-lstm-sentiment.ipynb": {
        "print(f\"第 {epoch + 1}/{EPOCHS} 轮 | 训练损失 {train_loss:.4f} | \"": "print(f\"Epoch {epoch + 1}/{EPOCHS} | training loss {train_loss:.4f} | \"",
    },
}

BLOCKS_EN_BY_FILE = {
    "01-cv-image-classification/notebooks/04-lenet-custom-data.ipynb": {
        "DIGIT_CN = {\"zero\": \"零\", \"one\": \"一\", \"two\": \"二\", \"three\": \"三\", \"four\": \"四\",\n            \"five\": \"五\", \"six\": \"六\", \"seven\": \"七\", \"eight\": \"八\", \"nine\": \"九\"}\n# 文件夹名保持英文，ImageFolder 按字母序编号；下面的中文类别名按同一顺序对齐。\nCLASS_NAMES = [\"zero\", \"one\", \"two\", \"three\", \"four\", \"five\", \"six\", \"seven\", \"eight\", \"nine\"]\nCHANNELS, IMAGE_SIZE = 1, 28\nsource_train = datasets.MNIST(DATA, train=True, download=True)\nsource_test = datasets.MNIST(DATA, train=False, download=True)\nfolder = DATA / (\"custom-digits-balanced-smoke\" if SMOKE else \"custom-digits-balanced\")\nimport csv\n# Stable source indices keep exported train and validation images disjoint.\nfor split, source, start_index, end_index, per_class in [\n    (\"train\", source_train, 0, 50000, 6 if SMOKE else 200),\n    (\"validation\", source_train, 50000, 60000, 3 if SMOKE else 50),\n    (\"test\", source_test, 0, 10000, 3 if SMOKE else 50)]:\n    for name in CLASS_NAMES:\n        (folder / split / name).mkdir(parents=True, exist_ok=True)\n    rows = []\n    # Select every class explicitly, including in a tiny smoke run.\n    selected = []\n    for category in range(len(CLASS_NAMES)):\n        candidates = [i for i in range(start_index, end_index)\n                      if int(source.targets[i]) == category]\n        selected.extend(candidates[:per_class])\n    for index in selected:\n        image, label = source[index]\n        target = folder / split / CLASS_NAMES[label] / f\"digit_{index:05d}.png\"\n        if not target.exists():\n            image.save(target)\n        rows.append([target.relative_to(folder).as_posix(), CLASS_NAMES[label]])\n    with (folder / f\"{split}.csv\").open(\"w\", newline=\"\", encoding=\"utf-8\") as handle:\n        writer = csv.writer(handle)\n        writer.writerow([\"image_path\", \"label\"])\n        writer.writerows(rows)\n\ntransform = transforms.Compose([transforms.Grayscale(), transforms.ToTensor(),\n                                transforms.Normalize((0.1307,), (0.3081,))])\ntrain_set = datasets.ImageFolder(folder / \"train\", transform=transform)\nval_set = datasets.ImageFolder(folder / \"validation\", transform=transform)\ntest_set = datasets.ImageFolder(folder / \"test\", transform=transform)\n# ImageFolder 按文件夹名的字母顺序编号，不要假设按数字顺序排列。\nFOLDER_CLASSES = train_set.classes\nassert train_set.class_to_idx == val_set.class_to_idx == test_set.class_to_idx\nCLASS_NAMES = [DIGIT_CN[name] for name in FOLDER_CLASSES]\nprint(\"文件夹与类别编号映射：\", {DIGIT_CN[name]: index for name, index in train_set.class_to_idx.items()})": "CLASS_NAMES = [\"zero\", \"one\", \"two\", \"three\", \"four\", \"five\", \"six\", \"seven\", \"eight\", \"nine\"]\nCHANNELS, IMAGE_SIZE = 1, 28\nsource_train = datasets.MNIST(DATA, train=True, download=True)\nsource_test = datasets.MNIST(DATA, train=False, download=True)\nfolder = DATA / (\"custom-digits-balanced-smoke\" if SMOKE else \"custom-digits-balanced\")\nimport csv\n# Stable source indices keep exported train and validation images disjoint.\nfor split, source, start_index, end_index, per_class in [\n    (\"train\", source_train, 0, 50000, 6 if SMOKE else 200),\n    (\"validation\", source_train, 50000, 60000, 3 if SMOKE else 50),\n    (\"test\", source_test, 0, 10000, 3 if SMOKE else 50)]:\n    for name in CLASS_NAMES:\n        (folder / split / name).mkdir(parents=True, exist_ok=True)\n    rows = []\n    # Select every class explicitly, including in a tiny smoke run.\n    selected = []\n    for category in range(len(CLASS_NAMES)):\n        candidates = [i for i in range(start_index, end_index)\n                      if int(source.targets[i]) == category]\n        selected.extend(candidates[:per_class])\n    for index in selected:\n        image, label = source[index]\n        target = folder / split / CLASS_NAMES[label] / f\"digit_{index:05d}.png\"\n        if not target.exists():\n            image.save(target)\n        rows.append([target.relative_to(folder).as_posix(), CLASS_NAMES[label]])\n    with (folder / f\"{split}.csv\").open(\"w\", newline=\"\", encoding=\"utf-8\") as handle:\n        writer = csv.writer(handle)\n        writer.writerow([\"image_path\", \"label\"])\n        writer.writerows(rows)\n\ntransform = transforms.Compose([transforms.Grayscale(), transforms.ToTensor(),\n                                transforms.Normalize((0.1307,), (0.3081,))])\ntrain_set = datasets.ImageFolder(folder / \"train\", transform=transform)\nval_set = datasets.ImageFolder(folder / \"validation\", transform=transform)\ntest_set = datasets.ImageFolder(folder / \"test\", transform=transform)\n# ImageFolder sorts folder names alphabetically; do not assume numeric order.\nCLASS_NAMES = train_set.classes\nassert train_set.class_to_idx == val_set.class_to_idx == test_set.class_to_idx\nprint(\"Folder label mapping:\", train_set.class_to_idx)",
    },
    "03-nlp-sentiment-analysis/notebooks/pytorch/04-pretrained-chinese-sentiment.ipynb": {
        "from transformers import pipeline\nimport torch\nmodel_id = \"uer/roberta-base-finetuned-jd-binary-chinese\"\nDEVICE = (\"cuda\" if torch.cuda.is_available()\n          else \"mps\" if torch.backends.mps.is_available()\n          else \"cpu\")\nclassifier = pipeline(\"sentiment-analysis\", model=model_id, device=DEVICE)\nLABEL_CN = {\"negative\": \"负面\", \"positive\": \"正面\", \"0\": \"负面\", \"1\": \"正面\",\n            \"LABEL_0\": \"负面\", \"LABEL_1\": \"正面\",\n            \"positive (stars 4 and 5)\": \"正面\", \"negative (stars 1, 2 and 3)\": \"负面\"}\nreviews = [\"房间干净，位置方便，前台服务也很热情。\",\n           \"隔音很差，房间又小，下次不会再来住了。\"]\nfor text, result in zip(reviews, classifier(reviews, truncation=True, max_length=512)):\n    label = LABEL_CN.get(result[\"label\"].lower(), result[\"label\"])\n    print(f\"{label}（{result['score']:.3f}）：{text}\")": "from transformers import pipeline\nimport torch\nmodel_id = \"distilbert/distilbert-base-uncased-finetuned-sst-2-english\"\nDEVICE = (\"cuda\" if torch.cuda.is_available()\n          else \"mps\" if torch.backends.mps.is_available()\n          else \"cpu\")\nclassifier = pipeline(\"sentiment-analysis\", model=model_id, device=DEVICE)\nreviews = [\"The movie was engaging and beautifully acted.\",\n           \"The story was dull and the ending made no sense.\"]\nfor text, result in zip(reviews, classifier(reviews, truncation=True, max_length=512)):\n    print(f\"{result['label'].lower()} ({result['score']:.3f}): {text}\")",
    },
}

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

LINE_EN_BY_FILE['02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb'] = {'COURSE_LANGUAGE = "zh-CN"': 'COURSE_LANGUAGE = "en"'}

MD_SOURCE_SHA_BY_FILE = {'02-cv-object-detection/notebooks/02-yolo26-vehicle-counting.ipynb': {'# YOLO26：从图片数车到视频过线': 'ab12e530b4f340df8e6e25a197d3e34c37a48f44e5ba8d5a24e364e3c83cb959',
 '## 1. 数据集介绍：照片练检测，视频验过线': '91f39b95f5fe5526319c3af29730bf6adb0b6d4528042584d2cb726fb53226cc',
 '## 2. 数据准备：导入并核对标注': 'ed6f2e4db1a15c647f2a52b3eaeda63f6329320f30b1f844053bdeda6b865b56',
 '## 3. 模型训练：先看起点，再微调': 'b76f5c735b057fd0dee1133d73d0aa9cd36b545115e2dcd4b2e14196f24efa88',
 '### 3.2 选择怎么跑：重载或训练': '18fbd0fd2b07b7b91048b5bbbf5a980810b12d5d28657156dd2c819cc9706550',
 '## 4. 检测验收：类别对不对，框准不准？': 'f4a887545c7fbc05842dd82be8841ee7f86f10029ba8064c461f8cdf77c51d44',
 '## 5. 单帧计数：总数对，不代表类别也对': '4e48d3f10e8922466913f5ed4696151fa2aebe6ea5c5ddf20e64a07eb09aff59',
 '## 6. 视频：先跟踪同一辆车，再判断是否过线': '792e5f1a01fd8f5faafa52d8602139cf4dd83b51a99e18af33882b40740fb00a',
 '## 7. 读懂验收结果，再换真实道路视频': '7b814708f75791c878762dae0e53649b487e14ac730f39f8d1fcc82a08668cb1',
 '## 练习：改一个条件，再验一次': 'f52ed3df741c73c4a4d3d5365696a3ec906057af9aa7e20514ed317498c40e12'}}
