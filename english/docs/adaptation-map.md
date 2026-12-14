# Adaptation map

Each source path below is relative to the original project root. The English counterpart
has the same module-relative path unless stated otherwise. The current gesture lesson uses Ultralytics YOLO11n in both languages; vehicle counting uses YOLO26.

| Source case | English counterpart | Changes |
|---|---|---|
| `01-cv-image-classification/notebooks/01-lenet-mnist.ipynb` | Same path inside english/ | English teaching flow, digit names, plots, separate validation data |
| `01-cv-image-classification/notebooks/02-lenet-cifar10.ipynb` | Same path | English CIFAR-10 names, portable paths, validation checkpoint |
| `01-cv-image-classification/notebooks/03-resnet-cifar10.ipynb` | Same path | ResNet18 transfer learning, documented normalization and frozen backbone |
| `01-cv-image-classification/notebooks/04-lenet-custom-data.ipynb` | Same path | MNIST exported to English ImageFolder classes replaces unavailable LEDNUM; domain change explicitly documented |
| Ultralytics YOLO11n gesture detection | Same path | Original VOC archive converted to YOLO labels; shared measured results |
| `03-nlp-sentiment-analysis/notebooks/01-nlp-overview.ipynb` | Same path | English tasks, examples, tokenization and evaluation concepts |
| `03-nlp-sentiment-analysis/notebooks/02-word-embeddings.ipynb` | Same path | English IMDb training text → Word2Vec → PyTorch Embedding → PCA |
| `03-nlp-sentiment-analysis/notebooks/03-lstm-sentiment.ipynb` | Same path | IMDb replaces Chinese reviews; English regex tokenizer; packed sequences; negative/positive labels |

The optional `03-nlp-sentiment-analysis/notebooks/04-pretrained-english-sentiment.ipynb`
uses an SST-2-fine-tuned English DistilBERT model. It replaces the learning purpose of the
Chinese pretrained-model demonstrations. No Chinese model is loaded by the English lesson.

## Deliberate differences

- Sentiment classification uses PyTorch in both editions; the Chinese and English datasets remain independent.
- Word-vector visualization uses an English-labeled PCA chart rather than requiring
  VisualDL/TensorBoard services for the introductory experiment.
- Custom digit data is not presented as LED-display data. It preserves the indexing,
  split, loading, training, and prediction learning objectives.
- Detection lecture notes are newly written English teaching notes, not translations
  of every historical log or shell transcript.
- Notebook outputs are saved from real local execution under uv and Python 3.12. Logs,
  figures, and predictions are visible on opening the files. No accuracy result is
  fabricated or copied from the original course.


## Parallel detection notebooks

The paired YOLO26 lessons cover vehicles. The YOLO11n lesson covers gestures. See the [dataset format guide](../02-cv-object-detection/dataset-formats/README.md) for conversion examples.
