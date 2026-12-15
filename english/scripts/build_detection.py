# Keep the object-detection notebook structure in one place for repeatable builds.
"""Author the optional pretrained sentiment lesson."""
from build_course import BOOT, ROOT, md, code, notebook

import json
existing = ROOT/"03-nlp-sentiment-analysis/notebooks/04-pretrained-english-sentiment.ipynb"
if existing.exists() and any(c.get("execution_count") is not None for c in json.loads(existing.read_text(encoding="utf-8"))["cells"]):
    raise RuntimeError("Executed notebooks already exist. Edit them in place to preserve saved outputs.")



notebook('03-nlp-sentiment-analysis/notebooks/04-pretrained-english-sentiment.ipynb',[
    md('''# Optional: an already fine-tuned English sentiment model

    Use the PyTorch environment. This checkpoint was fine-tuned on SST-2; it is not an
    untrained classification head attached to a base language model. Its scores cannot
    be substituted for the IMDb LSTM experiment. The first run downloads model files.
    '''),code(BOOT),code('''
    from transformers import pipeline
    import torch
    model_id = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
    DEVICE = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available()
              else "cpu")
    classifier = pipeline("sentiment-analysis", model=model_id, device=DEVICE)
    reviews = ["The movie was engaging and beautifully acted.",
               "The story was dull and the ending made no sense."]
    for text, result in zip(reviews, classifier(reviews, truncation=True, max_length=512)):
        print(f"{result['label'].lower()} ({result['score']:.3f}): {text}")
    '''),md('''## Discuss

    What happens to a review longer than the model limit? How do movie-review and SST-2
    examples differ? Why can a high confidence score still be wrong?

    [Model card and provenance](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english).
    ''')])
