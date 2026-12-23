"""
Optional: fine-tune MARBERT on the same data, on a GPU.

This is the path from your notebook, kept so you can compare. It is NOT part of
the shipped service and it was not run for the v8 build: there is no GPU in the
build environment, and on your own comparison table it scored 94.91% on category
(same as the shipped TF-IDF model) and 67.59% on priority (below the shipped
71.30%), at 654 MB instead of 1.4 MB.

Run it in Colab with a T4:

    !pip install -q transformers accelerate
    python train/optional_marbert_finetune.py --task category --out marbert_category
    python train/optional_marbert_finetune.py --task priority --out marbert_priority

If you ever export it, change khidmaty/inference.py to load it behind the same
interface (a `pipeline` object with `predict` and `predict_proba`) and re-run
train/train_models.py so the reported numbers describe the new artifact.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "UBC-NLP/MARBERT"
SEED = 42


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["category", "priority"], default="category")
    parser.add_argument("--data", default=str(ROOT / "data" / "khidmaty_dataset_v4_colloquial_augmented.xlsx"))
    parser.add_argument("--out", default="marbert_model")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--max-length", type=int, default=256,
                        help="256 covers ~1000 characters of Arabic; 128 truncates real complaints")
    args = parser.parse_args()

    import torch
    from sklearn.metrics import accuracy_score, f1_score
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, Trainer,
                              TrainingArguments)

    train = pd.concat([
        pd.read_excel(args.data, sheet_name="Complaints_Original"),
        pd.read_excel(args.data, sheet_name="Complaints_Augmented"),
    ], ignore_index=True)
    test = pd.read_excel(args.data, sheet_name="Real_Test_Set")

    labels = sorted(train[args.task].unique())
    label_to_id = {name: i for i, name in enumerate(labels)}

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def encode(texts):
        return tokenizer(list(texts), truncation=True, max_length=args.max_length, padding=True)

    class Dataset(torch.utils.data.Dataset):
        def __init__(self, texts, targets):
            self.encodings = encode(texts)
            self.targets = list(targets)

        def __len__(self):
            return len(self.targets)

        def __getitem__(self, index):
            item = {key: torch.tensor(value[index]) for key, value in self.encodings.items()}
            item["labels"] = torch.tensor(label_to_id[self.targets[index]])
            return item

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(labels),
        id2label={i: name for name, i in label_to_id.items()},
        label2id=label_to_id,
    )

    def metrics(prediction):
        logits, truth = prediction
        preds = np.argmax(logits, axis=-1)
        return {
            "accuracy": accuracy_score(truth, preds),
            "macro_f1": f1_score(truth, preds, average="macro"),
        }

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=args.out,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=16,
            per_device_eval_batch_size=32,
            learning_rate=2e-5,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="macro_f1",
            save_total_limit=2,
            seed=SEED,
            report_to="none",
        ),
        train_dataset=Dataset(train["complaint_text"], train[args.task]),
        eval_dataset=Dataset(test["complaint_text"], test[args.task]),
        compute_metrics=metrics,
    )
    trainer.train()

    predictions = np.argmax(trainer.predict(
        Dataset(test["complaint_text"], test[args.task])).predictions, axis=-1)
    truth = [label_to_id[v] for v in test[args.task]]
    print(f"{args.task}: accuracy={accuracy_score(truth, predictions):.4f} "
          f"macro_f1={f1_score(truth, predictions, average='macro'):.4f} "
          f"(these are the numbers to quote; the file you save is this model)")

    trainer.save_model(args.out)
    tokenizer.save_pretrained(args.out)


if __name__ == "__main__":
    main()
