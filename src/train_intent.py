import os
import numpy as np
import torch
from torch import nn
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
)

from config import (
    MODEL_NAME,
    MAX_LEN,
    BATCH_SIZE,
    GRADIENT_ACCUMULATION_STEPS,
    EPOCHS,
    LEARNING_RATE,
    WEIGHT_DECAY,
    WARMUP_RATIO,
    LABEL_SMOOTHING,
    EARLY_STOPPING_PATIENCE,
    NUM_LABELS,
    OUTPUT_DIR,
    LABEL_TO_ID,
    ID_TO_LABEL,
    INTENT_LABELS,
)
from data_loader import load_and_prepare_data


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    acc = accuracy_score(labels, predictions)
    macro_f1 = f1_score(labels, predictions, average="macro", zero_division=0)
    weighted_f1 = f1_score(labels, predictions, average="weighted", zero_division=0)

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, labels=list(range(NUM_LABELS)), zero_division=0
    )

    metrics = {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
    }

    for idx, label_name in enumerate(INTENT_LABELS):
        metrics[f"f1_{label_name}"] = float(f1[idx])
        metrics[f"precision_{label_name}"] = float(precision[idx])
        metrics[f"recall_{label_name}"] = float(recall[idx])

    return metrics


class WeightedTrainer(Trainer):
    def __init__(self, class_weights=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")

        if self.class_weights is not None:
            loss_fct = nn.CrossEntropyLoss(weight=self.class_weights.to(logits.device))
        else:
            loss_fct = nn.CrossEntropyLoss()

        loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss


def train_model():
    print("1. Loading and preparing datasets...")
    train_dataset, test_dataset, class_weights = load_and_prepare_data()

    print(f"\n2. Loading tokenizer ({MODEL_NAME})...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)

    def tokenize_fn(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=MAX_LEN,
        )

    print("3. Tokenizing datasets...")
    tokenized_train = train_dataset.map(tokenize_fn, batched=True)
    tokenized_test = test_dataset.map(tokenize_fn, batched=True)

    # Keep only columns Trainer/model need
    tokenized_train = tokenized_train.remove_columns(
        [c for c in tokenized_train.column_names if c not in ["input_ids", "attention_mask", "label"]]
    )
    tokenized_test = tokenized_test.remove_columns(
        [c for c in tokenized_test.column_names if c not in ["input_ids", "attention_mask", "label"]]
    )

    tokenized_train = tokenized_train.rename_column("label", "labels")
    tokenized_test = tokenized_test.rename_column("label", "labels")

    print(f"\n4. Loading base model ({MODEL_NAME})...")
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=NUM_LABELS,
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
    )

    use_fp16 = torch.cuda.is_available()

    print("\n5. Setting training arguments...")
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        learning_rate=LEARNING_RATE,
        lr_scheduler_type="cosine",
        warmup_ratio=WARMUP_RATIO,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        num_train_epochs=EPOCHS,
        weight_decay=WEIGHT_DECAY,
        label_smoothing_factor=LABEL_SMOOTHING,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=100,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        fp16=use_fp16,
        report_to="none",
    )

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8 if use_fp16 else None)

    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_test,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        class_weights=torch.tensor(class_weights, dtype=torch.float32),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=EARLY_STOPPING_PATIENCE)],
    )

    print("\n6. Starting training...")
    trainer.train()

    print("\n7. Final evaluation on validation split...")
    metrics = trainer.evaluate()
    print(metrics)

    final_model_path = os.path.join(OUTPUT_DIR, "final_best_model")
    print(f"\n8. Saving best model to: {final_model_path}")
    trainer.save_model(final_model_path)
    tokenizer.save_pretrained(final_model_path)

    print("\nTraining pipeline completed.")


if __name__ == "__main__":
    train_model()