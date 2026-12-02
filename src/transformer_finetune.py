import json
from typing import Any, Dict, Tuple

import numpy as np
from pydantic import BaseModel, Field
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments

from data_loader import DataConfig, load_amazon_subset
from evaluation_stats import save_model_predictions


class TransformerConfig(BaseModel):
    model_name: str = Field(default="distilbert-base-uncased", min_length=1)
    epochs: int = Field(default=3, gt=0)
    batch_size: int = Field(default=8, gt=0)
    seed: int = Field(default=42, ge=0)


def compute_metrics(eval_pred: Any) -> Dict[str, float]:
    """Accuracy and macro-averaged precision, recall, and F1 for a Trainer evaluation."""
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="macro", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def softmax_positive(logits: np.ndarray) -> np.ndarray:
    """Probability of the positive class from two-class logits."""
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return (exp[:, 1] / exp.sum(axis=-1)).astype(float)


def finetune_transformer(data: Dict[str, Any], config: TransformerConfig) -> None:
    print(f"Fine-tuning {config.model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(config.model_name, revision="main")  # nosec B615
    model = AutoModelForSequenceClassification.from_pretrained(
        config.model_name,
        num_labels=2,
        revision="main",
        use_safetensors=True,
    )  # nosec B615

    def tokenize_function(examples: Dict[str, Any]) -> Any:
        return tokenizer(examples["cleaned_text"], padding="max_length", truncation=True, max_length=128)

    tokenized_train = data['train'].map(tokenize_function, batched=True)
    tokenized_val = data['validation'].map(tokenize_function, batched=True)
    tokenized_test = data['test'].map(tokenize_function, batched=True)

    training_args = TrainingArguments(
        output_dir="./results",
        learning_rate=2e-5,
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size,
        num_train_epochs=config.epochs,
        weight_decay=0.01,
        seed=config.seed,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        compute_metrics=compute_metrics,
    )

    trainer.train()

    # The test split is touched once, after model selection on the validation split.
    output = trainer.predict(tokenized_test)
    eval_results: Dict[str, Any] = {k.replace("test_", "eval_", 1): v for k, v in output.metrics.items()}
    eval_results["epoch"] = float(config.epochs)
    eval_results["n_train"] = len(tokenized_train)
    eval_results["n_validation"] = len(tokenized_val)
    eval_results["n_test"] = len(tokenized_test)
    print(f"Transformer Eval Results: {eval_results}")

    with open('transformer_metrics.json', 'w') as f:
        json.dump(eval_results, f, indent=4)

    save_model_predictions('distilbert', data['test']['label'], softmax_positive(np.asarray(output.predictions)))


if __name__ == "__main__":
    data_config = DataConfig()
    dataset = load_amazon_subset(data_config)
    trans_config = TransformerConfig()

    finetune_transformer(dataset, trans_config)
    print("Transformer fine-tuning complete and metrics saved.")
