import re
from typing import Any, Dict, List

from datasets import load_dataset
from pydantic import BaseModel, Field


class DataConfig(BaseModel):
    dataset_name: str = Field(default="fancyzhx/amazon_polarity", min_length=1)
    sample_size: int = Field(default=2000, ge=5, description="Training reviews to sample")
    val_size: int = Field(default=500, ge=1, description="Validation reviews used for model selection")
    test_size: int = Field(default=2000, ge=1, description="Held-out test reviews used only for final evaluation")
    seed: int = Field(default=42, ge=0)


def clean_text(text: str) -> str:
    """Basic text cleaning."""
    if not isinstance(text, str):
        return ""
    # Remove HTML tags
    text = re.sub(r'<[^>]+>', ' ', text)
    # Remove special characters and numbers
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    # Lowercase
    text = text.lower()
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def load_amazon_subset(config: DataConfig) -> Dict[str, Any]:
    """
    Loads disjoint train, validation, and test subsets of the Amazon Polarity dataset.

    Train and validation come from the shuffled source train split (validation rows
    follow the training rows, so the two never overlap). Test comes from the source
    test split and is used only for the final evaluation.
    """
    print(f"Loading {config.dataset_name} dataset...")
    dataset = load_dataset(config.dataset_name, revision="main")  # nosec B615

    shuffled_train = dataset['train'].shuffle(seed=config.seed)
    train_subset = shuffled_train.select(range(config.sample_size))
    val_subset = shuffled_train.select(range(config.sample_size, config.sample_size + config.val_size))
    test_subset = dataset['test'].shuffle(seed=config.seed).select(range(config.test_size))

    def process_batch(examples: Dict[str, List[Any]]) -> Dict[str, List[str]]:
        # amazon_polarity has 'content' and 'label' (0 for negative, 1 for positive)
        cleaned = [clean_text(doc) for doc in examples['content']]
        return {'cleaned_text': cleaned}

    print("Cleaning text data...")
    train_subset = train_subset.map(process_batch, batched=True)
    val_subset = val_subset.map(process_batch, batched=True)
    test_subset = test_subset.map(process_batch, batched=True)

    return {
        'train': train_subset,
        'validation': val_subset,
        'test': test_subset,
    }


if __name__ == "__main__":
    config = DataConfig()
    data = load_amazon_subset(config)
    print(f"Train size: {len(data['train'])}")
    print(f"Validation size: {len(data['validation'])}")
    print(f"Test size: {len(data['test'])}")
