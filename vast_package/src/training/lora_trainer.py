
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))

from datasets import load_dataset
from trl import SFTTrainer
from peft import get_peft_model

from src.models.load_model import load_model
from src.preprocessing.tokenization import load_tokenizer
from src.training.lora_config import lora_config
from src.training.lora_training_config import lora_training_config


def load_training_dataset():
    return load_dataset(
        "json",
        data_files={
            "train": "data/splits/train.jsonl",
            "validation": "data/splits/validation.jsonl"
        }
    )


def prepare_lora_model():
    model = load_model()
    model = get_peft_model(model, lora_config)

    model.print_trainable_parameters()

    return model


def create_lora_trainer():
    dataset = load_training_dataset()
    model = prepare_lora_model()
    tokenizer = load_tokenizer()

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    trainer = SFTTrainer(
        model=model,
        args=lora_training_config,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        processing_class=tokenizer
    )

    return trainer
