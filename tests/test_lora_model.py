import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.training.lora_trainer import prepare_lora_model


def test_lora_model():
    model = prepare_lora_model()

    assert model is not None
    assert model.peft_config is not None

    print("LoRA model loaded successfully!")