
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.training.lora_trainer import create_lora_trainer


def main():
    trainer = create_lora_trainer()

    trainer.train()

    trainer.save_model("models/lora_adapters/final")
    print("Training completed. LoRA adapter saved successfully.")


if __name__ == "__main__":
    main()
