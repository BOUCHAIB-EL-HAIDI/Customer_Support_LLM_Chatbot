from src.training.lora_trainer import create_lora_trainer


def test_lora_trainer():
    trainer = create_lora_trainer()

    assert trainer is not None
    assert trainer.train_dataset is not None
    assert trainer.eval_dataset is not None

    print("SFTTrainer initialized successfully!")