from trl import SFTConfig

lora_training_config = SFTConfig(
    output_dir="models/lora_adapters",

    num_train_epochs=10,

    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,

    learning_rate=2e-4,
    optim="adamw_torch",

    fp16=True,

    logging_steps=10,

    eval_strategy="epoch",
    save_strategy="epoch",

    max_length=1024,

    dataset_text_field="text",

    report_to="none"
)