# Customer Support Chatbot (CSC)

An AI-powered customer support chatbot fine-tuned to understand customer queries and generate relevant, helpful responses using a Large Language Model (LLM).

## Project Overview

The goal of this project is to build a customer support chatbot using **Qwen2.5-1.5B-Instruct**, adapted to a customer support domain through **Supervised Fine-Tuning (SFT)** and **Parameter-Efficient Fine-Tuning (PEFT)** with **LoRA**.

Instead of training a language model from scratch, we use a pretrained model and fine-tune a small number of additional parameters. This reduces training costs and computational requirements while adapting the model to our dataset.

## Objectives

- Prepare and preprocess a customer support dataset.
- Fine-tune a pretrained LLM for customer support conversations.
- Apply LoRA to reduce the number of trainable parameters.
- Evaluate the fine-tuned model.
- Build an inference module for generating responses.
- Integrate the model into a chatbot application through an API and user interface.

## Technologies

| Category             | Technologies                   |
| -------------------- | ------------------------------ |
| Programming language | Python                         |
| Base model           | Qwen2.5-1.5B-Instruct          |
| Deep learning        | PyTorch                        |
| Model architecture   | Transformer                    |
| Fine-tuning          | LoRA, PEFT                     |
| Training framework   | Hugging Face Transformers, TRL |
| Dataset management   | Hugging Face Datasets          |
| GPU training         | Vast.ai                        |
| Model format         | Safetensors                    |

## Model Fine-Tuning

### Base Model

`Qwen/Qwen2.5-1.5B-Instruct`

### LoRA Configuration

| Parameter      | Value                          |
| -------------- | ------------------------------ |
| Rank (`r`)     | 16                             |
| Alpha          | 16                             |
| Dropout        | 0.1                            |
| Target modules | q_proj, k_proj, v_proj, o_proj |
| Task type      | Causal Language Modeling       |
| Bias           | none                           |

### Training Configuration

| Parameter               | Value  |
| ----------------------- | ------ |
| Epochs                  | 10     |
| Batch size              | 4      |
| Gradient accumulation   | 4      |
| Effective batch size    | 16     |
| Learning rate           | 0.0002 |
| Precision               | FP16   |
| Optimizer               | AdamW  |
| Maximum sequence length | 1024   |

Training is performed remotely on a GPU instance using Vast.ai.

## Project Structure

```text
customer-support-chatbot/
│
├── data/
│   ├── raw/
│   └── splits/
│       ├── train.jsonl
│       ├── validation.jsonl
│       └── test.jsonl
│
├── models/
│   └── lora_adapters/
│
├── src/
│   ├── api/
│   ├── data/
│   │   ├── exploration.py
│   │   ├── load_dataset.py
│   │   └── prepare_data.py
│   │
│   ├── evaluation/
│   │   ├── evaluate.py
│   │   └── metrics.py
│   │
│   ├── inference/
│   │   └── test_base_model.py
│   │
│   ├── models/
│   │   └── load_model.py
│   │
│   ├── preprocessing/
│   │   ├── cleaning.py
│   │   ├── normalization.py
│   │   └── tokenization.py
│   │
│   └── training/
│       ├── lora_config.py
│       ├── lora_trainer.py
│       ├── lora_training_config.py
│       ├── qlora.py
│       └── train.py
│
├── tests/
├── requirements-training.txt
└── README.md
```

*The structure describes the project organization; some folders and application components are still under development.*

## Installation

Clone the repository:

```bash
git clone https://github.com/BOUCHAIB-EL-HAIDI/Customer_Support_LLM_Chatbot.git

cd Customer_Support_LLM_Chatbot
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\activate
```

Install the training dependencies:

```bash
pip install -r requirements-training.txt
```

PyTorch must also be installed with a CUDA-compatible build if it is not already available in your environment.

## Training

Make sure the dataset splits are available:

```text
data/splits/
├── train.jsonl
├── validation.jsonl
└── test.jsonl
```

Start fine-tuning:

```bash
python -m src.training.train
```

The training script saves the final LoRA adapter to:

```text
models/lora_adapters/final/
```

Training checkpoints and logs are also stored in the configured output directory.

## Evaluation

After training, evaluate the fine-tuned model on the held-out test dataset.

The evaluation module is located in:

```text
src/evaluation/
```

Evaluation results will be documented once the training and testing stages are completed.

## Current Development Status

- [x] Project structure and training pipeline
- [x] Dataset preparation and train/validation/test splits
- [x] Base model loading
- [x] LoRA configuration
- [x] Remote GPU environment setup and model-loading test
- [ ] Complete fine-tuning
- [ ] Model evaluation
- [ ] Inference integration
- [ ] Backend API
- [ ] Chat interface
- [ ] End-to-end testing
- [ ] Deployment

## Future Improvements

- Improve response quality through dataset refinement.
- Compare different LoRA configurations.
- Optimize inference performance.
- Add conversation history and context management.
- Implement robust API error handling.
- Deploy the chatbot application.

## Contributors

Developed as an AI development project
