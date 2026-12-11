# Customer Support LLM

Fine-tuning and deployment of a customer support chatbot
using Qwen, LoRA, QLoRA, FastAPI, Streamlit and vLLM.

## Architecture

- data: raw, processed and split datasets
- notebooks: complete experimentation workflow
- src/data: dataset loading and preparation
- src/preprocessing: cleaning, normalization and tokenization
- src/models: model and tokenizer loading
- src/training: LoRA and QLoRA training
- src/evaluation: metrics and evaluation
- src/inference: LLM generation
- src/api: FastAPI backend
- app: Streamlit frontend
- configs: centralized configurations
- models: adapters and final models
- deployment: Docker and vLLM
- results: metrics, graphs and predictions
- tests: automated tests

## Installation

Python 3.10 or 3.11 recommended.

    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt

Copy .env.example to .env.

## Dataset

Place your dataset in data/raw/.

Expected columns:
- instruction
- response

Optional:
- category
- intent
- flags

Prepare your dataset:

    python -m src.data.prepare_data --input data/raw/support_data.csv

## Training

    python -m src.training.lora

    python -m src.training.qlora

## API

    uvicorn src.api.main:app --reload

## Frontend

    streamlit run app/streamlit_app.py

## Important

This is a starter implementation. You must supply the dataset,
train the model, evaluate the resulting adapters and configure
the inference server before production deployment.
