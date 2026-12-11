
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import torch

from src.models.load_model import load_model
from src.preprocessing.tokenization import load_tokenizer


def generate_response(model, tokenizer, question):

    messages = [
        {
            "role": "user",
            "content": question
        }
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True
    )

    inputs = inputs.to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=200,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id
        )

    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]

    response = tokenizer.decode(
        new_tokens,
        skip_special_tokens=True
    )

    return response


def main():

    print("Loading tokenizer...")
    tokenizer = load_tokenizer()

    print("Loading Qwen model...")
    model = load_model()

    print("\nQwen is ready!")

    question = "Hello, I need help tracking my order."

    response = generate_response(
        model,
        tokenizer,
        question
    )

    print("\nCustomer:")
    print(question)

    print("\nQwen response:")
    print(response)


if __name__ == "__main__":
    main()
