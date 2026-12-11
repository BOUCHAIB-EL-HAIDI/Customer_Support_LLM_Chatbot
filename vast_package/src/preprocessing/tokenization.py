
from transformers import AutoTokenizer


MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"


def load_tokenizer():
    return AutoTokenizer.from_pretrained(MODEL_NAME)


def format_chat(instruction, response, tokenizer):

    messages = [
        {"role": "user", "content": instruction},
        {"role": "assistant", "content": response}
    ]

    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False
    )


def tokenize_example(instruction, response, tokenizer):

    messages = [
        {"role": "user", "content": instruction},
        {"role": "assistant", "content": response}
    ]

    tokens = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=True,
        add_generation_prompt=False
    )

    return tokens


def tokenize_dataset(df, tokenizer):

    tokenized_data = []

    for _, row in df.iterrows():

        tokens = tokenize_example(
            row["instruction"],
            row["response"],
            tokenizer
        )

        tokenized_data.append(tokens)

    return tokenized_data
