import json

import torch
from torch.utils.data import DataLoader, Dataset

from architecture import GPTModel
from generate import generate, text_to_token_ids, token_ids_to_text


GPT_CONFIG_INSTRUCT = {
    "vocab_size": 50257,
    "context_length": 128,
    "emb_dim": 128,
    "n_heads": 4,
    "n_layers": 2,
    "drop_rate": 0.1,
    "qkv_bias": False,
}


def format_input(entry):
    instruction_text = (
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request."
        f"\n\n### Instruction:\n{entry['instruction']}"
    )
    input_text = f"\n\n### Input:\n{entry['input']}" if entry["input"] else ""
    return instruction_text + input_text


class InstructionDataset(Dataset):
    def __init__(self, data, tokenizer):
        self.encoded_texts = []
        for entry in data:
            instruction_plus_input = format_input(entry)
            response_text = f"\n\n### Response:\n{entry['output']}"
            full_text = instruction_plus_input + response_text
            self.encoded_texts.append(tokenizer.encode(full_text))

    def __getitem__(self, index):
        return self.encoded_texts[index]

    def __len__(self):
        return len(self.encoded_texts)


def custom_collate_fn(batch, pad_token_id=50256, ignore_index=-100, allowed_max_length=128):
    batch_max_length = max(len(item) + 1 for item in batch)
    inputs_lst, targets_lst = [], []

    for item in batch:
        new_item = item.copy()
        new_item += [pad_token_id]
        padded = new_item + [pad_token_id] * (batch_max_length - len(new_item))
        inputs = torch.tensor(padded[:-1])
        targets = torch.tensor(padded[1:])

        mask = targets == pad_token_id
        indices = torch.nonzero(mask).squeeze()
        if indices.numel() > 1:
            targets[indices[1:]] = ignore_index

        inputs_lst.append(inputs[:allowed_max_length])
        targets_lst.append(targets[:allowed_max_length])

    inputs_tensor = torch.stack(inputs_lst)
    targets_tensor = torch.stack(targets_lst)
    return inputs_tensor, targets_tensor


def create_instruction_loaders(tokenizer, batch_size=2):
    with open("instruction_data.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    train_portion = int(len(data) * 0.67)
    val_portion = int(len(data) * 0.17)
    train_data = data[:train_portion]
    val_data = data[train_portion:train_portion + val_portion]
    test_data = data[train_portion + val_portion:]

    train_dataset = InstructionDataset(train_data, tokenizer)
    val_dataset = InstructionDataset(val_data, tokenizer)
    test_dataset = InstructionDataset(test_data, tokenizer)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        collate_fn=custom_collate_fn,
        shuffle=True,
        drop_last=True,
    )
    val_loader = DataLoader(val_dataset, batch_size=batch_size, collate_fn=custom_collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, collate_fn=custom_collate_fn)
    return train_loader, val_loader, test_loader, test_data


def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)
    logits = model(input_batch)
    return torch.nn.functional.cross_entropy(
        logits.flatten(0, 1),
        target_batch.flatten(),
    )


def calc_loss_loader(data_loader, model, device, num_batches=None):
    total_loss = 0.
    if len(data_loader) == 0:
        return float("nan")
    if num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))

    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i >= num_batches:
            break
        total_loss += calc_loss_batch(input_batch, target_batch, model, device).item()
    return total_loss / num_batches


def train_instruction_model(model, train_loader, val_loader, optimizer, device, num_epochs=2):
    for epoch in range(num_epochs):
        model.train()
        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()
            optimizer.step()

        train_loss = calc_loss_loader(train_loader, model, device)
        val_loss = calc_loss_loader(val_loader, model, device)
        print(f"Ep {epoch+1}: train loss {train_loss:.3f}, val loss {val_loss:.3f}")


def extract_response(text, input_text):
    return text[len(input_text):].replace("### Response:", "").strip()


def generate_response(entry, model, tokenizer, device):
    input_text = format_input(entry)
    token_ids = generate(
        model=model,
        idx=text_to_token_ids(input_text, tokenizer).to(device),
        max_new_tokens=35,
        context_size=GPT_CONFIG_INSTRUCT["context_length"],
        temperature=0.0,
        eos_id=50256,
    )
    generated_text = token_ids_to_text(token_ids, tokenizer)
    return extract_response(generated_text, input_text)


if __name__ == "__main__":
    import tiktoken

    torch.manual_seed(123)
    tokenizer = tiktoken.get_encoding("gpt2")
    train_loader, val_loader, test_loader, test_data = create_instruction_loaders(tokenizer)
    for inputs, targets in train_loader:
        print(inputs.shape)
        print(targets.shape)
        break
    print(format_input(test_data[0]))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GPTModel(GPT_CONFIG_INSTRUCT).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.1)

    train_instruction_model(model, train_loader, val_loader, optimizer, device, num_epochs=2)
    for entry in test_data:
        response = generate_response(entry, model, tokenizer, device)
        print("Input:", entry["input"])
        print("Model response:", response)
        print("Target:", entry["output"])
