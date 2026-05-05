import csv

import torch
from torch.utils.data import DataLoader, Dataset

from architecture import GPTModel


GPT_CONFIG_CLASSIFIER = {
    "vocab_size": 50257,
    "context_length": 32,
    "emb_dim": 128,
    "n_heads": 4,
    "n_layers": 2,
    "drop_rate": 0.1,
    "qkv_bias": False,
}


class SpamDataset(Dataset):
    def __init__(self, csv_file, tokenizer, max_length=None, pad_token_id=50256):
        self.data = []
        with open(csv_file, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                label = 1 if row["label"] == "spam" else 0
                self.data.append((row["text"], label))

        self.encoded_texts = [tokenizer.encode(text) for text, _ in self.data]
        if max_length is None:
            self.max_length = max(len(encoded_text) for encoded_text in self.encoded_texts)
        else:
            self.max_length = max_length
            self.encoded_texts = [
                encoded_text[:self.max_length] for encoded_text in self.encoded_texts
            ]

        self.encoded_texts = [
            encoded_text + [pad_token_id] * (self.max_length - len(encoded_text))
            for encoded_text in self.encoded_texts
        ]

    def __getitem__(self, index):
        encoded = self.encoded_texts[index]
        label = self.data[index][1]
        return torch.tensor(encoded, dtype=torch.long), torch.tensor(label, dtype=torch.long)

    def __len__(self):
        return len(self.data)


def create_spam_loaders(tokenizer, batch_size=2):
    full_dataset = SpamDataset("spam.csv", tokenizer)
    train_size = int(0.70 * len(full_dataset))
    val_size = int(0.15 * len(full_dataset))
    test_size = len(full_dataset) - train_size - val_size
    generator = torch.Generator().manual_seed(123)
    train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
        full_dataset,
        [train_size, val_size, test_size],
        generator=generator,
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, drop_last=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, drop_last=False)
    return train_loader, val_loader, test_loader


def calc_accuracy_loader(data_loader, model, device, num_batches=None):
    model.eval()
    correct_predictions, num_examples = 0, 0
    if num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))

    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i >= num_batches:
            break
        input_batch = input_batch.to(device)
        target_batch = target_batch.to(device)
        with torch.no_grad():
            logits = model(input_batch)[:, -1, :]
        predicted_labels = torch.argmax(logits, dim=-1)
        num_examples += predicted_labels.shape[0]
        correct_predictions += (predicted_labels == target_batch).sum().item()
    return correct_predictions / num_examples


def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)
    logits = model(input_batch)[:, -1, :]
    return torch.nn.functional.cross_entropy(logits, target_batch)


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
        loss = calc_loss_batch(input_batch, target_batch, model, device)
        total_loss += loss.item()
    return total_loss / num_batches


def train_classifier_simple(model, train_loader, val_loader, optimizer, device, num_epochs=3):
    for epoch in range(num_epochs):
        model.train()
        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()
            optimizer.step()

        train_loss = calc_loss_loader(train_loader, model, device)
        val_loss = calc_loss_loader(val_loader, model, device)
        train_acc = calc_accuracy_loader(train_loader, model, device)
        val_acc = calc_accuracy_loader(val_loader, model, device)
        print(f"Ep {epoch+1}: train loss {train_loss:.3f}, val loss {val_loss:.3f}")
        print(f"        train acc {train_acc:.3f}, val acc {val_acc:.3f}")


def classify_review(text, model, tokenizer, device, max_length=32):
    model.eval()
    encoded = tokenizer.encode(text)[:max_length]
    encoded += [50256] * (max_length - len(encoded))
    encoded_tensor = torch.tensor(encoded, device=device).unsqueeze(0)
    with torch.no_grad():
        logits = model(encoded_tensor)[:, -1, :]
    predicted = torch.argmax(logits, dim=-1).item()
    return "spam" if predicted == 1 else "ham"


if __name__ == "__main__":
    import tiktoken

    torch.manual_seed(123)
    tokenizer = tiktoken.get_encoding("gpt2")
    train_loader, val_loader, test_loader = create_spam_loaders(tokenizer)
    for input_batch, target_batch in train_loader:
        print(input_batch.shape)
        print(target_batch)
        break
    print(len(train_loader), len(val_loader), len(test_loader))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GPTModel(GPT_CONFIG_CLASSIFIER)
    model.out_head = torch.nn.Linear(GPT_CONFIG_CLASSIFIER["emb_dim"], 2)
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.1)
    train_classifier_simple(model, train_loader, val_loader, optimizer, device, num_epochs=3)
    test_acc = calc_accuracy_loader(test_loader, model, device)
    print("Test accuracy:", test_acc)
    print(classify_review("claim your cash prize now", model, tokenizer, device))
