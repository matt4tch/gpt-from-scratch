import csv

import torch
from torch.utils.data import DataLoader, Dataset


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


if __name__ == "__main__":
    import tiktoken

    tokenizer = tiktoken.get_encoding("gpt2")
    train_loader, val_loader, test_loader = create_spam_loaders(tokenizer)
    for input_batch, target_batch in train_loader:
        print(input_batch.shape)
        print(target_batch)
        break
    print(len(train_loader), len(val_loader), len(test_loader))
