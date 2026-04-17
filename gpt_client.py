import torch
import torch.nn as nn
import tiktoken
from architecture import FeedForward, GELU, GPTModel, LayerNorm, TransformerBlock

GPT_CONFIG_124M = {
    "vocab_size": 50257, # Vocabulary size
    "context_length": 1024, # Context length
    "emb_dim": 768, # Embedding dimension
    "n_heads": 12, # Number of attention heads
    "n_layers": 12, # Number of layers
    "drop_rate": 0.1, # Dropout rate
    "qkv_bias": False # Query-Key-Value bias
}

tokenizer = tiktoken.get_encoding("gpt2")
batch = []
txt1 = "Every effort moves you"
txt2 = "Every day holds a"
batch.append(torch.tensor(tokenizer.encode(txt1)))
batch.append(torch.tensor(tokenizer.encode(txt2)))
batch = torch.stack(batch, dim=0)
# print(batch)

torch.manual_seed(123)
model = GPTModel(GPT_CONFIG_124M)
logits = model(batch)
print("Output shape:", logits.shape)
print("Total number of parameters:", sum(p.numel() for p in model.parameters()))

torch.manual_seed(123)
batch_example = torch.randn(2, 5)
layer = nn.Sequential(nn.Linear(5, 6), nn.ReLU())
out = layer(batch_example)
print(out)

mean = out.mean(dim=-1, keepdim=True)
var = out.var(dim=-1, keepdim=True)
print("Mean:\n", mean)
print("Variance:\n", var)

ln = LayerNorm(emb_dim=6)
out_ln = ln(out)
print("Layer norm mean:\n", out_ln.mean(dim=-1, keepdim=True))
print("Layer norm variance:\n", out_ln.var(dim=-1, unbiased=False, keepdim=True))

gelu = GELU()
sample = torch.linspace(-3, 3, 6)
print(gelu(sample))

ffn = FeedForward(GPT_CONFIG_124M)
x = torch.rand(2, 3, 768)
out = ffn(x)
print(out.shape)

block = TransformerBlock(GPT_CONFIG_124M)
out = block(x)
print(out.shape)
