import torch
from torch.nn import Identity, Parameter
from self_attention import SelfAttention_v1, SelfAttention_v2

inputs = torch.tensor(
    [[0.43, 0.15, 0.89],
     [0.55, 0.87, 0.66],
     [0.57, 0.85, 0.64],
     [0.22, 0.58, 0.33],
     [0.77, 0.25, 0.10],
     [0.05, 0.80, 0.55]]
)

x_2 = inputs[1]
d_in = inputs.shape[1]
d_out = 2

torch.manual_seed(123)
sa_v1 = SelfAttention_v1(d_in, d_out)

torch.manual_seed(789)
sa_v2 = SelfAttention_v2(d_in, d_out)
sa_v1.W_key = Parameter(sa_v2.W_key.weight.T)
sa_v1.W_query = Parameter(sa_v2.W_query.weight.T)
sa_v1.W_value = Parameter(sa_v2.W_value.weight.T)
print(sa_v2(inputs))

queries = sa_v2.W_query(inputs)
keys = sa_v2.W_key(inputs)
attn_scores = queries @ keys.T
attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
print(attn_weights)
context_length = attn_scores.shape[1]
mask_simple = torch.tril(torch.ones(context_length, context_length))
masked_simple = mask_simple * attn_weights
print(masked_simple)
row_sums = masked_simple.sum(dim=-1, keepdim=True)
print(masked_simple / row_sums.T)
