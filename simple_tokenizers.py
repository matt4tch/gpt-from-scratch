import re

class SimpleTokenizerV1:
    def __init__(self, vocab: dict) -> None:
        self.str_to_int = vocab
        self.int_to_str = {i:s for s, i in vocab.items()}
    
    def encode(self, text: str) -> list[int]:
        preprocessed = [word.strip() for word in re.split(r'([,.:;?_!"()\'\s]|--)', text) if word.strip()]
        return [self.str_to_int[s] for s in preprocessed]

    def decode(self, ids: list[int]) -> str:
        text = " ".join([self.int_to_str[i] for i in ids])
        return re.sub(r'\s+([,.?!"()\'])', r'\1', text)

# Adds endoftext and unknown token
class SimpleTokenizerV2:
    def __init__(self, vocab: dict) -> None:
        self.str_to_int = vocab
        self.int_to_str = {i:s for s, i in vocab.items()}
    
    def encode(self, text: str) -> list[int]:
        preprocessed = [word.strip() for word in re.split(r'([,.:;?_!"()\'\s]|--)', text) if word.strip()]
        return [(self.str_to_int[s] if s in self.str_to_int else self.str_to_int["<|unk|>"]) for s in preprocessed]

    def decode(self, ids: list[int]) -> str:
        text = " ".join([self.int_to_str[i] for i in ids])
        return re.sub(r'\s+([,.:;?!"()\'])', r'\1', text)
