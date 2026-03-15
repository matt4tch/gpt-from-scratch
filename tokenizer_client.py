import re
from simple_tokenizers import SimpleTokenizerV1, SimpleTokenizerV2

# generating the vocab from the sample text, associating each word with an integer id
with open("the-verdict.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()
preprocessed = [word.strip() for word in re.split(r'([,.:;?_!"()\'\s]|--)', raw_text) if word.strip()]
all_words = sorted(set(preprocessed))
all_tokens = all_words.copy()
all_tokens.extend(["<|endoftext|>", "<|unk|>"])
vocab = {token:integer for integer,token in enumerate(all_tokens)}
# print(vocab['<|endoftext|>'], vocab['<|unk|>'])
# print(len(vocab))
text1 = "Hello, do you like tea?"
text2 = "In the sunlit terraces of the palace."
text = " <|endoftext|> ".join((text1, text2))
print(text)
tokenizer = SimpleTokenizerV2(vocab)
encoding = tokenizer.encode(text)
print(encoding)
print(tokenizer.decode(encoding))
exit()
tokenizer = SimpleTokenizerV2(vocab)
input_text = """"It's the last he painted, you know,"
Mrs. Gisburn said with pardonable pride."""
encoded_text = tokenizer.encode(input_text)
decoded_text = tokenizer.decode(encoded_text)
print('input_text vs. decoded_text')
print(input_text)
print(decoded_text)
