import re
from tokenizer import SimpleTokenizerV1

# generating the vocab from the sample text, associating each word with an integer id
with open("the-verdict.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()
preprocessed = [word.strip() for word in re.split(r'([,.:;?_!"()\'\s]|--)', raw_text) if word.strip()]
all_words = sorted(set(preprocessed))
vocab = {token:integer for integer,token in enumerate(all_words)}

tokenizer = SimpleTokenizerV1(vocab)
input_text = """"It's the last he painted, you know,"
Mrs. Gisburn said with pardonable pride."""
encoded_text = tokenizer.encode(input_text)
decoded_text = tokenizer.decode(encoded_text)
print('input_text vs. decoded_text')
print(input_text)
print(decoded_text)
