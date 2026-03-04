import re

with open("the-verdict.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()
preprocessed = [word.strip() for word in re.split(r'([,.:;?_!"()\']|--|\s)', raw_text) if word.strip()]
print(len(preprocessed))
