# babygpt

A small project to learn the inner workings of language models.

## How it works

1. **Preprocess** — `preprocess_text.py` tokenizes Dutch text, builds a vocabulary, and handles special tokens
   (`<PAD>`, `<UNK>`, `<START>`, `<END>`, `<NEWLINE>`).
2. **Train** — `cbow.py` trains a CBOW model using PyTorch. For each target word, it uses the surrounding context words
   (window size 5) to predict the target, learning 10-dimensional word embeddings in the process.
3. **Analyze** — `analyze_embeddings.py` loads the trained embeddings and finds the most similar words to a given query
   word using cosine similarity.
