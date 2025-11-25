import json
import torch, torch.nn as nn
import numpy as np

from preprocess_text import load_jip_janneke_text, word_tokenize_sentence, tokens_to_sentence

DIMENSIONS = 10

# TODO: "<PAD>" en "<UNK>" na trainen PAD = 0, UNK = AVG


class CBOW(nn.Module):
    def __init__(self, vocabulary, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.vocabulary = vocabulary
        self.vocab_size = len(vocabulary)
        # https://docs.pytorch.org/docs/stable/generated/torch.nn.Embedding.html
        # The input to the module is a list of indices, and the output is the corresponding word embeddings.
        self.embeddings = nn.Embedding(self.vocab_size, DIMENSIONS)
        self.classifier = nn.Sequential(
            nn.Linear(DIMENSIONS, self.vocab_size, bias=False),
            # TODO: remove bias
            nn.Softmax(dim=-1)
        )

    def forward(self, x):
        # x contains (max) window-size words
        # incl or excl target word? => exclude, forward cannot know which is the targert word
        # TODO: use tensor for x? then remove conversion here
        # get embeddings
        x = self.embeddings(torch.tensor(x))
        # mix embeddings
        x = x.mean(axis=0)
        # normalize embeddings
        x = x / len(x)

        return x

# Load vocabulary
with open('vocab.json', 'r', encoding='utf-8') as f:
    vocabulary = json.load(f)


cbow = CBOW(vocabulary)


stories, characters, tokens, n_tokens = load_jip_janneke_text("data/823174651-129-Jip-en-Janneke-1.txt")

# create tensors from stories

test_story = "<START> " + " <NEWLINE> ".join(stories[3]['body']) + " <END>"

print(test_story)

t = word_tokenize_sentence(test_story, vocabulary)
print(t)

s = tokens_to_sentence(t, vocabulary)

print(s)

