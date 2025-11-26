import json
import torch, torch.nn as nn
import numpy as np
from torch.utils.data import Dataset, DataLoader

from preprocess_text import load_jip_janneke_text, word_tokenize_sentence, tokens_to_sentence

DIMENSIONS = 100
WINDOW_SIZE = 10

# TODO: "<PAD>" en "<UNK>" na trainen PAD = 0, UNK = AVG (pad al goed door embeddings setting)


class CBOW(nn.Module):
    def __init__(self, vocabulary, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.vocabulary = vocabulary
        self.vocab_size = len(vocabulary)
        # https://docs.pytorch.org/docs/stable/generated/torch.nn.Embedding.html
        # The input to the module is a list of indices, and the output is the corresponding word embeddings.
        self.embeddings = nn.Embedding(self.vocab_size, DIMENSIONS, padding_idx=vocabulary["<PAD>"] if "<PAD>" in vocabulary else None)
        self.classifier = nn.Sequential(
            nn.Linear(DIMENSIONS, self.vocab_size, bias=False),
            # No softmax for CrossEntropyLoss, we need Raw logits
        )

    def forward(self, x):
        # x shape: (batch_size, context_length)
        x = self.embeddings(x)  # (batch_size, context_length, DIMENSIONS)
        x = x.mean(dim=1)       # Average across context words: (batch_size, DIMENSIONS)
        # TODO: all same length but padding with zeros now, which might affect weights at front and end.
        x = self.classifier(x)  # (batch_size, vocab_size)
        return x
    
    def save_embeddings(self, filepath='embeddings.json'):
        idx_to_word = {v: k for k, v in self.vocabulary.items()}
        
        embeddings_array = self.embeddings.weight.data.cpu().numpy()
        
        embeddings_dict = {
            idx_to_word[idx]: embeddings_array[idx].tolist()
            for idx in range(len(idx_to_word))
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(embeddings_dict, f, ensure_ascii=False, indent=2)
        
        print(f"Embeddings saved to {filepath}")
        

# Load vocabulary
with open('vocab.json', 'r', encoding='utf-8') as f:
    vocabulary = json.load(f)


cbow = CBOW(vocabulary)

def extract_context_words(tokenized_sentence, target_id, window_size):
    left = tokenized_sentence[max(0, target_id - window_size): target_id]
    right = tokenized_sentence[target_id + 1: target_id + 1 + window_size]
    return left + right

def generate_cbow_training_data(tokenized_sentence, window_size):
    x = []
    y = []

    for target_id, target_token in enumerate(tokenized_sentence):
        y.append(target_token)
        x.append(extract_context_words(tokenized_sentence, target_id, window_size))

    return x, y

stories, characters, tokens, n_tokens = load_jip_janneke_text("data/823174651-129-Jip-en-Janneke-1.txt")

X = [] # contexts
Y = [] # target words
for story in stories:

    story_lines = "<START> " + " <NEWLINE> ".join(story['body']) + " <END>"

    t = word_tokenize_sentence(story_lines, vocabulary)
    x, y = generate_cbow_training_data(t, WINDOW_SIZE)
    X += x
    Y += y

# print(X)
# print(Y)

# TODO: train cbow

class CBOWDataset(Dataset):
    def __init__(self, contexts, target_words, vocabulary, fixed_length=4):
        self.X = contexts
        self.Y = target_words
        self.pad_idx = vocabulary["<PAD>"]
        self.fixed_length = fixed_length
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        context = self.X[idx]
        # Pad or truncate to fixed_length
        if len(context) < self.fixed_length:
            context = context + [self.pad_idx] * (self.fixed_length - len(context))
        else:
            context = context[:self.fixed_length]
        
        return torch.tensor(context, dtype=torch.long), torch.tensor(self.Y[idx], dtype=torch.long)



dataset = CBOWDataset(X, Y, vocabulary, fixed_length=WINDOW_SIZE * 2)
dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

optimizer = torch.optim.Adam(cbow.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()


num_epochs = 100
for epoch in range(num_epochs):
    total_loss = 0
    cbow.train()
    
    for batch_idx, (contexts, targets) in enumerate(dataloader):
        outputs = cbow(contexts)  
        loss = criterion(outputs, targets)
        
        # backward 
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    avg_loss = total_loss / len(dataloader)
    print(f"Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.4f}")

print("Training complete!")

cbow.save_embeddings()

