import json
import numpy as np
from numpy.linalg import norm

# Load embeddings
with open('embeddings.json', 'r', encoding='utf-8') as f:
    embeddings = json.load(f)

# Load vocabulary
with open('vocab.json', 'r', encoding='utf-8') as f:
    vocabulary = json.load(f)

# Convert embeddings to numpy array for easier computation
word_to_idx = vocabulary
idx_to_word = {v: k for k, v in vocabulary.items()}

# Create embedding matrix (vocab_size x embedding_dim)
vocab_size = len(vocabulary)
embedding_dim = len(embeddings[list(embeddings.keys())[0]])
embedding_matrix = np.zeros((vocab_size, embedding_dim))

for word, idx in vocabulary.items():
    embedding_matrix[idx] = np.array(embeddings[word])

print(f"Loaded {len(embeddings)} word embeddings")
print(f"Embedding dimension: {embedding_dim}")
print(f"Vocabulary size: {vocab_size}")

# Find cosine similarity for a word
def cosine_similarity(vec1, vec2):
    """Calculate cosine similarity between two vectors"""
    return np.dot(vec1, vec2) / (norm(vec1) * norm(vec2))

def find_similar_words(word, top_k=10):
    """Find the most similar words to the given word"""
    if word not in embeddings:
        print(f"Word '{word}' not found in vocabulary")
        return
    
    # Get word's embedding
    word_embedding = np.array(embeddings[word])
    
    # Calculate similarity with all words
    similarities = []
    for w, idx in vocabulary.items():
        # Skip <PAD> token
        if w == '<PAD>':
            continue
        
        w_embedding = embedding_matrix[idx]
        similarity = cosine_similarity(word_embedding, w_embedding)
        similarities.append((w, similarity))
    
    # Sort by similarity (descending)
    similarities.sort(key=lambda x: x[1], reverse=True)
    
    # Show top k
    print(f"\nTop {top_k} most similar words to '{word}':")
    for i, (w, similarity) in enumerate(similarities[:top_k], 1):
        print(f"{i}. {w}: {similarity:.4f}")

# Example usage
find_similar_words('zuurtjes')
# find_similar_words('moeder')
