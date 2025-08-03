import numpy as np
from collections import defaultdict
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity
import re

# Sample text corpus
corpus = [
    "the cat and dog play",
    "dog and cat are friends",
    "the cat jumps high",
    "dog runs fast",
    "friends play together"
]

# Step 1: Preprocess text and build vocabulary
def preprocess_text(corpus):
    words = [re.findall(r'\w+', sentence.lower()) for sentence in corpus]
    vocab = sorted(set(word for sentence in words for word in sentence))
    word_to_idx = {word: idx for idx, word in enumerate(vocab)}
    return words, vocab, word_to_idx

# Step 2: Build co-occurrence matrix
def build_cooccurrence_matrix(words, word_to_idx, window_size=2):
    vocab_size = len(word_to_idx)
    cooc_matrix = np.zeros((vocab_size, vocab_size))
    for sentence in words:
        for i, word in enumerate(sentence):
            start = max(0, i - window_size)
            end = min(len(sentence), i + window_size + 1)
            context = sentence[start:i] + sentence[i+1:end]
            word_idx = word_to_idx[word]
            for context_word in context:
                context_idx = word_to_idx[context_word]
                cooc_matrix[word_idx][context_idx] += 1
                cooc_matrix[context_idx][word_idx] += 1
    return cooc_matrix

# Step 3: Train embeddings using SVD
def train_embeddings(cooc_matrix, n_components=2):
    cooc_matrix = np.log1p(cooc_matrix)
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    embeddings = svd.fit_transform(cooc_matrix)
    return embeddings

# Step 4: Compute word similarities
def compute_similarities(embeddings, vocab, word_pairs):
    similarities = []
    for word1, word2 in word_pairs:
        idx1 = vocab.index(word1)
        idx2 = vocab.index(word2)
        sim = cosine_similarity([embeddings[idx1]], [embeddings[idx2]])[0][0]
        similarities.append((word1, word2, sim))
    return similarities

# Step 5: Main function to process, train, and evaluate
def main():
    # Preprocess corpus
    words, vocab, word_to_idx = preprocess_text(corpus)
    
    # Build co-occurrence matrix
    cooc_matrix = build_cooccurrence_matrix(words, word_to_idx, window_size=2)
    
    # Train embeddings
    embeddings = train_embeddings(cooc_matrix, n_components=2)
    
    # Print vocabulary and embeddings
    print("Vocabulary:", vocab)
    print("\nWord Embeddings (2D):")
    for word, embedding in zip(vocab, embeddings):
        print(f"{word}: {embedding}")
    
    # Define word pairs for similarity evaluation
    word_pairs = [
        ("cat","dog"),
        ("cat","friends"),
        ("dog","play"),
        ("the","and")]
    
    # Compute and print similarities
    print("\nWord Similarity Scores (Cosine Similarity):")
    similarities = compute_similarities(embeddings,vocab,word_pairs)
    for word1, word2, sim in similarities:
        print(f"Similarity between '{word1}' and '{word2}': {sim:.4f}")
    
    # Save embeddings and vocabulary
    np.save("word_embeddings.npy", embeddings)
    with open("vocabulary.txt", "w") as f:
        f.write("\n".join(vocab))

if __name__ == "__main__":
    main()