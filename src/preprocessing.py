import os
import re
import nltk
import string
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.stem import WordNetLemmatizer
from datasets import load_dataset

# Download NLTK resources (only first time)
nltk.download("punkt")
nltk.download("stopwords")
nltk.download("wordnet")

# Define preprocessing components
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    """Apply preprocessing: tokenization, stopword removal, lemmatization."""
    sentences = sent_tokenize(text)
    processed_sentences = []

    for sent in sentences:
        words = word_tokenize(sent)
        words = [w.lower() for w in words if w.isalpha()]  # keep only alphabetic
        words = [w for w in words if w not in stop_words]  # remove stopwords
        words = [lemmatizer.lemmatize(w) for w in words]   # lemmatize
        processed_sentences.append(" ".join(words))

    return " ".join(processed_sentences)

def preprocess_batch(batch):
    """Preprocess a batch of dataset samples."""
    batch["article"] = [clean_text(text) for text in batch["article"]]
    batch["abstract"] = [clean_text(text) for text in batch["abstract"]]
    return batch

def preprocess_split(split_name, cache_dir="D:/huggingface_cache"):
    dataset = load_dataset("ccdv/arxiv-summarization", split=split_name, cache_dir=cache_dir)
    dataset = dataset.map(preprocess_batch, batched=True, batch_size=100)
    save_path = os.path.join(cache_dir, "processed", split_name)
    dataset.save_to_disk(save_path)
    print(f"{split_name} dataset saved to: {save_path}")

if __name__ == "__main__":
    for split in ["train", "validation", "test"]:
        preprocess_split(split)
