import os
import numpy as np
from datasets import load_from_disk
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

processed_data_path = "D:/huggingface_cache/processed"
embedding_output_path = "D:/M.Tech/dissertation_phase_I/Embeddings"
os.makedirs(embedding_output_path, exist_ok=True)

# Load model (GPU will be used automatically if available)
print("🔄 Loading embedding model (MiniLM-L12-v2) on GPU if available...")
model = SentenceTransformer("sentence-transformers/paraphrase-MiniLM-L12-v2")

BATCH_SIZE = 16
CHUNK_SIZE = 1000  # Number of embeddings to store per saved file

def generate_embeddings(split):
    print(f"\n📂 Loading split: {split}")
    dataset = load_from_disk(os.path.join(processed_data_path, split))
    articles = dataset["article"]
    total_samples = len(articles)

    # Resume check
    save_dir = os.path.join(embedding_output_path, split)
    os.makedirs(save_dir, exist_ok=True)
    
    processed_files = sorted([int(f.split("_")[1].split(".")[0]) for f in os.listdir(save_dir) if f.endswith(".npy")])
    start_chunk = processed_files[-1] + 1 if processed_files else 0
    start_index = start_chunk * CHUNK_SIZE

    if start_index >= total_samples:
        print(f"✅ {split} already fully processed. Skipping.")
        return

    print(f"⚙ Total samples: {total_samples}, resuming from index: {start_index}")

    embeddings_buffer = []

    for i in tqdm(range(start_index, total_samples)):
        embeddings_buffer.append(articles[i])

        # When enough samples collected → embed in batch
        if len(embeddings_buffer) == BATCH_SIZE:
            batch_embeddings = model.encode(embeddings_buffer, convert_to_numpy=True)
            embeddings_buffer = []

            # Save batch into chunk storage
            chunk_id = (i // CHUNK_SIZE)
            chunk_file = os.path.join(save_dir, f"chunk_{chunk_id}.npy")

            if os.path.exists(chunk_file):
                existing = np.load(chunk_file)
                batch_embeddings = np.vstack([existing, batch_embeddings])

            np.save(chunk_file, batch_embeddings)

    print(f"✅ Finished processing {split}. Embeddings saved in {save_dir}")

if __name__ == "__main__":
    for split in ["train", "validation", "test"]:
        generate_embeddings(split)
