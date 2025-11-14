import numpy as np

file = "D:/M.Tech/dissertation_phase_I/Embeddings/test/chunk_1.npy"
emb = np.load(file)

print("Shape:", emb.shape)
print(emb[0][:20])   # print first 20 values of first embedding
