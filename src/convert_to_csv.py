from datasets import load_from_disk

# Load preprocessed datasets from disk
train_ds = load_from_disk("D:/huggingface_cache/processed/train")
val_ds = load_from_disk("D:/huggingface_cache/processed/validation")
test_ds = load_from_disk("D:/huggingface_cache/processed/test")

# Convert to pandas DataFrames
df_train = train_ds.to_pandas()
df_val = val_ds.to_pandas()
df_test = test_ds.to_pandas()

# Save full CSVs (⚠️ very large files!)
#df_train.to_csv("D:/M.Tech/dissertation_phase_I/Processed/train.csv", index=False)
#df_val.to_csv("D:/M.Tech/dissertation_phase_I/Processed/validation.csv", index=False)
#df_test.to_csv("D:/M.Tech/dissertation_phase_I/Processed/test.csv", index=False)

# (Optional) Save smaller samples for inspection
df_train.head(500).to_csv("D:/huggingface_cache/processed/train/train.csv", index=False)
df_val.head(500).to_csv("D:/huggingface_cache/processed/validation/validation.csv", index=False)
df_test.head(500).to_csv("D:/huggingface_cache/processed/test/test.csv", index=False)

print("✅ CSV files created!")
