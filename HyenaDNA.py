import logging
import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EvalPrediction,
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    precision_recall_curve,
    auc,
    confusion_matrix,
    classification_report,
)

# --- 1. Load Dataset ---
file_path = "/kaggle/input/crispr-cas9-dataset/changeseq_siteseq.csv"
df = pd.read_csv(file_path)
df["On_cleaned"] = df["On"].str.replace("N", "", case=False)
df["Off_cleaned"] = df["Off"].str.replace("N", "", case=False)
df["Active"] = df["Active"].astype(int)

# Split: 80% train, 10% val, 10% test (stratified)
train_df, temp_df = train_test_split(
    df, test_size=0.2, random_state=42, stratify=df["Active"]
)
val_df, test_df = train_test_split(
    temp_df, test_size=0.5, random_state=42, stratify=temp_df["Active"]
)

print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

# --- 2. Custom Dataset ---
class CRISPRDataset(Dataset):
    def __init__(self, on_sequences, off_sequences, labels, tokenizer, max_length=512):
        self.on_sequences = on_sequences
        self.off_sequences = off_sequences
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.on_sequences)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.on_sequences[idx],
            self.off_sequences[idx],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        item = {key: val.squeeze(0) for key, val in encoding.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item

# --- 3. Model + Tokenizer ---
model_checkpoint = "LongSafari/hyenadna-tiny-1k-seqlen-hf"
tokenizer = AutoTokenizer.from_pretrained(model_checkpoint, trust_remote_code=True)

# add special tokens if needed
new_special_tokens = []
if "N" not in tokenizer.all_special_tokens:
    new_special_tokens.append("N")
if "[SEP]" not in tokenizer.all_special_tokens:
    new_special_tokens.append("[SEP]")
if new_special_tokens:
    tokenizer.add_special_tokens({"additional_special_tokens": new_special_tokens})

model = AutoModelForSequenceClassification.from_pretrained(
    model_checkpoint, num_labels=2, trust_remote_code=True
)
model.resize_token_embeddings(len(tokenizer))

# --- 4. Dataset objects ---
train_dataset = CRISPRDataset(
    list(train_df["On_cleaned"]),
    list(train_df["Off_cleaned"]),
    list(train_df["Active"]),
    tokenizer,
    max_length=512
)

val_dataset = CRISPRDataset(
    list(val_df["On_cleaned"]),
    list(val_df["Off_cleaned"]),
    list(val_df["Active"]),
    tokenizer,
    max_length=512
)

test_dataset = CRISPRDataset(
    list(test_df["On_cleaned"]),
    list(test_df["Off_cleaned"]),
    list(test_df["Active"]),
    tokenizer,
    max_length=512
)

# --- 5. Handle imbalance with WeightedRandomSampler ---
class_counts = train_df["Active"].value_counts().to_dict()
weights = [1.0 / class_counts[label] for label in train_df["Active"]]
sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)

def get_train_dataloader(trainer):
    return DataLoader(
        trainer.train_dataset,
        batch_size=training_args.per_device_train_batch_size,
        sampler=sampler,
    )

# --- 6. Metrics ---
def compute_metrics(p: EvalPrediction):
    preds = np.argmax(p.predictions, axis=1)
    labels = p.label_ids

    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average="binary")
    mcc = matthews_corrcoef(labels, preds)
    try:
        roc_auc = roc_auc_score(labels, preds)
    except ValueError:
        roc_auc = float("nan")

    precision, recall, _ = precision_recall_curve(labels, preds)
    pr_auc = auc(recall, precision)

    cm = confusion_matrix(labels, preds).tolist()

    return {
        "accuracy": acc,
        "f1": f1,
        "mcc": mcc,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "confusion_matrix": cm,
    }

# --- 7. TrainingArguments ---
training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=12,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    learning_rate=2e-5,
    weight_decay=0.01,
    logging_dir="./logs",
    logging_steps=100,
    eval_strategy="epoch",   # <-- keep evaluation each epoch
    save_strategy="no",
    push_to_hub=False,
    report_to="none",
    save_safetensors=False,
)

# --- 8. Trainer ---
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics,
)

# override train dataloader to use sampler
trainer.get_train_dataloader = lambda: get_train_dataloader(trainer)

# --- 9. Train + Evaluate ---
print("Starting training...")
trainer.train()
print("Training complete.")

# ==============================
# Validation Evaluation
# ==============================
print("\n" + "="*60)
print("VALIDATION RESULTS")
print("="*60)
val_results = trainer.evaluate(eval_dataset=val_dataset)
val_df = pd.DataFrame([val_results]).T.reset_index()
val_df.columns = ["Metric", "Value"]
print(val_df.to_string(index=False))

# ==============================
# Test Evaluation
# ==============================
print("\n" + "="*60)
print("FINAL TEST RESULTS")
print("="*60)
test_results = trainer.evaluate(eval_dataset=test_dataset)
test_df = pd.DataFrame([test_results]).T.reset_index()
test_df.columns = ["Metric", "Value"]
print(test_df.to_string(index=False))

# Classification report on test set
print("\n" + "="*60)
print("CLASSIFICATION REPORT (Test Set)")
print("="*60)
predictions = trainer.predict(test_dataset)
y_true = predictions.label_ids
y_pred = predictions.predictions.argmax(axis=1)
print(classification_report(y_true, y_pred, digits=4))

# ==============================
# Save model
# ==============================
trainer.save_model("./final_model")
print("\nModel saved at ./final_model")

# ==============================
# Quick Summary
# ==============================
print("\n" + "="*60)
print("SUMMARY")
print("="*60)
print(f"Validation Accuracy: {val_results.get('eval_accuracy', 0):.4f}")
print(f"Validation F1:       {val_results.get('eval_f1', 0):.4f}")
print(f"Test Accuracy:       {test_results.get('eval_accuracy', 0):.4f}")
print(f"Test F1:             {test_results.get('eval_f1', 0):.4f}")