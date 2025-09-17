import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report

# ==========================
# 1. Load Dataset
# ==========================
print("1. Loading dataset...")
df = pd.read_csv("/kaggle/input/crispr-cas9-dataset/changeseq_siteseq.csv")
on_sequences = df["On"].values
off_sequences = df["Off"].values
labels = df["Active"].values
print(f"Dataset loaded with {len(df)} samples.")

# ========================================================
# 2. Preprocessing: Paired One-Hot Encoding
# ========================================================
print("\n2. Preprocessing data...")
alphabet = {"A": 0, "C": 1, "G": 2, "T": 3, "N": 4}
SEQ_LEN = 23
NUM_CLASSES = len(alphabet)

def one_hot_encode(seq):
    """Converts a DNA sequence into a 2D numpy array."""
    arr = np.zeros((SEQ_LEN, NUM_CLASSES), dtype=np.float32)
    for i, char in enumerate(seq[:SEQ_LEN]):
        if char in alphabet:
            arr[i, alphabet[char]] = 1.0
    return arr

# Combine On and Off sequences into a single input representation
# The input for each sample will have a shape of (2, 23, 5)
# This represents 2 "channels": one for the 'On' sequence, one for the 'Off'
X_combined = []
for on_seq, off_seq in zip(on_sequences, off_sequences):
    on_encoded = one_hot_encode(on_seq)
    off_encoded = one_hot_encode(off_seq)
    combined = np.stack([on_encoded, off_encoded], axis=0)
    X_combined.append(combined)

X = np.array(X_combined, dtype=np.float32)
y = np.array(labels, dtype=np.float32)

print(f"Data preprocessed. Input shape of one sample: {X[0].shape}")

# Split data into training and validation sets
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"Data split into {len(X_train)} training samples and {len(X_val)} validation samples.")

# ===============================================
# 3. PyTorch Dataset and DataLoader
# ===============================================
class CRISPRDataset(Dataset):
    def __init__(self, features, labels):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.float32)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]

BATCH_SIZE = 64
train_dataset = CRISPRDataset(X_train, y_train)
val_dataset = CRISPRDataset(X_val, y_val)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
print("\n3. PyTorch DataLoaders created.")

# ==========================
# 4. 2D CNN Model
# ==========================
class CRISPR_CNN_2D(nn.Module):
    def __init__(self):
        super(CRISPR_CNN_2D, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=2, out_channels=64, kernel_size=(3, NUM_CLASSES), padding=(1, 0))
        self.pool = nn.MaxPool1d(kernel_size=2)
        self.dropout = nn.Dropout(0.4)
        
        self.fc1 = nn.Linear(64 * 11, 128)
        self.fc2 = nn.Linear(128, 1)

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = x.squeeze(3)
        x = x.permute(0, 1, 2)
        
        x = self.pool(x)
        
        x = x.view(x.size(0), -1)
        
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = torch.sigmoid(self.fc2(x))
        
        return x.squeeze()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CRISPR_CNN_2D().to(device)
print("\n4. Model created and moved to device:", device)
print(model)


# ==========================
# 5. Training Loop
# ==========================
print("\n5. Starting training...")
EPOCHS = 12
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.0005)

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    for features, labels in train_loader:
        features, labels = features.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(features)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    # --- Validation ---
    model.eval()
    all_preds = []
    all_true = []
    with torch.no_grad():
        for features, labels in val_loader:
            features, labels = features.to(device), labels.to(device)
            outputs = model(features)
            
            preds = (outputs > 0.5).int()
            all_preds.extend(preds.cpu().numpy())
            all_true.extend(labels.int().cpu().numpy())
            
    accuracy = accuracy_score(all_true, all_preds)
    f1 = f1_score(all_true, all_preds)
    auc = roc_auc_score(all_true, all_preds)
    
    print(f"Epoch {epoch+1}/{EPOCHS} | "
          f"Train Loss: {total_loss/len(train_loader):.4f} | "
          f"Val Acc: {accuracy:.4f} | "
          f"Val F1: {f1:.4f} | "
          f"Val AUC: {auc:.4f}")

# ==========================
# 6. Final Evaluation
# ==========================
print("\n--- Training Finished ---")
print("Final performance on validation set:")
print(classification_report(all_true, all_preds, target_names=["Inactive (0)", "Active (1)"]))