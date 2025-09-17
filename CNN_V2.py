import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score, 
                           classification_report, matthews_corrcoef,
                           average_precision_score)
from collections import Counter

# ==========================
# 1. Load Dataset
# ==========================
print("1. Loading dataset...")
df = pd.read_csv("/kaggle/input/crispr-cas9-dataset/changeseq_siteseq.csv")
on_sequences = df["On"].values
off_sequences = df["Off"].values
labels = df["Active"].values
print(f"Dataset loaded with {len(df)} samples.")
print(f"Class distribution: {Counter(labels)}")
print(f"Positive class ratio: {sum(labels)/len(labels)*100:.2f}%")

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
X_combined = []
for on_seq, off_seq in zip(on_sequences, off_sequences):
    on_encoded = one_hot_encode(on_seq)
    off_encoded = one_hot_encode(off_seq)
    combined = np.stack([on_encoded, off_encoded], axis=0)
    X_combined.append(combined)

X = np.array(X_combined, dtype=np.float32)
y = np.array(labels, dtype=np.float32)

print(f"Data preprocessed. Input shape of one sample: {X[0].shape}")

# Stratified split to maintain class distribution
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Data split into {len(X_train)} training samples and {len(X_val)} validation samples.")
print(f"Training class distribution: {Counter(y_train)}")
print(f"Validation class distribution: {Counter(y_val)}")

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

# Create datasets and data loaders for original imbalanced data
train_dataset = CRISPRDataset(X_train, y_train)
val_dataset = CRISPRDataset(X_val, y_val)
BATCH_SIZE = 64
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)

# ===============================================
# 4. Enhanced Model with standard BCE Loss
# ===============================================
class CRISPR_CNN_2D(nn.Module):
    def __init__(self, dropout_rate=0.4):
        super(CRISPR_CNN_2D, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=2, out_channels=64, 
                              kernel_size=(3, NUM_CLASSES), padding=(1, 0))
        self.conv2 = nn.Conv2d(in_channels=64, out_channels=128, 
                              kernel_size=(3, 1), padding=(1, 0))
        self.pool = nn.MaxPool1d(kernel_size=2)
        self.dropout = nn.Dropout(dropout_rate)
        self.batch_norm1 = nn.BatchNorm1d(64)
        self.batch_norm2 = nn.BatchNorm1d(128)
        
        self.fc1 = nn.Linear(128 * 11, 256)
        self.fc2 = nn.Linear(256, 64)
        self.fc3 = nn.Linear(64, 1)

    def forward(self, x):
        batch_size = x.size(0)
        
        # First conv layer
        x = torch.relu(self.conv1(x))
        x = x.squeeze(3)
        x = self.batch_norm1(x)
        
        # Second conv layer
        x = x.unsqueeze(3)
        x = torch.relu(self.conv2(x))
        x = x.squeeze(3)
        x = self.batch_norm2(x)
        
        # Pooling
        x = self.pool(x)
        
        # Flatten
        x = x.view(batch_size, -1)
        
        # Fully connected layers
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = torch.relu(self.fc2(x))
        x = self.dropout(x)
        logits = self.fc3(x).squeeze()
        
        return torch.sigmoid(logits)

# ===============================================
# 5. Training Function
# ===============================================

def find_optimal_threshold(y_true, y_probs):
    """Find the optimal threshold based on F1 score"""
    thresholds = np.arange(0.1, 1.0, 0.01)  # Thresholds from 0.1 to 0.9
    best_f1 = 0
    best_threshold = 0.5  # Default threshold
    
    for threshold in thresholds:
        y_pred = (y_probs > threshold).astype(int)
        f1 = f1_score(y_true, y_pred)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    
    return best_threshold, best_f1


def train_model():
    EPOCHS = 12
    
    # Initialize model and force GPU usage if available
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("Using CPU")
    model = CRISPR_CNN_2D().to(device)
    
    # Use standard BCE Loss
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    print(f"\nTraining with standard BCE loss...")
    
    for epoch in range(EPOCHS):
        # Training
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
        
        # Validation
        model.eval()
        all_preds = []
        all_probs = []
        all_true = []
        with torch.no_grad():
            for features, labels in val_loader:
                features, labels = features.to(device), labels.to(device)
                outputs = model(features)
                
                all_probs.extend(outputs.cpu().numpy())
                all_true.extend(labels.int().cpu().numpy())

        all_probs = np.array(all_probs)
        all_true = np.array(all_true)
        all_preds = (all_probs > 0.5).astype(int)
        
        # Calculate metrics
        f1 = f1_score(all_true, all_preds)
        mcc = matthews_corrcoef(all_true, all_preds)
        roc_auc = roc_auc_score(all_true, all_probs)
        pr_auc = average_precision_score(all_true, all_probs)
        
        print(f"Epoch {epoch+1:2d}/{EPOCHS} | "
              f"Loss: {total_loss/len(train_loader):.4f} | "
              f"F1: {f1:.4f} | "
              f"MCC: {mcc:.4f} | "
              f"ROC-AUC: {roc_auc:.4f} | "
              f"PR-AUC: {pr_auc:.4f}")
    
    # Final evaluation with optimal threshold
    optimal_threshold, optimal_f1 = find_optimal_threshold(all_true, all_probs)
    
    print(f"\nOptimal threshold: {optimal_threshold:.3f}")
    print(f"F1 at optimal threshold: {optimal_f1:.4f}")
    
    # Re-evaluate with optimal threshold
    optimal_preds = (all_probs > optimal_threshold).astype(int)
    
    print("\nFinal Results on Validation Set (with optimal threshold):")
    print(f"F1-Score: {f1_score(all_true, optimal_preds):.4f}")
    print(f"MCC: {mcc:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}")
    print(f"PR-AUC: {pr_auc:.4f}")
    
    print("\nDetailed Classification Report:")
    print(classification_report(all_true, optimal_preds, 
                              target_names=["Inactive (0)", "Active (1)"]))

# Run the training
train_model()

print("\nExperiment completed! This version trains on the original imbalanced data.")