import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score, 
                           classification_report, confusion_matrix, 
                           precision_recall_curve, auc, matthews_corrcoef,
                           average_precision_score)
import matplotlib.pyplot as plt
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
# 3. Manual SMOTE Implementation without NearestNeighbors
def simple_smote(X, y, target_ratio=0.1, random_state=42):
    """Manual SMOTE implementation without using NearestNeighbors."""
    np.random.seed(random_state)
    
    # Flatten X for processing
    X_flat = X.reshape(X.shape[0], -1)
    
    # Separate classes
    minority_indices = np.where(y == 1)[0]
    majority_indices = np.where(y == 0)[0]
    
    X_minority = X_flat[minority_indices]
    n_minority = len(minority_indices)
    n_majority = len(majority_indices)
    
    # Instead of full balancing, aim for a reasonable ratio (e.g., 10% minority class)
    total_target = int(n_majority / (1 - target_ratio))
    n_synthetic = max(0, total_target - n_minority - n_majority)
    
    # Limit synthetic samples to avoid memory issues
    n_synthetic = min(n_synthetic, n_minority * 10)  # Max 10x the minority samples
    
    print(f"Generating {n_synthetic} synthetic samples...")
    
    if n_synthetic <= 0:
        return X, y
    
    # Generate synthetic samples
    synthetic_samples = []
    
    for _ in range(n_synthetic):
        # Randomly select a sample from the minority class
        idx = np.random.randint(0, n_minority)
        sample = X_minority[idx]
        
        # Randomly choose another sample from the minority class to generate a synthetic sample
        neighbor_idx = np.random.randint(0, n_minority)
        neighbor = X_minority[neighbor_idx]
        
        # Generate a synthetic sample by interpolating between the sample and its neighbor
        gap = np.random.random()
        synthetic = sample + gap * (neighbor - sample)
        synthetic_samples.append(synthetic)
    
    synthetic_samples = np.array(synthetic_samples)
    
    # Combine original and synthetic data
    X_resampled = np.vstack([X_flat, synthetic_samples])
    y_resampled = np.hstack([y, np.ones(len(synthetic_samples))])
    
    # Reshape back to original shape
    X_resampled = X_resampled.reshape(-1, *X.shape[1:])
    
    return X_resampled, y_resampled

# ===============================================
# 4. Undersampling of the Majority Class
def random_undersample(X, y, random_state=42):
    """Random undersampling of the majority class."""
    np.random.seed(random_state)
    
    minority_indices = np.where(y == 1)[0]
    majority_indices = np.where(y == 0)[0]
    
    n_minority = len(minority_indices)
    n_majority = len(majority_indices)
    
    # Randomly sample the same number of majority samples as minority samples
    majority_sampled_indices = np.random.choice(majority_indices, size=n_minority, replace=False)
    
    # Combine indices
    sampled_indices = np.hstack([minority_indices, majority_sampled_indices])
    sampled_indices = np.random.permutation(sampled_indices)
    
    return X[sampled_indices], y[sampled_indices]

# ===============================================
# 5. Apply Balancing Techniques
def apply_balancing_technique(X_train, y_train, technique="none"):
    """Apply SMOTE and/or Undersampling balancing techniques"""
    if technique == "none":
        return X_train, y_train
    
    print(f"Applying {technique}...")
    print(f"Before balancing: {Counter(y_train)}")
    
    if technique == "smote":
        X_resampled, y_resampled = simple_smote(X_train, y_train, target_ratio=0.1)
    elif technique == "undersample":
        X_resampled, y_resampled = random_undersample(X_train, y_train)
    elif technique == "smote+undersample":
        X_resampled, y_resampled = simple_smote(X_train, y_train, target_ratio=0.1)
        X_resampled, y_resampled = random_undersample(X_resampled, y_resampled)
    else:
        raise ValueError(f"Unknown technique: {technique}")
    
    print(f"After {technique}: {Counter(y_resampled)}")
    return X_resampled, y_resampled

# ===============================================
# 6. Enhanced PyTorch Dataset and DataLoader
class CRISPRDataset(Dataset):
    def __init__(self, features, labels):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.float32)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]

def create_weighted_sampler(labels):
    """Create a weighted sampler for imbalanced data"""
    class_counts = np.bincount(labels.astype(int))
    class_weights = 1.0 / class_counts
    sample_weights = class_weights[labels.astype(int)]
    return WeightedRandomSampler(sample_weights, len(sample_weights))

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
        
        # Calculate the correct input size for FC layer
        self.fc1 = nn.Linear(128 * 11, 256)
        self.fc2 = nn.Linear(256, 64)
        self.fc3 = nn.Linear(64, 1)

    def forward(self, x, return_logits=False):
        batch_size = x.size(0)
        
        # First conv layer
        x = torch.relu(self.conv1(x))  # (batch, 64, 23, 1)
        x = x.squeeze(3)  # (batch, 64, 23)
        x = self.batch_norm1(x)
        
        # Second conv layer
        x = x.unsqueeze(3)  # (batch, 64, 23, 1)
        x = torch.relu(self.conv2(x))  # (batch, 128, 23, 1)
        x = x.squeeze(3)  # (batch, 128, 23)
        x = self.batch_norm2(x)
        
        # Pooling
        x = self.pool(x)  # (batch, 128, 11)
        
        # Flatten
        x = x.view(batch_size, -1)  # (batch, 128*11 = 1408)
        
        # Fully connected layers
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = torch.relu(self.fc2(x))
        x = self.dropout(x)
        logits = self.fc3(x).squeeze()
        
        if return_logits:
            return logits
        else:
            return torch.sigmoid(logits)

# ===============================================
# 7. Focal Loss
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        
    def forward(self, inputs, targets):
        ce_loss = nn.functional.binary_cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1-pt)**self.gamma * ce_loss
        return focal_loss.mean()

# ===============================================
# 8. Training Function
def comprehensive_evaluation(model, val_loader, device, threshold=0.5, use_logits=False):
    """Comprehensive evaluation with multiple metrics"""
    model.eval()
    all_preds = []
    all_probs = []
    all_true = []
    
    with torch.no_grad():
        for features, labels in val_loader:
            features, labels = features.to(device), labels.to(device)
            if use_logits:
                outputs = model(features, return_logits=True)
                outputs = torch.sigmoid(outputs)  # Convert logits to probabilities
            else:
                outputs = model(features, return_logits=False)
            
            all_probs.extend(outputs.cpu().numpy())
            all_true.extend(labels.int().cpu().numpy())
    
    all_probs = np.array(all_probs)
    all_true = np.array(all_true)
    all_preds = (all_probs > threshold).astype(int)
    
    # Calculate metrics
    accuracy = accuracy_score(all_true, all_preds)
    f1 = f1_score(all_true, all_preds)
    mcc = matthews_corrcoef(all_true, all_preds)
    roc_auc = roc_auc_score(all_true, all_probs)
    pr_auc = average_precision_score(all_true, all_probs)
    
    return {
        'accuracy': accuracy,
        'f1': f1,
        'mcc': mcc,
        'roc_auc': roc_auc,
        'pr_auc': pr_auc,
        'predictions': all_preds,
        'probabilities': all_probs,
        'true_labels': all_true
    }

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


def train_model(X_train_bal, y_train_bal, X_val, y_val, 
               loss_type="focal", use_weighted_sampler=False):
    
    BATCH_SIZE = 64
    EPOCHS = 12
    
    # Create datasets
    train_dataset = CRISPRDataset(X_train_bal, y_train_bal)
    val_dataset = CRISPRDataset(X_val, y_val)
    
    # Create data loaders
    if use_weighted_sampler and loss_type != "weighted_bce":
        sampler = create_weighted_sampler(y_train_bal)
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=sampler)
    else:
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
    
    # Initialize model and force GPU usage if available
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("Using CPU - consider enabling GPU in Kaggle settings")
    model = CRISPR_CNN_2D().to(device)
    
    # Choose loss function
    if loss_type == "focal":
        criterion = FocalLoss(alpha=0.25, gamma=2.0)
        use_logits = False
    elif loss_type == "weighted_bce":
        pos_weight = torch.tensor(sum(y_train_bal == 0) / sum(y_train_bal == 1)).to(device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        use_logits = True
    else:  # standard BCE
        criterion = nn.BCELoss()
        use_logits = False
    
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)
    
    best_f1 = 0
    patience_counter = 0
    max_patience = 5
    
    print(f"\nTraining with {loss_type} loss...")
    
    for epoch in range(EPOCHS):
        # Training
        model.train()
        total_loss = 0
        for features, labels in train_loader:
            features, labels = features.to(device), labels.to(device)
            
            optimizer.zero_grad()
            if use_logits:
                outputs = model(features, return_logits=True)
            else:
                outputs = model(features, return_logits=False)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        # Validation
        results = comprehensive_evaluation(model, val_loader, device, use_logits=(loss_type == "weighted_bce"))
        scheduler.step(results['f1'])
        
        print(f"Epoch {epoch+1:2d}/{EPOCHS} | "
              f"Loss: {total_loss/len(train_loader):.4f} | "
              f"F1: {results['f1']:.4f} | "
              f"MCC: {results['mcc']:.4f} | "
              f"ROC-AUC: {results['roc_auc']:.4f} | "
              f"PR-AUC: {results['pr_auc']:.4f}")
        
        # Early stopping
        if results['f1'] > best_f1:
            best_f1 = results['f1']
            patience_counter = 0
        else:
            patience_counter += 1
            
        if patience_counter >= max_patience:
            print(f"Early stopping at epoch {epoch+1}")
            break
    
    # Final evaluation with optimal threshold
    final_results = comprehensive_evaluation(model, val_loader, device)
    optimal_threshold, optimal_f1 = find_optimal_threshold(
        final_results['true_labels'], final_results['probabilities']
    )
    
    print(f"\nOptimal threshold: {optimal_threshold:.3f}")
    print(f"F1 at optimal threshold: {optimal_f1:.4f}")
    
    # Re-evaluate with optimal threshold
    optimal_preds = (final_results['probabilities'] > optimal_threshold).astype(int)
    
    print("\nFinal Results with Optimal Threshold:")
    print(f"Accuracy: {accuracy_score(final_results['true_labels'], optimal_preds):.4f}")
    print(f"F1-Score: {f1_score(final_results['true_labels'], optimal_preds):.4f}")
    print(f"MCC: {matthews_corrcoef(final_results['true_labels'], optimal_preds):.4f}")
    print(f"ROC-AUC: {final_results['roc_auc']:.4f}")
    print(f"PR-AUC: {final_results['pr_auc']:.4f}")
    
    print("\nDetailed Classification Report:")
    print(classification_report(final_results['true_labels'], optimal_preds, 
                              target_names=["Inactive (0)", "Active (1)"]))
    
    return model, final_results, optimal_threshold

# ===============================================
# 9. Main Experiment Loop
# ===============================================
print(f"\n{'='*60}")
print("TESTING SMOTE + Undersampling TECHNIQUE")
print("="*60)

# Apply SMOTE + Undersampling
X_train_bal, y_train_bal = apply_balancing_technique(X_train, y_train, technique="smote+undersample")

# Train model with SMOTE + Undersampling
model, results, optimal_threshold = train_model(
    X_train_bal, y_train_bal, X_val, y_val, loss_type="focal", use_weighted_sampler=False
)