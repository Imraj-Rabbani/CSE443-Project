import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score, 
                           classification_report, confusion_matrix, 
                           precision_recall_curve, auc, matthews_corrcoef,
                           average_precision_score)
from sklearn.utils.class_weight import compute_class_weight
# Using manual implementations to avoid version conflicts
from sklearn.neighbors import NearestNeighbors
from sklearn.utils import shuffle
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
# 3. Manual Data Balancing Techniques (No imblearn dependency)
# ===============================================
def simple_smote(X, y, target_ratio=0.1, k_neighbors=3, random_state=42):
    """Fast SMOTE implementation with target ratio instead of full balancing"""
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
    
    # Use a subset of minority samples for neighbor finding to speed up
    if len(X_minority) > 1000:
        subset_indices = np.random.choice(len(X_minority), 1000, replace=False)
        X_minority_subset = X_minority[subset_indices]
    else:
        X_minority_subset = X_minority
    
    # Use NearestNeighbors to find k nearest neighbors
    k_neighbors = min(k_neighbors, len(X_minority_subset) - 1)
    nn = NearestNeighbors(n_neighbors=k_neighbors+1, metric='euclidean')
    nn.fit(X_minority_subset)
    
    # Generate synthetic samples in batches
    batch_size = 1000
    synthetic_samples = []
    
    for batch_start in range(0, n_synthetic, batch_size):
        batch_end = min(batch_start + batch_size, n_synthetic)
        batch_samples = []
        
        for _ in range(batch_end - batch_start):
            # Random sample from minority class
            idx = np.random.randint(0, len(X_minority))
            sample = X_minority[idx]
            
            # Find k nearest neighbors from subset
            distances, indices = nn.kneighbors([sample])
            neighbors = X_minority_subset[indices[0][1:]]  # Exclude the sample itself
            
            if len(neighbors) > 0:
                # Choose random neighbor
                neighbor_idx = np.random.randint(0, len(neighbors))
                neighbor = neighbors[neighbor_idx]
                
                # Generate synthetic sample
                diff = neighbor - sample
                gap = np.random.random()
                synthetic = sample + gap * diff
                batch_samples.append(synthetic)
        
        if batch_samples:
            synthetic_samples.extend(batch_samples)
        
        if (batch_start // batch_size + 1) % 10 == 0:
            print(f"Generated {len(synthetic_samples)}/{n_synthetic} samples...")
    
    if not synthetic_samples:
        return X, y
    
    synthetic_samples = np.array(synthetic_samples)
    
    # Combine original and synthetic data
    X_resampled = np.vstack([X_flat, synthetic_samples])
    y_resampled = np.hstack([y, np.ones(len(synthetic_samples))])
    
    # Reshape back to original shape
    X_resampled = X_resampled.reshape(-1, *X.shape[1:])
    
    return X_resampled, y_resampled

def random_undersample(X, y, sampling_ratio=0.5, random_state=42):
    """Random undersampling of majority class"""
    np.random.seed(random_state)
    
    minority_indices = np.where(y == 1)[0]
    majority_indices = np.where(y == 0)[0]
    
    n_minority = len(minority_indices)
    n_majority_target = int(n_minority / sampling_ratio) - n_minority
    
    if n_majority_target >= len(majority_indices):
        return X, y
    
    # Randomly sample from majority class
    sampled_majority_indices = np.random.choice(
        majority_indices, size=n_majority_target, replace=False
    )
    
    # Combine indices
    selected_indices = np.hstack([minority_indices, sampled_majority_indices])
    selected_indices = shuffle(selected_indices, random_state=random_state)
    
    return X[selected_indices], y[selected_indices]

def apply_balancing_technique(X_train, y_train, technique="none"):
    """Apply various balancing techniques"""
    if technique == "none":
        return X_train, y_train
    
    print(f"Applying {technique}...")
    print(f"Before balancing: {Counter(y_train)}")
    
    if technique == "smote":
        X_resampled, y_resampled = simple_smote(X_train, y_train, target_ratio=0.1, k_neighbors=3)
    elif technique == "undersample":
        X_resampled, y_resampled = random_undersample(X_train, y_train, sampling_ratio=0.1)
    else:
        # For techniques that would require imblearn, use alternative approaches
        if technique in ["borderline_smote", "adasyn"]:
            print(f"Using SMOTE with target ratio 0.05 instead of {technique}")
            X_resampled, y_resampled = simple_smote(X_train, y_train, target_ratio=0.05, k_neighbors=5)
        elif technique in ["smote_tomek", "smote_enn"]:
            print(f"Using SMOTE + Undersampling instead of {technique}")
            X_temp, y_temp = simple_smote(X_train, y_train, target_ratio=0.08, k_neighbors=3)
            X_resampled, y_resampled = random_undersample(X_temp, y_temp, sampling_ratio=0.15)
        else:
            raise ValueError(f"Unknown technique: {technique}")
    
    print(f"After {technique}: {Counter(y_resampled)}")
    return X_resampled, y_resampled

# ===============================================
# 4. Enhanced PyTorch Dataset and DataLoader
# ===============================================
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

# ===============================================
# 5. Enhanced Model with Focal Loss
# ===============================================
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

class WeightedBCELoss(nn.Module):
    def __init__(self, pos_weight):
        super(WeightedBCELoss, self).__init__()
        self.pos_weight = pos_weight
        
    def forward(self, inputs, targets):
        # Manual weighted BCE implementation
        loss = -(targets * torch.log(inputs + 1e-8) * self.pos_weight + 
                (1 - targets) * torch.log(1 - inputs + 1e-8))
        return loss.mean()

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
        # After conv1: (batch, 64, 23, 1) -> squeeze -> (batch, 64, 23)
        # After conv2: (batch, 128, 23, 1) -> squeeze -> (batch, 128, 23)
        # After pool: (batch, 128, 11) -> flatten -> (batch, 128*11)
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
        
        # Debug print to see actual dimensions
        # print(f"Flattened shape: {x.shape}")
        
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
# 6. Comprehensive Evaluation Function
# ===============================================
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
    """Find optimal threshold based on F1 score"""
    thresholds = np.arange(0.1, 0.9, 0.01)
    best_f1 = 0
    best_threshold = 0.5
    
    for threshold in thresholds:
        y_pred = (y_probs > threshold).astype(int)
        f1 = f1_score(y_true, y_pred)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    
    return best_threshold, best_f1

# ===============================================
# 7. Training Function
# ===============================================
def train_model(X_train_bal, y_train_bal, X_val, y_val, 
               loss_type="focal", use_weighted_sampler=False):
    
    BATCH_SIZE = 64
    EPOCHS = 15
    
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
# 8. Main Experiment Loop
# ===============================================
print("\n" + "="*60)
print("TESTING DIFFERENT BALANCING TECHNIQUES")
print("="*60)

techniques = [
    ("Original (Imbalanced)", "none", "focal", False),
    ("Manual SMOTE", "smote", "focal", False),
    ("SMOTE (k=5)", "borderline_smote", "focal", False),  # Will use SMOTE with k=5
    ("SMOTE + Undersampling", "smote_tomek", "focal", False),  # Will use combined approach
    ("Random Undersampling", "undersample", "focal", False),
    ("Weighted BCE Loss", "none", "weighted_bce", False),
    ("Focal Loss + Weighted Sampler", "none", "focal", True),
]

results_summary = []

for name, balance_tech, loss_type, weighted_sampler in techniques:
    print(f"\n{'='*60}")
    print(f"EXPERIMENT: {name}")
    print(f"{'='*60}")
    
    # Apply balancing
    X_train_bal, y_train_bal = apply_balancing_technique(X_train, y_train, balance_tech)
    
    # Train model
    model, results, optimal_threshold = train_model(
        X_train_bal, y_train_bal, X_val, y_val, 
        loss_type=loss_type, use_weighted_sampler=weighted_sampler
    )
    
    # Store results
    optimal_preds = (results['probabilities'] > optimal_threshold).astype(int)
    results_summary.append({
        'technique': name,
        'f1': f1_score(results['true_labels'], optimal_preds),
        'mcc': matthews_corrcoef(results['true_labels'], optimal_preds),
        'roc_auc': results['roc_auc'],
        'pr_auc': results['pr_auc'],
        'threshold': optimal_threshold
    })

# ===============================================
# 9. Results Summary
# ===============================================
print("\n" + "="*80)
print("FINAL RESULTS SUMMARY")
print("="*80)
print(f"{'Technique':<25} {'F1':<8} {'MCC':<8} {'ROC-AUC':<8} {'PR-AUC':<8} {'Threshold':<10}")
print("-" * 80)

for result in results_summary:
    print(f"{result['technique']:<25} "
          f"{result['f1']:<8.4f} "
          f"{result['mcc']:<8.4f} "
          f"{result['roc_auc']:<8.4f} "
          f"{result['pr_auc']:<8.4f} "
          f"{result['threshold']:<10.3f}")

# Find best technique
best_technique = max(results_summary, key=lambda x: x['f1'])
print(f"\nBest technique based on F1-score: {best_technique['technique']}")
print(f"Best F1-score: {best_technique['f1']:.4f}")

print("\nExperiment completed! Choose the best performing technique for your final model.")

# ===============================================
# 10. Best Model Testing on New Dataset
# ===============================================

def apply_best_technique(X_train, y_train, best_technique_name):
    """Apply the best performing technique identified from experiments"""
    
    technique_mapping = {
        "Original (Imbalanced)": ("none", "focal", False),
        "Manual SMOTE": ("smote", "focal", False),
        "SMOTE (k=5)": ("borderline_smote", "focal", False),
        "SMOTE + Undersampling": ("smote_tomek", "focal", False),
        "Random Undersampling": ("undersample", "focal", False),
        "Weighted BCE Loss": ("none", "weighted_bce", False),
        "Focal Loss + Weighted Sampler": ("none", "focal", True),
    }
    
    balance_tech, loss_type, weighted_sampler = technique_mapping[best_technique_name]
    
    print(f"Applying best technique: {best_technique_name}")
    print(f"Balance technique: {balance_tech}, Loss: {loss_type}, Weighted sampler: {weighted_sampler}")
    
    # Apply the balancing technique
    X_train_bal, y_train_bal = apply_balancing_technique(X_train, y_train, balance_tech)
    
    return X_train_bal, y_train_bal, loss_type, weighted_sampler

def load_and_preprocess_new_dataset(file_path):
    """Load and preprocess new dataset using same preprocessing pipeline"""
    print(f"\nLoading new dataset from: {file_path}")
    
    try:
        # Load new dataset
        df_new = pd.read_csv(file_path)
        print(f"New dataset loaded with {len(df_new)} samples.")
        
        # Check if the dataset has the expected columns
        required_columns = ["On", "Off", "Active"]
        if not all(col in df_new.columns for col in required_columns):
            print(f"Warning: Expected columns {required_columns}")
            print(f"Available columns: {list(df_new.columns)}")
            # Try to infer column mappings or ask user to specify
            return None, None, None
        
        # Extract sequences and labels
        on_sequences_new = df_new["On"].values
        off_sequences_new = df_new["Off"].values
        labels_new = df_new["Active"].values
        
        print(f"New dataset class distribution: {Counter(labels_new)}")
        print(f"New dataset positive class ratio: {sum(labels_new)/len(labels_new)*100:.2f}%")
        
        # Apply same preprocessing as original dataset
        X_combined_new = []
        for on_seq, off_seq in zip(on_sequences_new, off_sequences_new):
            on_encoded = one_hot_encode(on_seq)
            off_encoded = one_hot_encode(off_seq)
            combined = np.stack([on_encoded, off_encoded], axis=0)
            X_combined_new.append(combined)
        
        X_new = np.array(X_combined_new, dtype=np.float32)
        y_new = np.array(labels_new, dtype=np.float32)
        
        print(f"New dataset preprocessed. Input shape: {X_new[0].shape}")
        
        return X_new, y_new, df_new
        
    except Exception as e:
        print(f"Error loading new dataset: {e}")
        return None, None, None

def train_best_model_on_new_data(X_new, y_new, best_technique_name, 
                                test_size=0.2, random_state=42):
    """Train the best model configuration on new dataset"""
    
    print(f"\n{'='*60}")
    print(f"TRAINING BEST MODEL ON NEW DATASET")
    print(f"Best technique: {best_technique_name}")
    print(f"{'='*60}")
    
    # Split new dataset
    X_train_new, X_test_new, y_train_new, y_test_new = train_test_split(
        X_new, y_new, test_size=test_size, random_state=random_state, 
        stratify=y_new if len(np.unique(y_new)) > 1 else None
    )
    
    print(f"New dataset split: {len(X_train_new)} train, {len(X_test_new)} test samples")
    print(f"New training class distribution: {Counter(y_train_new)}")
    print(f"New test class distribution: {Counter(y_test_new)}")
    
    # Apply best technique
    X_train_bal, y_train_bal, loss_type, weighted_sampler = apply_best_technique(
        X_train_new, y_train_new, best_technique_name
    )
    
    # Train model with best configuration
    print(f"\nTraining model with best configuration...")
    model_new, results_new, optimal_threshold_new = train_model(
        X_train_bal, y_train_bal, X_test_new, y_test_new,
        loss_type=loss_type, use_weighted_sampler=weighted_sampler
    )
    
    return model_new, results_new, optimal_threshold_new, X_test_new, y_test_new

def compare_model_performance(original_results, new_results, best_technique_name):
    """Compare performance between original and new dataset"""
    
    print(f"\n{'='*60}")
    print(f"PERFORMANCE COMPARISON")
    print(f"{'='*60}")
    
    # Get the results for the best technique from original experiments
    original_best = None
    for result in original_results:
        if result['technique'] == best_technique_name:
            original_best = result
            break
    
    if original_best is None:
        print("Error: Could not find original results for best technique")
        return
    
    # Calculate new results with optimal threshold
    optimal_preds_new = (new_results['probabilities'] > new_results.get('optimal_threshold', 0.5)).astype(int)
    
    new_metrics = {
        'f1': f1_score(new_results['true_labels'], optimal_preds_new),
        'mcc': matthews_corrcoef(new_results['true_labels'], optimal_preds_new),
        'roc_auc': new_results['roc_auc'],
        'pr_auc': new_results['pr_auc']
    }
    
    print(f"{'Metric':<15} {'Original Dataset':<15} {'New Dataset':<15} {'Difference':<15}")
    print("-" * 60)
    
    for metric in ['f1', 'mcc', 'roc_auc', 'pr_auc']:
        original_val = original_best[metric]
        new_val = new_metrics[metric]
        diff = new_val - original_val
        
        print(f"{metric.upper():<15} "
              f"{original_val:<15.4f} "
              f"{new_val:<15.4f} "
              f"{diff:+15.4f}")
    
    # Performance interpretation
    print(f"\nPerformance Analysis:")
    if new_metrics['f1'] > original_best['f1']:
        print(f"✓ Model performs BETTER on new dataset (F1: {new_metrics['f1']:.4f} vs {original_best['f1']:.4f})")
    elif new_metrics['f1'] < original_best['f1'] - 0.05:  # 5% threshold
        print(f"⚠ Model performs WORSE on new dataset (F1: {new_metrics['f1']:.4f} vs {original_best['f1']:.4f})")
        print("  Consider retraining or using different technique for this dataset")
    else:
        print(f"≈ Model performs SIMILARLY on new dataset (F1: {new_metrics['f1']:.4f} vs {original_best['f1']:.4f})")
    
    return new_metrics

def save_model_and_results(model, results, technique_name, file_prefix="best_crispr_model"):
    """Save the trained model and results"""
    try:
        # Save model state dict
        torch.save(model.state_dict(), f"{file_prefix}_{technique_name.replace(' ', '_').lower()}.pt")
        
        # Save results as numpy arrays
        np.save(f"{file_prefix}_predictions.npy", results['predictions'])
        np.save(f"{file_prefix}_probabilities.npy", results['probabilities'])
        np.save(f"{file_prefix}_true_labels.npy", results['true_labels'])
        
        print(f"\nModel and results saved with prefix: {file_prefix}")
        print("Files saved:")
        print(f"  - {file_prefix}_{technique_name.replace(' ', '_').lower()}.pt")
        print(f"  - {file_prefix}_predictions.npy")
        print(f"  - {file_prefix}_probabilities.npy")
        print(f"  - {file_prefix}_true_labels.npy")
        
    except Exception as e:
        print(f"Error saving model: {e}")

# ===============================================
# 11. Main execution for new dataset testing
# ===============================================

def run_best_model_on_new_dataset(new_dataset_path):
    """Main function to run the best model on new dataset"""
    
    # Identify best technique from previous experiments
    print(f"\n{'='*40}")
    print("SELECTING BEST MODEL FOR NEW DATASET TESTING")
    print("="*40)
    
    best_technique = max(results_summary, key=lambda x: x['f1'])
    best_technique_name = best_technique['technique']
    
    print(f"Best performing technique: {best_technique_name}")
    print(f"Best F1-score on original dataset: {best_technique['f1']:.4f}")
    print(f"Other metrics - MCC: {best_technique['mcc']:.4f}, ROC-AUC: {best_technique['roc_auc']:.4f}")
    
    # Load and preprocess new dataset
    X_new, y_new, df_new = load_and_preprocess_new_dataset(new_dataset_path)
    
    if X_new is None:
        print("Failed to load new dataset. Please check the file path and format.")
        return None
    
    # Train best model on new dataset
    try:
        model_new, results_new, optimal_threshold_new, X_test_new, y_test_new = train_best_model_on_new_data(
            X_new, y_new, best_technique_name
        )
        
        # Add optimal threshold to results for comparison
        results_new['optimal_threshold'] = optimal_threshold_new
        
        # Compare performance
        new_metrics = compare_model_performance(results_summary, results_new, best_technique_name)
        
        # Save model and results
        save_model_and_results(model_new, results_new, best_technique_name, "new_dataset_best_model")
        
        print(f"\n{'='*80}")
        print("NEW DATASET TESTING COMPLETED SUCCESSFULLY")
        print("="*80)
        print(f"Final performance on new dataset:")
        print(f"  F1-Score: {new_metrics['f1']:.4f}")
        print(f"  MCC: {new_metrics['mcc']:.4f}")
        print(f"  ROC-AUC: {new_metrics['roc_auc']:.4f}")
        print(f"  PR-AUC: {new_metrics['pr_auc']:.4f}")
        print(f"  Optimal Threshold: {optimal_threshold_new:.3f}")
        
        return model_new, results_new, new_metrics
        
    except Exception as e:
        print(f"Error during model training on new dataset: {e}")
        return None

# ===============================================
# 12. Usage Example and Instructions
# ===============================================

print(f"\n{'='*40}")
print("READY FOR NEW DATASET TESTING")
print("="*40)




new_model, new_results, new_metrics = run_best_model_on_new_dataset("/kaggle/input/crisper-dataset/all_off_target.csv")