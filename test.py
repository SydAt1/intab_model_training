import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from torch.nn.utils.rnn import pad_sequence
import numpy as np
from pathlib import Path
from tqdm.notebook import tqdm

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ---> UPDATE THESE PATHS TO YOUR REAL DATA DIRECTORIES <---
precompute_dir = "precomputed"
model_weights_path = "best_crnn_fixed.pth"

# 1. Load Precomputed Data & Do the "Leaky" Split
class PrecomputedGuitarDataset(Dataset):
    def __init__(self, precompute_dir):
        self.precompute_dir = Path(precompute_dir)
        self.files = sorted([f for f in self.precompute_dir.iterdir() if f.name.startswith('feat_')])
    def __len__(self): return len(self.files)
    def __getitem__(self, idx):
        feat_path = self.precompute_dir / f'feat_{idx}.pt'
        lab_path = self.precompute_dir / f'lab_{idx}.pt'
        return torch.load(feat_path, map_location='cpu'), torch.load(lab_path, map_location='cpu')

dataset = PrecomputedGuitarDataset(precompute_dir)

# The Leaky Split: Randomly shuffling tracks across subsets!
train_size = int(0.8 * len(dataset))
val_size = int(0.1 * len(dataset))
test_size = len(dataset) - train_size - val_size
train_set, val_set, test_set = random_split(
    dataset, [train_size, val_size, test_size], generator=torch.Generator().manual_seed(42)
)

# 2. Recreate the precise 26-class Collate Function
def collate_fn(batch):
    features, labels = zip(*batch)
    lengths = torch.tensor([f.shape[2] for f in features])
    features_seq = [f.permute(2, 0, 1) for f in features]
    labels_seq = [l.permute(1, 0) for l in labels]
    padded_features = pad_sequence(features_seq, batch_first=True, padding_value=0.0).permute(0, 2, 3, 1)
    padded_labels = pad_sequence(labels_seq, batch_first=True, padding_value=0.0)
    
    B, max_T, _ = padded_labels.shape
    labels_3d = padded_labels.view(B, max_T, 6, 25)
    target_classes = torch.full((B, max_T, 6), 25, dtype=torch.long)
    max_vals, active_frets = labels_3d.max(dim=-1)
    active_mask = max_vals > 0
    target_classes[active_mask] = active_frets[active_mask]
    for i, length in enumerate(lengths):
        target_classes[i, length:, :] = 26
    return padded_features, target_classes

batch_size = 2
train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
val_loader   = DataLoader(val_set, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
test_loader  = DataLoader(test_set, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

# 3. Define the Model Architecture & Load Your Saved Weights
class GuitarTabCRNN(nn.Module):
    def __init__(self, n_bins=96):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, (5,5), padding=(2,2)), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d((2,1)),
            nn.Conv2d(64, 128, (5,5), padding=(2,2)), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d((2,1)),
            nn.Conv2d(128, 256, (3,3), padding=(1,1)), nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d((2,1)),
            nn.Conv2d(256, 256, (3,3), padding=(1,1)), nn.BatchNorm2d(256), nn.ReLU(),
        )
        self.rnn = nn.GRU(256 * (n_bins // 8), 256, num_layers=2, bidirectional=True, batch_first=True, dropout=0.3)
        self.fc = nn.Linear(512, 156)
        
    def forward(self, x):
        b, _, _, t = x.shape
        x = self.cnn(x)
        x = x.permute(0, 3, 1, 2).contiguous().view(b, t, -1)
        x, _ = self.rnn(x)
        return self.fc(x).view(b, t, 6, 26)

print("Loading model...")
model = GuitarTabCRNN().to(device)
model.load_state_dict(torch.load(model_weights_path, map_location=device))
model.eval()

# 4. Evaluation Function
def evaluate_loader(loader, name=""):
    tp, fp, fn = 0, 0, 0
    correct_frames, total_frames = 0, 0
    
    with torch.no_grad():
        for feats, labs in tqdm(loader, desc=f"Evaluating {name}"):
            feats, labs = feats.to(device), labs.to(device)
            preds = torch.argmax(model(feats), dim=-1)
            
            valid_mask = (labs != 26)
            v_preds, v_labs = preds[valid_mask], labs[valid_mask]
            
            correct_frames += (v_preds == v_labs).sum().item()
            total_frames += valid_mask.sum().item()
            
            # Predict active fret (0-24) vs silence (25)
            pred_active, lab_active = (v_preds < 25), (v_labs < 25)
            
            tp += ((pred_active) & (lab_active) & (v_preds == v_labs)).sum().item()
            fp += ((pred_active) & (v_preds != v_labs)).sum().item()
            fn += ((lab_active) & (v_preds != v_labs)).sum().item()
            
    prec = tp / (tp + fp + 1e-8)
    rec = tp / (tp + fn + 1e-8)
    f1 = 2 * prec * rec / (prec + rec + 1e-8)
    acc = correct_frames / (total_frames + 1e-8)
    print(f"[{name}] Acc: {acc:.4f} | Prec: {prec:.4f} | Rec: {rec:.4f} | F1: {f1:.4f}")

# 5. Run it!
print("\n--- Leakage Evaluation ---")
evaluate_loader(train_loader, "Train")
evaluate_loader(val_loader, "Validation")
evaluate_loader(test_loader, "Test")
