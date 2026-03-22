import os
from pathlib import Path
import torch
import numpy as np
import librosa
import xml.etree.ElementTree as ET
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
import gc

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# ==========================================
# 1. DATASET DEFINITION
# ==========================================
class GuitarTabDataset(Dataset):
    def __init__(self, root_dir, subsets=[1,2,3], hop_length=512, n_bins=96, bins_per_octave=24):
        self.root_dir = Path(root_dir)
        self.hop_length = hop_length
        self.n_bins = n_bins
        self.bins_per_octave = bins_per_octave
        self.sr = 44100
        self.data = []

        total_loaded = 0
        for subset in subsets:
            subset_path = self.root_dir / f'dataset{subset}'
            if not subset_path.exists():
                print(f"Warning: dataset{subset} not found")
                continue

            subset_loaded = 0
            for audio_dir in subset_path.rglob('audio'):
                annot_dir = audio_dir.parent / 'annotation'
                if not annot_dir.exists(): continue

                wav_files = sorted([f for f in audio_dir.iterdir() if f.suffix.lower() == '.wav'])
                for wav_path in wav_files:
                    xml_path = annot_dir / f'{wav_path.stem}.xml'
                    if not xml_path.exists(): continue

                    try:
                        tree = ET.parse(xml_path)
                        events = []
                        for event in tree.findall('.//event'):
                            def get_text(tag, default=None):
                                e = event.find(tag)
                                return e.text if e is not None else default
                            events.append({
                                'onset': float(get_text('onsetSec', 0.0)),
                                'offset': float(get_text('offsetSec', 0.0)),
                                'string': int(get_text('stringNumber', -1)),
                                'fret': int(get_text('fretNumber', -1))
                            })
                        if events:
                            # Extract song root name to prevent leakage
                            # (e.g., '00_BN1-129-Eb_comp' -> '00_BN1-129-Eb')
                            song_id = wav_path.stem.split('_comp')[0].split('_solo')[0]
                            
                            self.data.append({
                                'audio_path': str(wav_path),
                                'song_id': song_id,  # Track this for leak-proof splitting!
                                'events': pd.DataFrame(events)
                            })
                            subset_loaded += 1
                    except Exception as e:
                        pass
            total_loaded += subset_loaded
        print(f"Total samples loaded from XMLs: {total_loaded}")

    def __len__(self): return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        y, _ = librosa.load(item['audio_path'], sr=self.sr)
        cqt = np.abs(librosa.cqt(y, sr=self.sr, hop_length=self.hop_length,
                                n_bins=self.n_bins, bins_per_octave=self.bins_per_octave))
        cqt_db = librosa.amplitude_to_db(cqt, ref=np.max)
        features = torch.tensor(cqt_db, dtype=torch.float32).unsqueeze(0)

        num_frames = features.shape[2]
        labels = torch.zeros(6, 25, num_frames, dtype=torch.float32)

        df = item['events']
        for _, row in df.iterrows():
            if row['string'] == -1 or row['fret'] == -1: continue
            s, f = int(row['string']) - 1, int(row['fret'])
            if not (0 <= s < 6 and 0 <= f < 25): continue

            start_frame = int(round(row['onset'] * self.sr / self.hop_length))
            end_frame = int(round(row['offset'] * self.sr / self.hop_length)) + 1
            start_frame = max(0, min(start_frame, num_frames))
            end_frame = max(start_frame, min(end_frame, num_frames))

            labels[s, f, start_frame:end_frame] = 1.0

        return features, labels.view(150, num_frames), item['song_id']

# ==========================================
# 2. PRECOMPUTING & LEAK-PROOF SPLIT
# ==========================================
class PrecomputedGuitarDataset(Dataset):
    def __init__(self, precompute_dir, indices=None):
        self.precompute_dir = Path(precompute_dir)
        files = sorted([f for f in self.precompute_dir.iterdir() if f.name.startswith('feat_')])
        if indices is not None:
            self.files = [files[i] for i in indices]
        else:
            self.files = files

    def __len__(self): return len(self.files)

    def __getitem__(self, idx):
        # Extract the original index number from "feat_XXX.pt"
        orig_idx = self.files[idx].name.split('_')[1].split('.')[0]
        feat_path = self.precompute_dir / f'feat_{orig_idx}.pt'
        lab_path = self.precompute_dir / f'lab_{orig_idx}.pt'
        return torch.load(feat_path, map_location='cpu'), torch.load(lab_path, map_location='cpu')

def create_leak_proof_dataloaders(dataset_obj, precompute_dir, batch_size=2):
    # 1. Gather all unique song base names to prevent leakage
    song_ids = [item['song_id'] for item in dataset_obj.data]
    unique_songs = list(set(song_ids))
    
    # Shuffle the unique songs reliably
    np.random.seed(42)
    np.random.shuffle(unique_songs)
    
    # Split by actual distinct songs (80% / 10% / 10%)
    n_train = int(0.8 * len(unique_songs))
    n_val = int(0.1 * len(unique_songs))
    
    train_songs = set(unique_songs[:n_train])
    val_songs = set(unique_songs[n_train:n_train+n_val])
    test_songs = set(unique_songs[n_train+n_val:])
    
    # Assign indices based on what song the index belongs to
    train_idx, val_idx, test_idx = [], [], []
    for i, sid in enumerate(song_ids):
        if sid in train_songs: train_idx.append(i)
        elif sid in val_songs: val_idx.append(i)
        else: test_idx.append(i)
        
    print(f"Leak-proof splits (by distinct songs) -> Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)}")
    
    train_set = PrecomputedGuitarDataset(precompute_dir, train_idx)
    val_set = PrecomputedGuitarDataset(precompute_dir, val_idx)
    test_set = PrecomputedGuitarDataset(precompute_dir, test_idx)
    
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, collate_fn=new_collate_fn)
    val_loader   = DataLoader(val_set, batch_size=batch_size, shuffle=False, collate_fn=new_collate_fn)
    test_loader  = DataLoader(test_set, batch_size=batch_size, shuffle=False, collate_fn=new_collate_fn)
    
    return train_loader, val_loader, test_loader

# ==========================================
# 3. COLLATOR & MODEL (Must use the 26-class version!)
# ==========================================
def new_collate_fn(batch):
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
        self.fc = nn.Linear(512, 156) # 6 strings * 26 physical states

    def forward(self, x):
        b, _, _, t = x.shape
        x = self.cnn(x)
        x = x.permute(0, 3, 1, 2).contiguous().view(b, t, -1)
        x, _ = self.rnn(x)
        return self.fc(x).view(b, t, 6, 26)

# ==========================================
# 4. TRAINING PIPELINE EXECUTION
# ==========================================
if __name__ == '__main__':
    root_dir = r"D:\Islington College\3rd year\Project\dataset\dataset"
    precompute_dir = r"D:\Islington College\3rd year\Project\dataset\precomputed"
    save_path = r"D:\project\training\model\best_crnn_fixed.pth"
    
    # Note: If you haven't precomputed the dataset, run precomputation here.
    dataset = GuitarTabDataset(root_dir)
    train_loader, val_loader, test_loader = create_leak_proof_dataloaders(dataset, precompute_dir)
    
    model = GuitarTabCRNN().to(device)
    class_weights = torch.ones(26).to(device)
    class_weights[25] = 0.05 
    criterion = nn.CrossEntropyLoss(weight=class_weights, ignore_index=26)
    
    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=3, factor=0.5)
    scaler = GradScaler()
    
    best_val_loss = float('inf')
    start_epoch = 0
    epochs_no_improve = 0
    early_stop_patience = 8
    
    checkpoint_path = r"D:\project\training\training_checkpoint.pth"
    if os.path.exists(checkpoint_path):
        print(f"Loading checkpoint from {checkpoint_path}...")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_loss = checkpoint['best_val_loss']
        epochs_no_improve = checkpoint['epochs_no_improve']
        print(f"Resumed from epoch {start_epoch} | Best Val Loss: {best_val_loss:.4f}")
        
    print("Starting Training...")
    for epoch in range(start_epoch, 50): # Increased to 50 epochs due to early stopping
        model.train()
        train_loss = 0.0
        for feats, labs in tqdm(train_loader, desc=f"Epoch {epoch+1} Train"):
            feats, labs = feats.to(device), labs.to(device)
            optimizer.zero_grad()
            with autocast():
                outs = model(feats).permute(0, 3, 2, 1)
                labs = labs.permute(0, 2, 1)
                loss = criterion(outs, labs)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item()
            
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for feats, labs in val_loader:
                feats, labs = feats.to(device), labs.to(device)
                with autocast():
                    outs = model(feats).permute(0, 3, 2, 1)
                    labs = labs.permute(0, 2, 1)
                    loss = criterion(outs, labs)
                val_loss += loss.item()
                
        avg_train = train_loss / len(train_loader)
        avg_val = val_loss / len(val_loader)
        print(f"Epoch {epoch+1} | Train: {avg_train:.4f} | Val: {avg_val:.4f}")
        
        scheduler.step(avg_val)
        
        # Save every epoch's state to pick up where we left off later
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_val_loss': best_val_loss if avg_val >= best_val_loss else avg_val,
            'epochs_no_improve': epochs_no_improve + 1 if avg_val >= best_val_loss else 0
        }, checkpoint_path)
        
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            epochs_no_improve = 0
            torch.save(model.state_dict(), save_path)
            print("  → Saved Best Model.")
        else:
            epochs_no_improve += 1
            print(f"  → No improvement for {epochs_no_improve} epochs.")
            if epochs_no_improve >= early_stop_patience:
                print(f"Early stopping triggered at epoch {epoch+1}!")
                break
            
    # ==========================================
    # 5. TEST EVALUATION
    # ==========================================
    print("\n--- Final Test Evaluation ---")
    model.load_state_dict(torch.load(save_path, map_location=device))
    model.eval()
    
    tp, fp, fn = 0, 0, 0
    correct_frames, total_frames = 0, 0
    
    with torch.no_grad():
        for feats, labs in tqdm(test_loader, desc="EVAL"):
            feats, labs = feats.to(device), labs.to(device)
            preds = torch.argmax(model(feats), dim=-1)
            
            valid_mask = (labs != 26)
            v_preds, v_labs = preds[valid_mask], labs[valid_mask]
            
            correct_frames += (v_preds == v_labs).sum().item()
            total_frames += valid_mask.sum().item()
            
            pred_active, lab_active = (v_preds < 25), (v_labs < 25)
            tp += ((pred_active) & (lab_active) & (v_preds == v_labs)).sum().item()
            fp += ((pred_active) & (v_preds != v_labs)).sum().item()
            fn += ((lab_active) & (v_preds != v_labs)).sum().item()
            
    prec = tp / (tp + fp + 1e-8)
    rec = tp / (tp + fn + 1e-8)
    f1 = 2 * prec * rec / (prec + rec + 1e-8)
    acc = correct_frames / (total_frames + 1e-8)
    
    print(f"Test Acc: {acc:.4f} | Prec: {prec:.4f} | Rec: {rec:.4f} | F1: {f1:.4f}")
