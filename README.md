# Polyphonic Guitar Tablature Transcription

This project implements a Convolutional Recurrent Neural Network (CRNN) to automatically transcribe raw guitar audio recordings into accurate, string-level and fret-level tablature.

## Overview
Transcribing guitar audio is uniquely challenging due to polyphony (multiple notes playing simultaneously), harmonies, and the unique layout of the fretboard where the exact same pitch can be played on multiple different strings.

This pipeline utilizes Constant-Q Transforms (CQT) to extract frequency features from audio and maps those temporal auditory features to a 6-string, 26-class target mechanism (25 frets + 1 silent class) using sequence models.

## Model Architecture
- **Input:** 96-bin Constant-Q Transform (CQT) spectrograms.
- **CNN Backbone:** A deeply stacked Convolutional Neural Network (4 layers with Max Pooling and Batch Normalization) for acoustic feature extraction.
- **RNN Sequence Layer:** Bidirectional GRU (2 layers) to analyze temporal context and string sustain over time.
- **Output:** Fully connected linear layers mapping the sequence into `(Batch, Time, 6, 26)` logits.

## Performance Metrics
The model was evaluated using a rigorous, leak-proof methodology. It splits data strictly by acoustic track, guaranteeing that the model never evaluates its test metrics on the same backing track or recording it trained on.

On completely unseen test data, the CRNN achieves an honest **76.38% Masked F1-Score**:

| Metric | Score | Detail |
| :--- | :--- | :--- |
| **Accuracy** | `90.25%` | Overall frame-by-frame exact match accuracy across all 6 strings. |
| **Recall** | `88.17%` | Detects almost 90% of all real acoustic notes played in the audio! |
| **Precision** | `67.37%` | Precision tracks false positive "ghost notes" or incorrect fret choices. |
| **F1-Score** | `76.38%` | The balanced harmonic metric of accuracy and generalizability. |

## Pipeline Design
Built entirely in `training_pipeline.py`, this codebase unifies formatting and dataloading:
- **Leak Proofing**: Mathematically guarantees no training data leakage into Validation/Test by splitting datasets using extracted song ID hashes.
- **Robust Resumption**: Built-in master checkpoints storing neural weights, AdamW optimizer states, and epoch counters for seamless pause-and-play training.
- **Early Stopping**: Prevents overfitting by halting execution after 8 continuous epochs of stagnant validation progress.
  
## Usage
1. Extract your dataset inside `dataset/` alongside its `annotation/` directories.
2. Run `python 03_clean_pipeline.py`.
3. The script will automatically parse the annotations, extract the `.pt` precomputed features to disk, train the network with progress bars, and run the final Test Evaluation autonomously.
