# Human Action Recognition in Video (UCF101)

Classifies short video clips into 21 human-action classes. Each clip is cut to 20 frames, a frozen ImageNet CNN encodes each frame, and a temporal head (LSTM, bidirectional LSTM, attention or multi-head self-attention) predicts the action. The project compares three ways of choosing the 20 frames, including an **adaptive rule** that keeps a frame only when its colour histogram differs enough from the last kept frame.

Joint project with Suraj Kumar Sahoo, guided by Dr. Mrinal Kanti Das.

**Walk-through:** a short captioned tour of this case study ([full video](assets/walkthrough.mp4)).

![Walk-through](assets/walkthrough.gif)

## Data and split

- [UCF101](https://www.crcv.ucf.edu/data/UCF101.php): 101 action categories of realistic YouTube videos. This project uses 32 categories grouped into **21 classes** (for example, the nine "playing an instrument" categories become one class).
- Each category has 25 groups, and each group holds 4–7 clips cut from one longer video, so clips in a group look almost identical.
- Training and testing follow the official `trainlist01` / `testlist01` split, which keeps whole groups apart. **No test clip comes from a video seen in training.** A random clip-level split would leak.

## Pipeline

1. Decode every frame with OpenCV.
2. Select 20 frames with one of three methods:
   - **Skip**: every (N / 20)-th frame.
   - **Random**: 20 random frames kept in time order.
   - **Adaptive**: walk through the clip and keep frame *j* only when the Bhattacharyya distance between its colour histogram and the last kept frame's is above a threshold ε. ε is adjusted until exactly 20 frames survive, spread over the whole clip.
3. Resize to 224×224 and apply each backbone's preprocessing.
4. Encode each frame with a frozen backbone (VGG16, Xception, ResNet50 or EfficientNetV2-L, global average pooled).
5. Model time with a temporal head and classify with a softmax over 21 classes.

**Best model (0.879):** EfficientNetV2-L features → query and key `TimeDistributed(Dense(128))` → dot-product `Attention` across frames → concatenate with the raw features → `Bidirectional(LSTM(128))` → `Dense(64)` → softmax (21).

## Results (21 classes, official test split)

Accuracy on `testlist01` at the best epoch.

| Model | Skip | Random | Adaptive |
|---|---|---|---|
| CNN + LSTM, from scratch | 0.466 | – | – |
| ConvLSTM, from scratch | 0.480 | – | 0.514 |
| VGG16 + LSTM | 0.818 | 0.818 | 0.836 |
| Xception + LSTM | 0.759 | 0.763 | 0.782 |
| ResNet50 + LSTM | 0.708 | 0.810 | 0.783 |
| EfficientNetV2-L + LSTM | 0.823 | 0.834 | 0.839 |
| VGG16 + BiLSTM | – | – | 0.838 |
| EfficientNetV2-L + BiLSTM | – | 0.876 | 0.872 |
| EfficientNetV2-L + BiLSTM → attention | – | – | 0.858 |
| EfficientNetV2-L + positional encoding + multi-head self-attention | – | – | 0.833 |
| **EfficientNetV2-L + attention → BiLSTM** | 0.862 | 0.871 | **0.879** |

What the table shows:

- **Pretrained features do most of the work.** The same LSTM goes from 0.47 (from scratch, 100% training accuracy, so heavily overfit) to 0.84 on frozen EfficientNetV2-L features.
- **Adaptive frame selection helps a little.** It is the best of the three methods for 4 of 5 backbones, by 1–2 points. ResNet50 is the exception (random 0.810 vs adaptive 0.783).
- **Attention before the BiLSTM works best** (0.879), slightly ahead of a plain BiLSTM (0.872–0.876). Attention after the BiLSTM (0.858) and a transformer-style self-attention head (0.833) did worse on 20 frames.

**Read these numbers with care.** The test split was also used to pick the best epoch, and each setting is a single run, so differences of 1–2 points are suggestive, not proven. The table comes from the project's final presentation. The notebooks here contain the best model's runs and part of the sweep. The from-scratch CNN + LSTM run in `understanding_data_with10Classes.ipynb` used a 10-class sample.

**Sample predictions:** on 11 random test clips, the best model's top-1 class looked right for 10. The miss was a soccer-juggling clip read as PushUps (0.58, with SoccerJuggling second at 0.18). Low-confidence cases fall between look-alike actions (PushUps / PullUps, Cricket / FieldHockeyPenalty, LongJump / Shotput).

## Notebooks (in `notebooks/`)

| Notebook | Purpose |
|---|---|
| `understanding_data_with10Classes.ipynb` | Data exploration on a 10-class sample, frame extraction, ConvLSTM and LRCN baselines |
| `Find_significant_frames_hist_difference.ipynb` | Adaptive (histogram-distance) frame selection |
| `RN50_EffNet_Transfer_learning_with_all_frame_selection.ipynb` | ResNet50 and EfficientNetV2 transfer learning |
| `VGG_Xcep_IncepV3Transfer_learning_with_all_frame_selection.ipynb` | VGG16, Xception, InceptionV3 with three frame-selection methods |
| `Xcep_IncepV3Transfer_learning_with_all_frame_selection.ipynb` | Xception / InceptionV3 variant runs |
| `effNet_Attention_TransferLearning_withFrameSelection.ipynb` | EfficientNetV2-L features + attention |
| `attention_convLSTM_EffNet_TL_with_frameSelect.ipynb` | Best model (EfficientNetV2-L + attention + BiLSTM), the BiLSTM → attention variant, and ConvLSTM + attention |

## Stack

TensorFlow / Keras, OpenCV, scikit-learn. Data: [UCF101](https://www.crcv.ucf.edu/data/UCF101.php) (not included).

## Next steps

- Choose epochs on validation groups carved out of `trainlist01`, then report `testlist01` once.
- Average over official splits 1–3, with repeated runs.
- Add optical flow for look-alike actions.
- Compare with a video transformer baseline (e.g. VideoMAE) on the same 21 classes.
