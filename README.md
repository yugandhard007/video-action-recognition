# Human Action Recognition in Video (UCF101)

Classifies short video clips into human actions using CNN backbones with temporal models. The main idea is **frame selection**: instead of sampling frames at fixed intervals, pick the frames where the scene actually changes (histogram difference), so a short sequence carries more of the action.

**Walk-through:** a short captioned tour of this case study ([full video](assets/walkthrough.mp4)).

![Walk-through](assets/walkthrough.gif)

## Results (10-class UCF101 subset)

| Model | Frame selection | Best val. accuracy |
|---|---|---|
| LRCN / ConvLSTM from scratch | fixed interval | ~0.45–0.50 |
| ResNet50 / EfficientNet transfer | histogram difference | 0.71 |
| VGG / Xception / InceptionV3 transfer | random, skip, histogram | up to 0.78 |
| EfficientNet + attention | histogram difference | 0.87 |
| **ConvLSTM + attention on EfficientNet features** | histogram difference | **0.88** |

Numbers are the best validation-epoch accuracy printed in each notebook (reported, not re-run). The validation split was also used to pick the epoch, so treat them as optimistic; there is no separate test set.

## Notebooks (in `notebooks/`)

| Notebook | Purpose |
|---|---|
| `understanding_data_with10Classes.ipynb` | Data exploration, frame extraction, ConvLSTM and LRCN baselines |
| `Find_significant_frames_hist_difference.ipynb` | Histogram-difference frame selection |
| `RN50_EffNet_Transfer_learning_with_all_frame_selection.ipynb` | ResNet50 and EfficientNetV2 transfer learning |
| `VGG_Xcep_IncepV3Transfer_learning_with_all_frame_selection.ipynb` | VGG16, Xception, InceptionV3 with three frame-selection strategies |
| `effNet_Attention_TransferLearning_withFrameSelection.ipynb` | EfficientNet features + attention |
| `attention_convLSTM_EffNet_TL_with_frameSelect.ipynb` | Best model: ConvLSTM + attention |
| `Xcep_IncepV3Transfer_learning_with_all_frame_selection.ipynb` | Xception / InceptionV3 variant runs |

## Stack

TensorFlow / Keras, OpenCV, scikit-learn. Data: [UCF101](https://www.crcv.ucf.edu/data/UCF101.php) (not included).

## Next steps

- Hold out a test split (UCF101 official split 1) and report test accuracy once.
- Compare with a video transformer baseline (e.g. VideoMAE) on the same 10 classes.
