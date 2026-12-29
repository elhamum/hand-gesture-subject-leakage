# Subject-independent hand gesture recognition from MediaPipe landmarks

Code for a study of how far reported accuracy in landmark-based gesture recognition extends to new people and to a new collection setting. A small feedforward network (FNN) is compared with an SVM, a Random Forest and k-NN on ten static one-handed gestures from HaGRIDv2: call, dislike, fist, like, mute, ok, one, palm, peace, rock.

## Contents

| Path | What it does |
|---|---|
| `notebooks/hagrid_subject_wise.ipynb` | Main notebook: annotation download, features, training, subject-disjoint test with subject-bootstrap intervals, sample-level against subject-wise cross-validation, ablations, CPU latency, external test |
| `notebooks/check_hand_direction.ipynb` | Hand direction in all HaGRIDv2 samples, using the models saved by the main notebook |
| `analysis/rotation_tests.py` | Rotation, mirroring and image-shape tests on the external photos |
| `analysis/little_finger_and_shape.py` | Little finger set to horizontal, and hand-shape measures for the confused gestures |
| `analysis/fig1_fig2.py`, `analysis/fig3_hand_direction.py` | Figures 1 to 3 of the paper |
| `collection_page/index.html` | Web page used to collect the external landmarks |
| `results/protocolBC_summary.csv` | Cross-validation means and SDs plotted in Figure 1 |
| `data/external_format_example.csv` | Column layout of an external landmark file, with placeholder values |

## Run the main notebook

1. Open `notebooks/hagrid_subject_wise.ipynb` in Google Colab. It downloads the HaGRIDv2 annotations (no images) and saves everything under `MyDrive/jcce_gesture/`.
2. For the full study, set `FAST_MODE = False` in the CONFIG cell. This runs the cross-validation protocols, the ablations and the latency test. The default, `FAST_MODE = True`, uses one seed and runs only the subject-disjoint test and the external test.
3. Run all cells. Tables, figures and `results.json` go to `runs/<date_time>/`, and trained models go to `model_checkpoints/`.

To run it outside Colab, install `requirements.txt` and set `DATA_DIR` and `OUT_DIR`. For a quick check of the code, set `QUICK_TEST=1`, which gives numbers that are not meaningful.

The notebook also writes the extracted feature table (`features_hagridv2_10class.csv.gz`, about 69 MB). It is not stored here because of its size. It holds no age, gender or race fields.

## Run the analysis scripts

These need the models saved by the main notebook (`FNN_seed0.keras`, `SVM_seed0.pkl`) and the external landmark files:

```bash
pip install -r requirements.txt
export MODEL_DIR=path/to/model_checkpoints/<settings> WEBCAM_DIR=path/to/external OUT_DIR=output
python analysis/rotation_tests.py
python analysis/little_finger_and_shape.py
python analysis/fig1_fig2.py
python analysis/fig3_hand_direction.py
```

`fig1_fig2.py` draws Figure 1 without any external data and then stops if the files for Figure 2 are missing. The rotation results are diagnostic. They use the test photos and their labels, so they are not a measure of accuracy.

Load the `.pkl` file only if you made it yourself, because opening a pickle file can run code.

## External landmark data

The external set holds hand landmarks from 13 people. It is **not in this repository** and is available from the author on request. Each file has the columns shown in `data/external_format_example.csv`: `participant`, `label`, and `x0..z20` in MediaPipe order, normalised to the image, with landmark 0 at the wrist. The analysis scripts also need `accepted`, `img_w` and `img_h`.

## Collection page

`collection_page/index.html` is the page used in the study. Its download button was changed and unused storage code was removed, so that it runs on any web server. The instructions, drawings and photo checks are unchanged. It needs two parts that are not included: the MediaPipe Tasks Vision 0.10.21 files in `collection_page/lib/`, and the hand landmarker model saved as `lib/hand_landmarker_task.wasm`. Its drawing of "call" shows the little finger pointing up, whereas HaGRIDv2 samples show it sideways. The paper discusses this difference, so correct the drawing before using the page in a new study.

## Licence and citation

The code is under the MIT licence (`LICENSE`). HaGRIDv2 has its own licence, described in `NOTICE.md`. If you use this code, please cite the paper (details will be added after publication) and the HaGRID papers listed in `NOTICE.md`.
