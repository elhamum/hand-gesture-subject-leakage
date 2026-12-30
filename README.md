# Subject-independent hand gesture recognition from MediaPipe landmarks

Code for a study of how far reported accuracy in landmark-based gesture recognition extends to new people and to a new collection setting. A small feedforward network (FNN) is compared with an SVM, a Random Forest and k-NN on ten static one-handed gestures from HaGRIDv2: call, dislike, fist, like, mute, ok, one, palm, peace, rock.

## Contents

| Path | What it does |
|---|---|
| `notebooks/hagrid_subject_wise.ipynb` | Main notebook: annotation download, features, training, subject-disjoint test with subject-bootstrap intervals, sample-level against subject-wise cross-validation, ablations, CPU latency, external test |
| `notebooks/check_hand_direction.ipynb` | Hand direction in all HaGRIDv2 samples, using the models saved by the main notebook |
| `notebooks/extra_experiments.ipynb` | Additional experiments: leakage grid (people against samples per person), intervals for the cross-validation gaps, equal training subsets, rotation augmentation and direction-free features, paired external differences |
| `analysis/rotation_tests.py` | Rotation, mirroring and image-shape tests on the external photos |
| `analysis/little_finger_and_shape.py` | Little finger set to horizontal, and hand-shape measures for the confused gestures |
| `analysis/paired_external_variants.py` | Paired external difference between two rotation variants (unplanned, made after the results were seen) |
| `analysis/grid_sensitivity.py` | How the leakage grid changes between draws of people and when one person is left out (added after the grid results were known) |
| `analysis/paper_figures.py` | Figures 1 and 2 of the paper |
| `analysis/leakage_plot.py` | Plot of the cross-validation results. It needs no external data or models |
| `collection_page/index.html` | Web page used to collect the external landmarks |
| `results/protocolBC_summary.csv` | Cross-validation means and SDs (first run), drawn by `leakage_plot.py` |
| `data/external_format_example.csv` | Column layout of an external landmark file, with placeholder values |

## Run the main notebook

1. Open `notebooks/hagrid_subject_wise.ipynb` in Google Colab. It downloads the HaGRIDv2 annotations (no images) and saves everything under `MyDrive/jcce_gesture/`.
2. For the full study, set `FAST_MODE = False` in the CONFIG cell. This runs the cross-validation protocols, the ablations and the latency test. The default, `FAST_MODE = True`, uses one seed and runs only the subject-disjoint test and the external test.
3. Run all cells. Tables, figures and `results.json` go to `runs/<date_time>/`, and trained models go to `model_checkpoints/`.

To run it outside Colab, install `requirements.txt` and set `DATA_DIR` and `OUT_DIR`. For a quick check of the code, set `QUICK_TEST=1`, which gives numbers that are not meaningful.

The notebook also writes the extracted feature table (`features_hagridv2_10class.csv.gz`, about 69 MB). It is not stored here because of its size. It holds no age, gender or race fields.

## Run the additional experiments

Run `notebooks/extra_experiments.ipynb` after the main notebook, on the same Google Drive. It needs the landmark cache, the four saved models and the external landmark files. It checks that the external set is the one in the paper (13 people, 232 photos) and stops if it is not. Results go to `extra_experiments/v1/`. Finished parts are saved, so an interrupted run continues where it stopped.

The design is stated in the second cell and was fixed before any result of that notebook was seen. The FNN is retrained there with a batched version of the same network, so its numbers can differ slightly from the main notebook. The run reported in the paper used TensorFlow 2.22.0, while the main notebook used 2.21.0.

To repeat the unplanned comparison of the two rotation variants, use the files that the notebook saves in `extra_experiments/v1/units/`:

```bash
python analysis/paired_external_variants.py path/to/external units/or_FNN_coords.npz units/or_FNN_coords_90-for-all.npz units/or_FNN_coords_gesture-bounded-rotation.npz
```

To check how much the leakage grid depends on the draws of people, use the saved files and tables of the same run. This check was added after the grid results were known:

```bash
python analysis/grid_sensitivity.py extra_experiments/v1/units extra_experiments/v1/tables grid_sensitivity.csv
```

## Run the analysis scripts

These need the models saved by the main notebook (`FNN_seed0.keras`, `SVM_seed0.pkl`) and the external landmark files:

```bash
pip install -r requirements.txt
export MODEL_DIR=path/to/model_checkpoints/<settings> WEBCAM_DIR=path/to/external OUT_DIR=output
python analysis/rotation_tests.py
python analysis/little_finger_and_shape.py
python analysis/paper_figures.py
python analysis/leakage_plot.py
```

The rotation results are diagnostic. They use the test photos and their labels, so they are not a measure of accuracy.

Load the `.pkl` file only if you made it yourself, because opening a pickle file can run code.

## External landmark data

The external set holds hand landmarks from 13 people. It is **not in this repository** and is available from the author on request. Each file has the columns shown in `data/external_format_example.csv`: `participant`, `label`, and `x0..z20` in MediaPipe order, normalised to the image, with landmark 0 at the wrist. The analysis scripts also need `accepted`, `img_w` and `img_h`.

## Collection page

`collection_page/index.html` is the page used in the study. Its download button was changed and unused storage code was removed, so that it runs on any web server. The instructions, drawings and photo checks are unchanged. It needs two parts that are not included: the MediaPipe Tasks Vision 0.10.21 files in `collection_page/lib/`, and the hand landmarker model saved as `lib/hand_landmarker_task.wasm`. Its drawing of "call" shows the little finger pointing up, whereas HaGRIDv2 samples show it sideways. The paper discusses this difference, so correct the drawing before using the page in a new study.

## Licence and citation

The code is under the MIT licence (`LICENSE`). HaGRIDv2 has its own licence, described in `NOTICE.md`. If you use this code, please cite the paper (details will be added after publication) and the HaGRID papers listed in `NOTICE.md`.
