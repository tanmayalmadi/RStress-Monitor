# StressSense

**Estimating relative stress from keyboard, mouse and facial signals, live, while you work.**

StressSense gives you a fresh stress estimate every minute while you use your computer. It does not say "stressed or not". It reports how far you are above or below *your own* usual level, on a scale from -4 to +4.

Built by Tanmay Almadi, Computer Science and Engineering, IIT BHU.

---

## Table of contents

- [What is relative stress?](#what-is-relative-stress)
- [How it works](#how-it-works)
- [Privacy](#privacy)
- [Model and results](#model-and-results)
- [Project structure](#project-structure)
- [Getting started](#getting-started)
- [API reference](#api-reference)
- [Limitations](#limitations)
- [Future work](#future-work)

---

## What is relative stress?

Relative stress is how much more or less stressed someone is than their own average.

| Score | Meaning |
| --- | --- |
| Below 0 | Calmer than usual |
| Around 0 | Near this person's usual level |
| Above 0 | More stressed than usual |

For example, a score of **+1.5** means 1.5 points above this person's own average.

**Why relative?** People differ a lot in baseline stress. Some are tense by nature, others calm. Comparing a person only to themselves removes that personal baseline and is fairer.

**Input:** the last 5 to 10 minutes of behaviour. **Output:** one number, such as `+1.2`.

---

## How it works

StressSense has four parts:

```
Browser extension  ->  Backend API  ->  Model  ->  Dashboard
 (collects signals)     (FastAPI)      (8 nets)   (live chart)
```

| Part | Role |
| --- | --- |
| **Extension** | Counts key, mouse and tab events every second and averages face signals. Closes one row of 50 numbers each minute. |
| **Backend API** | FastAPI served by uvicorn. Loads the saved model once, cleans the data and returns a stress value. |
| **Model** | 8 small neural networks (4 MLP and 4 GRU) reading the last 5 or 10 minutes. Their outputs are averaged. |
| **Dashboard** | One HTML page. Asks the API every 5 seconds and draws the live chart. |

The model sits behind an API because the browser cannot run PyTorch.

### The 50 features per minute

| Group | Count |
| --- | --- |
| Facial (head pose, gaze, eyes, brows, mouth, facial action units) | 32 |
| Keyboard | 9 |
| Mouse | 7 |
| Window and tab changes | 2 |

### The browser extension

1. **Counts activity.** Key presses by type, mouse moves, clicks, scrolls and tab switches.
2. **Builds one row per minute.** Every 60 seconds the counts become one row of behaviour features.
3. **Keeps the camera on the device.** MediaPipe turns the webcam image into 32 face numbers.
4. **Sends to the API.** After 10 minutes of rows it posts them to the backend. The popup and badge show the latest score.

The model needs 10 minutes of rows before the first reading appears.

### The dashboard

- Cards at the top show status, the latest relative stress with its label, the average, and elapsed time.
- Labels are **Below**, **Near**, **Above** or **Well above** usual.
- The chart shows the last 30 readings, one per minute. The 0 line is the person's usual level.

---

## Privacy

- The text you type is **never recorded**. Only key counts by type are used.
- Webcam video is **never stored or sent**. Only 32 averaged face numbers leave the camera pipeline, and they are computed locally by MediaPipe.
- Predictions are kept in memory only (the last 240). Nothing is written to disk.

---

## Model and results

### Dataset

Trained on the public **SWELL** study: 25 people did office work under three conditions (normal, time pressure and interruptions).

- 25 participants, 75 work blocks (3 per person)
- 2,688 one-minute rows, 50 features each
- Label: `Stress_diff`, the person's stress rating for a block minus their own average, from -4 to +4

### Architecture: 8-network ensemble

| Architecture | What it sees |
| --- | --- |
| **MLP** | Mean and standard deviation of each feature over the window (100 numbers). Layers: 100, 128, 64, 1. Ignores minute order. |
| **GRU** | The window minute by minute, with a 64-number memory. Layers: GRU 64, 48, 1. Can pick up trends over time. |

2 architectures x 2 windows (5 and 10 min) x 2 random seeds = **8 models**. The outputs are averaged into one stress value.

### Training

- **Split by person:** 15 train, 5 validation, 5 test, so test people are never seen during training.
- **Preprocessing:** fill gaps with the median, then standardise each feature. Statistics come from training people only.
- **Windows:** a 5 or 10 minute window slides along each block. Each window is one training example.
- **Optimisation:** weighted mean squared error (each block counts equally), Adam with learning rate 0.001, early stopping (patience 15 epochs).

### Results (held-out test participants)

| Metric | Value (stress points, -4 to +4 scale) |
| --- | --- |
| MAE | **1.17** |
| RMSE | **1.48** |

MAE is the average miss. RMSE punishes large misses more, so it is always the larger of the two. This is a modest result from a small dataset (see [Limitations](#limitations)).

---

## Project structure

```
stress_monitor/
├── extension/                  Chrome extension (also holds face_landmarker.task)
├── frontend/
│   └── backend/                FastAPI app (main.py), requirements.txt, dashboard
└── model/
    ├── train.py
    ├── make_demo_csv.py
    ├── swell1_blocks.csv                     training data
    ├── relative_stress_regression.pt         original checkpoint
    └── relative_stress_regression_reduced.pt trained output
```

---

## Getting started

### Prerequisites

- Python 3 with `venv` and `pip`
- Google Chrome (or a Chromium browser with extension developer mode)
- A webcam
- `curl`

All commands below start from the project root, `stress_monitor/`.

### 1. One-time setup

```bash
cd frontend/backend
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Train the model and build demo data (once)

```bash
cd ../../model
python train.py --input swell1_blocks.csv \
                --original-checkpoint relative_stress_regression.pt \
                --output relative_stress_regression_reduced.pt
python make_demo_csv.py
```

### 3. Download the face model (once)

```bash
cd ../extension
curl -L -o face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
```

### 4. Start the backend (every time)

```bash
cd ../frontend/backend
source venv/bin/activate
uvicorn main:app --port 8000
```

The dashboard is now at **http://localhost:8000**.

### 5. Load the extension

1. Open `chrome://extensions` and turn on **Developer mode**.
2. Click **Load unpacked** and select the `extension/` folder.
3. Click the extension icon, choose **Open camera**, and allow camera access. **Keep that tab open.**
4. Use the computer normally for **10+ minutes**.

After any change to extension files, click the reload icon on the extension card.

### 6. Check that it is working

Open http://localhost:8000/api/live. When the camera is feeding data, `features_supplied` should be **50**.

If it is lower, the camera tab is probably closed or camera permission was not granted.

---

## API reference

| Method | Path | Used by | What it does |
| --- | --- | --- | --- |
| GET | `/api/health` | Dashboard | Reports that the backend is up |
| POST | `/api/predict` | Extension | Runs the 8 models on at least 10 minutes of rows and returns a stress value |
| GET | `/api/live` | Dashboard | Returns the last 240 predictions |
| GET | `/` | Browser | Serves the dashboard page |

`/api/predict` steps: validate at least 10 minutes of rows, fill gaps and standardise, run the 8 models, average the outputs, rescale to stress units.

The model file is loaded once at startup, so each request is fast.

---

## Limitations

- **Small dataset.** Only 25 people and 75 labelled blocks to learn from.
- **Coarse labels.** One stress rating per 20 to 44 minute block, shared by every minute in it.
- **Approximate live face data.** Training used FaceReader features, while the live system uses MediaPipe, which matches them only roughly.
- The ensemble has not been compared against a single model (no ablation was run).
- Predictions are not saved, so history is lost when the backend restarts.

---

## Future work

- Collect more participants and calibrate the face features.
- Tune the window sizes and test the ensemble against a single model.
- Save readings to a database to keep history.
