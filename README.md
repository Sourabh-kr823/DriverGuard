# 🚗 DriverGuard

> Real-time driver drowsiness and pothole detection on a Raspberry Pi 5, fused into one speed-aware risk level, running entirely on the Pi's CPU with no AI accelerator.

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![YOLO11](https://img.shields.io/badge/YOLO11-nano-purple)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Face%20Landmarker-green?logo=google)
![NCNN](https://img.shields.io/badge/Inference-NCNN%20%28CPU%29-lightgrey)
![Flask](https://img.shields.io/badge/Flask-Socket.IO-black?logo=flask)
![Platform](https://img.shields.io/badge/Platform-Raspberry%20Pi%205-c51a4a?logo=raspberrypi)
[![tests](https://github.com/Sourabh-kr823/DriverGuard/actions/workflows/tests.yml/badge.svg)](https://github.com/Sourabh-kr823/DriverGuard/actions/workflows/tests.yml)

---

## 📌 Overview

- **Driver monitoring:** a NoIR camera tracks eye closure (EAR), yawning (MAR) and head pose with MediaPipe, after a short per-driver calibration.
- **Road hazards:** a USB camera runs a pothole-only YOLO11-nano model, exported to NCNN, with temporal confirmation and size-based severity.
- **Risk fusion:** driver state, potholes and GPS speed become one level (LOW / MODERATE / HIGH) that drives a buzzer and voice alerts, is logged to SQLite and is streamed to a live web dashboard.

---

## 📊 Results

| Measure | Result |
|---------|--------|
| Pothole detection, held-out Indian test set (402 images, 756 potholes) | Precision 65.3% · Recall 55.0% · **mAP@0.5 59.5%** · mAP@0.5:0.95 27.9% |
| Pothole detection, validation set (886 images) | Precision 66.9% · Recall 52.0% · mAP@0.5 57.1% |
| Road model on Pi 5 CPU (NCNN, 416 px) | ≈ 51 ms per frame |
| Driver monitoring on Pi 5 CPU | ≈ 9.8 ms per frame |
| Complete system | Keeps pace with both 20 FPS cameras |

Drowsiness detection has been checked with scripted test scenarios; its precision and recall are not yet measured, as that needs labelled driving video.

**Reproduce:** `python scripts/evaluate.py --split test` saves a JSON record in [`results/`](results/) with the metrics, the model's fingerprint, the code version and the device.

### How it is evaluated

- **Separate test set:** 402 Indian road images kept out of training and used only for the final numbers.
- **Metrics that match the job:** precision (false alarms), recall (missed hazards), and mAP@0.5:0.95 for box fit, since severity is graded from box size.
- **Decisions backed by measurement:** a 512 px model scored 58.9% vs 59.5% at 416 px, so the cheaper 416 px model was kept.
- **Speed measured on the Pi**, not on a training GPU.
- **Context:** Indian roads are hard; the best team in the CRDDC'2022 road-damage challenge scored F1 0.583 on Indian images.

---

## ✅ Features

- **Per-driver calibration:** eye and mouth thresholds set from each driver's own baseline, ignoring blinks and speech
- **Low light:** CLAHE contrast boost; a dark frame with no face reports LOW VISIBILITY instead of a false ALERT
- **Pothole confirmation:** must appear in 2 of the last 4 processed frames; graded minor / moderate / severe by box area
- **Risk fusion:** 0.45 × eyes + 0.25 × yawning + 0.30 × head pose, scaled up to ×1.35 at 80 km/h; a severe pothole raises LOW to MODERATE
- **GPS:** potholes are geo-tagged, with a warning when a logged hazard lies within 80 m ahead
- **Alerts:** GPIO buzzer and two-voice spoken alerts (espeak-ng)
- **Dashboard:** live risk gauge, driver measurements, hazard map, alert history, CSV and PDF export
- **Reliability:** a watchdog restarts stalled threads; the system starts at boot via systemd

---

## 🏗️ Architecture

Two camera pipelines run in parallel threads and share only their latest result; a 10 Hz fusion loop combines them with GPS speed. See **[ARCHITECTURE.md](ARCHITECTURE.md)** for the data-flow diagram, the design decisions and their trade-offs, and known limitations.

**Hardware:** Raspberry Pi 5 (8 GB) · Pi Camera Module 3 NoIR (driver) · USB webcam (road) · u-blox NEO-7M GPS · KY-012 buzzer · speaker

---

## ⚙️ Setup (Raspberry Pi 5)

```bash
sudo apt install python3-picamera2 espeak-ng

git clone https://github.com/Sourabh-kr823/DriverGuard.git
cd DriverGuard
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -r requirements.txt

# MediaPipe face model
wget -O models/face_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task

# NCNN export of the pothole model
python scripts/export_ncnn.py

# Optional: weather widget
cp .env.template .env      # then add your OPENWEATHER_API_KEY

python scripts/check_system.py   # pre-flight check
```

On a laptop, set the camera `source` values in `config.yaml` to OpenCV indices (e.g. `0`, `1`) or a video file.

---

## 🚀 Usage

```bash
python main.py                     # normal run
python main.py --simulate --preview   # bench test: simulated GPS + preview windows
python main.py --record            # also save road footage
python scripts/test_images.py --source path/to/image_or_video
```

Dashboard: `http://<pi-address>:5000`

**Tests and lint** (same as CI):

```bash
pip install -r requirements-test.txt
ruff check .
pytest
```

---

## 📁 Project Structure

```
DriverGuard/
├── main.py              # Entry point: starts all pipelines and the dashboard
├── config.yaml          # Cameras, thresholds, risk weights, GPS, alerts
├── ARCHITECTURE.md      # Data flow and design decisions
├── backend/
│   ├── dms/             # Driver monitoring: calibration, EAR/MAR, head pose
│   ├── road/            # Pothole detection, hazard-ahead warnings
│   ├── gps/             # NEO-7M reader + simulation mode
│   ├── alert/           # Risk Fusion Engine, buzzer, voice
│   └── database/        # SQLite event logger
├── dashboard/           # Flask + Socket.IO dashboard and API
├── utils/               # Camera, risk score, watchdog
├── scripts/             # Export, evaluation, dataset tools
├── tests/               # pytest suite
├── results/             # Saved evaluation records
└── models/              # Trained pothole model (YOLO11-nano)
```

---

## 📄 License

Developed as an academic project at SJB Institute of Technology, Bengaluru.
© 2026 DriverGuard Team. All rights reserved.