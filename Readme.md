# **Green Light Software — Reflex AI Traffic Management System**

### Smart India Hackathon 2025 — Team Void Pointers (DBS Global University)

---

## **Problem Statement (Aligned with SIH Theme)**

Urban intersections in India rely heavily on static, timer-based traffic signals that do not adapt to real-time traffic conditions. This results in long queues, unpredictable congestion, delayed emergency response, and economic losses.
The SIH theme calls for intelligent, real-time, automated decision-making systems. Green Light Software directly addresses this by enabling adaptive traffic signal control driven by AI.

---

## **Real-World Urgency and Impact**

Indian cities face:

* High congestion during peak hours
* Increased fuel consumption and emissions
* Poor emergency vehicle mobility
* Reduced productivity due to long commute times

These challenges require immediate adoption of a scalable, automated solution capable of reducing congestion without replacing existing infrastructure.

---

## **Solution Overview**

Green Light Software provides a real-time adaptive traffic management system that integrates:

* Live vehicle detection
* Congestion prediction
* Automated green-time optimization
* Real-time dashboard and digital twin visualization

It is an innovative yet practical solution that can be deployed using existing CCTV infrastructure, making it both feasible and scalable across urban India.

---

## **Use of Technology to Improve Efficiency**

The system leverages:

* AI-based vision models for lane-wise vehicle counting
* Predictive modeling to estimate upcoming congestion
* Optimization algorithms to allocate green times dynamically
* A fast backend built with FastAPI
* A responsive dashboard built with React + Vite

This technology stack significantly improves decision-making speed and traffic throughput.

---

## **How It Works**

```
camera, video or simulated junction
        |
        v
vehicle detection  ->  tracking  ->  count per road  ->  forecast + signal decision
(YOLOv5, our weights)  (Kalman)      (lane polygons)     (green, yellow, all red)
                                                                |
                                                                v
                                            FastAPI  ->  React dashboard
```

The simulated junction replaces only the camera and the detector. Counting, forecasting and signal decisions are the same code in both cases, so the demo shows the real system at work.

**Signal rules**, in order (`backend/decision_engine.py`):

1. While the lights are changing, wait. Every change goes through 3 s of yellow and 2 s of all red.
2. An ambulance, fire engine or police vehicle gets its green as soon as it is safe.
3. Every green lasts between 10 and 60 seconds.
4. If nobody waits on the other road, stay green. If the green road is empty, switch early.
5. Otherwise the green lasts as long as the queue needs, and is extended while that road is still the busier one.

**Forecast** (`backend/predictor.py`): exponential smoothing over the vehicles that were waiting when each light turned green. On simulated traffic it is off by 2.9 vehicles on average, against 3.0 for simply repeating the last cycle, so treat it as a rough guide.

---

## **Quick Start**

Python 3.10 or newer. No camera, GPU or model download needed.

```
python -m venv venv
venv\Scripts\activate          # Linux and macOS: source venv/bin/activate
pip install -r requirements.txt
python -m backend
```

The backend is now on http://127.0.0.1:8000 with a simulated junction running. Open http://127.0.0.1:8000/ws_viewer to see it, or http://127.0.0.1:8000/docs for the API.

![Simulated junction](docs/simulated_junction.png)

For the full dashboard, get [Green_Light_Team_Void_Pointers](https://github.com/Raavi29/Green_Light_Team_Void_Pointers) and run:

```
cd Green_Light_Team_Void_Pointers/frontend
npm install
npm run dev
```

Then open http://localhost:5173.

### Real cameras, photos and videos

```
pip install -r requirements-vision.txt
```

This adds PyTorch. The detector then uses our trained weights in `results/exp5/weights/best.pt`. Add a camera from the dashboard, or with:

```
curl -F camera_id=gate -F source=rtsp://address/stream http://127.0.0.1:8000/start_stream
```

`source` can also be a video file or a webcam number such as `0`. Edit `backend/lanes.json` so that each polygon covers one incoming road in your camera's picture.

### Settings

| Option | Meaning |
|---|---|
| `--port 8000` | Port to listen on |
| `--host 0.0.0.0` | Let other devices connect (by default only this computer can) |
| `--no-demo` | Don't start the simulated junction |
| `--dashboard PATH` | Also serve a built dashboard (`frontend/dist`) at `/` |
| `GREENLIGHT_LANES` | Another lanes file |
| `GREENLIGHT_WEIGHTS` | Another YOLOv5 weights file |
| `GREENLIGHT_ORIGINS` | Web addresses allowed to use the API, separated by commas |

---

## **API**

| Request | Answer |
|---|---|
| `GET /live_data` | Vehicles per road, lights, green times, forecast, last cycles |
| `GET /history` | Finished signal cycles, newest first |
| `GET /predict` | Traffic expected in the next cycle |
| `GET /get_signal_plan` | Lights, green times and the reason for the last decision |
| `GET /status` | Cameras and whether the detector can run |
| `POST /upload_frame` | Counts the vehicles in one photo (JSON, base64) |
| `POST /analyze` | The same for an uploaded photo or video file |
| `POST /start_stream`, `POST /stop_stream` | Add or remove a camera |
| `WS /ws/video/{camera_id}` | Live pictures |
| `GET /events/recent` | Log of cycles, emergencies and camera changes |

The `GET` requests for one junction take `?camera_id=NAME`.

---

## **Signal Control Results**

Compared in SUMO, a traffic simulator, on a four-way junction with an Indian mix of vehicles. Each run is one hour that moves from a busy east-west road to even traffic, a busy north-south road and a quiet period.

| Control | Average waiting per vehicle | Total delay per vehicle |
|---|---|---|
| Fixed timer, 30 s for each road | 12.8 s | 22.9 s |
| Best fixed timer, 10 s for each road | 7.5 s | 17.2 s |
| SUMO actuated | 6.5 s | 15.2 s |
| **Green Light** | **5.9 s** | **14.4 s** |

Averages of 10 runs per row, about 16,900 vehicles. Green Light cuts waiting by 54% against the 30 s timer and by 21% against the best timer.

With 60% more traffic, the typical (median) run had 13.5 s of waiting with Green Light, 14.7 s with SUMO actuated, 30.8 s with the best fixed timer and 45.9 s with the 30 s timer. Each fixed timer also jammed completely in one run out of 10. The gap between Green Light and SUMO actuated is small there and could be chance.

"Best fixed timer" is the best of 25 timer settings, tuned on other random traffic. "SUMO actuated" is the detector-based controller that comes with SUMO. These are simulation results with perfect vehicle counts. A real camera will miss some vehicles.

Run it yourself:

```
pip install -r requirements-dev.txt
python -m evaluation.signals
```

---

## **Model Results**

YOLOv5 trained for 50 epochs on the Indian Driving Dataset (IDD), three runs. The final run (exp5, YOLOv5-L) is the one kept in `results/exp5/weights/best.pt`.

| Run | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| exp3 | 0.709 | 0.333 | 0.378 | 0.231 |
| exp4 | 0.769 | 0.334 | 0.378 | 0.229 |
| exp5 | **0.783** | **0.354** | **0.398** | **0.245** |

| Training curves (exp5) | Confusion matrix (exp5) |
|---|---|
| ![Results](results/exp5/results.png) | ![Confusion matrix](results/exp5/confusion_matrix.png) |

Recall is the weak point: small and partly hidden vehicles in dense Indian traffic are often missed. That is the next thing to improve.

---

## **Key Technologies, Tools, and Datasets Used**

* Backend: Python, FastAPI, Uvicorn, SQLite
* Computer vision: YOLOv5 (PyTorch), OpenCV, Kalman tracking
* Frontend: React, Vite (separate repository)
* Simulation: SUMO, and a small built-in junction for the demo
* Dataset: Indian Driving Dataset (IDD)

---

## **Impact Analysis**

### Social Impact:

* Improved emergency response times
* Reduced traffic stress and accidents
* Smoother commuting experience

### Technical Impact:

* Establishes a standardized intelligent signal system
* Enables multi-intersection coordination
* Scales across cities with minimal hardware upgrades

### Economic Impact:

* Reduced fuel wastage
* Lower congestion-related economic losses
* Efficient urban mobility increases productivity

---

## **Why Our Team Is the Right Choice for SIH 2025**

Team Void Pointers brings:

* Strong technical expertise in AI, frontend, backend, and system design
* Experience in developing modular, production-ready systems
* A clear understanding of traffic domain challenges
* Fast, efficient execution suitable for hackathon environments
* A realistic and deployable solution aligned with national smart-city goals

---

## **Project Structure**

```
backend/
  server.py               API
  intersection.py         runs one junction, simulated or camera
  decision_engine.py      signal rules and the traffic light itself
  predictor.py            forecast for the next cycle
  detector.py             finds vehicles in a picture
  yolov5_weights.py       opens the trained weights with plain PyTorch
  ai_engine.py            tracking and traffic numbers
  traffic_analyzer.py     which vehicle is on which road
  demo_source.py          simulated junction
  multi_camera_manager.py reads cameras and video files
  event_logger.py         event log
  lanes.json              road polygons
evaluation/signals.py     signal control comparison in SUMO
simulation.sumocfg        SUMO junction (with the four .xml files beside it)
tests/                    python -m pytest
datasetPreprocessing.py   IDD to YOLO format
results/                  training runs and the final weights
```

Earlier experiments that the backend does not use: `traffic_system_monolith.py`, and `human_reflex.py`, `risk_evaluator.py`, `video_analyzer.py` and `video_stream.py` in `backend/`.

---

## **Known Limits**

* The detector was trained on pictures from a moving car (IDD), not from a pole above a junction. Retrain on local footage before relying on its counts.
* IDD has no ambulance class, so emergency priority works in the simulation but not yet with a real camera.
* The system suggests signal times. It is not connected to real traffic lights.

---

## **Team — Void Pointers (DBS Global University)**

* Rishi Anand Sharma
* Parneet Kaur
* Aryan Yadav
* Aarush Pandey
* Suryansh Singh
* Varun Nigam

---
