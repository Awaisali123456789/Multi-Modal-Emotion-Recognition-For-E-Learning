# EmotionSense — Multi-Modal Emotion Recognition for E-Learning

A real-time multi-modal emotion recognition system that captures and analyses student emotions during online learning sessions using **facial expressions**, **eye tracking**, **voice tone**, and **spoken text sentiment**. Results are displayed on a live teacher dashboard.

---

## Features

- **Face Emotion Detection** — DeepFace-powered facial expression analysis (fully offline)
- **Eye Tracking** — MediaPipe FaceMesh gaze detection, blink rate and drowsiness detection
- **Voice Analysis** — Acoustic feature extraction with Librosa and heuristic emotion classifier
- **Speech Transcription** — Real-time browser-based transcription using the Web Speech API in Google Chrome
- **Text Sentiment** — Pollinations AI API classification with local keyword fallback
- **Fusion Engine** — Weighted four-modality fusion with configurable weights
- **Live Dashboard** — Real-time teacher dashboard with Chart.js timeline, live transcript feed and session summary
- **Chrome Extension** — Detects Google Meet, Zoom and Microsoft Teams sessions automatically
- **Meeting Status** — Live meeting indicator on the dashboard with platform name, URL and duration timer

---

## Prerequisites

- **Python 3.10+**
- **Google Chrome** (required for Web Speech API transcription and the meeting detection extension)
- A **webcam** and **microphone** connected to your machine
- Internet connection (needed for Web Speech API, Pollinations API and initial dependency installation)

---

## Installation

### 1. Clone or extract the project

```bash
cd path/to/emotion-recognition
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set up the environment file

Copy the example and add your Pollinations API key:

```bash
cp .env.example .env
# Edit .env and paste your API key
```

### 5. (Optional) Adjust settings

Edit `config.yaml` to customise:
- Webcam device index
- Processing intervals
- Eye tracking thresholds (EAR, gaze sensitivity)
- Audio chunk duration
- Fusion weights
- Dashboard port

### 6. Install the Chrome Extension

1. Open Google Chrome
2. Go to `chrome://extensions/`
3. Enable **Developer mode** (toggle in top-right corner)
4. Click **"Load unpacked"**
5. Select the `chrome_extension/` folder from this project
6. The EmotionSense icon will appear in your browser toolbar

---

## Running the Application

```bash
python main.py
```

On startup the system will:
1. Load configuration from `config.yaml` and `.env`
2. Check webcam and microphone availability
3. Initialise MediaPipe FaceMesh and DeepFace
4. Start all processing threads (face, eye, voice, text, fusion)
5. Start the Flask-SocketIO server

Open the dashboard in **Google Chrome**:

```
http://localhost:5000/dashboard
```

6. Click the **Start Mic** button on the dashboard to activate real-time speech transcription via the Web Speech API

### Using the Chrome Extension

Once the extension is loaded:
1. Start the EmotionSense server (`python main.py`)
2. Open a Google Meet, Zoom, or Teams session in Chrome
3. The extension icon badge will show "ON" when a meeting is detected
4. Click the extension icon to see connection status and meeting details
5. The teacher dashboard will automatically show the meeting status card

---

## Project Structure

```
├── main.py                  # App entry point — Flask + SocketIO server
├── config.py                # Loads config.yaml + .env
├── config.yaml              # User-editable settings
├── .env                     # API key (never commit)
├── .env.example             # Template for .env
├── requirements.txt         # Python dependencies
│
├── modules/
│   ├── face_module.py       # Webcam + DeepFace emotion detection
│   ├── eye_module.py        # MediaPipe gaze + blink tracking
│   ├── voice_module.py      # Mic + Librosa acoustic feature extraction + emotion heuristics
│   ├── text_module.py       # Pollinations API + keyword fallback
│   └── fusion.py            # Weighted 4-modality fusion
│
├── dashboard/
│   ├── index.html           # Teacher dashboard UI
│   ├── style.css            # Custom styling
│   └── app.js               # SocketIO client + Chart.js + Web Speech API + meeting status
│
├── chrome_extension/        # Chrome Extension (Manifest V3)
│   ├── manifest.json        # Extension configuration
│   ├── background.js        # Service worker — tab monitoring + meeting detection
│   ├── popup.html           # Extension popup UI
│   ├── popup.css            # Popup styles
│   ├── popup.js             # Popup logic
│   └── icons/               # Extension icons (16, 48, 128px)
│
├── utils/
│   ├── emotion_mapper.py    # DeepFace → e-learning label mapping
│   ├── vad.py               # Voice activity detection
│   └── logger.py            # Rotating session logger
│
├── logs/                    # Auto-generated runtime log files (safe to delete)
└── REPORTS/                 # FYP report generation files
```

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/` | Redirect to `/dashboard` |
| GET | `/dashboard` | Teacher dashboard UI |
| GET | `/api/status` | Module health status |
| GET | `/api/history` | Last 60 fusion states |
| GET | `/api/cameras` | List available camera devices |
| POST | `/api/cameras/switch` | Switch to a different camera |
| GET | `/api/meeting` | Current meeting status |
| POST | `/api/meeting` | Update meeting status (from Chrome extension) |
| WebSocket | `emotions` event | Real-time fused emotion updates |
| WebSocket | `meeting_status` event | Meeting state changes |
| WebSocket | `browser_transcript` event | Receive transcripts from Web Speech API |

---

## Emotion Labels

The system uses five simplified e-learning emotions:

| Emoji | Label | Description |
|-------|-------|-------------|
| 😊 | Engaged | Active participation, positive affect |
| 😕 | Confused | Uncertainty, difficulty understanding |
| 😴 | Bored | Disengagement, drowsiness |
| 😤 | Frustrated | Negative affect, difficulty |
| 😐 | Neutral | Baseline, no strong emotion |

---

## Configuration Reference

See `config.yaml` for all available settings with comments.

Key settings:
- `fusion_weights` — adjust how much each modality contributes (must sum to 1.0)
- `audio_chunk_duration` — seconds per audio chunk (default: 5)
- `vad_threshold` — minimum RMS energy to classify audio as speech (default: 0.01)
- `ear_threshold` — Eye Aspect Ratio threshold for blink detection (default: 0.25)
- `sleepy_threshold` — seconds of continuous eye closure before classifying as sleepy (default: 2.0)
- `text_batch_interval` — seconds between Pollinations API calls (default: 30)
- `meeting_heartbeat_timeout` — seconds before stale meeting is auto-cleared (default: 60)
- `dashboard_port` — port for the Flask web server (default: 5000)

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| "Cannot open webcam" | Check another app isn't using it; try changing `webcam_device_index` in config.yaml |
| "No microphone available" | Ensure mic is connected and not muted in OS settings |
| "Waiting for speech input" | Click the Start Mic button on the dashboard; ensure Chrome has mic permission |
| Speech not transcribing | Web Speech API requires Google Chrome and an internet connection |
| Dashboard not updating | Check browser console for WebSocket errors; ensure server is running |
| Pollinations API fails | Check API key in `.env`; the system will auto-fallback to keyword classifier |
| Chrome extension not detecting meetings | Ensure extension has `tabs` permission; check `chrome://extensions/` for errors |
| Extension shows "Disconnected" | Make sure `python main.py` is running on the correct port |
