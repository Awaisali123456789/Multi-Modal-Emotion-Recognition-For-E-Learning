"""
main.py — Application entry point.

Initialises Flask + Flask-SocketIO, starts all processing threads,
serves the teacher dashboard, and handles graceful shutdown.
"""

import os
import sys
import signal
import threading
import queue

import cv2
from flask import Flask, redirect, jsonify, send_from_directory, Response, request
from flask_socketio import SocketIO

from config import settings
from utils.logger import get_logger

from modules.face_module import face_worker, shared_frame, list_cameras, switch_camera
from modules.eye_module import eye_worker
from modules.voice_module import voice_worker
from modules.text_module import text_worker
from modules.fusion import fusion_worker

# ── Logger ──────────────────────────────────────────────────────────
logger = get_logger("main")

# ── Flask App ───────────────────────────────────────────────────────
app = Flask(
    __name__,
    static_folder=os.path.join(os.path.dirname(__file__), "dashboard"),
    static_url_path="/static",
)
app.config["SECRET_KEY"] = "emotion-sense-secret"

socketio = SocketIO(app, async_mode="threading", cors_allowed_origins="*")

# ── Shared Queues ───────────────────────────────────────────────────
face_queue = queue.Queue(maxsize=20)
eye_queue = queue.Queue(maxsize=20)
voice_queue = queue.Queue(maxsize=20)
text_result_queue = queue.Queue(maxsize=20)
transcript_queue = queue.Queue(maxsize=50)  # voice → text module

# ── Shared State ────────────────────────────────────────────────────
fusion_history = []           # rolling list of fusion outputs
stop_event = threading.Event()

# Meeting state — updated by Chrome extension
meeting_state = {
    "status": "no_meeting",     # "in_meeting" or "no_meeting"
    "platform": None,           # "Google Meet", "Zoom", "Microsoft Teams"
    "url": None,
    "start_time": None,
    "last_heartbeat": None,
}

# ── Thread Registry ─────────────────────────────────────────────────
threads = []

MODULE_STATUS = {
    "face": "stopped",
    "eye": "stopped",
    "voice": "stopped",
    "text": "stopped",
    "fusion": "stopped",
}


def _start_thread(name, target, args=()):
    """Helper to start a daemon thread and register it."""
    t = threading.Thread(target=target, args=args, name=name, daemon=True)
    t.start()
    threads.append(t)
    MODULE_STATUS[name] = "running"
    logger.info("Started thread: %s", name)


# ── Routes ──────────────────────────────────────────────────────────

@app.route("/")
def index():
    """Redirect root to dashboard."""
    return redirect("/dashboard")


@app.route("/dashboard")
def dashboard():
    """Serve the teacher dashboard HTML."""
    return send_from_directory(app.static_folder, "index.html")


@app.route("/api/status")
def api_status():
    """Return JSON with module status for each modality."""
    return jsonify({
        "status": "running",
        "modules": MODULE_STATUS,
    })


@app.route("/api/history")
def api_history():
    """Return the last 60 fusion emotion states."""
    return jsonify(fusion_history[-60:])


@app.route("/api/cameras")
def api_cameras():
    """List all available camera devices."""
    cameras = list_cameras()
    return jsonify(cameras)


@app.route("/api/cameras/switch", methods=["POST"])
def api_switch_camera():
    """Switch to a different camera device."""
    data = request.get_json()
    index = data.get("index", 0)
    switch_camera(int(index))
    return jsonify({"status": "ok", "switching_to": index})


@app.route("/api/meeting", methods=["POST"])
def api_meeting_post():
    """Receive meeting status from Chrome extension."""
    import time as _time
    data = request.get_json()
    status = data.get("status", "no_meeting")
    platform = data.get("platform")
    url = data.get("url")

    prev_status = meeting_state["status"]

    if status == "in_meeting":
        meeting_state["status"] = "in_meeting"
        meeting_state["platform"] = platform
        meeting_state["url"] = url
        meeting_state["last_heartbeat"] = _time.time()
        if meeting_state["start_time"] is None:
            meeting_state["start_time"] = data.get("startTime", _time.time() * 1000)
    elif status == "meeting_ended":
        meeting_state["status"] = "no_meeting"
        meeting_state["platform"] = None
        meeting_state["url"] = None
        meeting_state["start_time"] = None
        meeting_state["last_heartbeat"] = None

    # Broadcast to dashboard if status changed
    if prev_status != meeting_state["status"]:
        socketio.emit("meeting_status", meeting_state, namespace="/")
        logger.info("Meeting status changed: %s (%s)", meeting_state["status"], platform)

    return jsonify({"status": "ok", "meeting": meeting_state})


@app.route("/api/meeting", methods=["GET"])
def api_meeting_get():
    """Return current meeting status."""
    import time as _time
    # Check for stale heartbeat (meeting may have ended without notification)
    timeout = settings.get("meeting_heartbeat_timeout", 60)
    if (meeting_state["status"] == "in_meeting"
        and meeting_state["last_heartbeat"]
        and (_time.time() - meeting_state["last_heartbeat"]) > timeout):
        meeting_state["status"] = "no_meeting"
        meeting_state["platform"] = None
        meeting_state["url"] = None
        meeting_state["start_time"] = None
        meeting_state["last_heartbeat"] = None
        socketio.emit("meeting_status", meeting_state, namespace="/")
    return jsonify(meeting_state)


def _generate_video_frames():
    """Generator that yields MJPEG frames from the shared webcam feed."""
    import time
    while True:
        frame, ts = shared_frame.get()
        if frame is not None:
            # Encode frame as JPEG
            ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
            if ret:
                yield (
                    b'--frame\r\n'
                    b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n'
                )
        time.sleep(0.1)  # ~10 FPS to avoid overloading the browser


@app.route("/video_feed")
def video_feed():
    """MJPEG video stream from the webcam."""
    return Response(
        _generate_video_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


# ── SocketIO Events ────────────────────────────────────────────────

@socketio.on("connect")
def on_connect():
    """Send recent history and meeting status to newly connected dashboard clients."""
    logger.info("Dashboard client connected")
    socketio.emit("history", fusion_history[-60:])
    socketio.emit("meeting_status", meeting_state)


@socketio.on("browser_transcript")
def on_browser_transcript(data):
    """
    Receive speech transcript from the browser's Web Speech API.
    Forward to the text module for emotion classification.
    """
    import time as _time
    text = data.get("text", "").strip()
    if text:
        transcript_queue.put({
            "text": text,
            "timestamp": _time.time(),
        })
        # Broadcast to all dashboard clients immediately
        socketio.emit("live_transcript", {
            "text": text,
            "timestamp": _time.time(),
        })
        logger.info("Browser transcript: '%s'", text[:100])


# ── Startup Logic ──────────────────────────────────────────────────

def start_all_modules():
    """Initialise and start all processing threads."""
    logger.info("=" * 60)
    logger.info("  EmotionSense -- Multi-Modal Emotion Recognition")
    logger.info("=" * 60)

    # Probe available cameras before any module grabs a handle
    cameras = list_cameras()
    logger.info("Available cameras: %s", cameras if cameras else "none detected")

    # 1. Start face module (also captures frames for eye module)
    _start_thread("face", face_worker, (face_queue, stop_event))

    # 2. Start eye module (reads shared frames from face module)
    _start_thread("eye", eye_worker, (eye_queue, stop_event))

    # 3. Start voice module (mic capture + Whisper transcription)
    _start_thread("voice", voice_worker, (voice_queue, transcript_queue, stop_event))

    # 4. Start text module (Pollinations API classification)
    _start_thread("text", text_worker, (transcript_queue, text_result_queue, stop_event))

    # 5. Start fusion engine (combines all modalities)
    _start_thread(
        "fusion",
        fusion_worker,
        (face_queue, eye_queue, voice_queue, text_result_queue,
         stop_event, socketio, fusion_history),
    )


def shutdown():
    """Gracefully stop all threads and release resources."""
    logger.info("Shutting down all modules…")
    stop_event.set()

    for t in threads:
        t.join(timeout=5)
        if t.is_alive():
            logger.warning("Thread %s did not stop in time", t.name)

    logger.info("All modules stopped. Goodbye!")


def signal_handler(sig, frame):
    """Handle Ctrl+C / SIGTERM."""
    shutdown()
    sys.exit(0)


signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)


# ── Main ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    port = settings.get("dashboard_port", 8000)

    # Create log directory
    log_dir = settings.get("session_log_directory", "logs")
    os.makedirs(log_dir, exist_ok=True)

    # Start processing modules
    start_all_modules()

    # Print dashboard URL
    print()
    print("  +------------------------------------------------+")
    print(f"  |  Dashboard: http://localhost:{port}/dashboard   |")
    print("  +------------------------------------------------+")
    print()

    # Start Flask-SocketIO server
    socketio.run(app, host="0.0.0.0", port=port, debug=False, use_reloader=False, allow_unsafe_werkzeug=True)
