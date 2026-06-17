/**
 * app.js — Dashboard WebSocket client + Chart.js + Web Speech API
 *
 * Connects to the Flask-SocketIO backend, receives real-time emotion
 * data, meeting status, uses browser Web Speech API for accurate
 * speech-to-text, and updates all dashboard elements.
 */

// ── Emoji Map ──────────────────────────────────────────────────────
const EMOJI = {
    engaged: "😊",
    confused: "😕",
    bored: "😴",
    frustrated: "😤",
    neutral: "😐",
    sleepy: "💤",
    away: "👋",
};

// ── Emotion Colors ─────────────────────────────────────────────────
const EMOTION_COLORS = {
    engaged:    "rgba(34, 197, 94, 1)",
    neutral:    "rgba(100, 116, 139, 1)",
    confused:   "rgba(245, 158, 11, 1)",
    bored:      "rgba(6, 182, 212, 1)",
    frustrated: "rgba(239, 68, 68, 1)",
};

const EMOTION_BG = {
    engaged:    "rgba(34, 197, 94, 0.15)",
    neutral:    "rgba(100, 116, 139, 0.15)",
    confused:   "rgba(245, 158, 11, 0.15)",
    bored:      "rgba(6, 182, 212, 0.15)",
    frustrated: "rgba(239, 68, 68, 0.15)",
};

// Numeric mapping for chart Y-axis
const EMOTION_Y = { engaged: 5, confused: 4, bored: 3, frustrated: 2, neutral: 1 };

// ── Meeting Platform Config ────────────────────────────────────────
const PLATFORM_CONFIG = {
    "Google Meet": { color: "#22c55e", bgColor: "rgba(34, 197, 94, 0.12)", icon: "bi-google" },
    "Zoom":        { color: "#2d8cff", bgColor: "rgba(45, 140, 255, 0.12)", icon: "bi-camera-video-fill" },
    "Microsoft Teams": { color: "#7b83eb", bgColor: "rgba(123, 131, 235, 0.12)", icon: "bi-microsoft-teams" },
};

// ── State ──────────────────────────────────────────────────────────
let sessionStart = Date.now();
let emotionHistory = [];
let transcriptSegments = [];
let meetingStartTime = null;
let meetingTimerInterval = null;

// ── Socket.IO Connection ───────────────────────────────────────────
const socket = io({ transports: ["websocket", "polling"] });

socket.on("connect", () => {
    document.getElementById("connectionStatus").className = "badge bg-success-subtle text-success-emphasis";
    document.getElementById("connectionStatus").innerHTML = '<i class="bi bi-wifi me-1"></i>Connected';
    console.log("[EmotionSense] Connected to server");
});

socket.on("disconnect", () => {
    document.getElementById("connectionStatus").className = "badge bg-danger-subtle text-danger-emphasis";
    document.getElementById("connectionStatus").innerHTML = '<i class="bi bi-wifi-off me-1"></i>Disconnected';
    console.log("[EmotionSense] Disconnected");
});

socket.on("history", (data) => {
    if (Array.isArray(data)) {
        data.forEach(handleEmotionUpdate);
    }
});

socket.on("emotions", (data) => {
    handleEmotionUpdate(data);
});

// ── Meeting Status Handler ─────────────────────────────────────────
socket.on("meeting_status", (data) => {
    handleMeetingUpdate(data);
});

// ── Live transcript from server (broadcast from another client) ────
socket.on("live_transcript", (data) => {
    if (data && data.text) {
        addTranscriptSegment(data.text, data.timestamp || Date.now() / 1000, "neutral");
    }
});

function handleMeetingUpdate(data) {
    if (!data) return;

    const meetingBadge = document.getElementById("meetingBadge");
    const meetingBadgeText = document.getElementById("meetingBadgeText");
    const meetingRow = document.getElementById("meetingRow");
    const platformName = document.getElementById("meetingPlatformName");
    const meetingUrl = document.getElementById("meetingUrl");
    const meetingDuration = document.getElementById("meetingDuration");
    const platformIcon = document.getElementById("meetingPlatformIcon");

    if (data.status === "in_meeting" && data.platform) {
        const cfg = PLATFORM_CONFIG[data.platform] || PLATFORM_CONFIG["Google Meet"];

        meetingBadge.style.display = "";
        meetingBadge.style.background = cfg.bgColor;
        meetingBadge.style.color = cfg.color;
        meetingBadge.style.border = `1px solid ${cfg.color}33`;
        meetingBadgeText.textContent = data.platform;

        meetingRow.style.display = "";
        platformName.textContent = data.platform;
        platformIcon.style.color = cfg.color;

        if (data.url) {
            try {
                const urlObj = new URL(data.url);
                meetingUrl.textContent = urlObj.hostname + urlObj.pathname.substring(0, 30);
            } catch {
                meetingUrl.textContent = data.url.substring(0, 50);
            }
        }

        meetingStartTime = data.start_time || Date.now();
        if (meetingTimerInterval) clearInterval(meetingTimerInterval);
        meetingTimerInterval = setInterval(() => {
            const elapsed = Math.floor((Date.now() - meetingStartTime) / 1000);
            const h = String(Math.floor(elapsed / 3600)).padStart(2, "0");
            const m = String(Math.floor((elapsed % 3600) / 60)).padStart(2, "0");
            const s = String(elapsed % 60).padStart(2, "0");
            meetingDuration.textContent = h + ":" + m + ":" + s;
        }, 1000);

        const card = meetingRow.querySelector(".meeting-card");
        if (card) card.style.borderLeft = `3px solid ${cfg.color}`;
    } else {
        meetingBadge.style.display = "none";
        meetingRow.style.display = "none";
        meetingStartTime = null;
        if (meetingTimerInterval) {
            clearInterval(meetingTimerInterval);
            meetingTimerInterval = null;
        }
    }
}

// ── Chart.js Setup ─────────────────────────────────────────────────
const ctx = document.getElementById("timelineChart").getContext("2d");

const timelineChart = new Chart(ctx, {
    type: "line",
    data: {
        labels: [],
        datasets: [{
            label: "Emotion",
            data: [],
            borderColor: "rgba(99, 102, 241, 1)",
            backgroundColor: "rgba(99, 102, 241, 0.1)",
            borderWidth: 2,
            pointRadius: 3,
            pointBackgroundColor: [],
            fill: true,
            tension: 0.35,
        }],
    },
    options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: "nearest", intersect: false },
        plugins: {
            legend: { display: false },
            tooltip: {
                callbacks: {
                    label: (ctx) => {
                        const yVal = ctx.parsed.y;
                        const emo = Object.keys(EMOTION_Y).find(k => EMOTION_Y[k] === yVal) || "neutral";
                        return emo.charAt(0).toUpperCase() + emo.slice(1);
                    },
                },
            },
        },
        scales: {
            x: {
                grid: { color: "rgba(255,255,255,0.04)" },
                ticks: { color: "rgba(255,255,255,0.4)", maxTicksLimit: 12, font: { size: 11 } },
            },
            y: {
                min: 0,
                max: 6,
                grid: { color: "rgba(255,255,255,0.04)" },
                ticks: {
                    color: "rgba(255,255,255,0.4)",
                    font: { size: 11 },
                    stepSize: 1,
                    callback: (val) => {
                        const labels = { 1: "Neutral", 2: "Frustrated", 3: "Bored", 4: "Confused", 5: "Engaged" };
                        return labels[val] || "";
                    },
                },
            },
        },
    },
});

const MAX_CHART_POINTS = 60;

// ── Handle Incoming Emotion Data ───────────────────────────────────
function handleEmotionUpdate(data) {
    if (!data) return;

    const emotion = data.unified_emotion || "neutral";
    const confidence = data.confidence || 0;
    const ts = data.timestamp || Date.now() / 1000;

    emotionHistory.push(emotion);

    // Update Unified Emotion Card
    document.getElementById("unifiedEmoji").textContent = EMOJI[emotion] || "😐";
    document.getElementById("unifiedEmotion").textContent = emotion;

    const confPct = Math.round(confidence * 100);
    document.getElementById("unifiedConfidence").textContent = confPct + "%";
    const confBar = document.getElementById("unifiedConfidenceBar");
    confBar.style.width = confPct + "%";
    confBar.className = "progress-bar emotion-" + emotion;

    // Update Modality Cards
    if (data.face) {
        document.getElementById("faceEmotion").textContent = data.face.emotion || "—";
        const fc = Math.round((data.face.confidence || 0) * 100);
        document.getElementById("faceConf").textContent = fc + "%";
        document.getElementById("faceConfBar").style.width = fc + "%";
    }

    if (data.eye) {
        document.getElementById("eyeAttention").textContent = data.eye.attention || "—";
        const ec = Math.round((data.eye.confidence || 0) * 100);
        document.getElementById("eyeConf").textContent = ec + "%";
        document.getElementById("eyeConfBar").style.width = ec + "%";

        document.getElementById("gazeDirection").textContent = data.eye.gaze || "—";
        document.getElementById("eyeState").textContent = (data.eye.eye_state || "—").replace("_", " ");
        document.getElementById("blinkRate").textContent = data.eye.blink_rate || 0;
        document.getElementById("attentionLabel").textContent = data.eye.attention || "—";

        updateGazeVisual(data.eye.gaze);
    }

    if (data.voice) {
        document.getElementById("voiceEmotion").textContent = data.voice.emotion || "—";
        const vc = Math.round((data.voice.confidence || 0) * 100);
        document.getElementById("voiceConf").textContent = vc + "%";
        document.getElementById("voiceConfBar").style.width = vc + "%";
    }

    if (data.text) {
        document.getElementById("textEmotion").textContent = data.text.emotion || "—";
        const tc = Math.round((data.text.confidence || 0) * 100);
        document.getElementById("textConf").textContent = tc + "%";
        document.getElementById("textConfBar").style.width = tc + "%";
    }

    // Update Timeline Chart
    const timeLabel = new Date(ts * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
    const yVal = EMOTION_Y[emotion] || 1;
    const color = EMOTION_COLORS[emotion] || EMOTION_COLORS.neutral;

    timelineChart.data.labels.push(timeLabel);
    timelineChart.data.datasets[0].data.push(yVal);
    timelineChart.data.datasets[0].pointBackgroundColor.push(color);

    if (timelineChart.data.labels.length > MAX_CHART_POINTS) {
        timelineChart.data.labels.shift();
        timelineChart.data.datasets[0].data.shift();
        timelineChart.data.datasets[0].pointBackgroundColor.shift();
    }

    timelineChart.update("none");

    // Update Session Distribution
    updateDistribution();
}

// ══════════════════════════════════════════════════════════════════
// ── Web Speech API — Browser-based Speech Recognition ─────────────
// ══════════════════════════════════════════════════════════════════

const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
let recognition = null;
let micActive = false;

function initSpeechRecognition() {
    if (!SpeechRecognition) {
        console.warn("[EmotionSense] Web Speech API not supported in this browser");
        const btn = document.getElementById("micToggle");
        if (btn) {
            btn.disabled = true;
            btn.title = "Speech recognition not supported in this browser. Use Chrome.";
            document.getElementById("micLabel").textContent = "Not Supported";
        }
        return;
    }

    recognition = new SpeechRecognition();
    recognition.continuous = true;
    recognition.interimResults = true;
    recognition.lang = "en-US";
    recognition.maxAlternatives = 1;

    recognition.onstart = () => {
        micActive = true;
        updateMicUI(true);
        console.log("[EmotionSense] Speech recognition started");
    };

    recognition.onend = () => {
        // Auto-restart if mic is supposed to be active (browser stops after silence)
        if (micActive) {
            console.log("[EmotionSense] Speech recognition auto-restarting...");
            try {
                recognition.start();
            } catch (e) {
                console.warn("[EmotionSense] Could not restart:", e);
                micActive = false;
                updateMicUI(false);
            }
        } else {
            updateMicUI(false);
        }
    };

    recognition.onerror = (event) => {
        console.warn("[EmotionSense] Speech recognition error:", event.error);
        if (event.error === "not-allowed" || event.error === "service-not-allowed") {
            micActive = false;
            updateMicUI(false);
            alert("Microphone access denied. Please allow microphone access in your browser settings.");
        }
        // For other errors (network, aborted), the onend handler will auto-restart
    };

    recognition.onresult = (event) => {
        let interimTranscript = "";
        let finalTranscript = "";

        for (let i = event.resultIndex; i < event.results.length; i++) {
            const transcript = event.results[i][0].transcript;
            if (event.results[i].isFinal) {
                finalTranscript += transcript;
            } else {
                interimTranscript += transcript;
            }
        }

        // Show interim (what the browser is currently hearing)
        const interimEl = document.getElementById("interimSpeech");
        const interimTextEl = document.getElementById("interimText");
        if (interimTranscript) {
            interimEl.style.display = "flex";
            interimTextEl.textContent = interimTranscript;
        } else {
            interimEl.style.display = "none";
        }

        // Process final transcript
        if (finalTranscript.trim()) {
            interimEl.style.display = "none";

            const text = finalTranscript.trim();
            const ts = Date.now() / 1000;

            // Add to transcript feed immediately
            addTranscriptSegment(text, ts, "neutral");

            // Send to backend for emotion classification
            socket.emit("browser_transcript", { text: text, timestamp: ts });

            console.log("[EmotionSense] Transcript:", text);
        }
    };
}

function toggleMic() {
    if (!recognition) return;

    if (micActive) {
        micActive = false;
        recognition.stop();
        updateMicUI(false);
    } else {
        micActive = true;
        try {
            recognition.start();
        } catch (e) {
            console.warn("[EmotionSense] Could not start recognition:", e);
            micActive = false;
        }
    }
}

function updateMicUI(active) {
    const btn = document.getElementById("micToggle");
    const icon = document.getElementById("micIcon");
    const label = document.getElementById("micLabel");
    const status = document.getElementById("speechStatus");
    const interimEl = document.getElementById("interimSpeech");

    if (active) {
        btn.className = "btn btn-sm btn-danger d-flex align-items-center gap-1";
        icon.className = "bi bi-mic-mute";
        label.textContent = "Stop Mic";
        status.className = "badge bg-success-subtle text-success-emphasis small";
        status.innerHTML = '<span class="rec-dot"></span> Listening';
    } else {
        btn.className = "btn btn-sm btn-outline-success d-flex align-items-center gap-1";
        icon.className = "bi bi-mic";
        label.textContent = "Start Mic";
        status.className = "badge bg-body-secondary text-body-secondary small";
        status.textContent = "Mic Off";
        interimEl.style.display = "none";
    }
}

// Initialize speech recognition
initSpeechRecognition();

// Bind mic toggle button
document.getElementById("micToggle")?.addEventListener("click", toggleMic);

// ── Transcript Feed ────────────────────────────────────────────────
const MAX_TRANSCRIPT_SEGMENTS = 30;

function addTranscriptSegment(text, timestamp, emotion) {
    const feed = document.getElementById("transcriptFeed");
    const countEl = document.getElementById("transcriptCount");

    // Remove placeholder if present
    const placeholder = feed.querySelector(".transcript-placeholder");
    if (placeholder) placeholder.remove();

    // Create segment element
    const segment = document.createElement("div");
    segment.className = "transcript-segment";

    const time = new Date(timestamp * 1000).toLocaleTimeString([], {
        hour: "2-digit",
        minute: "2-digit",
        second: "2-digit",
    });

    segment.innerHTML = `
        <div class="transcript-meta">
            <span class="transcript-time">${time}</span>
        </div>
        <div class="transcript-text">"${text}"</div>
    `;

    // Add with animation
    segment.style.opacity = "0";
    segment.style.transform = "translateY(8px)";
    feed.appendChild(segment);

    requestAnimationFrame(() => {
        segment.style.transition = "opacity 0.3s ease, transform 0.3s ease";
        segment.style.opacity = "1";
        segment.style.transform = "translateY(0)";
    });

    transcriptSegments.push({ text, timestamp });

    // Limit displayed segments
    const segments = feed.querySelectorAll(".transcript-segment");
    if (segments.length > MAX_TRANSCRIPT_SEGMENTS) {
        segments[0].remove();
    }

    countEl.textContent = transcriptSegments.length + " segment" + (transcriptSegments.length !== 1 ? "s" : "");

    // Auto-scroll to bottom
    feed.scrollTop = feed.scrollHeight;
}

// ── Gaze Visual ────────────────────────────────────────────────────
function updateGazeVisual(gaze) {
    const dirs = ["up", "left", "center", "right", "down"];
    const idMap = { up: "gazeUp", left: "gazeLeft", center: "gazeCenter", right: "gazeRight", down: "gazeDown" };

    dirs.forEach((d) => {
        const el = document.getElementById(idMap[d]);
        if (el) {
            el.classList.toggle("active", d === gaze);
        }
    });
}

// ── Session Distribution Calculation ───────────────────────────────
function updateDistribution() {
    const total = emotionHistory.length;
    if (total === 0) return;

    const counts = { engaged: 0, neutral: 0, confused: 0, bored: 0, frustrated: 0 };
    emotionHistory.forEach((e) => {
        if (counts.hasOwnProperty(e)) counts[e]++;
    });

    for (const emo of Object.keys(counts)) {
        const pct = Math.round((counts[emo] / total) * 100);
        const capEmo = emo.charAt(0).toUpperCase() + emo.slice(1);
        const barEl = document.getElementById("dist" + capEmo + "Bar");
        const pctEl = document.getElementById("dist" + capEmo + "Pct");
        if (barEl) barEl.style.width = pct + "%";
        if (pctEl) pctEl.textContent = pct + "%";
    }
}

// ── Session Timer ──────────────────────────────────────────────────
setInterval(() => {
    const elapsed = Math.floor((Date.now() - sessionStart) / 1000);
    const h = String(Math.floor(elapsed / 3600)).padStart(2, "0");
    const m = String(Math.floor((elapsed % 3600) / 60)).padStart(2, "0");
    const s = String(elapsed % 60).padStart(2, "0");
    document.getElementById("sessionTimer").innerHTML = '<i class="bi bi-clock me-1"></i>' + h + ":" + m + ":" + s;
}, 1000);

// ── Camera Selector ────────────────────────────────────────────────
(function initCameraSelector() {
    const select = document.getElementById("cameraSelect");
    if (!select) return;

    fetch("/api/cameras")
        .then((res) => res.json())
        .then((cameras) => {
            select.innerHTML = "";
            if (cameras.length === 0) {
                select.innerHTML = '<option value="-1">No cameras found</option>';
                return;
            }
            cameras.forEach((cam) => {
                const opt = document.createElement("option");
                opt.value = cam.index;
                opt.textContent = cam.name;
                select.appendChild(opt);
            });
        })
        .catch(() => {
            select.innerHTML = '<option value="0">Camera 0</option>';
        });

    select.addEventListener("change", () => {
        const index = parseInt(select.value, 10);
        if (index < 0) return;

        fetch("/api/cameras/switch", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ index: index }),
        })
            .then(() => {
                const img = document.getElementById("webcamFeed");
                const placeholder = document.getElementById("webcamPlaceholder");
                img.style.display = "none";
                placeholder.style.display = "flex";
                placeholder.innerHTML = '<div><div class="spinner-border spinner-border-sm text-body-secondary mb-2" role="status"></div><br><span class="small">Switching camera...</span></div>';

                setTimeout(() => {
                    img.src = "/video_feed?t=" + Date.now();
                    img.style.display = "";
                    placeholder.style.display = "none";
                    placeholder.innerHTML = '<i class="bi bi-camera-video-off fs-1 d-block mb-2"></i><span class="small">Camera not available</span>';
                }, 2000);
            })
            .catch((err) => console.error("Camera switch failed:", err));
    });
})();

// ── Fetch initial meeting status ───────────────────────────────────
fetch("/api/meeting")
    .then((res) => res.json())
    .then((data) => handleMeetingUpdate(data))
    .catch(() => {});
