/**
 * popup.js — EmotionSense Chrome Extension Popup Logic
 *
 * Queries the background service worker for current state
 * and updates the popup UI accordingly.
 */

// ── Platform emoji/icon map ────────────────────────────────────────
const PLATFORM_EMOJI = {
  "Google Meet": "📹",
  "Zoom": "🔵",
  "Microsoft Teams": "🟣",
};

const PLATFORM_CLASS = {
  "Google Meet": "status-meet",
  "Zoom": "status-zoom",
  "Microsoft Teams": "status-teams",
};

// ── Duration formatter ─────────────────────────────────────────────
function formatDuration(startTime) {
  const elapsed = Math.floor((Date.now() - startTime) / 1000);
  const h = Math.floor(elapsed / 3600);
  const m = Math.floor((elapsed % 3600) / 60);
  const s = elapsed % 60;

  if (h > 0) {
    return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
  }
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

// ── Update UI ──────────────────────────────────────────────────────
function updateUI(state) {
  const { currentMeeting, serverConnected } = state;

  // Server badge
  const badge = document.getElementById("serverBadge");
  const serverText = document.getElementById("serverText");
  if (serverConnected) {
    badge.className = "badge badge-connected";
    serverText.textContent = "Connected";
  } else {
    badge.className = "badge badge-disconnected";
    serverText.textContent = "Disconnected";
  }

  // Meeting status
  const statusSection = document.querySelector(".status-section");
  const meetingIcon = document.getElementById("meetingIcon");
  const statusTitle = document.getElementById("statusTitle");
  const statusDetail = document.getElementById("statusDetail");
  const meetingInfo = document.getElementById("meetingInfo");

  // Remove old platform class
  statusSection.classList.remove("status-meet", "status-zoom", "status-teams");

  if (currentMeeting) {
    const emoji = PLATFORM_EMOJI[currentMeeting.platform] || "📡";
    const platformClass = PLATFORM_CLASS[currentMeeting.platform] || "";

    meetingIcon.innerHTML = `<div style="font-size: 2.2rem;">${emoji}</div>`;
    meetingIcon.classList.add("active");
    statusTitle.textContent = `In ${currentMeeting.platform}`;
    statusDetail.textContent = "Meeting detected — EmotionSense is monitoring";
    statusSection.classList.add(platformClass);

    // Show meeting info
    meetingInfo.style.display = "block";
    document.getElementById("platformName").textContent = currentMeeting.platform;
    document.getElementById("meetingDuration").textContent = formatDuration(currentMeeting.startTime);
  } else {
    meetingIcon.innerHTML = `
      <svg width="40" height="40" viewBox="0 0 40 40" fill="none">
        <circle cx="20" cy="20" r="18" stroke="currentColor" stroke-width="2" stroke-dasharray="4 4" opacity="0.3"/>
        <text x="20" y="25" text-anchor="middle" font-size="18">📡</text>
      </svg>`;
    meetingIcon.classList.remove("active");
    statusTitle.textContent = "No Meeting Detected";
    statusDetail.textContent = "Open Google Meet, Zoom, or Teams to start monitoring";
    meetingInfo.style.display = "none";
  }
}

// ── Poll state from background worker ──────────────────────────────
function fetchState() {
  chrome.runtime.sendMessage({ type: "getState" }, (response) => {
    if (chrome.runtime.lastError) {
      updateUI({ currentMeeting: null, serverConnected: false });
      return;
    }
    updateUI(response || { currentMeeting: null, serverConnected: false });
  });
}

// Initial fetch
fetchState();

// Refresh every 2 seconds while popup is open
setInterval(fetchState, 2000);
