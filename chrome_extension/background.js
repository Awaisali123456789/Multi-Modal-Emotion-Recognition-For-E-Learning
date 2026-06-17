/**
 * background.js — EmotionSense Meeting Detector (Service Worker)
 *
 * Monitors browser tabs for meeting URLs (Google Meet, Zoom, Teams).
 * Sends meeting state to the local EmotionSense server via HTTP POST.
 * Sends a heartbeat every 30 seconds while a meeting is active.
 */

// ── Configuration ──────────────────────────────────────────────────
const SERVER_URL = "http://localhost:8000";
const HEARTBEAT_INTERVAL_MS = 30000; // 30 seconds

// ── Meeting URL Patterns ───────────────────────────────────────────
const MEETING_PATTERNS = [
  {
    platform: "Google Meet",
    // matches: meet.google.com/xxx-xxxx-xxx
    pattern: /^https?:\/\/meet\.google\.com\/[a-z]{3,}-[a-z]{3,}-[a-z]{3,}/i,
    icon: "meet",
  },
  {
    platform: "Zoom",
    // matches: zoom.us/j/... or app.zoom.us/wc/...
    pattern: /^https?:\/\/([\w-]+\.)?zoom\.us\/(j|wc|meeting)\//i,
    icon: "zoom",
  },
  {
    platform: "Microsoft Teams",
    // matches: teams.microsoft.com/... or teams.live.com/...
    pattern: /^https?:\/\/teams\.(microsoft|live)\.com\//i,
    icon: "teams",
  },
];

// ── State ──────────────────────────────────────────────────────────
let currentMeeting = null; // { platform, url, tabId, startTime }
let serverConnected = false;

// ── Helpers ────────────────────────────────────────────────────────

function detectMeeting(url) {
  if (!url) return null;
  for (const mp of MEETING_PATTERNS) {
    if (mp.pattern.test(url)) {
      return { platform: mp.platform, icon: mp.icon };
    }
  }
  return null;
}

async function sendToServer(endpoint, data) {
  try {
    const response = await fetch(`${SERVER_URL}${endpoint}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
    });
    if (response.ok) {
      serverConnected = true;
      return await response.json();
    }
    serverConnected = false;
    return null;
  } catch (err) {
    serverConnected = false;
    console.warn("[EmotionSense] Server unreachable:", err.message);
    return null;
  }
}

async function checkServerConnection() {
  try {
    const response = await fetch(`${SERVER_URL}/api/status`, { method: "GET" });
    serverConnected = response.ok;
  } catch {
    serverConnected = false;
  }
}

function updateBadge(inMeeting) {
  if (inMeeting) {
    chrome.action.setBadgeText({ text: "ON" });
    chrome.action.setBadgeBackgroundColor({ color: "#22c55e" });
  } else {
    chrome.action.setBadgeText({ text: "" });
  }
}

// ── Save/load state to storage (service workers can restart) ──────

async function saveState() {
  await chrome.storage.local.set({
    currentMeeting,
    serverConnected,
  });
}

async function loadState() {
  const data = await chrome.storage.local.get(["currentMeeting", "serverConnected"]);
  if (data.currentMeeting) currentMeeting = data.currentMeeting;
  if (data.serverConnected !== undefined) serverConnected = data.serverConnected;
}

// ── Tab Monitoring ─────────────────────────────────────────────────

async function scanAllTabs() {
  const tabs = await chrome.tabs.query({});
  let foundMeeting = null;

  for (const tab of tabs) {
    const match = detectMeeting(tab.url);
    if (match) {
      foundMeeting = {
        platform: match.platform,
        icon: match.icon,
        url: tab.url,
        tabId: tab.id,
        startTime: currentMeeting?.startTime || Date.now(),
      };
      break; // take the first active meeting
    }
  }

  if (foundMeeting && !currentMeeting) {
    // Meeting started
    currentMeeting = foundMeeting;
    console.log(`[EmotionSense] Meeting detected: ${foundMeeting.platform}`);
    await sendToServer("/api/meeting", {
      status: "in_meeting",
      platform: foundMeeting.platform,
      url: foundMeeting.url,
      startTime: foundMeeting.startTime,
    });
    updateBadge(true);
  } else if (!foundMeeting && currentMeeting) {
    // Meeting ended
    console.log(`[EmotionSense] Meeting ended: ${currentMeeting.platform}`);
    await sendToServer("/api/meeting", {
      status: "meeting_ended",
      platform: currentMeeting.platform,
      url: currentMeeting.url,
      endTime: Date.now(),
    });
    currentMeeting = null;
    updateBadge(false);
  } else if (foundMeeting && currentMeeting) {
    // Still in meeting — update platform/URL if changed
    currentMeeting.url = foundMeeting.url;
    currentMeeting.tabId = foundMeeting.tabId;
  }

  await saveState();
}

// ── Event Listeners ────────────────────────────────────────────────

// Tab URL changed
chrome.tabs.onUpdated.addListener((tabId, changeInfo, tab) => {
  if (changeInfo.url || changeInfo.status === "complete") {
    scanAllTabs();
  }
});

// Tab closed
chrome.tabs.onRemoved.addListener(() => {
  scanAllTabs();
});

// Tab activated (switched to)
chrome.tabs.onActivated.addListener(() => {
  scanAllTabs();
});

// ── Heartbeat Alarm ────────────────────────────────────────────────

chrome.alarms.create("heartbeat", { periodInMinutes: 0.5 }); // every 30s

chrome.alarms.onAlarm.addListener(async (alarm) => {
  if (alarm.name === "heartbeat") {
    await checkServerConnection();

    if (currentMeeting) {
      // Send heartbeat
      await sendToServer("/api/meeting", {
        status: "in_meeting",
        platform: currentMeeting.platform,
        url: currentMeeting.url,
        startTime: currentMeeting.startTime,
      });
    }

    await saveState();
  }
});

// ── Startup ────────────────────────────────────────────────────────

(async () => {
  await loadState();
  await checkServerConnection();
  await scanAllTabs();
})();

// ── Message handler for popup ──────────────────────────────────────

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (message.type === "getState") {
    sendResponse({
      currentMeeting,
      serverConnected,
    });
  }
  return true; // keep channel open for async response
});
