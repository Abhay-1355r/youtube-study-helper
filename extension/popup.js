const generateBtn = document.getElementById("generateBtn");
const statusEl = document.getElementById("status");
const errorEl = document.getElementById("error");

function setStatus(message) {
  statusEl.textContent = message;
  statusEl.classList.remove("hidden");
  errorEl.classList.add("hidden");
}

function setError(message) {
  errorEl.textContent = message;
  errorEl.classList.remove("hidden");
  statusEl.classList.add("hidden");
}

async function extractTranscriptInPage() {
  try {
    const params = new URLSearchParams(window.location.search);
    const videoId = params.get("v");
    if (!videoId) {
      return { error: "Open a YouTube video watch page (youtube.com/watch?v=...)." };
    }

    // 1. Fetch fresh watch page HTML to get INNERTUBE_API_KEY and title
    const pageResp = await fetch(`https://www.youtube.com/watch?v=${encodeURIComponent(videoId)}`);
    const html = await pageResp.text();

    let title = document.title.replace(/\s*-\s*YouTube$/, "").trim();
    const keyMatch = html.match(/"INNERTUBE_API_KEY":\s*"([a-zA-Z0-9_-]+)"/);
    if (!keyMatch) {
      return { error: "Could not locate YouTube INNERTUBE_API_KEY on this page." };
    }
    const apiKey = keyMatch[1];

    // 2. Call Innertube ANDROID player endpoint (returns working timedtext URLs)
    const playerResp = await fetch(
      `https://www.youtube.com/youtubei/v1/player?key=${encodeURIComponent(apiKey)}`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          context: {
            client: {
              clientName: "ANDROID",
              clientVersion: "20.10.38",
            },
          },
          videoId,
        }),
      }
    );
    if (!playerResp.ok) {
      return { error: `YouTube player API returned HTTP ${playerResp.status}.` };
    }
    const playerData = await playerResp.json();
    if (playerData?.videoDetails?.title) {
      title = playerData.videoDetails.title;
    }

    const tracks = playerData?.captions?.playerCaptionsTracklistRenderer?.captionTracks;
    if (!Array.isArray(tracks) || tracks.length === 0) {
      return { error: "No captions or transcript available for this video." };
    }

    // 3. Pick best track: manual > auto, preferring Hindi or English
    const preferredLangs = ["hi", "en"];
    let chosen = null;
    for (const lang of preferredLangs) {
      chosen = tracks.find((t) => (t.languageCode || "").toLowerCase().startsWith(lang) && t.kind !== "asr");
      if (chosen) break;
    }
    if (!chosen) {
      for (const lang of preferredLangs) {
        chosen = tracks.find((t) => (t.languageCode || "").toLowerCase().startsWith(lang));
        if (chosen) break;
      }
    }
    if (!chosen) {
      chosen = tracks[0];
    }

    // 4. Fetch caption XML (strip any incompatible fmt param or use default timedtext format="3")
    const capResp = await fetch(chosen.baseUrl);
    if (!capResp.ok) {
      return { error: `Failed to fetch captions (HTTP ${capResp.status}).` };
    }
    const raw = (await capResp.text()).trim();
    if (!raw) {
      return { error: "YouTube returned an empty caption file for this video." };
    }

    const segments = [];
    if (raw.startsWith("{")) {
      const data = JSON.parse(raw);
      for (const event of data.events || []) {
        if (!event.segs) continue;
        const text = event.segs.map((s) => s.utf8 || "").join("").replace(/\s+/g, " ").trim();
        if (!text) continue;
        segments.push({
          text,
          start: (event.tStartMs || 0) / 1000,
          duration: (event.dDurationMs || 0) / 1000,
        });
      }
    } else {
      const parser = new DOMParser();
      const doc = parser.parseFromString(raw, "text/xml");

      // Format 3: <p t="ms" d="ms">...<s>word</s>...</p>
      const pNodes = doc.querySelectorAll("body p");
      if (pNodes.length > 0) {
        for (const node of pNodes) {
          const text = (node.textContent || "").replace(/\s+/g, " ").trim();
          if (!text) continue;
          const startMs = parseFloat(node.getAttribute("t") || "0");
          const durMs = parseFloat(node.getAttribute("d") || "0");
          segments.push({
            text,
            start: startMs / 1000,
            duration: durMs / 1000,
          });
        }
      } else {
        // Legacy format: <text start="s" dur="s">...</text>
        for (const node of doc.querySelectorAll("text")) {
          const text = (node.textContent || "").replace(/\s+/g, " ").trim();
          if (!text) continue;
          segments.push({
            text,
            start: parseFloat(node.getAttribute("start") || "0"),
            duration: parseFloat(node.getAttribute("dur") || "0"),
          });
        }
      }
    }

    const transcript = segments.map((s) => s.text).join(" ").trim();
    if (!transcript) {
      return { error: "Transcript was empty after parsing captions." };
    }

    return {
      video_id: videoId,
      title,
      language: chosen.languageCode || null,
      segments,
      transcript,
      url: `https://www.youtube.com/watch?v=${videoId}`,
    };
  } catch (err) {
    return { error: err instanceof Error ? err.message : String(err) };
  }
}

generateBtn.addEventListener("click", async () => {
  generateBtn.disabled = true;
  setStatus("Extracting transcript from this YouTube tab...");

  try {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    if (!tab || !tab.id || !tab.url || !tab.url.includes("youtube.com/watch")) {
      throw new Error("Please open a YouTube video page (youtube.com/watch?v=...) first.");
    }

    const injectionResults = await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      func: extractTranscriptInPage,
    });

    const result = injectionResults?.[0]?.result;
    if (!result) {
      throw new Error("Extension could not execute on this tab. Refresh the YouTube page and try again.");
    }
    if (result.error) {
      throw new Error(result.error);
    }
    if (!result.transcript) {
      throw new Error("Could not read transcript from this video.");
    }

    setStatus(`Fetched ${result.transcript.length.toLocaleString()} chars. Opening notes tab...`);
    await chrome.storage.local.set({ pendingLecture: result });
    await chrome.tabs.create({ url: chrome.runtime.getURL("notes.html") });
    window.close();
  } catch (err) {
    setError(err instanceof Error ? err.message : String(err));
    generateBtn.disabled = false;
  }
});
