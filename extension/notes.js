const API_ENDPOINT = "https://summarizer.morphix.in/api/lecture/summarize";

const titleEl = document.getElementById("title");
const metaEl = document.getElementById("meta");
const loadingEl = document.getElementById("loading");
const errorEl = document.getElementById("error");
const outputEl = document.getElementById("output");
const copyBtn = document.getElementById("copyBtn");
const downloadBtn = document.getElementById("downloadBtn");

let rawMarkdown = "";
let safeFilename = "study-notes.md";

function escapeHtml(text) {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function formatInline(text) {
  return escapeHtml(text)
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/\*([^*]+)\*/g, "<em>$1</em>");
}

function renderMarkdown(md) {
  const lines = md.replace(/\r\n/g, "\n").split("\n");
  const out = [];
  let inCode = false;
  let codeLines = [];
  let inList = false;
  let inTable = false;
  let tableRows = [];

  const closeList = () => {
    if (inList) {
      out.push("</ul>");
      inList = false;
    }
  };

  const closeTable = () => {
    if (!inTable) return;
    const rows = tableRows.filter((r) => !/^\s*\|[\s:-]+\|\s*$/.test(r));
    if (rows.length > 0) {
      out.push("<table>");
      rows.forEach((row, idx) => {
        const cells = row
          .trim()
          .replace(/^\|/, "")
          .replace(/\|$/, "")
          .split("|")
          .map((c) => formatInline(c.trim()));
        const tag = idx === 0 ? "th" : "td";
        out.push("<tr>" + cells.map((c) => `<${tag}>${c}</${tag}>`).join("") + "</tr>");
      });
      out.push("</table>");
    }
    tableRows = [];
    inTable = false;
  };

  for (const line of lines) {
    if (line.trim().startsWith("```")) {
      closeList();
      closeTable();
      if (inCode) {
        out.push(`<pre><code>${escapeHtml(codeLines.join("\n"))}</code></pre>`);
        codeLines = [];
        inCode = false;
      } else {
        inCode = true;
      }
      continue;
    }
    if (inCode) {
      codeLines.push(line);
      continue;
    }

    if (line.trim().startsWith("|") && line.trim().endsWith("|")) {
      closeList();
      inTable = true;
      tableRows.push(line);
      continue;
    }
    closeTable();

    const trimmed = line.trim();
    if (!trimmed) {
      closeList();
      continue;
    }
    if (/^---+$/.test(trimmed)) {
      closeList();
      out.push("<hr />");
      continue;
    }
    const heading = trimmed.match(/^(#{1,4})\s+(.*)$/);
    if (heading) {
      closeList();
      const level = heading[1].length;
      out.push(`<h${level}>${formatInline(heading[2])}</h${level}>`);
      continue;
    }
    const bullet = trimmed.match(/^[-*]\s+(.*)$/);
    if (bullet) {
      if (!inList) {
        out.push("<ul>");
        inList = true;
      }
      out.push(`<li>${formatInline(bullet[1])}</li>`);
      continue;
    }
    closeList();
    out.push(`<p>${formatInline(trimmed)}</p>`);
  }

  closeList();
  closeTable();
  if (inCode) {
    out.push(`<pre><code>${escapeHtml(codeLines.join("\n"))}</code></pre>`);
  }
  return out.join("\n");
}

copyBtn.addEventListener("click", async () => {
  await navigator.clipboard.writeText(rawMarkdown);
  const prev = copyBtn.textContent;
  copyBtn.textContent = "Copied!";
  setTimeout(() => { copyBtn.textContent = prev; }, 1500);
});

downloadBtn.addEventListener("click", () => {
  const blob = new Blob([rawMarkdown], { type: "text/markdown;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = safeFilename;
  a.click();
  URL.revokeObjectURL(url);
});

async function run() {
  try {
    const { pendingLecture } = await chrome.storage.local.get("pendingLecture");
    if (!pendingLecture || !pendingLecture.transcript) {
      throw new Error("No transcript found. Click the extension icon on a YouTube video page.");
    }

    titleEl.textContent = pendingLecture.title || pendingLecture.video_id;
    document.title = `${titleEl.textContent} — Study Notes`;
    metaEl.textContent = `Video ID: ${pendingLecture.video_id} · Language: ${pendingLecture.language || "auto"} · ${pendingLecture.transcript.length.toLocaleString()} transcript chars`;
    safeFilename = `${pendingLecture.video_id}-notes.md`;

    const resp = await fetch(API_ENDPOINT, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        video_id: pendingLecture.video_id,
        title: pendingLecture.title,
        transcript: pendingLecture.transcript,
        segments: pendingLecture.segments || [],
        language: pendingLecture.language,
      }),
    });

    if (!resp.ok) {
      let detail = `HTTP ${resp.status}`;
      try {
        const errData = await resp.json();
        if (errData.detail) detail = errData.detail;
      } catch {
        // keep status text
      }
      throw new Error(detail);
    }

    const data = await resp.json();
    rawMarkdown = data.final_explanation || "";
    if (!rawMarkdown) {
      throw new Error("Server returned an empty summary.");
    }

    metaEl.textContent = `Video ID: ${data.video_id} · Language: ${data.original_language || pendingLecture.language || "auto"} · Model: ${data.model}`;
    outputEl.innerHTML = renderMarkdown(rawMarkdown);
    loadingEl.classList.add("hidden");
    outputEl.classList.remove("hidden");
    copyBtn.disabled = false;
    downloadBtn.disabled = false;
  } catch (err) {
    loadingEl.classList.add("hidden");
    errorEl.textContent = err instanceof Error ? err.message : String(err);
    errorEl.classList.remove("hidden");
  }
}

run();
