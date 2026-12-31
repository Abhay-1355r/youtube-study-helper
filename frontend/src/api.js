const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/+$/, '')

export function classifyYouTubeUrl(rawUrl) {
  const trimmed = (rawUrl || '').trim()
  if (!trimmed) return 'invalid'

  let parsed
  try {
    parsed = new URL(trimmed)
  } catch {
    return 'invalid'
  }

  if (parsed.searchParams.has('list')) {
    return 'playlist'
  }

  if (parsed.hostname.includes('youtu.be')) {
    return 'video'
  }

  if (parsed.pathname.includes('watch') && parsed.searchParams.has('v')) {
    return 'video'
  }

  if (parsed.pathname.startsWith('/shorts/')) {
    return 'video'
  }

  return 'invalid'
}

async function readSseStream(endpoint, body, onEvent, signal) {
  const response = await fetch(endpoint, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'text/event-stream',
    },
    body: JSON.stringify(body),
    signal,
  })

  if (!response.ok) {
    let detail = `Request failed with status ${response.status}.`
    try {
      const errorBody = await response.json()
      if (errorBody && typeof errorBody.detail === 'string') {
        detail = errorBody.detail
      }
    } catch {
      // Fall back to HTTP status message.
    }
    throw new Error(detail)
  }

  if (!response.body) {
    throw new Error('Streaming is not supported by this browser.')
  }

  const reader = response.body.getReader()
  const decoder = new TextDecoder('utf-8')
  let buffer = ''

  const processBlock = (block) => {
    const trimmed = block.trim()
    if (!trimmed) return

    let eventName = ''
    const dataLines = []
    for (const rawLine of trimmed.split(/\r?\n/)) {
      if (rawLine.startsWith('event:')) {
        eventName = rawLine.slice(6).trim()
      } else if (rawLine.startsWith('data:')) {
        dataLines.push(rawLine.slice(5).trimStart())
      }
    }

    if (!eventName || dataLines.length === 0) return

    try {
      const payload = JSON.parse(dataLines.join('\n'))
      onEvent(eventName, payload)
    } catch {
      // Ignore malformed SSE frames.
    }
  }

  while (true) {
    const { value, done } = await reader.read()
    if (done) break

    buffer += decoder.decode(value, { stream: true })
    const blocks = buffer.split(/\r?\n\r?\n/)
    buffer = blocks.pop() || ''

    for (const block of blocks) {
      processBlock(block)
    }
  }

  if (buffer.trim()) {
    processBlock(buffer)
  }
}

export function streamSingleVideoSummary(url, onEvent, signal) {
  return readSseStream(
    `${API_BASE_URL}/api/lecture/from-url/stream`,
    { url, languages: ['en', 'hi'] },
    onEvent,
    signal,
  )
}

export function streamPlaylistSummary(url, onEvent, signal) {
  return readSseStream(
    `${API_BASE_URL}/api/playlist/summarize`,
    { url, languages: ['en', 'hi'] },
    onEvent,
    signal,
  )
}

export async function summarizePastedTranscript({ title, transcript }, signal) {
  const response = await fetch(`${API_BASE_URL}/api/lecture/summarize`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      title: title ? title.trim() : undefined,
      transcript: transcript.trim(),
    }),
    signal,
  })

  if (!response.ok) {
    let detail = `Request failed with status ${response.status}.`
    try {
      const errorBody = await response.json()
      if (errorBody && typeof errorBody.detail === 'string') {
        detail = errorBody.detail
      }
    } catch {
      // Fall back to HTTP status message.
    }
    throw new Error(detail)
  }

  return response.json()
}
