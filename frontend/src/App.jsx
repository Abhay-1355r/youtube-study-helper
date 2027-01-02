import { useRef, useState } from 'react'
import {
  classifyYouTubeUrl,
  streamPlaylistSummary,
  streamSingleVideoSummary,
  summarizePastedTranscript,
} from './api.js'
import ExplanationView from './components/ExplanationView.jsx'

function formatUserError(rawMessage) {
  if (!rawMessage) return 'Something went wrong. Please try again.'
  const lower = rawMessage.toLowerCase()

  if (lower.includes('circuit breaker open') || lower.includes('temporarily paused due to repeated rate limiting')) {
    return 'Transcript fetching is temporarily paused due to YouTube rate limiting. Please try again shortly, or use the Paste Transcript tab.'
  }

  if (
    lower.includes('blocking requests from your ip') ||
    lower.includes('ipblocked') ||
    lower.includes('requestblocked') ||
    lower.includes('403 client error') ||
    lower.includes('forbidden for url') ||
    lower.includes('sign in to confirm you') ||
    lower.includes('not a bot')
  ) {
    return "YouTube is blocking automated transcript requests from this server's IP. Please switch to the Paste Transcript tab to generate notes right away."
  }

  return rawMessage
}

function formatDuration(seconds) {
  if (typeof seconds !== 'number' || Number.isNaN(seconds) || seconds <= 0) {
    return null
  }
  const total = Math.round(seconds)
  const hrs = Math.floor(total / 3600)
  const mins = Math.floor((total % 3600) / 60)
  const secs = total % 60
  if (hrs > 0) {
    return `${hrs}h ${mins}m`
  }
  if (mins > 0) {
    return `${mins}m ${secs}s`
  }
  return `${secs}s`
}

const STATUS_STYLES = {
  pending: 'text-zinc-500',
  processing: 'text-zinc-900 font-medium',
  completed: 'text-emerald-700 font-medium',
  failed: 'text-red-700 font-medium',
}

const STATUS_LABELS = {
  pending: 'Pending',
  processing: 'Generating...',
  completed: 'Completed',
  failed: 'Failed',
}

export default function App() {
  const [inputTab, setInputTab] = useState('url') // 'url' | 'transcript'
  const [url, setUrl] = useState('')
  const [pastedTitle, setPastedTitle] = useState('')
  const [pastedTranscript, setPastedTranscript] = useState('')
  const [mode, setMode] = useState('idle') // 'idle' | 'video' | 'playlist' | 'transcript'
  const [isLoading, setIsLoading] = useState(false)
  const [error, setError] = useState('')

  const [singleVideo, setSingleVideo] = useState(null)
  const [singleText, setSingleText] = useState('')
  const [singleSummary, setSingleSummary] = useState(null)
  const [singleStatus, setSingleStatus] = useState('idle') // 'idle' | 'processing' | 'completed' | 'failed'
  const [singleError, setSingleError] = useState('')

  const [playlistTitle, setPlaylistTitle] = useState('')
  const [playlistTotal, setPlaylistTotal] = useState(0)
  const [playlistVideos, setPlaylistVideos] = useState([])
  const [playlistSummary, setPlaylistSummary] = useState(null)
  const [printingVideoId, setPrintingVideoId] = useState(null)

  const abortRef = useRef(null)

  const handleDownloadPdf = (lectureTitle, videoId = null) => {
    const previousTitle = document.title
    const cleanTitle = (lectureTitle || 'Lecture Notes')
      .replace(/[\\/:*?"<>|]+/g, ' ')
      .replace(/\s+/g, ' ')
      .trim()
      .slice(0, 90)
    document.title = `${cleanTitle || 'Lecture Notes'} - Morphix`

    if (videoId) {
      setPrintingVideoId(videoId)
      document.body.setAttribute('data-printing-single', 'true')
    }

    const cleanup = () => {
      document.title = previousTitle
      document.body.removeAttribute('data-printing-single')
      setPrintingVideoId(null)
      window.removeEventListener('afterprint', cleanup)
    }
    window.addEventListener('afterprint', cleanup)

    // Allow React to apply data-print-lecture before opening print/PDF dialog.
    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        window.print()
      })
    })
  }

  const resetResults = () => {
    setError('')
    setSingleVideo(null)
    setSingleText('')
    setSingleSummary(null)
    setSingleStatus('idle')
    setSingleError('')
    setPlaylistTitle('')
    setPlaylistTotal(0)
    setPlaylistVideos([])
    setPlaylistSummary(null)
  }

  const upsertPlaylistVideo = (videoId, updater) => {
    setPlaylistVideos((prev) => {
      const idx = prev.findIndex((item) => item.video.video_id === videoId)
      if (idx === -1) return prev
      const next = [...prev]
      next[idx] = updater(next[idx])
      return next
    })
  }

  const handleSubmit = async (event) => {
    event.preventDefault()

    if (inputTab === 'transcript') {
      if (!pastedTranscript.trim()) {
        resetResults()
        setMode('idle')
        setError('Paste a lecture transcript before generating notes.')
        return
      }

      if (abortRef.current) {
        abortRef.current.abort()
      }
      const controller = new AbortController()
      abortRef.current = controller

      resetResults()
      setIsLoading(true)
      setMode('transcript')
      setSingleStatus('processing')

      try {
        const summary = await summarizePastedTranscript(
          { title: pastedTitle, transcript: pastedTranscript },
          controller.signal,
        )
        setSingleSummary(summary)
        setSingleText(summary.final_explanation || '')
        setSingleStatus('completed')
      } catch (err) {
        if (err.name !== 'AbortError') {
          setError(err.message || 'Failed to generate notes from transcript.')
          setSingleStatus('failed')
        }
      } finally {
        setIsLoading(false)
      }
      return
    }

    const trimmed = url.trim()
    const sourceType = classifyYouTubeUrl(trimmed)

    if (sourceType === 'invalid') {
      resetResults()
      setMode('idle')
      setError('Enter a valid YouTube video or playlist URL.')
      return
    }

    if (abortRef.current) {
      abortRef.current.abort()
    }
    const controller = new AbortController()
    abortRef.current = controller

    resetResults()
    setIsLoading(true)
    setMode(sourceType)

    try {
      if (sourceType === 'video') {
        setSingleStatus('processing')
        await streamSingleVideoSummary(
          trimmed,
          (eventName, payload) => {
            if (eventName === 'video_started') {
              setSingleVideo(payload.video || null)
              setSingleStatus('processing')
            } else if (eventName === 'summary_chunk') {
              setSingleText((prev) => `${prev}${payload.text}`)
            } else if (eventName === 'video_completed') {
              const summary = payload.summary || null
              setSingleVideo(payload.video || null)
              setSingleSummary(summary)
              setSingleStatus('completed')
              // Append-only: never replace already displayed streamed text.
              setSingleText((prev) => prev || summary?.final_explanation || '')
            } else if (eventName === 'video_failed') {
              setSingleVideo(payload.video || null)
              setSingleStatus('failed')
              setSingleError(
                formatUserError(payload.error || 'Failed to generate notes for this video.'),
              )
            }
          },
          controller.signal,
        )
      } else {
        await streamPlaylistSummary(
          trimmed,
          (eventName, payload) => {
            if (eventName === 'playlist_started') {
              setPlaylistTitle(payload.title || 'YouTube Playlist')
              setPlaylistTotal(payload.total_videos || 0)
            } else if (eventName === 'video_started') {
              const video = payload.video
              setPlaylistVideos((prev) => {
                const exists = prev.some((item) => item.video.video_id === video.video_id)
                if (exists) {
                  return prev.map((item) =>
                    item.video.video_id === video.video_id
                      ? { ...item, status: 'processing' }
                      : item,
                  )
                }
                return [
                  ...prev,
                  {
                    video,
                    status: 'processing',
                    text: '',
                    error: '',
                    summary: null,
                  },
                ].sort((a, b) => a.video.position - b.video.position)
              })
            } else if (eventName === 'summary_chunk') {
              upsertPlaylistVideo(payload.video_id, (entry) => ({
                ...entry,
                text: `${entry.text}${payload.text}`,
              }))
            } else if (eventName === 'video_completed') {
              const video = payload.video
              const finalText = payload.summary?.final_explanation || ''
              // Append-only: keep streamed chunks intact unless nothing arrived.
              upsertPlaylistVideo(video.video_id, (entry) => ({
                ...entry,
                status: 'completed',
                text: entry.text || finalText,
                summary: payload.summary || null,
              }))
            } else if (eventName === 'video_failed') {
              const video = payload.video
              const reason = formatUserError(
                payload.transcript_error ||
                  payload.summary_error ||
                  'Failed to generate notes for this video.',
              )
              // Preserve any text already streamed before the failure.
              upsertPlaylistVideo(video.video_id, (entry) => ({
                ...entry,
                status: 'failed',
                error: reason,
              }))
            } else if (eventName === 'playlist_completed') {
              setPlaylistSummary(payload)
            }
          },
          controller.signal,
        )
      }
    } catch (err) {
      if (err.name !== 'AbortError') {
        const message = formatUserError(
          err.message || 'Could not reach the backend server at http://127.0.0.1:8000.',
        )
        setError(message)
        if (sourceType === 'video') {
          setSingleStatus((prev) => (prev === 'processing' ? 'failed' : prev))
        }
      }
    } finally {
      setIsLoading(false)
    }
  }

  return (
    <div className="min-h-screen bg-white text-zinc-900">
      <header className="border-b border-zinc-200">
        <div className="mx-auto max-w-3xl px-5 py-7 sm:px-6">
          <div className="mb-4 flex items-center justify-between gap-4">
            <a
              href="https://morphix.in"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center rounded-sm focus-visible:outline-2"
              aria-label="Morphix home"
            >
              <img
                src="/morphix-logo.png"
                alt="Morphix"
                width={2703}
                height={982}
                fetchPriority="high"
                className="h-9 w-auto object-contain sm:h-10"
              />
            </a>
          </div>
          <h1 className="text-2xl font-semibold tracking-tight text-zinc-900 sm:text-3xl">
            YouTube Study Helper
          </h1>
          <p className="mt-2 text-sm text-zinc-600">
            Paste a YouTube lecture or playlist link to generate detailed Hinglish study notes.
          </p>
        </div>
      </header>

      <main className="mx-auto max-w-3xl px-5 py-8 sm:px-6">
        <div role="tablist" aria-label="Input method" className="no-print mb-5 flex gap-2 border-b border-zinc-200">
          <button
            type="button"
            role="tab"
            aria-selected={inputTab === 'url'}
            onClick={() => {
              setInputTab('url')
              setError('')
            }}
            className={`min-h-10 border-b-2 px-3 text-sm font-medium transition-colors ${
              inputTab === 'url'
                ? 'border-zinc-900 text-zinc-900'
                : 'border-transparent text-zinc-500 hover:text-zinc-800'
            }`}
          >
            YouTube URL
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={inputTab === 'transcript'}
            onClick={() => {
              setInputTab('transcript')
              setError('')
            }}
            className={`min-h-10 border-b-2 px-3 text-sm font-medium transition-colors ${
              inputTab === 'transcript'
                ? 'border-zinc-900 text-zinc-900'
                : 'border-transparent text-zinc-500 hover:text-zinc-800'
            }`}
          >
            Paste Transcript
          </button>
        </div>

        <form onSubmit={handleSubmit} className="no-print space-y-3" noValidate>
          {inputTab === 'url' ? (
            <>
              <label htmlFor="youtube-url" className="block text-sm font-medium text-zinc-800">
                YouTube video or playlist URL
              </label>
              <div className="flex flex-col gap-3 sm:flex-row">
                <input
                  id="youtube-url"
                  type="url"
                  value={url}
                  onChange={(e) => setUrl(e.target.value)}
                  placeholder="https://www.youtube.com/watch?v=... or playlist URL"
                  className="min-h-11 flex-1 rounded-md border border-zinc-300 bg-white px-3.5 text-sm text-zinc-900 placeholder:text-zinc-400 focus:border-zinc-900 focus:outline-none focus:ring-1 focus:ring-zinc-900"
                  disabled={isLoading}
                  required
                />
                <button
                  type="submit"
                  disabled={isLoading}
                  className="min-h-11 shrink-0 rounded-md bg-zinc-900 px-5 text-sm font-medium text-white transition-colors hover:bg-zinc-800 active:bg-zinc-950 disabled:bg-zinc-400"
                >
                  {isLoading ? 'Generating...' : 'Generate Lecture Notes'}
                </button>
              </div>
            </>
          ) : (
            <div className="space-y-3">
              <div>
                <label htmlFor="lecture-title" className="block text-sm font-medium text-zinc-800">
                  Lecture title (optional)
                </label>
                <input
                  id="lecture-title"
                  type="text"
                  value={pastedTitle}
                  onChange={(e) => setPastedTitle(e.target.value)}
                  placeholder="e.g. Introduction to NLP"
                  className="mt-1.5 min-h-11 w-full rounded-md border border-zinc-300 bg-white px-3.5 text-sm text-zinc-900 placeholder:text-zinc-400 focus:border-zinc-900 focus:outline-none focus:ring-1 focus:ring-zinc-900"
                  disabled={isLoading}
                />
              </div>
              <div>
                <label
                  htmlFor="lecture-transcript"
                  className="block text-sm font-medium text-zinc-800"
                >
                  Lecture transcript
                </label>
                <textarea
                  id="lecture-transcript"
                  rows={6}
                  value={pastedTranscript}
                  onChange={(e) => setPastedTranscript(e.target.value)}
                  placeholder="Paste the full transcript text here..."
                  className="mt-1.5 w-full rounded-md border border-zinc-300 bg-white px-3.5 py-2.5 text-sm text-zinc-900 placeholder:text-zinc-400 focus:border-zinc-900 focus:outline-none focus:ring-1 focus:ring-zinc-900"
                  disabled={isLoading}
                  required
                />
              </div>
              <button
                type="submit"
                disabled={isLoading}
                className="min-h-11 rounded-md bg-zinc-900 px-5 text-sm font-medium text-white transition-colors hover:bg-zinc-800 active:bg-zinc-950 disabled:bg-zinc-400"
              >
                {isLoading ? 'Generating...' : 'Generate Lecture Notes'}
              </button>
            </div>
          )}
        </form>

        {error && (
          <div
            role="alert"
            className="mt-6 rounded-md border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-800"
          >
            {error}
          </div>
        )}

        {mode === 'idle' && !error && (
          <section className="mt-10 border-t border-zinc-200 pt-6">
            <p className="text-sm text-zinc-600">
              No lecture loaded yet. Paste a single YouTube video link or a playlist link above and
              press Enter or select <strong>Generate Lecture Notes</strong>.
            </p>
          </section>
        )}

        {(mode === 'video' || mode === 'transcript') && (
          <article className="mt-8 border-t border-zinc-200 pt-6">
            <div className="mb-6 flex flex-col gap-1 sm:flex-row sm:items-baseline sm:justify-between">
              <div>
                <h2 className="text-xl font-semibold text-zinc-900">
                  {singleVideo?.title || singleSummary?.title || 'Preparing lecture...'}
                </h2>
                <div className="mt-1.5 flex flex-wrap gap-x-4 gap-y-1 text-xs text-zinc-600">
                  {formatDuration(singleVideo?.duration) && (
                    <span>Duration: {formatDuration(singleVideo.duration)}</span>
                  )}
                  {singleSummary?.original_language && (
                    <span>Transcript language: {singleSummary.original_language}</span>
                  )}
                  {singleVideo?.url && (
                    <a
                      href={singleVideo.url}
                      target="_blank"
                      rel="noreferrer"
                      className="underline hover:text-zinc-900"
                    >
                      Open video
                    </a>
                  )}
                </div>
              </div>
              <div className="flex flex-wrap items-center gap-3 sm:justify-end">
                {singleText && (
                  <button
                    type="button"
                    onClick={() =>
                      handleDownloadPdf(singleVideo?.title || singleSummary?.title || 'Lecture Notes')
                    }
                    className="no-print inline-flex min-h-9 shrink-0 items-center gap-1.5 rounded-md border border-zinc-300 bg-white px-3 text-xs font-medium text-zinc-800 transition-colors hover:bg-zinc-50 active:bg-zinc-100"
                  >
                    <svg
                      width="14"
                      height="14"
                      viewBox="0 0 24 24"
                      fill="none"
                      stroke="currentColor"
                      strokeWidth="2"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      aria-hidden="true"
                    >
                      <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                      <polyline points="7 10 12 15 17 10" />
                      <line x1="12" y1="15" x2="12" y2="3" />
                    </svg>
                    Download PDF
                  </button>
                )}
                {singleStatus !== 'idle' && (
                  <span className={`no-print shrink-0 text-xs ${STATUS_STYLES[singleStatus]}`}>
                    {STATUS_LABELS[singleStatus]}
                  </span>
                )}
              </div>
            </div>

            {singleText && <ExplanationView text={singleText} />}

            {singleStatus === 'processing' && (
              <p className="mt-4 text-sm text-zinc-500" aria-live="polite">
                {singleText
                  ? 'Generating...'
                  : 'Fetching transcript and starting explanation...'}
              </p>
            )}

            {singleError && (
              <p
                role="alert"
                className="mt-4 rounded-md border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-800"
              >
                {singleError}
              </p>
            )}
          </article>
        )}

        {mode === 'playlist' && (
          <section className="mt-8 border-t border-zinc-200 pt-6">
            <div className="mb-6">
              <h2 className="text-xl font-semibold text-zinc-900">
                {playlistTitle || 'Loading playlist...'}
              </h2>
              {playlistTotal > 0 && (
                <p className="mt-1 text-sm text-zinc-600">
                  {playlistSummary
                    ? `Finished: ${playlistSummary.summaries_succeeded} of ${playlistSummary.total_videos} lectures summarized (${playlistSummary.summaries_failed} failed summaries, ${playlistSummary.transcripts_failed} unavailable transcripts).`
                    : `Processing ${playlistVideos.length} of ${playlistTotal} videos in order.`}
                </p>
              )}
              {isLoading && playlistVideos.length === 0 && (
                <p className="mt-2 text-sm text-zinc-600">Fetching playlist metadata...</p>
              )}
            </div>

            <div className="divide-y divide-zinc-200 border-y border-zinc-200">
              {playlistVideos.map((entry) => (
                <article
                  key={entry.video.video_id}
                  data-print-lecture={
                    printingVideoId === null || printingVideoId === entry.video.video_id
                      ? 'true'
                      : 'false'
                  }
                  className="py-6"
                >
                  <div className="flex flex-col gap-2 sm:flex-row sm:items-baseline sm:justify-between">
                    <h3 className="text-base font-semibold text-zinc-900">
                      <span className="mr-2 text-zinc-500">#{entry.video.position}</span>
                      {entry.video.title || entry.video.video_id}
                    </h3>
                    <div className="flex flex-wrap items-center gap-3 sm:shrink-0">
                      {entry.text && (
                        <button
                          type="button"
                          onClick={() =>
                            handleDownloadPdf(
                              entry.video.title || entry.video.video_id,
                              entry.video.video_id,
                            )
                          }
                          className="no-print inline-flex min-h-9 shrink-0 items-center gap-1.5 rounded-md border border-zinc-300 bg-white px-3 text-xs font-medium text-zinc-800 transition-colors hover:bg-zinc-50 active:bg-zinc-100"
                        >
                          <svg
                            width="14"
                            height="14"
                            viewBox="0 0 24 24"
                            fill="none"
                            stroke="currentColor"
                            strokeWidth="2"
                            strokeLinecap="round"
                            strokeLinejoin="round"
                            aria-hidden="true"
                          >
                            <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                            <polyline points="7 10 12 15 17 10" />
                            <line x1="12" y1="15" x2="12" y2="3" />
                          </svg>
                          Download PDF
                        </button>
                      )}
                      <span className={`no-print shrink-0 text-xs ${STATUS_STYLES[entry.status]}`}>
                        {STATUS_LABELS[entry.status]}
                      </span>
                    </div>
                  </div>

                  {entry.text && (
                    <div className="mt-4">
                      <ExplanationView text={entry.text} />
                    </div>
                  )}

                  {entry.status === 'processing' && (
                    <p className="mt-3 text-sm text-zinc-500" aria-live="polite">
                      {entry.text
                        ? 'Generating...'
                        : 'Preparing transcript and starting explanation...'}
                    </p>
                  )}

                  {entry.error && (
                    <p
                      role="alert"
                      className="mt-3 rounded-md border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-800"
                    >
                      {entry.error}
                    </p>
                  )}
                </article>
              ))}
            </div>
          </section>
        )}
      </main>
    </div>
  )
}
