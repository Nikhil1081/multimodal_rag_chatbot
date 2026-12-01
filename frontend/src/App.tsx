import React, { useEffect, useMemo, useRef, useState } from 'react'
import {
  backendUrl,
  chatOnce,
  chatStream,
  checkHealth,
  ingestImage,
  ingestPdf,
  ingestText,
  listSubjects
} from './api'
import { FormattedMessage } from './components/FormattedMessage'
import type { AnswerMode, ChunkRef, IngestResponse } from './types'

type ChatMsg = {
  role: 'user' | 'assistant'
  text: string
  chunks?: ChunkRef[]
}

type IngestTab = 'pdf' | 'image' | 'notes'
type MobilePane = 'chat' | 'workspace'

const ANSWER_MODES: { value: AnswerMode; label: string; hint: string }[] = [
  { value: 'short', label: 'Short', hint: '2 marks' },
  { value: '5_mark', label: '5-Mark', hint: 'Standard' },
  { value: '10_mark', label: '10-Mark', hint: 'Essay' },
  { value: 'detailed', label: 'Detailed', hint: 'Deep dive' },
  { value: 'numerical', label: 'Numerical', hint: 'Step-by-step' }
]

const QUICK_SUBJECTS = ['DBMS', 'OS', 'DSA', 'CN', 'COA']

const STARTER_PROMPTS = [
  'Explain 2-phase locking with an example',
  'Compare paging and segmentation in OS',
  'Explain lexical analysis phases with diagram'
]

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
}

function dedupeChunkRefs(chunks: ChunkRef[]): { ref: ChunkRef; count: number }[] {
  const map = new Map<string, { ref: ChunkRef; count: number }>()
  for (const c of chunks) {
    const key = `${c.source_name}::${c.page ?? ''}`
    const existing = map.get(key)
    if (existing) {
      existing.count += 1
    } else {
      map.set(key, { ref: c, count: 1 })
    }
  }
  return Array.from(map.values())
}

function useSpeechToText() {
  const [supported] = useState(() => {
    const w = window as any
    return Boolean(w.SpeechRecognition || w.webkitSpeechRecognition)
  })
  const [listening, setListening] = useState(false)

  const start = (onText: (t: string) => void, onError: (e: any) => void) => {
    const w = window as any
    const SR = w.SpeechRecognition || w.webkitSpeechRecognition
    if (!SR) return

    const rec = new SR()
    rec.lang = 'en-US'
    rec.interimResults = false
    rec.maxAlternatives = 1

    rec.onstart = () => setListening(true)
    rec.onend = () => setListening(false)
    rec.onerror = (e: any) => {
      setListening(false)
      onError(e)
    }
    rec.onresult = (event: any) => {
      const text = event.results?.[0]?.[0]?.transcript
      if (text) onText(text)
    }

    rec.start()
  }

  return { supported, listening, start }
}

export default function App() {
  const [backendOnline, setBackendOnline] = useState<boolean | null>(null)
  const [subjects, setSubjects] = useState<string[]>([])
  const [subject, setSubject] = useState('DBMS')
  const [unit, setUnit] = useState('')
  const [topic, setTopic] = useState('')

  const [mode, setMode] = useState<AnswerMode>('5_mark')
  const [topK, setTopK] = useState(6)
  const [question, setQuestion] = useState('')

  const [mobilePane, setMobilePane] = useState<MobilePane>('chat')
  const [ingestTab, setIngestTab] = useState<IngestTab>('pdf')
  const [uploadPdf, setUploadPdf] = useState<File | null>(null)
  const [uploadImg, setUploadImg] = useState<File | null>(null)
  const [imgPreviewUrl, setImgPreviewUrl] = useState<string | null>(null)
  const [imgKind, setImgKind] = useState<'handwritten' | 'diagram'>('handwritten')
  const [notesSource, setNotesSource] = useState('typed-notes')
  const [notes, setNotes] = useState('')

  const [chatBusy, setChatBusy] = useState(false)
  const [ingestBusy, setIngestBusy] = useState(false)
  const [chatError, setChatError] = useState<string | null>(null)
  const [ingestError, setIngestError] = useState<string | null>(null)
  const [ingestSuccess, setIngestSuccess] = useState<IngestResponse | null>(null)
  const [copiedIdx, setCopiedIdx] = useState<number | null>(null)

  const [messages, setMessages] = useState<ChatMsg[]>([])
  const chatScrollRef = useRef<HTMLDivElement | null>(null)
  const streamStopRef = useRef<(() => void) | null>(null)
  const speech = useSpeechToText()

  const canAsk = useMemo(
    () => subject.trim().length >= 2 && question.trim().length >= 2 && !chatBusy,
    [subject, question, chatBusy]
  )

  const allSubjectSuggestions = useMemo(() => {
    const merged = new Set<string>([...subjects, ...QUICK_SUBJECTS])
    return Array.from(merged)
  }, [subjects])

  async function syncBackend() {
    const healthy = await checkHealth()
    setBackendOnline(healthy)
    if (healthy) {
      try {
        const s = await listSubjects()
        setSubjects(s)
        if (s.length > 0 && !s.includes(subject)) setSubject(s[0])
      } catch {
        // ignore subject fetch errors when offline
      }
    }
  }

  useEffect(() => {
    syncBackend()
    return () => {
      streamStopRef.current?.()
    }
  }, [])

  useEffect(() => {
    if (messages.length === 0) return
    const el = chatScrollRef.current
    if (el) {
      el.scrollTop = el.scrollHeight
    }
  }, [messages])

  useEffect(() => {
    if (!uploadImg) {
      setImgPreviewUrl(null)
      return
    }
    const url = URL.createObjectURL(uploadImg)
    setImgPreviewUrl(url)
    return () => URL.revokeObjectURL(url)
  }, [uploadImg])

  async function refreshSubjects() {
    const healthy = await checkHealth()
    setBackendOnline(healthy)
    const s = await listSubjects()
    setSubjects(s)
  }

  async function onIngestPdf() {
    if (!uploadPdf) return
    setIngestError(null)
    setIngestSuccess(null)
    setIngestBusy(true)
    try {
      const res = await ingestPdf({ subject, unit: unit || undefined, topic: topic || undefined, file: uploadPdf })
      setIngestSuccess(res)
      setUploadPdf(null)
      await refreshSubjects()
    } catch (e: any) {
      setIngestError(e?.message || String(e))
    } finally {
      setIngestBusy(false)
    }
  }

  async function onIngestImage() {
    if (!uploadImg) return
    setIngestError(null)
    setIngestSuccess(null)
    setIngestBusy(true)
    try {
      const res = await ingestImage({
        subject,
        unit: unit || undefined,
        topic: topic || undefined,
        kind: imgKind,
        file: uploadImg
      })
      setIngestSuccess(res)
      setUploadImg(null)
      await refreshSubjects()
    } catch (e: any) {
      setIngestError(e?.message || String(e))
    } finally {
      setIngestBusy(false)
    }
  }

  async function onIngestNotes() {
    if (!notes.trim()) return
    setIngestError(null)
    setIngestSuccess(null)
    setIngestBusy(true)
    try {
      const res = await ingestText({
        subject,
        unit: unit || undefined,
        topic: topic || undefined,
        text: notes,
        source_name: notesSource.trim() || 'typed-notes'
      })
      setIngestSuccess(res)
      setNotes('')
      await refreshSubjects()
    } catch (e: any) {
      setIngestError(e?.message || String(e))
    } finally {
      setIngestBusy(false)
    }
  }

  async function onAskStream(overrideQuestion?: string) {
    const q = (overrideQuestion ?? question).trim()
    if (subject.trim().length < 2 || q.length < 2 || chatBusy) return
    setChatError(null)
    setMobilePane('chat')
    if (!overrideQuestion) setQuestion('')

    streamStopRef.current?.()
    setMessages((m) => [...m, { role: 'user', text: q }, { role: 'assistant', text: '' }])
    setChatBusy(true)

    try {
      const stop = chatStream({
        subject: subject.trim(),
        question: q,
        mode,
        top_k: topK,
        onToken: (t) => {
          setMessages((prev) => {
            if (prev.length === 0) return prev
            const next = [...prev]
            const last = next[next.length - 1]
            if (!last || last.role !== 'assistant') return prev
            // Immutable update avoids double-appending under React.StrictMode
            next[next.length - 1] = { ...last, text: last.text + t }
            return next
          })
        },
        onDone: (json) => {
          try {
            const chunks = JSON.parse(json) as ChunkRef[]
            setMessages((prev) => {
              if (prev.length === 0) return prev
              const next = [...prev]
              const last = next[next.length - 1]
              if (last && last.role === 'assistant') {
                next[next.length - 1] = { ...last, chunks }
              }
              return next
            })
          } catch {
            // ignore parse errors
          }
          streamStopRef.current = null
          setChatBusy(false)
        },
        onError: () => {
          streamStopRef.current = null
          setChatBusy(false)
          setChatError('Streaming error. Check that the backend is running and GEMINI_API_KEY is valid.')
        }
      })
      streamStopRef.current = stop
    } catch (e: any) {
      streamStopRef.current = null
      setChatBusy(false)
      setChatError(e?.message || String(e))
    }
  }

  async function onAskOnce() {
    if (!canAsk) return
    setChatError(null)
    setMobilePane('chat')
    const q = question.trim()
    setQuestion('')
    setChatBusy(true)
    setMessages((m) => [...m, { role: 'user', text: q }])

    try {
      const res = await chatOnce({ subject: subject.trim(), question: q, mode, top_k: topK })
      setMessages((m) => [...m, { role: 'assistant', text: res.answer, chunks: res.chunks_used }])
    } catch (e: any) {
      setChatError(e?.message || String(e))
    } finally {
      setChatBusy(false)
    }
  }

  async function copyAnswer(text: string, idx: number) {
    try {
      await navigator.clipboard.writeText(text)
      setCopiedIdx(idx)
      setTimeout(() => setCopiedIdx((cur) => (cur === idx ? null : cur)), 1600)
    } catch {
      // clipboard unavailable
    }
  }

  const activeModeLabel = ANSWER_MODES.find((m) => m.value === mode)?.label ?? mode

  return (
    <div className="tech-bg relative min-h-screen text-slate-100">
      <div className="tech-grid pointer-events-none fixed inset-0 z-0" />

      <div className="relative z-10 mx-auto flex min-h-screen max-w-7xl flex-col px-3 py-3 sm:px-6 lg:h-screen lg:overflow-hidden lg:py-4">
        {/* Header */}
        <header className="glass-panel mb-3 shrink-0 rounded-2xl px-4 py-3 sm:px-5">
          <div className="flex flex-col gap-2.5 sm:flex-row sm:items-center sm:justify-between">
            <div className="flex items-center gap-3">
              <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-gradient-to-br from-cyan-400/25 via-sky-500/20 to-violet-500/25 border border-cyan-400/30 shadow-lg shadow-cyan-500/10">
                <svg className="h-5 w-5 text-cyan-300" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.8}>
                  <path strokeLinecap="round" strokeLinejoin="round" d="M12 6.253v13m0-13C10.832 5.477 9.246 5 7.5 5S4.168 5.477 3 6.253v13C4.168 18.477 5.754 18 7.5 18s3.332.477 4.5 1.253m0-13C13.168 5.477 14.754 5 16.5 5c1.747 0 3.332.477 4.5 1.253v13C19.832 18.477 18.247 18 16.5 18c-1.746 0-3.332.477-4.5 1.253" />
                </svg>
              </div>
              <div>
                <div className="flex flex-wrap items-center gap-2">
                  <h1 className="bg-gradient-to-r from-cyan-200 via-white to-violet-200 bg-clip-text text-lg font-bold tracking-tight text-transparent sm:text-xl">
                    B.Tech Multimodal Study RAG Assistant
                  </h1>
                  <span className="rounded-full border border-cyan-400/25 bg-cyan-400/10 px-2 py-0.5 text-[10px] font-medium text-cyan-200">
                    Gemini RAG
                  </span>
                </div>
                <p className="hidden text-xs text-slate-400 sm:block">
                  Index PDFs, handwritten notes &amp; diagrams — generate structured university exam answers with citations.
                </p>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <div
                className="flex items-center gap-2 rounded-xl border border-slate-700/70 bg-slate-900/70 px-3 py-1.5 text-xs"
                title={backendUrl()}
              >
                <span
                  className={`h-2 w-2 rounded-full ${
                    backendOnline === true
                      ? 'bg-emerald-400 shadow-[0_0_8px_rgba(52,211,153,0.8)]'
                      : backendOnline === false
                        ? 'bg-rose-400'
                        : 'bg-amber-400 animate-pulse'
                  }`}
                />
                <span className="text-slate-300">
                  {backendOnline === true ? 'API Online' : backendOnline === false ? 'API Offline' : 'Checking API'}
                </span>
                <span className="hidden font-mono text-[11px] text-slate-500 md:inline">({backendUrl()})</span>
              </div>

              <button
                className="rounded-xl border border-cyan-400/25 bg-cyan-500/10 px-3 py-1.5 text-xs font-medium text-cyan-200 transition hover:bg-cyan-500/20 disabled:opacity-50"
                onClick={() => refreshSubjects().catch(() => {})}
                disabled={ingestBusy}
              >
                Sync Subjects
              </button>
            </div>
          </div>

          {/* Mobile / Narrow-Pane Tab Switcher */}
          <div className="mt-3 grid grid-cols-2 gap-1.5 rounded-xl border border-slate-800 bg-slate-950/75 p-1 lg:hidden">
            <button
              type="button"
              onClick={() => setMobilePane('chat')}
              className={`rounded-lg py-1.5 text-xs font-semibold transition ${
                mobilePane === 'chat'
                  ? 'bg-gradient-to-r from-cyan-500/25 to-violet-500/25 text-white border border-cyan-400/30'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              Study Chat {messages.length > 0 ? `(${messages.length})` : ''}
            </button>
            <button
              type="button"
              onClick={() => setMobilePane('workspace')}
              className={`rounded-lg py-1.5 text-xs font-semibold transition ${
                mobilePane === 'workspace'
                  ? 'bg-gradient-to-r from-cyan-500/25 to-violet-500/25 text-white border border-cyan-400/30'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              Context &amp; Upload
            </button>
          </div>
        </header>

        {/* Main Workspace Grid */}
        <main className="grid min-h-0 flex-1 grid-cols-1 gap-4 lg:grid-cols-12">
          {/* Left Sidebar: Context + Multimodal Ingestion */}
          <aside
            className={`${
              mobilePane === 'workspace' ? 'block' : 'hidden'
            } space-y-4 lg:col-span-4 lg:block lg:min-h-0 lg:overflow-y-auto lg:pr-1`}
          >
            {/* Study Context */}
            <section className="glass-panel rounded-2xl p-4 space-y-3.5">
              <div className="flex items-center justify-between">
                <h2 className="text-xs font-semibold uppercase tracking-wider text-cyan-300">Study Context</h2>
                <span className="text-[11px] text-slate-400">{subjects.length} indexed</span>
              </div>

              <div>
                <label className="text-xs font-medium text-slate-300">Subject</label>
                <div className="mt-1.5 flex gap-2">
                  <input
                    className="min-w-0 flex-1 rounded-xl border border-slate-700/80 bg-slate-900/80 px-3 py-2 text-sm text-white placeholder-slate-500 outline-none transition focus:border-cyan-400/60 focus:ring-2 focus:ring-cyan-400/15"
                    value={subject}
                    onChange={(e) => setSubject(e.target.value)}
                    placeholder="e.g. DBMS, OS, DSA..."
                  />
                  {subjects.length > 0 ? (
                    <select
                      className="max-w-[140px] shrink-0 rounded-xl border border-slate-700/80 bg-slate-900/80 px-2.5 py-2 text-xs text-slate-200 outline-none focus:border-cyan-400/60"
                      value={subjects.includes(subject) ? subject : ''}
                      onChange={(e) => {
                        if (e.target.value) setSubject(e.target.value)
                      }}
                    >
                      <option value="">Indexed...</option>
                      {subjects.map((s) => (
                        <option key={s} value={s}>
                          {s}
                        </option>
                      ))}
                    </select>
                  ) : null}
                </div>

                <div className="mt-2 flex flex-wrap gap-1.5">
                  {allSubjectSuggestions.slice(0, 6).map((s) => (
                    <button
                      key={s}
                      type="button"
                      onClick={() => setSubject(s)}
                      className={`rounded-lg px-2.5 py-1 text-[11px] font-medium transition ${
                        subject === s
                          ? 'border border-cyan-400/50 bg-cyan-400/20 text-cyan-200'
                          : 'border border-slate-700/70 bg-slate-900/60 text-slate-400 hover:border-slate-600 hover:text-slate-200'
                      }`}
                    >
                      {s}
                    </button>
                  ))}
                </div>
              </div>

              <div className="grid grid-cols-2 gap-2.5">
                <div>
                  <label className="text-xs font-medium text-slate-300">Unit (optional)</label>
                  <input
                    className="mt-1 w-full rounded-xl border border-slate-700/80 bg-slate-900/80 px-3 py-1.5 text-sm text-white placeholder-slate-500 outline-none focus:border-cyan-400/60"
                    value={unit}
                    onChange={(e) => setUnit(e.target.value)}
                    placeholder="Unit 3"
                  />
                </div>
                <div>
                  <label className="text-xs font-medium text-slate-300">Topic (optional)</label>
                  <input
                    className="mt-1 w-full rounded-xl border border-slate-700/80 bg-slate-900/80 px-3 py-1.5 text-sm text-white placeholder-slate-500 outline-none focus:border-cyan-400/60"
                    value={topic}
                    onChange={(e) => setTopic(e.target.value)}
                    placeholder="Concurrency"
                  />
                </div>
              </div>

              <div>
                <div className="flex items-center justify-between">
                  <label className="text-xs font-medium text-slate-300">Answer Format</label>
                  <span className="text-[11px] text-violet-300">{activeModeLabel}</span>
                </div>
                <div className="mt-1.5 grid grid-cols-3 gap-1.5 sm:grid-cols-5 lg:grid-cols-3">
                  {ANSWER_MODES.map((m) => (
                    <button
                      key={m.value}
                      type="button"
                      onClick={() => setMode(m.value)}
                      className={`rounded-xl border px-2 py-1.5 text-left transition ${
                        mode === m.value
                          ? 'border-violet-400/60 bg-violet-500/20 text-white shadow-sm shadow-violet-500/20'
                          : 'border-slate-700/70 bg-slate-900/60 text-slate-400 hover:border-slate-600 hover:text-slate-200'
                      }`}
                    >
                      <div className="text-xs font-semibold leading-tight">{m.label}</div>
                      <div className="text-[10px] opacity-75">{m.hint}</div>
                    </button>
                  ))}
                </div>
              </div>

              <div>
                <div className="flex items-center justify-between text-xs">
                  <label className="font-medium text-slate-300">Retrieved Chunks (Top-K)</label>
                  <span className="font-mono text-cyan-300">{topK}</span>
                </div>
                <input
                  type="range"
                  min={2}
                  max={12}
                  value={topK}
                  onChange={(e) => setTopK(Number(e.target.value))}
                  className="mt-1.5 w-full accent-cyan-400"
                />
              </div>
            </section>

            {/* Multimodal Ingest Panel */}
            <section className="glass-panel rounded-2xl p-4 space-y-3">
              <div className="flex items-center justify-between">
                <h2 className="text-xs font-semibold uppercase tracking-wider text-violet-300">Knowledge Base Ingest</h2>
              </div>

              <div className="grid grid-cols-3 gap-1.5 rounded-xl bg-slate-950/70 p-1 border border-slate-800">
                {(
                  [
                    { id: 'pdf', label: 'PDF' },
                    { id: 'image', label: 'Image' },
                    { id: 'notes', label: 'Notes' }
                  ] as const
                ).map((t) => (
                  <button
                    key={t.id}
                    type="button"
                    onClick={() => setIngestTab(t.id)}
                    className={`rounded-lg py-1.5 text-xs font-medium transition ${
                      ingestTab === t.id
                        ? 'bg-gradient-to-r from-cyan-500/25 to-violet-500/25 text-white border border-cyan-400/30'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    {t.label}
                  </button>
                ))}
              </div>

              {ingestTab === 'pdf' ? (
                <div className="glass-subpanel rounded-xl p-3 space-y-2.5">
                  <label className="flex cursor-pointer flex-col items-center justify-center rounded-xl border border-dashed border-slate-600/80 bg-slate-900/50 px-3 py-4 text-center transition hover:border-cyan-400/50 hover:bg-slate-900/80">
                    <svg className="mb-1 h-5 w-5 text-cyan-300" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.6}>
                      <path strokeLinecap="round" strokeLinejoin="round" d="M7 16a4 4 0 01-.88-7.903A5 5 0 1115.9 6L16 6a5 5 0 011 9.9M15 13l-3-3m0 0l-3 3m3-3v12" />
                    </svg>
                    <span className="text-xs font-medium text-slate-200 break-all">
                      {uploadPdf ? uploadPdf.name : 'Choose a PDF textbook or lecture slides'}
                    </span>
                    <span className="mt-0.5 text-[11px] text-slate-400">
                      {uploadPdf ? formatBytes(uploadPdf.size) : 'Extracted page-by-page with citations'}
                    </span>
                    <input
                      type="file"
                      accept="application/pdf"
                      onChange={(e) => setUploadPdf(e.target.files?.[0] || null)}
                      className="hidden"
                    />
                  </label>

                  <button
                    className="w-full rounded-xl bg-gradient-to-r from-cyan-500 to-sky-500 px-3 py-2 text-xs font-semibold text-slate-950 shadow-lg shadow-cyan-500/20 transition hover:brightness-110 disabled:opacity-40"
                    disabled={!uploadPdf || !subject.trim() || ingestBusy}
                    onClick={() => onIngestPdf()}
                  >
                    {ingestBusy ? 'Indexing PDF...' : 'Upload & Index PDF'}
                  </button>
                </div>
              ) : null}

              {ingestTab === 'image' ? (
                <div className="glass-subpanel rounded-xl p-3 space-y-2.5">
                  <div className="grid grid-cols-2 gap-1.5">
                    {(['handwritten', 'diagram'] as const).map((k) => (
                      <button
                        key={k}
                        type="button"
                        onClick={() => setImgKind(k)}
                        className={`rounded-lg border py-1.5 text-xs font-medium capitalize transition ${
                          imgKind === k
                            ? 'border-cyan-400/50 bg-cyan-400/15 text-cyan-200'
                            : 'border-slate-700/70 bg-slate-900/60 text-slate-400'
                        }`}
                      >
                        {k}
                      </button>
                    ))}
                  </div>

                  <label className="flex cursor-pointer flex-col items-center justify-center rounded-xl border border-dashed border-slate-600/80 bg-slate-900/50 px-3 py-4 text-center transition hover:border-violet-400/50 hover:bg-slate-900/80">
                    <span className="text-xs font-medium text-slate-200 break-all">
                      {uploadImg ? uploadImg.name : 'Select handwritten note or diagram'}
                    </span>
                    <span className="mt-0.5 text-[11px] text-slate-400">
                      {uploadImg ? formatBytes(uploadImg.size) : 'PNG, JPG, WEBP via Gemini Vision'}
                    </span>
                    <input
                      type="file"
                      accept="image/*"
                      onChange={(e) => setUploadImg(e.target.files?.[0] || null)}
                      className="hidden"
                    />
                  </label>

                  {imgPreviewUrl ? (
                    <img
                      src={imgPreviewUrl}
                      alt="Selected preview"
                      className="max-h-32 w-full rounded-xl border border-slate-700/70 object-contain bg-slate-950/70"
                    />
                  ) : null}

                  <button
                    className="w-full rounded-xl bg-gradient-to-r from-violet-500 to-cyan-500 px-3 py-2 text-xs font-semibold text-slate-950 shadow-lg shadow-violet-500/20 transition hover:brightness-110 disabled:opacity-40"
                    disabled={!uploadImg || !subject.trim() || ingestBusy}
                    onClick={() => onIngestImage()}
                  >
                    {ingestBusy ? 'Extracting Image...' : 'Extract & Index Image'}
                  </button>
                </div>
              ) : null}

              {ingestTab === 'notes' ? (
                <div className="glass-subpanel rounded-xl p-3 space-y-2.5">
                  <input
                    className="w-full rounded-xl border border-slate-700/80 bg-slate-900/80 px-3 py-1.5 text-xs text-white placeholder-slate-500 outline-none focus:border-cyan-400/60"
                    value={notesSource}
                    onChange={(e) => setNotesSource(e.target.value)}
                    placeholder="Source label (e.g. lecture-04-notes)"
                  />
                  <textarea
                    className="min-h-24 w-full rounded-xl border border-slate-700/80 bg-slate-900/80 p-2.5 text-xs text-slate-100 placeholder-slate-500 outline-none focus:border-cyan-400/60"
                    value={notes}
                    onChange={(e) => setNotes(e.target.value)}
                    placeholder="Paste definitions, derivations, or formulas..."
                  />
                  <button
                    className="w-full rounded-xl bg-gradient-to-r from-cyan-500 to-emerald-400 px-3 py-2 text-xs font-semibold text-slate-950 shadow-lg shadow-cyan-500/20 transition hover:brightness-110 disabled:opacity-40"
                    disabled={!notes.trim() || !subject.trim() || ingestBusy}
                    onClick={() => onIngestNotes()}
                  >
                    {ingestBusy ? 'Embedding Notes...' : 'Ingest Notes'}
                  </button>
                </div>
              ) : null}

              {ingestSuccess ? (
                <div className="rounded-xl border border-emerald-400/30 bg-emerald-500/10 px-3 py-2 text-xs text-emerald-200">
                  Indexed <span className="font-semibold">{ingestSuccess.chunks_added}</span> chunk(s) from{' '}
                  <span className="font-mono">{ingestSuccess.source_name}</span> into{' '}
                  <span className="font-semibold">{ingestSuccess.subject}</span>.
                </div>
              ) : null}

              {ingestError ? (
                <div className="flex items-start justify-between gap-2 rounded-xl border border-rose-400/35 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">
                  <span>{ingestError}</span>
                  <button className="shrink-0 text-rose-300 hover:text-white" onClick={() => setIngestError(null)}>
                    ✕
                  </button>
                </div>
              ) : null}
            </section>
          </aside>

          {/* Right Main Area: Chat */}
          <section
            className={`${
              mobilePane === 'chat' ? 'flex' : 'hidden'
            } glass-panel min-h-[72vh] flex-col rounded-2xl lg:col-span-8 lg:flex lg:min-h-0`}
          >
            <div className="flex shrink-0 flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 px-4 py-3 sm:px-5">
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <span className="font-semibold text-white">Study Chat</span>
                <span className="rounded-md bg-slate-800/90 px-2 py-0.5 font-mono text-[11px] text-cyan-300 border border-slate-700">
                  {subject || 'No subject'}
                </span>
                {unit.trim() ? (
                  <span className="rounded-md bg-slate-800/90 px-2 py-0.5 text-[11px] text-slate-300 border border-slate-700">
                    {unit.trim()}
                  </span>
                ) : null}
                {topic.trim() ? (
                  <span className="rounded-md bg-slate-800/90 px-2 py-0.5 text-[11px] text-slate-300 border border-slate-700">
                    {topic.trim()}
                  </span>
                ) : null}
                <span className="rounded-md bg-violet-500/15 px-2 py-0.5 text-[11px] text-violet-200 border border-violet-400/25">
                  {activeModeLabel}
                </span>
              </div>

              {messages.length > 0 ? (
                <button
                  type="button"
                  onClick={() => setMessages([])}
                  disabled={chatBusy}
                  className="rounded-lg border border-slate-700/80 bg-slate-900/70 px-2.5 py-1 text-[11px] text-slate-300 transition hover:border-slate-500 hover:text-white disabled:opacity-40"
                >
                  Clear chat
                </button>
              ) : null}
            </div>

            <div ref={chatScrollRef} className="min-h-0 flex-1 space-y-4 overflow-y-auto p-4 sm:p-5">
              {messages.length === 0 ? (
                <div className="flex h-full flex-col items-center justify-center py-8 text-center">
                  <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-2xl border border-cyan-400/25 bg-cyan-500/10 text-cyan-300">
                    <svg className="h-6 w-6" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.7}>
                      <path strokeLinecap="round" strokeLinejoin="round" d="M8 10h.01M12 10h.01M16 10h.01M9 16H5a2 2 0 01-2-2V6a2 2 0 012-2h14a2 2 0 012 2v8a2 2 0 01-2 2h-5l-5 5v-5z" />
                    </svg>
                  </div>
                  <h3 className="text-base font-semibold text-white">Ready to study {subject || 'your subject'}</h3>
                  <p className="mt-1 max-w-md text-xs text-slate-400">
                    Ask a question below for structured exam-ready answers + quiz practice, or upload PDFs, notes, and diagrams in{' '}
                    <button
                      type="button"
                      onClick={() => setMobilePane('workspace')}
                      className="text-cyan-300 underline decoration-cyan-400/40 underline-offset-2 lg:no-underline"
                    >
                      Context &amp; Upload
                    </button>
                    .
                  </p>

                  <div className="mt-5 flex flex-wrap justify-center gap-2">
                    {STARTER_PROMPTS.map((p) => (
                      <button
                        key={p}
                        type="button"
                        disabled={chatBusy || subject.trim().length < 2}
                        onClick={() => onAskStream(p)}
                        className="rounded-xl border border-slate-700/80 bg-slate-900/70 px-3 py-2 text-xs text-slate-300 transition hover:border-cyan-400/50 hover:bg-slate-800/80 hover:text-white disabled:opacity-40"
                      >
                        {p}
                      </button>
                    ))}
                  </div>
                </div>
              ) : null}

              {messages.map((m, idx) => (
                <div key={idx} className={m.role === 'user' ? 'flex justify-end' : 'flex justify-start'}>
                  {m.role === 'user' ? (
                    <div className="max-w-[85%] rounded-2xl rounded-br-sm bg-gradient-to-br from-cyan-500/25 to-violet-500/25 border border-cyan-400/30 px-4 py-2.5 text-sm text-white shadow-md">
                      {m.text}
                    </div>
                  ) : (
                    <div className="w-full max-w-[95%] rounded-2xl rounded-bl-sm border border-slate-700/70 bg-slate-900/75 px-4 py-3.5 shadow-lg">
                      <div className="mb-2 flex items-center justify-between border-b border-slate-800/80 pb-1.5">
                        <span className="text-[11px] font-semibold uppercase tracking-wider text-cyan-300">
                          Professor AI
                        </span>
                        {m.text ? (
                          <button
                            type="button"
                            onClick={() => copyAnswer(m.text, idx)}
                            className="text-[11px] text-slate-400 transition hover:text-cyan-200"
                          >
                            {copiedIdx === idx ? 'Copied!' : 'Copy'}
                          </button>
                        ) : null}
                      </div>

                      {m.text ? (
                        <FormattedMessage text={m.text} />
                      ) : (
                        <div className="flex items-center gap-2 text-xs text-slate-400">
                          <span className="h-2 w-2 rounded-full bg-cyan-400 animate-ping" />
                          Retrieving context &amp; generating exam answer...
                        </div>
                      )}

                      {m.chunks && m.chunks.length > 0 ? (
                        <div className="mt-3 flex flex-wrap items-center gap-1.5 border-t border-slate-800/80 pt-2.5">
                          <span className="text-[11px] font-medium text-slate-400 mr-1">Sources:</span>
                          {dedupeChunkRefs(m.chunks).map(({ ref: c, count }, i) => (
                            <span
                              key={i}
                              className="rounded-lg border border-cyan-400/20 bg-cyan-500/10 px-2 py-0.5 text-[11px] font-mono text-cyan-200"
                            >
                              {c.source_name}
                              {c.page ? ` p.${c.page}` : ''}
                              {count > 1 ? ` ×${count}` : ''}
                            </span>
                          ))}
                        </div>
                      ) : null}
                    </div>
                  )}
                </div>
              ))}
            </div>

            {/* Composer */}
            <div className="shrink-0 border-t border-slate-800/80 p-3.5 sm:p-4">
              {chatError ? (
                <div className="mb-2.5 flex items-start justify-between gap-2 rounded-xl border border-rose-400/35 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">
                  <span>{chatError}</span>
                  <button className="shrink-0 text-rose-300 hover:text-white" onClick={() => setChatError(null)}>
                    ✕
                  </button>
                </div>
              ) : null}

              <div className="flex flex-col gap-2 sm:flex-row">
                <input
                  className="min-w-0 flex-1 rounded-xl border border-slate-700/80 bg-slate-900/90 px-3.5 py-2.5 text-sm text-white placeholder-slate-500 outline-none transition focus:border-cyan-400/60 focus:ring-2 focus:ring-cyan-400/15"
                  value={question}
                  onChange={(e) => setQuestion(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' && !e.shiftKey) {
                      e.preventDefault()
                      onAskStream().catch(() => {})
                    }
                  }}
                  placeholder={`Ask a ${subject || 'study'} doubt...`}
                  disabled={chatBusy}
                />

                <div className="flex shrink-0 gap-2">
                  <button
                    type="button"
                    className="rounded-xl bg-gradient-to-r from-cyan-400 to-violet-400 px-4 py-2.5 text-xs font-semibold text-slate-950 shadow-lg shadow-cyan-500/20 transition hover:brightness-110 disabled:opacity-40"
                    onClick={() => onAskStream()}
                    disabled={!canAsk}
                  >
                    {chatBusy ? 'Generating...' : 'Ask (Stream)'}
                  </button>
                  <button
                    type="button"
                    className="rounded-xl border border-slate-700 bg-slate-900/80 px-3.5 py-2.5 text-xs font-medium text-slate-200 transition hover:border-slate-500 hover:text-white disabled:opacity-40"
                    onClick={() => onAskOnce()}
                    disabled={!canAsk}
                  >
                    Ask
                  </button>
                </div>
              </div>

              <div className="mt-2 flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-400">
                <span>Press Enter to stream • Structured exam format + quiz</span>
                {speech.supported ? (
                  <button
                    type="button"
                    className={`whitespace-nowrap rounded-lg border px-2.5 py-1 transition disabled:opacity-40 ${
                      speech.listening
                        ? 'border-rose-400/50 bg-rose-500/15 text-rose-200 animate-pulse'
                        : 'border-slate-700/80 bg-slate-900/70 text-slate-300 hover:border-cyan-400/40'
                    }`}
                    disabled={chatBusy || speech.listening}
                    onClick={() =>
                      speech.start(
                        (t) => setQuestion((q) => (q ? q + ' ' : '') + t),
                        () => setChatError('Voice input error')
                      )
                    }
                  >
                    {speech.listening ? 'Listening...' : 'Voice Input'}
                  </button>
                ) : (
                  <span className="text-slate-500">Voice unsupported in browser</span>
                )}
              </div>
            </div>
          </section>
        </main>
      </div>
    </div>
  )
}
