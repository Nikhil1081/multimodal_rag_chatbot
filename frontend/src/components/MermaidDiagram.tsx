import React, { useEffect, useId, useState } from 'react'
import mermaid from 'mermaid'

let mermaidInitialized = false

function ensureMermaidInit() {
  if (mermaidInitialized) return
  mermaid.initialize({
    startOnLoad: false,
    securityLevel: 'strict',
    theme: 'dark',
    themeVariables: {
      darkMode: true,
      background: '#070b14',
      primaryColor: '#0f172a',
      primaryTextColor: '#e2e8f0',
      primaryBorderColor: '#22d3ee',
      lineColor: '#38bdf8',
      secondaryColor: '#1e1b4b',
      tertiaryColor: '#0b1220',
      fontFamily: 'Inter, ui-sans-serif, system-ui, sans-serif'
    },
    flowchart: {
      curve: 'basis',
      htmlLabels: false
    }
  })
  mermaidInitialized = true
}

export function MermaidDiagram({ code }: { code: string }) {
  const rawId = useId()
  const renderId = `mmd-${rawId.replace(/[^a-zA-Z0-9_-]/g, '')}`
  const [svg, setSvg] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [showSource, setShowSource] = useState(false)

  useEffect(() => {
    let cancelled = false
    const trimmed = code.trim()
    if (!trimmed) return

    ensureMermaidInit()

    mermaid
      .render(renderId, trimmed)
      .then((result) => {
        if (!cancelled) {
          setSvg(result.svg)
          setError(null)
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setSvg(null)
          setError(err?.message || 'Unable to render diagram')
        }
      })

    return () => {
      cancelled = true
    }
  }, [code, renderId])

  return (
    <div className="my-2 overflow-hidden rounded-xl border border-cyan-400/25 bg-slate-950/90">
      <div className="flex items-center justify-between border-b border-slate-800 bg-slate-900/80 px-3 py-1.5">
        <span className="text-[11px] font-mono uppercase tracking-wider text-cyan-300">Diagram</span>
        <button
          type="button"
          onClick={() => setShowSource((s) => !s)}
          className="text-[11px] text-slate-400 transition hover:text-cyan-200"
        >
          {showSource ? 'View Diagram' : 'View Source'}
        </button>
      </div>

      {showSource || error ? (
        <div className="p-3">
          {error ? (
            <div className="mb-2 text-[11px] text-amber-300">
              Diagram syntax fallback ({error})
            </div>
          ) : null}
          <pre className="overflow-x-auto text-xs font-mono text-slate-300">{code}</pre>
        </div>
      ) : svg ? (
        <div
          className="overflow-x-auto p-4 flex justify-center [&_svg]:max-w-full [&_svg]:h-auto"
          dangerouslySetInnerHTML={{ __html: svg }}
        />
      ) : (
        <div className="p-4 text-xs text-slate-400">Rendering diagram...</div>
      )}
    </div>
  )
}
