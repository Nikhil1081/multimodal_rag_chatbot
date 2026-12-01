import React from 'react'

function renderInline(text: string): React.ReactNode[] {
  const parts = text.split(/(`[^`]+`|\*\*[^*]+\*\*)/g)
  return parts.map((part, idx) => {
    if (part.startsWith('`') && part.endsWith('`') && part.length >= 2) {
      return (
        <code
          key={idx}
          className="rounded bg-slate-800/90 px-1.5 py-0.5 text-[0.85em] font-mono text-cyan-300 border border-cyan-500/20"
        >
          {part.slice(1, -1)}
        </code>
      )
    }
    if (part.startsWith('**') && part.endsWith('**') && part.length >= 4) {
      return (
        <strong key={idx} className="font-semibold text-white">
          {part.slice(2, -2)}
        </strong>
      )
    }
    return <React.Fragment key={idx}>{part}</React.Fragment>
  })
}

export function FormattedMessage({ text }: { text: string }) {
  const segments = text.split(/(```[\s\S]*?```)/g)

  return (
    <div className="space-y-2 text-sm leading-relaxed text-slate-200">
      {segments.map((seg, segIdx) => {
        if (seg.startsWith('```') && seg.endsWith('```')) {
          const inner = seg.slice(3, -3)
          const firstNewline = inner.indexOf('\n')
          const lang = firstNewline >= 0 ? inner.slice(0, firstNewline).trim() : ''
          const code = firstNewline >= 0 ? inner.slice(firstNewline + 1) : inner
          return (
            <div key={segIdx} className="overflow-hidden rounded-xl border border-slate-700/70 bg-slate-950/90">
              {lang ? (
                <div className="border-b border-slate-800 bg-slate-900/80 px-3 py-1 text-[11px] font-mono uppercase tracking-wider text-cyan-300">
                  {lang}
                </div>
              ) : null}
              <pre className="overflow-x-auto p-3 text-xs font-mono text-slate-200">{code}</pre>
            </div>
          )
        }

        const lines = seg.split('\n')
        return (
          <div key={segIdx} className="space-y-1.5">
            {lines.map((line, i) => {
              const trimmed = line.trim()
              if (!trimmed) return <div key={i} className="h-1" />

              if (trimmed.startsWith('### ')) {
                return (
                  <h4 key={i} className="pt-1 text-sm font-semibold text-cyan-300">
                    {renderInline(trimmed.slice(4))}
                  </h4>
                )
              }
              if (trimmed.startsWith('## ')) {
                return (
                  <h3 key={i} className="pt-1.5 text-[15px] font-semibold text-cyan-200">
                    {renderInline(trimmed.slice(3))}
                  </h3>
                )
              }
              if (trimmed.startsWith('# ')) {
                return (
                  <h2 key={i} className="pt-1.5 text-base font-bold text-white">
                    {renderInline(trimmed.slice(2))}
                  </h2>
                )
              }
              if (/^[-*]\s+/.test(trimmed)) {
                return (
                  <div key={i} className="flex gap-2 pl-1">
                    <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-cyan-400" />
                    <span>{renderInline(trimmed.replace(/^[-*]\s+/, ''))}</span>
                  </div>
                )
              }
              if (/^\d+[.)]\s+/.test(trimmed)) {
                const match = trimmed.match(/^(\d+[.)])\s+(.*)$/)
                if (match) {
                  return (
                    <div key={i} className="flex gap-2 pl-1">
                      <span className="shrink-0 font-mono text-xs font-semibold text-violet-300 mt-0.5">{match[1]}</span>
                      <span>{renderInline(match[2])}</span>
                    </div>
                  )
                }
              }
              if (trimmed === '---' || trimmed === '***') {
                return <hr key={i} className="border-slate-700/60 my-2" />
              }

              return <p key={i}>{renderInline(line)}</p>
            })}
          </div>
        )
      })}
    </div>
  )
}
