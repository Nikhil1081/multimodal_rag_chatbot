import React from 'react'
import { MermaidDiagram } from './MermaidDiagram'

function cleanMathSymbols(text: string): string {
  return text.replace(/\$([^$\n]+)\$/g, (_, expr: string) => {
    return expr
      .replace(/\\rightarrow|\\to/g, '→')
      .replace(/\\leftarrow/g, '←')
      .replace(/\\leftrightarrow/g, '↔')
      .replace(/\\Rightarrow/g, '⇒')
      .replace(/\\ge|\\geq/g, '≥')
      .replace(/\\le|\\leq/g, '≤')
      .replace(/\\neq|\\ne/g, '≠')
      .replace(/\\approx/g, '≈')
      .replace(/\\times/g, '×')
      .replace(/\\cdot/g, '·')
      .replace(/\\in/g, '∈')
      .replace(/\\cup/g, '∪')
      .replace(/\\cap/g, '∩')
      .replace(/\\emptyset/g, '∅')
      .trim()
  })
}

function renderInline(text: string, keyPrefix = 'in'): React.ReactNode[] {
  const normalized = cleanMathSymbols(text)
  const tokenRe = /(`[^`]+`|\*\*[^*]+\*\*|\*[^*\n]+\*)/g
  const nodes: React.ReactNode[] = []
  let lastIdx = 0
  let match: RegExpExecArray | null
  let partIdx = 0

  while ((match = tokenRe.exec(normalized)) !== null) {
    if (match.index > lastIdx) {
      nodes.push(normalized.slice(lastIdx, match.index))
    }

    const token = match[0]
    const key = `${keyPrefix}-${partIdx++}`

    if (token.startsWith('`') && token.endsWith('`') && token.length >= 2) {
      nodes.push(
        <code
          key={key}
          className="rounded bg-slate-800/90 px-1.5 py-0.5 text-[0.85em] font-mono text-cyan-300 border border-cyan-500/20"
        >
          {token.slice(1, -1)}
        </code>
      )
    } else if (token.startsWith('**') && token.endsWith('**') && token.length >= 4) {
      nodes.push(
        <strong key={key} className="font-semibold text-white">
          {renderInline(token.slice(2, -2), `${key}-b`)}
        </strong>
      )
    } else if (token.startsWith('*') && token.endsWith('*') && token.length >= 2) {
      nodes.push(
        <em key={key} className="italic text-slate-200">
          {renderInline(token.slice(1, -1), `${key}-i`)}
        </em>
      )
    }

    lastIdx = match.index + token.length
  }

  if (lastIdx < normalized.length) {
    nodes.push(normalized.slice(lastIdx))
  }

  return nodes
}

function parseTableRow(line: string): string[] {
  const trimmed = line.trim()
  const inner = trimmed.replace(/^\|/, '').replace(/\|$/, '')
  return inner.split('|').map((cell) => cell.trim())
}

function isTableSeparator(line: string): boolean {
  const trimmed = line.trim()
  if (!trimmed.includes('|')) return false
  const cells = parseTableRow(trimmed)
  return cells.length > 0 && cells.every((c) => /^:?-{2,}:?$/.test(c))
}

function isTableLine(line: string): boolean {
  const trimmed = line.trim()
  return trimmed.startsWith('|') && trimmed.includes('|', 1)
}

export function FormattedMessage({ text }: { text: string }) {
  const segments = text.split(/(```[\s\S]*?```)/g)

  return (
    <div className="space-y-2 text-sm leading-relaxed text-slate-200 break-words">
      {segments.map((seg, segIdx) => {
        if (seg.startsWith('```') && seg.endsWith('```')) {
          const inner = seg.slice(3, -3)
          const firstNewline = inner.indexOf('\n')
          const lang = firstNewline >= 0 ? inner.slice(0, firstNewline).trim().toLowerCase() : ''
          const code = firstNewline >= 0 ? inner.slice(firstNewline + 1) : inner

          if (lang === 'mermaid') {
            return <MermaidDiagram key={segIdx} code={code} />
          }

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

        // If a ```mermaid fence is still open during SSE streaming, avoid flashing partial raw syntax
        const openFenceIdx = seg.indexOf('```mermaid')
        const effectiveSeg = openFenceIdx >= 0 ? seg.slice(0, openFenceIdx) : seg
        const hasStreamingDiagram = openFenceIdx >= 0

        const lines = effectiveSeg.split('\n')
        const blocks: React.ReactNode[] = []

        for (let i = 0; i < lines.length; i++) {
          const line = lines[i]
          const trimmed = line.trim()

          if (
            i + 1 < lines.length &&
            isTableLine(line) &&
            isTableSeparator(lines[i + 1])
          ) {
            const headers = parseTableRow(line)
            const rows: string[][] = []
            i += 2
            while (i < lines.length && isTableLine(lines[i]) && !isTableSeparator(lines[i])) {
              rows.push(parseTableRow(lines[i]))
              i++
            }
            i -= 1

            blocks.push(
              <div key={`tbl-${segIdx}-${i}`} className="my-2 overflow-x-auto rounded-xl border border-slate-700/70 bg-slate-950/60">
                <table className="min-w-full border-collapse text-left text-xs">
                  <thead className="bg-slate-900/90 text-cyan-200">
                    <tr>
                      {headers.map((h, hi) => (
                        <th key={hi} className="border-b border-slate-700/70 px-3 py-2 font-semibold whitespace-nowrap">
                          {renderInline(h, `th-${segIdx}-${i}-${hi}`)}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/80">
                    {rows.map((row, ri) => (
                      <tr key={ri} className="hover:bg-slate-800/30">
                        {headers.map((_, ci) => (
                          <td key={ci} className="px-3 py-2 text-slate-200 align-top">
                            {renderInline(row[ci] ?? '', `td-${segIdx}-${i}-${ri}-${ci}`)}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )
            continue
          }

          if (!trimmed) {
            blocks.push(<div key={`sp-${segIdx}-${i}`} className="h-1" />)
            continue
          }

          if (trimmed.startsWith('#### ')) {
            blocks.push(
              <h5 key={`h5-${segIdx}-${i}`} className="pt-1 text-xs font-semibold uppercase tracking-wide text-violet-300">
                {renderInline(trimmed.slice(5), `h5-${segIdx}-${i}`)}
              </h5>
            )
            continue
          }

          if (trimmed.startsWith('### ')) {
            blocks.push(
              <h4 key={`h4-${segIdx}-${i}`} className="pt-1.5 text-sm font-semibold text-cyan-300">
                {renderInline(trimmed.slice(4), `h4-${segIdx}-${i}`)}
              </h4>
            )
            continue
          }

          if (trimmed.startsWith('## ')) {
            blocks.push(
              <h3 key={`h3-${segIdx}-${i}`} className="pt-2 text-[15px] font-semibold text-cyan-200">
                {renderInline(trimmed.slice(3), `h3-${segIdx}-${i}`)}
              </h3>
            )
            continue
          }

          if (trimmed.startsWith('# ')) {
            blocks.push(
              <h2 key={`h2-${segIdx}-${i}`} className="pt-2 text-base font-bold text-white">
                {renderInline(trimmed.slice(2), `h2-${segIdx}-${i}`)}
              </h2>
            )
            continue
          }

          if (/^[-*]\s+/.test(trimmed)) {
            blocks.push(
              <div key={`ul-${segIdx}-${i}`} className="flex gap-2 pl-1">
                <span className="mt-2 h-1.5 w-1.5 shrink-0 rounded-full bg-cyan-400" />
                <span>{renderInline(trimmed.replace(/^[-*]\s+/, ''), `ul-${segIdx}-${i}`)}</span>
              </div>
            )
            continue
          }

          if (/^\d+[.)]\s+/.test(trimmed)) {
            const match = trimmed.match(/^(\d+[.)])\s+(.*)$/)
            if (match) {
              blocks.push(
                <div key={`ol-${segIdx}-${i}`} className="flex gap-2 pl-1">
                  <span className="shrink-0 font-mono text-xs font-semibold text-violet-300 mt-0.5">
                    {match[1]}
                  </span>
                  <span>{renderInline(match[2], `ol-${segIdx}-${i}`)}</span>
                </div>
              )
              continue
            }
          }

          if (trimmed === '---' || trimmed === '***') {
            blocks.push(<hr key={`hr-${segIdx}-${i}`} className="my-2 border-slate-700/60" />)
            continue
          }

          blocks.push(
            <p key={`p-${segIdx}-${i}`}>{renderInline(line, `p-${segIdx}-${i}`)}</p>
          )
        }

        return (
          <div key={segIdx} className="space-y-1.5">
            {blocks}
            {hasStreamingDiagram ? (
              <div className="my-2 flex items-center gap-2 rounded-xl border border-cyan-400/25 bg-slate-950/80 px-3 py-2.5 text-xs text-cyan-300">
                <span className="h-2 w-2 rounded-full bg-cyan-400 animate-ping" />
                Drawing diagram...
              </div>
            ) : null}
          </div>
        )
      })}
    </div>
  )
}
