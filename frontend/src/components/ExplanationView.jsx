import 'katex/dist/katex.min.css'
import ReactMarkdown from 'react-markdown'
import rehypeKatex from 'rehype-katex'
import remarkGfm from 'remark-gfm'
import remarkMath from 'remark-math'

const MARKDOWN_COMPONENTS = {
  h1: ({ children }) => (
    <h3 className="mt-7 mb-2 text-lg font-semibold text-zinc-900">{children}</h3>
  ),
  h2: ({ children }) => (
    <h3 className="mt-7 mb-2 text-lg font-semibold text-zinc-900">{children}</h3>
  ),
  h3: ({ children }) => (
    <h3 className="mt-6 mb-2 text-base font-semibold text-zinc-900">{children}</h3>
  ),
  h4: ({ children }) => (
    <h4 className="mt-5 mb-1.5 text-sm font-semibold text-zinc-900">{children}</h4>
  ),
  p: ({ children }) => (
    <p className="my-3 text-[15px] leading-7 text-zinc-700">{children}</p>
  ),
  ul: ({ children }) => (
    <ul className="my-3 list-disc space-y-1.5 pl-6 text-[15px] leading-7 text-zinc-700">
      {children}
    </ul>
  ),
  ol: ({ children }) => (
    <ol className="my-3 list-decimal space-y-1.5 pl-6 text-[15px] leading-7 text-zinc-700">
      {children}
    </ol>
  ),
  li: ({ children }) => <li className="pl-0.5">{children}</li>,
  strong: ({ children }) => <strong className="font-semibold text-zinc-900">{children}</strong>,
  hr: () => <hr className="my-6 border-zinc-200" />,
  blockquote: ({ children }) => (
    <blockquote className="my-4 border-l-2 border-zinc-300 pl-4 text-zinc-600">
      {children}
    </blockquote>
  ),
  pre: ({ children }) => (
    <pre className="my-4 overflow-x-auto rounded-md border border-zinc-200 bg-zinc-50 p-4 text-[13px] leading-6 text-zinc-800">
      {children}
    </pre>
  ),
  code: ({ className, children, ...props }) => {
    const isBlock = Boolean(className && className.includes('language-'))
    if (isBlock) {
      return (
        <code className={`font-mono text-[13px] text-zinc-800 ${className}`} {...props}>
          {children}
        </code>
      )
    }
    return (
      <code
        className="rounded bg-zinc-100 px-1.5 py-0.5 font-mono text-[0.9em] text-zinc-800"
        {...props}
      >
        {children}
      </code>
    )
  },
  table: ({ children }) => (
    <div className="my-4 overflow-x-auto">
      <table className="w-full border-collapse text-left text-sm text-zinc-700">
        {children}
      </table>
    </div>
  ),
  th: ({ children }) => (
    <th className="border-b border-zinc-300 px-3 py-2 font-semibold text-zinc-900">
      {children}
    </th>
  ),
  td: ({ children }) => (
    <td className="border-b border-zinc-200 px-3 py-2 align-top">{children}</td>
  ),
}

export default function ExplanationView({ text }) {
  if (!text) return null

  return (
    <div className="max-w-none overflow-x-hidden">
      <ReactMarkdown
        remarkPlugins={[remarkGfm, remarkMath]}
        rehypePlugins={[rehypeKatex]}
        components={MARKDOWN_COMPONENTS}
      >
        {text}
      </ReactMarkdown>
    </div>
  )
}
