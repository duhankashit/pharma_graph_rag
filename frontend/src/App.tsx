import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import './App.css'

type SourceReference = {
  source: string
  pages: number[]
  matched_entities: string[]
}

type ChatMessage = {
  id: string
  role: 'user' | 'assistant'
  content: string
  sources?: SourceReference[]
  isError?: boolean
}

const suggestedQuestions = [
  'What information is available about paracetamol?',
  'What indications are connected to amoxicillin?',
  'What dosage forms are listed for morphine?',
  'Which medicines are linked to malaria?',
]

function isSourceReference(value: unknown): value is SourceReference {
  if (typeof value !== 'object' || value === null) return false
  const source = value as Record<string, unknown>
  return (
    typeof source.source === 'string' &&
    Array.isArray(source.pages) &&
    source.pages.every((page) => Number.isInteger(page)) &&
    Array.isArray(source.matched_entities) &&
    source.matched_entities.every((entity) => typeof entity === 'string')
  )
}

function BrandMark({ small = false }: { small?: boolean }) {
  return (
    <span className={`brand-mark${small ? ' brand-mark-small' : ''}`} aria-hidden="true">
      <svg viewBox="0 0 36 36" fill="none">
        <path d="M18 5v26M5 18h26M8.8 8.8l18.4 18.4m0-18.4L8.8 27.2" />
        <circle cx="18" cy="5" r="2.6" />
        <circle cx="31" cy="18" r="2.6" />
        <circle cx="18" cy="31" r="2.6" />
        <circle cx="5" cy="18" r="2.6" />
        <circle cx="18" cy="18" r="3.3" />
      </svg>
    </span>
  )
}

function PlusIcon() {
  return (
    <svg viewBox="0 0 20 20" fill="none" aria-hidden="true">
      <path d="M10 4v12M4 10h12" />
    </svg>
  )
}

function SendIcon() {
  return (
    <svg viewBox="0 0 20 20" fill="none" aria-hidden="true">
      <path d="M10 15V5m0 0L5.5 9.5M10 5l4.5 4.5" />
    </svg>
  )
}

function SparkleIcon() {
  return (
    <svg viewBox="0 0 20 20" fill="none" aria-hidden="true">
      <path d="m10 2 1.7 5.3L17 9l-5.3 1.7L10 16l-1.7-5.3L3 9l5.3-1.7L10 2Z" />
      <path d="m16 13 .8 2.2L19 16l-2.2.8L16 19l-.8-2.2L13 16l2.2-.8L16 13Z" />
    </svg>
  )
}

function ArrowIcon() {
  return (
    <svg viewBox="0 0 20 20" fill="none" aria-hidden="true">
      <path d="M5 8 10 13l5-5" />
    </svg>
  )
}

function App() {
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [draft, setDraft] = useState('')
  const [isSending, setIsSending] = useState(false)
  const endOfMessagesRef = useRef<HTMLDivElement>(null)
  const inputRef = useRef<HTMLTextAreaElement>(null)

  useEffect(() => {
    endOfMessagesRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' })
  }, [messages, isSending])

  useEffect(() => {
    function handleNewChatShortcut(event: globalThis.KeyboardEvent) {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault()
        setMessages([])
        setDraft('')
        inputRef.current?.focus()
      }
    }

    window.addEventListener('keydown', handleNewChatShortcut)
    return () => window.removeEventListener('keydown', handleNewChatShortcut)
  }, [])

  async function sendQuestion(question = draft) {
    const trimmedQuestion = question.trim()
    if (!trimmedQuestion || isSending) return

    setMessages((current) => [
      ...current,
      {
        id: crypto.randomUUID(),
        role: 'user',
        content: trimmedQuestion,
      },
    ])
    setDraft('')
    setIsSending(true)

    try {
      const response = await fetch('/api/query', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: trimmedQuestion, top_k: 5 }),
      })
      const payload: unknown = await response.json()

      if (typeof payload !== 'object' || payload === null) {
        throw new Error('The API returned an invalid response.')
      }

      const result = payload as Record<string, unknown>
      if (!response.ok) {
        const detail =
          typeof result.detail === 'string'
            ? result.detail
            : 'Could not get an answer. Please try again.'
        throw new Error(detail)
      }
      if (typeof result.answer !== 'string') {
        throw new Error('The API response did not include an answer.')
      }

      const sources = Array.isArray(result.sources)
        ? result.sources.filter(isSourceReference)
        : []
      setMessages((current) => [
        ...current,
        {
          id: crypto.randomUUID(),
          role: 'assistant',
          content: result.answer as string,
          sources,
        },
      ])
    } catch (error) {
      setMessages((current) => [
        ...current,
        {
          id: crypto.randomUUID(),
          role: 'assistant',
          content:
            error instanceof Error
              ? error.message
              : 'Something went wrong while contacting the API.',
          isError: true,
        },
      ])
    } finally {
      setIsSending(false)
      inputRef.current?.focus()
    }
  }

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    void sendQuestion()
  }

  function handleInputKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault()
      void sendQuestion()
    }
  }

  function startNewChat() {
    setMessages([])
    setDraft('')
    inputRef.current?.focus()
  }

  return (
    <main className="main-panel">
        <section className="conversation" aria-label="Chat conversation">
          {messages.length === 0 ? (
            <div className="welcome-screen">
              <div className="welcome-mark">
                <BrandMark />
                <span className="welcome-sparkle"><SparkleIcon /></span>
              </div>
              <div className="welcome-eyebrow">
                <SparkleIcon />
                <span>Graph-powered answers</span>
              </div>
              <h1>What would you like to know?</h1>
              <p className="welcome-description">
                Ask about essential medicines, indications, forms, and more.
                Answers are grounded in the WHO Model List.
              </p>
              <div className="suggestion-grid">
                {suggestedQuestions.map((question, index) => (
                  <button
                    className="suggestion-card"
                    key={question}
                    onClick={() => void sendQuestion(question)}
                    type="button"
                    disabled={isSending}
                  >
                    <span className={`suggestion-icon suggestion-icon-${index + 1}`}>
                      {index === 0 ? 'Rx' : index === 1 ? '↗' : index === 2 ? '◫' : '⌕'}
                    </span>
                    <span>{question}</span>
                    <span className="suggestion-arrow">↗</span>
                  </button>
                ))}
              </div>
              <div className="welcome-note">
                <span className="note-line" />
                <span>This chat is temporary · messages clear when refreshed</span>
                <span className="note-line" />
              </div>
            </div>
          ) : (
            <div className="message-list" aria-live="polite">
              {messages.map((message) => (
                <article
                  className={`message message-${message.role}${message.isError ? ' message-error' : ''}`}
                  key={message.id}
                >
                  {message.role === 'assistant' && (
                    <div className="assistant-avatar">
                      <BrandMark small />
                    </div>
                  )}
                  <div className="message-body">
                    {message.role === 'assistant' && (
                      <div className="message-author">
                        PharmaGraph <span>·</span> WHO EML
                      </div>
                    )}
                    <div className="message-content">
                      {message.role === 'assistant' ? (
                        <ReactMarkdown remarkPlugins={[remarkGfm]}>
                          {message.content}
                        </ReactMarkdown>
                      ) : (
                        <p>{message.content}</p>
                      )}
                    </div>
                    {message.sources && message.sources.length > 0 && (
                      <details className="source-details">
                        <summary>
                          <span className="source-summary-icon">↗</span>
                          <span>
                            {message.sources.length === 1
                              ? '1 source'
                              : `${message.sources.length} sources`}
                          </span>
                          <ArrowIcon />
                        </summary>
                        <div className="source-list">
                          {message.sources.map((source) => (
                            <div
                              className="source-item"
                              key={`${message.id}-${source.source}`}
                            >
                              <div className="source-file">
                                <span className="source-file-icon">PDF</span>
                                <span>{source.source}</span>
                              </div>
                              {source.pages.length > 0 && (
                                <div className="source-pages">
                                  Pages {source.pages.join(', ')}
                                </div>
                              )}
                              {source.matched_entities.length > 0 && (
                                <div className="source-entities">
                                  {source.matched_entities.map((entity) => (
                                    <span className="entity-chip" key={entity}>
                                      {entity}
                                    </span>
                                  ))}
                                </div>
                              )}
                            </div>
                          ))}
                        </div>
                      </details>
                    )}
                  </div>
                </article>
              ))}
              {isSending && (
                <article className="message message-assistant">
                  <div className="assistant-avatar">
                    <BrandMark small />
                  </div>
                  <div className="message-body">
                    <div className="message-author">PharmaGraph <span>·</span> WHO EML</div>
                    <div className="thinking-indicator" aria-label="Generating answer">
                      <span />
                      <span />
                      <span />
                    </div>
                  </div>
                </article>
              )}
              <div ref={endOfMessagesRef} />
            </div>
          )}
        </section>

        <div className="composer-area">
          <form className="composer" onSubmit={handleSubmit}>
            <textarea
              aria-label="Ask about essential medicines"
              autoComplete="off"
              maxLength={1_000}
              onChange={(event) => setDraft(event.target.value)}
              onKeyDown={handleInputKeyDown}
              placeholder="Ask anything about essential medicines..."
              ref={inputRef}
              rows={1}
              value={draft}
            />
            <div className="composer-toolbar">
              <span className="composer-hint">
                <span className="hint-dot" />
                Grounded in the WHO Model List
              </span>
              <div className="composer-actions">
                {messages.length > 0 && (
                  <button
                    className="reset-chat-button"
                    disabled={isSending}
                    onClick={startNewChat}
                    type="button"
                  >
                    <PlusIcon />
                    <span>New chat</span>
                  </button>
                )}
                <span className="keyboard-hint">Shift + Enter for a new line</span>
                <button
                  aria-label="Send message"
                  className="send-button"
                  disabled={!draft.trim() || isSending}
                  type="submit"
                >
                  <SendIcon />
                </button>
              </div>
            </div>
          </form>
          <p className="disclaimer">
            This chat isn’t saved. AI-generated responses can be inaccurate; verify important information with the source document.
          </p>
        </div>
    </main>
  )
}

export default App
