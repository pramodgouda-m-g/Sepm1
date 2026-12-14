import { useEffect, useRef, useState } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import {
  AlertCircle,
  ArrowUp,
  BookOpen,
  Check,
  ChevronDown,
  ChevronUp,
  Copy,
  FileText,
  GraduationCap,
  Menu,
  Moon,
  Plus,
  RefreshCw,
  SquarePen,
  Sun,
  Trash2,
  X,
} from 'lucide-react';
import { Bcs501PyqItem, ChatMessage, ConversationDetail, ConversationSummary, ExamWeightage } from '../types';
import { MermaidDiagram } from './MermaidDiagram';

const VTU_WEIGHTAGE_OPTIONS: ReadonlyArray<{
  value: ExamWeightage;
  label: string;
  subtitle: string;
  badge: string;
}> = [
  { value: 'academic', label: 'Auto (VTU)', subtitle: 'Simple & easy answers', badge: '' },
  { value: '2_marks', label: '2 Marks', subtitle: 'Short Definitions', badge: 'VTU 2-Mark · Short Definition' },
  { value: '5_marks', label: '5 Marks', subtitle: 'Structured Points', badge: 'VTU 5-Mark · Structured Points' },
  { value: '10_marks', label: '10 Marks', subtitle: 'Detailed Essays + Diagrams', badge: 'VTU 10-Mark · Detailed Essay' },
];

const WEIGHTAGE_BADGE_MAP: Record<string, string> = {
  ...Object.fromEntries(VTU_WEIGHTAGE_OPTIONS.filter(o => o.badge).map(o => [o.value, o.badge])),
  only_diagram: 'Diagram Only',
};

function readInitialWeightage(): ExamWeightage {
  if (typeof window === 'undefined') return 'academic';
  const saved = window.localStorage.getItem('sepm_exam_weightage');
  if (saved === '2_marks' || saved === '5_marks' || saved === '10_marks' || saved === 'academic') {
    return saved;
  }
  return 'academic';
}

interface ChatWorkspaceProps {
  isDark: boolean;
  onToggleTheme: () => void;
}

function createClientConvId(): string {
  if (typeof crypto !== 'undefined' && crypto.randomUUID) {
    return `conv-${crypto.randomUUID().slice(0, 12)}`;
  }
  return `conv-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
}

export function ChatWorkspace({ isDark, onToggleTheme }: ChatWorkspaceProps) {
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [activeConvId, setActiveConvId] = useState<string>(() => createClientConvId());
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState<string>('');
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [regeneratingMsgId, setRegeneratingMsgId] = useState<string | null>(null);
  const [errorState, setErrorState] = useState<{
    message: string;
    retryText?: string;
    retryMessageId?: string;
  } | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [expandedSources, setExpandedSources] = useState<Record<string, boolean>>({});
  const [sidebarOpen, setSidebarOpen] = useState<boolean>(() => {
    if (typeof window !== 'undefined') {
      return window.innerWidth >= 1024;
    }
    return false;
  });
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [examWeightage, setExamWeightage] = useState<ExamWeightage>(readInitialWeightage);
  const [pyqs, setPyqs] = useState<Bcs501PyqItem[]>([]);
  const [pyqModuleFilter, setPyqModuleFilter] = useState<number>(0);
  const [pyqDrawerOpen, setPyqDrawerOpen] = useState<boolean>(false);

  useEffect(() => {
    if (typeof window !== 'undefined') {
      window.localStorage.setItem('sepm_exam_weightage', examWeightage);
    }
  }, [examWeightage]);

  const messagesEndRef = useRef<HTMLDivElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  // Load saved conversation summaries and VTU BCS501 PYQs on mount
  useEffect(() => {
    fetch('/api/conversations')
      .then(res => (res.ok ? res.json() : Promise.reject(new Error('Failed to load conversations'))))
      .then(data => {
        if (Array.isArray(data.conversations)) {
          setConversations(data.conversations);
        }
      })
      .catch(err => {
        console.error('Failed to fetch conversation list:', err);
      });

    fetch('/api/pyqs')
      .then(res => (res.ok ? res.json() : Promise.reject(new Error('Failed to load PYQs'))))
      .then(data => {
        if (Array.isArray(data.pyqs)) {
          setPyqs(data.pyqs);
        }
      })
      .catch(err => {
        console.error('Failed to fetch VTU BCS501 PYQs:', err);
      });
  }, []);

  // Scroll to bottom when messages or loading state change
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, isLoading]);

  // Auto-resize multiline textarea up to 160px
  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = `${Math.min(el.scrollHeight, 160)}px`;
  }, [input]);

  async function submitQuestion(rawText: string, overrideFormat?: ExamWeightage) {
    const trimmed = rawText.trim();
    if (!trimmed || isLoading || regeneratingMsgId) return;
    const effectiveFormat = overrideFormat ?? examWeightage;

    setErrorState(null);

    const tempUserId = `temp-u-${Date.now()}`;
    const optimisticUser: ChatMessage = {
      id: tempUserId,
      sender: 'user',
      text: trimmed,
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
    };

    setMessages(prev => [...prev, optimisticUser]);
    setInput('');
    setIsLoading(true);

    try {
      const response = await fetch(`/api/conversations/${encodeURIComponent(activeConvId)}/messages`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          message: trimmed,
          moduleFilter: 0,
          answerFormat: effectiveFormat,
        }),
      });

      const data = await response.json().catch(() => ({}));
      if (!response.ok) {
        throw new Error(data?.error || `Request failed (${response.status})`);
      }

      if (data.conversation) {
        const conv = data.conversation as ConversationDetail;
        setActiveConvId(conv.id);
        setMessages(conv.messages);
      }
      if (Array.isArray(data.conversations)) {
        setConversations(data.conversations);
      }
    } catch (err: any) {
      setMessages(prev => prev.filter(m => m.id !== tempUserId));
      setInput(trimmed);
      setErrorState({
        message: err?.message || 'Unable to generate response. Please try again.',
        retryText: trimmed,
      });
    } finally {
      setIsLoading(false);
    }
  }

  async function handleRegenerate(assistantMessageId: string) {
    if (isLoading || regeneratingMsgId) return;
    setErrorState(null);
    setRegeneratingMsgId(assistantMessageId);

    try {
      const response = await fetch(
        `/api/conversations/${encodeURIComponent(activeConvId)}/regenerate`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            messageId: assistantMessageId,
            moduleFilter: 0,
            answerFormat: examWeightage,
          }),
        }
      );

      const data = await response.json().catch(() => ({}));
      if (!response.ok) {
        throw new Error(data?.error || `Regenerate failed (${response.status})`);
      }

      if (data.conversation) {
        setMessages(data.conversation.messages);
      }
      if (Array.isArray(data.conversations)) {
        setConversations(data.conversations);
      }
    } catch (err: any) {
      setErrorState({
        message: err?.message || 'Failed to regenerate answer. Please try again.',
        retryMessageId: assistantMessageId,
      });
    } finally {
      setRegeneratingMsgId(null);
    }
  }

  async function handleSelectConversation(convId: string) {
    if (isLoading || regeneratingMsgId) return;
    setErrorState(null);
    setConfirmDeleteId(null);
    try {
      const res = await fetch(`/api/conversations/${encodeURIComponent(convId)}`);
      if (!res.ok) throw new Error('Failed to load conversation');
      const data = await res.json();
      if (data.conversation) {
        setActiveConvId(data.conversation.id);
        setMessages(Array.isArray(data.conversation.messages) ? data.conversation.messages : []);
        if (typeof window !== 'undefined' && window.innerWidth < 1024) {
          setSidebarOpen(false);
        }
      }
    } catch (err: any) {
      setErrorState({ message: err?.message || 'Could not reopen conversation.' });
    }
  }

  function handleNewChat() {
    if (isLoading || regeneratingMsgId) return;
    setActiveConvId(createClientConvId());
    setMessages([]);
    setInput('');
    setErrorState(null);
    setConfirmDeleteId(null);
    if (typeof window !== 'undefined' && window.innerWidth < 1024) {
      setSidebarOpen(false);
    }
    textareaRef.current?.focus();
  }

  async function handleDeleteConversation(convId: string) {
    try {
      const res = await fetch(`/api/conversations/${encodeURIComponent(convId)}`, {
        method: 'DELETE',
      });
      if (!res.ok) throw new Error('Failed to delete conversation');
      const data = await res.json();
      if (Array.isArray(data.conversations)) {
        setConversations(data.conversations);
      } else {
        setConversations(prev => prev.filter(c => c.id !== convId));
      }
      if (convId === activeConvId) {
        setActiveConvId(createClientConvId());
        setMessages([]);
        setInput('');
      }
      setConfirmDeleteId(null);
    } catch (err: any) {
      setErrorState({ message: err?.message || 'Could not delete conversation.' });
    }
  }

  async function handleCopyAnswer(msgId: string, text: string) {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(msgId);
      setTimeout(() => {
        setCopiedId(prev => (prev === msgId ? null : prev));
      }, 2000);
    } catch {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      document.body.removeChild(ta);
      setCopiedId(msgId);
      setTimeout(() => {
        setCopiedId(prev => (prev === msgId ? null : prev));
      }, 2000);
    }
  }

  function toggleSources(msgId: string) {
    setExpandedSources(prev => ({ ...prev, [msgId]: !prev[msgId] }));
  }

  function handleSelectPyq(pyq: Bcs501PyqItem) {
    if (isLoading || regeneratingMsgId) return;
    setPyqDrawerOpen(false);
    setExamWeightage(pyq.answerFormat);
    void submitQuestion(pyq.question, pyq.answerFormat);
  }

  function renderPyqBrowser(compact: boolean = false) {
    const visiblePyqs =
      pyqModuleFilter === 0 ? pyqs : pyqs.filter(item => item.module === pyqModuleFilter);

    return (
      <div className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="space-y-0.5">
            <div className="flex items-center gap-2">
              <FileText size={16} className="text-blue-500" />
              <h2 className="text-sm sm:text-base font-semibold text-slate-900 dark:text-slate-100">
                VTU BCS501 · Previous Year & Model Questions
              </h2>
            </div>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Click any VTU exam question to auto-set its mark weightage and generate an answer with a diagram.
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-1.5" role="tablist" aria-label="Filter PYQs by VTU module">
          {[
            { id: 0, label: 'All Modules' },
            { id: 1, label: 'Mod 1' },
            { id: 2, label: 'Mod 2' },
            { id: 3, label: 'Mod 3' },
            { id: 4, label: 'Mod 4' },
            { id: 5, label: 'Mod 5' },
          ].map(mod => {
            const active = pyqModuleFilter === mod.id;
            return (
              <button
                key={mod.id}
                type="button"
                role="tab"
                aria-selected={active}
                onClick={() => setPyqModuleFilter(mod.id)}
                className={`rounded-full px-2.5 py-1 text-xs font-medium transition-colors cursor-pointer ${
                  active
                    ? 'bg-blue-600 text-white'
                    : 'bg-slate-100 dark:bg-[#161C2C] text-slate-600 dark:text-slate-300 border border-slate-200 dark:border-slate-700/70 hover:bg-slate-200/70 dark:hover:bg-slate-800'
                }`}
              >
                {mod.label}
              </button>
            );
          })}
        </div>

        {visiblePyqs.length === 0 ? (
          <p className="text-xs text-slate-500 dark:text-slate-400 py-4">Loading VTU BCS501 questions...</p>
        ) : (
          <div className={`grid gap-2.5 ${compact ? 'grid-cols-1' : 'grid-cols-1 sm:grid-cols-2'}`}>
            {visiblePyqs.map(pyq => (
              <button
                key={pyq.id}
                type="button"
                onClick={() => handleSelectPyq(pyq)}
                disabled={isLoading || Boolean(regeneratingMsgId)}
                className="group text-left rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-[#121826] p-3 hover:border-blue-500/60 dark:hover:border-blue-500/60 hover:bg-blue-50/40 dark:hover:bg-[#161F33] transition-colors cursor-pointer disabled:opacity-60 space-y-1.5"
              >
                <div className="flex flex-wrap items-center justify-between gap-1.5">
                  <span className="text-[11px] font-medium text-blue-600 dark:text-blue-400">
                    Mod {pyq.module} · {pyq.topic}
                  </span>
                  <div className="flex items-center gap-1.5">
                    <span className="rounded px-1.5 py-0.5 text-[10px] font-medium bg-slate-200/70 dark:bg-slate-800 text-slate-600 dark:text-slate-300">
                      {pyq.paperTag}
                    </span>
                    <span className="rounded px-1.5 py-0.5 text-[10px] font-semibold bg-blue-100 dark:bg-blue-500/20 text-blue-700 dark:text-blue-300">
                      {pyq.marks}M
                    </span>
                  </div>
                </div>
                <p className="text-xs sm:text-[13px] leading-snug text-slate-800 dark:text-slate-200 group-hover:text-slate-950 dark:group-hover:text-white">
                  {pyq.question}
                </p>
              </button>
            ))}
          </div>
        )}
      </div>
    );
  }

  // Find index of latest assistant message to show Regenerate cleanly where appropriate
  let latestAssistantId: string | null = null;
  for (let i = messages.length - 1; i >= 0; i--) {
    if (messages[i].sender === 'assistant') {
      latestAssistantId = messages[i].id;
      break;
    }
  }

  return (
    <div className="flex h-dvh w-full overflow-hidden bg-white dark:bg-[#0B0F19] text-slate-900 dark:text-slate-100 transition-colors duration-150">
      {/* Mobile Sidebar Backdrop */}
      {sidebarOpen && (
        <div
          aria-hidden="true"
          onClick={() => setSidebarOpen(false)}
          className="fixed inset-0 z-40 bg-black/50 lg:hidden"
        />
      )}

      {/* Collapsible Chat History Sidebar */}
      <aside
        aria-label="Chat history"
        className={`fixed inset-y-0 left-0 z-50 flex flex-col bg-slate-50 dark:bg-[#070A12] border-r border-slate-200 dark:border-slate-800/80 transition-all duration-200 lg:static ${
          sidebarOpen
            ? 'w-64 translate-x-0'
            : 'w-64 -translate-x-full lg:w-0 lg:translate-x-0 lg:overflow-hidden lg:border-r-0'
        }`}
      >
        <div className="flex items-center justify-between px-3 py-3 border-b border-slate-200/80 dark:border-slate-800/70">
          <button
            type="button"
            onClick={handleNewChat}
            className="flex-1 inline-flex items-center gap-2 rounded-lg px-3 py-2 text-sm font-medium text-slate-800 dark:text-slate-100 hover:bg-slate-200/70 dark:hover:bg-slate-800/70 transition-colors cursor-pointer whitespace-nowrap"
          >
            <Plus size={16} />
            <span>New Chat</span>
          </button>

          <button
            type="button"
            onClick={() => setSidebarOpen(false)}
            aria-label="Close chat history"
            className="lg:hidden flex h-9 w-9 items-center justify-center rounded-lg text-slate-500 hover:bg-slate-200/70 dark:hover:bg-slate-800/70 cursor-pointer"
          >
            <X size={18} />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto px-2 py-2 space-y-0.5" data-testid="conversation-list">
          {conversations.length === 0 ? (
            <p className="px-3 py-6 text-xs text-slate-400 dark:text-slate-500 text-center">
              No previous chats
            </p>
          ) : (
            conversations.map(conv => {
              const isActive = conv.id === activeConvId;
              const isConfirming = confirmDeleteId === conv.id;

              return (
                <div
                  key={conv.id}
                  className={`group flex items-center gap-1 rounded-lg px-2 py-1.5 transition-colors ${
                    isActive
                      ? 'bg-slate-200/80 dark:bg-slate-800/80 text-slate-900 dark:text-white'
                      : 'text-slate-700 dark:text-slate-300 hover:bg-slate-200/50 dark:hover:bg-slate-800/45'
                  }`}
                >
                  <button
                    type="button"
                    onClick={() => void handleSelectConversation(conv.id)}
                    className="flex-1 min-w-0 text-left px-1.5 py-1 text-sm truncate cursor-pointer"
                    title={conv.title}
                  >
                    {conv.title}
                  </button>

                  {!isConfirming ? (
                    <button
                      type="button"
                      onClick={() => setConfirmDeleteId(conv.id)}
                      aria-label={`Delete conversation ${conv.title}`}
                      className="shrink-0 flex h-7 w-7 items-center justify-center rounded-md text-slate-400 hover:text-rose-500 hover:bg-slate-300/40 dark:hover:bg-slate-700/60 transition-colors cursor-pointer"
                    >
                      <Trash2 size={14} />
                    </button>
                  ) : (
                    <div className="flex items-center gap-1 shrink-0">
                      <button
                        type="button"
                        onClick={() => void handleDeleteConversation(conv.id)}
                        aria-label={`Confirm delete ${conv.title}`}
                        className="rounded px-1.5 py-0.5 text-[11px] font-medium bg-rose-600 text-white hover:bg-rose-500 cursor-pointer"
                      >
                        Delete
                      </button>
                      <button
                        type="button"
                        onClick={() => setConfirmDeleteId(null)}
                        aria-label="Cancel delete"
                        className="rounded px-1.5 py-0.5 text-[11px] font-medium text-slate-500 dark:text-slate-400 hover:text-slate-800 dark:hover:text-slate-200 cursor-pointer"
                      >
                        Cancel
                      </button>
                    </div>
                  )}
                </div>
              );
            })
          )}
        </div>
      </aside>

      {/* Main Chat Container */}
      <div className="flex flex-1 flex-col min-w-0 h-full">
        {/* Minimal ChatGPT-Style Header */}
        <header className="flex items-center justify-between gap-3 px-3 sm:px-5 py-2.5 border-b border-slate-200/70 dark:border-slate-800/70 bg-white dark:bg-[#0B0F19]">
          <div className="flex items-center gap-2 min-w-0">
            <button
              type="button"
              onClick={() => setSidebarOpen(prev => !prev)}
              aria-label="Toggle chat history"
              aria-expanded={sidebarOpen}
              className="flex h-10 w-10 items-center justify-center rounded-lg text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800/80 transition-colors cursor-pointer shrink-0"
            >
              <Menu size={19} />
            </button>

            <span className="font-display text-sm sm:text-base font-semibold tracking-tight text-slate-900 dark:text-slate-100 whitespace-nowrap truncate">
              SEPM Intelligence
            </span>
          </div>

          <div className="flex items-center gap-1.5 shrink-0">
            <button
              type="button"
              onClick={() => setPyqDrawerOpen(prev => !prev)}
              aria-label="Toggle VTU BCS501 PYQs"
              aria-expanded={pyqDrawerOpen}
              className={`flex h-10 items-center gap-1.5 rounded-lg px-2.5 text-xs sm:text-sm font-medium transition-colors cursor-pointer whitespace-nowrap ${
                pyqDrawerOpen
                  ? 'bg-blue-600 text-white'
                  : 'text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800/80'
              }`}
            >
              <FileText size={16} />
              <span>BCS501 PYQs</span>
            </button>

            <button
              type="button"
              onClick={handleNewChat}
              aria-label="New chat"
              title="New chat"
              className="flex h-10 items-center gap-1.5 rounded-lg px-2.5 text-xs sm:text-sm font-medium text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800/80 transition-colors cursor-pointer whitespace-nowrap"
            >
              <SquarePen size={17} />
              <span className="hidden sm:inline">New chat</span>
            </button>

            <button
              type="button"
              onClick={onToggleTheme}
              aria-label={isDark ? 'Switch to light mode' : 'Switch to dark mode'}
              title={isDark ? 'Switch to light mode' : 'Switch to dark mode'}
              className="flex h-10 w-10 items-center justify-center rounded-lg text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800/80 transition-colors cursor-pointer"
            >
              {isDark ? <Sun size={18} /> : <Moon size={18} />}
            </button>
          </div>
        </header>

        {/* Scrollable Conversation Area */}
        <main className="flex-1 overflow-y-auto px-4 sm:px-6">
          <div className="mx-auto max-w-3xl py-6 sm:py-8 space-y-6">
            {messages.length === 0 && !isLoading ? (
              <div aria-label="Empty conversation area" className="py-2">
                {renderPyqBrowser(false)}
              </div>
            ) : (
              <div className="space-y-6" data-testid="message-thread">
                {messages.map(msg => {
                  if (msg.sender === 'user') {
                    return (
                      <div key={msg.id} className="flex justify-end">
                        <div className="max-w-[85%] sm:max-w-[78%] rounded-2xl bg-slate-100 dark:bg-[#192033] px-4 py-2.5 text-slate-900 dark:text-slate-100">
                          <p className="text-[15px] leading-relaxed whitespace-pre-wrap break-words">
                            {msg.text}
                          </p>
                        </div>
                      </div>
                    );
                  }

                  const isRegeneratingThis = regeneratingMsgId === msg.id;
                  const sources = Array.isArray(msg.sources) ? msg.sources : [];
                  const sourcesExpanded = Boolean(expandedSources[msg.id]);
                  const showRegenerate = msg.id === latestAssistantId;

                  return (
                    <div key={msg.id} className="space-y-2.5">
                      {isRegeneratingThis ? (
                        <div className="flex items-center gap-1.5 py-2" role="status" aria-label="Regenerating response">
                          <span className="typing-dot h-2 w-2 rounded-full bg-blue-500" />
                          <span className="typing-dot-2 h-2 w-2 rounded-full bg-indigo-500" />
                          <span className="typing-dot-3 h-2 w-2 rounded-full bg-violet-500" />
                        </div>
                      ) : (
                        <div className="sepm-markdown text-[15px] text-slate-800 dark:text-slate-200 break-words">
                          <ReactMarkdown
                            remarkPlugins={[remarkGfm]}
                            components={{
                              code({ className, children, ...props }) {
                                const match = /language-(\w+)/.exec(className || '');
                                const lang = match ? match[1] : '';
                                const rawCode = String(children).replace(/\n$/, '');
                                if (lang === 'mermaid') {
                                  return <MermaidDiagram chart={rawCode} isDark={isDark} />;
                                }
                                return (
                                  <code
                                    className={`${className || ''} bg-slate-100 dark:bg-slate-800/90 text-blue-700 dark:text-blue-300`}
                                    {...props}
                                  >
                                    {children}
                                  </code>
                                );
                              },
                              pre({ children }) {
                                return (
                                  <pre className="bg-slate-100 dark:bg-[#121826] border border-slate-200 dark:border-slate-800 text-slate-800 dark:text-slate-200">
                                    {children}
                                  </pre>
                                );
                              },
                              table({ children }) {
                                return (
                                  <div className="overflow-x-auto my-3">
                                    <table>{children}</table>
                                  </div>
                                );
                              },
                              th({ children }) {
                                return (
                                  <th className="bg-slate-100 dark:bg-slate-800/60 text-slate-900 dark:text-slate-100">
                                    {children}
                                  </th>
                                );
                              },
                            }}
                          >
                            {msg.text}
                          </ReactMarkdown>
                        </div>
                      )}

                      {/* Subtle Inline Actions + Optional Textbook Sources */}
                      {!isRegeneratingThis && (
                        <div className="space-y-2 pt-0.5">
                          <div className="flex flex-wrap items-center gap-1.5 text-slate-500 dark:text-slate-400">
                            <button
                              type="button"
                              onClick={() => void handleCopyAnswer(msg.id, msg.text)}
                              aria-label="Copy answer"
                              className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-xs hover:bg-slate-100 dark:hover:bg-slate-800/80 hover:text-slate-900 dark:hover:text-slate-100 transition-colors cursor-pointer"
                            >
                              {copiedId === msg.id ? (
                                <>
                                  <Check size={13} className="text-emerald-500" />
                                  <span>Copied</span>
                                </>
                              ) : (
                                <>
                                  <Copy size={13} />
                                  <span>Copy</span>
                                </>
                              )}
                            </button>

                            {showRegenerate && (
                              <button
                                type="button"
                                onClick={() => void handleRegenerate(msg.id)}
                                disabled={isLoading || Boolean(regeneratingMsgId)}
                                aria-label="Regenerate answer"
                                className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-xs hover:bg-slate-100 dark:hover:bg-slate-800/80 hover:text-slate-900 dark:hover:text-slate-100 disabled:opacity-40 transition-colors cursor-pointer"
                              >
                                <RefreshCw size={13} />
                                <span>Regenerate</span>
                              </button>
                            )}

                            {sources.length > 0 && (
                              <button
                                type="button"
                                onClick={() => toggleSources(msg.id)}
                                aria-expanded={sourcesExpanded}
                                className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-xs text-blue-600 dark:text-blue-400 hover:bg-slate-100 dark:hover:bg-slate-800/80 transition-colors cursor-pointer"
                              >
                                <BookOpen size={13} />
                                <span>Sources ({sources.length})</span>
                                {sourcesExpanded ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
                              </button>
                            )}

                            {msg.format && WEIGHTAGE_BADGE_MAP[msg.format] && (
                              <span className="inline-flex items-center gap-1 rounded-md bg-slate-100 dark:bg-slate-800/80 px-2 py-0.5 text-[11px] font-medium text-slate-600 dark:text-slate-300">
                                <GraduationCap size={12} className="text-blue-500" />
                                {WEIGHTAGE_BADGE_MAP[msg.format]}
                              </span>
                            )}
                          </div>

                          {sources.length > 0 && sourcesExpanded && (
                            <div className="pl-2 border-l border-slate-200 dark:border-slate-800 space-y-1.5 text-xs text-slate-600 dark:text-slate-400">
                              {sources.map(src => (
                                <p key={src.id} className="tabular-nums">
                                  <span className="font-medium text-slate-800 dark:text-slate-200">
                                    {src.textbook} ({src.edition})
                                  </span>
                                  {' — '}
                                  {src.chapter ? `Ch. ${src.chapter}` : 'Ch.'}
                                  {src.section ? `, Sec. ${src.section}` : ''}
                                  {src.sectionTitle ? ` (${src.sectionTitle})` : ''}
                                  {src.printPage || src.pdfPage
                                    ? ` · ${src.printPage ? `Print p. ${src.printPage}` : ''}${src.printPage && src.pdfPage ? ', ' : ''}${src.pdfPage ? `PDF p. ${src.pdfPage}` : ''}`
                                    : ''}
                                </p>
                              ))}
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  );
                })}

                {/* Simple Typing Indicator */}
                {isLoading && (
                  <div className="flex items-center gap-1.5 py-2" role="status" aria-label="Generating answer">
                    <span className="typing-dot h-2 w-2 rounded-full bg-blue-500" />
                    <span className="typing-dot-2 h-2 w-2 rounded-full bg-indigo-500" />
                    <span className="typing-dot-3 h-2 w-2 rounded-full bg-violet-500" />
                  </div>
                )}

                <div ref={messagesEndRef} />
              </div>
            )}

            {/* Inline Error + Retry */}
            {errorState && (
              <div
                role="alert"
                className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-rose-300 dark:border-rose-500/40 bg-rose-50 dark:bg-rose-950/30 px-4 py-3 text-xs sm:text-sm text-rose-800 dark:text-rose-200"
              >
                <div className="flex items-center gap-2">
                  <AlertCircle size={16} className="shrink-0 text-rose-600 dark:text-rose-400" />
                  <span>{errorState.message}</span>
                </div>
                {(errorState.retryText || errorState.retryMessageId) && (
                  <button
                    type="button"
                    onClick={() => {
                      if (errorState.retryText) {
                        void submitQuestion(errorState.retryText);
                      } else if (errorState.retryMessageId) {
                        void handleRegenerate(errorState.retryMessageId);
                      }
                    }}
                    className="inline-flex items-center gap-1.5 rounded-lg bg-rose-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-rose-500 transition-colors cursor-pointer"
                  >
                    <RefreshCw size={12} />
                    <span>Retry</span>
                  </button>
                )}
              </div>
            )}
          </div>
        </main>

        {/* Fixed Bottom ChatGPT-Style Input */}
        <footer className="px-3 sm:px-6 pb-4 pt-2 bg-white dark:bg-[#0B0F19]">
          <form
            onSubmit={e => {
              e.preventDefault();
              void submitQuestion(input);
            }}
            className="mx-auto max-w-3xl space-y-2"
          >
            {/* VTU Exam Weightage Selector */}
            <div
              role="radiogroup"
              aria-label="VTU exam weightage format"
              className="flex flex-wrap items-center gap-1.5 px-1"
            >
              <span className="inline-flex items-center gap-1 text-[11px] font-medium text-slate-500 dark:text-slate-400 mr-1">
                <GraduationCap size={13} className="text-blue-500" />
                VTU Weightage:
              </span>
              {VTU_WEIGHTAGE_OPTIONS.map(option => {
                const selected = examWeightage === option.value;
                return (
                  <button
                    key={option.value}
                    type="button"
                    role="radio"
                    aria-checked={selected}
                    title={option.subtitle}
                    onClick={() => setExamWeightage(option.value)}
                    disabled={isLoading || Boolean(regeneratingMsgId)}
                    className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-medium transition-colors cursor-pointer disabled:opacity-60 ${
                      selected
                        ? 'bg-blue-600 text-white shadow-xs'
                        : 'bg-slate-100 dark:bg-[#161C2C] text-slate-600 dark:text-slate-300 border border-slate-200 dark:border-slate-700/70 hover:bg-slate-200/70 dark:hover:bg-slate-800'
                    }`}
                  >
                    <span>{option.label}</span>
                    {option.value !== 'academic' && (
                      <span
                        className={`hidden sm:inline text-[10px] ${
                          selected ? 'text-blue-100' : 'text-slate-400 dark:text-slate-400'
                        }`}
                      >
                        · {option.subtitle}
                      </span>
                    )}
                  </button>
                );
              })}
            </div>

            <div className="flex items-end gap-2 rounded-3xl border border-slate-200 dark:border-slate-700/70 bg-slate-100/80 dark:bg-[#161C2C] px-4 py-2.5 shadow-sm focus-within:border-blue-500/60 dark:focus-within:border-blue-500/60 transition-colors">
              <textarea
                ref={textareaRef}
                rows={1}
                value={input}
                onChange={e => setInput(e.target.value)}
                onKeyDown={e => {
                  if (e.key === 'Enter' && !e.shiftKey) {
                    e.preventDefault();
                    void submitQuestion(input);
                  }
                }}
                placeholder="Ask anything about SEPM..."
                aria-label="Ask anything about SEPM"
                disabled={isLoading}
                className="flex-1 resize-none bg-transparent py-1.5 text-sm sm:text-[15px] text-slate-900 dark:text-slate-100 placeholder:text-slate-500 dark:placeholder:text-slate-400 focus:outline-none max-h-40 disabled:opacity-60 leading-relaxed"
              />

              <button
                type="submit"
                disabled={!input.trim() || isLoading || Boolean(regeneratingMsgId)}
                aria-label="Send message"
                className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-blue-600 text-white hover:bg-blue-500 disabled:bg-slate-300 dark:disabled:bg-slate-700 disabled:text-slate-500 dark:disabled:text-slate-400 disabled:cursor-not-allowed transition-colors cursor-pointer"
              >
                <ArrowUp size={18} />
              </button>
            </div>
          </form>
        </footer>
      </div>

      {/* VTU BCS501 PYQ Slide-Over Drawer */}
      {pyqDrawerOpen && (
        <div className="fixed inset-0 z-50 flex justify-end bg-black/50" onClick={() => setPyqDrawerOpen(false)}>
          <aside
            aria-label="VTU BCS501 Previous Year Questions"
            onClick={e => e.stopPropagation()}
            className="h-full w-full max-w-md bg-white dark:bg-[#0B0F19] border-l border-slate-200 dark:border-slate-800 flex flex-col shadow-xl"
          >
            <div className="flex items-center justify-between px-4 py-3 border-b border-slate-200 dark:border-slate-800">
              <span className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                VTU BCS501 PYQ Bank
              </span>
              <button
                type="button"
                onClick={() => setPyqDrawerOpen(false)}
                aria-label="Close PYQ bank"
                className="flex h-8 w-8 items-center justify-center rounded-lg text-slate-500 hover:bg-slate-100 dark:hover:bg-slate-800 cursor-pointer"
              >
                <X size={18} />
              </button>
            </div>
            <div className="flex-1 overflow-y-auto p-4">{renderPyqBrowser(true)}</div>
          </aside>
        </div>
      )}
    </div>
  );
}
