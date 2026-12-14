import express from 'express';
import path from 'path';
import { fileURLToPath } from 'url';
import dotenv from 'dotenv';
import { GoogleGenAI } from '@google/genai';
import fs from 'fs';
import crypto from 'crypto';
import {
  TEXTBOOKS_UPLOAD_DIR,
  TextbookId,
  getTextbookCoverageReport,
  getTextbookRecord,
  hasActiveIndexedChunks,
  updateTextbookProgress,
} from './lib/ragDatabase.ts';
import { ingestTextbookPdf, isTextbookProcessing } from './lib/pdfIngestion.ts';
import {
  analyzeQuestion,
  buildVerifiedSources,
  deriveConversationTitle,
  generateGeneralSepmFallbackAnswer,
  generateGroundedAnswer,
  isFollowUpInstruction,
  retrieveUnifiedEvidence,
  validateSyllabusAndScope,
  VerifiedSource,
} from './lib/sepmEngine.ts';
import { BCS501_PYQS } from './lib/bcs501Pyqs.ts';

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
app.use(express.json({ limit: '4mb' }));

const PORT = Number(process.env.PORT) || 3000;

function getAiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY || '';
  if (!apiKey) {
    throw new Error('GEMINI_API_KEY is missing in server environment configuration.');
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

const BUNDLED_PRESSMAN_FILENAME =
  '16_EBOOK-7th_ed_software_engineering_a_practitioners_approach_by_roger_s._pressman__58e50547.pdf';

function resolveBundledTextbookPath(bookId: TextbookId): string | null {
  if (bookId === 'pressman-7e') {
    const candidates = [
      path.join(process.cwd(), 'public', 'assets', 'aistudio', BUNDLED_PRESSMAN_FILENAME),
      path.join(process.cwd(), 'dist', 'assets', 'aistudio', BUNDLED_PRESSMAN_FILENAME),
      path.join(__dirname, 'assets', 'aistudio', BUNDLED_PRESSMAN_FILENAME),
      path.join(TEXTBOOKS_UPLOAD_DIR, 'pressman-7e.pdf'),
    ];
    for (const candidate of candidates) {
      if (fs.existsSync(candidate)) {
        return candidate;
      }
    }
    return null;
  }
  const hughesDisk = path.join(TEXTBOOKS_UPLOAD_DIR, 'hughes-6e.pdf');
  return fs.existsSync(hughesDisk) ? hughesDisk : null;
}

function syncBundledTextbooksState() {
  const pressmanPath = resolveBundledTextbookPath('pressman-7e');
  const pressmanRec = getTextbookRecord('pressman-7e');
  if (pressmanRec && pressmanPath) {
    const stat = fs.statSync(pressmanPath);
    if (pressmanRec.filePath !== pressmanPath || !pressmanRec.fileName) {
      updateTextbookProgress('pressman-7e', {
        filePath: pressmanPath,
        fileName: "Software Engineering: A Practitioner's Approach (7th Ed.).pdf",
        fileSize: stat.size,
        progressMessage:
          pressmanRec.activeIndexVersion > 0
            ? pressmanRec.progressMessage
            : 'Bundled Pressman 7th Edition PDF attached; indexing queued.',
      });
    }
  }

  const hughesPath = resolveBundledTextbookPath('hughes-6e');
  const hughesRec = getTextbookRecord('hughes-6e');
  if (hughesRec && !hughesPath && hughesRec.progressMessage === 'Awaiting PDF upload') {
    updateTextbookProgress('hughes-6e', {
      progressMessage: 'Built-in Hughes 6th Edition curated baseline active',
    });
  }
}

function ensureBundledTextbooksIndexed() {
  const pressmanPath = resolveBundledTextbookPath('pressman-7e');
  const pressmanRec = getTextbookRecord('pressman-7e');
  if (!pressmanPath || !pressmanRec) return;

  const needsIndex =
    pressmanRec.indexStatus !== 'ready' ||
    pressmanRec.activeIndexVersion === 0 ||
    pressmanRec.totalChunks === 0;

  if (needsIndex && !isTextbookProcessing('pressman-7e')) {
    console.log('Auto-indexing permanently bundled Pressman 7th Edition PDF...');
    const aiClient = process.env.GEMINI_API_KEY ? getAiClient() : undefined;
    ingestTextbookPdf(
      'pressman-7e',
      pressmanPath,
      "Software Engineering: A Practitioner's Approach (7th Ed.).pdf",
      aiClient
    ).catch(err => {
      console.error('Background auto-indexing failed for pressman-7e:', err);
    });
  }
}

syncBundledTextbooksState();

// ==========================================
// CONVERSATION PERSISTENCE
// ==========================================
export interface ChatMessageItem {
  id: string;
  sender: 'user' | 'assistant';
  text: string;
  sources?: VerifiedSource[];
  timestamp: string;
  format?: string;
  module?: number;
  outOfScope?: boolean;
  ambiguous?: boolean;
}

export interface ConversationItem {
  id: string;
  title: string;
  firstQuestion: string;
  createdAt: number;
  updatedAt: number;
  messages: ChatMessageItem[];
}

export interface ConversationSummary {
  id: string;
  title: string;
  firstQuestion: string;
  createdAt: number;
  updatedAt: number;
  messageCount: number;
  lastMessagePreview: string;
}

const DATA_DIR = path.join(process.cwd(), 'data');
if (!fs.existsSync(DATA_DIR)) {
  fs.mkdirSync(DATA_DIR, { recursive: true });
}
const CONV_FILE = path.join(DATA_DIR, 'conversations.json');

function createUniqueId(prefix: string): string {
  return `${prefix}-${crypto.randomUUID().slice(0, 12)}`;
}

function getFirstUserQuestion(messages: ChatMessageItem[]): string {
  const firstUser = messages.find(m => m.sender === 'user' && m.text.trim().length > 0);
  return firstUser ? firstUser.text.trim() : '';
}

function normalizeConversation(raw: Partial<ConversationItem>): ConversationItem {
  const messages = Array.isArray(raw.messages) ? raw.messages : [];
  const firstQuestion =
    typeof raw.firstQuestion === 'string' && raw.firstQuestion.trim()
      ? raw.firstQuestion.trim()
      : getFirstUserQuestion(messages);
  const title =
    typeof raw.title === 'string' && raw.title.trim() && raw.title.trim() !== 'New SEPM Discussion'
      ? raw.title.trim()
      : deriveConversationTitle(firstQuestion);

  return {
    id: typeof raw.id === 'string' && raw.id.trim() ? raw.id.trim() : createUniqueId('conv'),
    title,
    firstQuestion,
    createdAt: typeof raw.createdAt === 'number' ? raw.createdAt : Date.now(),
    updatedAt: typeof raw.updatedAt === 'number' ? raw.updatedAt : Date.now(),
    messages,
  };
}

function toConversationSummary(conv: ConversationItem): ConversationSummary {
  const lastMsg = conv.messages[conv.messages.length - 1];
  const previewRaw = lastMsg ? lastMsg.text.replace(/[#*`>\n]+/g, ' ').trim() : '';
  return {
    id: conv.id,
    title: conv.title || deriveConversationTitle(conv.firstQuestion),
    firstQuestion: conv.firstQuestion || '',
    createdAt: conv.createdAt,
    updatedAt: conv.updatedAt,
    messageCount: conv.messages.length,
    lastMessagePreview: previewRaw.length > 96 ? `${previewRaw.slice(0, 93)}...` : previewRaw,
  };
}

function loadConversations(): ConversationItem[] {
  try {
    if (fs.existsSync(CONV_FILE)) {
      const data = fs.readFileSync(CONV_FILE, 'utf-8');
      const parsed = JSON.parse(data);
      if (Array.isArray(parsed)) {
        return parsed.map(item => normalizeConversation(item));
      }
    }
  } catch (err) {
    console.error('Error loading conversations:', err);
  }
  return [];
}

function saveConversations(convs: ConversationItem[]) {
  try {
    fs.writeFileSync(CONV_FILE, JSON.stringify(convs, null, 2), 'utf-8');
  } catch (err) {
    console.error('Error saving conversations:', err);
  }
}

let conversationsStore: ConversationItem[] = loadConversations();

function getSavedConversationSummaries(): ConversationSummary[] {
  return conversationsStore
    .filter(conv => conv.messages.some(m => m.sender === 'user'))
    .sort((a, b) => b.updatedAt - a.updatedAt)
    .map(toConversationSummary);
}

function isValidConvId(id: unknown): id is string {
  return typeof id === 'string' && /^[a-zA-Z0-9_-]{4,128}$/.test(id.trim());
}

async function processSepmQuestion(params: {
  question: string;
  previousUserMessages: ChatMessageItem[];
  recentMessages: ChatMessageItem[];
  moduleFilter: number;
  answerFormat: string;
}): Promise<{
  answer: string;
  sources: VerifiedSource[];
  format: string;
  outOfScope: boolean;
  ambiguous: boolean;
}> {
  const { question, previousUserMessages, recentMessages, moduleFilter, answerFormat } = params;
  const scopeCheck = validateSyllabusAndScope(question, previousUserMessages.length > 0);

  if (!scopeCheck.valid) {
    return {
      answer: scopeCheck.message || 'This topic is not available in the provided SEPM textbook/reference material.',
      sources: [],
      format: answerFormat,
      outOfScope: scopeCheck.status === 'out_of_scope',
      ambiguous: scopeCheck.status === 'ambiguous',
    };
  }

  const aiClient = getAiClient();
  const lastTopicQuestion =
    [...previousUserMessages].reverse().find(m => !isFollowUpInstruction(m.text))?.text ||
    (previousUserMessages.length > 0 ? previousUserMessages[previousUserMessages.length - 1].text : '');

  const followUp = previousUserMessages.length > 0 && isFollowUpInstruction(question);
  const retrievalQuery = followUp && lastTopicQuestion ? `${lastTopicQuestion} ${question}` : question;
  const effectiveQuestion = followUp && lastTopicQuestion ? `${lastTopicQuestion} (${question})` : question;

  const questionAnalysis = analyzeQuestion(effectiveQuestion, moduleFilter, answerFormat);
  const effectiveFormat = questionAnalysis.taskType === 'only_diagram' ? 'only_diagram' : answerFormat;
  const { evidence, analysis } = await retrieveUnifiedEvidence(
    retrievalQuery,
    moduleFilter,
    questionAnalysis,
    aiClient
  );

  const historyContext = followUp
    ? recentMessages
        .slice(-4)
        .map(m => `${m.sender === 'user' ? 'Student' : 'Assistant'}: ${m.text.slice(0, 600)}`)
        .join('\n')
    : '';

  if (evidence.length === 0) {
    const fallbackAnswer = await generateGeneralSepmFallbackAnswer(aiClient, effectiveQuestion, historyContext, analysis);
    return {
      answer: fallbackAnswer,
      sources: [],
      format: effectiveFormat,
      outOfScope: false,
      ambiguous: false,
    };
  }

  const generated = await generateGroundedAnswer(aiClient, effectiveQuestion, evidence, analysis, historyContext);
  const sources = buildVerifiedSources(generated.usedSources);

  return {
    answer: generated.answer,
    sources,
    format: effectiveFormat,
    outOfScope: generated.usedGeneralFallback,
    ambiguous: false,
  };
}

// ==========================================
// API ROUTES
// ==========================================
app.get('/api/health', (_req, res) => {
  res.json({
    ok: true,
    hasFullIndex: hasActiveIndexedChunks(),
    geminiConfigured: Boolean(process.env.GEMINI_API_KEY),
  });
});

app.get('/api/modules', (_req, res) => {
  const modules = [
    {
      id: 1,
      title: 'Module 1: Software & Software Engineering Foundations',
      description:
        'Nature of software, WebApps, software processes, myths, prescriptive models (Waterfall, Incremental, Evolutionary, Spiral, Concurrent), Unified Process.',
      textbook: "Software Engineering: A Practitioner's Approach (7th Ed.) — Roger S. Pressman",
      chapters: 'Chapter 1 (1.1–1.6), Chapter 2 (2.1–2.6)',
    },
    {
      id: 2,
      title: 'Module 2: Requirements Engineering & Modeling',
      description:
        'Requirements engineering tasks, elicitation, QFD, use cases, scenario-based, data, class-based, flow-oriented, and behavioral modeling.',
      textbook: "Software Engineering: A Practitioner's Approach (7th Ed.) — Roger S. Pressman",
      chapters: 'Chapter 5 (5.1–5.7), Chapter 6 (6.1–6.5), Chapter 7 (7.1–7.3)',
    },
    {
      id: 3,
      title: 'Module 3: Agile Development & Core Principles',
      description:
        'Agility, cost of change, Extreme Programming (XP), Scrum, agile practices, and core principles guiding framework activities.',
      textbook: "Software Engineering: A Practitioner's Approach (7th Ed.) — Roger S. Pressman",
      chapters: 'Chapter 3 (3.1–3.6), Chapter 4 (4.1–4.3)',
    },
    {
      id: 4,
      title: 'Module 4: Introduction to Project Management',
      description:
        'Projects, SPM activities, categorization, stakeholders, SMART objectives, business case, traditional vs. modern PM, NPV, ROI, and risk evaluation.',
      textbook: 'Software Project Management (6th Ed.) — Bob Hughes, Mike Cotterell & Rajib Mall',
      chapters: 'Chapter 1 (1.1–1.17), Chapter 2 (2.4–2.6)',
    },
    {
      id: 5,
      title: 'Module 5: Software Quality, Risk & Project Estimation',
      description:
        'Software quality models (McCall, ISO 9126), Six Sigma, decomposition estimation, COCOMO, software testing strategies, and risk management.',
      textbook: 'Pressman Ch 17–18, 26, 28 & Hughes Ch 13',
      chapters: 'Pressman Ch 17–18, 26, 28 & Hughes Ch 13',
    },
  ];
  res.json({ modules });
});

app.get('/api/pyqs', (req, res) => {
  const mod = Number(req.query?.module ?? 0) || 0;
  const pyqs = mod > 0 ? BCS501_PYQS.filter(p => p.module === mod) : BCS501_PYQS;
  res.json({ courseCode: 'BCS501', pyqs });
});

app.get('/api/textbooks/coverage', (_req, res) => {
  try {
    syncBundledTextbooksState();
    res.json({
      textbooks: getTextbookCoverageReport(),
      hasFullIndex: hasActiveIndexedChunks(),
    });
  } catch (err: any) {
    console.error('Failed to build textbook coverage report:', err);
    res.status(500).json({ error: err?.message || 'Failed to load textbook coverage' });
  }
});

app.post('/api/chat', async (req, res) => {
  try {
    const rawMessage = req.body?.message;
    const moduleFilter = Number(req.body?.moduleFilter ?? 0) || 0;
    const answerFormat = typeof req.body?.answerFormat === 'string' ? req.body.answerFormat : 'academic';
    const message = typeof rawMessage === 'string' ? rawMessage.trim() : '';

    if (!message) {
      return res.status(400).json({ error: 'Question cannot be empty.' });
    }
    if (message.length > 2000) {
      return res.status(400).json({ error: 'Question is too long (max 2000 characters).' });
    }

    const result = await processSepmQuestion({
      question: message,
      previousUserMessages: [],
      recentMessages: [],
      moduleFilter,
      answerFormat,
    });

    res.json(result);
  } catch (error: any) {
    console.error('Chat error:', error);
    const status = Number(error?.status || error?.statusCode || 502);
    res.status(status >= 400 && status < 600 ? status : 502).json({
      error: error?.message || 'Failed to generate SEPM response. Please try again.',
    });
  }
});

app.get('/api/conversations', (_req, res) => {
  res.json({ conversations: getSavedConversationSummaries() });
});

app.post('/api/conversations', (req, res) => {
  const now = Date.now();
  const requestedId = isValidConvId(req.body?.id) ? req.body.id.trim() : createUniqueId('conv');
  const existing = conversationsStore.find(c => c.id === requestedId);
  if (existing) {
    return res.json({ conversation: existing });
  }
  const newConv: ConversationItem = {
    id: requestedId,
    title: 'New SEPM Discussion',
    firstQuestion: '',
    createdAt: now,
    updatedAt: now,
    messages: [],
  };
  res.json({ conversation: newConv });
});

app.get('/api/conversations/:id', (req, res) => {
  if (!isValidConvId(req.params.id)) {
    return res.status(400).json({ error: 'Invalid conversation ID' });
  }
  const conv = conversationsStore.find(c => c.id === req.params.id);
  if (!conv) {
    return res.status(404).json({ error: 'Conversation not found' });
  }
  res.json({ conversation: normalizeConversation(conv) });
});

app.delete('/api/conversations/:id', (req, res) => {
  if (!isValidConvId(req.params.id)) {
    return res.status(400).json({ error: 'Invalid conversation ID' });
  }
  const idx = conversationsStore.findIndex(c => c.id === req.params.id);
  if (idx !== -1) {
    conversationsStore.splice(idx, 1);
    saveConversations(conversationsStore);
  }
  res.json({ success: true, conversations: getSavedConversationSummaries() });
});

app.post('/api/conversations/:id/clear', (req, res) => {
  if (!isValidConvId(req.params.id)) {
    return res.status(400).json({ error: 'Invalid conversation ID' });
  }
  const conv = conversationsStore.find(c => c.id === req.params.id);
  if (conv) {
    conv.messages = [];
    conv.firstQuestion = '';
    conv.title = 'New SEPM Discussion';
    conv.updatedAt = Date.now();
    saveConversations(conversationsStore);
    return res.json({
      conversation: conv,
      conversations: getSavedConversationSummaries(),
    });
  }
  res.json({
    conversation: {
      id: req.params.id,
      title: 'New SEPM Discussion',
      firstQuestion: '',
      createdAt: Date.now(),
      updatedAt: Date.now(),
      messages: [],
    },
    conversations: getSavedConversationSummaries(),
  });
});

app.post('/api/conversations/:id/messages', async (req, res) => {
  try {
    const rawId = req.params.id;
    if (!isValidConvId(rawId)) {
      return res.status(400).json({ error: 'Invalid conversation ID' });
    }
    const convId = rawId.trim();
    const rawMessage = req.body?.message;
    const moduleFilter = Number(req.body?.moduleFilter ?? 0) || 0;
    const answerFormat = typeof req.body?.answerFormat === 'string' ? req.body.answerFormat : 'academic';
    const message = typeof rawMessage === 'string' ? rawMessage.trim() : '';

    if (!message) {
      return res.status(400).json({ error: 'Please enter a question before sending.' });
    }
    if (message.length > 2000) {
      return res.status(400).json({ error: 'Question is too long (max 2000 characters).' });
    }

    let conv = conversationsStore.find(c => c.id === convId);
    const now = Date.now();
    const isNewConv = !conv;

    if (!conv) {
      conv = {
        id: convId,
        title: deriveConversationTitle(message),
        firstQuestion: message,
        createdAt: now,
        updatedAt: now,
        messages: [],
      };
    }

    const previousUserMessages = conv.messages.filter(m => m.sender === 'user');
    const recentMessagesSnapshot = [...conv.messages];

    // Generate answer BEFORE mutating persisted messages if Gemini fails,
    // so retry doesn't duplicate user messages on transient errors!
    const result = await processSepmQuestion({
      question: message,
      previousUserMessages,
      recentMessages: recentMessagesSnapshot,
      moduleFilter,
      answerFormat,
    });

    if (isNewConv) {
      conversationsStore.unshift(conv);
    }
    if (!conv.firstQuestion) {
      conv.firstQuestion = message;
    }
    if (!conv.title || conv.title === 'New SEPM Discussion') {
      conv.title = deriveConversationTitle(conv.firstQuestion);
    }

    const userMsg: ChatMessageItem = {
      id: createUniqueId('msg-u'),
      sender: 'user',
      text: message,
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
    };

    const assistantMsg: ChatMessageItem = {
      id: createUniqueId('msg-a'),
      sender: 'assistant',
      text: result.answer,
      sources: result.sources,
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      format: result.format,
      module: moduleFilter,
      outOfScope: result.outOfScope,
      ambiguous: result.ambiguous,
    };

    conv.messages.push(userMsg, assistantMsg);
    conv.updatedAt = Date.now();
    saveConversations(conversationsStore);

    res.json({
      conversation: conv,
      summary: toConversationSummary(conv),
      conversations: getSavedConversationSummaries(),
      userMessage: userMsg,
      reply: assistantMsg,
    });
  } catch (error: any) {
    console.error('Conversation message error:', error);
    const status = Number(error?.status || error?.statusCode || 502);
    res.status(status >= 400 && status < 600 ? status : 502).json({
      error: error?.message || 'Failed to generate response. Please retry.',
    });
  }
});

app.post('/api/conversations/:id/regenerate', async (req, res) => {
  try {
    const rawId = req.params.id;
    if (!isValidConvId(rawId)) {
      return res.status(400).json({ error: 'Invalid conversation ID' });
    }
    const conv = conversationsStore.find(c => c.id === rawId.trim());
    if (!conv) {
      return res.status(404).json({ error: 'Conversation not found' });
    }

    const targetMessageId = typeof req.body?.messageId === 'string' ? req.body.messageId.trim() : '';
    const moduleFilter = Number(req.body?.moduleFilter ?? 0) || 0;
    const answerFormat = typeof req.body?.answerFormat === 'string' ? req.body.answerFormat : 'academic';

    let targetAssistantIdx = -1;
    if (targetMessageId) {
      targetAssistantIdx = conv.messages.findIndex(m => m.id === targetMessageId && m.sender === 'assistant');
    } else {
      for (let i = conv.messages.length - 1; i >= 0; i--) {
        if (conv.messages[i].sender === 'assistant') {
          targetAssistantIdx = i;
          break;
        }
      }
    }

    if (targetAssistantIdx <= 0) {
      return res.status(400).json({ error: 'No assistant response available to regenerate.' });
    }

    // Find preceding user message
    let userMsgIdx = -1;
    for (let i = targetAssistantIdx - 1; i >= 0; i--) {
      if (conv.messages[i].sender === 'user') {
        userMsgIdx = i;
        break;
      }
    }
    if (userMsgIdx === -1) {
      return res.status(400).json({ error: 'No preceding user question found.' });
    }

    const userQuestion = conv.messages[userMsgIdx].text;
    const priorMessages = conv.messages.slice(0, userMsgIdx);
    const previousUserMessages = priorMessages.filter(m => m.sender === 'user');

    const result = await processSepmQuestion({
      question: userQuestion,
      previousUserMessages,
      recentMessages: priorMessages,
      moduleFilter,
      answerFormat,
    });

    const updatedAssistant: ChatMessageItem = {
      ...conv.messages[targetAssistantIdx],
      text: result.answer,
      sources: result.sources,
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      format: result.format,
      module: moduleFilter,
      outOfScope: result.outOfScope,
      ambiguous: result.ambiguous,
    };

    conv.messages[targetAssistantIdx] = updatedAssistant;
    conv.updatedAt = Date.now();
    saveConversations(conversationsStore);

    res.json({
      conversation: conv,
      summary: toConversationSummary(conv),
      conversations: getSavedConversationSummaries(),
      reply: updatedAssistant,
    });
  } catch (error: any) {
    console.error('Regenerate error:', error);
    const status = Number(error?.status || error?.statusCode || 502);
    res.status(status >= 400 && status < 600 ? status : 502).json({
      error: error?.message || 'Failed to regenerate answer. Please try again.',
    });
  }
});

// Guarantee /api/* requests never fall through to Vite SPA HTML
app.use('/api', (_req, res) => {
  res.status(404).json({ error: 'API endpoint not found' });
});

app.use((err: any, req: express.Request, res: express.Response, next: express.NextFunction) => {
  if (req.path.startsWith('/api')) {
    console.error('API middleware error:', err);
    const status = Number(err?.status || err?.statusCode || 500);
    return res.status(status >= 400 && status < 600 ? status : 500).json({
      error: err?.message || 'Internal server error',
    });
  }
  next(err);
});

const isProd = process.env.NODE_ENV === 'production' || path.basename(__dirname) === 'dist';

if (isProd) {
  const distDir = path.basename(__dirname) === 'dist' ? __dirname : path.resolve(__dirname, 'dist');
  app.use(express.static(distDir));
  app.get('*', (req, res) => {
    if (req.path.startsWith('/api/')) {
      return res.status(404).json({ error: 'Not found' });
    }
    res.sendFile(path.join(distDir, 'index.html'));
  });
} else {
  const { createServer: createViteServer } = await import('vite');
  const vite = await createViteServer({
    server: { middlewareMode: true },
    appType: 'spa',
  });
  app.use(vite.middlewares);
}

app.listen(PORT, '0.0.0.0', () => {
  console.log(`SEPM Intelligence server running on http://localhost:${PORT}`);
  ensureBundledTextbooksIndexed();
});
