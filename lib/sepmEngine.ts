import { GoogleGenAI } from '@google/genai';
import {
  CANONICAL_TEXTBOOKS,
  TextbookId,
  getAllTextbooks,
  hasActiveIndexedChunks,
  searchActiveChunksFts,
} from './ragDatabase.ts';
import {
  RetrievedEvidence,
  expandQueryWithSynonyms,
  retrieveFromFullPdfIndex,
} from './ragRetrieval.ts';
import { SEPM_KNOWLEDGE_BASE, TextbookChunk } from './sepmKnowledgeBase.ts';

export type QuestionTaskType =
  | 'only_diagram'
  | 'only_definition'
  | 'two_marks'
  | 'summary'
  | 'short_note'
  | 'five_marks'
  | 'ten_marks'
  | 'comparison'
  | 'advantages_disadvantages'
  | 'process'
  | 'diagram_focus'
  | 'detailed';

export interface QuestionAnalysis {
  coreSubject: string;
  taskType: QuestionTaskType;
  marks: 2 | 5 | 10 | null;
  targetModule: number;
  chapterHints: number[];
  sectionHints: string[];
  preferredBooks: 'pressman-7e' | 'hughes-6e' | 'both';
  explicitSummary: boolean;
  explicitDiagram: boolean;
}

export interface ScopeCheckResult {
  status: 'valid' | 'out_of_scope' | 'ambiguous' | 'sepm_general_only';
  valid: boolean;
  message?: string;
}

export interface VerifiedSource {
  id: string;
  sourceOrigin: 'pdf_index' | 'curated_baseline';
  textbookId: TextbookId;
  module: number;
  moduleTitle: string;
  textbook: string;
  author: string;
  edition: string;
  chapter: number | null;
  chapterTitle: string;
  section: string;
  sectionTitle: string;
  topic: string;
  pdfPage: string | null;
  printPage: string | null;
  pdfPageStart: number | null;
  pdfPageEnd: number | null;
  printPageStart: number | null;
  printPageEnd: number | null;
}

export const SEPM_SYNONYM_MAP: Record<string, string[]> = {
  sdlc: ['software process', 'generic process', 'waterfall', 'classic life cycle', 'process model', 'framework'],
  'life cycle': ['software process', 'generic process', 'waterfall', 'classic life cycle', 'process model'],
  waterfall: ['classic life cycle', 'prescriptive', 'sequential', 'linear', 'v-model'],
  incremental: ['iterative', 'increments', 'delivery', 'core product'],
  spiral: ['evolutionary', 'boehm', 'risk analysis', 'prototyping', 'circuit'],
  agile: ['agility', 'extreme programming', 'xp', 'scrum', 'sprint', 'cost of change'],
  xp: ['extreme programming', 'planning', 'design', 'coding', 'testing', 'pair programming'],
  re: ['requirements engineering', 'inception', 'elicitation', 'elaboration', 'negotiation', 'specification', 'validation'],
  qfd: ['quality function deployment', 'normal requirements', 'expected requirements', 'exciting requirements'],
  spm: ['software project management', 'feasibility', 'planning', 'execution', 'business case'],
  npv: ['net present value', 'discount rate', 'cash flow', 'cost benefit', 'payback', 'roi'],
  cocomo: ['constructive cost model', 'estimation', 'kdsi', 'loc', 'function point', 'empirical'],
  quality: ['mccall', 'iso 9126', 'six sigma', 'dmaic', 'product quality', 'process quality'],
  risk: ['risk management', 'reactive', 'proactive', 'risk identification', 'risk projection', 'rmmm', 'risk evaluation'],
  testing: ['software testing', 'unit testing', 'integration testing', 'validation testing', 'white-box', 'black-box', 'verification'],
  myths: ['management myths', 'customer myths', 'practitioner myths', 'brooks law'],
};

const STOPWORDS = new Set([
  'what', 'is', 'are', 'the', 'of', 'in', 'and', 'or', 'to', 'a', 'an', 'for', 'with',
  'explain', 'define', 'describe', 'discuss', 'write', 'about', 'how', 'why', 'between',
  'compare', 'contrast', 'differentiate', 'give', 'only', 'me', 'on', 'its', 'their', 'by',
  'from', 'that', 'this', 'which', 'can', 'you', 'please', 'tell', 'detail', 'detailed',
  'short', 'note', 'notes', 'summary', 'summarize', 'brief', 'marks', 'mark', 'answer',
  'different', 'types', 'various',
]);

export function normalizeTokens(text: string): string[] {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9\s-]/g, ' ')
    .split(/\s+/)
    .map(t => t.trim())
    .filter(t => t.length > 1 && !STOPWORDS.has(t));
}

export function deriveConversationTitle(firstQuestion?: string): string {
  const cleaned = (firstQuestion || '').replace(/\s+/g, ' ').trim();
  if (!cleaned) return 'New SEPM Discussion';
  return cleaned.length > 52 ? `${cleaned.slice(0, 49)}...` : cleaned;
}

const WEIGHTAGE_FORMAT_MAP: Record<string, QuestionTaskType> = {
  '2_marks': 'two_marks',
  two_marks: 'two_marks',
  '5_marks': 'five_marks',
  five_marks: 'five_marks',
  concise: 'five_marks',
  simple: 'five_marks',
  pointwise: 'five_marks',
  '10_marks': 'ten_marks',
  ten_marks: 'ten_marks',
};

const EXPLANATION_REQUEST_RE =
  /\b(explain|describe|discuss|elucidate|elaborate|compare|contrast|differentiate|distinguish|advantages?|disadvantages?|merits?|demerits?|pros\s+and\s+cons|limitations?|with\s+explanation|and\s+explain|in\s+detail|what\s+is|define)\b/i;

const EXPLICIT_ONLY_DIAGRAM_RE =
  /\b(only\s+(?:a\s+|the\s+)?(?:neat\s+)?(?:diagram|flowchart|flow\s*chart)|just\s+(?:a\s+|the\s+)?(?:neat\s+)?(?:diagram|flowchart|flow\s*chart)|(?:diagram|flowchart|flow\s*chart)\s+only|without\s+(?:any\s+)?(?:explanation|text|prose|theory|description)|no\s+(?:explanation|text|prose|theory))\b/i;

const SIMPLE_DIAGRAM_REQUEST_RE =
  /\b(?:draw|show|give|make|create|generate)\s+(?:me\s+)?(?:a\s+|the\s+)?(?:neat\s+)?(?:diagram|flowchart|flow\s*chart)\b/i;

export function isOnlyDiagramRequest(query: string): boolean {
  const q = query.toLowerCase().trim();
  if (EXPLICIT_ONLY_DIAGRAM_RE.test(q)) {
    return true;
  }
  if (SIMPLE_DIAGRAM_REQUEST_RE.test(q) && !EXPLANATION_REQUEST_RE.test(q)) {
    return true;
  }
  if (/^(?:diagram|flowchart|flow\s*chart)\s+(?:of|for)\b/i.test(q) && !EXPLANATION_REQUEST_RE.test(q)) {
    return true;
  }
  return false;
}

export function detectInstructionMode(query: string, answerFormat?: string): QuestionTaskType {
  const q = query.toLowerCase().trim();

  if (isOnlyDiagramRequest(q)) {
    return 'only_diagram';
  }

  if (answerFormat && WEIGHTAGE_FORMAT_MAP[answerFormat]) {
    return WEIGHTAGE_FORMAT_MAP[answerFormat];
  }

  if (/\b(only\s+definition|just\s+definition|only\s+the\s+definition|define\s+only|exact\s+definition)\b/.test(q)) {
    return 'only_definition';
  }
  if (/\b2\s*marks?\b|\btwo\s*marks?\b/.test(q)) {
    return 'two_marks';
  }
  if (/\b(summarize|summary|in\s+short|briefly\s+summarize|tl;?dr)\b/.test(q)) {
    return 'summary';
  }
  if (/\bshort\s+notes?\b|\b5\s*marks?\b|\bfive\s*marks?\b/.test(q)) {
    return /\b5\s*marks?\b|\bfive\s*marks?\b/.test(q) ? 'five_marks' : 'short_note';
  }
  if (/\b(compare|difference|differences|differentiate|distinguish|contrast|versus|vs\.?)\b/.test(q)) {
    return 'comparison';
  }
  if (/\b(advantages?\s+(and|&)\s+disadvantages?|merits?\s+and\s+demerits?|pros\s+and\s+cons|limitations?\s+of)\b/.test(q)) {
    return 'advantages_disadvantages';
  }
  if (/\b(draw|show|give)\s+(the\s+|a\s+)?(neat\s+)?(flowchart|diagram)\b/.test(q) && q.split(/\s+/).length <= 8) {
    return 'diagram_focus';
  }
  if (/\b(explain\s+the\s+process|steps\s+involved|stages\s+of|phases\s+of|lifecycle|life\s*cycle|workflow)\b/.test(q)) {
    return 'process';
  }
  if (/\b10\s*marks?\b|\bten\s*marks?\b/.test(q)) {
    return 'ten_marks';
  }
  if (/\bwhat\s+is\b|\bdefine\b/.test(q) && !/\b(explain|discuss|detail|elaborate|activities|characteristics|steps|phases|diagram|different)\b/.test(q) && q.split(/\s+/).length <= 7) {
    return 'only_definition';
  }

  return 'detailed';
}

export function analyzeQuestion(query: string, moduleFilter: number = 0, answerFormat?: string): QuestionAnalysis {
  const q = query.toLowerCase();
  const taskType = detectInstructionMode(query, answerFormat);
  const marks: 2 | 5 | 10 | null =
    taskType === 'two_marks' ? 2 : taskType === 'five_marks' ? 5 : taskType === 'ten_marks' ? 10 : null;
  const coreSubject = normalizeTokens(query).join(' ') || query.trim();
  const explicitSummary = taskType === 'summary' || taskType === 'short_note';
  const explicitDiagram =
    taskType === 'only_diagram' ||
    taskType === 'diagram_focus' ||
    /\b(diagram|flowchart|flow\s*chart|neat\s+sketch|figure)\b/.test(q);

  let targetModule = moduleFilter > 0 ? moduleFilter : 0;
  let chapterHints: number[] = [];
  let sectionHints: string[] = [];
  let preferredBooks: 'pressman-7e' | 'hughes-6e' | 'both' = 'pressman-7e';

  // --- Module 4 (Hughes, Cotterell & Mall 6th Ed.) ---
  if (/\btraditional\b.*\bmodern\b|\bmodern\b.*\btraditional\b/.test(q) && /\bproject\s*management\b|\bpractices\b|\bspm\b/.test(q)) {
    targetModule = targetModule || 4;
    chapterHints = [1];
    sectionHints = ['1.16 - 1.17'];
    preferredBooks = 'hughes-6e';
  } else if (/\bactivities\s+covered\s+by\s+software\s+project\s+management\b|\bspm\s+activities\b|\bactivities\s+of\s+software\s+project\s+management\b/.test(q)) {
    targetModule = targetModule || 4;
    chapterHints = [1];
    sectionHints = ['1.3 - 1.5'];
    preferredBooks = 'hughes-6e';
  } else if (/\b(what\s+is\s+(a\s+)?project(\s+management)?|explain\s+project\s+management|categorizing\s+software\s+projects|stakeholders|business\s+case|smart\s+objectives|invisibility|conformity|compulsory\s+vs\s+voluntary|software\s+project\s+management)\b/.test(q)) {
    targetModule = targetModule || 4;
    chapterHints = [1];
    preferredBooks = 'hughes-6e';
  } else if (/\b(cost[- ]benefit|payback\s+period|npv|net\s+present\s+value|irr|internal\s+rate\s+of\s+return|roi|return\s+on\s+investment|project\s+evaluation|programme\s+management|risk\s+evaluation)\b/.test(q)) {
    targetModule = targetModule || 4;
    chapterHints = [2];
    sectionHints = ['2.4 - 2.6'];
    preferredBooks = 'hughes-6e';
  }
  // --- Risk Management (Pressman Ch 28) ---
  else if (/\b(risk\s+management|software\s+risk|reactive\s+risk|proactive\s+risk|rmmm|risk\s+mitigation|risk\s+identification|risk\s+projection)\b/.test(q)) {
    targetModule = targetModule || 0;
    chapterHints = [28];
    preferredBooks = 'pressman-7e';
  }
  // --- Software Testing (Pressman Ch 17 & 18) ---
  else if (/\b(software\s+testing|testing\s+strateg|unit\s+testing|integration\s+testing|validation\s+testing|system\s+testing|white[- ]box|black[- ]box|equivalence\s+partitioning|boundary\s+value|basis\s+path|cyclomatic\s+complexity|verification\s+and\s+validation)\b/.test(q)) {
    targetModule = targetModule || 0;
    chapterHints = [17, 18];
    preferredBooks = 'pressman-7e';
  }
  // --- Module 5 (Quality: Hughes Ch 13 + Pressman Ch 14-16; Estimation: Pressman Ch 26) ---
  else if (/\b(product\s+vs\.?\s+process|product\s+versus\s+process)\b.*\b(estimation|cocomo|empirical)\b|\b(quality)\b.*\b(estimation|cocomo)\b/.test(q)) {
    targetModule = targetModule || 5;
    chapterHints = [13, 26];
    preferredBooks = 'both';
  } else if (/\b(mccall|iso\s*9126|six\s*sigma|dmaic|dpmo|fagan|product\s+vs\.?\s+process\s+quality|software\s+quality\s+model)\b/.test(q)) {
    targetModule = targetModule || 5;
    chapterHints = [13, 14];
    preferredBooks = 'both';
  } else if (/\bsoftware\s+quality\b/.test(q)) {
    targetModule = targetModule || 5;
    chapterHints = [13, 14, 16];
    preferredBooks = 'both';
  } else if (/\b(cocomo|kdsi|function\s+point|decomposition\s+technique|problem[- ]based\s+estimation|process[- ]based\s+estimation|empirical\s+estimation|software\s+project\s+estimation|software\s+estimation)\b/.test(q)) {
    targetModule = targetModule || 5;
    chapterHints = [26];
    sectionHints = ['26.5', '26.6', '26.7'];
    preferredBooks = 'pressman-7e';
  }
  // --- Module 1 (Pressman Ch 1 & 2) ---
  else if (/\b(waterfall|classic\s+life\s*cycle|v-model)\b/.test(q) && !/\b(incremental|spiral|agile|compare|differentiate|different)\b/.test(q)) {
    targetModule = targetModule || 1;
    chapterHints = [2];
    sectionHints = ['2.3.1'];
    preferredBooks = 'pressman-7e';
  } else if (/\b(incremental\s+model|incremental\s+process)\b/.test(q) && !/\b(waterfall|spiral|compare|different)\b/.test(q)) {
    targetModule = targetModule || 1;
    chapterHints = [2];
    sectionHints = ['2.3.2'];
    preferredBooks = 'pressman-7e';
  } else if (/\b(spiral\s+model|prototyping\s+model|evolutionary\s+process)\b/.test(q) && !/\b(waterfall|compare|different)\b/.test(q)) {
    targetModule = targetModule || 1;
    chapterHints = [2];
    sectionHints = ['2.3.3'];
    preferredBooks = 'pressman-7e';
  } else if (/\b(concurrent\s+model|unified\s+process)\b/.test(q)) {
    targetModule = targetModule || 1;
    chapterHints = [2];
    sectionHints = ['2.3.4', '2.4', '2.5'];
    preferredBooks = 'pressman-7e';
  } else if (/\b(sdlc|software\s+development\s+life\s*cycle|waterfall|incremental|spiral|prescriptive\s+process|process\s+models?|generic\s+process|framework\s+activit|umbrella\s+activit)\b/.test(q)) {
    targetModule = targetModule || 1;
    chapterHints = [2];
    preferredBooks = 'pressman-7e';
  } else if (/\b(nature\s+of\s+software|wear\s*out|deterioration|bathtub|webapps|web\s+applications|software\s+myths|brooks\s+law|layered\s+technology|what\s+is\s+software\s+engineering|define\s+software\s+engineering|explain\s+software\s+engineering)\b/.test(q)) {
    targetModule = targetModule || 1;
    chapterHints = [1];
    preferredBooks = 'pressman-7e';
  }
  // --- Module 2 (Pressman Ch 5, 6, 7) ---
  else if (/\b(requirements?\s+engineering|inception|elicitation|elaboration|negotiation|specification|validation|qfd|quality\s+function\s+deployment|use\s+case|groundwork)\b/.test(q) && !/\b(data\s+flow|dfd|erd|state\s+diagram|behavioral|flow[- ]oriented)\b/.test(q)) {
    targetModule = targetModule || 2;
    chapterHints = [5];
    if (/\brequirements?\s+engineering\b/.test(q) && !/\b(elicitation|use\s+case|qfd|negotiating|validating|groundwork)\b/.test(q)) {
      sectionHints = ['5.1', '5.2', '5.3', '5.5', '5.6', '5.7'];
    } else if (/\belicitation\b|\bqfd\b/.test(q)) {
      sectionHints = ['5.3'];
    } else if (/\buse\s+case\b/.test(q)) {
      sectionHints = ['5.4'];
    }
    preferredBooks = 'pressman-7e';
  } else if (/\b(requirements?\s+modeling|scenario[- ]based|class[- ]based|crc|flow[- ]oriented|dfd|data\s+flow|behavioral\s+modeling|state\s+diagram|activity\s+diagram|swimlane|erd)\b/.test(q)) {
    targetModule = targetModule || 2;
    chapterHints = [6, 7];
    preferredBooks = 'pressman-7e';
  }
  // --- Module 3 (Pressman Ch 3 & 4) ---
  else if (/\b(agile|agility|cost\s+of\s+change|extreme\s+programming|xp|scrum|sprint|pair\s+programming|tdd|core\s+principles|hooker|kiss|principles\s+that\s+guide\s+practice)\b/.test(q)) {
    targetModule = targetModule || 3;
    chapterHints = /\b(core\s+principles|hooker|kiss|principles\s+that\s+guide\s+practice)\b/.test(q) ? [4] : [3];
    preferredBooks = 'pressman-7e';
  } else if (targetModule === 4) {
    preferredBooks = 'hughes-6e';
  }

  return {
    coreSubject,
    taskType,
    marks,
    targetModule,
    chapterHints,
    sectionHints,
    preferredBooks,
    explicitSummary,
    explicitDiagram,
  };
}

const INSTRUCTION_ONLY_WORDS = new Set([
  'only', 'just', 'diagram', 'diagrams', 'flowchart', 'flowcharts', 'flow', 'chart',
  'draw', 'show', 'give', 'make', 'create', 'generate', 'without', 'any',
  'explanation', 'explain', 'text', 'prose', 'theory', 'description', 'no',
  'summary', 'summarize', 'marks', 'mark', 'definition', 'short', 'notes', 'note',
  'detail', 'detailed', 'differentiate', 'compare', 'advantages', 'disadvantages',
  'example', 'examples', 'bullet', 'points', 'simple', 'easy', 'simpler', 'easier',
  'neat', 'please', 'me', 'the', 'a', 'an', 'for', 'of', 'in', 'with', 'this',
  'that', 'it', 'above', 'previous', 'same', 'those', 'these',
]);

function hasOnlyInstructionTokens(query: string): boolean {
  const words = query
    .toLowerCase()
    .replace(/[^a-z0-9\s-]/g, ' ')
    .split(/\s+/)
    .map(w => w.trim())
    .filter(Boolean);
  return words.length > 0 && words.every(w => INSTRUCTION_ONLY_WORDS.has(w));
}

export function isFollowUpInstruction(query: string): boolean {
  const q = query.toLowerCase().trim();
  const hasPronounOrRef = /\b(this|that|it|above|previous|same|those|these)\b/.test(q);
  const tokens = normalizeTokens(q);
  const hasInstructionWord =
    /\b(summary|summarize|marks|definition|flowchart|diagram|short|notes|detail|differentiate|compare|advantages|disadvantages|example|examples|bullet|points|simple|easy)\b/.test(q);
  const isInstructionOnly = tokens.length <= 3 && hasInstructionWord;
  return hasPronounOrRef || isInstructionOnly || (hasInstructionWord && hasOnlyInstructionTokens(q));
}

const AMBIGUOUS_SINGLE_TERMS = new Set([
  'model', 'models', 'process', 'diagram', 'testing', 'management', 'quality',
  'requirements', 'design', 'estimation', 'risk', 'help', 'explain', 'define',
  'compare', 'summary', 'notes',
]);

export function validateSyllabusAndScope(query: string, hasHistory: boolean = false): ScopeCheckResult {
  const trimmed = query.trim();
  const queryLower = trimmed.toLowerCase();

  // Check for obvious ambiguity when there is no conversation history
  const rawWords = queryLower.replace(/[^a-z0-9\s]/g, ' ').split(/\s+/).filter(Boolean);
  if (!hasHistory && (rawWords.length === 1 && AMBIGUOUS_SINGLE_TERMS.has(rawWords[0]))) {
    return {
      status: 'ambiguous',
      valid: false,
      message: `Your question ("${trimmed}") is a bit broad or ambiguous. Could you clarify what specific SEPM concept you would like me to explain? For example, you can ask:\n- "What are the different software process models?"\n- "Explain risk management in software engineering."\n- "Explain software testing strategies."`,
    };
  }

  if (hasHistory && isFollowUpInstruction(trimmed)) {
    return { status: 'valid', valid: true };
  }

  if (!hasHistory && isFollowUpInstruction(trimmed) && (normalizeTokens(trimmed).length === 0 || hasOnlyInstructionTokens(trimmed))) {
    return {
      status: 'ambiguous',
      valid: false,
      message: 'Could you please specify which SEPM topic you are referring to? There is no previous question in this conversation yet.',
    };
  }

  const outOfSyllabusPatterns = [
    /\bosi\b/, /\bseven[- ]layer\b/, /\btcp\/?ip\b/, /\bsql injection\b/, /\bquantum\b/, /\bpython\b/,
    /\bmachine learning\b/, /\bartificial intelligence\b/, /\bneural network\b/, /\bblockchain\b/,
    /\bcryptography\b/, /\bdeadlock\b/, /\boperating system\b/, /\bkernel\b/, /\bhtml css javascript react\b/,
    /\borganic chemistry\b/, /\bquantum mechanics\b/, /\bworld war\b/, /\bphotosynthesis\b/,
    /\bfictional concept\b/, /\brecipe\b/, /\bpizza\b/, /\bcricket\b/, /\bfootball\b/, /\bbiology\b/,
    /\bthermodynamics\b/, /\bcalculus\b/, /\bjava spring\b/, /\bcompiler design\b/,
    /\btcp\b/, /\budp\b/, /\bdns\b/, /\brouting protocol\b/, /\bweather\b/, /\bcapital of\b/,
  ];

  for (const pattern of outOfSyllabusPatterns) {
    if (pattern.test(queryLower)) {
      return {
        status: 'out_of_scope',
        valid: false,
        message: 'This topic is not available in the provided SEPM textbook/reference material.',
      };
    }
  }

  const sepmTerms = [
    'software', 'engineering', 'process', 'sdlc', 'life cycle', 'lifecycle', 'waterfall',
    'incremental', 'spiral', 'prototyping', 'concurrent', 'unified process', 'v-model',
    'agile', 'agility', 'scrum', 'sprint', 'xp', 'extreme programming', 'tdd',
    'pair programming', 'refactoring', 'requirements', 'elicitation', 'inception',
    'elaboration', 'negotiation', 'specification', 'validation', 'qfd', 'use case',
    'uml', 'dfd', 'erd', 'crc', 'state diagram', 'activity diagram', 'swimlane',
    'project', 'management', 'spm', 'stakeholder', 'business case', 'npv', 'roi',
    'payback', 'irr', 'estimation', 'decomposition', 'cocomo', 'function point',
    'kdsi', 'loc', 'halstead', 'quality', 'six sigma', 'dmaic', 'mccall', 'iso 9126',
    'iso 9001', 'myth', 'brooks', 'webapps', 'risk', 'rmmm', 'module', 'pressman',
    'hughes', 'cotterell', 'rajib mall', 'bcs501', 'sepm', 'feasibility', 'principle',
    'kiss', 'design', 'architecture', 'cohesion', 'coupling', 'modularity', 'pattern',
    'component', 'testing', 'white-box', 'black-box', 'unit test', 'integration test',
    'regression', 'cyclomatic', 'configuration management', 'scm', 'baseline',
    'version control', 'change control', 'maintenance', 'reengineering',
    'reverse engineering', 'metrics', 'earned value', 'evm', 'pert', 'cpm',
    'critical path', 'gantt', 'wbs', 'work breakdown', 'resource allocation',
    'monitoring', 'cleanroom', 'formal methods', 'kanban', 'lean', 'devops',
    'verification', 'chapter', 'section', 'garvin', 'contract', 'hooker',
    'cost-benefit', 'smart', 'adaptive', 'asd',
  ];

  let matchesAny = sepmTerms.some(term => queryLower.includes(term));

  if (!matchesAny && hasActiveIndexedChunks()) {
    const tokens = expandQueryWithSynonyms(trimmed)
      .map(t => t.replace(/[^a-z0-9]/gi, ''))
      .filter(t => t.length >= 3)
      .slice(0, 8);
    if (tokens.length > 0) {
      const hits = searchActiveChunksFts(tokens.map(t => `${t}*`).join(' OR '), 5, 0);
      if (hits.size > 0) {
        matchesAny = true;
      }
    }
  }

  if (!matchesAny) {
    return {
      status: 'out_of_scope',
      valid: false,
      message: 'This topic is not available in the provided SEPM textbook/reference material.',
    };
  }

  return { status: 'valid', valid: true };
}

export function getModuleTitleByNumber(mod: number | null): string {
  switch (mod) {
    case 1: return 'Module 1: Software & Software Engineering Foundations';
    case 2: return 'Module 2: Requirements Engineering & Modeling';
    case 3: return 'Module 3: Agile Development';
    case 4: return 'Module 4: Introduction to Project Management';
    case 5: return 'Module 5: Software Quality & Project Estimation';
    default: return 'Prescribed SEPM Textbook Coverage';
  }
}

export function formatPageRange(start: number | null, end: number | null): string | null {
  if (start === null && end === null) return null;
  if (start !== null && end !== null) {
    return start === end ? `${start}` : `${start}-${end}`;
  }
  return String(start ?? end);
}

function baselineChunkToEvidence(chunk: TextbookChunk, score: number): RetrievedEvidence {
  return {
    id: chunk.id,
    sourceOrigin: 'curated_baseline',
    textbookId: chunk.textbookId,
    textbook: chunk.textbook,
    author: chunk.author,
    edition: chunk.edition,
    module: chunk.module,
    chapter: chunk.chapter,
    chapterTitle: chunk.chapterTitle,
    section: chunk.section,
    sectionTitle: chunk.sectionTitle,
    topic: chunk.topic,
    pdfPageStart: chunk.pdfPageNumber,
    pdfPageEnd: chunk.pdfPageNumber,
    printPageStart: chunk.printedPageNumber,
    printPageEnd: chunk.printedPageNumber,
    content: chunk.content,
    keyTerms: chunk.keyTerms,
    score,
    mermaidDiagram: chunk.mermaidDiagram,
    comparisonTable: chunk.comparisonTable,
  };
}

export function scoreBaselineChunks(query: string, moduleFilter?: number): Array<{ chunk: TextbookChunk; score: number }> {
  const queryLower = query.toLowerCase();
  const tokens = normalizeTokens(queryLower);

  return SEPM_KNOWLEDGE_BASE.map(chunk => {
    if (moduleFilter && moduleFilter !== 0 && chunk.module !== moduleFilter) {
      return { chunk, score: 0 };
    }
    let score = 0;
    const expandedTokens = new Set(tokens);
    tokens.forEach(tok => {
      if (SEPM_SYNONYM_MAP[tok]) {
        SEPM_SYNONYM_MAP[tok].forEach(syn => normalizeTokens(syn).forEach(s => expandedTokens.add(s)));
      }
    });
    Object.entries(SEPM_SYNONYM_MAP).forEach(([key, syns]) => {
      if (queryLower.includes(key)) {
        syns.forEach(syn => normalizeTokens(syn).forEach(s => expandedTokens.add(s)));
      }
    });

    const sectionTitleLower = chunk.sectionTitle.toLowerCase();
    const topicLower = chunk.topic.toLowerCase();
    const contentLower = chunk.content.toLowerCase();

    for (const kw of chunk.keywords) {
      if (queryLower.includes(kw)) score += 12;
    }
    for (const syn of chunk.synonyms) {
      if (queryLower.includes(syn)) score += 9;
    }
    for (const term of chunk.keyTerms) {
      if (queryLower.includes(term.toLowerCase())) score += 8;
    }

    for (const tok of expandedTokens) {
      if (sectionTitleLower.includes(tok)) score += 5;
      if (topicLower.includes(tok)) score += 4;
      if (chunk.keywords.some(k => k.includes(tok))) score += 4;
      if (contentLower.includes(tok)) score += 1.5;
    }

    return { chunk, score };
  }).sort((a, b) => b.score - a.score);
}

export function retrieveBaselinePassages(
  query: string,
  moduleFilter?: number,
  allowedBookIds?: Set<TextbookId>
): RetrievedEvidence[] {
  let scored = scoreBaselineChunks(query, moduleFilter);
  if (allowedBookIds && allowedBookIds.size > 0) {
    scored = scored.filter(s => allowedBookIds.has(s.chunk.textbookId));
  }
  const topScored = scored.filter(s => s.score >= 3);
  if (topScored.length === 0) return [];

  const primary = topScored[0].chunk;
  const results: RetrievedEvidence[] = [baselineChunkToEvidence(primary, topScored[0].score)];
  const seen = new Set<string>([primary.id]);

  for (const item of topScored.slice(1)) {
    if (results.length >= 3) break;
    if (!seen.has(item.chunk.id) && item.score >= topScored[0].score * 0.45) {
      results.push(baselineChunkToEvidence(item.chunk, item.score));
      seen.add(item.chunk.id);
    }
  }

  return results;
}

function deduplicateEvidence(items: RetrievedEvidence[]): RetrievedEvidence[] {
  const seen = new Set<string>();
  const out: RetrievedEvidence[] = [];
  for (const item of items) {
    const key = `${item.textbookId}-${item.chapter}-${item.section}-${item.pdfPageStart}`;
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(item);
  }
  return out;
}

export async function retrieveUnifiedEvidence(
  query: string,
  moduleFilter: number = 0,
  precomputedAnalysis?: QuestionAnalysis,
  aiClient?: GoogleGenAI
): Promise<{
  evidence: RetrievedEvidence[];
  usedFullPdfIndex: boolean;
  missingPdfBooks: TextbookId[];
  analysis: QuestionAnalysis;
}> {
  const analysis = precomputedAnalysis ?? analyzeQuestion(query, moduleFilter);
  const books = getAllTextbooks();
  const pressmanCov = books.find(b => b.id === 'pressman-7e');
  const hughesCov = books.find(b => b.id === 'hughes-6e');

  const pressmanHasIndex = Boolean(pressmanCov && pressmanCov.totalChunks > 0 && pressmanCov.activeIndexVersion > 0);
  const hughesHasIndex = Boolean(hughesCov && hughesCov.totalChunks > 0 && hughesCov.activeIndexVersion > 0);

  const missingPdfBooks: TextbookId[] = [];
  if (!pressmanHasIndex) missingPdfBooks.push('pressman-7e');
  if (!hughesHasIndex) missingPdfBooks.push('hughes-6e');

  const effectiveModule = moduleFilter > 0 ? moduleFilter : analysis.targetModule;

  const wantsPressman = analysis.preferredBooks === 'pressman-7e' || analysis.preferredBooks === 'both';
  const wantsHughes = analysis.preferredBooks === 'hughes-6e' || analysis.preferredBooks === 'both';

  const indexedEvidence: RetrievedEvidence[] = [];
  const shouldSearchIndex =
    (wantsPressman && pressmanHasIndex) ||
    (wantsHughes && hughesHasIndex) ||
    (analysis.preferredBooks === 'hughes-6e' && !hughesHasIndex && pressmanHasIndex && effectiveModule === 0);

  if (shouldSearchIndex) {
    const targetTextbookId: TextbookId | undefined =
      analysis.preferredBooks === 'pressman-7e' && pressmanHasIndex
        ? 'pressman-7e'
        : analysis.preferredBooks === 'hughes-6e' && hughesHasIndex
          ? 'hughes-6e'
          : analysis.preferredBooks === 'both' && !hughesHasIndex && pressmanHasIndex
            ? 'pressman-7e'
            : undefined;

    let primaryHits = await retrieveFromFullPdfIndex(query, {
      moduleFilter: effectiveModule,
      textbookId: targetTextbookId,
      chapterNumbers: analysis.chapterHints.length > 0 ? analysis.chapterHints : undefined,
      sectionPrefixes: analysis.sectionHints.length > 0 ? analysis.sectionHints : undefined,
      includeSummaryChunks: analysis.explicitSummary,
      limit: analysis.taskType === 'ten_marks' || analysis.taskType === 'detailed' || analysis.taskType === 'process' ? 6 : analysis.taskType === 'two_marks' ? 3 : 4,
      aiClient,
    });

    if (primaryHits.length === 0) {
      const expandedTerms = expandQueryWithSynonyms(query).join(' ');
      primaryHits = await retrieveFromFullPdfIndex(`${query} ${expandedTerms}`, {
        moduleFilter: effectiveModule,
        textbookId: targetTextbookId,
        chapterNumbers: analysis.chapterHints.length > 0 ? analysis.chapterHints : undefined,
        includeSummaryChunks: analysis.explicitSummary,
        limit: 5,
        aiClient,
      });
    }

    if (primaryHits.length === 0 && moduleFilter === 0 && effectiveModule > 0) {
      primaryHits = await retrieveFromFullPdfIndex(query, {
        moduleFilter: 0,
        textbookId: targetTextbookId,
        includeSummaryChunks: analysis.explicitSummary,
        limit: 4,
        aiClient,
      });
    }

    if (analysis.preferredBooks === 'both' && pressmanHasIndex && hughesHasIndex && primaryHits.length > 0) {
      const hasPressman = primaryHits.some(h => h.textbookId === 'pressman-7e');
      const hasHughes = primaryHits.some(h => h.textbookId === 'hughes-6e');
      if (!hasPressman || !hasHughes) {
        const otherBook: TextbookId = hasPressman ? 'hughes-6e' : 'pressman-7e';
        const crossHits = await retrieveFromFullPdfIndex(query, {
          moduleFilter: effectiveModule,
          textbookId: otherBook,
          limit: 2,
          aiClient,
        });
        if (crossHits.length > 0 && crossHits[0].score >= 0.45) {
          primaryHits = [...primaryHits.slice(0, 4), ...crossHits.slice(0, 2)];
        }
      }
    }

    indexedEvidence.push(...primaryHits);
  }

  const unuploadedBooks = new Set<TextbookId>(missingPdfBooks);
  let baselineEvidence: RetrievedEvidence[] = [];
  if (wantsHughes && unuploadedBooks.has('hughes-6e')) {
    baselineEvidence = retrieveBaselinePassages(query, effectiveModule, new Set<TextbookId>(['hughes-6e']));
  } else if (indexedEvidence.length === 0 && unuploadedBooks.size > 0) {
    baselineEvidence = retrieveBaselinePassages(query, effectiveModule, unuploadedBooks);
  } else if (indexedEvidence.length === 0) {
    baselineEvidence = retrieveBaselinePassages(query, effectiveModule);
  }

  // Also check curated baseline for Pressman Ch 1 & 2 if the query asks for SDLC / process models / software engineering definition,
  // because the curated baseline contains crisp IEEE definitions & comparison tables alongside PDF chunks.
  const qLower = query.toLowerCase();
  if (
    wantsPressman &&
    /\b(what is software engineering|define software engineering|sdlc|software development life\s*cycle|different software process models|process models)\b/.test(qLower)
  ) {
    const curatedPressman = retrieveBaselinePassages(query, effectiveModule, new Set<TextbookId>(['pressman-7e']));
    if (curatedPressman.length > 0) {
      indexedEvidence.unshift(...curatedPressman.slice(0, 2));
    }
  }

  let combined: RetrievedEvidence[] = [];
  if (analysis.preferredBooks === 'hughes-6e' && !hughesHasIndex) {
    combined = baselineEvidence.length > 0 ? baselineEvidence : indexedEvidence.slice(0, 3);
  } else if (analysis.preferredBooks === 'both') {
    const pressmanPart = indexedEvidence.slice(0, 3);
    const hughesPart = baselineEvidence.slice(0, 2);
    combined = [...hughesPart, ...pressmanPart];
  } else if (indexedEvidence.length > 0) {
    combined = indexedEvidence;
  } else {
    combined = baselineEvidence;
  }

  if (combined.length > 0 && combined.every(e => !e.mermaidDiagram)) {
    const primary = combined[0];
    const matchingBaseline = SEPM_KNOWLEDGE_BASE.find(
      b =>
        b.textbookId === primary.textbookId &&
        b.chapter === primary.chapter &&
        b.mermaidDiagram &&
        normalizeTokens(query).some(tok => b.keywords.some(k => k.includes(tok)) || b.sectionTitle.toLowerCase().includes(tok))
    );
    if (matchingBaseline?.mermaidDiagram) {
      combined[0] = {
        ...combined[0],
        mermaidDiagram: matchingBaseline.mermaidDiagram,
      };
    }
  }

  return {
    evidence: deduplicateEvidence(combined),
    usedFullPdfIndex: indexedEvidence.length > 0,
    missingPdfBooks,
    analysis,
  };
}

export function shouldIncludeDiagram(
  _query: string,
  _chunks: RetrievedEvidence[],
  _analysis: QuestionAnalysis
): boolean {
  return true;
}

export function parseUsedSourceIndices(rawText: string, totalSources: number): { cleanedText: string; usedIndices: number[] } {
  const match = rawText.match(/<!--\s*USED_SOURCES\s*:\s*([0-9,\s]+)\s*-->/i);
  let usedIndices: number[] = [];
  if (match) {
    usedIndices = Array.from(
      new Set(
        match[1]
          .split(',')
          .map(s => Number(s.trim()))
          .filter(n => Number.isInteger(n) && n >= 1 && n <= totalSources)
      )
    );
  }
  const cleanedText = rawText.replace(/<!--\s*USED_SOURCES\s*:[\s\S]*?-->/gi, '').trim();
  return { cleanedText, usedIndices };
}

function validateAndFilterUsedSources(
  answerText: string,
  chunks: RetrievedEvidence[],
  explicitUsedIndices: number[],
  analysis: QuestionAnalysis
): RetrievedEvidence[] {
  const answerLower = answerText.toLowerCase();
  let candidates: RetrievedEvidence[] = [];

  if (explicitUsedIndices.length > 0) {
    candidates = explicitUsedIndices.map(idx => chunks[idx - 1]).filter(Boolean);
  } else {
    candidates = chunks.filter((c, idx) => {
      if (idx === 0) return true;
      const chunkTokens = normalizeTokens(c.content).slice(0, 20);
      if (chunkTokens.length === 0) return false;
      const hits = chunkTokens.filter(t => answerLower.includes(t)).length;
      return hits >= Math.min(4, Math.ceil(chunkTokens.length * 0.3));
    });
  }

  if (candidates.length > 1) {
    const primary = candidates[0];
    const isSingleBook = analysis.preferredBooks !== 'both';
    candidates = candidates.filter(c => {
      if (isSingleBook && c.textbookId !== primary.textbookId) return false;
      if (
        c.textbookId === primary.textbookId &&
        c.chapter !== null &&
        primary.chapter !== null &&
        c.chapter !== primary.chapter &&
        analysis.chapterHints.length > 0 &&
        !analysis.chapterHints.includes(c.chapter)
      ) {
        return false;
      }
      return true;
    });
  }

  return candidates.length > 0 ? candidates : chunks.slice(0, 1);
}

export function buildVerifiedSources(chunks: RetrievedEvidence[]): VerifiedSource[] {
  const seen = new Set<string>();
  const sources: VerifiedSource[] = [];
  for (const c of chunks) {
    const key = `${c.textbookId}-ch${c.chapter ?? 'x'}-sec${c.section || 'x'}-p${c.pdfPageStart ?? 'x'}`;
    if (seen.has(key)) continue;
    seen.add(key);

    const pdfRange = formatPageRange(c.pdfPageStart, c.pdfPageEnd);
    const printRange = formatPageRange(c.printPageStart, c.printPageEnd);

    sources.push({
      id: c.id,
      sourceOrigin: c.sourceOrigin,
      textbookId: c.textbookId,
      module: c.module ?? 0,
      moduleTitle: getModuleTitleByNumber(c.module),
      textbook: c.textbook,
      author: c.author,
      edition: c.edition,
      chapter: c.chapter,
      chapterTitle: c.chapterTitle,
      section: c.section,
      sectionTitle: c.sectionTitle,
      topic: c.topic,
      pdfPage: pdfRange,
      printPage: printRange,
      pdfPageStart: c.pdfPageStart,
      pdfPageEnd: c.pdfPageEnd,
      printPageStart: c.printPageStart,
      printPageEnd: c.printPageEnd,
    });
  }
  return sources;
}

export function extractOnlyMermaidBlock(rawText: string, chunks: RetrievedEvidence[] = []): string {
  const fenced = rawText.match(/```mermaid[\s\S]*?```/i);
  if (fenced) {
    return fenced[0].trim();
  }
  const bareChart = rawText.match(
    /(?:^|\n)\s*((?:flowchart|graph|sequenceDiagram|classDiagram|stateDiagram(?:-v2)?|erDiagram)\b[\s\S]*)/i
  );
  if (bareChart) {
    const cleanedChart = bareChart[1].replace(/```/g, '').trim();
    return `\`\`\`mermaid\n${cleanedChart}\n\`\`\``;
  }
  const refDiagram = chunks.find(c => c.mermaidDiagram && c.mermaidDiagram.trim())?.mermaidDiagram;
  if (refDiagram) {
    return `\`\`\`mermaid\n${refDiagram.trim()}\n\`\`\``;
  }
  return rawText.trim();
}

const FAST_GENERATION_MODELS = [
  'gemini-3.1-flash-lite',
  'gemini-3.5-flash-lite',
  'gemini-4-hydrogen',
] as const;

async function generateWithFastModelFallback(
  ai: GoogleGenAI,
  prompt: string,
  systemInstruction: string
): Promise<string> {
  let lastError: unknown = null;

  for (let i = 0; i < FAST_GENERATION_MODELS.length; i++) {
    try {
      const response = await ai.models.generateContent({
        model: FAST_GENERATION_MODELS[i],
        contents: prompt,
        config: { systemInstruction },
      });
      const raw = response.text?.trim() || '';
      if (raw.length > 10) {
        return raw;
      }
    } catch (err: any) {
      lastError = err;
      const msg = String(err?.message || err);
      const isTransient =
        msg.includes('503') ||
        msg.includes('429') ||
        msg.includes('404') ||
        msg.includes('UNAVAILABLE') ||
        msg.includes('RESOURCE_EXHAUSTED') ||
        msg.includes('quota') ||
        msg.includes('rate');
      if (i < FAST_GENERATION_MODELS.length - 1 && isTransient) {
        await new Promise(r => setTimeout(r, 300 * (i + 1)));
        continue;
      }
      throw err;
    }
  }

  throw lastError instanceof Error ? lastError : new Error('Failed to generate answer from Gemini API.');
}

export async function generateGroundedAnswer(
  ai: GoogleGenAI,
  question: string,
  chunks: RetrievedEvidence[],
  analysis: QuestionAnalysis,
  historyContext: string = ''
): Promise<{ answer: string; usedSources: RetrievedEvidence[]; usedGeneralFallback: boolean }> {
  if (!process.env.GEMINI_API_KEY) {
    throw new Error('GEMINI_API_KEY is not configured on the server.');
  }

  const includeDiagram = shouldIncludeDiagram(question, chunks, analysis);
  const isDiagramOnly = analysis.taskType === 'only_diagram';

  const contextText = chunks
    .map((c, idx) => {
      const pdfRange = formatPageRange(c.pdfPageStart, c.pdfPageEnd);
      const printRange = formatPageRange(c.printPageStart, c.printPageEnd);
      return `Source [${idx + 1}] (${c.sourceOrigin === 'pdf_index' ? 'Indexed Textbook PDF' : 'Prescribed Textbook Baseline'}):
Module: ${c.module !== null ? `${c.module} (${getModuleTitleByNumber(c.module)})` : 'General SEPM Syllabus'}
Textbook: ${c.textbook} (${c.edition}) by ${c.author}
Chapter ${c.chapter ?? 'N/A'}: ${c.chapterTitle} | Section ${c.section || 'N/A'}: ${c.sectionTitle}
Topic: ${c.topic}
Printed Page: ${printRange ?? 'Not verified'} | PDF Page: ${pdfRange ?? 'Not verified'}
Textbook Content:
${c.content}${includeDiagram && c.mermaidDiagram ? `\nTextbook Reference Diagram:\n\`\`\`mermaid\n${c.mermaidDiagram}\n\`\`\`` : ''}${c.comparisonTable ? `\nTextbook Comparison Structure:\n${c.comparisonTable}` : ''}`;
    })
    .join('\n---\n');

  const taskDirective: Record<QuestionTaskType, string> = {
    only_diagram:
      'STRICT DIAGRAM-ONLY MODE: The student asked for ONLY a diagram. Output ONLY ONE clean, valid ```mermaid diagram block grounded in the textbook excerpts (preserving the provided Textbook Reference Diagram when available). Do NOT write ANY headings, titles, intro sentences, bullet points, notes, or explanations before or after the Mermaid block.',
    only_definition:
      'Give ONLY the accurate textbook definition in simple, easy-to-understand English and a brief plain-language explanation (2–3 short sentences) of what it means. No unrelated background or filler.',
    two_marks:
      'STRICT VTU 2-MARK SHORT DEFINITION FORMAT (HARD LIMIT): Write in simple, easy-to-remember words while strictly keeping prose BEFORE the diagram under 80 words: (1) 1–2 short, clear definition sentences, and (2) 2–3 ultra-brief single-line bullet points (max ~15 words each; NO nested sub-bullets). Then include ONE compact `## Diagram / Flowchart` (4–6 nodes max) with a 1-sentence simple explanation.',
    summary:
      'The student explicitly asked for a SUMMARY. Provide a simple, easy-to-read summary using short bullet points covering only the key ideas.',
    short_note:
      'The student asked for a SHORT NOTE. Provide a clear, simple, student-friendly explanation covering the core concept in plain language and short bullets.',
    five_marks:
      'STRICT VTU 5-MARK STRUCTURED POINTS FORMAT: Explain in simple, clear, easy-to-understand English (~150–250 words of prose). Start with a 1–2 sentence plain-English definition, then present 5–6 clear numbered or bulleted points with **bold key terms** (2–3 short lines per point; or a clean comparison table if comparing). Follow with `## Diagram / Flowchart` and a simple 2-sentence explanation.',
    ten_marks:
      'STRICT VTU 10-MARK DETAILED ESSAY FORMAT: Write a complete yet easy-to-understand 10-mark exam answer (~400–650 words of prose) using clear VTU subheadings: `### 1. Simple Introduction & Textbook Definition`, `### 2. Easy Step-by-Step Explanation` (covering all categories, stages, principles, formulas, or examples in simple words, or a full comparison table), and `### 3. Advantages, Limitations & Applications`. Follow with a detailed `## Diagram / Flowchart` and a simple walkthrough.',
    comparison:
      'The student asked to COMPARE / DIFFERENTIATE. Present a simple, easy-to-scan Markdown comparison table first, followed by short, plain-English bullet points explaining the main differences.',
    advantages_disadvantages:
      'The student asked for ADVANTAGES AND DISADVANTAGES (or limitations). Introduce the concept in 1–2 simple sentences, then list ONLY the advantages and disadvantages/limitations in clear, easy-to-read bullet points.',
    process:
      'The student asked to EXPLAIN THE PROCESS / STAGES / LIFE CYCLE. Present the exact sequence of stages in numbered steps, explaining each stage in simple, easy-to-understand language.',
    diagram_focus:
      'Explain the concept in simple, easy-to-understand words and include ONE clean, faithful ```mermaid diagram block representing the exact textbook process/model, followed by a brief plain-English walkthrough of the diagram.',
    detailed:
      'Answer in a SIMPLE, CLEAR, AND EASY-TO-UNDERSTAND way grounded in the textbook excerpts. Start with a 1–2 sentence plain-English definition/overview, then break down the concept into short, clean bullet points or numbered steps with **bold key terms** and a quick intuitive example if helpful. Avoid dense walls of text or unnecessary filler conclusions.',
  };

  const diagramInstruction = isDiagramOnly
    ? `DIAGRAM-ONLY RULE: Output ONLY ONE clean, valid \`\`\`mermaid diagram block (preferring \`flowchart TD\` or \`flowchart LR\`, wrapping any label with parentheses or special characters in quotes like \`A["Label (Info)"]\`). Include ZERO prose, ZERO headings, and ZERO explanation.`
    : includeDiagram
      ? `MANDATORY FOR EVERY QUESTION: Always include a dedicated \`## Diagram / Flowchart\` section with ONE clean, valid \`\`\`mermaid diagram block (preferring \`flowchart TD\` or \`flowchart LR\`, and wrapping any label with parentheses or special characters in quotes like \`A["Label (Info)"]\`) that visually represents the concept, process stages, comparison, or key relationships grounded in the textbook excerpts (preserving the provided Textbook Reference Diagram when available), followed directly below by a simple 1–2 sentence explanation of the diagram. Never omit this section—even for definitions, 2-mark answers, short notes, summaries, advantages/disadvantages, or comparisons.`
      : `Do NOT include any Mermaid diagram or flowchart for this question.`;

  const sdlcTerminologyNote = /\b(sdlc|software\s+development\s+life\s*cycle|life\s*cycle)\b/i.test(question)
    ? `\nTERMINOLOGY NOTE: In Roger S. Pressman (7th Edition), the Software Development Life Cycle (SDLC) is presented as the "Software Process" / "Generic Process Framework" (Communication, Planning, Modeling, Construction, Deployment + Umbrella Activities) and the "Classic Life Cycle" (Waterfall Model). Use the provided Chapter 2 textbook excerpts directly to explain SDLC.`
    : '';

  const systemInstruction = `You are SEPM Intelligence, an academic Software Engineering & Project Management (SEPM) textbook assistant.

STRICT ACCURACY, SIMPLICITY & GROUNDING RULES:
1. Understand the student's exact question ("${question}") and subject ("${analysis.coreSubject}") FIRST. Answer ONLY what was asked.${sdlcTerminologyNote}
2. Explain everything in a SIMPLE, CLEAR, AND EASY-TO-UNDERSTAND way (unless Diagram-Only mode is active): use plain, student-friendly sentences, short bullet points, and clear formatting. Keep the required textbook technical terms (Roger S. Pressman 7th Edition and Hughes, Cotterell & Mall 6th Edition) accurate, and briefly clarify any complex term in simple words.
3. NEVER invent textbook answers, fake page numbers, or cite excerpts that do not directly answer the question. Ignore any excerpt sentences unrelated to "${question}".
4. NEVER mix unrelated subjects into the answer.
5. DO NOT generate unnecessary study tips, generic conclusions, or filler paragraphs after answering the question.
6. Give ONLY the answer relevant to the question.
7. ONLY if the Retrieved Textbook Excerpts genuinely do NOT cover the concept at all (even under equivalent textbook terminology), start your response with:
   "This topic is not available in the provided SEPM textbook/reference material."
   ${isDiagramOnly ? 'And output ONLY a clean ```mermaid diagram block for the topic if it is a valid SEPM concept, with NO prose explanation.' : 'And if the question is genuinely about Software Engineering or Project Management, add a clearly separated section titled `### General SEPM Knowledge (Not from Textbook)` below it. Never present general knowledge as textbook content.'}
8. If the question is ambiguous, ask the student to clarify it instead of guessing.
9. TASK INSTRUCTION: ${taskDirective[analysis.taskType]}
10. DIAGRAM RULE: ${diagramInstruction}
11. CITATION TRACKING: At the very end of your response, output a single HTML comment listing ONLY the 1-based Source numbers you actually used (or \`none\` if the topic was not in the textbook excerpts), e.g.:
<!-- USED_SOURCES: 1, 2 -->`;

  const weightageBanner = isDiagramOnly
    ? '\n\nMANDATORY OUTPUT MODE: DIAGRAM ONLY. Return ONLY the ```mermaid ... ``` block and nothing else.'
    : analysis.marks === 2
      ? '\n\nMANDATORY EXAM WEIGHTAGE: VTU 2-MARK SHORT ANSWER. Obey the 80-word prose limit strictly in simple words—do NOT write a long list or detailed multi-point essay even if the question says "explain". Include a compact 4–6 node Mermaid diagram.'
      : analysis.marks === 5
        ? '\n\nMANDATORY EXAM WEIGHTAGE: VTU 5-MARK STRUCTURED ANSWER. Target ~150–250 words in simple, easy-to-understand points (5–6 structured points) and a Mermaid diagram.'
        : analysis.marks === 10
          ? '\n\nMANDATORY EXAM WEIGHTAGE: VTU 10-MARK DETAILED ESSAY. Target ~400–650 words in clear, easy-to-understand VTU essay subheadings, complete textbook details, and a detailed Mermaid diagram.'
          : '';

  const prompt = `${historyContext ? `Recent Conversation Context:\n${historyContext}\n\n` : ''}Retrieved Textbook Excerpts:
${contextText}

Student Question: ${question}${weightageBanner}`;

  const raw = await generateWithFastModelFallback(ai, prompt, systemInstruction);
  const { cleanedText, usedIndices } = parseUsedSourceIndices(raw, chunks.length);
  let finalText = cleanedText;
  const notInTextbook = finalText.includes('This topic is not available in the provided SEPM textbook/reference material.');
  if (isDiagramOnly && !notInTextbook) {
    finalText = extractOnlyMermaidBlock(finalText, chunks);
  } else if (isDiagramOnly && notInTextbook) {
    const onlyChart = extractOnlyMermaidBlock(finalText, []);
    finalText = onlyChart.startsWith('```mermaid')
      ? `This topic is not available in the provided SEPM textbook/reference material.\n\n${onlyChart}`
      : finalText;
  } else if (!includeDiagram) {
    finalText = finalText
      .replace(/##\s*Diagram\s*\/?\s*Flowchart[\s\S]*?(?=\n##\s|$)/gi, '')
      .replace(/```mermaid[\s\S]*?```/gi, '')
      .trim();
  }
  const usedSources = notInTextbook ? [] : validateAndFilterUsedSources(finalText, chunks, usedIndices, analysis);
  return { answer: finalText, usedSources, usedGeneralFallback: notInTextbook };
}

export async function generateGeneralSepmFallbackAnswer(
  ai: GoogleGenAI,
  question: string,
  historyContext: string = '',
  analysis?: QuestionAnalysis
): Promise<string> {
  if (!process.env.GEMINI_API_KEY) {
    throw new Error('GEMINI_API_KEY is not configured on the server.');
  }

  const isDiagramOnly = analysis?.taskType === 'only_diagram';

  const weightageRule =
    analysis?.marks === 2
      ? ' Format as a VTU 2-Mark Short Answer in simple words (under 80 words of prose: crisp definition + 2–3 brief 1-line bullets, plus a compact 4–6 node Mermaid diagram).'
      : analysis?.marks === 5
        ? ' Format as a VTU 5-Mark Structured Answer in simple words (~150–250 words: short definition + 5–6 structured points, plus a Mermaid diagram).'
        : analysis?.marks === 10
          ? ' Format as a VTU 10-Mark Detailed Essay in simple words (~400–650 words with subheadings, full details, advantages/limitations, plus a detailed Mermaid diagram).'
          : '';

  const systemInstruction = isDiagramOnly
    ? `You are SEPM Intelligence, an academic Software Engineering & Project Management assistant.
The student requested ONLY a diagram for a SEPM-related concept that could not be found in the retrieved textbook excerpts.
Output ONLY the exact notice line:
This topic is not available in the provided SEPM textbook/reference material.

Followed directly by ONE clean, valid \`\`\`mermaid diagram block (\`flowchart TD\` or \`flowchart LR\`, wrapping any label with parentheses or special characters in quotes). Do NOT add any explanation, headings, or extra text.`
    : `You are SEPM Intelligence, an academic Software Engineering & Project Management assistant.
The student asked a SEPM-related question whose specific topic could not be found in the retrieved textbook excerpts.
You MUST begin your response with the exact line:
This topic is not available in the provided SEPM textbook/reference material.

Then, leave a blank line and provide a separate, clearly labelled section starting with:
### General SEPM Knowledge (Not from Provided Textbook)

In that section, explain the SEPM concept in a SIMPLE, CLEAR, AND EASY-TO-UNDERSTAND way using plain English, short sentences, and clean bullet points,${weightageRule} AND include a dedicated \`## Diagram / Flowchart\` section with ONE clean, valid \`\`\`mermaid diagram block (e.g., \`flowchart TD\` or \`flowchart LR\`) illustrating the concept or flow, followed by a brief simple explanation below it. Do NOT claim it comes from Pressman or Hughes, and do NOT add unnecessary filler conclusions.`;

  const prompt = `${historyContext ? `Recent Conversation Context:\n${historyContext}\n\n` : ''}Student Question: ${question}`;

  const text = await generateWithFastModelFallback(ai, prompt, systemInstruction);
  if (isDiagramOnly) {
    const onlyChart = extractOnlyMermaidBlock(text, []);
    if (onlyChart.startsWith('```mermaid')) {
      return `This topic is not available in the provided SEPM textbook/reference material.\n\n${onlyChart}`;
    }
  }
  if (!text.includes('This topic is not available in the provided SEPM textbook/reference material.')) {
    return `This topic is not available in the provided SEPM textbook/reference material.\n\n### General SEPM Knowledge (Not from Provided Textbook)\n\n${text}`;
  }
  return text;
}
