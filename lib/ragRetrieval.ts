import { GoogleGenAI } from '@google/genai';
import {
  CANONICAL_TEXTBOOKS,
  IndexedChunkRecord,
  TextbookId,
  getActiveChunks,
  getAdjacentChunk,
  searchActiveChunksFts,
} from './ragDatabase.ts';

export interface RetrievedEvidence {
  id: string;
  sourceOrigin: 'pdf_index' | 'curated_baseline';
  textbookId: TextbookId;
  textbook: string;
  author: string;
  edition: string;
  module: number | null;
  chapter: number | null;
  chapterTitle: string;
  section: string;
  sectionTitle: string;
  topic: string;
  pdfPageStart: number | null;
  pdfPageEnd: number | null;
  printPageStart: number | null;
  printPageEnd: number | null;
  content: string;
  keyTerms: string[];
  score: number;
  mermaidDiagram?: string;
  comparisonTable?: string;
}

const STOP_WORDS = new Set([
  'what', 'is', 'are', 'the', 'of', 'in', 'and', 'or', 'to', 'a', 'an', 'for', 'with',
  'explain', 'define', 'describe', 'discuss', 'write', 'short', 'note', 'notes', 'summary',
  'summarize', 'brief', 'detailed', 'detail', 'marks', 'mark', 'give', 'only', 'answer', 'about',
  'how', 'does', 'do', 'why', 'between', 'compare', 'differentiate', 'difference', 'differences',
  'contrast', 'versus', 'vs', 'diagram', 'flowchart', 'neat', 'example', 'examples', 'its',
  'their', 'from', 'by', 'as', 'on', 'into', 'than', 'that', 'this', 'which', 'relevant',
  'models', 'model', 'activities', 'covered', 'practices', 'practice', 'advantages', 'disadvantages',
  'merits', 'demerits', 'limitations', 'characteristics', 'features',
]);

const SEPM_SYNONYMS: [RegExp, string[]][] = [
  [/\b(?:sdlc|software\s+development\s+life\s*cycle|life\s*cycle|classic\s*life\s*cycle)\b/i, ['waterfall', 'process model', 'prescriptive', 'framework', 'communication', 'planning', 'modeling', 'construction', 'deployment']],
  [/\bwaterfall\b/i, ['classic life cycle', 'v-model', 'prescriptive', 'sequential']],
  [/\b(?:re|requirements?\s+engineering)\b/i, ['inception', 'elicitation', 'elaboration', 'negotiation', 'specification', 'validation']],
  [/\b(?:qfd)\b/i, ['quality function deployment', 'normal', 'expected', 'exciting']],
  [/\b(?:xp)\b/i, ['extreme programming', 'agile', 'pair programming', 'refactoring', 'user stories']],
  [/\b(?:tdd)\b/i, ['test-driven development', 'unit tests', 'refactoring']],
  [/\b(?:spm|project\s+management)\b/i, ['software project management', 'feasibility', 'planning', 'execution', 'business case']],
  [/\b(?:risk\s+management|software\s+risk|rmmm)\b/i, ['reactive', 'proactive', 'risk identification', 'risk projection', 'risk mitigation', 'monitoring', 'management']],
  [/\b(?:software\s+testing|testing\s+strategies|white[- ]box|black[- ]box)\b/i, ['unit testing', 'integration testing', 'validation testing', 'verification', 'basis path', 'equivalence partitioning']],
  [/\b(?:npv|irr|roi|payback)\b/i, ['net present value', 'internal rate of return', 'return on investment', 'cost-benefit', 'discount rate']],
  [/\b(?:cocomo|kdsi|fp|loc)\b/i, ['estimation', 'constructive cost model', 'function point', 'lines of code', 'decomposition']],
  [/\b(?:iso\s*9126|mccall|six\s*sigma|sqa)\b/i, ['software quality', 'quality model', 'product quality', 'process quality', 'defects']],
  [/\b(?:uml|dfd|erd|crc)\b/i, ['modeling', 'use case', 'activity diagram', 'state diagram', 'class diagram', 'data flow']],
];

export function tokenizeSearchTerms(text: string): string[] {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9\s-]/g, ' ')
    .split(/\s+/)
    .map(t => t.trim())
    .filter(t => t.length >= 2 && !STOP_WORDS.has(t));
}

export function expandQueryWithSynonyms(query: string): string[] {
  const expanded = new Set<string>(tokenizeSearchTerms(query));
  for (const [pattern, additions] of SEPM_SYNONYMS) {
    if (pattern.test(query)) {
      for (const add of additions) {
        tokenizeSearchTerms(add).forEach(tok => expanded.add(tok));
      }
    }
  }
  return Array.from(expanded);
}

function extractCorePhrases(query: string): string[] {
  const tokens = tokenizeSearchTerms(query);
  const phrases: string[] = [];
  if (tokens.length >= 2 && tokens.length <= 5) {
    phrases.push(tokens.join(' '));
  }
  for (let i = 0; i < tokens.length - 1; i++) {
    phrases.push(`${tokens[i]} ${tokens[i + 1]}`);
  }
  return Array.from(new Set(phrases));
}

function cosineSimilarity(a: number[], b: number[]): number {
  if (!a || !b || a.length !== b.length || a.length === 0) return 0;
  let dot = 0;
  let magA = 0;
  let magB = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    magA += a[i] * a[i];
    magB += b[i] * b[i];
  }
  const denom = Math.sqrt(magA) * Math.sqrt(magB);
  return denom > 0 ? dot / denom : 0;
}

const queryEmbeddingCache = new Map<string, number[]>();

async function embedQuery(query: string, aiClient?: GoogleGenAI): Promise<number[] | null> {
  if (!aiClient || !process.env.GEMINI_API_KEY) return null;
  const cacheKey = query.trim().toLowerCase();
  const cached = queryEmbeddingCache.get(cacheKey);
  if (cached) return cached;

  try {
    const res = await Promise.race([
      aiClient.models.embedContent({
        model: 'gemini-embedding-2',
        contents: query,
      }),
      new Promise<null>(resolve => setTimeout(() => resolve(null), 1500)),
    ]);
    if (!res) return null;
    const vec = res.embeddings?.[0]?.values;
    if (Array.isArray(vec) && vec.length > 0) {
      if (queryEmbeddingCache.size >= 64) {
        const firstKey = queryEmbeddingCache.keys().next().value;
        if (firstKey !== undefined) queryEmbeddingCache.delete(firstKey);
      }
      queryEmbeddingCache.set(cacheKey, vec);
      return vec;
    }
    return null;
  } catch {
    return null;
  }
}

function buildFtsOrQuery(tokens: string[]): string {
  const safe = tokens
    .map(t => t.replace(/[^a-z0-9]/gi, ''))
    .filter(t => t.length >= 2)
    .slice(0, 12);
  if (safe.length === 0) return '';
  return safe.map(t => `${t}*`).join(' OR ');
}

function chunkToEvidence(chunk: IndexedChunkRecord, score: number): RetrievedEvidence {
  const meta = CANONICAL_TEXTBOOKS[chunk.textbookId];
  return {
    id: chunk.id,
    sourceOrigin: 'pdf_index',
    textbookId: chunk.textbookId,
    textbook: meta.title,
    author: meta.author,
    edition: meta.edition,
    module: chunk.module,
    chapter: chunk.chapterNumber,
    chapterTitle: chunk.chapterTitle,
    section: chunk.sectionNumber,
    sectionTitle: chunk.sectionTitle,
    topic: chunk.topic,
    pdfPageStart: chunk.pdfPageStart,
    pdfPageEnd: chunk.pdfPageEnd,
    printPageStart: chunk.printedPageStart,
    printPageEnd: chunk.printedPageEnd,
    content: chunk.content,
    keyTerms: chunk.keyTerms,
    score,
  };
}

export async function retrieveFromFullPdfIndex(
  query: string,
  options?: {
    moduleFilter?: number;
    textbookId?: TextbookId;
    chapterNumbers?: number[];
    sectionPrefixes?: string[];
    includeSummaryChunks?: boolean;
    limit?: number;
    aiClient?: GoogleGenAI;
  }
): Promise<RetrievedEvidence[]> {
  const moduleFilter = options?.moduleFilter ?? 0;
  const chapterNumbers = options?.chapterNumbers;
  const sectionPrefixes = options?.sectionPrefixes;
  const includeSummaryChunks = Boolean(options?.includeSummaryChunks);
  const limit = options?.limit ?? 6;

  let allChunks = getActiveChunks({
    textbookId: options?.textbookId,
    moduleFilter,
    chapterNumbers,
    includeSummaryChunks,
  });

  // If explicit chapter filter yielded nothing, broaden gracefully to moduleFilter
  if (allChunks.length === 0 && chapterNumbers && chapterNumbers.length > 0) {
    allChunks = getActiveChunks({
      textbookId: options?.textbookId,
      moduleFilter,
      includeSummaryChunks,
    });
  }

  if (allChunks.length === 0) return [];

  const queryTokens = tokenizeSearchTerms(query);
  const expandedTokens = expandQueryWithSynonyms(query);
  const corePhrases = extractCorePhrases(query);
  const ftsQuery = buildFtsOrQuery(expandedTokens);
  const ftsScores = searchActiveChunksFts(ftsQuery, 60, moduleFilter, {
    chapterNumbers,
    includeSummaryChunks,
  });
  const hasAnyChunkEmbeddings = allChunks.some(c => Array.isArray(c.embedding) && c.embedding.length > 0);
  const queryVec = hasAnyChunkEmbeddings ? await embedQuery(query, options?.aiClient) : null;

  interface ScoredChunk {
    chunk: IndexedChunkRecord;
    score: number;
    headingHits: number;
    exactTitleMatch: boolean;
    matchedCoreTokens: number;
  }

  const scored: ScoredChunk[] = [];

  for (const c of allChunks) {
    // Skip ultra-short / boilerplate-only / Table of Contents chunks
    if (c.content.trim().length < 80) continue;

    const sectionTitleLower = c.sectionTitle.toLowerCase();
    const chapterTitleLower = c.chapterTitle.toLowerCase();
    const headingBlob = `${chapterTitleLower} ${sectionTitleLower} ${c.topic.toLowerCase()} ${c.keyTerms.join(' ').toLowerCase()}`;
    const contentLower = c.content.toLowerCase();
    if (contentLower.includes('table of contents') || /^\s*[xvi]+\s+table\s+of\s+contents/i.test(c.content)) continue;

    const semanticScore =
      queryVec && c.embedding ? Math.max(0, cosineSimilarity(queryVec, c.embedding)) : 0;
    const ftsScore = ftsScores.get(c.id) || 0;

    let matchedCoreTokens = 0;
    let headingHits = 0;
    for (const tok of queryTokens) {
      if (headingBlob.includes(tok)) {
        headingHits += 1;
        matchedCoreTokens += 1;
      } else if (contentLower.includes(tok)) {
        matchedCoreTokens += 1;
      }
    }

    let expandedHits = 0;
    for (const tok of expandedTokens) {
      if (headingBlob.includes(tok) || contentLower.includes(tok)) {
        expandedHits += 1;
      }
    }

    let exactPhraseBoost = 0;
    let exactTitleMatch = false;
    for (const phrase of corePhrases) {
      if (sectionTitleLower.includes(phrase) || chapterTitleLower.includes(phrase)) {
        exactPhraseBoost += 0.55;
        exactTitleMatch = true;
      } else if (contentLower.includes(phrase)) {
        exactPhraseBoost += 0.22;
      }
    }

    let sectionHintBoost = 0;
    if (sectionPrefixes && sectionPrefixes.length > 0) {
      if (sectionPrefixes.some(pref => c.sectionNumber === pref || c.sectionNumber.startsWith(`${pref}.`))) {
        sectionHintBoost = 0.45;
        exactTitleMatch = true;
      }
    }

    const tokenCoverage = queryTokens.length > 0 ? matchedCoreTokens / queryTokens.length : 0;
    const expandedCoverage = expandedTokens.length > 0 ? expandedHits / expandedTokens.length : 0;
    const headingBoost = Math.min(0.45, headingHits * 0.16);

    // Penalize chapter-opener story/quote pages ("Key Concepts...") when section content exists
    const isChapterOpener = c.sectionNumber.endsWith('.0') && contentLower.includes('k e y') && contentLower.includes('c o n c e p t s');
    const openerPenalty = isChapterOpener ? 0.22 : 0;

    // Keep lexical+FTS baseline consistent across chunks with and without stored embeddings,
    // and add bounded semantic similarity bonus when available.
    const baseLexicalScore =
      ftsScore * 0.36 +
      tokenCoverage * 0.34 +
      expandedCoverage * 0.12 +
      headingBoost +
      exactPhraseBoost +
      sectionHintBoost -
      openerPenalty;

    const combinedScore = baseLexicalScore + (queryVec && c.embedding ? semanticScore * 0.35 : 0);

    if (combinedScore > 0.22 && (matchedCoreTokens >= 1 || ftsScore > 0 || semanticScore >= 0.62)) {
      scored.push({
        chunk: c,
        score: combinedScore,
        headingHits,
        exactTitleMatch,
        matchedCoreTokens,
      });
    }
  }

  if (scored.length === 0) return [];

  scored.sort((a, b) => b.score - a.score);

  const top = scored[0];
  const topIsThreePartSub = top.chunk.sectionNumber.split('.').length >= 3;
  const topSectionPrefix = top.chunk.sectionNumber.split('.').slice(0, topIsThreePartSub ? 3 : 2).join('.');
  const isStrongFocusedHit = top.exactTitleMatch || top.headingHits >= Math.max(1, Math.min(2, queryTokens.length));

  // Coherence filter: retain chunks that either stay within the winning topic/section
  // or genuinely cross a high relevance threshold (never pull weak unrelated sections/chapters).
  const coherentCandidates = scored.filter(item => {
    const sameChapter = item.chunk.chapterNumber === top.chunk.chapterNumber;
    const itemPrefix = item.chunk.sectionNumber.split('.').slice(0, topIsThreePartSub ? 3 : 2).join('.');
    const sameExactSection = itemPrefix === topSectionPrefix;

    if (sameExactSection) {
      return item.score >= top.score * 0.45;
    }
    if (sameChapter) {
      if (top.exactTitleMatch && topIsThreePartSub) {
        return item.score >= top.score * 0.85 && item.exactTitleMatch;
      }
      return item.score >= Math.max(0.42, top.score * 0.68);
    }
    // Cross-chapter hits must be genuinely high-scoring and share exact heading/core overlap
    if (isStrongFocusedHit) {
      return item.score >= top.score * 0.86 && (item.exactTitleMatch || item.headingHits >= 1);
    }
    return item.score >= Math.max(0.50, top.score * 0.76) && item.matchedCoreTokens >= Math.min(2, queryTokens.length);
  });

  const selected: ScoredChunk[] = [];
  const selectedIds = new Set<string>();

  for (const item of coherentCandidates) {
    if (selected.length >= limit) break;
    if (selectedIds.has(item.chunk.id)) continue;
    selected.push(item);
    selectedIds.add(item.chunk.id);
  }

  // Context completion: if the winning hit is a focused subsection (e.g. 2.3.1 Waterfall Model),
  // pull contiguous chunks in the EXACT same section so explanations aren't truncated mid-list.
  if (selected.length > 0 && selected.length < limit) {
    const primary = selected[0].chunk;
    const sameSectionChunks = allChunks
      .filter(
        c =>
          c.textbookId === primary.textbookId &&
          c.chapterNumber === primary.chapterNumber &&
          c.sectionNumber === primary.sectionNumber &&
          !selectedIds.has(c.id)
      )
      .slice(0, 3);

    for (const sc of sameSectionChunks) {
      if (selected.length >= limit) break;
      selected.push({
        chunk: sc,
        score: selected[0].score * 0.9,
        headingHits: selected[0].headingHits,
        exactTitleMatch: true,
        matchedCoreTokens: selected[0].matchedCoreTokens,
      });
      selectedIds.add(sc.id);
    }

    // Also inspect immediate neighbors if still short and in the exact same chapter & section
    const neighbors = [
      getAdjacentChunk(primary.textbookId, primary.indexVersion, primary.chunkIndex - 1),
      getAdjacentChunk(primary.textbookId, primary.indexVersion, primary.chunkIndex + 1),
    ];
    for (const n of neighbors) {
      if (
        n &&
        (n.chunkKind || 'explanatory') === 'explanatory' &&
        !selectedIds.has(n.id) &&
        n.chapterNumber === primary.chapterNumber &&
        n.sectionNumber === primary.sectionNumber &&
        selected.length < limit
      ) {
        selected.push({
          chunk: n,
          score: selected[0].score * 0.88,
          headingHits: selected[0].headingHits,
          exactTitleMatch: true,
          matchedCoreTokens: selected[0].matchedCoreTokens,
        });
        selectedIds.add(n.id);
      }
    }
  }

  // Order chunks cleanly: highest scoring primary cluster first, ordered by textbook chunk sequence within same chapter
  selected.sort((a, b) => {
    if (a.chunk.chapterNumber === b.chunk.chapterNumber) {
      return a.chunk.chunkIndex - b.chunk.chunkIndex;
    }
    return b.score - a.score;
  });

  return selected.map(s => chunkToEvidence(s.chunk, s.score));
}
