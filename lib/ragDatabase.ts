import { DatabaseSync } from 'node:sqlite';
import fs from 'node:fs';
import path from 'node:path';

export type TextbookId = 'pressman-7e' | 'hughes-6e';

export type IndexStatus = 'not_uploaded' | 'processing' | 'ready' | 'partial' | 'failed';

export interface TextbookRecord {
  id: TextbookId;
  title: string;
  author: string;
  edition: string;
  filePath: string | null;
  fileName: string | null;
  fileSize: number;
  totalPdfPages: number;
  pagesExtracted: number;
  pagesOcr: number;
  pagesFailed: number;
  pagesIndexed: number;
  totalChunks: number;
  indexStatus: IndexStatus;
  progressMessage: string;
  currentPage: number;
  lastIndexedAt: number | null;
  activeIndexVersion: number;
  lastError: string | null;
}

export interface TextbookPageRecord {
  textbookId: TextbookId;
  pdfPageNumber: number;
  bookTitle: string;
  author: string;
  edition: string;
  printedPageNumber: number | null;
  chapterNumber: number | null;
  chapterTitle: string;
  sectionNumber: string;
  sectionTitle: string;
  syllabusModule: number | null;
  extractedContent: string;
  extractionMethod: 'text' | 'ocr' | 'failed';
  extractionStatus: 'success' | 'ocr_success' | 'failed';
  needsOcr: boolean;
  hasFigures: boolean;
  errorMessage: string | null;
  updatedAt: number;
}

export type ChunkKind = 'explanatory' | 'summary' | 'front_matter' | 'back_matter';

export interface IndexedChunkRecord {
  id: string;
  textbookId: TextbookId;
  indexVersion: number;
  chunkIndex: number;
  module: number | null;
  chapterNumber: number | null;
  chapterTitle: string;
  sectionNumber: string;
  sectionTitle: string;
  topic: string;
  chunkKind?: ChunkKind;
  pdfPageStart: number;
  pdfPageEnd: number;
  printedPageStart: number | null;
  printedPageEnd: number | null;
  content: string;
  keyTerms: string[];
  embedding: number[] | null;
  tokenCount: number;
  createdAt: number;
}

export interface ChapterCoverageRow {
  chapterNumber: number | null;
  chapterTitle: string;
  syllabusModule: number | null;
  pagesCount: number;
  ocrPagesCount: number;
  failedPagesCount: number;
  chunksCount: number;
  pdfPageStart: number;
  pdfPageEnd: number;
  printedPageStart: number | null;
  printedPageEnd: number | null;
}

export const CANONICAL_TEXTBOOKS: Record<
  TextbookId,
  { id: TextbookId; title: string; author: string; edition: string }
> = {
  'pressman-7e': {
    id: 'pressman-7e',
    title: "Software Engineering: A Practitioner's Approach",
    author: 'Roger S. Pressman',
    edition: '7th Edition',
  },
  'hughes-6e': {
    id: 'hughes-6e',
    title: 'Software Project Management',
    author: 'Bob Hughes, Mike Cotterell & Rajib Mall',
    edition: '6th Edition',
  },
};

export function mapChapterToModule(textbookId: TextbookId, chapterNumber: number | null): number | null {
  if (!chapterNumber) return null;
  if (textbookId === 'pressman-7e') {
    if (chapterNumber === 1 || chapterNumber === 2) return 1;
    if (chapterNumber === 3 || chapterNumber === 4) return 3;
    if (chapterNumber >= 5 && chapterNumber <= 7) return 2;
    if (chapterNumber === 24) return 4;
    if (chapterNumber === 26 || (chapterNumber >= 14 && chapterNumber <= 16) || chapterNumber === 25) return 5;
    return null;
  }
  if (textbookId === 'hughes-6e') {
    if (chapterNumber === 1 || chapterNumber === 2 || chapterNumber === 3 || chapterNumber === 7) return 4;
    if (chapterNumber === 13) return 5;
    return null;
  }
  return null;
}

const DATA_DIR = path.join(process.cwd(), 'data');
export const TEXTBOOKS_UPLOAD_DIR = path.join(DATA_DIR, 'textbooks');
const DB_FILE = path.join(DATA_DIR, 'sepm_rag.sqlite');

fs.mkdirSync(TEXTBOOKS_UPLOAD_DIR, { recursive: true });

export const db = new DatabaseSync(DB_FILE);

db.exec(`
  PRAGMA journal_mode = WAL;
  PRAGMA synchronous = NORMAL;

  CREATE TABLE IF NOT EXISTS textbooks (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    author TEXT NOT NULL,
    edition TEXT NOT NULL,
    file_path TEXT,
    file_name TEXT,
    file_size INTEGER DEFAULT 0,
    total_pdf_pages INTEGER DEFAULT 0,
    pages_extracted INTEGER DEFAULT 0,
    pages_ocr INTEGER DEFAULT 0,
    pages_failed INTEGER DEFAULT 0,
    pages_indexed INTEGER DEFAULT 0,
    total_chunks INTEGER DEFAULT 0,
    index_status TEXT DEFAULT 'not_uploaded',
    progress_message TEXT DEFAULT '',
    current_page INTEGER DEFAULT 0,
    last_indexed_at INTEGER,
    active_index_version INTEGER DEFAULT 0,
    last_error TEXT
  );

  CREATE TABLE IF NOT EXISTS textbook_pages (
    textbook_id TEXT NOT NULL,
    pdf_page_number INTEGER NOT NULL,
    book_title TEXT NOT NULL,
    author TEXT NOT NULL,
    edition TEXT NOT NULL,
    printed_page_number INTEGER,
    chapter_number INTEGER,
    chapter_title TEXT DEFAULT '',
    section_number TEXT DEFAULT '',
    section_title TEXT DEFAULT '',
    syllabus_module INTEGER,
    extracted_content TEXT NOT NULL,
    extraction_method TEXT NOT NULL,
    extraction_status TEXT NOT NULL,
    needs_ocr INTEGER DEFAULT 0,
    has_figures INTEGER DEFAULT 0,
    error_message TEXT,
    updated_at INTEGER NOT NULL,
    PRIMARY KEY (textbook_id, pdf_page_number)
  );

  CREATE INDEX IF NOT EXISTS idx_pages_book_status ON textbook_pages (textbook_id, extraction_status);
  CREATE INDEX IF NOT EXISTS idx_pages_book_chapter ON textbook_pages (textbook_id, chapter_number);

  CREATE TABLE IF NOT EXISTS textbook_chunks (
    id TEXT PRIMARY KEY,
    textbook_id TEXT NOT NULL,
    index_version INTEGER NOT NULL,
    chunk_index INTEGER NOT NULL,
    module INTEGER,
    chapter_number INTEGER,
    chapter_title TEXT NOT NULL,
    section_number TEXT NOT NULL,
    section_title TEXT NOT NULL,
    topic TEXT NOT NULL,
    pdf_page_start INTEGER NOT NULL,
    pdf_page_end INTEGER NOT NULL,
    printed_page_start INTEGER,
    printed_page_end INTEGER,
    content TEXT NOT NULL,
    key_terms TEXT NOT NULL,
    embedding TEXT,
    token_count INTEGER NOT NULL,
    created_at INTEGER NOT NULL,
    chunk_kind TEXT DEFAULT 'explanatory'
  );

  CREATE INDEX IF NOT EXISTS idx_chunks_active ON textbook_chunks (textbook_id, index_version, chunk_index);
  CREATE INDEX IF NOT EXISTS idx_chunks_module ON textbook_chunks (textbook_id, index_version, module);

  CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    chunk_id UNINDEXED,
    textbook_id UNINDEXED,
    index_version UNINDEXED,
    chapter_title,
    section_title,
    topic,
    content,
    key_terms
  );
`);

// Ensure chunk_kind column exists on older SQLite databases
try {
  const cols: any[] = db.prepare(`PRAGMA table_info(textbook_chunks)`).all();
  if (!cols.some(c => c.name === 'chunk_kind')) {
    db.exec(`ALTER TABLE textbook_chunks ADD COLUMN chunk_kind TEXT DEFAULT 'explanatory'`);
  }
} catch {
  // Ignore if already present
}

// Seed canonical textbooks if not present
const insertSeedStmt = db.prepare(`
  INSERT OR IGNORE INTO textbooks (id, title, author, edition, index_status, progress_message)
  VALUES (?, ?, ?, ?, 'not_uploaded', ?)
`);

for (const book of Object.values(CANONICAL_TEXTBOOKS)) {
  const defaultMsg =
    book.id === 'pressman-7e'
      ? 'Bundled Pressman 7th Edition PDF ready for indexing'
      : 'Built-in Hughes 6th Edition curated baseline active';
  insertSeedStmt.run(book.id, book.title, book.author, book.edition, defaultMsg);
}

// Recover from interrupted processing on unexpected restart
db.prepare(`
  UPDATE textbooks
  SET index_status = CASE WHEN active_index_version > 0 THEN 'partial' ELSE 'failed' END,
      progress_message = 'Previous indexing interrupted before completion; you can re-index safely.'
  WHERE index_status = 'processing'
`).run();

function mapTextbookRow(row: any): TextbookRecord {
  return {
    id: row.id as TextbookId,
    title: row.title,
    author: row.author,
    edition: row.edition,
    filePath: row.file_path ?? null,
    fileName: row.file_name ?? null,
    fileSize: Number(row.file_size ?? 0),
    totalPdfPages: Number(row.total_pdf_pages ?? 0),
    pagesExtracted: Number(row.pages_extracted ?? 0),
    pagesOcr: Number(row.pages_ocr ?? 0),
    pagesFailed: Number(row.pages_failed ?? 0),
    pagesIndexed: Number(row.pages_indexed ?? 0),
    totalChunks: Number(row.total_chunks ?? 0),
    indexStatus: (row.index_status || 'not_uploaded') as IndexStatus,
    progressMessage: row.progress_message || '',
    currentPage: Number(row.current_page ?? 0),
    lastIndexedAt: row.last_indexed_at !== null && row.last_indexed_at !== undefined ? Number(row.last_indexed_at) : null,
    activeIndexVersion: Number(row.active_index_version ?? 0),
    lastError: row.last_error ?? null,
  };
}

export function getTextbookRecord(id: TextbookId): TextbookRecord | null {
  const row = db.prepare('SELECT * FROM textbooks WHERE id = ?').get(id);
  return row ? mapTextbookRow(row) : null;
}

export function getAllTextbooks(): TextbookRecord[] {
  const rows = db.prepare('SELECT * FROM textbooks ORDER BY id DESC').all();
  return rows.map(mapTextbookRow);
}

export function updateTextbookProgress(
  id: TextbookId,
  patch: Partial<{
    filePath: string | null;
    fileName: string | null;
    fileSize: number;
    totalPdfPages: number;
    pagesExtracted: number;
    pagesOcr: number;
    pagesFailed: number;
    pagesIndexed: number;
    totalChunks: number;
    indexStatus: IndexStatus;
    progressMessage: string;
    currentPage: number;
    lastIndexedAt: number | null;
    activeIndexVersion: number;
    lastError: string | null;
  }>
) {
  const mapping: Record<string, string> = {
    filePath: 'file_path',
    fileSize: 'file_size',
    fileName: 'file_name',
    totalPdfPages: 'total_pdf_pages',
    pagesExtracted: 'pages_extracted',
    pagesOcr: 'pages_ocr',
    pagesFailed: 'pages_failed',
    pagesIndexed: 'pages_indexed',
    totalChunks: 'total_chunks',
    indexStatus: 'index_status',
    progressMessage: 'progress_message',
    currentPage: 'current_page',
    lastIndexedAt: 'last_indexed_at',
    activeIndexVersion: 'active_index_version',
    lastError: 'last_error',
  };

  const keys = Object.keys(patch).filter(k => k in mapping);
  if (keys.length === 0) return;

  const setSql = keys.map(k => `${mapping[k]} = ?`).join(', ');
  const values = keys.map(k => (patch as any)[k] ?? null);
  db.prepare(`UPDATE textbooks SET ${setSql} WHERE id = ?`).run(...values, id);
}

export function clearPagesForTextbook(textbookId: TextbookId) {
  db.prepare('DELETE FROM textbook_pages WHERE textbook_id = ?').run(textbookId);
}

export function upsertTextbookPage(page: TextbookPageRecord) {
  db.prepare(`
    INSERT INTO textbook_pages (
      textbook_id, pdf_page_number, book_title, author, edition,
      printed_page_number, chapter_number, chapter_title, section_number, section_title,
      syllabus_module, extracted_content, extraction_method, extraction_status,
      needs_ocr, has_figures, error_message, updated_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(textbook_id, pdf_page_number) DO UPDATE SET
      printed_page_number = excluded.printed_page_number,
      chapter_number = excluded.chapter_number,
      chapter_title = excluded.chapter_title,
      section_number = excluded.section_number,
      section_title = excluded.section_title,
      syllabus_module = excluded.syllabus_module,
      extracted_content = excluded.extracted_content,
      extraction_method = excluded.extraction_method,
      extraction_status = excluded.extraction_status,
      needs_ocr = excluded.needs_ocr,
      has_figures = excluded.has_figures,
      error_message = excluded.error_message,
      updated_at = excluded.updated_at
  `).run(
    page.textbookId,
    page.pdfPageNumber,
    page.bookTitle,
    page.author,
    page.edition,
    page.printedPageNumber,
    page.chapterNumber,
    page.chapterTitle,
    page.sectionNumber,
    page.sectionTitle,
    page.syllabusModule,
    page.extractedContent,
    page.extractionMethod,
    page.extractionStatus,
    page.needsOcr ? 1 : 0,
    page.hasFigures ? 1 : 0,
    page.errorMessage,
    page.updatedAt
  );
}

export function getSuccessfulPages(textbookId: TextbookId): TextbookPageRecord[] {
  const rows = db.prepare(`
    SELECT * FROM textbook_pages
    WHERE textbook_id = ? AND extraction_status IN ('success', 'ocr_success')
    ORDER BY pdf_page_number ASC
  `).all(textbookId);

  return rows.map(mapPageRow);
}

export function getAllPagesForTextbook(textbookId: TextbookId): TextbookPageRecord[] {
  const rows = db.prepare(`
    SELECT * FROM textbook_pages
    WHERE textbook_id = ?
    ORDER BY pdf_page_number ASC
  `).all(textbookId);

  return rows.map(mapPageRow);
}

export function getFailedPages(textbookId: TextbookId): TextbookPageRecord[] {
  const rows = db.prepare(`
    SELECT * FROM textbook_pages
    WHERE textbook_id = ? AND extraction_status = 'failed'
    ORDER BY pdf_page_number ASC
  `).all(textbookId);

  return rows.map(mapPageRow);
}

function mapPageRow(row: any): TextbookPageRecord {
  return {
    textbookId: row.textbook_id as TextbookId,
    pdfPageNumber: Number(row.pdf_page_number),
    bookTitle: row.book_title,
    author: row.author,
    edition: row.edition,
    printedPageNumber: row.printed_page_number !== null && row.printed_page_number !== undefined ? Number(row.printed_page_number) : null,
    chapterNumber: row.chapter_number !== null && row.chapter_number !== undefined ? Number(row.chapter_number) : null,
    chapterTitle: row.chapter_title || '',
    sectionNumber: row.section_number || '',
    sectionTitle: row.section_title || '',
    syllabusModule: row.syllabus_module !== null && row.syllabus_module !== undefined ? Number(row.syllabus_module) : null,
    extractedContent: row.extracted_content || '',
    extractionMethod: row.extraction_method,
    extractionStatus: row.extraction_status,
    needsOcr: Boolean(row.needs_ocr),
    hasFigures: Boolean(row.has_figures),
    errorMessage: row.error_message ?? null,
    updatedAt: Number(row.updated_at),
  };
}

export function getPageStats(textbookId: TextbookId) {
  const row: any = db.prepare(`
    SELECT
      COUNT(*) AS total_processed,
      SUM(CASE WHEN extraction_status IN ('success', 'ocr_success') THEN 1 ELSE 0 END) AS pages_ok,
      SUM(CASE WHEN extraction_status = 'success' THEN 1 ELSE 0 END) AS pages_text,
      SUM(CASE WHEN extraction_status = 'ocr_success' THEN 1 ELSE 0 END) AS pages_ocr,
      SUM(CASE WHEN needs_ocr = 1 THEN 1 ELSE 0 END) AS pages_needing_ocr,
      SUM(CASE WHEN extraction_status = 'failed' THEN 1 ELSE 0 END) AS pages_failed
    FROM textbook_pages
    WHERE textbook_id = ?
  `).get(textbookId);

  return {
    totalProcessed: Number(row?.total_processed ?? 0),
    pagesOk: Number(row?.pages_ok ?? 0),
    pagesText: Number(row?.pages_text ?? 0),
    pagesOcr: Number(row?.pages_ocr ?? 0),
    pagesNeedingOcr: Number(row?.pages_needing_ocr ?? 0),
    pagesFailed: Number(row?.pages_failed ?? 0),
  };
}

export function insertChunksForVersion(chunks: IndexedChunkRecord[]) {
  if (chunks.length === 0) return;

  const insertChunk = db.prepare(`
    INSERT INTO textbook_chunks (
      id, textbook_id, index_version, chunk_index, module, chapter_number, chapter_title,
      section_number, section_title, topic, pdf_page_start, pdf_page_end,
      printed_page_start, printed_page_end, content, key_terms, embedding, token_count, created_at, chunk_kind
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
  `);

  const insertFts = db.prepare(`
    INSERT INTO chunks_fts (
      chunk_id, textbook_id, index_version, chapter_title, section_title, topic, content, key_terms
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
  `);

  db.exec('BEGIN');
  try {
    for (const c of chunks) {
      const keyTermsStr = JSON.stringify(c.keyTerms);
      insertChunk.run(
        c.id,
        c.textbookId,
        c.indexVersion,
        c.chunkIndex,
        c.module,
        c.chapterNumber,
        c.chapterTitle,
        c.sectionNumber,
        c.sectionTitle,
        c.topic,
        c.pdfPageStart,
        c.pdfPageEnd,
        c.printedPageStart,
        c.printedPageEnd,
        c.content,
        keyTermsStr,
        c.embedding ? JSON.stringify(c.embedding) : null,
        c.tokenCount,
        c.createdAt,
        c.chunkKind || 'explanatory'
      );
      insertFts.run(
        c.id,
        c.textbookId,
        c.indexVersion,
        c.chapterTitle,
        c.sectionTitle,
        c.topic,
        c.content,
        c.keyTerms.join(', ')
      );
    }
    db.exec('COMMIT');
  } catch (err) {
    db.exec('ROLLBACK');
    throw err;
  }
}

export function activateIndexVersionAndCleanup(
  textbookId: TextbookId,
  newVersion: number,
  pagesIndexed: number,
  totalChunks: number,
  totalPdfPages: number,
  pagesOk: number,
  pagesOcr: number,
  pagesFailed: number
) {
  const now = Date.now();
  const isComplete = totalPdfPages > 0 && pagesFailed === 0 && pagesOk === totalPdfPages;
  const status: IndexStatus = isComplete ? 'ready' : pagesOk > 0 ? 'partial' : 'failed';
  const msg = isComplete
    ? `Complete: ${pagesOk}/${totalPdfPages} pages indexed (${totalChunks} chunks)`
    : `Partial: ${pagesOk}/${totalPdfPages} pages indexed, ${pagesFailed} failed`;

  db.exec('BEGIN');
  try {
    db.prepare(`
      UPDATE textbooks
      SET active_index_version = ?,
          pages_extracted = ?,
          pages_ocr = ?,
          pages_failed = ?,
          pages_indexed = ?,
          total_chunks = ?,
          index_status = ?,
          progress_message = ?,
          current_page = ?,
          last_indexed_at = ?,
          last_error = NULL
      WHERE id = ?
    `).run(
      newVersion,
      pagesOk,
      pagesOcr,
      pagesFailed,
      pagesIndexed,
      totalChunks,
      status,
      msg,
      totalPdfPages,
      now,
      textbookId
    );

    // Safely purge older index versions only after new version is active
    db.prepare('DELETE FROM textbook_chunks WHERE textbook_id = ? AND index_version <> ?').run(textbookId, newVersion);
    db.prepare('DELETE FROM chunks_fts WHERE textbook_id = ? AND index_version <> ?').run(textbookId, newVersion);
    db.exec('COMMIT');
    invalidateActiveChunksCache();
  } catch (err) {
    db.exec('ROLLBACK');
    throw err;
  }
}

export function deleteFailedDraftChunks(textbookId: TextbookId, draftVersion: number) {
  db.prepare('DELETE FROM textbook_chunks WHERE textbook_id = ? AND index_version = ?').run(textbookId, draftVersion);
  db.prepare('DELETE FROM chunks_fts WHERE textbook_id = ? AND index_version = ?').run(textbookId, draftVersion);
}

export function getChapterCoverage(textbookId: TextbookId): ChapterCoverageRow[] {
  const book = getTextbookRecord(textbookId);
  const activeVersion = book?.activeIndexVersion ?? 0;

  const pageRows: any[] = db.prepare(`
    SELECT
      chapter_number,
      MAX(chapter_title) AS chapter_title,
      MAX(syllabus_module) AS syllabus_module,
      COUNT(*) AS pages_count,
      SUM(CASE WHEN extraction_status = 'ocr_success' THEN 1 ELSE 0 END) AS ocr_pages_count,
      SUM(CASE WHEN extraction_status = 'failed' THEN 1 ELSE 0 END) AS failed_pages_count,
      MIN(pdf_page_number) AS pdf_page_start,
      MAX(pdf_page_number) AS pdf_page_end,
      MIN(printed_page_number) AS printed_page_start,
      MAX(printed_page_number) AS printed_page_end
    FROM textbook_pages
    WHERE textbook_id = ?
    GROUP BY chapter_number
    ORDER BY COALESCE(chapter_number, 9999) ASC, MIN(pdf_page_number) ASC
  `).all(textbookId);

  const chunkCountRows: any[] =
    activeVersion > 0
      ? db.prepare(`
          SELECT chapter_number, COUNT(*) AS chunks_count
          FROM textbook_chunks
          WHERE textbook_id = ? AND index_version = ?
          GROUP BY chapter_number
        `).all(textbookId, activeVersion)
      : [];

  const chunkMap = new Map<string, number>();
  for (const r of chunkCountRows) {
    chunkMap.set(String(r.chapter_number ?? 'null'), Number(r.chunks_count ?? 0));
  }

  return pageRows.map(r => ({
    chapterNumber: r.chapter_number !== null && r.chapter_number !== undefined ? Number(r.chapter_number) : null,
    chapterTitle: r.chapter_title || (r.chapter_number ? `Chapter ${r.chapter_number}` : 'Front Matter / Unnumbered Pages'),
    syllabusModule: r.syllabus_module !== null && r.syllabus_module !== undefined ? Number(r.syllabus_module) : null,
    pagesCount: Number(r.pages_count ?? 0),
    ocrPagesCount: Number(r.ocr_pages_count ?? 0),
    failedPagesCount: Number(r.failed_pages_count ?? 0),
    chunksCount: chunkMap.get(String(r.chapter_number ?? 'null')) ?? 0,
    pdfPageStart: Number(r.pdf_page_start),
    pdfPageEnd: Number(r.pdf_page_end),
    printedPageStart: r.printed_page_start !== null && r.printed_page_start !== undefined ? Number(r.printed_page_start) : null,
    printedPageEnd: r.printed_page_end !== null && r.printed_page_end !== undefined ? Number(r.printed_page_end) : null,
  }));
}

export function getTextbookCoverageReport() {
  const books = getAllTextbooks();
  return books.map(book => {
    const completionPercent =
      book.totalPdfPages > 0 && book.pagesFailed === 0 && book.pagesIndexed === book.totalPdfPages && book.indexStatus === 'ready'
        ? 100
        : book.totalPdfPages > 0
          ? Math.min(99, Math.round((book.pagesIndexed / book.totalPdfPages) * 100))
          : 0;

    return {
      ...book,
      completionPercent,
      chapters: getChapterCoverage(book.id),
      failedPages: getFailedPages(book.id).map(p => ({
        pdfPageNumber: p.pdfPageNumber,
        errorMessage: p.errorMessage || 'Extraction failed',
      })),
    };
  });
}

let activeChunksCache: IndexedChunkRecord[] | null = null;
let activeChunkByKeyCache: Map<string, IndexedChunkRecord> | null = null;

export function invalidateActiveChunksCache() {
  activeChunksCache = null;
  activeChunkByKeyCache = null;
}

function ensureActiveChunksCache(): IndexedChunkRecord[] {
  if (activeChunksCache) return activeChunksCache;
  const rows: any[] = db.prepare(`
    SELECT c.*
    FROM textbook_chunks c
    JOIN textbooks t ON t.id = c.textbook_id AND t.active_index_version = c.index_version
    WHERE t.active_index_version > 0
    ORDER BY c.textbook_id ASC, c.chunk_index ASC
  `).all();
  const mapped = rows.map(mapChunkRow);
  const byKey = new Map<string, IndexedChunkRecord>();
  for (const c of mapped) {
    byKey.set(`${c.textbookId}:${c.indexVersion}:${c.chunkIndex}`, c);
  }
  activeChunksCache = mapped;
  activeChunkByKeyCache = byKey;
  return mapped;
}

export function hasActiveIndexedChunks(): boolean {
  if (activeChunksCache) return activeChunksCache.length > 0;
  const row: any = db.prepare(`
    SELECT 1 AS ok
    FROM textbooks
    WHERE active_index_version > 0 AND total_chunks > 0
    LIMIT 1
  `).get();
  return Boolean(row?.ok);
}

export function getActiveChunks(options?: {
  textbookId?: TextbookId;
  moduleFilter?: number;
  chapterNumbers?: number[];
  includeSummaryChunks?: boolean;
}): IndexedChunkRecord[] {
  const all = ensureActiveChunksCache();
  const chapterSet =
    options?.chapterNumbers && options.chapterNumbers.length > 0
      ? new Set(options.chapterNumbers)
      : null;

  return all.filter(c => {
    const kind = c.chunkKind || 'explanatory';
    if (!options?.includeSummaryChunks) {
      if (kind !== 'explanatory') return false;
    } else if (kind !== 'explanatory' && kind !== 'summary') {
      return false;
    }

    if (options?.textbookId && c.textbookId !== options.textbookId) return false;
    if (chapterSet) {
      if (c.chapterNumber === null || !chapterSet.has(c.chapterNumber)) return false;
    } else if (options?.moduleFilter && options.moduleFilter > 0) {
      if (c.module !== options.moduleFilter) return false;
    }
    return true;
  });
}

export function searchActiveChunksFts(
  ftsQuery: string,
  limit: number = 40,
  moduleFilter: number = 0,
  options?: { chapterNumbers?: number[]; includeSummaryChunks?: boolean }
): Map<string, number> {
  const scores = new Map<string, number>();
  if (!ftsQuery.trim()) return scores;

  try {
    let sql = `
      SELECT f.chunk_id, bm25(chunks_fts, 2.0, 2.4, 2.0, 1.0, 1.8) AS rank
      FROM chunks_fts f
      JOIN textbooks t ON t.id = f.textbook_id AND t.active_index_version = f.index_version
      JOIN textbook_chunks c ON c.id = f.chunk_id
      WHERE chunks_fts MATCH ? AND t.active_index_version > 0
    `;
    const params: any[] = [ftsQuery];
    if (!options?.includeSummaryChunks) {
      sql += ` AND COALESCE(c.chunk_kind, 'explanatory') = 'explanatory'`;
    } else {
      sql += ` AND COALESCE(c.chunk_kind, 'explanatory') IN ('explanatory', 'summary')`;
    }
    if (options?.chapterNumbers && options.chapterNumbers.length > 0) {
      const placeholders = options.chapterNumbers.map(() => '?').join(', ');
      sql += ` AND c.chapter_number IN (${placeholders})`;
      params.push(...options.chapterNumbers);
    } else if (moduleFilter > 0) {
      sql += ' AND c.module = ?';
      params.push(moduleFilter);
    }
    sql += ' ORDER BY rank ASC LIMIT ?';
    params.push(limit);

    const rows: any[] = db.prepare(sql).all(...params);
    rows.forEach((r, idx) => {
      // bm25 returns negative numbers where more negative = better match
      const normalized = Math.max(0.1, 1 - idx * (0.85 / Math.max(rows.length, 1)));
      scores.set(r.chunk_id, normalized);
    });
  } catch {
    // Ignore malformed FTS syntax; lexical + vector scoring still applies
  }
  return scores;
}

export function getAdjacentChunk(textbookId: TextbookId, indexVersion: number, chunkIndex: number): IndexedChunkRecord | null {
  if (activeChunkByKeyCache) {
    const hit = activeChunkByKeyCache.get(`${textbookId}:${indexVersion}:${chunkIndex}`);
    if (hit) return hit;
  }
  const row: any = db.prepare(`
    SELECT * FROM textbook_chunks
    WHERE textbook_id = ? AND index_version = ? AND chunk_index = ?
  `).get(textbookId, indexVersion, chunkIndex);
  return row ? mapChunkRow(row) : null;
}

function mapChunkRow(row: any): IndexedChunkRecord {
  let parsedTerms: string[] = [];
  let parsedEmbedding: number[] | null = null;
  try {
    parsedTerms = JSON.parse(row.key_terms || '[]');
  } catch {
    parsedTerms = [];
  }
  try {
    parsedEmbedding = row.embedding ? JSON.parse(row.embedding) : null;
  } catch {
    parsedEmbedding = null;
  }
  return {
    id: row.id,
    textbookId: row.textbook_id as TextbookId,
    indexVersion: Number(row.index_version),
    chunkIndex: Number(row.chunk_index),
    module: row.module !== null && row.module !== undefined ? Number(row.module) : null,
    chapterNumber: row.chapter_number !== null && row.chapter_number !== undefined ? Number(row.chapter_number) : null,
    chapterTitle: row.chapter_title || '',
    sectionNumber: row.section_number || '',
    sectionTitle: row.section_title || '',
    topic: row.topic || '',
    chunkKind: (row.chunk_kind || 'explanatory') as ChunkKind,
    pdfPageStart: Number(row.pdf_page_start),
    pdfPageEnd: Number(row.pdf_page_end),
    printedPageStart: row.printed_page_start !== null && row.printed_page_start !== undefined ? Number(row.printed_page_start) : null,
    printedPageEnd: row.printed_page_end !== null && row.printed_page_end !== undefined ? Number(row.printed_page_end) : null,
    content: row.content || '',
    keyTerms: parsedTerms,
    embedding: parsedEmbedding,
    tokenCount: Number(row.token_count ?? 0),
    createdAt: Number(row.created_at ?? 0),
  };
}
