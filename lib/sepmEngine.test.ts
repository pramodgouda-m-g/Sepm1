import test from 'node:test';
import assert from 'node:assert/strict';
import {
  analyzeQuestion,
  buildVerifiedSources,
  deriveConversationTitle,
  extractOnlyMermaidBlock,
  isFollowUpInstruction,
  isOnlyDiagramRequest,
  parseUsedSourceIndices,
  retrieveUnifiedEvidence,
  shouldIncludeDiagram,
  validateSyllabusAndScope,
} from './sepmEngine.ts';
import { BCS501_PYQS } from './bcs501Pyqs.ts';

test('validateSyllabusAndScope accepts all core SEPM suggested questions', () => {
  const questions = [
    'What is Software Engineering?',
    'Explain the Software Development Life Cycle.',
    'What is project management?',
    'Explain risk management.',
    'What are the different software process models?',
    'Explain software testing.',
    'What is SDLC?',
    'Define software development life cycle.',
  ];
  for (const q of questions) {
    const res = validateSyllabusAndScope(q, false);
    assert.equal(res.valid, true, `Expected valid for: ${q}`);
    assert.equal(res.status, 'valid');
  }
});

test('validateSyllabusAndScope rejects out-of-scope non-SEPM topics with exact message', () => {
  const outOfScope = [
    'Explain the OSI seven-layer networking model.',
    'Explain photosynthesis in plants.',
    'How to bake a pizza?',
  ];
  for (const q of outOfScope) {
    const res = validateSyllabusAndScope(q, false);
    assert.equal(res.valid, false, `Expected out-of-scope for: ${q}`);
    assert.equal(res.status, 'out_of_scope');
    assert.equal(
      res.message,
      'This topic is not available in the provided SEPM textbook/reference material.'
    );
  }
});

test('validateSyllabusAndScope detects ambiguous single-word queries without history and allows follow-ups with history', () => {
  const ambiguous = validateSyllabusAndScope('model', false);
  assert.equal(ambiguous.valid, false);
  assert.equal(ambiguous.status, 'ambiguous');

  const followUpNoHistory = validateSyllabusAndScope('Summarize this', false);
  assert.equal(followUpNoHistory.valid, false);

  const followUpWithHistory = validateSyllabusAndScope('Summarize this in bullet points', true);
  assert.equal(followUpWithHistory.valid, true);
  assert.equal(isFollowUpInstruction('Summarize this in bullet points'), true);
});

test('analyzeQuestion routes SDLC variants, project management, risk management, and testing accurately', () => {
  const sdlcShort = analyzeQuestion('What is SDLC?');
  const sdlcLong = analyzeQuestion('Define software development life cycle.');
  assert.deepEqual(sdlcShort.chapterHints, [2]);
  assert.deepEqual(sdlcLong.chapterHints, [2]);
  assert.equal(sdlcShort.preferredBooks, 'pressman-7e');

  const pm = analyzeQuestion('What is project management?');
  assert.equal(pm.preferredBooks, 'hughes-6e');
  assert.equal(pm.targetModule, 4);

  const risk = analyzeQuestion('Explain risk management.');
  assert.deepEqual(risk.chapterHints, [28]);
  assert.equal(risk.preferredBooks, 'pressman-7e');

  const testing = analyzeQuestion('Explain software testing.');
  assert.deepEqual(testing.chapterHints, [17, 18]);
  assert.equal(testing.preferredBooks, 'pressman-7e');

  const cmp = analyzeQuestion('Compare Waterfall and Incremental models');
  assert.equal(cmp.taskType, 'comparison');
  assert.equal(shouldIncludeDiagram('Compare Waterfall and Incremental models', [], cmp), true);
  assert.equal(shouldIncludeDiagram('What is SDLC?', [], sdlcShort), true);
  assert.equal(shouldIncludeDiagram('What is project management?', [], pm), true);
  assert.equal(shouldIncludeDiagram('Explain risk management.', [], risk), true);

  const vtu2 = analyzeQuestion('Explain Spiral Model', 0, '2_marks');
  assert.equal(vtu2.taskType, 'two_marks');
  assert.equal(vtu2.marks, 2);

  const vtu5 = analyzeQuestion('What is SDLC?', 0, '5_marks');
  assert.equal(vtu5.taskType, 'five_marks');
  assert.equal(vtu5.marks, 5);

  const vtu10 = analyzeQuestion('What is SDLC?', 0, '10_marks');
  assert.equal(vtu10.taskType, 'ten_marks');
  assert.equal(vtu10.marks, 10);
});

test('retrieveUnifiedEvidence returns textbook-grounded passages and skips Table of Contents boilerplate', async () => {
  const queries = [
    'What is Software Engineering?',
    'What is SDLC?',
    'Define software development life cycle.',
    'What is project management?',
    'Explain risk management.',
    'What are the different software process models?',
    'Explain software testing.',
  ];

  for (const q of queries) {
    const { evidence } = await retrieveUnifiedEvidence(q, 0);
    assert.ok(evidence.length > 0, `Expected non-empty evidence for: ${q}`);
    for (const item of evidence) {
      assert.equal(
        item.content.toLowerCase().includes('table of contents'),
        false,
        `Table of Contents chunk leaked for: ${q}`
      );
    }
  }
});

test('parseUsedSourceIndices strips citation HTML comment and buildVerifiedSources deduplicates', async () => {
  const { evidence } = await retrieveUnifiedEvidence('What is Software Engineering?', 0);
  const parsed = parseUsedSourceIndices('Software engineering is systematic.\n\n<!-- USED_SOURCES: 1, 1, 99 -->', evidence.length);
  assert.equal(parsed.cleanedText, 'Software engineering is systematic.');
  assert.deepEqual(parsed.usedIndices, [1]);

  const sources = buildVerifiedSources(evidence);
  assert.ok(sources.length >= 1);
  assert.ok(sources[0].textbook.length > 0);
});

test('deriveConversationTitle trims long questions cleanly', () => {
  assert.equal(deriveConversationTitle(''), 'New SEPM Discussion');
  assert.equal(deriveConversationTitle('What is SDLC?'), 'What is SDLC?');
  assert.equal(
    deriveConversationTitle('Explain the difference between Waterfall, Incremental, and Spiral process models in detail').length <= 52,
    true
  );
});

test('all VTU BCS501 PYQs cover all 5 modules, pass scope validation, and map to matching mark weightages', () => {
  const coveredModules = new Set(BCS501_PYQS.map(p => p.module));
  assert.deepEqual([...coveredModules].sort(), [1, 2, 3, 4, 5]);
  for (const pyq of BCS501_PYQS) {
    const scope = validateSyllabusAndScope(pyq.question, false);
    assert.equal(scope.valid, true, `Expected valid scope for PYQ ${pyq.id}: ${pyq.question}`);
    const analysis = analyzeQuestion(pyq.question, 0, pyq.answerFormat);
    assert.equal(analysis.marks, pyq.marks, `Expected marks=${pyq.marks} for PYQ ${pyq.id}`);
    assert.equal(shouldIncludeDiagram(pyq.question, [], analysis), true);
  }
});

test('only_diagram detection handles explicit diagram-only prompts, follow-ups, and strips prose', () => {
  const diagramOnlyQueries = [
    'only diagram for waterfall model',
    'diagram only for SDLC',
    'just give me the flowchart of risk management',
    'draw neat diagram of spiral model',
    'flowchart of extreme programming',
    'Explain Waterfall model in detail (only diagram)',
  ];
  for (const q of diagramOnlyQueries) {
    assert.equal(isOnlyDiagramRequest(q), true, `Expected diagram-only for: ${q}`);
    assert.equal(analyzeQuestion(q, 0, '5_marks').taskType, 'only_diagram');
  }

  const nonDiagramOnly = [
    'What is Waterfall model?',
    'Explain SDLC with a neat diagram',
    'Compare Waterfall and Spiral models with neat diagrams',
  ];
  for (const q of nonDiagramOnly) {
    assert.equal(isOnlyDiagramRequest(q), false, `Expected NOT diagram-only for: ${q}`);
  }

  assert.equal(validateSyllabusAndScope('only diagram', false).status, 'ambiguous');
  assert.equal(validateSyllabusAndScope('only diagram', true).valid, true);
  assert.equal(validateSyllabusAndScope('show me just the flowchart without explanation', true).valid, true);

  const messyLlmReply = `Here is your diagram:\n\n## Diagram / Flowchart\n\`\`\`mermaid\nflowchart LR\n  A[Communication] --> B[Planning]\n\`\`\`\n\nThis shows the flow.`;
  const stripped = extractOnlyMermaidBlock(messyLlmReply, []);
  assert.equal(stripped, '```mermaid\nflowchart LR\n  A[Communication] --> B[Planning]\n```');
});
