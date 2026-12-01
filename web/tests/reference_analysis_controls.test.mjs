import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';

const appUrl = new URL('../src/app.js', import.meta.url);
const htmlUrl = new URL('../../app/static/index.html', import.meta.url);
const analysisUrl = new URL('../src/image_analysis.js', import.meta.url);

test('reference library exposes batch stop and per-image analysis controls', async () => {
  const [app, html] = await Promise.all([
    readFile(appUrl, 'utf8'),
    readFile(htmlUrl, 'utf8'),
  ]);
  assert.match(html, /id="stop-reference-analysis"/);
  assert.match(app, /stop-reference-analysis'\)\.addEventListener\('click', stopReferenceAnalysis\)/);
  assert.match(app, /analyzeReferences\(item\.id\)/);
});

test('stop request is wired through the deep image-analysis stages', async () => {
  const [app, analysis] = await Promise.all([
    readFile(appUrl, 'utf8'),
    readFile(analysisUrl, 'utf8'),
  ]);
  assert.match(app, /shouldCancel: \(\) => state\.referenceAnalysisStopRequested/);
  assert.match(app, /reference-analysis-auto-paused/);
  assert.match(analysis, /throwIfCancelled\(shouldCancel\)/);
  assert.match(analysis, /AnalysisCancelledError/);
});

test('analysis lock is acquired before asynchronous model checks and is shared by batch ingestion', async () => {
  const app = await readFile(appUrl, 'utf8');
  const analysisStart = app.indexOf('async function analyzeReferences(');
  const analysisEnd = app.indexOf('\nconst ANALYSIS_FACET_LABELS', analysisStart);
  const analysis = app.slice(analysisStart, analysisEnd);
  const lock = analysis.indexOf('state.referenceAnalysisRunning = true;');
  const firstAwait = analysis.indexOf('await ');
  assert.ok(lock >= 0, 'reference analysis must acquire its lock');
  assert.ok(firstAwait < 0 || lock < firstAwait, 'the lock must be acquired before asynchronous preparation');

  const preparationStart = analysis.indexOf("const button = $('analyze-references')");
  const preparationEnd = analysis.indexOf('const pending = selectedReference', preparationStart);
  const preparation = analysis.slice(preparationStart, preparationEnd);
  const stopVisible = preparation.indexOf("stopButton.classList.remove('hidden')");
  const modelCheck = preparation.indexOf('await checkModaModel()');
  assert.ok(stopVisible >= 0 && modelCheck >= 0 && stopVisible < modelCheck,
    'progress and stop controls must be visible before model preparation awaits');

  const ingestStart = app.indexOf('async function processTelegramImage(');
  const ingestEnd = app.indexOf('\nasync function scanOneChat', ingestStart);
  const ingest = app.slice(ingestStart, ingestEnd);
  assert.match(ingest, /embeddings:\s*createModelEmbeddings\(\{\s*embedding,\s*modaEmbedding,\s*analysis,\s*\}\)/s);
  assert.doesNotMatch(ingest, /embeddings:\s*\[\s*\{\s*\.\.\.embedding,/s);
});

test('stale processing recovery and shared eligibility rules are wired into UI and execution', async () => {
  const [app, db, eligibility] = await Promise.all([
    readFile(appUrl, 'utf8'),
    readFile(new URL('../../app/database/assets.py', import.meta.url), 'utf8'),
    readFile(new URL('../src/reference_analysis_state.mjs', import.meta.url), 'utf8'),
  ]);
  assert.match(eligibility, /REFERENCE_ANALYSIS_STALE_MS = 15 \* 60 \* 1000/);
  assert.match(eligibility, /isStaleReferenceAnalysis/);
  assert.match(eligibility, /isReferenceAnalysisActive/);
  assert.match(app, /getReferenceAnalysisTargets\(state\.references/);
  assert.match(app, /items\.filter\(isStaleReferenceAnalysis\)/);
  assert.match(app, /status: 'pending', error: null/);
  assert.match(app, /isReferenceAnalysisActive\(item\)/);
  assert.match(db, /a\.analysis_status, a\.analysis_error, a\.analysis_updated_at/);
});


test('blind review persists its randomized order and resumes after workspace restore', async () => {
  const app = await readFile(appUrl, 'utf8');
  assert.match(app, /async function restoreBlindReviewSession\(\)/);
  assert.match(app, /api\('\/api\/evaluation\/sessions\/' \+ encodeURIComponent\(saved\.session_id\)\)/);
  assert.match(app, /review_candidate_order_ids/);
  assert.match(app, /reviewed_candidate_asset_ids/);
  assert.match(app, /localStore\.putState\('blind-review-session'/);
  assert.match(app, /localStore\.deleteState\('blind-review-session'/);
  assert.match(app, /await restoreBlindReviewSession\(\)/);
  assert.match(app, /state\.blindReviewOrder = response\.review_candidate_order_ids\.map\(Number\)/);
});

test('blind review refuses to start a competing comparison while a session is incomplete', async () => {
  const app = await readFile(appUrl, 'utf8');
  assert.match(app, /if \(await localStore\.getState\('blind-review-session'\)\)/);
  assert.match(app, /جلسة مراجعة معماة غير مكتملة/);
});
