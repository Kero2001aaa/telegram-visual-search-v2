import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';

const appUrl = new URL('../src/app.js', import.meta.url);
const libraryUrl = new URL('../src/reference_library.mjs', import.meta.url);
const scanUrl = new URL('../src/telegram_scan.mjs', import.meta.url);
const searchUrl = new URL('../src/search_results.mjs', import.meta.url);
const hostUrl = new URL('../src/laptop_host.mjs', import.meta.url);
const htmlUrl = new URL('../../app/static/index.html', import.meta.url);
const analysisUrl = new URL('../src/image_analysis.js', import.meta.url);

test('reference library exposes batch stop and per-image analysis controls', async () => {
  const [app, library, html] = await Promise.all([
    readFile(appUrl, 'utf8'), readFile(libraryUrl, 'utf8'), readFile(htmlUrl, 'utf8'),
  ]);
  assert.match(html, /id="stop-reference-analysis"/);
  assert.match(app, /stop-reference-analysis'\)\.addEventListener\('click', stopReferenceAnalysis\)/);
  assert.match(library, /analyzeReferences\(item\.id\)/);
});

test('stop request is wired through the deep image-analysis stages', async () => {
  const [library, analysis] = await Promise.all([
    readFile(libraryUrl, 'utf8'), readFile(analysisUrl, 'utf8'),
  ]);
  assert.match(library, /shouldCancel: \(\) => state\.referenceAnalysisStopRequested/);
  assert.match(library, /reference-analysis-auto-paused/);
  assert.match(analysis, /throwIfCancelled\(shouldCancel\)/);
  assert.match(analysis, /AnalysisCancelledError/);
});

test('analysis lock is acquired before asynchronous model checks and is shared by batch ingestion', async () => {
  const [library, scan] = await Promise.all([
    readFile(libraryUrl, 'utf8'), readFile(scanUrl, 'utf8'),
  ]);
  const analysisStart = library.indexOf('async function analyzeReferences(');
  const analysisEnd = library.indexOf('function formatProgressBytes(', analysisStart);
  const analysis = library.slice(analysisStart, analysisEnd);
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

  const ingestStart = scan.indexOf('async function processTelegramImage(');
  const ingestEnd = scan.indexOf('async function scanOneChat', ingestStart);
  const ingest = scan.slice(ingestStart, ingestEnd);
  assert.match(ingest, /embeddings:\s*createModelEmbeddings\(\{\s*embedding,\s*modaEmbedding,\s*analysis,\s*\}\)/s);
  assert.doesNotMatch(ingest, /embeddings:\s*\[\s*\{\s*\.\.\.embedding,/s);
});

test('stale processing recovery and shared eligibility rules are wired into UI and execution', async () => {
  const [app, library, host, db, eligibility] = await Promise.all([
    readFile(appUrl, 'utf8'),
    readFile(libraryUrl, 'utf8'),
    readFile(hostUrl, 'utf8'),
    readFile(new URL('../../app/database/assets.py', import.meta.url), 'utf8'),
    readFile(new URL('../src/reference_analysis_state.mjs', import.meta.url), 'utf8'),
  ]);
  const workflow = app + '\n' + library + '\n' + host;
  assert.match(eligibility, /REFERENCE_ANALYSIS_STALE_MS = 15 \* 60 \* 1000/);
  assert.match(eligibility, /isStaleReferenceAnalysis/);
  assert.match(eligibility, /isReferenceAnalysisActive/);
  assert.match(workflow, /getReferenceAnalysisTargets\(state\.references/);
  assert.match(host, /items\.filter\(isStaleReferenceAnalysis\)/);
  assert.match(host, /status: 'pending', error: null/);
  assert.match(library, /isReferenceAnalysisActive\(item\)/);
  assert.match(db, /a\.analysis_status, a\.analysis_error, a\.analysis_updated_at/);
});

test('blind review persists its randomized order and resumes after workspace restore', async () => {
  const search = await readFile(searchUrl, 'utf8');
  assert.match(search, /async function restoreBlindReviewSession\(\)/);
  assert.match(search, /api\('\/api\/evaluation\/sessions\/' \+ encodeURIComponent\(saved\.session_id\) \+ '\?reviewer_id=' \+ reviewerId\)/);
  assert.match(search, /review_candidate_order_ids/);
  assert.match(search, /blind-review'/);
  assert.match(search, /reviewer_id: getReviewerId\(\)/);
  assert.doesNotMatch(search, /collapseExactDuplicateReviewCandidates|shuffleReviewCandidates/);
  assert.match(search, /reviewed_candidate_asset_ids/);
  assert.match(search, /localStore\.putState\('blind-review-session'/);
  assert.match(search, /localStore\.deleteState\('blind-review-session'/);
  assert.match(search, /await restoreBlindReviewSession\(\)/);
  assert.match(search, /state\.blindReviewOrder = response\.review_candidate_order_ids\.map\(Number\)/);
});

test('blind review refuses to start a competing comparison while a session is incomplete', async () => {
  const search = await readFile(searchUrl, 'utf8');
  assert.match(search, /if \(await localStore\.getState\('blind-review-session'\)\)/);
  assert.match(search, /جلسة مراجعة معماة غير مكتملة/);
});
