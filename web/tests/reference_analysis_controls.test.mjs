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
