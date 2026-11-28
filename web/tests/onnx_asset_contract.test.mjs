import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';

const runtime = await readFile(new URL('../src/inference_fashionclip.js', import.meta.url), 'utf8');
const webpack = await readFile(new URL('../webpack.config.js', import.meta.url), 'utf8');
const analysis = await readFile(new URL('../src/image_analysis.js', import.meta.url), 'utf8');
const app = await readFile(new URL('../src/app.js', import.meta.url), 'utf8');
const html = await readFile(new URL('../../app/static/index.html', import.meta.url), 'utf8');

test('FashionCLIP points ONNX Runtime to the deployed local asset directory', () => {
  assert.match(runtime, /ort\.env\.wasm\.wasmPaths\s*=\s*['"]\/static\/ort\/['"]/);
});

test('Webpack copies matching ONNX Runtime binaries and ESM loaders into the served directory', () => {
  assert.match(webpack, /context:\s*path\.resolve\(__dirname,\s*['"]node_modules\/onnxruntime-web\/dist['"]\)/);
  assert.match(webpack, /from:\s*['"]ort-wasm-\*\.wasm['"]/);
  assert.match(webpack, /from:\s*['"]ort-wasm-\*\.mjs['"]/);
  assert.match(webpack, /to:\s*path\.resolve\(__dirname,\s*['"]\.\.\/app\/static\/ort['"]\)/);
});



test('Transformers.js deep analysis uses locally served ONNX Runtime JSEP assets', () => {
  assert.ok(analysis.includes('env.backends.onnx.wasm.wasmPaths = ORT_WASM_ASSET_PATH;'));
  assert.ok(analysis.includes("const ORT_WASM_ASSET_PATH = '/static/ort/'"));
  assert.ok(analysis.includes('requestAdapter'));
  assert.ok(analysis.includes('withAnalysisBackendFallback'));
  assert.ok(analysis.includes('forceWasmFallback'));
  assert.ok(analysis.includes('loadFlorence(device, onProgress)'));
  assert.ok(analysis.includes('loadSiglip(device, onProgress)'));
  assert.ok(!analysis.includes('cdn.jsdelivr.net'));
});

test('laptop diagnostics run real Florence and SigLIP inference on a stored reference image', () => {
  assert.ok(html.includes('id="test-analysis-models"'));
  assert.ok(html.includes('id="analysis-runtime-status"'));
  assert.ok(app.includes('async function testAnalysisModels()'));
  assert.ok(app.includes('makeCropEmbeddings: false'));
  assert.ok(app.includes('Object.keys(analysis.florence'));
  assert.ok(app.includes('Object.values(analysis.facets'));
});

test('reference UI distinguishes a searchable embedding from failed detailed analysis', () => {
  assert.ok(app.includes("item.analysis_status === 'failed' && item.embedding_ready"));
  assert.ok(app.includes('متجه البحث جاهز'));
  assert.ok(app.includes("item.analysis_status === 'failed'"));
});


test('analysis progress callbacks expose actual Transformer model-file loading progress', () => {
  assert.ok(analysis.includes('createModelProgressCallback'));
  assert.ok(analysis.includes('progress_callback,'));
  assert.ok(analysis.includes('stage: \'model_download\''));
  assert.ok(analysis.includes('stage: \'model_ready\''));
});

test('analysis progress reports each Florence task and each SigLIP facet', () => {
  assert.ok(analysis.includes('stage: \'florence_task_start\''));
  assert.ok(analysis.includes('stage: \'florence_task_done\''));
  assert.ok(analysis.includes('stage: \'facet_start\''));
  assert.ok(analysis.includes('stage: \'facet_done\''));
  assert.ok(analysis.includes('onProgress, index, tasks.length'));
  assert.ok(analysis.includes('classifyFacets(image, onProgress)'));
});

test('model test UI shows phase progress, individual file progress, activity log and elapsed time', () => {
  for (const id of [
    'analysis-test-progress',
    'analysis-test-stage',
    'analysis-test-percent',
    'analysis-test-bar',
    'analysis-test-file-label',
    'analysis-test-file-bar',
    'analysis-test-detail',
    'analysis-test-activity',
    'analysis-test-elapsed',
  ]) {
    assert.ok(html.includes(`id="${id}"`), `Missing progress UI element: ${id}`);
  }
  assert.ok(html.includes('class="model-card analysis-model-card"'));
  assert.ok(app.includes('function updateAnalysisTestProgress'));
  assert.ok(app.includes('formatElapsed(context.startedAt)'));
  assert.ok(app.includes('pushAnalysisTestActivity'));
});
