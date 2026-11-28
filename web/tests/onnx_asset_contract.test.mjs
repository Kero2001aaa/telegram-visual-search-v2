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


test('Transformers.js deep analysis uses the locally served ONNX Runtime JSEP assets', () => {
  assert.match(analysis, /env\\.backends\\.onnx\\.wasm\\.wasmPaths\\s*=\\s*ORT_WASM_ASSET_PATH/);
  assert.match(analysis, /const ORT_WASM_ASSET_PATH = ['"]\\/static\\/ort\\//);
  assert.match(analysis, /requestAdapter/);
  assert.match(analysis, /withAnalysisBackendFallback/);
  assert.match(analysis, /forceWasmFallback/);
  assert.match(analysis, /loadFlorence\\(device\\)/);
  assert.match(analysis, /loadSiglip\\(device\\)/);
  assert.doesNotMatch(analysis, /cdn\\.jsdelivr\\.net/);
});

test('laptop diagnostics run real Florence and SigLIP inference on a stored reference image', () => {
  assert.match(html, /id="test-analysis-models"/);
  assert.match(html, /id="analysis-runtime-status"/);
  assert.match(app, /async function testAnalysisModels\\(\\)/);
  assert.match(app, /makeCropEmbeddings: false/);
  assert.match(app, /Object\\.keys\\(analysis\\.florence/);
  assert.match(app, /Object\\.values\\(analysis\\.facets/);
});

test('reference UI distinguishes a searchable embedding from failed detailed analysis', () => {
  assert.match(app, /item\\.analysis_status === 'failed' && item\\.embedding_ready/);
  assert.match(app, /متجه البحث جاهز/);
  assert.match(app, /item\\.analysis_status === 'failed'/);
});
