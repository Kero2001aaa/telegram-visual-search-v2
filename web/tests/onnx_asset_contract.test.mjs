import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';

const runtime = await readFile(new URL('../src/inference_fashionclip.js', import.meta.url), 'utf8');
const webpack = await readFile(new URL('../webpack.config.js', import.meta.url), 'utf8');

test('FashionCLIP points ONNX Runtime to the deployed local asset directory', () => {
  assert.match(runtime, /ort\.env\.wasm\.wasmPaths\s*=\s*['"]\/static\/ort\/['"]/);
});

test('Webpack copies matching ONNX Runtime binaries and ESM loaders into the served directory', () => {
  assert.match(webpack, /context:\s*path\.resolve\(__dirname,\s*['"]node_modules\/onnxruntime-web\/dist['"]\)/);
  assert.match(webpack, /from:\s*['"]ort-wasm-\*\.wasm['"]/);
  assert.match(webpack, /from:\s*['"]ort-wasm-\*\.mjs['"]/);
  assert.match(webpack, /to:\s*path\.resolve\(__dirname,\s*['"]\.\.\/app\/static\/ort['"]\)/);
});
