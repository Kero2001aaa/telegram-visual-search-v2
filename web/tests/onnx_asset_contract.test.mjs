import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';

const runtime = await readFile(new URL('../src/inference_fashionclip.js', import.meta.url), 'utf8');
const webpack = await readFile(new URL('../webpack.config.js', import.meta.url), 'utf8');

test('FashionCLIP points ONNX Runtime to the deployed local asset directory', () => {
  assert.match(runtime, /ort\.env\.wasm\.wasmPaths\s*=\s*['"]\/static\/ort\/['"]/);
});

test('Webpack copies matching ONNX Runtime WASM binaries and ESM loaders', () => {
  assert.match(webpack, /onnxruntime-web\/dist\/ort-wasm-\*\.wasm/);
  assert.match(webpack, /onnxruntime-web\/dist\/ort-wasm-\*\.mjs/);
});
