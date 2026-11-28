import test from 'node:test';
import assert from 'node:assert/strict';
import {
  MODA_DIMENSIONS,
  MODA_MODEL_KEY,
  MODA_MODEL_REVISION,
  MODA_PREPROCESSING_KEY,
  MODA_SOURCE_WEIGHTS_SHA256,
  normalizeModaVector,
  rgbaToModaTensorData,
  resizeRgbaToModaTensorData,
  validateModaManifest,
} from '../src/moda_contract.mjs';

function validManifest() {
  return {
    schema_version: 1,
    model_key: MODA_MODEL_KEY,
    model_revision: MODA_MODEL_REVISION,
    preprocessing_key: MODA_PREPROCESSING_KEY,
    source_weights_sha256: MODA_SOURCE_WEIGHTS_SHA256,
    onnx_file: 'moda-fashion-512d.onnx',
    onnx_sha256: 'a'.repeat(64),
    onnx_bytes: 1024,
    input: {
      name: 'pixel_values',
      shape: [null, 3, 224, 224],
      layout: 'NCHW',
      dtype: 'float32',
      range: [-1, 1],
      rgb: true,
      resize: 'squash',
      interpolation: 'bicubic',
      rescale: 1 / 255,
      mean: [0.5, 0.5, 0.5],
      std: [0.5, 0.5, 0.5],
    },
    output: { name: 'image_embeds', shape: [null, 512], normalization: 'L2' },
    license: 'MIT',
  };
}

test('MODA manifest accepts only the pinned ONNX and preprocessing contract', () => {
  assert.equal(validateModaManifest(validManifest(), 'moda-fashion-512d.onnx', 1024), true);
});

test('MODA manifest rejects different model revisions, dimensions, and filenames', () => {
  const revision = validManifest();
  revision.model_revision = 'main';
  assert.throws(() => validateModaManifest(revision, revision.onnx_file, 1024), /revision/);
  const dimensions = validManifest();
  dimensions.output.shape = [null, 768];
  assert.throws(() => validateModaManifest(dimensions, dimensions.onnx_file, 1024), /output shape/);
  const name = validManifest();
  assert.throws(() => validateModaManifest(name, 'other.onnx', 1024), /filename/);
});

test('MODA vector normalization enforces a finite 512D near-unit vector', () => {
  const values = new Float32Array(MODA_DIMENSIONS);
  values[0] = 1;
  const vector = normalizeModaVector(values);
  assert.equal(vector.length, 512);
  assert.equal(vector[0], 1);
  assert.throws(() => normalizeModaVector([1, 2]), /512 dimensions/);
  const bad = new Float32Array(MODA_DIMENSIONS);
  bad[0] = NaN;
  assert.throws(() => normalizeModaVector(bad), /non-finite/);
});

test('MODA RGB conversion produces CHW float32 values in [-1,1]', () => {
  const rgba = new Uint8Array(224 * 224 * 4);
  rgba[0] = 255;
  rgba[1] = 128;
  rgba[2] = 0;
  rgba[3] = 255;
  const tensor = rgbaToModaTensorData(rgba);
  const plane = 224 * 224;
  assert.equal(tensor.length, 3 * plane);
  assert.equal(tensor[0], 1);
  assert.ok(Math.abs(tensor[plane] - (128 / 255 * 2 - 1)) < 1e-6);
  assert.equal(tensor[plane * 2], -1);
  assert.throws(() => rgbaToModaTensorData(new Uint8Array(4)), /224/);
});

test('MODA bicubic squash resize preserves full-frame aspect by stretching to 224x224', async () => {
  const { resizeRgbaToModaTensorData } = await import('../src/moda_contract.mjs');
  const rgba = new Uint8Array(2 * 1 * 4);
  rgba[0] = 255; rgba[3] = 255;
  rgba[4] = 0; rgba[5] = 0; rgba[6] = 255; rgba[7] = 255;
  const tensor = resizeRgbaToModaTensorData(rgba, 2, 1);
  const plane = 224 * 224;
  assert.equal(tensor.length, 3 * plane);
  assert.ok(tensor.every(Number.isFinite));
  assert.ok(tensor[plane - 1] <= 1 && tensor[plane - 1] >= -1);
  assert.ok(tensor[plane] <= 1 && tensor[plane] >= -1);
  assert.ok(tensor[2 * plane - 1] <= 1 && tensor[2 * plane - 1] >= -1);
  assert.ok(tensor[2 * plane] <= 1 && tensor[2 * plane] >= -1);
});

test('MODA bicubic resize returns a stable normalized tensor for a square 224px source', async () => {
  const { resizeRgbaToModaTensorData } = await import('../src/moda_contract.mjs');
  const rgba = new Uint8Array(224 * 224 * 4);
  for (let i = 0; i < 224 * 224; i++) {
    rgba[i * 4] = 128;
    rgba[i * 4 + 1] = 64;
    rgba[i * 4 + 2] = 255;
    rgba[i * 4 + 3] = 255;
  }
  const tensor = resizeRgbaToModaTensorData(rgba, 224, 224);
  assert.ok(Math.abs(tensor[0] - (128 / 255 * 2 - 1)) < 1e-6);
  assert.ok(Math.abs(tensor[224 * 224] - (64 / 255 * 2 - 1)) < 1e-6);
  assert.ok(Math.abs(tensor[2 * 224 * 224] - 1) < 1e-6);
});

test('target-audience classification maps garments only and returns unknown when ambiguous', async () => {
  const { normalizeTargetAudience } = await import('../src/clothing_audience.mjs');
  const women = normalizeTargetAudience({
    target_audience: [
      { label: "women's fashion apparel", score: 0.62 },
      { label: "unisex fashion apparel for all genders", score: 0.18 },
      { label: "men's fashion apparel", score: 0.12 },
    ],
  });
  assert.equal(women.category, 'women');
  assert.match(women.subject, /not the identity or gender of a person/);
  const uncertain = normalizeTargetAudience({
    target_audience: [
      { label: "men's fashion apparel", score: 0.36 },
      { label: "unisex fashion apparel for all genders", score: 0.34 },
    ],
  });
  assert.equal(uncertain.category, 'unknown');
});

