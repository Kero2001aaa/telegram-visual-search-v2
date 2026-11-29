import test from 'node:test';
import assert from 'node:assert/strict';
import {
  getSiglipDtype,
  rankSiglipFacetEntries,
  scoresFromSiglipLogits,
  sigmoidScore,
} from '../src/siglip_scoring.mjs';

test('SigLIP uses fp32 on WebGPU to avoid the failing fp16 ONNX graph and q8 on WASM', () => {
  assert.equal(getSiglipDtype('webgpu'), 'fp32');
  assert.equal(getSiglipDtype('wasm'), 'q8');
});

test('SigLIP applies independent sigmoid scores instead of a cross-label softmax', () => {
  assert.equal(sigmoidScore(0), 0.5);
  assert.ok(sigmoidScore(2) > 0.88);
  assert.ok(sigmoidScore(-2) < 0.12);
  assert.ok(sigmoidScore(2) + sigmoidScore(-2) > 0.99);
});

test('SigLIP score mapping preserves the label-to-logit order and one-image output shape', () => {
  const scores = scoresFromSiglipLogits(
    ['red dress', 'blue jacket', 'black trousers'],
    { dims: [1, 3], data: [2, -2, 0] },
  );
  assert.ok(scores.get('red dress') > 0.88);
  assert.ok(scores.get('blue jacket') < 0.12);
  assert.equal(scores.get('black trousers'), 0.5);
});

test('SigLIP rejects malformed tensors and non-finite logits rather than storing partial scores', () => {
  assert.throws(() => scoresFromSiglipLogits(['a', 'b'], { dims: [2, 1], data: [0, 0] }), /invalid/);
  assert.throws(() => scoresFromSiglipLogits(['a'], { dims: [1, 1], data: [NaN] }), /non-finite logits.*a=NaN/);
  assert.throws(() => scoresFromSiglipLogits([], { dims: [1, 0], data: [] }), /non-empty/);
});

test('SigLIP maps one shared score set back into independent facet groups', () => {
  const scores = new Map([
    ['red', 0.9],
    ['blue', 0.7],
    ['green', 0.8],
    ['cotton', 0.4],
  ]);
  const output = rankSiglipFacetEntries([
    ['colors', ['red', 'blue', 'green']],
    ['fabric', ['cotton']],
  ], scores, 2);
  assert.deepEqual(output.colors.map((item) => item.label), ['red', 'green']);
  assert.equal(output.colors[0].score, 0.9);
  assert.equal(output.colors[0].score_semantics, 'independent_sigmoid_similarity_score');
  assert.deepEqual(output.fabric.map((item) => item.label), ['cotton']);
});

test('SigLIP rejects a facet when any expected candidate score is missing', () => {
  assert.throws(() => rankSiglipFacetEntries([
    ['colors', ['red', 'blue']],
  ], new Map([['red', 0.8]]), 8), /omitted 1 candidate scores/);
});
