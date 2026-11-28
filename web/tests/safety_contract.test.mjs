import test from 'node:test';
import assert from 'node:assert/strict';
import { SAFETY_LABELS, SAFETY_MODEL_BYTES, SAFETY_MODEL_REVISION, SAFETY_MODEL_SHA256, validateSafetyProbabilities } from '../src/safety_contract.mjs';

test('safety model identity is pinned to the ONNX artifact', () => {
  assert.equal(SAFETY_MODEL_REVISION, 'eb8b0b203952b70db191e990217174af4af39767');
  assert.equal(SAFETY_MODEL_SHA256, 'fef443ed68ae25ed693b6fef9e456071692ed3963cff4168acb39c3de6f017e7');
  assert.equal(SAFETY_MODEL_BYTES, 23701765);
  assert.deepEqual(SAFETY_LABELS, ['NSFL', 'NSFW', 'SFW']);
});

test('safety output records scores and suggests review without filtering', () => {
  const result = validateSafetyProbabilities([0.05, 0.90, 0.05]);
  assert.equal(result.classification, 'NSFW');
  assert.equal(result.scores.NSFW, 0.9);
  assert.equal(result.manual_review_suggested, true);
  assert.equal(result.policy, 'analysis_only_no_automatic_filtering_or_deletion');
});

test('invalid safety output is rejected and SFW is not flagged', () => {
  assert.equal(validateSafetyProbabilities([0.01, 0.02, 0.97]).classification, 'SFW');
  assert.throws(() => validateSafetyProbabilities([0.5, 0.5]), /three class scores/);
  assert.throws(() => validateSafetyProbabilities([0.1, Number.NaN, 0.9]), /finite values/);
  assert.throws(() => validateSafetyProbabilities([0.1, 0.1, 0.1]), /normalized probability/);
});
