import test from 'node:test';
import assert from 'node:assert/strict';
import {
  getReferenceAnalysisTargets,
  isReferenceAnalysisActive,
  isStaleReferenceAnalysis,
  REFERENCE_ANALYSIS_STALE_MS,
} from '../src/reference_analysis_state.mjs';

const NOW = Date.parse('2026-11-29T03:00:00.000Z');
const MODEL = 'fashionclip2_vision_512_v1';
const MODA = 'moda_fashion_distilled_512d_v1';

function readyReference(overrides = {}) {
  return {
    id: 'ref-1',
    analysis_status: 'ready',
    analysis_updated_at: new Date(NOW - 60_000).toISOString(),
    embedding_models: [MODEL, MODA],
    target_audience_analysis: { category: 'adult' },
    safety_analysis: { classification: 'SFW' },
    ...overrides,
  };
}

function hasModel(item, key) {
  return Array.isArray(item.embedding_models) && item.embedding_models.includes(key);
}

const baseOptions = {
  hasModel,
  fashionClipModelKey: MODEL,
  modaModelKey: MODA,
};

test('pending items remain eligible even when their previous vectors and analysis exist', () => {
  const item = readyReference({ analysis_status: 'pending' });
  assert.deepEqual(getReferenceAnalysisTargets([item], baseOptions, NOW), [item]);
});

test('stale processing items are eligible for retry after the lease timeout', () => {
  const item = readyReference({
    analysis_status: 'processing',
    analysis_updated_at: new Date(NOW - REFERENCE_ANALYSIS_STALE_MS - 1).toISOString(),
  });
  assert.equal(isStaleReferenceAnalysis(item, NOW), true);
  assert.equal(isReferenceAnalysisActive(item, NOW), false);
  assert.deepEqual(getReferenceAnalysisTargets([item], baseOptions, NOW), [item]);
});

test('processing items with missing or invalid timestamps are recoverable', () => {
  const withoutTimestamp = readyReference({
    analysis_status: 'processing',
    analysis_updated_at: null,
  });
  const invalidTimestamp = readyReference({
    analysis_status: 'processing',
    analysis_updated_at: 'not-a-date',
  });
  assert.equal(isStaleReferenceAnalysis(withoutTimestamp, NOW), true);
  assert.equal(isStaleReferenceAnalysis(invalidTimestamp, NOW), true);
  assert.deepEqual(
    getReferenceAnalysisTargets([withoutTimestamp, invalidTimestamp], baseOptions, NOW),
    [withoutTimestamp, invalidTimestamp],
  );
});

test('fresh processing items are excluded even when they have no vectors or annotations', () => {
  const item = readyReference({
    analysis_status: 'processing',
    analysis_updated_at: new Date(NOW - 30_000).toISOString(),
    embedding_models: [],
    target_audience_analysis: null,
  });
  assert.equal(isReferenceAnalysisActive(item, NOW), true);
  assert.deepEqual(getReferenceAnalysisTargets([item], baseOptions, NOW), []);
});

test('failed items remain retryable', () => {
  const item = readyReference({ analysis_status: 'failed' });
  assert.deepEqual(getReferenceAnalysisTargets([item], baseOptions, NOW), [item]);
});

test('ready items with missing required FashionCLIP or audience data are eligible', () => {
  const missingFashionClip = readyReference({
    embedding_models: [MODA],
  });
  const missingAudience = readyReference({
    target_audience_analysis: null,
  });
  assert.deepEqual(
    getReferenceAnalysisTargets([missingFashionClip, missingAudience], baseOptions, NOW),
    [missingFashionClip, missingAudience],
  );
});

test('optional MODA and safety models affect eligibility only when enabled', () => {
  const item = readyReference({
    embedding_models: [MODEL],
    safety_analysis: null,
  });
  assert.deepEqual(getReferenceAnalysisTargets([item], baseOptions, NOW), []);
  assert.deepEqual(
    getReferenceAnalysisTargets([item], {
      ...baseOptions,
      modaEnabled: true,
      safetyEnabled: true,
    }, NOW),
    [item],
  );
});

test('fully ready items are not queued for batch analysis', () => {
  const item = readyReference();
  assert.deepEqual(getReferenceAnalysisTargets([item], baseOptions, NOW), []);
});

test('empty or invalid collections produce no work', () => {
  assert.deepEqual(getReferenceAnalysisTargets([], baseOptions, NOW), []);
  assert.deepEqual(getReferenceAnalysisTargets(null, baseOptions, NOW), []);
  assert.throws(() => getReferenceAnalysisTargets([readyReference()], {}, NOW), /hasModel function/);
});
