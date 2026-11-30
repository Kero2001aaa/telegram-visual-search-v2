import test from 'node:test';
import assert from 'node:assert/strict';
import {
  TELEGRAM_SCAN_BATCH_SIZE,
  getTelegramScanModelPolicy,
  shouldPreserveExistingEnrichment,
  getTelegramScanPageLimit,
  getTelegramScanProgressPercent,
} from '../src/telegram_scan_policy.mjs';

test('scanner checkpoints at bounded ten-message pages', () => {
  assert.equal(TELEGRAM_SCAN_BATCH_SIZE, 10);
});

test('page size shrinks to the remaining messages in a resumed job', () => {
  assert.equal(getTelegramScanPageLimit(500, 495), 5);
  assert.equal(getTelegramScanPageLimit(500, 500), 0);
  assert.equal(getTelegramScanPageLimit(500, 0), 10);
  assert.equal(getTelegramScanPageLimit(0, 125), 10);
});

test('Fast mode enables only FashionCLIP and skips optional model inference', () => {
  assert.deepEqual(
    getTelegramScanModelPolicy('fast', { modaReady: true, safetyReady: true }),
    { runDeepAnalysis: false, useModa: false, useSafety: false },
  );
});

test('Fast and failed Deep analysis preserve previously indexed enrichment', () => {
  assert.equal(shouldPreserveExistingEnrichment('fast', null), true);
  assert.equal(shouldPreserveExistingEnrichment('deep', {
    attributes: { annotation_state: 'deep_analysis_failed' },
  }), true);
  assert.equal(shouldPreserveExistingEnrichment('deep', {
    attributes: { annotation_state: 'ready' },
  }), false);
});

test('Deep mode enables optional models only when they are locally ready', () => {
  assert.deepEqual(
    getTelegramScanModelPolicy('deep', { modaReady: true, safetyReady: false }),
    { runDeepAnalysis: true, useModa: true, useSafety: false },
  );
});

test('message progress accounts for completed chats and the active chat', () => {
  assert.equal(
    getTelegramScanProgressPercent({
      completedMessages: 500,
      currentChatMessages: 125,
      maxMessages: 500,
      totalChats: 2,
    }),
    62.5,
  );
});

test('unbounded history scans do not invent a percentage', () => {
  assert.equal(
    getTelegramScanProgressPercent({
      completedMessages: 100,
      currentChatMessages: 25,
      maxMessages: 0,
      totalChats: 1,
    }),
    null,
  );
});

test('progress is clamped to the selected workload', () => {
  assert.equal(
    getTelegramScanProgressPercent({
      completedMessages: 600,
      currentChatMessages: 50,
      maxMessages: 500,
      totalChats: 1,
    }),
    100,
  );
});
