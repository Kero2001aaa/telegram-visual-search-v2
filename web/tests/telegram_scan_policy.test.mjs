import test from 'node:test';
import assert from 'node:assert/strict';
import {
  TELEGRAM_SCAN_BATCH_SIZE,
  getTelegramScanModelPolicy,
  shouldPreserveExistingEnrichment,
  getTelegramScanPageLimit,
  getTelegramScanProgressPercent,
  classifyTelegramScanFailure,
  getTelegramScanRetryDelayMs,
  runWithBoundedRetry,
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


test('permanent HTTP and Telegram authentication failures are never retried', () => {
  assert.equal(classifyTelegramScanFailure({ status: 401 }), 'permanent');
  assert.equal(classifyTelegramScanFailure({ status: 422 }), 'permanent');
  assert.equal(classifyTelegramScanFailure({ code: 'AUTH_KEY_UNREGISTERED' }), 'permanent');
  assert.equal(classifyTelegramScanFailure({ code: 'TELEGRAM_AUTH_REQUIRED' }), 'permanent');
});

test('network, FloodWait, rate-limit and server failures are classified as transient', () => {
  assert.equal(classifyTelegramScanFailure(new TypeError('Failed to fetch')), 'transient');
  assert.equal(classifyTelegramScanFailure({ status: 429 }), 'transient');
  assert.equal(classifyTelegramScanFailure({ status: 503 }), 'transient');
  assert.equal(classifyTelegramScanFailure({ name: 'FloodWaitError', message: 'FLOOD_WAIT_12' }), 'transient');
});

test('unknown errors require manual review and are not retried automatically', () => {
  assert.equal(classifyTelegramScanFailure(new Error('Unexpected data shape')), 'unknown');
  assert.equal(classifyTelegramScanFailure(new TypeError('Cannot read properties of undefined')), 'unknown');
});

test('retry delay grows exponentially and honors a bounded server retry hint', () => {
  assert.equal(getTelegramScanRetryDelayMs(1), 500);
  assert.equal(getTelegramScanRetryDelayMs(2), 1_000);
  assert.equal(getTelegramScanRetryDelayMs(4), 4_000);
  assert.equal(getTelegramScanRetryDelayMs(5, 20_000), 5_000);
});

test('bounded retry retries transient operations at most three times', async () => {
  let attempts = 0;
  const delays = [];
  const result = await runWithBoundedRetry(async () => {
    attempts += 1;
    if (attempts < 3) throw Object.assign(new Error('temporary network'), { name: 'TypeError' });
    return 'ok';
  }, { sleep: async (milliseconds) => delays.push(milliseconds) });

  assert.equal(result, 'ok');
  assert.equal(attempts, 3);
  assert.deepEqual(delays, [500, 1_000]);
});

test('bounded retry does not retry permanent or unknown failures', async () => {
  for (const failure of [
    Object.assign(new Error('forbidden'), { status: 403 }),
    new Error('unexpected failure'),
  ]) {
    let attempts = 0;
    await assert.rejects(() => runWithBoundedRetry(async () => {
      attempts += 1;
      throw failure;
    }, { sleep: async () => {} }));
    assert.equal(attempts, 1);
  }
});

test('bounded retry rejects unsafe unbounded settings', async () => {
  await assert.rejects(
    () => runWithBoundedRetry(async () => 'ok', { maxAttempts: 20 }),
    RangeError,
  );
});
