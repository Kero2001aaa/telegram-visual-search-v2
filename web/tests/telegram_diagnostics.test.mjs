import test from 'node:test';
import assert from 'node:assert/strict';
import {
  bytesToBase64Url,
  describeTelegramError,
  describeWebSocketClose,
  formatQrExpiry,
  safeWebSocketTarget,
} from '../src/telegram_diagnostics.mjs';

test('safeWebSocketTarget omits query parameters and fragments', () => {
  assert.equal(
    safeWebSocketTarget('wss://venus.web.telegram.org/apiws?token=secret#fragment'),
    'wss://venus.web.telegram.org/apiws',
  );
});

test('safeWebSocketTarget rejects malformed endpoints without leaking input', () => {
  assert.equal(safeWebSocketTarget('not a websocket url?secret=1'), 'unparseable-websocket-url');
});

test('describeWebSocketClose preserves close code, reason and clean status', () => {
  assert.deepEqual(describeWebSocketClose({ code: 1000, reason: 'normal', wasClean: true }), {
    code: 1000,
    reason: 'normal',
    wasClean: true,
  });
});

test('describeTelegramError preserves Telegram RPC fields', () => {
  const error = new Error('Bad request');
  error.code = 400;
  error.errorMessage = 'API_ID_INVALID';
  assert.deepEqual(describeTelegramError(error), {
    name: 'Error',
    message: 'Bad request',
    code: 400,
    errorMessage: 'API_ID_INVALID',
  });
});

test('bytesToBase64Url encodes byte arrays using URL-safe alphabet without padding', () => {
  assert.equal(bytesToBase64Url(new Uint8Array([251, 255, 239])), '-__v');
});

test('bytesToBase64Url rejects empty and non-byte values', () => {
  assert.throws(() => bytesToBase64Url(new Uint8Array()), /empty QR token/);
  assert.throws(() => bytesToBase64Url('secret'), /byte array/);
});

test('formatQrExpiry reports remaining seconds and expired tokens', () => {
  const now = 1_800_000_000_000;
  assert.equal(formatQrExpiry(now / 1000 + 60, now), 'صلاحية الرمز: 60 ثانية');
  assert.equal(formatQrExpiry(now / 1000 - 1, now), 'انتهت صلاحية الرمز؛ جارٍ طلب رمز جديد…');
  assert.equal(formatQrExpiry(null, now), '');
});
