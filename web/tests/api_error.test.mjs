import test from 'node:test';
import assert from 'node:assert/strict';
import { formatApiErrorDetail, createHttpApiError } from '../src/api_error.mjs';

test('Pydantic validation arrays become readable field-specific messages', () => {
  assert.equal(
    formatApiErrorDetail([
      { loc: ['body', 'embeddings', 1, 'execution_provider'], msg: 'Extra inputs are not permitted.' },
      { loc: ['body', 'reference_key'], msg: 'Field required' },
    ]),
    'embeddings.1.execution_provider: Extra inputs are not permitted. | reference_key: Field required',
  );
});

test('API error formatter preserves strings and serializes structured objects', () => {
  assert.equal(formatApiErrorDetail('Not authorized'), 'Not authorized');
  assert.equal(formatApiErrorDetail({ message: 'Conflict' }), 'Conflict');
  assert.equal(formatApiErrorDetail({ code: 'bad_request' }), '{"code":"bad_request"}');
});


test('HTTP API errors preserve status, safe code and bounded retry metadata', () => {
  const error = createHttpApiError({
    status: 429,
    headers: { get: (name) => name === 'Retry-After' ? '3' : null },
  }, { detail: 'Rate limited', code: 'rate_limited' });

  assert.equal(error.message, 'Rate limited');
  assert.equal(error.status, 429);
  assert.equal(error.code, 'rate_limited');
  assert.equal(error.retryAfterMs, 3_000);
});

test('HTTP API errors support date Retry-After headers', () => {
  const retryDate = new Date(Date.now() + 2_000).toUTCString();
  const error = createHttpApiError({
    status: 503,
    headers: { get: (name) => name === 'Retry-After' ? retryDate : null },
  }, { message: 'Temporarily unavailable' });

  assert.equal(error.status, 503);
  assert.ok(error.retryAfterMs >= 0 && error.retryAfterMs <= 2_000);
});

test('HTTP API errors do not expose raw headers or credentials', () => {
  const error = createHttpApiError({
    status: 401,
    headers: { get: () => 'Bearer secret-token' },
  }, { detail: 'Unauthorized' });

  assert.equal(error.status, 401);
  assert.equal(error.retryAfterMs, undefined);
  assert.equal(error.message, 'Unauthorized');
  assert.equal(JSON.stringify(error), '{}');
});
