import test from 'node:test';
import assert from 'node:assert/strict';
import { formatApiErrorDetail } from '../src/api_error.mjs';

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
