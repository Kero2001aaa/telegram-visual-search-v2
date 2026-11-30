import test from 'node:test';
import assert from 'node:assert/strict';
import {
  collapseExactDuplicateReviewCandidates,
  shuffleReviewCandidates,
} from '../src/blind_review.mjs';

test('exact SHA-256 reposts collapse to one representative and retain all source asset IDs', () => {
  const digest = 'a'.repeat(64);
  const result = collapseExactDuplicateReviewCandidates([
    { asset_id: 10, sha256: digest, chat_title: 'Group A' },
    { asset_id: 4, sha256: digest, chat_title: 'Group B' },
    { asset_id: 15, sha256: 'b'.repeat(64), chat_title: 'Group C' },
  ]);
  assert.equal(result.items.length, 2);
  const duplicate = result.items.find((item) => item.duplicate_family_key === `sha256:${digest}`);
  assert.equal(duplicate.asset_id, 4);
  assert.equal(duplicate.duplicate_count, 2);
  assert.deepEqual(duplicate.duplicate_asset_ids, [10, 4]);
  assert.deepEqual(result.remapIds([10, 4, 15, 10]), [4, 15]);
});

test('missing or malformed SHA values do not collapse unrelated assets', () => {
  const result = collapseExactDuplicateReviewCandidates([
    { asset_id: 1, sha256: 'invalid' },
    { asset_id: 2, sha256: 'invalid' },
    { asset_id: 3, sha256: null },
  ]);
  assert.equal(result.items.length, 3);
  assert.deepEqual(result.remapIds([1, 2, 3]), [1, 2, 3]);
});

test('blind review shuffle is a permutation and does not mutate the source list', () => {
  const input = [1, 2, 3, 4, 5];
  let value = 0;
  const shuffled = shuffleReviewCandidates(input, (array) => {
    array[0] = value++ * 1000;
  });
  assert.deepEqual(input, [1, 2, 3, 4, 5]);
  assert.deepEqual([...shuffled].sort((a, b) => a - b), input);
});
