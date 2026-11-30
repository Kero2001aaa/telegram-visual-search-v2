import test from 'node:test';
import assert from 'node:assert/strict';
import { buildVersionedPreviewUrl, isFreshThumbnailCache } from '../src/result_thumbnail_cache.mjs';

const shaA = 'a'.repeat(64);
const shaB = 'b'.repeat(64);

test('result thumbnail cache is used only when its content digest matches the indexed asset', () => {
  assert.equal(isFreshThumbnailCache({ blob: new Blob(['image-a']), sha256: shaA }, shaA), true);
  assert.equal(isFreshThumbnailCache({ blob: new Blob(['image-a']), sha256: shaA }, shaB), false);
  assert.equal(isFreshThumbnailCache(new Blob(['legacy-thumbnail']), shaA), false);
  assert.equal(isFreshThumbnailCache({ blob: new Blob(['no-digest']) }, shaA), false);
  assert.equal(isFreshThumbnailCache({ blob: new Blob(['invalid-digest']), sha256: 'old' }, shaA), false);
});

test('server preview URLs carry the current SHA-256 as a cache-busting identity', () => {
  assert.equal(
    buildVersionedPreviewUrl(42, shaA),
    `/api/assets/42/preview?v=${shaA}`,
  );
  assert.equal(
    buildVersionedPreviewUrl('asset/42', shaB),
    `/api/assets/asset%2F42/preview?v=${shaB}`,
  );
});

