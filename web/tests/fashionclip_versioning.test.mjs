import test from 'node:test';
import assert from 'node:assert/strict';
import {
  createLegacyFashionClipManifest,
  createPinnedFashionClipManifest,
  assertFashionClipArtifactIdentity,
  parseFashionClipHubMetadata,
  pinnedFashionClipUrl,
  readCachedFashionClipBundle,
  FASHIONCLIP_MANIFEST_PATH,
  FASHIONCLIP_MODEL_CACHE,
  FASHIONCLIP_MODEL_PATH,
  validateFashionClipManifest,
} from '../src/fashionclip_versioning.mjs';

const commit = '0123456789abcdef0123456789abcdef01234567';
const digest = 'a'.repeat(64);

test('FashionCLIP URL uses an immutable repository commit', () => {
  assert.equal(
    pinnedFashionClipUrl(commit),
    `https://huggingface.co/Frapic/fashion-clip-onnx/resolve/${commit}/vision_model.onnx`,
  );
  assert.throws(() => pinnedFashionClipUrl('main'), /immutable commit SHA/);
});

test('metadata resolution requires a commit SHA and matching LFS artifact identity', () => {
  const artifact = parseFashionClipHubMetadata({
    sha: commit,
    siblings: [{
      rfilename: 'vision_model.onnx',
      lfs: { oid: `sha256:${digest}`, size: 353000000 },
    }],
  });
  assert.equal(artifact.model_revision, commit);
  assert.equal(artifact.artifact_sha256, digest);
  assert.equal(artifact.size_bytes, 353000000);
  assert.throws(() => parseFashionClipHubMetadata({ sha: 'main', siblings: [] }), /commit SHA/);
  assert.throws(() => parseFashionClipHubMetadata({
    sha: commit, siblings: [{ rfilename: 'vision_model.onnx' }],
  }), /LFS SHA-256/);
});

test('pinned manifest binds the artifact hash and preprocessing identity', () => {
  const manifest = createPinnedFashionClipManifest({
    model_revision: commit, artifact_sha256: digest, size_bytes: 353000000,
  }, '2026-11-29T00:00:00.000Z');
  assert.equal(validateFashionClipManifest(manifest), manifest);
  assert.equal(manifest.revision_kind, 'immutable_huggingface_commit');
  assert.equal(assertFashionClipArtifactIdentity(manifest, {
    byteLength: manifest.size_bytes,
    sha256: digest,
  }), true);
  assert.throws(() => assertFashionClipArtifactIdentity(manifest, {
    byteLength: manifest.size_bytes - 1,
    sha256: digest,
  }), /do not match/);
  assert.throws(() => assertFashionClipArtifactIdentity(manifest, {
    byteLength: manifest.size_bytes,
    sha256: '0'.repeat(64),
  }), /do not match/);
  assert.throws(() => validateFashionClipManifest({
    ...manifest, source_url: 'https://huggingface.co/Frapic/fashion-clip-onnx/resolve/main/vision_model.onnx',
  }), /source URL/);
  assert.throws(() => validateFashionClipManifest({
    ...manifest, artifact_sha256: 'not-a-digest',
  }), /integrity metadata/);
});

test('legacy cached models retain the explicit legacy identity', () => {
  const manifest = createLegacyFashionClipManifest('2026-11-29T00:00:00.000Z');
  assert.equal(validateFashionClipManifest(manifest).model_revision, 'main');
  assert.equal(manifest.revision_kind, 'legacy_unpinned');
});


function makeCacheStorage(manifest, modelBytes) {
  const deleted = [];
  const cache = {
    async match(key) {
      if (key === FASHIONCLIP_MANIFEST_PATH) {
        return manifest ? new Response(JSON.stringify(manifest), {
          headers: { 'Content-Type': 'application/json' },
        }) : null;
      }
      if (key === FASHIONCLIP_MODEL_PATH) {
        return modelBytes ? new Response(modelBytes) : null;
      }
      return null;
    },
    async delete(key) {
      deleted.push(key);
      return true;
    },
  };
  return {
    deleted,
    async open(name) {
      assert.equal(name, FASHIONCLIP_MODEL_CACHE);
      return cache;
    },
  };
}

async function sha256Hex(bytes) {
  const digestBytes = await crypto.subtle.digest('SHA-256', bytes);
  return Array.from(new Uint8Array(digestBytes), (value) => value.toString(16).padStart(2, '0')).join('');
}

test('cached FashionCLIP bundle returns verified bytes for direct ONNX Runtime loading', async () => {
  const modelBytes = Uint8Array.from([0x08, 0x01, 0x12, 0x03, 0x4f, 0x4e, 0x58]);
  const manifest = createPinnedFashionClipManifest({
    model_revision: commit,
    artifact_sha256: await sha256Hex(modelBytes),
    size_bytes: modelBytes.byteLength,
  });
  const cacheStorage = makeCacheStorage(manifest, modelBytes);
  const bundle = await readCachedFashionClipBundle(cacheStorage);
  assert.equal(bundle.manifest.model_revision, commit);
  assert.ok(bundle.modelBytes instanceof Uint8Array);
  assert.deepEqual(Array.from(bundle.modelBytes), Array.from(modelBytes));
  assert.deepEqual(cacheStorage.deleted, []);
});

test('tampered cached FashionCLIP bytes are rejected and both cache entries are deleted', async () => {
  const expectedBytes = Uint8Array.from([1, 2, 3, 4]);
  const tamperedBytes = Uint8Array.from([1, 2, 3, 5]);
  const manifest = createPinnedFashionClipManifest({
    model_revision: commit,
    artifact_sha256: await sha256Hex(expectedBytes),
    size_bytes: expectedBytes.byteLength,
  });
  const cacheStorage = makeCacheStorage(manifest, tamperedBytes);
  await assert.rejects(readCachedFashionClipBundle(cacheStorage), /do not match/);
  assert.deepEqual(cacheStorage.deleted.sort(), [FASHIONCLIP_MANIFEST_PATH, FASHIONCLIP_MODEL_PATH].sort());
});

test('cache bundle detects an orphan manifest when the model bytes are missing', async () => {
  const manifest = createLegacyFashionClipManifest('2026-11-29T00:00:00.000Z');
  const cacheStorage = makeCacheStorage(manifest, null);
  assert.equal(await readCachedFashionClipBundle(cacheStorage), null);
  assert.deepEqual(cacheStorage.deleted, [FASHIONCLIP_MANIFEST_PATH]);
});
