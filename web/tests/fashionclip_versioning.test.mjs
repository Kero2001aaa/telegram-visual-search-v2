import test from 'node:test';
import assert from 'node:assert/strict';
import {
  createLegacyFashionClipManifest,
  createPinnedFashionClipManifest,
  assertFashionClipArtifactIdentity,
  parseFashionClipHubMetadata,
  pinnedFashionClipUrl,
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
