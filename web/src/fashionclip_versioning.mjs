export const FASHIONCLIP_MODEL_KEY = 'fashionclip2_vision_512_v1';
export const FASHIONCLIP_PREPROCESSING_KEY = 'fashionclip224_center_v1';
export const FASHIONCLIP_MODEL_REPOSITORY = 'Frapic/fashion-clip-onnx';
export const FASHIONCLIP_MODEL_FILENAME = 'vision_model.onnx';
export const FASHIONCLIP_MODEL_PATH = '/static/models/fashionclip/vision_model.onnx';
export const FASHIONCLIP_MANIFEST_PATH = FASHIONCLIP_MODEL_PATH + '.manifest.json';
export const FASHIONCLIP_MODEL_CACHE = 'tvs-models-v2.0.1';
export const LEGACY_FASHIONCLIP_REVISION = 'main';

const COMMIT_SHA_PATTERN = /^[0-9a-f]{40}$/i;
const SHA256_PATTERN = /^[0-9a-f]{64}$/i;

export function isCommitSha(value) {
  return typeof value === 'string' && COMMIT_SHA_PATTERN.test(value);
}

export function isSha256(value) {
  return typeof value === 'string' && SHA256_PATTERN.test(value);
}

export function pinnedFashionClipUrl(revision) {
  if (!isCommitSha(revision)) {
    throw new TypeError('FashionCLIP revision must be a 40-character immutable commit SHA.');
  }
  return `https://huggingface.co/${FASHIONCLIP_MODEL_REPOSITORY}/resolve/${revision}/${FASHIONCLIP_MODEL_FILENAME}`;
}

export function parseFashionClipHubMetadata(metadata) {
  if (!metadata || typeof metadata !== 'object' || !isCommitSha(metadata.sha)) {
    throw new Error('Hugging Face did not return a valid immutable repository commit SHA.');
  }
  if (!Array.isArray(metadata.siblings)) {
    throw new Error('Hugging Face model metadata did not include file metadata.');
  }
  const file = metadata.siblings.find((item) => item?.rfilename === FASHIONCLIP_MODEL_FILENAME);
  const rawOid = file?.lfs?.oid;
  const artifactSha256 = typeof rawOid === 'string'
    ? rawOid.replace(/^sha256:/i, '').toLowerCase()
    : '';
  const sizeBytes = Number(file?.lfs?.size ?? file?.size);
  if (!isSha256(artifactSha256) || !Number.isSafeInteger(sizeBytes) || sizeBytes <= 0) {
    throw new Error('Hugging Face did not provide a valid LFS SHA-256 and file size for FashionCLIP.');
  }
  return {
    repository: FASHIONCLIP_MODEL_REPOSITORY,
    model_revision: metadata.sha.toLowerCase(),
    filename: FASHIONCLIP_MODEL_FILENAME,
    artifact_sha256: artifactSha256,
    size_bytes: sizeBytes,
  };
}

export async function resolveFashionClipArtifact(fetchImpl = globalThis.fetch) {
  if (typeof fetchImpl !== 'function') throw new Error('Fetch is unavailable for model metadata resolution.');
  const response = await fetchImpl(
    `https://huggingface.co/api/models/${FASHIONCLIP_MODEL_REPOSITORY}?blobs=true`,
    { method: 'GET', mode: 'cors', credentials: 'omit', cache: 'no-store' },
  );
  if (!response.ok) throw new Error(`FashionCLIP metadata request failed: HTTP ${response.status}`);
  return parseFashionClipHubMetadata(await response.json());
}

export function createPinnedFashionClipManifest(artifact, resolvedAt = new Date().toISOString()) {
  if (!artifact || !isCommitSha(artifact.model_revision) || !isSha256(artifact.artifact_sha256)
      || !Number.isSafeInteger(artifact.size_bytes) || artifact.size_bytes <= 0) {
    throw new TypeError('Cannot create a FashionCLIP manifest from incomplete artifact metadata.');
  }
  return {
    schema_version: 1,
    model_key: FASHIONCLIP_MODEL_KEY,
    model_revision: artifact.model_revision.toLowerCase(),
    preprocessing_key: FASHIONCLIP_PREPROCESSING_KEY,
    repository: FASHIONCLIP_MODEL_REPOSITORY,
    filename: FASHIONCLIP_MODEL_FILENAME,
    artifact_sha256: artifact.artifact_sha256.toLowerCase(),
    size_bytes: artifact.size_bytes,
    source_url: pinnedFashionClipUrl(artifact.model_revision),
    revision_kind: 'immutable_huggingface_commit',
    resolved_at: resolvedAt,
  };
}

export function createLegacyFashionClipManifest(resolvedAt = new Date().toISOString()) {
  return {
    schema_version: 1,
    model_key: FASHIONCLIP_MODEL_KEY,
    model_revision: LEGACY_FASHIONCLIP_REVISION,
    preprocessing_key: FASHIONCLIP_PREPROCESSING_KEY,
    repository: FASHIONCLIP_MODEL_REPOSITORY,
    filename: FASHIONCLIP_MODEL_FILENAME,
    artifact_sha256: null,
    size_bytes: null,
    source_url: `https://huggingface.co/${FASHIONCLIP_MODEL_REPOSITORY}/resolve/main/${FASHIONCLIP_MODEL_FILENAME}`,
    revision_kind: 'legacy_unpinned',
    resolved_at: resolvedAt,
    compatibility_note: 'Existing cached weights predate immutable model manifests. Keep their vectors under revision main until an explicit re-download and reindex is approved.',
  };
}

export function assertFashionClipArtifactIdentity(manifest, { byteLength, sha256 }) {
  if (manifest?.revision_kind === 'legacy_unpinned' && manifest.model_revision === LEGACY_FASHIONCLIP_REVISION) {
    return true;
  }
  if (!Number.isSafeInteger(byteLength) || byteLength !== manifest.size_bytes
      || !isSha256(sha256) || sha256.toLowerCase() !== manifest.artifact_sha256) {
    throw new Error('Cached FashionCLIP bytes do not match the pinned size and SHA-256 in its manifest.');
  }
  return true;
}

export function validateFashionClipManifest(manifest, { allowLegacy = true } = {}) {
  if (!manifest || typeof manifest !== 'object'
      || manifest.schema_version !== 1
      || manifest.model_key !== FASHIONCLIP_MODEL_KEY
      || manifest.preprocessing_key !== FASHIONCLIP_PREPROCESSING_KEY
      || manifest.filename !== FASHIONCLIP_MODEL_FILENAME) {
    throw new Error('FashionCLIP manifest has an unsupported model or preprocessing contract.');
  }
  if (manifest.model_revision === LEGACY_FASHIONCLIP_REVISION && allowLegacy
      && manifest.revision_kind === 'legacy_unpinned') return manifest;
  if (!isCommitSha(manifest.model_revision)
      || !isSha256(manifest.artifact_sha256)
      || !Number.isSafeInteger(manifest.size_bytes)
      || manifest.size_bytes <= 0
      || manifest.revision_kind !== 'immutable_huggingface_commit') {
    throw new Error('FashionCLIP manifest is missing immutable revision or artifact integrity metadata.');
  }
  if (manifest.source_url !== pinnedFashionClipUrl(manifest.model_revision)) {
    throw new Error('FashionCLIP manifest source URL does not match its immutable revision.');
  }
  return manifest;
}

export async function readCachedFashionClipBundle(cacheStorage = globalThis.caches) {
  if (!cacheStorage?.open) throw new Error('Cache Storage is unavailable in this browser.');

  const cache = await cacheStorage.open(FASHIONCLIP_MODEL_CACHE);
  const manifestResponse = await cache.match(FASHIONCLIP_MANIFEST_PATH);
  if (!manifestResponse) return null;

  const manifest = validateFashionClipManifest(await manifestResponse.json());
  const modelResponse = await cache.match(FASHIONCLIP_MODEL_PATH);
  if (!modelResponse) {
    await cache.delete(FASHIONCLIP_MANIFEST_PATH);
    return null;
  }

  // Read the exact cached artifact once and pass these bytes directly to ONNX Runtime.
  // Do not hand ORT a URL here: the model is stored in Cache Storage, not guaranteed
  // to exist as a server-side /static file, and a newly installed Service Worker may
  // not control the current page yet.
  const modelBuffer = await modelResponse.arrayBuffer();

  if (manifest.revision_kind === 'immutable_huggingface_commit') {
    try {
      if (!globalThis.crypto?.subtle) throw new Error('Secure SHA-256 verification requires HTTPS.');
      const digestBytes = await crypto.subtle.digest('SHA-256', modelBuffer);
      const actualDigest = Array.from(new Uint8Array(digestBytes), (value) => value.toString(16).padStart(2, '0')).join('');
      assertFashionClipArtifactIdentity(manifest, {
        byteLength: modelBuffer.byteLength,
        sha256: actualDigest,
      });
    } catch (error) {
      await cache.delete(FASHIONCLIP_MODEL_PATH);
      await cache.delete(FASHIONCLIP_MANIFEST_PATH);
      throw error;
    }
  }

  return {
    manifest,
    modelBytes: new Uint8Array(modelBuffer),
  };
}

export async function readCachedFashionClipManifest(cacheStorage = globalThis.caches) {
  const bundle = await readCachedFashionClipBundle(cacheStorage);
  return bundle?.manifest ?? null;
}

export async function writeCachedFashionClipManifest(manifest, cacheStorage = globalThis.caches) {
  validateFashionClipManifest(manifest);
  if (!cacheStorage?.open) throw new Error('Cache Storage is unavailable in this browser.');
  const cache = await cacheStorage.open(FASHIONCLIP_MODEL_CACHE);
  await cache.put(FASHIONCLIP_MANIFEST_PATH, new Response(JSON.stringify(manifest), {
    headers: { 'Content-Type': 'application/json', 'Cache-Control': 'no-store' },
  }));
  return manifest;
}
