export function isFreshThumbnailCache(entry, expectedSha256) {
  if (!entry || typeof entry !== 'object' || !entry.blob) return false;
  if (typeof expectedSha256 !== 'string' || !/^[a-f0-9]{64}$/i.test(expectedSha256)) return false;
  return typeof entry.sha256 === 'string' && entry.sha256.toLowerCase() === expectedSha256.toLowerCase();
}

export function buildVersionedPreviewUrl(assetId, sha256) {
  const id = encodeURIComponent(String(assetId));
  const version = typeof sha256 === 'string' && sha256
    ? sha256
    : String(assetId);
  return `/api/assets/${id}/preview?v=${encodeURIComponent(version)}`;
}
