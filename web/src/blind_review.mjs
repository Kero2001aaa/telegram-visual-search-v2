export function collapseExactDuplicateReviewCandidates(items) {
  const byFamily = new Map();
  const representativeByAssetId = new Map();
  for (const item of items || []) {
    const assetId = Number(item.asset_id);
    if (!Number.isSafeInteger(assetId) || assetId <= 0) continue;
    const digest = String(item.sha256 || '').trim().toLowerCase();
    const key = /^[a-f0-9]{64}$/.test(digest) ? `sha256:${digest}` : `asset:${assetId}`;
    const existing = byFamily.get(key);
    if (!existing) {
      byFamily.set(key, { ...item, duplicate_family_key: key, duplicate_count: 1, duplicate_asset_ids: [assetId] });
      continue;
    }
    existing.duplicate_count += 1;
    existing.duplicate_asset_ids.push(assetId);
    if (assetId < Number(existing.asset_id)) {
      const count = existing.duplicate_count;
      const ids = existing.duplicate_asset_ids;
      Object.assign(existing, item, {
        duplicate_family_key: key,
        duplicate_count: count,
        duplicate_asset_ids: ids,
      });
    }
  }
  const representatives = Array.from(byFamily.values());
  for (const family of representatives) {
    for (const assetId of family.duplicate_asset_ids) {
      representativeByAssetId.set(Number(assetId), Number(family.asset_id));
    }
  }
  const remapIds = (values) => {
    const seen = new Set();
    const mapped = [];
    for (const value of values || []) {
      const representative = representativeByAssetId.get(Number(value));
      if (representative == null || seen.has(representative)) continue;
      seen.add(representative);
      mapped.push(representative);
    }
    return mapped;
  };
  return { items: representatives, representativeByAssetId, remapIds };
}

export function shuffleReviewCandidates(items, getRandomValues = (array) => globalThis.crypto.getRandomValues(array)) {
  const shuffled = items.slice();
  for (let index = shuffled.length - 1; index > 0; index -= 1) {
    const random = new Uint32Array(1);
    getRandomValues(random);
    const swap = random[0] % (index + 1);
    [shuffled[index], shuffled[swap]] = [shuffled[swap], shuffled[index]];
  }
  return shuffled;
}
