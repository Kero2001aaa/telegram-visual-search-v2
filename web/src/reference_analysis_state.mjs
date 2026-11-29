export const REFERENCE_ANALYSIS_STALE_MS = 15 * 60 * 1000;

export function isStaleReferenceAnalysis(item, now = Date.now()) {
  if (item?.analysis_status !== 'processing') return false;

  const updatedAt = Date.parse(item.analysis_updated_at);
  if (!Number.isFinite(updatedAt)) return true;

  return now >= updatedAt && now - updatedAt >= REFERENCE_ANALYSIS_STALE_MS;
}

export function isReferenceAnalysisActive(item, now = Date.now()) {
  return item?.analysis_status === 'processing'
    && !isStaleReferenceAnalysis(item, now);
}

export function getReferenceAnalysisTargets(items, {
  hasModel,
  fashionClipModelKey,
  modaModelKey,
  modaEnabled = false,
  safetyEnabled = false,
} = {}, now = Date.now()) {
  if (typeof hasModel !== 'function') {
    throw new TypeError('getReferenceAnalysisTargets requires a hasModel function');
  }

  return (Array.isArray(items) ? items : []).filter((item) => {
    if (isReferenceAnalysisActive(item, now)) return false;

    return item?.analysis_status === 'pending'
      || item?.analysis_status === 'failed'
      || isStaleReferenceAnalysis(item, now)
      || !hasModel(item, fashionClipModelKey)
      || (modaEnabled && !hasModel(item, modaModelKey))
      || !item?.target_audience_analysis
      || (safetyEnabled && !item?.safety_analysis);
  });
}
