export function getSiglipDtype(device) {
  // The fp16 ONNX artifact produced non-finite logits on the tested WebGPU path.
  // Use the available fp32 graph for numerical stability on WebGPU; retain q8 for WASM.
  return device === 'webgpu' ? 'fp32' : 'q8';
}

export function sigmoidScore(logit) {
  const value = Number(logit);
  if (!Number.isFinite(value)) throw new Error('SigLIP logit must be finite.');
  return value >= 0
    ? 1 / (1 + Math.exp(-value))
    : Math.exp(value) / (1 + Math.exp(value));
}

export function scoresFromSiglipLogits(labels, logits) {
  if (!Array.isArray(labels) || labels.length === 0) {
    throw new Error('SigLIP labels must be a non-empty array.');
  }
  if (!logits?.data || logits.dims?.[0] !== 1 || logits.dims?.[1] !== labels.length
    || logits.data.length !== labels.length) {
    throw new Error('SigLIP returned an invalid image-text logits tensor.');
  }
  const nonFinite = [];
  for (let index = 0; index < logits.data.length; index += 1) {
    const value = Number(logits.data[index]);
    if (!Number.isFinite(value)) {
      nonFinite.push(`${labels[index]}=${String(logits.data[index])}`);
    }
  }
  if (nonFinite.length) {
    throw new Error(
      `SigLIP returned ${nonFinite.length}/${labels.length} non-finite logits; first affected labels: ${nonFinite.slice(0, 5).join(', ')}.`,
    );
  }
  return new Map(labels.map((label, index) => [label, sigmoidScore(logits.data[index])]));
}

export function rankSiglipFacetEntries(entries, scoreByLabel, limit) {
  const result = {};
  for (const [facet, candidates] of entries) {
    const missing = candidates.filter((label) => !scoreByLabel.has(label));
    if (missing.length) {
      throw new Error(`SigLIP omitted ${missing.length} candidate scores in facet ${facet}.`);
    }
    result[facet] = candidates.map((label) => ({
      label,
      score: scoreByLabel.get(label),
      score_semantics: 'independent_sigmoid_similarity_score',
    })).sort((left, right) => right.score - left.score).slice(0, limit);
  }
  return result;
}
