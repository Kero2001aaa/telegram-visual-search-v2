/** Convert model runtime outputs into the strict API embedding schema. */
function persistedEmbedding(item, overrides = {}) {
  if (!item || !Array.isArray(item.vector)) return null;
  return {
    model_key: item.model_key,
    model_revision: item.model_revision,
    preprocessing_key: item.preprocessing_key,
    embedding_kind: overrides.embedding_kind ?? item.embedding_kind ?? 'global',
    crop_index: overrides.crop_index ?? item.crop_index ?? -1,
    crop_label: overrides.crop_label ?? item.crop_label ?? null,
    vector: item.vector,
    is_l2_normalized: true,
  };
}

export function createModelEmbeddings(reference) {
  const items = [
    reference?.embedding,
    ...(reference?.analysis?.crop_embeddings || []),
  ].map((item) => persistedEmbedding(item)).filter(Boolean);

  const moda = persistedEmbedding(reference?.modaEmbedding, {
    embedding_kind: 'global',
    crop_index: -1,
    crop_label: null,
  });
  if (moda) items.push(moda);
  return items;
}
