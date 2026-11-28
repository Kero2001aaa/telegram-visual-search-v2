const LABEL_TO_CATEGORY = new Map([
  ["women's fashion apparel", 'women'],
  ["men's fashion apparel", 'men'],
  ['unisex fashion apparel for all genders', 'unisex'],
  ["boys' fashion apparel", 'boys'],
  ["girls' fashion apparel", 'girls'],
]);

export function normalizeTargetAudience(facets) {
  const candidates = (facets?.target_audience || []).slice(0, 5);
  const top = candidates[0];
  const second = candidates[1];
  const margin = top && second ? Number(top.score) - Number(second.score) : 0;
  const category = top ? LABEL_TO_CATEGORY.get(top.label) : null;
  const confident = Boolean(category) && Number(top.score) >= 0.30 && margin >= 0.08;
  return {
    category: confident ? category : 'unknown',
    best_match: top?.label || null,
    ranking_score: Number(top?.score ?? 0),
    top_two_margin: margin,
    candidates: candidates.map(({ label, score }) => ({ label, ranking_score: Number(score) })),
    semantics: 'uncalibrated_siglip_zero_shot_ranking_not_probability',
    subject: 'target market of visible clothing only; not the identity or gender of a person in the image',
    uncertainty_rule: 'unknown unless top score >= 0.30 and top-two margin >= 0.08',
  };
}
