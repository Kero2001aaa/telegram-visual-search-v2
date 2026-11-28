# Annotation Guidelines

## Record policy
- One record equals one image/media item. Use nested arrays for any number of garments, accessories, text regions and embedding crops. Never hard-code garment_1/garment_2 columns.
- Use `null` when a field cannot be determined. Use `unknown` only when the field's controlled vocabulary explicitly includes it. Use `not_visible` for an item that is out of view but whose field is relevant.
- Every non-trivial annotation should carry `annotation_type`, `confidence`, `evidence_note`, model/version if model-generated, and human approval state.
- Do not present synthetic examples as actual observed data. Keep them in a separate file/split.

## Observation vs inference
- Direct observation: visible black top, long sleeves, blue scarf, visible decorative cuff stripes.
- Visual inference: a fabric appears denim-like, satin-like or knitted. Never assert fibre composition from appearance alone.
- Unknown: exact blend, brand, price, garment size, true body measurements, exact textile construction when not visible.

## Garment annotation
- Annotate every visible garment separately, including layers tied around the waist.
- Category is broad (top/bottom/one_piece/outerwear); subtype is more specific (zip_front_top, wide_leg_trousers, one_shoulder_dress).
- `fit` describes the garment-to-body relation (fitted/slim/regular/relaxed/oversized), not the person's body type.
- `cut` describes construction (wide_leg, one_shoulder, ruched, asymmetric, etc.). A garment can have multiple cut labels.
- `fabric_visual` records texture, finish, drape, opacity and stretch appearance. Put possible fibre/material guesses into `fiber_hypotheses` with low/moderate confidence and evidence.

## Headwear
- `head_cover_present` is a plain visible yes/no/unknown attribute.
- Distinguish headscarf/head_wrap from bandana/headband. A narrow hair band is not a full headscarf. Record how much hair, neck and chest are visually covered.
- Do not infer religion, ethnicity, identity, beliefs or social group. A `hijab_style_headscarf` tag, where used, means visual scarf styling only.

## Body-shape visual grouping
- Optional weak feature only. Use neutral silhouette cues (waist_defined_visual, upper_body_visually_wider, lower_body_visually_wider, balanced_visual_proportions, straight_visual_silhouette, curved_visual_outline).
- Never infer weight, measurements, health, attractiveness, or a fixed anatomical type.
- If clothing is fitted, ruched, padded, oversized, or obscures anatomy, state `clothing_obscures_body_shape`. If pose/crop/camera limits assessment, use the corresponding limitation or `unknown`.
- Keep `body_shape_visual` distinct from `visual_silhouette` and `garment.fit`.

## Coverage ratio protocol
- Denominator: projected body-surface area actually visible inside the image frame. Cropped/outside-frame parts are excluded; they are not exposed skin.
- Each region uses one status: covered_by_clothing, exposed, covered_by_headwear, occluded_by_accessory, cropped_out, outside_frame, unclear.
- Estimate fractions only for in-frame regions. Do not set covered/exposed fractions for cropped/outside-frame regions.
- Report range and confidence. For production percentages, prefer a human-reviewed segmentation mask and compute the ratio from pixels.
- Keep clothing coverage separate from headwear coverage and accessory occlusion. Define whether face, hands and feet are included; this package includes them when visible.

## Search labels and model outputs
- A SigLIP prompt score is a ranking signal, not calibrated probability. Never label it as image-to-image cosine similarity.
- Save exact model ID/version, prompt template version, thresholds and selected labels.
- Text prompts in the current app are English. Store canonical English tags plus optional Arabic display labels.
- Preserve raw model output separately from human-corrected/approved tags.

## Pairwise relevance labels
- Positive pair: same outfit or intentionally similar garment/style under declared query mode.
- Hard negative: superficial match on color/background/pose but not the target garment/style.
- `same_color` alone is not a positive fashion match.
- Split train/validation/test by source group/message/album and near-duplicate cluster to avoid leakage.
- Use human feedback as the gold relevance signal. Synthetic pairs are for pipeline tests, not evaluation.
