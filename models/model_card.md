# Model card: FashionCLIP 2.0 image retrieval backbone

## Intended use

Fashion-oriented nearest-neighbor retrieval for outfit, garment and fashion-style similarity across private Telegram groups accessible to the authenticated user.

## Base checkpoint

`patrickjohncyh/fashion-clip` (FashionCLIP 2.0), with the browser ONNX encoder provided by `Frapic/fashion-clip-onnx`.

## Architecture and vector contract

- CLIP ViT-B/32 family.
- Input image: RGB, resize shortest edge to 224, center crop 224x224, CLIP channel normalization.
- Image projection: 512 dimensions.
- Apply L2 normalization before persistence.
- Store in PostgreSQL as `vector(512)`.
- Query using cosine distance (`<=>`).

## Training data and limitations

The upstream FashionCLIP project reports training on over 700K image-text pairs from Farfetch. This means it is already adapted to the fashion domain, but it may not match the exact distribution of Telegram images, Egyptian street fashion, phone-camera conditions or the user's own definitions of similarity. Evaluate it on a held-out Telegram sample before production use.

The four conversation seed images are provisional annotations and are not sufficient for custom fine-tuning. They are excluded from automatic training. The eight synthetic relation examples are not image pairs and must not be used as evaluation evidence.

## Risk controls

- No face recognition or identity embeddings.
- Do not use headwear to infer religion or identity.
- Body-shape labels and coverage estimates are optional, weak metadata and excluded from primary similarity scoring by default.
- Respect Telegram access restrictions and source chat permissions.
- Candidate image bytes remain in the browser; only embeddings and necessary message metadata are sent to the server.

## Evaluation required

Measure Recall@K, Precision@K, mAP@K, nDCG@K and latency on human-reviewed, group/duplicate-family-separated test data. Use separate thresholds for exact outfit matching and broad style similarity. Cosine similarity is a ranking score, not a probability.


## Fine-tuning gate

The fine-tuning script requires at least 10 real human-reviewed triplets in each of train, validation, and test, checks duplicate-family split leakage, excludes all synthetic rows, and now reports held-out pairwise accuracy and cosine margin. These triplet metrics are not full retrieval Recall@K or mAP; the separate ranking evaluator must be used for that claim.
