# Execution boundary and limitations

1. No fine-tuned checkpoint was trained on the user's Telegram data. The available dataset contains four provisional image records and eight synthetic relationship descriptions, with no image-backed, human-judged triplets.
2. The included FashionCLIP model is already fashion-domain fine-tuned by its upstream publisher. It is a usable starting checkpoint, not a custom model trained on the user's database.
3. The ONNX vision weight is ~353 MB and was not downloaded into this archive because outbound download was unavailable in the execution environment. The exact Hugging Face model repository and download script are provided.
4. The SQL migration creates an empty HNSW index. It becomes populated as 512-dim vectors are ingested. It was not run against the live Neon database because no DATABASE_URL/credentials were supplied.
5. Current candidate image media is not stored in the server database; only matched message metadata/attributes are stored. The migration backfills these as metadata-only rows, not vectors. Re-download and embed candidate media through the connected browser before searching those historical records.
6. The new browser encoder needs an integration point in static/app.js and must be tested against the ONNX file in the target browsers. This bundle does not modify or deploy the GitHub repository.
7. The current app's SigLIP zero-shot text-prompt matching remains available as fallback; FashionCLIP vectors must be versioned and kept separate from SigLIP 768-dimensional features.
