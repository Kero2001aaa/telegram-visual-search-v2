# Model and database source references

- FashionCLIP repository and its MIT license/model description: https://github.com/patrickjohncyh/fashion-clip
- FashionCLIP upstream Hugging Face model card/files: https://huggingface.co/patrickjohncyh/fashion-clip
- FashionCLIP config declares `projection_dim: 512`: https://huggingface.co/patrickjohncyh/fashion-clip/blob/main/config.json
- FashionCLIP project describes fine-tuning over 700K Farfetch image-text pairs: https://github.com/patrickjohncyh/fashion-clip#overview
- Split ONNX FashionCLIP image encoder, 224x224 input and 512-dim output: https://huggingface.co/Frapic/fashion-clip-onnx
- pgvector HNSW/cosine operators and vector dimension limits: https://github.com/pgvector/pgvector
- Neon pgvector extension availability and `CREATE EXTENSION vector`: https://neon.com/docs/extensions/pgvector (also see https://github.com/neondatabase/website/blob/main/content/faqs/enable-pgvector-extension.md)
- pgvector SQLAlchemy adapter usage: https://github.com/pgvector/pgvector-python

The upstream model and database sources were checked on 2026-11-27. The actual downloadable model binaries were not fetched in this environment; the shell downloader in `weights/` fetches them from the repositories above.
