import test from 'node:test';
import assert from 'node:assert/strict';
import { createModelEmbeddings } from '../src/embedding_payload.mjs';

const vector = [1, ...Array(511).fill(0)];

test('shared persisted-embedding mapper strips runtime-only fields for reference and Telegram assets', () => {
  const result = createModelEmbeddings({
    embedding: {
      model_key: 'fashionclip2_vision_512_v1',
      model_revision: 'main',
      preprocessing_key: 'fashionclip224_center_v1',
      embedding_kind: 'global',
      crop_index: -1,
      vector,
      is_l2_normalized: true,
      execution_provider: 'webgpu',
    },
    analysis: {
      crop_embeddings: [{
        model_key: 'fashionclip2_vision_512_v1',
        model_revision: 'main',
        preprocessing_key: 'fashionclip224_center_v1',
        embedding_kind: 'region_crop',
        crop_index: 0,
        crop_label: 'coat',
        vector,
        is_l2_normalized: true,
        execution_provider: 'webgpu',
      }],
    },
    modaEmbedding: {
      model_key: 'moda_fashion_distilled_512d_v1',
      model_revision: '5db870476a54eb48b5c24b4e17243c953fd03056',
      preprocessing_key: 'moda_siglip224_squash_bicubic_v1',
      embedding_kind: 'global',
      crop_index: -1,
      vector,
      is_l2_normalized: true,
      execution_provider: 'webgpu',
      bytes: 1024,
    },
  });

  assert.equal(result.length, 3);
  assert.deepEqual(result.map((item) => item.model_key), [
    'fashionclip2_vision_512_v1',
    'fashionclip2_vision_512_v1',
    'moda_fashion_distilled_512d_v1',
  ]);
  assert.equal(result[1].embedding_kind, 'region_crop');
  assert.equal(result[1].crop_index, 0);
  assert.equal(result[2].embedding_kind, 'global');
  assert.equal(result[2].crop_index, -1);
  for (const item of result) {
    assert.equal(item.vector.length, 512);
    assert.equal(item.is_l2_normalized, true);
    assert.equal(Object.hasOwn(item, 'execution_provider'), false);
    assert.equal(Object.hasOwn(item, 'bytes'), false);
    assert.deepEqual(Object.keys(item).sort(), [
      'crop_index', 'crop_label', 'embedding_kind', 'is_l2_normalized',
      'model_key', 'model_revision', 'preprocessing_key', 'vector',
    ]);
  }
});

test('missing optional model outputs are omitted without creating invalid rows', () => {
  assert.deepEqual(createModelEmbeddings({ embedding: null, analysis: { crop_embeddings: [] } }), []);
});
