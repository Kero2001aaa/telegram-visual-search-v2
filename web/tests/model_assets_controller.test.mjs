import test from 'node:test';
import assert from 'node:assert/strict';
import { createModelAssetsController } from '../src/model_assets_controller.mjs';

test('model assets controller exposes cache verification, pinned download, and release operations', () => {
  const controller = createModelAssetsController({
    $: () => null, busy: () => {}, notify: () => {}, state: {},
    releaseFashionClip: async () => {}, releaseModaModel: async () => {},
    releaseImageSafetyModel: async () => {}, releaseAnalysisModels: async () => {},
  });
  for (const name of ['modelCache', 'checkModel', 'downloadFashionClipModel', 'releaseModels']) {
    assert.equal(typeof controller[name], 'function', name);
  }
});
