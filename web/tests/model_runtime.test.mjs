import test from 'node:test';
import assert from 'node:assert/strict';
import * as runtime from '../src/model_runtime.mjs';

test('model runtime facade exports lazy model and device runtime entry points', () => {
  for (const name of [
    'getTelegramRuntime', 'getQrCodeRuntime',
    'embedFashionImage', 'getFashionClipRuntimeStatus', 'releaseFashionClip',
    'checkModaModel', 'embedModaImage', 'getModaRuntimeStatus', 'hasModaBundle',
    'importModaBundle', 'importModaBundleFromUrls', 'releaseModaModel',
    'analyzeImageSafety', 'getImageSafetyRuntimeStatus', 'checkImageSafetyModel',
    'hasImageSafetyBundle', 'loadImageSafetyModel', 'releaseImageSafetyModel',
    'analyzeFashionImage', 'getAnalysisRuntimeStatus', 'getAnalysisResourceStatus',
    'releaseAnalysisModels',
  ]) assert.equal(typeof runtime[name], 'function', name);
});
