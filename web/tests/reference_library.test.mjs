import test from 'node:test';
import assert from 'node:assert/strict';
import { createReferenceLibraryController } from '../src/reference_library.mjs';

test('reference-library controller exposes editing, enrichment, and diagnostics workflows', () => {
  const noop = () => {};
  const controller = createReferenceLibraryController({
    state: { references: [], selectedChats: new Set() }, $: () => null,
    api: async () => ({}), notify: noop, busy: noop, askUser: async () => null,
    localStore: {}, isMobileAnalysisDevice: () => false, referenceHasModel: () => false,
    updateSearchButton: noop, checkModel: async () => false, checkModaModel: async () => false,
    checkImageSafetyModel: async () => false, loadImageSafetyModel: async () => ({}),
    embedFashionImage: async () => ({}), getFashionClipRuntimeStatus: async () => ({}),
    embedModaImage: async () => ({}), getModaRuntimeStatus: async () => ({}),
    analyzeImageSafety: async () => ({}), getImageSafetyRuntimeStatus: async () => ({}),
    analyzeFashionImage: async () => ({}), getAnalysisRuntimeStatus: async () => ({}),
    getAnalysisResourceStatus: async () => ({}), sha256: async () => 'digest',
  });
  for (const name of [
    'restoreReferences', 'openReferenceEditor', 'saveReferenceEditor', 'renderReferences',
    'addReferenceFiles', 'stopReferenceAnalysis', 'analyzeReferences',
    'formatProgressBytes', 'formatElapsed', 'pushAnalysisTestActivity',
    'updateAnalysisTestProgress', 'createAnalysisStartupSmokeImage', 'testAnalysisModels',
  ]) assert.equal(typeof controller[name], 'function', name);
});
