import test from 'node:test';
import assert from 'node:assert/strict';
import { createLaptopHostController } from '../src/laptop_host.mjs';

test('laptop host controller exposes registration, queue, heartbeat, and job monitoring', () => {
  const noop = () => {};
  const controller = createLaptopHostController({
    state: {}, $: () => null, api: async () => ({}), notify: noop, localStore: {},
    isMobileAnalysisDevice: () => false, renderReferences: noop, analyzeReferences: noop,
    checkModel: async () => false, downloadFashionClipModel: async () => {},
    hasImageSafetyBundle: async () => true, loadImageSafetyModel: async () => ({}),
    checkModaModel: async () => false, checkImageSafetyModel: async () => false,
    scanJob: async () => {}, updateScanProgress: noop,
  });
  for (const name of [
    'createLaptopHostToken', 'hostApi', 'refreshHostStatus',
    'processPendingReferenceAnalyses', 'pollLaptopQueue', 'startLaptopHost',
    'monitorQueuedJob',
  ]) assert.equal(typeof controller[name], 'function', name);
});
