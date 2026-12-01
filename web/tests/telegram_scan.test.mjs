import test from 'node:test';
import assert from 'node:assert/strict';
import { createTelegramScanController } from '../src/telegram_scan.mjs';

test('Telegram scan controller exposes resumable ingestion and job lifecycle actions', () => {
  const noop = () => {};
  const controller = createTelegramScanController({
    state: {}, $: () => null, api: async () => ({}), notify: noop,
    localStore: {}, sha256: async () => 'digest', makeThumbnail: async () => new Blob(),
    embedFashionImage: async () => ({}), embedModaImage: async () => ({}),
    analyzeImageSafety: async () => ({}), analyzeFashionImage: async () => ({}),
    checkModaModel: async () => false, checkImageSafetyModel: async () => false,
    isMobileAnalysisDevice: () => false, renderChats: noop, monitorQueuedJob: noop,
    renderReferences: noop, analyzeReferences: noop,
  });
  for (const name of [
    'messageImageMime', 'makeMessageLink', 'downloadMessageBlob',
    'updateScanProgress', 'checkpoint', 'processTelegramImage', 'scanOneChat',
    'scanJob', 'startFullDeepReindex', 'startNewScan', 'resumeSavedJob',
  ]) assert.equal(typeof controller[name], 'function', name);
});
