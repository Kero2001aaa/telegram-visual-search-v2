import test from 'node:test';
import assert from 'node:assert/strict';
import { createSearchResultsController } from '../src/search_results.mjs';

test('search/results controller exposes search, blind-review, result, and feedback actions', () => {
  const noop = () => {};
  const controller = createSearchResultsController({
    state: {}, $: () => null, api: async () => ({}), notify: noop,
    busy: noop, localStore: {}, referenceHasModel: () => false, showTab: noop,
    isMobileAnalysisDevice: () => false, messageImageMime: () => null,
    downloadMessageBlob: async () => null, checkModaModel: async () => false,
    checkImageSafetyModel: async () => false, analyzeFashionImage: async () => ({}),
    embedFashionImage: async () => ({}), embedModaImage: async () => ({}),
    analyzeImageSafety: async () => ({}), makeThumbnail: async () => new Blob(),
    sha256: async () => 'digest',
  });
  for (const name of [
    'formatModelIndexCoverage', 'runSearch', 'restoreBlindReviewSession',
    'toggleBlindReview', 'runCompareSearch', 'appendText', 'renderAnalysisDetails',
    'renderResults', 'sendFeedback', 'deepInspect',
  ]) assert.equal(typeof controller[name], 'function', name);
});
