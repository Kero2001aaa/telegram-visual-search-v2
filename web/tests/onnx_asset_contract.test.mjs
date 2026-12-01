import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';

const runtime = await readFile(new URL('../src/inference_fashionclip.js', import.meta.url), 'utf8');
const sharedRuntime = await readFile(new URL('../src/webgpu_runtime.mjs', import.meta.url), 'utf8');
const moda = await readFile(new URL('../src/inference_moda.js', import.meta.url), 'utf8');
const safety = await readFile(new URL('../src/inference_image_safety.js', import.meta.url), 'utf8');
const webpack = await readFile(new URL('../webpack.config.js', import.meta.url), 'utf8');
const analysis = await readFile(new URL('../src/image_analysis.js', import.meta.url), 'utf8');
const siglipScoring = await readFile(new URL('../src/siglip_scoring.mjs', import.meta.url), 'utf8');
const [appEntry, referenceLibrary, searchResults, telegramScan, modelAssetsController, laptopHostController] = await Promise.all([
  readFile(new URL('../src/app.js', import.meta.url), 'utf8'),
  readFile(new URL('../src/reference_library.mjs', import.meta.url), 'utf8'),
  readFile(new URL('../src/search_results.mjs', import.meta.url), 'utf8'),
  readFile(new URL('../src/telegram_scan.mjs', import.meta.url), 'utf8'),
  readFile(new URL('../src/model_assets_controller.mjs', import.meta.url), 'utf8'),
  readFile(new URL('../src/laptop_host.mjs', import.meta.url), 'utf8'),
]);
const app = [appEntry, referenceLibrary, searchResults, telegramScan, modelAssetsController, laptopHostController].join('\\n');
const modelRuntime = await readFile(new URL('../src/model_runtime.mjs', import.meta.url), 'utf8');
const html = await readFile(new URL('../../app/static/index.html', import.meta.url), 'utf8');


test('FashionCLIP points ONNX Runtime to the deployed local asset directory', () => {
  assert.ok(runtime.includes("createOnnxSession('FashionCLIP'"));
  assert.ok(sharedRuntime.includes("ort.env.wasm.wasmPaths = '/static/ort/'"));
});

test('Webpack copies matching ONNX Runtime binaries and ESM loaders into the served directory', () => {
  assert.match(webpack, /context:\s*path\.resolve\(__dirname,\s*['"]node_modules\/onnxruntime-web\/dist['"]\)/);
  assert.match(webpack, /from:\s*['"]ort-wasm-\*\.wasm['"]/);
  assert.match(webpack, /from:\s*['"]ort-wasm-\*\.mjs['"]/);
  assert.match(webpack, /to:\s*path\.resolve\(__dirname,\s*['"]\.\.\/app\/static\/ort['"]\)/);
});



test('Transformers.js deep analysis uses locally served ONNX Runtime JSEP assets', () => {
  assert.ok(analysis.includes('env.backends.onnx.wasm.wasmPaths = ORT_WASM_ASSET_PATH;'));
  assert.ok(analysis.includes("const ORT_WASM_ASSET_PATH = '/static/ort/'"));
  assert.ok(analysis.includes('probeWebGPU'));
  assert.ok(sharedRuntime.includes("requestAdapter({ powerPreference: 'high-performance' })"));
  assert.ok(analysis.includes('withAnalysisBackendFallback'));
  assert.ok(analysis.includes('forceWasmFallback'));
  assert.ok(analysis.includes('loadFlorence(device, onProgress)'));
  assert.ok(analysis.includes('loadSiglip(device, onProgress)'));
  assert.ok(!analysis.includes('cdn.jsdelivr.net'));
});

test('laptop diagnostics can run a local Florence and SigLIP smoke test without stored references', () => {
  assert.ok(html.includes('id="test-analysis-models"'));
  assert.ok(html.includes('id="analysis-runtime-status"'));
  assert.ok(app.includes('async function testAnalysisModels({ automatic = false } = {})'));
  assert.ok(app.includes('async function createAnalysisStartupSmokeImage()'));
  assert.ok(app.includes('makeCropEmbeddings: false'));
  assert.ok(app.includes('Object.keys(analysis.florence'));
  assert.ok(app.includes('Object.values(analysis.facets'));
});

test('reference UI distinguishes a searchable embedding from failed detailed analysis', () => {
  assert.ok(app.includes("item.analysis_status === 'failed' && item.embedding_ready"));
  assert.ok(app.includes('متجه البحث جاهز'));
  assert.ok(app.includes("item.analysis_status === 'failed'"));
});


test('analysis progress callbacks expose actual Transformer model-file loading progress', () => {
  assert.ok(analysis.includes('createModelProgressCallback'));
  assert.ok(analysis.includes('progress_callback,'));
  assert.ok(analysis.includes('stage: \'model_download\''));
  assert.ok(analysis.includes('stage: \'model_ready\''));
});

test('analysis progress reports each Florence task and each SigLIP facet', () => {
  assert.ok(analysis.includes('stage: \'florence_task_start\''));
  assert.ok(analysis.includes('stage: \'florence_task_done\''));
  assert.ok(analysis.includes('stage: \'facet_batch_start\''));
  assert.ok(analysis.includes('stage: \'facet_done\''));
  assert.ok(analysis.includes('taskIndex: index, taskCount: tasks.length'));
  assert.ok(analysis.includes('classifyFacets(image, onProgress, requireWebGPU, shouldCancel)'));
  assert.ok(app.includes('requireWebGPU: true'));
  assert.ok(app.includes('getFashionClipRuntimeStatus'));
});

test('model test UI shows phase progress, individual file progress, activity log and elapsed time', () => {
  for (const id of [
    'analysis-test-progress',
    'analysis-test-stage',
    'analysis-test-percent',
    'analysis-test-bar',
    'analysis-test-file-label',
    'analysis-test-file-bar',
    'analysis-test-detail',
    'analysis-test-activity',
    'analysis-test-elapsed',
  ]) {
    assert.ok(html.includes(`id="${id}"`), `Missing progress UI element: ${id}`);
  }
  assert.ok(html.includes('class="model-card analysis-model-card"'));
  assert.ok(app.includes('function updateAnalysisTestProgress'));
  assert.ok(app.includes('formatElapsed(context.startedAt)'));
  assert.ok(app.includes('pushAnalysisTestActivity'));
});

test('all local ONNX models use the shared explicit WebGPU-first runtime', () => {
  for (const [name, source] of [['FashionCLIP', runtime], ['MODA', moda], ['Image Safety', safety]]) {
    assert.ok(source.includes('createOnnxSession'), `${name} does not use the shared runtime`);
    assert.ok(source.includes('requireWebGPU'), `${name} cannot enforce strict WebGPU inference`);
    assert.ok(source.includes('getOnnxRuntimeStatus'), `${name} does not expose its execution provider`);
    assert.ok(!source.includes("from 'onnxruntime-web'"), `${name} still imports the generic ONNX runtime`);
  }
  assert.ok(sharedRuntime.includes("import('onnxruntime-web/webgpu')"));
  assert.ok(sharedRuntime.includes("import('onnxruntime-web/wasm')"));
  assert.ok(sharedRuntime.includes("executionProviders: [provider]"));
});

test('Florence uses the canonical registry mixed-precision profile for WebGPU and WASM', async () => {
  const registry = JSON.parse(await readFile(new URL('../../models/model_registry.json', import.meta.url), 'utf8'));
  const profile = registry.analysis_model_manifest.models.florence;
  assert.deepEqual(profile.webgpu_dtype, {
    embed_tokens: 'fp16',
    vision_encoder: 'fp16',
    encoder_model: 'q4',
    decoder_model_merged: 'q4',
  });
  assert.equal(profile.wasm_dtype, 'q4');
  assert.ok(analysis.includes('ANALYSIS_MODEL_MANIFEST.models.florence.webgpuDtype'));
  assert.ok(analysis.includes('ANALYSIS_MODEL_MANIFEST.models.florence.wasmDtype'));
});


test('SigLIP uses the full-precision ONNX graph on WebGPU after fp16 returned non-finite logits', () => {
  assert.ok(analysis.includes('const dtype = getSiglipDtype(device)'));
  assert.ok(siglipScoring.includes("device === 'webgpu' ? 'fp32' : 'q8'"));
});

test('Florence reuses one processed image tensor set across all requested tasks', () => {
  assert.ok(analysis.includes('const visionInputs = await processor(image)'));
  assert.ok(analysis.includes('const outputs = await runFlorenceTasks(image, tasks'));
  assert.ok(!analysis.includes('async function runFlorenceTask('));
});


test('SigLIP facet completion progress does not reference a UI-only label constant', () => {
  assert.ok(analysis.includes("stage: 'facet_done'"));
  assert.ok(analysis.includes("message: `اكتمل تصنيف ${facet}`"));
  assert.ok(!analysis.includes('ANALYSIS_FACET_LABELS'));
});

test('SigLIP batches the full facet vocabulary into one image classification pass', () => {
  assert.ok(analysis.includes('const labels = [...new Set(entries.flatMap(([, candidates]) => candidates))]'));
  assert.ok(analysis.includes('SiglipModel.from_pretrained(SIGLIP_ID'));
  assert.ok(analysis.includes('`This is a photo of ${label}`'));
  assert.ok(analysis.includes("padding: 'max_length'"));
  assert.ok(analysis.includes('max_length: 64'));
  assert.ok(analysis.includes('const modelOutput = await model({ ...textInputs, ...imageInputs })'));
  assert.ok(analysis.includes('const logits = modelOutput.logits_per_image'));
  assert.ok(analysis.includes('scoresFromSiglipLogits(labels, logits)'));
  assert.ok(analysis.includes('rankSiglipFacetEntries(entries, scoreByLabel, 8)'));
  assert.ok(siglipScoring.includes('1 / (1 + Math.exp(-value))'));
  assert.ok(siglipScoring.includes('independent_sigmoid_similarity_score'));
  assert.ok(!analysis.includes("pipeline('zero-shot-image-classification'"));
});


test('analysis records per-stage durations and exposes per-reference runtime in the UI', () => {
  for (const key of ['total_ms', 'image_preparation_ms', 'florence_ms', 'siglip_ms', 'region_analysis_and_crop_embeddings_ms']) {
    assert.ok(analysis.includes(key), `Missing analysis timing: ${key}`);
  }
  assert.ok(app.includes('item.annotation_json?.performance || item.analysis?.performance'));
  assert.ok(app.includes('زمن معالجة الصورة:'));
  assert.ok(app.includes('reference_model_pipeline_ms'));
  assert.ok(app.includes('analysis.performance'));
});


test('FashionCLIP inference only loads the manifest-verified local artifact', () => {
  assert.ok(runtime.includes('FASHIONCLIP_MODEL_PATH'));
  assert.ok(runtime.includes('readCachedFashionClipBundle()'));
  assert.ok(runtime.includes('bundle.modelBytes'));
  assert.ok(runtime.includes("createOnnxSession('FashionCLIP', bundle.modelBytes"));
  assert.ok(runtime.includes('activeModelManifest.model_revision'));
  assert.ok(runtime.includes('requireWebGPU: options.requireWebGPU === true'));
  assert.ok(!runtime.includes('resolve/main'));
  assert.ok(!runtime.includes('sourceErrors.push(candidateUrl'));
});


test('FashionCLIP session does not depend on a Service Worker URL fetch for cached model bytes', () => {
  assert.ok(runtime.includes('createOnnxSession(\'FashionCLIP\', bundle.modelBytes'));
  assert.ok(!runtime.includes("createOnnxSession('FashionCLIP', FASHIONCLIP_MODEL_PATH"));
  assert.ok(webpack.includes('public/models'));
});

test('scan UI defaults to deep indexing and offers an explicit full-history MODA rebuild', () => {
  assert.match(html, /id="scan-analysis-depth"[^]*?<option value="deep" selected>/);
  assert.match(html, /id="rebuild-deep-index"/);
  assert.ok(app.includes('async function startFullDeepReindex()'));
  assert.ok(app.includes("$('scan-limit').value = '0'"));
  assert.ok(app.includes("$('scan-analysis-depth').value = 'deep'"));
  assert.ok(app.includes('state.modaReady'));
});

test('result thumbnails cannot reuse a local preview from a different Telegram media digest', () => {
  assert.ok(app.includes('isFreshThumbnailCache(thumbnailData, item.sha256)'));
  assert.ok(app.includes('buildVersionedPreviewUrl(item.asset_id, item.sha256)'));
  assert.ok(app.includes('localStore.deleteThumbnail(item.asset_key)'));
});

test('search UI reads exact-model index coverage and reports incomplete indexing', () => {
  assert.ok(app.includes('/coverage'));
  assert.ok(app.includes('formatModelIndexCoverage'));
  assert.ok(app.includes('global_indexed_assets'));
  assert.ok(app.includes('deep_attribute_coverage_percent'));
});


test('all search modes expose distinct Arabic explanations in the query UI', () => {
  const required = [
    'exact_visual_match: \'أقرب صورة بصريًا',
    'same_outfit: \'يقارن الطقم ككل',
    'same_category: \'يركز على نوع القطعة الأساسية',
    'similar_style: \'يركز على الطابع البصري والستايل',
    'same_color_palette: \'يركز على مجموعة الألوان',
    'same_cut_different_color: \'يركز على القصّة والبناء',
    'garment_specific: \'يركز على قطعة الملابس',
  ];
  for (const text of required) assert.ok(app.includes(text), text);
  assert.ok(html.includes('id="search-mode-description"'));
  assert.ok(app.includes("$('search-mode').addEventListener('change', updateSearchModeDescription)"));
});

test('full deep reindex refreshes Telegram candidates and queues all references for new query vectors', () => {
  const start = app.indexOf('async function startFullDeepReindex()');
  const end = app.indexOf('async function startNewScan()', start);
  const body = app.slice(start, end);
  assert.ok(body.includes('await startNewScan()'));
  assert.ok(body.includes("method: 'PATCH', body: { status: 'pending', error: null }"));
  assert.ok(body.includes('for (const item of state.references.slice())'));
  assert.ok(body.includes('if (referencesQueued) await analyzeReferences()'));
});

test('MODA ONNX and manifest are auto-imported from the same-origin static bundle on startup', () => {
  assert.ok(modelRuntime.includes('export async function importModaBundleFromUrls'));
  assert.ok(app.includes('async function autoImportModaModelAtStartup'));
  assert.ok(app.includes('await importModaBundleFromUrls()'));
  assert.ok(app.includes('runAutomaticModelStartupChecks()'));
  assert.ok(moda.includes("const MODEL_PATH = '/api/models/moda/onnx'"));
  assert.ok(moda.includes("const MANIFEST_PATH = '/api/models/moda/manifest'"));
  assert.ok(moda.includes('const fileName = manifest.onnx_file;'));
  assert.ok(moda.includes('export async function importModaBundleFromUrls'));
  assert.ok(moda.includes("credentials: 'same-origin'"));
  assert.ok(moda.includes("cache: 'no-store'"));
  assert.ok(moda.includes('validateModaManifest(manifest, fileName, byteLength)'));
  assert.ok(moda.includes('actualHash.toLowerCase() !== manifest.onnx_sha256.toLowerCase()'));
});

test('Florence-2 and SigLIP receive an automatic startup WebGPU smoke test without user images', () => {
  assert.ok(app.includes('async function createAnalysisStartupSmokeImage()'));
  assert.ok(app.includes('async function testAnalysisModels({ automatic = false } = {})'));
  assert.ok(app.includes('testAnalysisModels({ automatic: true })'));
  assert.ok(app.includes('if (!automatic) {'));
  assert.ok(app.includes('requireWebGPU: true'));
  assert.ok(app.includes('await startLaptopHost()'));
  assert.ok(app.includes('state.modelStartupCheckRunning'));
  assert.ok(html.includes('عينة محلية اصطناعية'));
});


test('MODA inference module imports without an initialization-time ReferenceError', async () => {
  const module = await import('../src/inference_moda.js');
  for (const name of [
    'MODA_MODEL_ASSET_URL',
    'MODA_MANIFEST_ASSET_URL',
    'checkModaModel',
    'hasModaBundle',
    'importModaBundle',
    'importModaBundleFromUrls',
    'releaseModaModel',
  ]) {
    assert.ok(name in module, `Missing MODA export: ${name}`);
  }
});

test('automatic MODA import fails closed when either same-origin asset is unavailable', async () => {
  const module = await import('../src/inference_moda.js');
  const calls = [];
  await assert.rejects(
    module.importModaBundleFromUrls({
      fetchImpl: async (url, options) => {
        calls.push({ url, options });
        return new Response('missing', { status: url === '/api/models/moda/onnx' ? 404 : 200 });
      },
    }),
    /HTTP 404/,
  );
  assert.equal(calls.length, 2);
  assert.ok(calls.some(({ url }) => url === '/api/models/moda/onnx'));
  assert.ok(calls.some(({ url }) => url === '/api/models/moda/manifest'));
  for (const { options } of calls) {
    assert.equal(options.credentials, 'same-origin');
    assert.equal(options.cache, 'no-store');
  }
});

test('MODA refuses a cached bundle whose ONNX bytes do not match the manifest digest', async () => {
  const module = await import('../src/inference_moda.js');
  const originalLocation = Object.getOwnPropertyDescriptor(globalThis, 'location');
  const originalCaches = Object.getOwnPropertyDescriptor(globalThis, 'caches');
  const manifest = {
    schema_version: 1,
    model_key: 'moda_fashion_distilled_512d_v1',
    model_revision: '5db870476a54eb48b5c24b4e17243c953fd03056',
    preprocessing_key: 'moda_siglip224_squash_bicubic_v1',
    source_weights_sha256: '8d446aacfe9b396c2e0be1a94539058bcf9b32b0a178733922eb00951dc118d7',
    onnx_file: 'moda-fashion-512d.onnx',
    onnx_bytes: 3,
    onnx_sha256: '0'.repeat(64),
    input: {
      name: 'pixel_values',
      shape: [null, 3, 224, 224],
      layout: 'NCHW',
      dtype: 'float32',
      range: [-1, 1],
      rgb: true,
      resize: 'squash',
      interpolation: 'bicubic',
      rescale: 1 / 255,
      mean: [0.5, 0.5, 0.5],
      std: [0.5, 0.5, 0.5],
    },
    output: {
      name: 'image_embeds',
      shape: [null, 512],
      normalization: 'L2',
    },
    license: 'MIT',
  };
  const memoryCache = {
    match: async (request) => request.url.endsWith('/onnx')
      ? new Response(new Uint8Array([1, 2, 3]), { headers: { 'content-length': '3' } })
      : new Response(JSON.stringify(manifest), { headers: { 'content-type': 'application/json' } }),
  };
  try {
    Object.defineProperty(globalThis, 'location', {
      configurable: true,
      value: { origin: 'https://visual-search.test' },
    });
    Object.defineProperty(globalThis, 'caches', {
      configurable: true,
      value: { open: async () => memoryCache },
    });
    assert.equal(await module.checkModaModel(), false);
  } finally {
    if (originalLocation) Object.defineProperty(globalThis, 'location', originalLocation);
    else delete globalThis.location;
    if (originalCaches) Object.defineProperty(globalThis, 'caches', originalCaches);
    else delete globalThis.caches;
  }
});


test('Florence-2 and SigLIP model, processor and tokenizer revisions come from the canonical registry', async () => {
  const registry = JSON.parse(await readFile(new URL('../../models/model_registry.json', import.meta.url), 'utf8'));
  const manifest = registry.analysis_model_manifest;
  for (const key of ['florence', 'siglip']) {
    const model = manifest.models[key];
    assert.match(model.revision, /^[a-f0-9]{40}$/);
    assert.equal(model.processor_revision, model.revision);
    assert.equal(model.tokenizer_revision, model.revision);
    assert.ok(model.preprocessing_key);
  }
  assert.ok(analysis.includes('revision: FLORENCE_REVISION'));
  assert.ok(analysis.includes('revision: SIGLIP_REVISION'));
  assert.ok(analysis.includes('model_manifest_version: ANALYSIS_MODEL_MANIFEST.manifestVersion'));
});

test('automatic model smoke test reports the actual provider and accepts the explicit WASM fallback policy', async () => {
  const registry = JSON.parse(await readFile(new URL('../../models/model_registry.json', import.meta.url), 'utf8'));
  assert.equal(registry.model_runtime_policy.preferred_execution_provider, 'webgpu');
  assert.equal(registry.model_runtime_policy.fallback_execution_provider, 'wasm');
  assert.equal(registry.model_runtime_policy.allow_wasm_fallback_after_webgpu_failure, true);
  assert.ok(app.includes('const expectedProvider = automatic ? runtime.device : \'webgpu\''));
  assert.ok(app.includes('getAnalysisResourceStatus'));
});
