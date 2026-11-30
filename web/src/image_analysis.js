import {
  AutoProcessor,
  AutoTokenizer,
  Florence2ForConditionalGeneration,
  RawImage,
  SiglipModel,
  env,
} from '@huggingface/transformers';
import { embedFashionImage } from './inference_fashionclip.js';
import { normalizeTargetAudience } from './clothing_audience.mjs';
import { probeWebGPU } from './webgpu_runtime.mjs';
import { getSiglipDtype, rankSiglipFacetEntries, scoresFromSiglipLogits } from './siglip_scoring.mjs';
import { throwIfCancelled } from './analysis_cancel.mjs';
import { ANALYSIS_MODEL_MANIFEST } from './analysis_model_manifest.mjs';

const FLORENCE_ID = ANALYSIS_MODEL_MANIFEST.models.florence.modelId;
const FLORENCE_REVISION = ANALYSIS_MODEL_MANIFEST.models.florence.revision;
const SIGLIP_ID = ANALYSIS_MODEL_MANIFEST.models.siglip.modelId;
const SIGLIP_REVISION = ANALYSIS_MODEL_MANIFEST.models.siglip.revision;
const FACET_GROUPS = {
  garment_categories: [
    'a t-shirt', 'a long-sleeve shirt', 'a formal button-down shirt', 'a blouse', 'a polo shirt',
    'a crop top', 'a tunic', 'a sweater', 'a cardigan', 'a hoodie', 'a sweatshirt', 'a jacket',
    'a blazer', 'a coat', 'a trench coat', 'a vest', 'a long dress', 'a midi dress', 'a short dress',
    'a maxi dress', 'a skirt', 'a pleated skirt', 'wide-leg trousers', 'straight-leg trousers',
    'slim-fit trousers', 'skinny jeans', 'wide-leg jeans', 'leggings', 'shorts', 'a jumpsuit',
    'a two-piece set', 'a tracksuit', 'a uniform', 'a traditional draped garment', 'a sari',
    'a scarf or head wrap', 'a hijab-style head covering', 'a turban', 'a hat', 'a cap',
    'a handbag', 'a backpack', 'boots', 'sneakers', 'sandals', 'heels',
  ],
  colors: [
    'black', 'white', 'off-white', 'ivory', 'beige', 'cream', 'brown', 'chocolate brown', 'camel',
    'tan', 'gray', 'light gray', 'charcoal', 'navy blue', 'royal blue', 'light blue', 'teal',
    'green', 'olive green', 'khaki', 'sage green', 'red', 'burgundy', 'pink', 'blush pink',
    'purple', 'lavender', 'yellow', 'mustard', 'orange', 'multicolor',
  ],
  fit_and_cut: [
    'oversized fit', 'loose fit', 'relaxed fit', 'regular fit', 'slim fit', 'skinny fit',
    'close-fitting or bodycon fit', 'straight silhouette', 'A-line silhouette', 'flared silhouette',
    'wide-leg cut', 'straight-leg cut', 'tapered-leg cut', 'bootcut', 'wrap construction',
    'asymmetric cut', 'one-shoulder cut', 'off-shoulder cut', 'draped construction', 'layered outfit',
    'pleated construction', 'ruched construction', 'high-waisted cut', 'low-waisted cut',
  ],
  lengths_and_sleeves: [
    'sleeveless', 'cap sleeves', 'short sleeves', 'elbow-length sleeves', 'three-quarter sleeves',
    'long sleeves', 'dropped shoulders', 'cropped length', 'waist length', 'hip length',
    'mid-thigh length', 'knee length', 'midi length', 'ankle length', 'full length',
    'floor length', 'short hemline', 'asymmetric hemline',
  ],
  neckline_and_construction: [
    'crew neckline', 'V neckline', 'scoop neckline', 'square neckline', 'high neckline',
    'turtleneck', 'mock neck', 'collared neckline', 'lapel collar', 'boat neckline',
    'one-shoulder neckline', 'off-shoulder neckline', 'zip-front closure', 'button-front closure',
    'pullover construction', 'belted waist', 'drawstring waist', 'visible pockets',
    'visible zipper details', 'ruffled trim', 'gathered fabric', 'embroidered details',
  ],
  patterns_and_surface: [
    'solid color', 'horizontal stripes', 'vertical stripes', 'checks or plaid', 'floral print',
    'geometric print', 'animal print', 'polka dots', 'abstract print', 'logo or text print',
    'color blocking', 'all-over pattern', 'ribbed texture', 'quilted texture', 'visible pleats',
    'visible ruching', 'lace details', 'embroidered surface', 'sequined surface',
  ],
  fabric_appearance: [
    'denim-like fabric', 'knit fabric', 'ribbed knit fabric', 'jersey-like fabric',
    'woven cotton-like fabric', 'linen-like fabric', 'satin-like sheen', 'silky-looking fabric',
    'chiffon-like sheer fabric', 'mesh fabric', 'leather-like surface', 'suede-like surface',
    'wool-like knit', 'fleece-like fabric', 'sheer transparent fabric', 'structured tailoring fabric',
  ],
  accessories_and_footwear: [
    'headscarf or head wrap', 'cap or hat', 'neck scarf', 'sunglasses', 'eyeglasses', 'earrings',
    'necklace', 'bracelet or watch', 'belt', 'handbag', 'shoulder bag', 'crossbody bag',
    'backpack', 'boots', 'ankle boots', 'sneakers', 'running shoes', 'flat shoes', 'sandals',
    'high heels', 'no obvious accessory',
  ],
  style: [
    'casual everyday style', 'smart casual style', 'formal style', 'business style', 'streetwear style',
    'sportswear style', 'athleisure style', 'minimalist style', 'classic style', 'romantic style',
    'bohemian style', 'vintage-inspired style', 'preppy style', 'workwear style',
    'eveningwear style', 'traditional clothing style', 'layered styling', 'monochrome styling',
  ],
  target_audience: [
    "women's fashion apparel", "men's fashion apparel", "unisex fashion apparel for all genders",
    "boys' fashion apparel", "girls' fashion apparel",
    "clothing product with no visually determinable target audience",
  ],
};

const REGION_FACETS = {
  garment_categories: FACET_GROUPS.garment_categories.slice(0, 34),
  colors: FACET_GROUPS.colors,
  fit_and_cut: FACET_GROUPS.fit_and_cut,
  lengths_and_sleeves: FACET_GROUPS.lengths_and_sleeves,
  neckline_and_construction: FACET_GROUPS.neckline_and_construction,
  patterns_and_surface: FACET_GROUPS.patterns_and_surface,
  fabric_appearance: FACET_GROUPS.fabric_appearance,
};

const ORT_WASM_ASSET_PATH = '/static/ort/';

let activeAnalysisDevice = null;
let webgpuFallbackUsed = false;
let activeWebGPUInfo = null;
const activeModelProviders = { florence: null, siglip: null };
let florencePromise = null;
let florenceDevice = null;
let siglipPromise = null;
let siglipDevice = null;

function reportAnalysisProgress(onProgress, update) {
  if (typeof onProgress !== 'function') return;
  try { onProgress({ at: Date.now(), ...update }); } catch { /* Progress UI must not interrupt inference. */ }
}

function createModelProgressCallback(onProgress, modelLabel) {
  return (info = {}) => {
    reportAnalysisProgress(onProgress, {
      stage: 'model_download',
      model: modelLabel,
      status: info.status || 'loading',
      file: info.file || '',
      progress: Number.isFinite(Number(info.progress)) ? Number(info.progress) : null,
      loaded: Number.isFinite(Number(info.loaded)) ? Number(info.loaded) : null,
      total: Number.isFinite(Number(info.total)) ? Number(info.total) : null,
    });
  };
}

async function configureTransformers(onProgress, requireWebGPU = false) {
  env.allowRemoteModels = true;
  env.useBrowserCache = true;
  env.allowLocalModels = false;
  env.backends.onnx.wasm.wasmPaths = ORT_WASM_ASSET_PATH;
  env.backends.onnx.wasm.numThreads = 1;

  if (activeAnalysisDevice) {
    if (requireWebGPU && activeAnalysisDevice !== 'webgpu') {
      throw new Error('WebGPU is required, but this session previously fell back to WASM CPU. Reload the page before retrying.');
    }
    reportAnalysisProgress(onProgress, {
      stage: 'backend_ready',
      device: activeAnalysisDevice,
      message: activeAnalysisDevice === 'webgpu' ? 'Transformers.js يستخدم WebGPU' : 'Transformers.js يستخدم WASM CPU',
    });
    return activeAnalysisDevice;
  }

  reportAnalysisProgress(onProgress, {
    stage: 'backend_check', message: 'فحص محول WebGPU عالي الأداء',
  });
  const capability = await probeWebGPU();
  activeWebGPUInfo = capability.adapterInfo;
  if (requireWebGPU && !capability.available) {
    throw new Error('WebGPU is required but unavailable: ' + (capability.reason || 'no compatible adapter'));
  }
  activeAnalysisDevice = capability.available ? 'webgpu' : 'wasm';
  reportAnalysisProgress(onProgress, {
    stage: 'backend_ready',
    device: activeAnalysisDevice,
    adapterInfo: activeWebGPUInfo,
    message: activeAnalysisDevice === 'webgpu'
      ? 'تم العثور على محول WebGPU؛ سيتم تشغيل النماذج عليه'
      : 'WebGPU غير متاح؛ سيتم استخدام WASM CPU',
  });
  return activeAnalysisDevice;
}

function forceWasmFallback() {
  activeAnalysisDevice = 'wasm';
  webgpuFallbackUsed = true;
  // Discard rejected/partially initialized GPU promises before retrying on CPU.
  florencePromise = null;
  florenceDevice = null;
  siglipPromise = null;
  siglipDevice = null;
  activeModelProviders.florence = null;
  activeModelProviders.siglip = null;
}

async function withAnalysisBackendFallback(operation, onProgress, requireWebGPU = false) {
  const preferredDevice = await configureTransformers(onProgress, requireWebGPU);
  try {
    return await operation(preferredDevice);
  } catch (error) {
    if (error?.name === 'AnalysisCancelledError') throw error;
    if (preferredDevice !== 'webgpu' || requireWebGPU) {
      throw new Error('WebGPU inference failed or was required: ' + (error?.message || 'unknown error'));
    }
    reportAnalysisProgress(onProgress, {
      stage: 'backend_fallback', message: 'فشل WebGPU؛ جارٍ إعادة التهيئة باستخدام WASM CPU',
      error: error?.message || 'unknown error',
    });
    forceWasmFallback();
    try {
      return await operation('wasm');
    } catch (fallbackError) {
      throw new Error(
        'WebGPU analysis failed (' + (error?.message || 'unknown error')
        + '); WASM CPU fallback also failed (' + (fallbackError?.message || 'unknown error') + ').',
      );
    }
  }
}

export function getAnalysisRuntimeStatus() {
  return {
    device: activeAnalysisDevice || 'not_started',
    wasm_paths: ORT_WASM_ASSET_PATH,
    webgpu_fallback_used: webgpuFallbackUsed,
    webgpu_adapter_info: activeWebGPUInfo,
    model_providers: {
      florence: activeModelProviders.florence,
      siglip: activeModelProviders.siglip,
    },
  };
}

export async function getAnalysisResourceStatus() {
  const memory = globalThis.performance?.memory || null;
  let storage = null;
  try {
    const estimate = await globalThis.navigator?.storage?.estimate?.();
    if (estimate) {
      storage = {
        usage_bytes: Number.isFinite(estimate.usage) ? estimate.usage : null,
        quota_bytes: Number.isFinite(estimate.quota) ? estimate.quota : null,
        available_bytes: Number.isFinite(estimate.usage) && Number.isFinite(estimate.quota)
          ? Math.max(0, estimate.quota - estimate.usage) : null,
      };
    }
  } catch {
    storage = { unavailable: true };
  }
  return {
    javascript_heap_used_bytes: Number.isFinite(memory?.usedJSHeapSize) ? memory.usedJSHeapSize : null,
    javascript_heap_limit_bytes: Number.isFinite(memory?.jsHeapSizeLimit) ? memory.jsHeapSizeLimit : null,
    device_memory_gb: Number.isFinite(globalThis.navigator?.deviceMemory) ? globalThis.navigator.deviceMemory : null,
    hardware_concurrency: Number.isFinite(globalThis.navigator?.hardwareConcurrency) ? globalThis.navigator.hardwareConcurrency : null,
    storage,
    gpu_memory_bytes: null,
    gpu_memory_note: 'Browser APIs do not expose a portable GPU-memory usage counter.',
  };
}


async function loadFlorence(device, onProgress) {
  if (!florencePromise || florenceDevice !== device) {
    florenceDevice = device;
    const progress_callback = createModelProgressCallback(onProgress, 'Florence-2');
    reportAnalysisProgress(onProgress, {
      stage: 'model_load_start', model: 'Florence-2',
      message: 'تحميل أوزان Florence-2 والمعالج وTokenizer؛ قد تُقرأ الملفات من Cache المحلي',
    });
    florencePromise = Promise.all([
      Florence2ForConditionalGeneration.from_pretrained(FLORENCE_ID, {
        dtype: device === 'webgpu' ? ANALYSIS_MODEL_MANIFEST.models.florence.webgpuDtype
          : ANALYSIS_MODEL_MANIFEST.models.florence.wasmDtype,
        device, revision: FLORENCE_REVISION, progress_callback,
      }),
      AutoProcessor.from_pretrained(FLORENCE_ID, {
        revision: ANALYSIS_MODEL_MANIFEST.models.florence.processorRevision, progress_callback,
      }),
      AutoTokenizer.from_pretrained(FLORENCE_ID, {
        revision: ANALYSIS_MODEL_MANIFEST.models.florence.tokenizerRevision, progress_callback,
      }),
    ]).then(([model, processor, tokenizer]) => {
      activeModelProviders.florence = {
        provider: device,
        dtype: device === 'webgpu' ? 'mixed-fp16-q4' : 'q4',
      };
      reportAnalysisProgress(onProgress, {
        stage: 'model_ready', model: 'Florence-2',
        message: 'اكتمل تحميل Florence-2 والمعالج وTokenizer',
      });
      return { model, processor, tokenizer };
    });
  }
  try { return await florencePromise; }
  catch (error) {
    if (florenceDevice === device) {
      florencePromise = null;
      florenceDevice = null;
    }
    throw error;
  }
}

async function loadSiglip(device, onProgress) {
  if (!siglipPromise || siglipDevice !== device) {
    siglipDevice = device;
    const progress_callback = createModelProgressCallback(onProgress, 'SigLIP');
    const dtype = getSiglipDtype(device);
    reportAnalysisProgress(onProgress, {
      stage: 'model_load_start', model: 'SigLIP',
      message: `تحميل أوزان SigLIP (${dtype})؛ قد تُقرأ الملفات من Cache المحلي`,
    });
    siglipPromise = Promise.all([
      SiglipModel.from_pretrained(SIGLIP_ID, { device, dtype, revision: SIGLIP_REVISION, progress_callback }),
      AutoProcessor.from_pretrained(SIGLIP_ID, {
        revision: ANALYSIS_MODEL_MANIFEST.models.siglip.processorRevision, progress_callback,
      }),
      AutoTokenizer.from_pretrained(SIGLIP_ID, {
        revision: ANALYSIS_MODEL_MANIFEST.models.siglip.tokenizerRevision, progress_callback,
      }),
    ]).then(([model, processor, tokenizer]) => {
      activeModelProviders.siglip = { provider: device, dtype };
      reportAnalysisProgress(onProgress, {
        stage: 'model_ready', model: 'SigLIP', message: 'أصبح SigLIP جاهزًا للاستدلال',
      });
      return { model, processor, tokenizer };
    });
  }
  try { return await siglipPromise; }
  catch (error) {
    if (siglipDevice === device) {
      siglipPromise = null;
      siglipDevice = null;
    }
    throw error;
  }
}

const FLORENCE_TASK_LABELS = {
  '<MORE_DETAILED_CAPTION>': 'الوصف التفصيلي للصورة',
  '<DENSE_REGION_CAPTION>': 'تحديد مناطق الملابس ووصفها',
  '<OCR_WITH_REGION>': 'استخراج النصوص الظاهرة OCR',
  '<OD>': 'اكتشاف العناصر ومواقعها',
};

async function runFlorenceTasks(image, tasks, onProgress, requireWebGPU = false, shouldCancel = null) {
  return withAnalysisBackendFallback(async (device) => {
    throwIfCancelled(shouldCancel);
    const { model, processor, tokenizer } = await loadFlorence(device, onProgress);
    throwIfCancelled(shouldCancel);
    // The image tensors are invariant across Florence tasks; prepare them once and reuse.
    const visionInputs = await processor(image);
    throwIfCancelled(shouldCancel);
    const outputs = {};
    for (let index = 0; index < tasks.length; index += 1) {
      throwIfCancelled(shouldCancel);
      const task = tasks[index];
      reportAnalysisProgress(onProgress, {
        stage: 'florence_task_start', task, taskIndex: index, taskCount: tasks.length,
        message: `Florence-2: ${FLORENCE_TASK_LABELS[task] || task}`,
      });
      const prompts = processor.construct_prompts(task);
      const textInputs = tokenizer(prompts);
      const generated = await model.generate({
        ...textInputs,
        ...visionInputs,
        max_new_tokens: task === '<MORE_DETAILED_CAPTION>' ? 256 : 180,
        num_beams: 2,
      });
      throwIfCancelled(shouldCancel);
      const decoded = tokenizer.batch_decode(generated, { skip_special_tokens: false })[0];
      outputs[task] = processor.post_process_generation(decoded, task, image.size);
      reportAnalysisProgress(onProgress, {
        stage: 'florence_task_done', task, taskIndex: index, taskCount: tasks.length,
        message: `اكتملت: ${FLORENCE_TASK_LABELS[task] || task}`,
      });
    }
    return outputs;
  }, onProgress, requireWebGPU);
}

async function classifyFacets(image, onProgress, requireWebGPU = false, shouldCancel = null) {
  return withAnalysisBackendFallback(async (device) => {
    throwIfCancelled(shouldCancel);
    const { model, processor, tokenizer } = await loadSiglip(device, onProgress);
    throwIfCancelled(shouldCancel);
    const entries = Object.entries(FACET_GROUPS);
    const labels = [...new Set(entries.flatMap(([, candidates]) => candidates))];
    reportAnalysisProgress(onProgress, {
      stage: 'facet_batch_start',
      facetCount: entries.length,
      labelCount: labels.length,
      message: `SigLIP: ترميز الصورة مرة واحدة ومقارنة ${labels.length} وصفًا نصيًا`,
    });

    // Match the Transformers zero-shot-image-classification pipeline's
    // SigLIP preprocessing exactly, but call SiglipModel directly so the
    // visual encoder runs once for the reference image and text is batched.
    const texts = labels.map((label) => `This is a photo of ${label}`);
    const textInputs = tokenizer(texts, {
      padding: 'max_length',
      max_length: 64,
      truncation: true,
    });
    const imageInputs = await processor(image);
    throwIfCancelled(shouldCancel);
    const modelOutput = await model({ ...textInputs, ...imageInputs });
    throwIfCancelled(shouldCancel);
    const logits = modelOutput.logits_per_image;
    const scoreByLabel = scoresFromSiglipLogits(labels, logits);
    const result = rankSiglipFacetEntries(entries, scoreByLabel, 8);
    for (const [index, [facet]] of entries.entries()) {
      reportAnalysisProgress(onProgress, {
        stage: 'facet_done',
        facet,
        facetIndex: index,
        facetCount: entries.length,
        message: `اكتمل تصنيف ${facet}`,
      });
    }
    return result;
  }, onProgress, requireWebGPU);
}

function selectFacet(facets, name, minimum = 0) {
  return (facets?.[name] || []).filter((item) => item.score >= minimum).slice(0, 5);
}

function splitFacetLabels(items) {
  const labels = (items || []).map((item) => item.label);
  const sleeveTerms = /sleeve|sleeveless|dropped shoulder|cap sleeve/i;
  const footwearTerms = /boots?|sneakers?|shoes?|sandals?|heels?/i;
  return {
    labels,
    sleeveTypes: labels.filter((label) => sleeveTerms.test(label)),
    lengths: labels.filter((label) => !sleeveTerms.test(label)),
    footwear: labels.filter((label) => footwearTerms.test(label)),
    accessories: labels.filter((label) => !footwearTerms.test(label)),
  };
}


export function normalizedFashionAttributes(facets, regionAttributes = []) {
  const categories = selectFacet(facets, 'garment_categories', 0.08);
  const colors = selectFacet(facets, 'colors', 0.08);
  const fitCut = selectFacet(facets, 'fit_and_cut', 0.08);
  const lengthsSleeves = selectFacet(facets, 'lengths_and_sleeves', 0.08);
  const necklines = selectFacet(facets, 'neckline_and_construction', 0.08);
  const patterns = selectFacet(facets, 'patterns_and_surface', 0.08);
  const fabrics = selectFacet(facets, 'fabric_appearance', 0.08);
  const accessories = selectFacet(facets, 'accessories_and_footwear', 0.08);
  const styles = selectFacet(facets, 'style', 0.08);
  const targetAudience = normalizeTargetAudience(facets);
  const lengthParts = splitFacetLabels(lengthsSleeves);
  const accessoryParts = splitFacetLabels(accessories);
  return {
    garment_categories: categories.map((x) => x.label),
    colors: colors.map((x) => x.label),
    cuts: fitCut.map((x) => x.label),
    patterns: patterns.map((x) => x.label),
    style_tags: styles.map((x) => x.label),
    lengths: lengthParts.lengths,
    sleeve_types: lengthParts.sleeveTypes,
    lengths_and_sleeves: lengthParts.labels,
    neckline_and_construction: necklines.map((x) => x.label),
    fabric_appearance: fabrics.map((x) => x.label),
    accessories: accessoryParts.accessories,
    footwear: accessoryParts.footwear,
    accessories_and_footwear: accessoryParts.labels,
    target_audience: targetAudience.category,
    target_audience_analysis: targetAudience,
    region_attributes: regionAttributes,
    attribute_scores: { categories, colors, fit_and_cut: fitCut, lengths_and_sleeves: lengthsSleeves,
      neckline_and_construction: necklines, patterns, fabric_appearance: fabrics,
      accessories_and_footwear: accessories, style: styles,
      target_audience: selectFacet(facets, 'target_audience', 0) },
    attribute_provenance: {
      source: 'model_inference', model_ids: [SIGLIP_ID], calibrated_probabilities: false,
      confidence_semantics: 'zero_shot_ranking_signal_not_probability',
      direct_observations_separated_from_hypotheses: true,
      material_labels_are_visual_appearance_only: true,
      target_audience_means_clothing_market_not_person_gender: true,
      region_attributes_are_crop_level_hypotheses: true,
    },
  };
}

async function classifyRegionFacets(image, onProgress, requireWebGPU = false, shouldCancel = null) {
  return withAnalysisBackendFallback(async (device) => {
    throwIfCancelled(shouldCancel);
    const { model, processor, tokenizer } = await loadSiglip(device, onProgress);
    throwIfCancelled(shouldCancel);
    const entries = Object.entries(REGION_FACETS);
    const labels = [...new Set(entries.flatMap(([, candidates]) => candidates))];
    const texts = labels.map((label) => `This is a photo of ${label}`);
    const textInputs = tokenizer(texts, {
      padding: 'max_length',
      max_length: 64,
      truncation: true,
    });
    const imageInputs = await processor(image);
    throwIfCancelled(shouldCancel);
    const modelOutput = await model({ ...textInputs, ...imageInputs });
    throwIfCancelled(shouldCancel);
    const logits = modelOutput.logits_per_image;
    const scoreByLabel = scoresFromSiglipLogits(labels, logits);
    return rankSiglipFacetEntries(entries, scoreByLabel, 5);
  }, onProgress, requireWebGPU);
}

function normalizeRegionAttributes(facets) {
  const split = splitFacetLabels(selectFacet(facets, 'lengths_and_sleeves', 0.08));
  return {
    garment_categories: selectFacet(facets, 'garment_categories', 0.08).map((x) => x.label),
    colors: selectFacet(facets, 'colors', 0.08).map((x) => x.label),
    cuts: selectFacet(facets, 'fit_and_cut', 0.08).map((x) => x.label),
    patterns: selectFacet(facets, 'patterns_and_surface', 0.08).map((x) => x.label),
    lengths: split.lengths,
    sleeve_types: split.sleeveTypes,
    neckline_and_construction: selectFacet(facets, 'neckline_and_construction', 0.08).map((x) => x.label),
    fabric_appearance: selectFacet(facets, 'fabric_appearance', 0.08).map((x) => x.label),
    attribute_scores: facets,
  };
}

function buildDetailedDescription(caption, facets, garmentRegions, detections, ocr) {
  const groups = [
    ['نوع القطع', 'garment_categories'], ['الألوان', 'colors'], ['القَصّة والـFit', 'fit_and_cut'],
    ['الطول والأكمام', 'lengths_and_sleeves'], ['الرقبة والتفاصيل الإنشائية', 'neckline_and_construction'],
    ['النقشة والسطح', 'patterns_and_surface'], ['مظهر الخامة (ليس تحديدًا كيميائيًا)', 'fabric_appearance'],
    ['الإكسسوارات والأحذية', 'accessories_and_footwear'], ['الستايل', 'style'],
  ];
  const lines = [];
  if (caption) lines.push(`الوصف العام: ${caption}`);
  for (const [title, key] of groups) {
    const matches = (facets?.[key] || []).slice(0, 4).map((x) => `${x.label} (${Number(x.score).toFixed(3)})`);
    if (matches.length) lines.push(`${title}: ${matches.join('، ')}`);
  }
  garmentRegions.forEach((region, index) => {
    lines.push(`منطقة ملابس ${index + 1} — ${region.label} [${region.source}]`);
    for (const [title, key] of [
      ['الفئات', 'garment_categories'], ['الألوان', 'colors'], ['القَصّة والـFit', 'cuts'],
      ['الطول', 'lengths'], ['الأكمام', 'sleeve_types'], ['الرقبة والإنشاء', 'neckline_and_construction'],
      ['النقشة', 'patterns'], ['مظهر الخامة', 'fabric_appearance'],
    ]) {
      const values = region.attributes?.[key] || [];
      if (values.length) lines.push(`  ${title}: ${values.slice(0, 4).join('، ')}`);
    }
    if (Array.isArray(region.box_normalized)) {
      lines.push(`  حدود المنطقة (نسبية للصورة): ${region.box_normalized.map((value) => Number(value).toFixed(3)).join(', ')}`);
    }
    if (region.embedding_error) lines.push(`  ملاحظة الفهرسة: ${region.embedding_error}`);
  });
  if (detections.length) lines.push(`عناصر مكتشفة: ${detections.slice(0, 8).map((x) => x.label).join('، ')}`);
  if (ocr) lines.push(`OCR: ${typeof ocr === 'string' ? ocr : JSON.stringify(ocr)}`);
  lines.push('حدود التحليل: درجات SigLIP مؤشرات ترتيب داخل كل فئة وليست احتمالات معايرة. الخامة مظهر بصري لا يثبت تركيب الألياف. قصاصات المناطق تقديرات آلية وقد تشمل أجزاء من الخلفية، ويلزم اعتماد بشري للتسميات الملتبسة.');
  return lines.join('\n');
}

function parseBoxes(taskResult, taskKey) {
  const result = taskResult?.[taskKey];
  if (!result || !Array.isArray(result.bboxes)) return [];
  return result.bboxes.map((box, index) => ({
    index,
    box: box.map(Number),
    label: result.labels?.[index] ?? `region_${index + 1}`,
  })).filter((item) => item.box.length === 4 && item.box.every(Number.isFinite));
}

function boxArea(box) {
  const [x1, y1, x2, y2] = box.map(Number);
  return Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
}

function boxIoU(left, right) {
  const intersectionWidth = Math.max(0, Math.min(left[2], right[2]) - Math.max(left[0], right[0]));
  const intersectionHeight = Math.max(0, Math.min(left[3], right[3]) - Math.max(left[1], right[1]));
  const intersection = intersectionWidth * intersectionHeight;
  const union = boxArea(left) + boxArea(right) - intersection;
  return union > 0 ? intersection / union : 0;
}

function selectDistinctRegions(regions, dimensions, maxRegions = 3) {
  const imageArea = Math.max(1, dimensions.width * dimensions.height);
  const sorted = [...regions]
    .filter((item) => item.box.every(Number.isFinite) && boxArea(item.box) / imageArea >= 0.018)
    .sort((a, b) => boxArea(b.box) - boxArea(a.box));
  const selected = [];
  for (const item of sorted) {
    if (selected.every((existing) => boxIoU(existing.box, item.box) < 0.68)) selected.push(item);
    if (selected.length >= maxRegions) break;
  }
  return selected;
}

async function makeCropBlob(blob, box) {
  const bitmap = await createImageBitmap(blob, { imageOrientation: 'from-image' });
  try {
    const [x1, y1, x2, y2] = box;
    const sx = Math.max(0, Math.floor(x1));
    const sy = Math.max(0, Math.floor(y1));
    const sw = Math.min(bitmap.width - sx, Math.ceil(x2 - x1));
    const sh = Math.min(bitmap.height - sy, Math.ceil(y2 - y1));
    if (sw < 24 || sh < 24) return null;
    const canvas = document.createElement('canvas');
    canvas.width = sw; canvas.height = sh;
    const context = canvas.getContext('2d');
    if (!context) return null;
    context.drawImage(bitmap, sx, sy, sw, sh, 0, 0, sw, sh);
    return await new Promise((resolve) => canvas.toBlob(resolve, 'image/jpeg', 0.92));
  } finally { bitmap.close?.(); }
}

function getDimensions(blob) {
  return createImageBitmap(blob).then((image) => {
    const result = { width: image.width, height: image.height };
    image.close?.();
    return result;
  });
}

function humanReadableCaption(result) {
  const item = result?.['<MORE_DETAILED_CAPTION>'] ?? result?.['<DETAILED_CAPTION>'];
  if (typeof item === 'string') return item;
  if (item && typeof item === 'object') return JSON.stringify(item);
  return '';
}

export async function analyzeFashionImage(blob, options = {}) {
  const onProgress = options.onProgress;
  const shouldCancel = options.shouldCancel;
  throwIfCancelled(shouldCancel);
  const now = () => (globalThis.performance?.now ? globalThis.performance.now() : Date.now());
  const analysisStartedAt = now();
  let phaseStartedAt = analysisStartedAt;
  reportAnalysisProgress(onProgress, {
    stage: 'image_prepare', percent: 2, message: 'قراءة الصورة وتجهيزها للاختبار',
  });
  const dimensions = await getDimensions(blob);
  const image = await RawImage.fromBlob(blob);
  const imagePreparationMs = Math.round(now() - phaseStartedAt);
  reportAnalysisProgress(onProgress, {
    stage: 'image_ready', percent: 4, message: 'الصورة جاهزة؛ بدء تحميل محرك التحليل',
  });
  const tasks = options.deep === false
    ? ['<DETAILED_CAPTION>']
    : ['<MORE_DETAILED_CAPTION>', '<DENSE_REGION_CAPTION>', '<OCR_WITH_REGION>', '<OD>'];
  const requireWebGPU = options.requireWebGPU === true;
  phaseStartedAt = now();
  const outputs = await runFlorenceTasks(image, tasks, onProgress, requireWebGPU, shouldCancel);
  throwIfCancelled(shouldCancel);
  const florenceInferenceMs = Math.round(now() - phaseStartedAt);
  let facets = {};
  phaseStartedAt = now();
  if (options.facets !== false) facets = await classifyFacets(image, onProgress, requireWebGPU, shouldCancel);
  throwIfCancelled(shouldCancel);
  const siglipInferenceMs = options.facets === false ? 0 : Math.round(now() - phaseStartedAt);
  phaseStartedAt = now();
  const caption = humanReadableCaption(outputs);
  const denseRegions = parseBoxes(outputs['<DENSE_REGION_CAPTION>'], '<DENSE_REGION_CAPTION>');
  const detections = parseBoxes(outputs['<OD>'], '<OD>');
  const candidates = [
    ...denseRegions.map((region) => ({ ...region, source: 'dense_region_caption' })),
    ...detections.map((region) => ({ ...region, source: 'object_detection' })),
  ];
  const selectedRegions = selectDistinctRegions(candidates, dimensions, options.maxCropRegions ?? 3);
  const crops = [];
  const garmentRegions = [];
  if (options.makeCropEmbeddings !== false) {
    for (let regionIndex = 0; regionIndex < selectedRegions.length; regionIndex += 1) {
      const region = selectedRegions[regionIndex];
      reportAnalysisProgress(onProgress, {
        stage: 'crop_analysis_start',
        cropIndex: regionIndex,
        cropCount: selectedRegions.length,
        message: `تحليل قصاصة الملابس ${regionIndex + 1} من ${selectedRegions.length}`,
      });
      throwIfCancelled(shouldCancel);
      const cropBlob = await makeCropBlob(blob, region.box);
      if (!cropBlob) continue;
      const cropRecord = {
        region_index: garmentRegions.length,
        label: region.label,
        source: region.source,
        box: region.box,
        box_normalized: region.box.map((value, index) => value / (index % 2 === 0 ? dimensions.width : dimensions.height)),
      };
      let regionFacets = {};
      if (options.regionFacets !== false && options.facets !== false) {
        try {
          const cropImage = await RawImage.fromBlob(cropBlob);
          regionFacets = await classifyRegionFacets(cropImage, onProgress, requireWebGPU, shouldCancel);
        } catch (error) {
          if (error?.name === 'AnalysisCancelledError') throw error;
          cropRecord.analysis_error = error?.message || 'Region facet analysis failed';
        }
      }
      cropRecord.attributes = normalizeRegionAttributes(regionFacets);
      cropRecord.attribute_provenance = {
        source: 'siglip_zero_shot_crop_inference',
        human_approved: false,
        confidence_semantics: 'within_facet_ranking_signal_not_probability',
      };
      try {
        const embedding = await embedFashionImage(cropBlob, {
          cropBox: null,
          cropIndex: crops.length,
          cropLabel: region.label,
        });
        throwIfCancelled(shouldCancel);
        embedding.embedding_kind = 'region_crop';
        embedding.crop_index = crops.length;
        embedding.crop_label = region.label;
        crops.push(embedding);
        cropRecord.embedding_index = embedding.crop_index;
      } catch (error) {
        if (error?.name === 'AnalysisCancelledError') throw error;
        cropRecord.embedding_error = error?.message || 'Crop embedding failed';
      }
      garmentRegions.push(cropRecord);
      reportAnalysisProgress(onProgress, {
        stage: 'crop_analysis_done',
        cropIndex: regionIndex,
        cropCount: selectedRegions.length,
        message: `اكتمل تحليل قصاصة الملابس ${regionIndex + 1} من ${selectedRegions.length}`,
      });
    }
  }
  throwIfCancelled(shouldCancel);
  const attributes = normalizedFashionAttributes(facets, garmentRegions.map((region) => ({
    label: region.label,
    source: region.source,
    box_normalized: region.box_normalized,
    ...region.attributes,
  })));
  const ocr = outputs['<OCR_WITH_REGION>']?.['<OCR_WITH_REGION>'] ?? outputs['<OCR>'] ?? null;
  const detailedDescription = buildDetailedDescription(caption, facets, garmentRegions, detections, ocr);
  const regionAndEmbeddingMs = Math.round(now() - phaseStartedAt);
  const totalInferenceMs = Math.round(now() - analysisStartedAt);
  reportAnalysisProgress(onProgress, {
    stage: 'analysis_complete', percent: 100,
    message: 'اكتمل Florence-2 وSigLIP وتجميع النتائج',
  });
  return {
    dimensions,
    caption,
    detailed_description: detailedDescription,
    florence: outputs,
    dense_regions: denseRegions,
    detections,
    garment_regions: garmentRegions,
    ocr,
    facets,
    attributes,
    crop_embeddings: crops,
    performance: {
      total_ms: totalInferenceMs,
      image_preparation_ms: imagePreparationMs,
      florence_ms: florenceInferenceMs,
      siglip_ms: siglipInferenceMs,
      region_analysis_and_crop_embeddings_ms: regionAndEmbeddingMs,
    },
    provenance: {
      annotator_type: 'model',
      model_ids: [FLORENCE_ID, ...(options.facets === false ? [] : [SIGLIP_ID])],
      model_versions: [FLORENCE_ID + '@' + FLORENCE_REVISION, SIGLIP_ID + '@' + SIGLIP_REVISION],
      model_manifest_version: ANALYSIS_MODEL_MANIFEST.manifestVersion,
      human_approved: false,
      confidence_note: 'Model scores are ranking signals; ambiguous values require human review.',
      non_inferences: ['identity', 'person_gender_identity', 'religion', 'age', 'body_measurements', 'actual_fiber_composition'],
      crop_analysis: 'Up to three non-overlapping detected regions are separately embedded and classified.',
    },
  };
}

export async function releaseAnalysisModels() {
  florencePromise = null;
  florenceDevice = null;
  siglipPromise = null;
  siglipDevice = null;
  // Keep the selected execution provider; this avoids retrying a WebGPU path
  // that already failed during the current page session.
  // Transformers.js exposes no universal public destroy API for all pipeline instances.
}

export const analysisModelIds = { FLORENCE_ID, SIGLIP_ID };
