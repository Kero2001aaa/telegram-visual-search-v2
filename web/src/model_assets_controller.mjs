import {
  FASHIONCLIP_MANIFEST_PATH,
  FASHIONCLIP_MODEL_CACHE,
  FASHIONCLIP_MODEL_PATH,
  createLegacyFashionClipManifest,
  createPinnedFashionClipManifest,
  resolveFashionClipArtifact,
  pinnedFashionClipUrl,
  readCachedFashionClipManifest,
  validateFashionClipManifest,
  writeCachedFashionClipManifest,
} from './fashionclip_versioning.mjs';

/** Cache validation, pinned FashionCLIP downloads, and model-session release. */
export function createModelAssetsController(dependencies) {
  const { $, busy, notify, state, releaseFashionClip, releaseModaModel,
    releaseImageSafetyModel, releaseAnalysisModels } = dependencies;

const MODEL_PATH = FASHIONCLIP_MODEL_PATH;
const MODEL_CACHE = FASHIONCLIP_MODEL_CACHE;

async function modelCache() {
  if (!('caches' in window)) throw new Error('Cache Storage غير مدعوم في هذا المتصفح');
  return caches.open(MODEL_CACHE);
}

async function checkModel() {
  const status = $('fashionclip-status');
  status.textContent = 'جارٍ فحص التخزين المحلي…';
  try {
    const cache = await modelCache();
    const saved = await cache.match(MODEL_PATH);
    if (!saved) {
      // Remove an orphan manifest left by an interrupted first-time download.
      await cache.delete(FASHIONCLIP_MANIFEST_PATH);
      status.textContent = 'النموذج غير محفوظ. عند التنزيل سيُثبّت التطبيق إصدارًا غير متغير ويتحقق من SHA-256.';
      return false;
    }

    let manifest = await readCachedFashionClipManifest();
    if (!manifest) {
      // Existing installations may already contain weights downloaded from /resolve/main.
      // Keep them under their original legacy identity; never relabel old embeddings.
      manifest = createLegacyFashionClipManifest();
      await writeCachedFashionClipManifest(manifest);
    }
    validateFashionClipManifest(manifest);
    const storedSize = Number(saved.headers.get('content-length') || 0);
    if (manifest.size_bytes && storedSize && storedSize !== manifest.size_bytes) {
      throw new Error('حجم FashionCLIP المحفوظ لا يطابق ملف تعريف النموذج. أعد تنزيله بعد حفظ نسخة احتياطية.');
    }
    const size = storedSize || manifest.size_bytes || 0;
    const revisionLabel = manifest.revision_kind === 'legacy_unpinned'
      ? 'نسخة قديمة غير مثبتة (main؛ متوافقة مع الفهرس الحالي)'
      : 'إصدار مثبت ' + manifest.model_revision.slice(0, 12);
    status.textContent = `موجود محليًا · ${revisionLabel}${size ? ` · ${(size / 1024 / 1024).toFixed(0)}MB` : ''}`;
    return true;
  } catch (error) {
    status.textContent = `تعذر التحقق من النموذج: ${error.message}`;
    return false;
  }
}

async function downloadFashionClipModel() {
  const button = $('download-model');
  const status = $('fashionclip-status');
  busy(button, true, 'جارٍ تنزيل FashionCLIP والتحقق من بصمته…');
  try {
    const cache = await modelCache();
    const alreadySaved = await cache.match(MODEL_PATH);
    if (alreadySaved) {
      let manifest = await readCachedFashionClipManifest();
      if (!manifest) {
        manifest = createLegacyFashionClipManifest();
        await writeCachedFashionClipManifest(manifest);
      }
      validateFashionClipManifest(manifest);
      notify('النموذج محفوظ بالفعل. لم يتم استبدال الأوزان أو تغيير هوية المتجهات الحالية.', 'success');
      await checkModel();
      return;
    }

    const estimate = await navigator.storage?.estimate?.();
    if (estimate?.quota && estimate?.usage !== undefined) {
      const free = estimate.quota - estimate.usage;
      if (free < 390 * 1024 * 1024) {
        throw new Error(`المساحة المتاحة في المتصفح أقل من 390MB (${(free / 1024 / 1024).toFixed(0)}MB). حرّر مساحة ثم أعد المحاولة.`);
      }
    }

    status.textContent = 'جارٍ حل إصدار Hugging Face الثابت قبل تنزيل الأوزان…';
    const artifact = await resolveFashionClipArtifact();
    const manifest = createPinnedFashionClipManifest(artifact);
    const sourceUrl = pinnedFashionClipUrl(artifact.model_revision);
    status.textContent = 'جارٍ تنزيل الإصدار ' + artifact.model_revision.slice(0, 12) + ' من Hugging Face…';
    const response = await fetch(sourceUrl, {
      method: 'GET', mode: 'cors', credentials: 'omit', cache: 'no-store',
    });
    if (!response.ok) throw new Error(`تعذر تنزيل ملف النموذج: HTTP ${response.status}`);

    // SHA-256 is checked before the model enters CacheStorage or becomes usable.
    const modelBytes = await response.arrayBuffer();
    if (modelBytes.byteLength !== artifact.size_bytes) {
      throw new Error('حجم ملف FashionCLIP لا يطابق بيانات Hugging Face؛ تم رفض التنزيل.');
    }
    // Write the manifest first. If the browser closes mid-cache-write, a later startup
    // can recognize and discard the orphan manifest rather than mislabel the weights.
    await writeCachedFashionClipManifest(manifest);
    try {
      await cache.put(MODEL_PATH, new Response(modelBytes, {
        headers: {
          'Content-Type': 'application/octet-stream',
          'Content-Length': String(modelBytes.byteLength),
          'Cache-Control': 'no-store',
        },
      }));
      const verifiedManifest = await readCachedFashionClipManifest();
      if (!verifiedManifest || verifiedManifest.model_revision !== artifact.model_revision) {
        throw new Error('تعذر التحقق من الإصدار المحفوظ في Cache Storage.');
      }
    } catch (cacheError) {
      await cache.delete(MODEL_PATH);
      await cache.delete(FASHIONCLIP_MANIFEST_PATH);
      throw cacheError;
    }
    status.textContent = `تم الحفظ والتحقق · الإصدار ${artifact.model_revision.slice(0, 12)} · ${(modelBytes.byteLength / 1024 / 1024).toFixed(0)}MB`;
    notify('تم تنزيل FashionCLIP بإصدار ثابت والتحقق من بصمة SHA-256.', 'success');
  } catch (error) {
    status.textContent = `فشل التنزيل: ${error.message}`;
    notify(error.message || 'تعذر تنزيل FashionCLIP', 'error');
  } finally { busy(button, false); }
}

async function releaseModels() {
  await Promise.allSettled([
    releaseFashionClip(), releaseModaModel(), releaseImageSafetyModel(), releaseAnalysisModels(),
  ]);
  state.modaReady = false;
  state.safetyReady = false;
  notify('تم إسقاط مراجع جلسات النماذج. قد يحتفظ المتصفح ببعض الذاكرة حتى يجمعها أو تعيد تحميل الصفحة؛ ملفات النماذج المحفوظة لم تُحذف.', 'success');
}

const SEARCH_MODE_DESCRIPTIONS = {
  exact_visual_match: 'أقرب صورة بصريًا للصورة المرجعية: الشكل العام، التكوين، والخامات. لا يعني تطابق المنتج نفسه.',
  same_outfit: 'يقارن الطقم ككل: مزيج القطع، الفئات، الألوان، القصّات، النقشات والستايل. لا يشترط أن تكون كل قطعة منفردة مطابقة.',
  same_category: 'يركز على نوع القطعة الأساسية مثل فستان أو قميص أو بنطال. اللون والستايل عوامل ثانوية.',
  similar_style: 'يركز على الطابع البصري والستايل والقصّة والنقشة، حتى لو اختلف نوع القطعة أو لونها.',
  same_color_palette: 'يركز على مجموعة الألوان ودرجاتها في الصورة. تشابه اللون أهم من تطابق نوع القطعة.',
  same_cut_different_color: 'يركز على القصّة والبناء والطول والأكمام والياقة، ويتجاهل اختلاف اللون عمدًا.',
  garment_specific: 'يركز على قطعة الملابس ومناطقها المكتشفة في الصورة المرجعية، مثل الفستان أو البنطال، مع تفاصيل القصّة والخصائص.',
};

  return { modelCache, checkModel, downloadFashionClipModel, releaseModels };
}
