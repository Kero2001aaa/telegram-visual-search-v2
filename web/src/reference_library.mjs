import { MODA_MODEL_KEY } from './moda_contract.mjs';
import { createModelEmbeddings } from './embedding_payload.mjs';
import { AnalysisCancelledError, throwIfCancelled } from './analysis_cancel.mjs';
import {
  getReferenceAnalysisTargets,
  isReferenceAnalysisActive,
  isStaleReferenceAnalysis,
} from './reference_analysis_state.mjs';

/** Reference-library editing, enrichment, human annotations, and model diagnostics. */
export function createReferenceLibraryController(dependencies) {
  const {
    state, $, api, notify, busy, askUser, localStore, isMobileAnalysisDevice,
    referenceHasModel, updateSearchButton, checkModel, checkModaModel,
    checkImageSafetyModel, loadImageSafetyModel,
    embedFashionImage, getFashionClipRuntimeStatus, embedModaImage, getModaRuntimeStatus,
    analyzeImageSafety, getImageSafetyRuntimeStatus, analyzeFashionImage,
    getAnalysisRuntimeStatus, getAnalysisResourceStatus, sha256,
  } = dependencies;

async function restoreReferences() {
  const initial = await api('/api/references');
  const known = new Set((initial.items || []).map((item) => item.id));
  const legacy = await localStore.getReferences();
  for (const item of legacy) {
    if (known.has(item.id) || !(item.blob instanceof Blob)) continue;
    const form = new FormData();
    form.append('file', item.blob, item.name || 'reference.jpg');
    form.append('reference_key', item.id);
    await api('/api/references', { method: 'POST', body: form });
    known.add(item.id);
  }
  if (legacy.length) await localStore.clearReferences();
  const refreshed = await api('/api/references');
  state.references = (refreshed.items || []).map((item) => ({
    ...item, analysis: null, embedding: null,
  }));
  renderReferences();
}


function openReferenceEditor(item) {
  if (!item?.asset_id) return notify('معرّف الصورة المرجعية غير متاح. حدّث القائمة ثم أعد المحاولة.', 'error');
  state.editingReferenceId = item.id;
  $('reference-edit-json').value = JSON.stringify(item.annotation_json || {
    caption: '',
    attributes: item.attributes_json || {},
    provenance: { annotator_type: 'human', human_approved: false },
  }, null, 2);
  $('reference-edit-dialog').showModal();
}

async function saveReferenceEditor(event) {
  event.preventDefault();
  const item = state.references.find((reference) => reference.id === state.editingReferenceId);
  if (!item?.asset_id) {
    $('reference-edit-dialog').close();
    return notify('الصورة المرجعية لم تعد متاحة.', 'error');
  }
  let annotation;
  try {
    annotation = JSON.parse($('reference-edit-json').value);
    if (!annotation || typeof annotation !== 'object' || Array.isArray(annotation)) {
      throw new Error('يجب أن يكون التحليل JSON object.');
    }
  } catch (error) {
    return notify('صيغة JSON غير صحيحة: ' + error.message, 'error');
  }
  const attributes = {
    ...(item.attributes_json || {}),
    ...(annotation.attributes && typeof annotation.attributes === 'object' ? annotation.attributes : {}),
  };
  annotation.provenance = {
    ...(annotation.provenance || {}),
    annotator_type: 'human',
    human_approved: true,
    edited_at: new Date().toISOString(),
  };
  try {
    await api(`/api/assets/${item.asset_id}/annotation`, {
      method: 'PUT',
      body: { annotation, attributes },
    });
    item.annotation_json = annotation;
    item.attributes_json = attributes;
    item.target_audience_analysis = attributes.target_audience_analysis || item.target_audience_analysis;
    $('reference-edit-dialog').close();
    state.editingReferenceId = null;
    renderReferences();
    notify('تم حفظ تعديل التحليل يدويًا دون تشغيل نموذج على الهاتف.', 'success');
  } catch (error) {
    notify('تعذر حفظ التعديل: ' + error.message, 'error');
  }
}

function renderReferences() {
  const target = $('reference-list');
  target.replaceChildren();
  if (!state.references.length) {
    const empty = document.createElement('p');
    empty.className = 'empty-state';
    empty.textContent = 'لم تتم إضافة صور حتى الآن.';
    target.append(empty);
  }
  for (const item of state.references) {
    const card = document.createElement('article');
    card.className = 'reference-item';
    const image = document.createElement('img');
    image.src = `/api/references/${encodeURIComponent(item.id)}/image`;
    image.alt = item.name || 'Reference image';
    image.loading = 'lazy';
    const copy = document.createElement('div');
    copy.className = 'reference-copy';
    const name = document.createElement('b');
    name.textContent = item.name || item.id;
    const detail = document.createElement('small');
    const staleAnalysis = isStaleReferenceAnalysis(item);
    if (item.analysis_status === 'failed' && item.embedding_ready) {
      detail.textContent = `متجه البحث جاهز · التحليل التفصيلي فشل: ${item.analysis_error || 'يمكن إعادة المحاولة'}`;
    } else if (item.analysis_status === 'failed') {
      detail.textContent = `فشل التحليل · ${item.analysis_error || 'إعادة المحاولة متاحة'}`;
    } else if (item.analysis_status === 'processing' && staleAnalysis) {
      detail.textContent = 'انقطع التحليل السابق؛ إعادة المحاولة متاحة';
    } else if (item.analysis_status === 'processing') {
      detail.textContent = 'التحليل التفصيلي يعمل على اللابتوب…';
    } else if (item.embedding_ready) {
      detail.textContent = 'التحليل التفصيلي مكتمل · الفهرس البصري جاهز';
    } else {
      detail.textContent = 'تم الحفظ سحابيًا · بانتظار تحليل اللابتوب';
    }
    const metadata = [];
    const audience = item.target_audience_analysis?.category;
    if (audience && audience !== 'unknown') metadata.push('فئة الملابس: ' + audience);
    const safety = item.safety_analysis?.classification;
    if (safety) metadata.push('سلامة الصورة: ' + safety);
    const timing = item.annotation_json?.performance || item.analysis?.performance;
    const measuredMs = timing?.reference_model_pipeline_ms ?? timing?.total_ms;
    if (measuredMs !== undefined) {
      metadata.push('زمن معالجة الصورة: ' + (Number(measuredMs) / 1000).toFixed(1) + ' ثانية');
    }
    if (metadata.length) {
      const annotation = document.createElement('small');
      annotation.textContent = metadata.join(' · ');
      copy.append(annotation);
    }
    copy.append(name, detail);
    const actions = document.createElement('div');
    actions.className = 'actions';
    const analyze = document.createElement('button');
    analyze.className = 'secondary';
    analyze.textContent = isMobileAnalysisDevice() ? 'طلب تحليل الصورة' : 'تحليل هذه الصورة';
    analyze.disabled = state.referenceAnalysisRunning || isReferenceAnalysisActive(item);
    analyze.addEventListener('click', () => analyzeReferences(item.id));
    const edit = document.createElement('button');
    edit.className = 'secondary';
    edit.disabled = state.referenceAnalysisRunning;
    edit.textContent = 'تعديل التحليل';
    edit.addEventListener('click', () => openReferenceEditor(item));
    const remove = document.createElement('button');
    remove.className = 'danger-ghost';
    remove.disabled = state.referenceAnalysisRunning;
    remove.textContent = 'حذف';
    remove.addEventListener('click', async () => {
      try {
        await api(`/api/references/${encodeURIComponent(item.id)}`, { method: 'DELETE' });
        await localStore.deleteReference(item.id);
        state.references = state.references.filter((ref) => ref.id !== item.id);
        renderReferences();
        notify('تم حذف الصورة الأصلية وبياناتها المرجعية من التخزين المشترك.', 'success');
      } catch (error) {
        notify(error.message || 'تعذر حذف الصورة المرجعية', 'error');
      }
    });
    actions.append(analyze, edit, remove);
    card.append(image, copy, actions);
    target.append(card);
  }

  const select = $('query-reference');
  const selected = select.value;
  select.replaceChildren(new Option('اختر صورة تم تحليلها', ''));
  const selectedModelKey = $('search-model').value;
  for (const ref of state.references.filter((item) => referenceHasModel(item, selectedModelKey))) {
    select.add(new Option(ref.name || ref.id, ref.id));
  }
  if (state.references.some((item) => item.id === selected && referenceHasModel(item, selectedModelKey))) {
    select.value = selected;
  }
  const hasPendingReferenceAnalysis = getReferenceAnalysisTargets(state.references, {
    hasModel: referenceHasModel,
    fashionClipModelKey: 'fashionclip2_vision_512_v1',
    modaModelKey: MODA_MODEL_KEY,
    modaEnabled: state.modaAvailable,
    safetyEnabled: state.safetyAvailable,
  }).length > 0;
  $('analyze-references').textContent = isMobileAnalysisDevice()
    ? 'طلب إعادة التحليل من اللابتوب'
    : 'تحليل الصور وإنشاء embeddings';
  $('analyze-references').disabled = state.referenceAnalysisRunning
    || (isMobileAnalysisDevice() ? state.references.length === 0 : !hasPendingReferenceAnalysis);
  $('clear-references').disabled = state.referenceAnalysisRunning;
  const stopButton = $('stop-reference-analysis');
  stopButton.disabled = !state.referenceAnalysisRunning || state.referenceAnalysisStopRequested;
  updateSearchButton();
}

async function addReferenceFiles(files) {
  for (const file of Array.from(files)) {
    if (!['image/jpeg', 'image/png', 'image/webp'].includes(file.type)) {
      notify(`تم تخطي ${file.name}: صيغة غير مدعومة.`, 'error');
      continue;
    }
    if (file.size > 8 * 1024 * 1024) {
      notify(`تم تخطي ${file.name}: حجم الصورة أكبر من 8MB.`, 'error');
      continue;
    }
    const form = new FormData();
    form.append('file', file, file.name);
    try {
      const response = await api('/api/references', { method: 'POST', body: form });
      state.references.push({
        ...response.reference,
        asset_id: response.asset_id,
        annotation_json: {},
        attributes_json: {},
        analysis: null,
        embedding: null,
      });
    } catch (error) {
      notify(`تعذر رفع ${file.name}: ${error.message}`, 'error');
    }
  }
  renderReferences();
}

function stopReferenceAnalysis() {
  if (!state.referenceAnalysisRunning || state.referenceAnalysisStopRequested) return;
  state.referenceAnalysisStopRequested = true;
  state.referenceAnalysisAutoPaused = true;
  localStore.putState('reference-analysis-auto-paused', true).catch((error) => console.warn('Could not persist reference-analysis pause', error));
  const button = $('stop-reference-analysis');
  button.disabled = true;
  button.textContent = 'جارٍ الإيقاف…';
  $('reference-progress-label').textContent = 'تم طلب الإيقاف؛ سيُوقف التحليل عند أقرب نقطة آمنة بين عمليات النموذج.';
  notify('تم طلب إيقاف تحليل الصور. قد تكتمل عملية الاستدلال الجارية قبل التوقف، ولن يبدأ تحليل الصورة التالية.', 'success');
}

async function analyzeReferences(referenceId = null, automatic = false) {
  if (automatic && state.referenceAnalysisAutoPaused) return;
  if (!automatic) {
    state.referenceAnalysisAutoPaused = false;
    localStore.putState('reference-analysis-auto-paused', false).catch((error) => console.warn('Could not clear reference-analysis pause', error));
  }
  if (state.referenceAnalysisRunning) {
    notify('يوجد تحليل صور قيد التنفيذ بالفعل. أوقفه أو انتظر انتهائه أولًا.', 'error');
    return;
  }

  const selectedReference = referenceId
    ? state.references.find((item) => item.id === referenceId)
    : null;
  if (referenceId && !selectedReference) {
    notify('الصورة المرجعية المحددة لم تعد موجودة.', 'error');
    return;
  }

  // Acquire the single-analysis lock before any model/storage/network await.
  // This prevents repeated clicks and the background poll from starting parallel runs.
  state.referenceAnalysisRunning = true;
  state.referenceAnalysisStopRequested = false;
  renderReferences();

  if (isMobileAnalysisDevice()) {
    try {
      const requestedTargets = selectedReference ? [selectedReference] : state.references;
      const targets = requestedTargets.filter((item) => !isReferenceAnalysisActive(item));
      const skippedActive = requestedTargets.length - targets.length;
      if (!targets.length) {
        notify(
          skippedActive
            ? 'كل الصور المحددة قيد التحليل حاليًا؛ لم يتم إرسال طلبات مكررة.'
            : 'لا توجد صور مرجعية لإرسالها للتحليل.',
          skippedActive ? 'error' : 'error',
        );
        return;
      }
      let queued = 0;
      for (const item of targets) {
        try {
          await api('/api/references/' + encodeURIComponent(item.id) + '/analysis', {
            method: 'PATCH', body: { status: 'pending', error: null },
          });
          item.analysis_status = 'pending';
          item.analysis_error = null;
          queued += 1;
        } catch (error) {
          notify('تعذر إرسال ' + (item.name || item.id) + ' للتحليل: ' + error.message, 'error');
        }
      }
      const skippedMessage = skippedActive ? ' تم تخطي ' + skippedActive + ' صورة قيد التحليل بالفعل.' : '';
      notify(
        (selectedReference
          ? (queued ? 'تم إرسال ' + (selectedReference.name || selectedReference.id) + ' إلى قائمة تحليل اللابتوب.' : 'تعذر إرسال الصورة للتحليل.')
          : 'تم إرسال ' + queued + ' من ' + targets.length + ' صورة إلى قائمة تحليل اللابتوب.')
          + skippedMessage,
        queued ? 'success' : 'error',
      );
    } finally {
      state.referenceAnalysisRunning = false;
      state.referenceAnalysisStopRequested = false;
      renderReferences();
    }
    return;
  }

  const button = $('analyze-references');
  const stopButton = $('stop-reference-analysis');
  busy(button, true, selectedReference ? 'تجهيز تحليل الصورة…' : 'تجهيز نماذج التحليل…');
  stopButton.classList.remove('hidden');
  stopButton.disabled = false;
  $('reference-progress').classList.remove('hidden');
  $('reference-progress-label').textContent = 'جارٍ التحقق من النماذج وتجهيز مسار التحليل…';
  $('reference-progress-count').textContent = 'تجهيز…';
  $('reference-progress-bar').style.width = '0%';

  try {
    state.modaReady = state.modaAvailable ? await checkModaModel() : false;
    state.safetyReady = state.safetyAvailable ? await checkImageSafetyModel() : false;
  } catch (error) {
    state.referenceAnalysisRunning = false;
    state.referenceAnalysisStopRequested = false;
    busy(button, false);
    stopButton.classList.add('hidden');
    $('reference-progress').classList.add('hidden');
    renderReferences();
    notify('تعذر تجهيز نماذج التحليل: ' + (error?.message || String(error)), 'error');
    return;
  }
  const pending = selectedReference ? [selectedReference] : getReferenceAnalysisTargets(state.references, {
    hasModel: referenceHasModel,
    fashionClipModelKey: 'fashionclip2_vision_512_v1',
    modaModelKey: MODA_MODEL_KEY,
    modaEnabled: state.modaReady,
    safetyEnabled: state.safetyReady,
  });
  if (!pending.length) {
    state.referenceAnalysisRunning = false;
    state.referenceAnalysisStopRequested = false;
    busy(button, false);
    stopButton.classList.add('hidden');
    $('reference-progress').classList.add('hidden');
    renderReferences();
    notify('لا توجد صور تحتاج إلى تحليل.', 'success');
    return;
  }

  button.textContent = selectedReference ? 'تحليل الصورة…' : 'تحليل الصور…';
  stopButton.disabled = false;
  stopButton.textContent = 'إيقاف التحليل';
  $('reference-progress-label').textContent = 'جارٍ بدء تحليل الصور…';
  $('reference-progress-count').textContent = '0/' + pending.length;
  $('reference-progress-bar').style.width = '0%';
  let done = 0;
  let failed = 0;
  let stopped = false;

  try {
    for (const item of pending) {
      if (state.referenceAnalysisStopRequested) {
        stopped = true;
        break;
      }
      state.activeReferenceAnalysisId = item.id;
      const referenceStartedAt = window.performance?.now ? window.performance.now() : Date.now();
      const elapsedReferenceMs = () => Math.round((window.performance?.now ? window.performance.now() : Date.now()) - referenceStartedAt);
      const assertNotStopped = () => throwIfCancelled(() => state.referenceAnalysisStopRequested);
      $('reference-progress-label').textContent = 'تحليل: ' + (item.name || item.id);
      $('reference-progress-count').textContent = done + '/' + pending.length;
      let cancelledCurrent = false;

      try {
        await api('/api/references/' + encodeURIComponent(item.id) + '/analysis', {
          method: 'PATCH', body: { status: 'processing', error: null },
        });
        item.analysis_status = 'processing';
        item.analysis_error = null;
        renderReferences();

        const imageResponse = await fetch(
          '/api/references/' + encodeURIComponent(item.id) + '/image',
          { credentials: 'same-origin', cache: 'no-store' },
        );
        if (!imageResponse.ok) throw new Error('تعذر تنزيل الصورة المرجعية: HTTP ' + imageResponse.status);
        const blob = await imageResponse.blob();
        assertNotStopped();

        const fashionClipStartedAt = window.performance?.now ? window.performance.now() : Date.now();
        const embedding = await embedFashionImage(blob);
        const fashionClipEmbeddingMs = Math.round((window.performance?.now ? window.performance.now() : Date.now()) - fashionClipStartedAt);
        assertNotStopped();

        let modaEmbedding = null;
        let modaEmbeddingMs = 0;
        if (state.modaReady) {
          const startedAt = window.performance?.now ? window.performance.now() : Date.now();
          modaEmbedding = await embedModaImage(blob);
          modaEmbeddingMs = Math.round((window.performance?.now ? window.performance.now() : Date.now()) - startedAt);
          assertNotStopped();
        }

        let safetyAnalysis = null;
        let safetyAnalysisMs = 0;
        if (state.safetyReady) {
          const startedAt = window.performance?.now ? window.performance.now() : Date.now();
          try {
            safetyAnalysis = await analyzeImageSafety(blob);
          } catch (error) {
            assertNotStopped();
            notify('تعذر تحليل سلامة الصورة؛ سيستمر فهرستها: ' + error.message, 'error');
          } finally {
            safetyAnalysisMs = Math.round((window.performance?.now ? window.performance.now() : Date.now()) - startedAt);
          }
        }
        assertNotStopped();

        let analysis;
        try {
          analysis = await analyzeFashionImage(blob, {
            deep: true,
            facets: true,
            makeCropEmbeddings: true,
            shouldCancel: () => state.referenceAnalysisStopRequested,
          });
        } catch (error) {
          if (error?.name === 'AnalysisCancelledError') throw error;
          analysis = {
            caption: '', florence: {}, dense_regions: [], detections: [], ocr: null,
            facets: { clothing: [], colors: [] },
            attributes: {
              garment_categories: [], colors: [], cuts: [], patterns: [], style_tags: [],
              annotation_state: 'embedding_only_analysis_failed',
            },
            crop_embeddings: [],
            analysis_error: error?.message || String(error),
            provenance: { annotator_type: 'partial_model', human_approved: false },
          };
          notify('تم إنشاء embedding لـ' + (item.name || item.id) + '، لكن التحليل التفصيلي تعذر: ' + analysis.analysis_error, 'error');
        }
        assertNotStopped();

        analysis.performance = {
          ...(analysis.performance || {}),
          global_fashionclip_embedding_ms: fashionClipEmbeddingMs,
          moda_embedding_ms: modaEmbeddingMs,
          image_safety_ms: safetyAnalysisMs,
          reference_model_pipeline_ms: elapsedReferenceMs(),
        };
        if (safetyAnalysis) {
          analysis.safety_analysis = safetyAnalysis;
          item.safety_analysis = safetyAnalysis;
        }
        item.embedding = embedding;
        item.modaEmbedding = modaEmbedding;
        item.analysis = analysis;
        item.annotation_json = analysis;
        const dims = analysis.dimensions || await createImageBitmap(blob).then((img) => {
          const value = { width: img.width, height: img.height };
          img.close?.();
          return value;
        });
        const digest = await sha256(blob);
        assertNotStopped();
        await api('/api/assets/ingest', {
          method: 'POST',
          body: {
            source_type: 'reference',
            asset_key: 'ref:' + item.id,
            reference_key: item.id,
            mime_type: item.mime_type || blob.type || 'image/jpeg',
            width: dims.width,
            height: dims.height,
            byte_size: blob.size,
            sha256: digest,
            annotation: analysis,
            attributes: {
              ...(analysis.attributes || {}),
              ...(safetyAnalysis ? { safety_analysis: safetyAnalysis } : {}),
            },
            embeddings: createModelEmbeddings(item),
          },
        });

        const detailedAnalysisFailed = Boolean(analysis.analysis_error);
        item.analysis_status = detailedAnalysisFailed ? 'failed' : 'ready';
        item.embedding_ready = true;
        item.embedding_models = Array.from(new Set([
          ...(item.embedding_models || []),
          embedding.model_key,
          ...(modaEmbedding ? [modaEmbedding.model_key] : []),
        ]));
        item.analysis_error = detailedAnalysisFailed
          ? String(analysis.analysis_error).slice(0, 1000)
          : null;
        if (detailedAnalysisFailed) failed += 1;
      } catch (error) {
        if (error instanceof AnalysisCancelledError || error?.name === 'AnalysisCancelledError') {
          cancelledCurrent = true;
          stopped = true;
          item.analysis_status = 'pending';
          item.analysis_error = null;
          try {
            await api('/api/references/' + encodeURIComponent(item.id) + '/analysis', {
              method: 'PATCH', body: { status: 'pending', error: null },
            });
          } catch (statusError) {
            console.warn('Could not restore pending status after stopping analysis', statusError);
          }
        } else {
          failed += 1;
          item.analysis_status = 'failed';
          item.analysis_error = error?.message || String(error) || 'فشل تحليل الصورة';
          try {
            await api('/api/references/' + encodeURIComponent(item.id) + '/analysis', {
              method: 'PATCH',
              body: { status: 'failed', error: item.analysis_error.slice(0, 1000) },
            });
          } catch (statusError) {
            console.error('Could not persist reference failure status', statusError);
          }
          notify('تعذر تحليل ' + (item.name || item.id) + ': ' + item.analysis_error, 'error');
        }
      }

      if (cancelledCurrent) {
        renderReferences();
        break;
      }
      done += 1;
      $('reference-progress-count').textContent = done + '/' + pending.length;
      $('reference-progress-bar').style.width = Math.round(done / pending.length * 100) + '%';
      renderReferences();
    }

    stopped = stopped || state.referenceAnalysisStopRequested;
    if (stopped) {
      notify('تم إيقاف التحليل. اكتمل ' + (done - failed) + ' صورة، وفشل ' + failed + '، وتبقى ' + (pending.length - done) + ' صورة دون استكمال.', 'success');
    } else {
      notify(
        failed
          ? 'اكتمل تحليل ' + (pending.length - failed) + ' صورة، وفشل ' + failed + '. يمكنك إعادة المحاولة.'
          : 'اكتمل تحليل ' + done + ' صورة مرجعية وحفظ الفهرس البصري.',
        failed ? 'error' : 'success',
      );
    }
  } finally {
    state.referenceAnalysisRunning = false;
    state.referenceAnalysisStopRequested = false;
    state.activeReferenceAnalysisId = null;
    stopButton.classList.add('hidden');
    stopButton.disabled = true;
    stopButton.textContent = 'إيقاف التحليل';
    $('reference-progress').classList.add('hidden');
    busy(button, false);
    renderReferences();
  }
}

const ANALYSIS_FACET_LABELS = {
  garment_categories: 'فئات الملابس',
  colors: 'الألوان',
  fit_and_cut: 'القَصّة والملاءمة',
  lengths_and_sleeves: 'الأطوال والأكمام',
  neckline_and_construction: 'الياقة والتفاصيل الإنشائية',
  patterns_and_surface: 'النقوش والسطح',
  fabric_appearance: 'مظهر الخامة',
  accessories_and_footwear: 'الإكسسوارات والأحذية',
  style: 'الستايل',
  target_audience: 'فئة الملابس المستهدفة',
};

const FLORENCE_TASK_LABELS = {
  '<MORE_DETAILED_CAPTION>': 'الوصف التفصيلي',
  '<DENSE_REGION_CAPTION>': 'تحديد مناطق الملابس',
  '<OCR_WITH_REGION>': 'استخراج النصوص OCR',
  '<OD>': 'اكتشاف العناصر',
};

function formatProgressBytes(value) {
  const bytes = Number(value);
  if (!Number.isFinite(bytes) || bytes < 0) return '';
  if (bytes < 1024 * 1024) return Math.round(bytes / 1024) + ' KB';
  return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
}

function formatElapsed(startedAt) {
  const seconds = Math.max(0, Math.floor((Date.now() - startedAt) / 1000));
  return `الوقت: ${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')}`;
}

function pushAnalysisTestActivity(activity, message) {
  if (!message) return;
  const item = document.createElement('li');
  item.textContent = message;
  activity.append(item);
  while (activity.children.length > 8) activity.firstElementChild.remove();
}

function updateAnalysisTestProgress(update, context) {
  const panel = $('analysis-test-progress');
  const stage = $('analysis-test-stage');
  const percent = $('analysis-test-percent');
  const bar = $('analysis-test-bar');
  const detail = $('analysis-test-detail');
  const activity = $('analysis-test-activity');
  const status = $('analysis-runtime-status');
  let stageLabel = '';
  let activityMessage = '';
  let targetPercent = context.percent;

  switch (update.stage) {
    case 'image_prepare':
      stageLabel = 'تجهيز الصورة المرجعية';
      targetPercent = 2;
      activityMessage = 'بدء قراءة الصورة المرجعية المحفوظة';
      detail.textContent = update.message || 'تجهيز الصورة للاختبار';
      break;
    case 'image_ready':
      stageLabel = 'الصورة جاهزة';
      targetPercent = 4;
      activityMessage = 'اكتملت قراءة الصورة المرجعية';
      detail.textContent = update.message || '';
      break;
    case 'backend_check':
      stageLabel = 'فحص محرك التنفيذ';
      targetPercent = 5;
      activityMessage = 'فحص توفر WebGPU واختيار محرك التنفيذ';
      detail.textContent = update.message || '';
      break;
    case 'backend_ready':
      stageLabel = update.device === 'webgpu' ? 'محرك التنفيذ: WebGPU' : 'محرك التنفيذ: WASM CPU';
      targetPercent = 7;
      activityMessage = stageLabel;
      detail.textContent = update.message || '';
      break;
    case 'backend_fallback':
      stageLabel = 'التحويل إلى WASM CPU';
      activityMessage = update.message || 'فشل WebGPU؛ تتم إعادة المحاولة على CPU';
      detail.textContent = update.error || '';
      break;
    case 'model_load_start':
      stageLabel = `تحميل ${update.model}`;
      targetPercent = update.model === 'Florence-2' ? 9 : 69;
      activityMessage = update.message || stageLabel;
      detail.textContent = 'جارٍ تحميل ملفات النموذج أو قراءتها من التخزين المحلي';
      break;
    case 'model_download': {
      const statusText = update.status === 'progress' ? 'تنزيل' : update.status === 'done' ? 'اكتمل' : update.status;
      const file = update.file ? ` · ${update.file}` : '';
      const progressText = update.progress !== null ? ` · ${update.progress.toFixed(1)}%` : '';
      const byteText = update.loaded !== null && update.total !== null
        ? ` · ${formatProgressBytes(update.loaded)} / ${formatProgressBytes(update.total)}`
        : '';
      const fileLabel = $('analysis-test-file-label');
      const fileBar = $('analysis-test-file-bar');
      fileLabel.textContent = `${update.model}${file}${progressText}${byteText}`;
      if (update.status === 'initiate' || update.status === 'download') fileBar.style.width = '0%';
      if (update.progress !== null) fileBar.style.width = `${Math.max(0, Math.min(100, update.progress))}%`;
      if (update.status === 'done') fileBar.style.width = '100%';
      detail.textContent = `${update.model}: ${statusText}${file}${progressText}${byteText}`;
      break;
    }
    case 'model_ready':
      stageLabel = `${update.model} جاهز`;
      targetPercent = update.model === 'Florence-2' ? 30 : 82;
      activityMessage = update.message || stageLabel;
      detail.textContent = 'انتهى تحميل مكونات النموذج بنجاح';
      break;
    case 'florence_task_start': {
      const taskLabel = FLORENCE_TASK_LABELS[update.task] || update.task;
      stageLabel = `Florence-2 · ${taskLabel}`;
      targetPercent = 30 + (update.taskIndex / Math.max(1, update.taskCount)) * 38;
      activityMessage = `بدأت المهمة ${update.taskIndex + 1}/${update.taskCount}: ${taskLabel}`;
      detail.textContent = 'النموذج ينفذ الاستدلال الآن؛ لا يتوفر عدّاد داخلي للتوكنات لهذه المهمة.';
      break;
    }
    case 'florence_task_done': {
      const taskLabel = FLORENCE_TASK_LABELS[update.task] || update.task;
      stageLabel = `اكتملت مهمة Florence-2: ${taskLabel}`;
      targetPercent = 30 + ((update.taskIndex + 1) / Math.max(1, update.taskCount)) * 38;
      activityMessage = `اكتملت المهمة ${update.taskIndex + 1}/${update.taskCount}: ${taskLabel}`;
      detail.textContent = 'الانتقال إلى المرحلة التالية';
      break;
    }
    case 'facet_batch_start':
      stageLabel = 'SigLIP · تصنيف موحّد لكل الخصائص';
      targetPercent = 82;
      activityMessage = update.message || 'بدء تمريرة SigLIP واحدة على جميع أوصاف الملابس';
      detail.textContent = `تم تجميع ${update.facetCount || 0} مجموعات و${update.labelCount || 0} وصفًا في استدلال واحد؛ يُحسب تمثيل الصورة مرة واحدة.`;
      break;
    case 'facet_start': {
      const facetLabel = ANALYSIS_FACET_LABELS[update.facet] || update.facet;
      stageLabel = `SigLIP · ${facetLabel}`;
      targetPercent = 82 + (update.facetIndex / Math.max(1, update.facetCount)) * 17;
      activityMessage = `تصنيف الخصائص ${update.facetIndex + 1}/${update.facetCount}: ${facetLabel}`;
      detail.textContent = 'يجري تصنيف مجموعة واحدة من خصائص الملابس';
      break;
    }
    case 'facet_done': {
      const facetLabel = ANALYSIS_FACET_LABELS[update.facet] || update.facet;
      stageLabel = `اكتمل تصنيف ${facetLabel}`;
      targetPercent = 82 + ((update.facetIndex + 1) / Math.max(1, update.facetCount)) * 17;
      activityMessage = `اكتمل التصنيف ${update.facetIndex + 1}/${update.facetCount}: ${facetLabel}`;
      detail.textContent = 'جارٍ الانتقال إلى مجموعة الخصائص التالية';
      break;
    }
    case 'analysis_complete':
      stageLabel = 'اكتمل الاختبار';
      targetPercent = 100;
      activityMessage = update.message || 'اكتمل تحليل الصورة بالنموذجين';
      detail.textContent = 'نجح تحميل النماذج وتنفيذ مهام Florence-2 وSigLIP';
      break;
    default:
      if (update.message) detail.textContent = update.message;
  }

  if (stageLabel) {
    stage.textContent = stageLabel;
    status.textContent = stageLabel;
  }
  if (activityMessage) pushAnalysisTestActivity(activity, activityMessage);
  if (Number.isFinite(targetPercent)) {
    context.percent = Math.max(context.percent, Math.min(100, targetPercent));
    const displayPercent = Math.round(context.percent);
    percent.textContent = displayPercent + '%';
    bar.style.width = displayPercent + '%';
  }
  $('analysis-test-elapsed').textContent = formatElapsed(context.startedAt);
  panel.classList.remove('hidden');
}

async function createAnalysisStartupSmokeImage() {
  const canvas = document.createElement('canvas');
  canvas.width = 320;
  canvas.height = 420;
  const context = canvas.getContext('2d');
  if (!context) throw new Error('تعذر إنشاء صورة الاختبار المحلية.');

  // A deterministic, locally generated garment-like sample; no user photo is read or uploaded.
  context.fillStyle = '#f5f4f0';
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.fillStyle = '#e4e1d9';
  context.fillRect(28, 22, 264, 376);
  context.fillStyle = '#274f73';
  context.beginPath();
  context.moveTo(112, 82);
  context.lineTo(144, 66);
  context.lineTo(176, 66);
  context.lineTo(208, 82);
  context.lineTo(272, 145);
  context.lineTo(236, 192);
  context.lineTo(215, 174);
  context.lineTo(215, 335);
  context.lineTo(105, 335);
  context.lineTo(105, 174);
  context.lineTo(84, 192);
  context.lineTo(48, 145);
  context.closePath();
  context.fill();
  context.strokeStyle = '#183750';
  context.lineWidth = 5;
  context.stroke();
  context.fillStyle = '#f5f4f0';
  context.beginPath();
  context.moveTo(144, 66);
  context.quadraticCurveTo(160, 104, 176, 66);
  context.lineTo(167, 118);
  context.lineTo(153, 118);
  context.closePath();
  context.fill();
  context.strokeStyle = '#d6e0e8';
  context.lineWidth = 3;
  context.beginPath();
  context.moveTo(160, 126);
  context.lineTo(160, 318);
  context.stroke();
  context.fillStyle = '#d5a84b';
  context.beginPath();
  context.arc(160, 155, 4, 0, Math.PI * 2);
  context.arc(160, 195, 4, 0, Math.PI * 2);
  context.arc(160, 235, 4, 0, Math.PI * 2);
  context.fill();

  return new Promise((resolve, reject) => {
    canvas.toBlob((value) => value ? resolve(value) : reject(new Error('تعذر تجهيز صورة الاختبار المحلية.')),
      'image/png');
  });
}

async function testAnalysisModels({ automatic = false } = {}) {
  const button = $('test-analysis-models');
  const status = $('analysis-runtime-status');
  if (isMobileAnalysisDevice()) {
    if (!automatic) notify('اختبار Florence-2 وSigLIP متاح من اللابتوب فقط.', 'error');
    return false;
  }
  const reference = state.references.find((item) => item.asset_id);
  if (!automatic && !reference) {
    notify('أضف صورة مرجعية واحدة على الأقل قبل الاختبار اليدوي الكامل.', 'error');
    return false;
  }

  const panel = $('analysis-test-progress');
  const activity = $('analysis-test-activity');
  const context = { startedAt: Date.now(), percent: 0 };
  panel.classList.remove('hidden');
  activity.replaceChildren();
  $('analysis-test-stage').textContent = automatic ? 'اختبار تلقائي عند بدء التشغيل' : 'بدء الاختبار اليدوي';
  $('analysis-test-detail').textContent = automatic
    ? 'إنشاء صورة اختبار محلية ثم تشغيل Florence-2 وSigLIP على WebGPU.'
    : 'جارٍ الاتصال بالصورة المرجعية المحفوظة…';
  $('analysis-test-percent').textContent = '0%';
  $('analysis-test-bar').style.width = '0%';
  $('analysis-test-file-label').textContent = 'تقدم تنزيل الملف الحالي';
  $('analysis-test-file-bar').style.width = '0%';
  $('analysis-test-elapsed').textContent = formatElapsed(context.startedAt);
  pushAnalysisTestActivity(activity, automatic
    ? 'بدأ اختبار الإقلاع المحلي؛ لا تُقرأ صور Telegram أو الصور المرجعية.'
    : 'بدأ اختبار Florence-2 وSigLIP على صورة مرجعية محفوظة');
  const elapsedTimer = window.setInterval(() => {
    $('analysis-test-elapsed').textContent = formatElapsed(context.startedAt);
  }, 1000);

  busy(button, true, automatic ? 'اختبار تلقائي…' : 'اختبار Florence-2 وSigLIP…');
  status.textContent = automatic
    ? 'جارٍ اختبار Florence-2 وSigLIP تلقائيًا على صورة محلية…'
    : 'جارٍ تحميل الصورة المرجعية…';
  try {
    let blob;
    if (automatic) {
      blob = await createAnalysisStartupSmokeImage();
      updateAnalysisTestProgress({
        stage: 'image_ready',
        message: 'تم إنشاء عينة اختبار محلية ثابتة؛ لا يتم إرسالها إلى الخادم.',
      }, context);
    } else {
      const response = await fetch(
        '/api/references/' + encodeURIComponent(reference.id) + '/image',
        { credentials: 'same-origin', cache: 'no-store' },
      );
      if (!response.ok) throw new Error('تعذر تحميل صورة الاختبار: HTTP ' + response.status);
      blob = await response.blob();
      updateAnalysisTestProgress({
        stage: 'image_ready',
        message: 'تم تحميل الصورة: ' + (reference.name || reference.id) + ' · ' + formatProgressBytes(blob.size),
      }, context);
    }

    let fashionClipRuntime = null;
    let modaRuntime = null;
    let safetyRuntime = null;
    if (!automatic) {
      $('analysis-test-stage').textContent = 'FashionCLIP · WebGPU';
      $('analysis-test-detail').textContent = 'اختبار فعلي للـGlobal Embedding باستخدام WebGPU دون السماح بالتحويل إلى CPU';
      pushAnalysisTestActivity(activity, 'بدء اختبار FashionCLIP على WebGPU');
      await embedFashionImage(blob, { requireWebGPU: true });
      fashionClipRuntime = await getFashionClipRuntimeStatus();
      if (fashionClipRuntime.provider !== 'webgpu') {
        throw new Error('FashionCLIP لم يعمل على WebGPU. المحرك الفعلي: ' + fashionClipRuntime.provider);
      }

      if (state.modaAvailable) {
        $('analysis-test-stage').textContent = 'MODA · WebGPU';
        $('analysis-test-detail').textContent = 'اختبار MODA المحلي على WebGPU';
        pushAnalysisTestActivity(activity, 'بدء اختبار MODA على WebGPU');
        await embedModaImage(blob, { requireWebGPU: true });
        modaRuntime = await getModaRuntimeStatus();
        if (modaRuntime.provider !== 'webgpu') {
          throw new Error('MODA لم يعمل على WebGPU. المحرك الفعلي: ' + modaRuntime.provider);
        }
      }

      if (state.safetyAvailable) {
        $('analysis-test-stage').textContent = 'Image Safety · WebGPU';
        $('analysis-test-detail').textContent = 'اختبار نموذج سلامة الصور المحلي على WebGPU';
        pushAnalysisTestActivity(activity, 'بدء اختبار Image Safety على WebGPU');
        await analyzeImageSafety(blob, { requireWebGPU: true });
        safetyRuntime = await getImageSafetyRuntimeStatus();
        if (safetyRuntime.provider !== 'webgpu') {
          throw new Error('Image Safety لم يعمل على WebGPU. المحرك الفعلي: ' + safetyRuntime.provider);
        }
      }
    }

    $('analysis-test-stage').textContent = 'Florence-2 وSigLIP · WebGPU';
    $('analysis-test-detail').textContent = 'تشغيل التحليل الكامل مع منع التحويل إلى WASM CPU';
    pushAnalysisTestActivity(activity, automatic
      ? 'اختبار تحميل واستدلال Florence-2 وSigLIP على WebGPU'
      : 'بدء Florence-2 وSigLIP على WebGPU');
    const analysis = await analyzeFashionImage(blob, {
      deep: true,
      facets: true,
      makeCropEmbeddings: false,
      regionFacets: false,
      requireWebGPU: !automatic,
      onProgress: (event) => updateAnalysisTestProgress(event, context),
    });
    const timing = analysis.performance || {};
    $('analysis-test-detail').textContent = 'زمن الاستدلال بعد تحميل النماذج: Florence '
      + (Number(timing.florence_ms || 0) / 1000).toFixed(1) + ' ث · SigLIP '
      + (Number(timing.siglip_ms || 0) / 1000).toFixed(1) + ' ث · تجهيز الصورة '
      + (Number(timing.image_preparation_ms || 0) / 1000).toFixed(1) + ' ث';
    const florenceReady = Object.keys(analysis.florence || {}).length >= 4;
    const siglipReady = Object.values(analysis.facets || {}).some(
      (values) => Array.isArray(values) && values.length > 0,
    );
    if (!florenceReady || !siglipReady) {
      throw new Error('لم يُرجع أحد النموذجين نتائج استدلال صالحة.');
    }
    const runtime = await getAnalysisRuntimeStatus();
    const florenceProvider = runtime.model_providers?.florence?.provider;
    const siglipProvider = runtime.model_providers?.siglip?.provider;
    const expectedProvider = automatic ? runtime.device : 'webgpu';
    if (!['webgpu', 'wasm'].includes(runtime.device)
        || florenceProvider !== expectedProvider || siglipProvider !== expectedProvider) {
      throw new Error('اختبار الاستدلال غير مكتمل: المحرك=' + runtime.device
        + '، Florence-2=' + (florenceProvider || 'not initialized')
        + '، SigLIP=' + (siglipProvider || 'not initialized'));
    }
    const resources = await getAnalysisResourceStatus();
    const memoryLabel = resources.javascript_heap_used_bytes == null
      ? 'Heap غير مكشوف من المتصفح'
      : 'JS heap ' + (resources.javascript_heap_used_bytes / 1024 / 1024).toFixed(0) + 'MB';
    const storageLabel = resources.storage?.available_bytes == null
      ? 'Storage quota غير متاح'
      : 'مساحة المتصفح المتاحة ' + (resources.storage.available_bytes / 1024 / 1024).toFixed(0) + 'MB';
    const testedModels = [
      ...(fashionClipRuntime ? ['FashionCLIP: WebGPU'] : []),
      'Florence-2: ' + expectedProvider.toUpperCase(),
      'SigLIP: ' + expectedProvider.toUpperCase(),
      ...(modaRuntime ? ['MODA: WebGPU'] : []),
      ...(safetyRuntime ? ['Image Safety: WebGPU'] : []),
    ];
    const adapter = runtime.webgpu_adapter_info;
    const adapterLabel = adapter?.description || adapter?.device || adapter?.architecture || 'High-performance adapter';
    status.textContent = (automatic ? 'نجح الاختبار التلقائي · ' : 'نجح اختبار WebGPU الفعلي · ')
      + testedModels.join(' · ') + ' · ' + adapterLabel + ' · ' + memoryLabel + ' · ' + storageLabel;
    pushAnalysisTestActivity(activity, 'نجح اختبار Florence-2 وSigLIP على المحرك الفعلي: ' + expectedProvider.toUpperCase()
      + ' · ' + memoryLabel + ' · ' + storageLabel);
    if (!automatic) notify('نجح اختبار الاستدلال الفعلي على WebGPU لكل النماذج المفعّلة.', 'success');
    return true;
  } catch (error) {
    status.textContent = (automatic ? 'فشل الاختبار التلقائي: ' : 'فشل الاختبار الفعلي: ')
      + (error.message || 'خطأ غير معروف');
    $('analysis-test-stage').textContent = 'فشل الاختبار';
    $('analysis-test-detail').textContent = error.message || 'خطأ غير معروف';
    pushAnalysisTestActivity(activity, 'توقف الاختبار بسبب خطأ: ' + (error.message || String(error)));
    if (!automatic) notify('تعذر تشغيل اختبار Florence-2 وSigLIP: ' + error.message, 'error');
    return false;
  } finally {
    window.clearInterval(elapsedTimer);
    $('analysis-test-elapsed').textContent = formatElapsed(context.startedAt);
    busy(button, false);
  }
}

  return {
    restoreReferences,
    openReferenceEditor,
    saveReferenceEditor,
    renderReferences,
    addReferenceFiles,
    stopReferenceAnalysis,
    analyzeReferences,
    formatProgressBytes,
    formatElapsed,
    pushAnalysisTestActivity,
    updateAnalysisTestProgress,
    createAnalysisStartupSmokeImage,
    testAnalysisModels,
  };
}
