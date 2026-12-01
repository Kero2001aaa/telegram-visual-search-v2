import { createModelEmbeddings } from './embedding_payload.mjs';
import {
  getTelegramScanModelPolicy,
  shouldPreserveExistingEnrichment,
  getTelegramScanPageLimit,
  getTelegramScanProgressPercent,
  classifyTelegramScanFailure,
  runWithBoundedRetry,
} from './telegram_scan_policy.mjs';

/** Owns Telegram media ingestion, resumable chat scanning, and scan lifecycle. */
export function createTelegramScanController(dependencies) {
  const {
    state, $, api, notify, localStore, sha256, makeThumbnail,
    embedFashionImage, embedModaImage, analyzeImageSafety, analyzeFashionImage,
    checkModaModel, checkImageSafetyModel, isMobileAnalysisDevice, renderChats,
    monitorQueuedJob, renderReferences, analyzeReferences,
  } = dependencies;

function messageImageMime(message) {
  const mime = message.document?.mimeType || message.media?.document?.mimeType || '';
  if (message.photo) return 'image/jpeg';
  if (mime.startsWith('image/')) return mime;
  return null;
}

function makeMessageLink(chat, messageId) {
  if (chat.username) return `https://t.me/${chat.username}/${messageId}`;
  const internalId = chat.id.replace(/^-100/, '').replace(/^-/, '');
  return `https://t.me/c/${internalId}/${messageId}`;
}

async function downloadMessageBlob(message, mime) {
  const media = await runWithBoundedRetry(
    () => state.client.downloadMedia(message, {}),
    { maxAttempts: 3 },
  );
  if (!media || typeof media === 'string') return null;
  const bytes = media instanceof Uint8Array ? media : new Uint8Array(media);
  if (!bytes.length || bytes.byteLength > 8 * 1024 * 1024) return null;
  return new Blob([bytes], { type: mime || 'image/jpeg' });
}

function updateScanProgress(counts, chatTitle, progressPercent = null, statusText = null, stageText = null) {
  $('scan-progress').classList.remove('hidden');
  $('scan-scanned').textContent = String(counts.scanned);
  $('scan-images').textContent = String(counts.images);
  $('scan-indexed').textContent = String(counts.indexed);
  $('scan-skipped').textContent = String(counts.skipped);
  $('scan-current-chat').textContent = chatTitle ? `حاليًا: ${chatTitle}` : '';
  if (statusText) $('scan-label').textContent = statusText;
  if (stageText) $('scan-stage').textContent = stageText;
  if (progressPercent !== null && Number.isFinite(Number(progressPercent))) {
    const safePercent = Math.min(100, Math.max(0, Number(progressPercent)));
    $('scan-percent').textContent = `${Math.round(safePercent)}%`;
    $('scan-bar').style.width = `${safePercent}%`;
  }
}

async function checkpoint(jobId, chat, values) {
  await runWithBoundedRetry(
    () => api(`/api/jobs/${jobId}/checkpoint`, {
      method: 'PUT',
      body: {
        chat_id: Number(chat.id), chat_title: chat.title,
        last_message_id: values.last_message_id || null,
        last_message_date: values.last_message_date || null,
        scanned_count: values.scanned_count,
        image_count: values.image_count,
        indexed_count: values.indexed_count,
        skipped_count: values.skipped_count,
        status: values.status,
      },
    }),
    { maxAttempts: 3 },
  );
}

async function processTelegramImage(message, chat, analysisDepth = 'deep', onProgress = null) {
  const now = () => (globalThis.performance?.now ? globalThis.performance.now() : Date.now());
  const duration = (startedAt) => `${((now() - startedAt) / 1000).toFixed(1)} ث`;
  const pipelineStartedAt = now();
  const timings = {};
  const report = (stage, messageText) => {
    if (typeof onProgress !== 'function') return;
    try { onProgress({ stage, message: messageText }); } catch { /* Progress UI must not interrupt scanning. */ }
  };
  const mime = messageImageMime(message);
  if (!mime) return { kind: 'not-image' };
  const expectedSize = Number(message.document?.size || message.media?.document?.size || 0);
  if (expectedSize > 8 * 1024 * 1024) return { kind: 'skipped' };

  report('media_download', 'تنزيل الصورة من Telegram');
  const downloadStartedAt = now();
  const blob = await downloadMessageBlob(message, mime);
  timings.media_download_ms = Math.round(now() - downloadStartedAt);
  if (!blob) return { kind: 'skipped' };
  report('media_download_done', `اكتمل تنزيل الصورة خلال ${duration(downloadStartedAt)}`);

  const modelPolicy = getTelegramScanModelPolicy(analysisDepth, {
    modaReady: state.modaReady,
    safetyReady: state.safetyReady,
  });

  // The fast path deliberately runs FashionCLIP only; optional models are deep-mode enrichment.
  report('fashionclip', 'إنشاء متجه FashionCLIP العام');
  const fashionClipStartedAt = now();
  const embedding = await embedFashionImage(blob);
  timings.fashionclip_ms = Math.round(now() - fashionClipStartedAt);
  report('fashionclip_done', `اكتمل FashionCLIP خلال ${duration(fashionClipStartedAt)}`);

  let modaEmbedding = null;
  if (modelPolicy.useModa) {
    report('moda', 'إنشاء متجه MODA الإضافي');
    const modaStartedAt = now();
    modaEmbedding = await embedModaImage(blob);
    timings.moda_ms = Math.round(now() - modaStartedAt);
    report('moda_done', `اكتمل MODA خلال ${duration(modaStartedAt)}`);
  }

  let safetyAnalysis = null;
  if (modelPolicy.useSafety) {
    report('safety', 'تشغيل مصنف سلامة الصورة');
    const safetyStartedAt = now();
    try {
      safetyAnalysis = await analyzeImageSafety(blob);
      timings.safety_ms = Math.round(now() - safetyStartedAt);
      report('safety_done', `اكتمل مصنف السلامة خلال ${duration(safetyStartedAt)}`);
    } catch (error) {
      console.warn('Image-safety analysis failed; retaining the indexed image', error);
      report('safety_failed', 'تعذر تصنيف السلامة؛ سيستمر حفظ الصورة');
    }
  }

  let analysis = null;
  if (modelPolicy.runDeepAnalysis) {
    report('deep_analysis', 'بدء Florence-2 وSigLIP وتحليل مناطق الملابس');
    const deepStartedAt = now();
    try {
      analysis = await analyzeFashionImage(blob, {
        deep: true,
        facets: true,
        makeCropEmbeddings: true,
        onProgress: (event) => report(
          event.stage || 'deep_analysis',
          event.message || `${event.model || 'النموذج'} · ${event.stage || 'تحليل'}`,
        ),
      });
      timings.deep_analysis_ms = Math.round(now() - deepStartedAt);
      const detail = analysis.performance
        ? `Florence ${(Number(analysis.performance.florence_ms || 0) / 1000).toFixed(1)} ث · SigLIP ${(Number(analysis.performance.siglip_ms || 0) / 1000).toFixed(1)} ث · القصاصات ${(Number(analysis.performance.region_analysis_and_crop_embeddings_ms || 0) / 1000).toFixed(1)} ث`
        : `التحليل العميق ${duration(deepStartedAt)}`;
      report('deep_analysis_done', `اكتمل التحليل العميق: ${detail}`);
    } catch (error) {
      timings.deep_analysis_ms = Math.round(now() - deepStartedAt);
      console.warn('Deep candidate analysis failed; retaining the global embedding', chat.title, message.id, error);
      analysis = {
        caption: '', detailed_description: '', florence: {}, dense_regions: [], detections: [], ocr: null,
        facets: {}, garment_regions: [], crop_embeddings: [],
        attributes: { garment_categories: [], colors: [], cuts: [], patterns: [], style_tags: [], annotation_state: 'deep_analysis_failed', analysis_error: error.message },
        provenance: { annotator_type: 'partial_model', human_approved: false, analysis_error: error.message },
      };
      report('deep_analysis_failed', `فشل التحليل العميق بعد ${duration(deepStartedAt)}؛ سيُحفظ متجه FashionCLIP`);
    }
  }

  report('asset_finalize', 'تجهيز بيانات الصورة والمعاينة المصغرة');
  const finalizeStartedAt = now();
  const dimensions = await createImageBitmap(blob, { imageOrientation: 'from-image' }).then((image) => {
    const result = { width: image.width, height: image.height }; image.close?.(); return result;
  });
  const digest = await sha256(blob);
  const messageDate = message.date instanceof Date ? message.date.toISOString() : new Date(message.date).toISOString();
  const messageUrl = makeMessageLink(chat, message.id);
  const assetKey = `tg:${chat.id}:${message.id}`;
  const thumbnail = await makeThumbnail(blob);
  timings.asset_finalize_ms = Math.round(now() - finalizeStartedAt);
  timings.total_ms = Math.round(now() - pipelineStartedAt);
  console.info('Telegram image scan timing', {
    chat: chat.title,
    messageId: message.id,
    analysisDepth,
    ...timings,
  });
  report('asset_ready', `اكتملت الصورة خلال ${duration(pipelineStartedAt)}؛ تنتظر الحفظ`);
  return {
    kind: 'indexed',
    assetKey,
    assetPayload: {
      source_type: 'telegram_message', asset_key: assetKey,
      chat_id: Number(chat.id), message_id: Number(message.id),
      chat_title: chat.title, message_date: messageDate, message_url: messageUrl,
      message_caption: String(message.message || '').slice(0, 4000), mime_type: mime,
      width: dimensions.width, height: dimensions.height, byte_size: blob.size, sha256: digest,
      annotation: {
        ...(analysis || { state: 'embedding_only', deep_analysis: 'not_requested', human_approved: false }),
        scan_pipeline_performance_ms: timings,
        ...(safetyAnalysis ? { safety_analysis: safetyAnalysis } : {}),
      },
      attributes: {
        ...(analysis?.attributes || { garment_categories: [], colors: [], cuts: [], patterns: [], style_tags: [], annotation_state: 'not_yet_analyzed' }),
        ...(safetyAnalysis ? { safety_analysis: safetyAnalysis } : {}),
      },
      preserve_existing_enrichment: shouldPreserveExistingEnrichment(analysisDepth, analysis),
      embeddings: createModelEmbeddings({
        embedding,
        modaEmbedding,
        analysis,
      }),
    },
    thumbnailRecord: {
      blob: thumbnail,
      globalEmbedding: embedding,
      modaEmbedding,
      analysis,
      mime_type: mime,
      sha256: digest,
      width: dimensions.width,
      height: dimensions.height,
      byte_size: blob.size,
    },
  };
}

async function scanOneChat(jobId, chat, checkpointData, job, progressContext = {}) {
  const now = () => (globalThis.performance?.now ? globalThis.performance.now() : Date.now());
  const entity = await state.client.getEntity(Number(chat.id));
  let cursor = Number(checkpointData?.last_message_id || 0);
  const requestedSince = job.requested_since ? new Date(job.requested_since) : null;
  const maxMessages = Number(job.max_messages ?? $('scan-limit').value);
  const counts = {
    scanned: Number(checkpointData?.scanned_count || 0),
    images: Number(checkpointData?.image_count || 0),
    indexed: Number(checkpointData?.indexed_count || 0),
    skipped: Number(checkpointData?.skipped_count || 0),
  };
  const priorCounts = progressContext.completedCounts || { scanned: 0, images: 0, indexed: 0, skipped: 0 };
  const totalChats = Math.max(1, Number(progressContext.totalChats || 1));
  let reachedBoundary = false;
  let lastDate = checkpointData?.last_message_date || null;

  const publishProgress = (stageText, statusText = null) => {
    const totals = {
      scanned: priorCounts.scanned + counts.scanned,
      images: priorCounts.images + counts.images,
      indexed: priorCounts.indexed + counts.indexed,
      skipped: priorCounts.skipped + counts.skipped,
    };
    const progressPercent = getTelegramScanProgressPercent({
      completedMessages: priorCounts.scanned,
      currentChatMessages: counts.scanned,
      maxMessages,
      totalChats,
    });
    const limitText = maxMessages > 0 ? ` من ${maxMessages}` : '';
    updateScanProgress(
      totals,
      chat.title,
      progressPercent,
      statusText || `الرسائل المفحوصة: ${totals.scanned}${limitText}`,
      stageText || 'فحص رسائل المجموعة',
    );
  };

  while (!state.pauseRequested && (maxMessages === 0 || counts.scanned < maxMessages)) {
    const control = await runWithBoundedRetry(
      () => api(`/api/jobs/${jobId}`),
      { maxAttempts: 3 },
    );
    if (control.job.pause_requested || control.job.status === 'paused' || control.job.status === 'cancelled') {
      state.pauseRequested = true;
      break;
    }
    const pageLimit = getTelegramScanPageLimit(maxMessages, counts.scanned);
    if (pageLimit === 0) break;
    const params = { limit: pageLimit };
    if (cursor > 0) params.maxId = cursor;
    publishProgress('طلب دفعة الرسائل من Telegram');
    const telegramFetchStartedAt = now();
    const page = await runWithBoundedRetry(
      () => state.client.getMessages(entity, params),
      { maxAttempts: 3 },
    );
    const messages = Array.from(page || []).filter((message) => message && Number(message.id) > 0)
      .sort((a, b) => Number(b.id) - Number(a.id));
    publishProgress(`استُلمت دفعة Telegram خلال ${((now() - telegramFetchStartedAt) / 1000).toFixed(1)} ث`);
    if (!messages.length) break;

    let lowestProcessedId = null;
    let lowestProcessedDate = null;
    const pendingAssets = [];
    for (const message of messages) {
      if (state.pauseRequested) break;
      const messageDate = message.date instanceof Date ? message.date : new Date(message.date);
      if (requestedSince && messageDate < requestedSince) { reachedBoundary = true; break; }
      counts.scanned += 1;
      const imageMime = messageImageMime(message);
      if (imageMime) {
        counts.images += 1;
        publishProgress('تم اكتشاف صورة؛ بدء تجهيزها للتحليل');
        const outcome = await processTelegramImage(message, chat, job.analysis_depth || 'deep', (event) => {
          publishProgress(event.message || event.stage || 'تحليل الصورة');
        });
        if (outcome.kind === 'indexed') pendingAssets.push(outcome);
        else counts.skipped += 1;
      } else {
        publishProgress('فحص رسالة لا تحتوي على صورة');
      }
      lowestProcessedId = lowestProcessedId === null ? Number(message.id) : Math.min(lowestProcessedId, Number(message.id));
      lowestProcessedDate = messageDate.toISOString();
      publishProgress('اكتمل فحص الرسالة');
      if (maxMessages !== 0 && counts.scanned >= maxMessages) break;
    }

    // Persist the embedding rows and previews after each bounded ten-message page.
    if (pendingAssets.length) {
      publishProgress(`حفظ متجهات ${pendingAssets.length} صورة في قاعدة البيانات`);
      const ingestStartedAt = now();
      const ingestResult = await api('/api/assets/ingest-batch', {
        method: 'POST',
        body: { assets: pendingAssets.map((item) => item.assetPayload) },
      });
      publishProgress(`اكتمل حفظ المتجهات خلال ${((now() - ingestStartedAt) / 1000).toFixed(1)} ث`);
      if (!Array.isArray(ingestResult.asset_ids) || ingestResult.asset_ids.length !== pendingAssets.length) {
        throw new Error('لم تُرجع قاعدة البيانات معرفات كل الصور المفهرسة');
      }
      for (let offset = 0; offset < pendingAssets.length; offset += 4) {
        const chunk = pendingAssets.slice(offset, offset + 4);
        publishProgress(`رفع معاينات الصور ${Math.min(offset + chunk.length, pendingAssets.length)} / ${pendingAssets.length}`);
        const previewStartedAt = now();
        await Promise.all(chunk.map(async (item, index) => {
          const assetId = ingestResult.asset_ids[offset + index];
          const form = new FormData();
          form.append('file', item.thumbnailRecord.blob, 'preview.jpg');
          await api(`/api/assets/${assetId}/preview`, { method: 'PUT', body: form });
          await localStore.putThumbnail(item.assetKey, item.thumbnailRecord);
        }));
        publishProgress(`اكتمل رفع المعاينات خلال ${((now() - previewStartedAt) / 1000).toFixed(1)} ث`);
      }
      counts.indexed += pendingAssets.length;
    }

    if (lowestProcessedId !== null) {
      cursor = lowestProcessedId;
      lastDate = lowestProcessedDate;
      publishProgress('حفظ نقطة الاستئناف');
      const checkpointStartedAt = now();
      await checkpoint(jobId, chat, {
        last_message_id: cursor,
        last_message_date: lastDate,
        scanned_count: counts.scanned, image_count: counts.images,
        indexed_count: counts.indexed, skipped_count: counts.skipped,
        status: state.pauseRequested ? 'paused' : 'running',
      });
      publishProgress(`حُفظت الدفعة ونقطة الاستئناف خلال ${((now() - checkpointStartedAt) / 1000).toFixed(1)} ث`);
    }
    if (state.pauseRequested || reachedBoundary || messages.length < pageLimit || (maxMessages !== 0 && counts.scanned >= maxMessages)) break;
  }
  return { counts, paused: state.pauseRequested, completed: !state.pauseRequested, cursor, lastDate };
}

async function scanJob(jobId) {
  if (state.workerBusy || state.referenceAnalysisRunning || state.referencePollBusy) {
    throw new Error('اللابتوب ينفّذ عملية تحليل أخرى بالفعل.');
  }
  if (!state.client || !(await state.client.checkAuthorization())) {
    const error = new Error('جلسة Telegram غير متصلة. أعد الاتصال أولًا.');
    error.code = 'TELEGRAM_AUTH_REQUIRED';
    throw error;
  }
  state.workerBusy = true;
  let jobResult;
  try {
    jobResult = await runWithBoundedRetry(
      () => api(`/api/jobs/${jobId}`),
      { maxAttempts: 3 },
    );
  } catch (error) {
    state.workerBusy = false;
    throw error;
  }
  const job = jobResult.job;
  const checkpointByChat = new Map(job.chats.map((item) => [String(item.chat_id), item]));
  const chats = job.selected_chat_ids.map((id) => state.dialogs.find((item) => item.id === String(id)) || { id: String(id), title: `Chat ${id}` });
  state.pauseRequested = state.hostStopping;
  $('start-scan').disabled = true;
  $('pause-scan').disabled = false;
  $('resume-scan').classList.add('hidden');
  $('scan-progress').classList.remove('hidden');
  $('scan-label').textContent = 'الفحص يعمل — سيتم الحفظ بعد كل دفعة';
  const aggregate = { scanned: 0, images: 0, indexed: 0, skipped: 0 };
  try {
    for (let index = 0; index < chats.length; index++) {
      const chat = chats[index];
      const existing = checkpointByChat.get(chat.id);
      let perChat;
      if (existing?.status === 'completed') {
        perChat = {
          scanned: Number(existing.scanned_count || 0), images: Number(existing.image_count || 0),
          indexed: Number(existing.indexed_count || 0), skipped: Number(existing.skipped_count || 0),
        };
      } else {
        const response = await scanOneChat(jobId, chat, existing, job, { completedCounts: aggregate, totalChats: chats.length });
        perChat = response.counts;
        if (response.paused) {
          Object.keys(aggregate).forEach((key) => { aggregate[key] += perChat[key]; });
          $('scan-label').textContent = 'توقف مؤقتًا — نقطة الاستئناف محفوظة';
          await api(`/api/jobs/${jobId}/status`, { method: 'PATCH', body: { status: 'paused' } });
          await localStore.putState('active-job', jobId);
          updateScanProgress(aggregate, chat.title, getTelegramScanProgressPercent({ completedMessages: aggregate.scanned, maxMessages: Number(job.max_messages || 0), totalChats: chats.length }) ?? Math.round(index / chats.length * 100));
          $('resume-scan').classList.remove('hidden');
          return;
        }
        await checkpoint(jobId, chat, {
          last_message_id: response.cursor || null,
          last_message_date: response.lastDate || null,
          scanned_count: perChat.scanned, image_count: perChat.images,
          indexed_count: perChat.indexed, skipped_count: perChat.skipped,
          status: 'completed',
        });
      }
      Object.keys(aggregate).forEach((key) => { aggregate[key] += perChat[key]; });
      updateScanProgress(aggregate, chat.title, getTelegramScanProgressPercent({ completedMessages: aggregate.scanned, maxMessages: Number(job.max_messages || 0), totalChats: chats.length }) ?? Math.round((index + 1) / chats.length * 100), `الرسائل المفحوصة: ${aggregate.scanned}`, 'اكتملت المجموعة الحالية');
      await localStore.putState('scan-totals', aggregate);
    }
    await api(`/api/jobs/${jobId}/status`, { method: 'PATCH', body: { status: 'completed' } });
    await localStore.deleteState('active-job');
    $('scan-label').textContent = 'اكتمل الفحص';
    $('scan-percent').textContent = '100%';
    $('scan-bar').style.width = '100%';
    notify(`اكتمل الفحص. تمت فهرسة ${aggregate.indexed} صورة.`, 'success');
  } catch (error) {
    state.pauseRequested = true;
    const failureClass = classifyTelegramScanFailure(error);
    const targetStatus = failureClass === 'permanent' ? 'failed' : 'paused';
    let statusSaved = false;
    try {
      await api(`/api/jobs/${jobId}/status`, {
        method: 'PATCH',
        body: { status: targetStatus },
      });
      statusSaved = true;
    } catch (statusError) {
      console.warn('Could not persist scan failure state', statusError);
    }

    if (targetStatus === 'failed' && statusSaved) {
      await localStore.deleteState('active-job');
      $('scan-label').textContent = 'فشلت المهمة بسبب خطأ دائم؛ أصلح السبب وأنشئ مهمة جديدة';
      $('resume-scan').classList.add('hidden');
    } else {
      await localStore.putState('active-job', jobId);
      $('scan-label').textContent = statusSaved
        ? 'توقف مؤقتًا بسبب انقطاع أو خطأ غير مصنف — نقطة الاستئناف محفوظة'
        : 'تعذر تثبيت حالة المهمة؛ احتفظ التطبيق بنقطة الاستئناف لإعادة المحاولة يدويًا';
      $('resume-scan').classList.remove('hidden');
    }
    notify(error.message || 'توقف الفحص بسبب خطأ', 'error');
  } finally {
    state.workerBusy = false;
    state.activeJobId = null;
    state.pauseRequested = false;
    $('start-scan').disabled = state.selectedChats.size === 0;
    $('pause-scan').disabled = true;
  }
}

async function startFullDeepReindex() {
  if (state.workerBusy || state.referenceAnalysisRunning || state.referencePollBusy) {
    return notify('أوقف عملية التحليل الحالية قبل إعادة بناء الفهرس.', 'error');
  }
  if (!state.selectedChats.size) {
    return notify('حدد مجموعات Telegram التي تريد إعادة فهرستها أولًا.', 'error');
  }
  if (!state.client || !(await state.client.checkAuthorization())) {
    return notify('أعد اتصال Telegram على هذا اللابتوب قبل إعادة الفهرسة.', 'error');
  }
  state.modaReady = state.modaAvailable ? await checkModaModel() : false;
  if (!state.modaReady) {
    return notify('لا يمكن إعادة بناء فهرس MODA: استورد نموذج MODA وتأكد من جاهزيته على هذا الجهاز أولًا.', 'error');
  }
  const confirmed = window.confirm(
    'سيعاد فحص كل الرسائل المتاحة في المجموعات المحددة من الأحدث إلى الأقدم، مع FashionCLIP وMODA وFlorence-2 وSigLIP، ثم ستعاد معالجة كل الصور المرجعية لضمان توافق متجه الاستعلام مع النموذج. قد تستغرق العملية وقتًا طويلًا. صور Telegram الأصلية تبقى على الجهاز؛ يُرسل الفهرس والمتجهات والمعاينات المصغرة فقط. هل تبدأ؟',
  );
  if (!confirmed) return;
  $('scan-analysis-depth').value = 'deep';
  $('scan-limit').value = '0';
  $('scan-since').value = '';
  await startNewScan();
  // A full corpus rebuild must update query/reference vectors as well as Telegram candidates.
  let referencesQueued = 0;
  for (const item of state.references.slice()) {
    try {
      await api('/api/references/' + encodeURIComponent(item.id) + '/analysis', {
        method: 'PATCH', body: { status: 'pending', error: null },
      });
      item.analysis_status = 'pending';
      item.analysis_error = null;
      referencesQueued += 1;
    } catch (error) {
      notify('تعذر تجهيز الصورة المرجعية ' + (item.name || item.id) + ' لإعادة التحليل: ' + error.message, 'error');
    }
  }
  renderReferences();
  if (referencesQueued) await analyzeReferences();
}

async function startNewScan() {
  const selected = Array.from(state.selectedChats).map(Number);
  if (!selected.length) return notify('حدد مجموعة واحدة على الأقل.', 'error');
  const analysisDepth = $('scan-analysis-depth').value;
  if (!isMobileAnalysisDevice() && analysisDepth === 'deep') {
    state.modaReady = state.modaAvailable ? await checkModaModel() : false;
    state.safetyReady = state.safetyAvailable ? await checkImageSafetyModel() : false;
    if (state.modaAvailable && !state.modaReady) {
      notify('تعذر تحميل MODA من التخزين المحلي؛ سيستمر الفحص دون متجه MODA.', 'error');
    }
  } else if (analysisDepth === 'fast') {
    state.modaReady = false;
    state.safetyReady = false;
  }
  const requestedSince = $('scan-since').value ? new Date(`${$('scan-since').value}T00:00:00`).toISOString() : null;
  const response = await api('/api/jobs', {
    method: 'POST',
    body: {
      title: `Telegram Visual Search · ${new Date().toLocaleString('ar-EG')}`,
      search_mode: $('search-mode').value,
      selected_chat_ids: selected,
      requested_since: requestedSince,
      top_k: Number($('result-limit').value),
      max_messages: Number($('scan-limit').value),
      analysis_depth: analysisDepth,
    },
  });
  state.activeJobId = response.job_id;
  await localStore.putState('active-job', response.job_id);
  if (isMobileAnalysisDevice()) {
    $('scan-progress').classList.remove('hidden');
    $('scan-label').textContent = 'المهمة في قائمة انتظار اللابتوب';
    $('resume-scan').classList.remove('hidden');
    notify('تم إرسال المهمة إلى اللابتوب. سيبدأ التحليل عندما يكون جهاز المعالجة متصلًا.', 'success');
    monitorQueuedJob(response.job_id).catch((error) => console.warn('Job monitor stopped', error));
    return;
  }
  await scanJob(response.job_id);
}

async function resumeSavedJob() {
  const jobId = await localStore.getState('active-job');
  if (!jobId) return notify('لا توجد مهمة محفوظة للاستئناف.', 'error');
  const data = await runWithBoundedRetry(
    () => api(`/api/jobs/${jobId}`),
    { maxAttempts: 3 },
  );
  state.activeJobId = jobId;
  state.selectedChats = new Set(data.job.selected_chat_ids.map(String));
  renderChats();
  if (data.job.status === 'completed') {
    await localStore.deleteState('active-job');
    state.activeJobId = null;
    return notify('المهمة محفوظة بالفعل بحالة مكتملة.', 'success');
  }
  if (isMobileAnalysisDevice()) {
    if (data.job.status === 'paused') {
      await api(`/api/jobs/${jobId}/status`, { method: 'PATCH', body: { status: 'queued' } });
      $('scan-label').textContent = 'تمت إعادة المهمة إلى قائمة انتظار اللابتوب';
      notify('تم إرسال طلب الاستئناف إلى اللابتوب.', 'success');
    } else if (data.job.status === 'running') {
      $('scan-label').textContent = data.job.pause_requested
        ? 'الإيقاف قيد التنفيذ على اللابتوب'
        : 'المهمة تعمل بالفعل على اللابتوب';
    } else if (data.job.status !== 'queued') {
      return notify('هذه المهمة لا يمكن استئنافها. أنشئ مهمة جديدة.', 'error');
    }
    monitorQueuedJob(jobId).catch((error) => console.warn('Job monitor stopped', error));
    return;
  }
  if (data.job.status === 'paused') {
    await api(`/api/jobs/${jobId}/status`, { method: 'PATCH', body: { status: 'queued' } });
  }
  if (data.job.analysis_depth === 'deep') {
    state.modaReady = state.modaAvailable ? await checkModaModel() : false;
    state.safetyReady = state.safetyAvailable ? await checkImageSafetyModel() : false;
  } else {
    state.modaReady = false;
    state.safetyReady = false;
  }
  await scanJob(jobId);
}

  return {
    messageImageMime,
    makeMessageLink,
    downloadMessageBlob,
    updateScanProgress,
    checkpoint,
    processTelegramImage,
    scanOneChat,
    scanJob,
    startFullDeepReindex,
    startNewScan,
    resumeSavedJob,
  };
}
