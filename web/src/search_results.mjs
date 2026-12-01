import { MODA_MODEL_KEY } from './moda_contract.mjs';
import { isFreshThumbnailCache, buildVersionedPreviewUrl } from './result_thumbnail_cache.mjs';
import { collapseExactDuplicateReviewCandidates, shuffleReviewCandidates } from './blind_review.mjs';

/** Search, blind evaluation, result rendering, feedback, and deep inspection. */
export function createSearchResultsController(dependencies) {
  const {
    state, $, api, notify, busy, localStore, referenceHasModel, showTab,
    isMobileAnalysisDevice, messageImageMime, downloadMessageBlob,
    checkModaModel, checkImageSafetyModel, analyzeFashionImage,
    embedFashionImage, embedModaImage, analyzeImageSafety, makeThumbnail, sha256,
  } = dependencies;

function formatModelIndexCoverage(modelKey, coverage) {
  if (!coverage) return 'تغطية فهرس النموذج غير متاحة';
  const label = modelKey === MODA_MODEL_KEY ? 'MODA' : 'FashionCLIP';
  const indexed = Number(coverage.global_indexed_assets || 0);
  const total = Number(coverage.candidate_asset_count || 0);
  const percent = Number(coverage.global_coverage_percent || 0).toFixed(1);
  const attributes = Number(coverage.deep_attribute_coverage_percent || 0).toFixed(1);
  const newest = coverage.newest_message_date
    ? new Date(coverage.newest_message_date).toLocaleDateString('ar-EG')
    : 'غير معروف';
  const partial = total > indexed ? ' · الفهرس جزئي؛ توجد صور لم تُفهرس بهذا النموذج' : '';
  return `${label}: ${indexed}/${total} صورة (${percent}%) · تغطية السمات العميقة ${attributes}% · أحدث صورة مفهرسة ${newest}${partial}`;
}

async function runSearch() {
  state.blindReviewMode = false;
  state.reviewSessionPayload = null;
  state.reviewSessionId = null;
  $('blind-review-start').disabled = true;
  $('blind-review-start').textContent = 'بدء المراجعة البشرية المعماة';
  const reference = state.references.find((item) => item.id === $('query-reference').value);
  const modelKey = $('search-model').value;
  if (!referenceHasModel(reference, modelKey)) {
    return notify('الصورة المرجعية لا تحتوي على متجهات للنموذج المحدد. حلّل الصورة على اللابتوب أو اختر مرجعًا آخر.', 'error');
  }
  const button = $('run-search');
  busy(button, true, 'جارٍ البحث البصري…');
  try {
    const selectedChatIds = Array.from(state.selectedChats).map(Number);
    const [response, coverageResponse] = await Promise.all([
      api(`/api/references/${encodeURIComponent(reference.id)}/search`, {
        method: 'POST',
        body: {
          model_key: modelKey,
          selected_chat_ids: selectedChatIds,
          search_mode: $('search-mode').value,
          top_k: Number($('result-limit').value),
          min_score: Number($('min-ranking-score').value || 0),
        },
      }),
      api(`/api/references/${encodeURIComponent(reference.id)}/coverage`, {
        method: 'POST',
        body: { selected_chat_ids: selectedChatIds },
      }).catch(() => null),
    ]);
    const modelCoverage = coverageResponse?.models?.find((model) => model.model_key === modelKey)?.coverage || null;
    state.comparisonMode = false;
    state.results = response.items || [];
    state.currentMode = response.mode;
    $('results-model-badge').textContent = modelKey === 'moda_fashion_distilled_512d_v1'
      ? 'MODA Fashion Distilled 512D' : 'FashionCLIP 512D';
    state.searchDiagnostics = { ...(response.diagnostics || {}), index_coverage: modelCoverage };
    const scope = response.scope === 'all_indexed_chats'
      ? 'كل المجموعات المفهرسة'
      : `${state.selectedChats.size} مجموعة محددة`;
    const diagnostics = response.diagnostics || {};
    const filterSummary = diagnostics.filter_applied
      ? `اجتاز شرط النمط ${diagnostics.eligible_count} من ${diagnostics.candidate_count} مرشحًا`
      : `تطابق بصري من ${diagnostics.candidate_count} مرشحًا`;
    $('results-meta').textContent = `${response.count} نتيجة · ${filterSummary} · ${scope} · ${formatModelIndexCoverage(modelKey, modelCoverage)} · ${response.model_key} · الدرجة إشارة ترتيب وليست احتمالًا.`;
    await renderResults(reference);
    showTab('results');
  } catch (error) {
    notify(error.message || 'فشل البحث', 'error');
  } finally { busy(button, false); }
}

async function restoreBlindReviewSession() {
  const saved = await localStore.getState('blind-review-session');
  if (!saved?.session_id) return false;
  try {
    const response = await api('/api/evaluation/sessions/' + encodeURIComponent(saved.session_id));
    if (!response.ok || !response.review_candidate_items?.length) {
      throw new Error('جلسة المراجعة لا تحتوي على مرشحين قابلين للاستعادة.');
    }
    state.reviewSessionId = response.session_id;
    state.reviewPoolSha256 = response.candidate_pool_sha256;
    state.reviewCandidates = response.review_candidate_items;
    state.blindReviewOrder = response.review_candidate_order_ids.map(Number);
    state.blindReviewedCandidateIds = new Set((response.reviewed_candidate_asset_ids || []).map(Number));
    state.currentMode = response.search_mode;
    state.blindReviewMode = true;
    state.reviewSessionPayload = {
      reference_key: response.reference_key,
      query_family_id: response.query_family_id,
      search_mode: response.search_mode,
      min_score_threshold: response.min_score_threshold,
    };
    $('query-reference').value = response.reference_key;
    $('search-mode').value = response.search_mode;
    $('min-ranking-score').value = String(response.min_score_threshold ?? 0);
    const reference = state.references.find((item) => item.id === response.reference_key);
    if (!reference) throw new Error('الصورة المرجعية المرتبطة بالجلسة لم تعد موجودة.');
    const imageResponse = await fetch(
      '/api/references/' + encodeURIComponent(response.reference_key) + '/image',
      { credentials: 'same-origin', cache: 'no-store' },
    );
    if (!imageResponse.ok) throw new Error('تعذر استعادة الصورة المرجعية لجلسة المراجعة.');
    if (state.blindReferenceObjectUrl) URL.revokeObjectURL(state.blindReferenceObjectUrl);
    state.blindReferenceObjectUrl = URL.createObjectURL(await imageResponse.blob());
    $('blind-review-start').disabled = false;
    $('blind-review-start').textContent = 'إنهاء المراجعة المعماة';
    $('results-model-badge').textContent = 'مراجعة بشرية معماة';
    $('results-meta').textContent =
      'استُعيدت جلسة المراجعة · ' + state.blindReviewedCandidateIds.size + '/'
      + state.blindReviewOrder.length + ' تقييمات محفوظة · ترتيب العرض الأصلي محفوظ.';
    await renderResults(reference);
    showTab('results');
    return true;
  } catch (error) {
    console.warn('Could not restore blind review session', error);
    notify(error.message || 'تعذر استعادة جلسة المراجعة المعماة.', 'error');
    return false;
  }
}

async function toggleBlindReview() {
  const button = $('blind-review-start');
  if (state.blindReviewMode) {
    state.blindReviewMode = false;
    button.textContent = 'استكمال المراجعة البشرية المعماة';
    const complete = state.blindReviewedCandidateIds.size === state.blindReviewOrder.length;
    if (complete) {
      await localStore.deleteState('blind-review-session');
      state.reviewSessionPayload = null;
      button.disabled = true;
      button.textContent = 'اكتملت المراجعة';
      notify('اكتملت المراجعة. الأحكام محفوظة وأصبحت الجلسة مؤهلة للتصدير.', 'success');
    } else {
      notify('أوقفت العرض مؤقتًا. الجلسة وترتيب المرشحين والأحكام السابقة محفوظة ويمكن استكمالها بعد إعادة فتح التطبيق.');
    }
    const reference = state.references.find((entry) => entry.id === $('query-reference').value);
    if (reference) await renderResults(reference);
    return;
  }
  if (state.reviewSessionId) {
    const saved = await localStore.getState('blind-review-session');
    if (saved?.session_id) {
      const restored = await restoreBlindReviewSession();
      if (restored) return;
    }
  }
  if (!state.reviewSessionPayload || !state.reviewCandidates.length) {
    return notify('نفّذ مقارنة FashionCLIP وMODA أولًا، وتأكد من توفر متجهات المرجع للنموذجين.', 'error');
  }
  busy(button, true, 'إنشاء جلسة المراجعة…');
  try {
    const order = shuffleReviewCandidates(
      state.reviewCandidates.map((item) => Number(item.asset_id)),
    );
    state.reviewSessionPayload.review_candidate_order_ids = order;
    const session = await api('/api/evaluation/sessions', {
      method: 'POST',
      body: state.reviewSessionPayload,
    });
    state.reviewSessionId = session.session_id;
    state.reviewPoolSha256 = session.candidate_pool_sha256;
    state.blindReviewOrder = order;
    state.blindReviewedCandidateIds = new Set();
    await localStore.putState('blind-review-session', {
      session_id: session.session_id,
      reference_key: state.reviewSessionPayload.reference_key,
      saved_at: new Date().toISOString(),
    });
    const reviewReferenceKey = encodeURIComponent(state.reviewSessionPayload.reference_key);
    const referenceResponse = await fetch(
      '/api/references/' + reviewReferenceKey + '/image',
      { credentials: 'same-origin', cache: 'no-store' },
    );
    if (!referenceResponse.ok) throw new Error('تعذر تحميل صورة المرجع لعرض المراجعة المعماة.');
    if (state.blindReferenceObjectUrl) URL.revokeObjectURL(state.blindReferenceObjectUrl);
    state.blindReferenceObjectUrl = URL.createObjectURL(await referenceResponse.blob());
    state.currentMode = state.reviewSessionPayload.search_mode;
    state.blindReviewMode = true;
    button.textContent = 'إنهاء المراجعة المعماة';
    $('results-model-badge').textContent = 'مراجعة بشرية معماة';
    $('results-meta').textContent =
      'مراجعة معماة بدأت · ' + session.candidate_count + ' مرشحًا · قيّم جميع المرشحين حتى تُحتسب الجلسة.';
    const reference = state.references.find((entry) => entry.id === state.reviewSessionPayload.reference_key);
    if (reference) await renderResults(reference);
  } catch (error) {
    notify(error.message || 'تعذر إنشاء جلسة المراجعة المعماة', 'error');
  } finally {
    busy(button, false);
  }
}

async function runCompareSearch() {
  if (await localStore.getState('blind-review-session')) {
    return notify('لديك جلسة مراجعة معماة غير مكتملة. استكملها أو أنهِها قبل بدء مقارنة جديدة.', 'error');
  }
  const reference = state.references.find((item) => item.id === $('query-reference').value);
  if (!reference) return notify('اختر صورة مرجعية أولًا.', 'error');
  const button = $('run-compare');
  busy(button, true, 'مقارنة FashionCLIP وMODA…');
  state.blindReviewMode = false;
  state.reviewSessionId = null;
  state.reviewPoolSha256 = null;
  state.reviewSessionPayload = null;
  state.blindReviewedCandidateIds = new Set();
  $('blind-review-start').disabled = true;
  $('blind-review-start').textContent = 'بدء المراجعة البشرية المعماة';
  try {
    const selectedChatIds = Array.from(state.selectedChats).map(Number);
    const [response, coverageResponse] = await Promise.all([
      api('/api/references/' + encodeURIComponent(reference.id) + '/compare', {
        method: 'POST',
        body: {
          selected_chat_ids: selectedChatIds,
          search_mode: $('search-mode').value,
          top_k: Number($('result-limit').value),
          min_score: Number($('min-ranking-score').value || 0),
        },
      }),
      api('/api/references/' + encodeURIComponent(reference.id) + '/coverage', {
        method: 'POST',
        body: { selected_chat_ids: selectedChatIds },
      }).catch(() => null),
    ]);
    const coverageByModel = new Map((coverageResponse?.models || []).map((model) => [model.model_key, model.coverage]));
    state.currentMode = $('search-mode').value;
    const byModelKey = new Map((response.models || []).map((model) => [model.model_key, model]));
    const reviewFamilies = collapseExactDuplicateReviewCandidates(response.review_candidate_items || []);
    state.reviewCandidates = reviewFamilies.items;
    const fashionclip = byModelKey.get('fashionclip2_vision_512_v1');
    const moda = byModelKey.get('moda_fashion_distilled_512d_v1');
    state.comparisonMode = true;
    $('results-model-badge').textContent = 'مقارنة FashionCLIP + MODA';
    state.searchDiagnostics = (response.models || []).map((model) => ({
      label: model.label,
      diagnostics: { ...(model.diagnostics || {}), index_coverage: coverageByModel.get(model.model_key) || null },
    }));
    state.results = [];
    const lines = [];
    for (const model of response.models || []) {
      if (!model.available) {
        lines.push(model.label + ': المتجه المرجعي غير مفهرس');
        continue;
      }
      const diagnostics = model.diagnostics || {};
      lines.push(model.label + ': ' + model.count + ' نتيجة (' + (diagnostics.eligible_count ?? model.count)
        + '/' + (diagnostics.candidate_count ?? '?') + ' اجتازوا النمط) · '
        + formatModelIndexCoverage(model.model_key, coverageByModel.get(model.model_key) || null));
      state.results.push(...(model.items || []).map((item) => ({
        ...item,
        comparison_model_key: model.model_key,
        comparison_model_label: model.label,
      })));
    }
    if (fashionclip?.available && moda?.available && state.reviewCandidates.length) {
      const candidateIds = state.reviewCandidates.map((item) => Number(item.asset_id)).sort((left, right) => left - right);
      state.reviewSessionPayload = {
        reference_key: reference.id,
        query_family_id: reference.sha256
          ? `sha256:${String(reference.sha256).toLowerCase()}`
          : `reference:${reference.id}`,
        search_mode: $('search-mode').value,
        min_score_threshold: Number($('min-ranking-score').value || 0),
        candidate_pool_candidate_ids: candidateIds,
        fashionclip_retrieved_candidate_ids: reviewFamilies.remapIds(fashionclip.retrieved_candidate_asset_ids || []),
        moda_retrieved_candidate_ids: reviewFamilies.remapIds(moda.retrieved_candidate_asset_ids || []),
        fashionclip_ranked_candidate_ids: reviewFamilies.remapIds(fashionclip.ranked_candidate_ids || []),
        moda_ranked_candidate_ids: reviewFamilies.remapIds(moda.ranked_candidate_ids || []),
        fashionclip_model_revision: fashionclip.model_revision,
        fashionclip_preprocessing_key: fashionclip.preprocessing_key,
        moda_model_revision: moda.model_revision,
        moda_preprocessing_key: moda.preprocessing_key,
      };
      $('blind-review-start').disabled = false;
      $('blind-review-start').textContent = 'بدء المراجعة البشرية المعماة';
    }
    const scope = response.scope === 'all_indexed_chats'
      ? 'كل المجموعات المفهرسة'
      : state.selectedChats.size + ' مجموعة محددة';
    $('results-meta').textContent = 'مقارنة على نفس الصورة والنطاق · ' + scope + ' · ' + lines.join(' | ');
    await renderResults(reference);
    showTab('results');
  } catch (error) {
    notify(error.message || 'فشلت مقارنة محركي البحث', 'error');
  } finally {
    busy(button, false);
  }
}

function appendText(parent, tag, text, className = '') {
  const element = document.createElement(tag);
  element.textContent = text ?? '';
  if (className) element.className = className;
  parent.append(element);
  return element;
}

function renderAnalysisDetails(parent, analysis) {
  if (!analysis) return;
  const safety = analysis.safety_analysis || analysis.attributes?.safety_analysis;
  const audience = analysis.attributes?.target_audience_analysis;
  if (!analysis.detailed_description && !analysis.caption && !safety && !audience) return;
  const details = document.createElement('details');
  details.className = 'analysis-details';
  const summary = document.createElement('summary');
  summary.textContent = 'الوصف والتحليل البصري التفصيلي';
  details.append(summary);
  if (analysis.detailed_description || analysis.caption) {
    const body = document.createElement('pre');
    body.textContent = analysis.detailed_description || analysis.caption;
    details.append(body);
  }
  if (audience) {
    const line = document.createElement('p');
    line.textContent = 'الفئة المستهدفة للملابس: ' + (audience.category || 'unknown')
      + ' · هذه فئة المنتج وليست تحديدًا لهوية الشخص في الصورة.';
    details.append(line);
  }
  if (safety) {
    const line = document.createElement('p');
    line.textContent = 'تصنيف سلامة الصورة: ' + safety.classification
      + ' · NSFL ' + Number(safety.scores?.NSFL ?? 0).toFixed(3)
      + ' · NSFW ' + Number(safety.scores?.NSFW ?? 0).toFixed(3)
      + ' · SFW ' + Number(safety.scores?.SFW ?? 0).toFixed(3)
      + (safety.manual_review_suggested ? ' · يحتاج مراجعة بشرية' : '');
    details.append(line);
  }
  const scores = analysis.attributes?.attribute_scores || {};
  for (const [key, title] of Object.entries({ categories: 'الفئات', colors: 'الألوان', fit_and_cut: 'القَصّة والـFit', lengths_and_sleeves: 'الطول والأكمام', neckline_and_construction: 'الرقبة والتفاصيل', fabric_appearance: 'مظهر الخامة', patterns: 'النقشات' })) {
    const entries = (scores[key] || []).slice(0, 4);
    if (!entries.length) continue;
    const line = document.createElement('p');
    line.textContent = `${title}: ${entries.map((entry) => `${entry.label} (${Number(entry.score).toFixed(2)})`).join('، ')}`;
    details.append(line);
  }
  parent.append(details);
}

async function renderResults(reference) {
  const target = $('results-grid');
  target.replaceChildren();
  const blind = state.blindReviewMode;
  const orderedBlindItems = blind
    ? state.blindReviewOrder.map((assetId, order) => ({
        item: state.reviewCandidates.find((candidate) => Number(candidate.asset_id) === Number(assetId)),
        order,
      })).filter(({ item }) => item && !state.blindReviewedCandidateIds.has(Number(item.asset_id)))
    : [];
  const renderItems = blind ? orderedBlindItems : state.results.map((item, order) => ({ item, order }));
  if (!renderItems.length) {
    const empty = document.createElement('p');
    empty.className = 'empty-state';
    if (blind && state.blindReviewOrder.length
        && state.blindReviewedCandidateIds.size === state.blindReviewOrder.length) {
      empty.textContent = 'اكتملت المراجعة البشرية لكل المرشحين. هذه الجلسة أصبحت مؤهلة للتصدير إلى مجموعة التقييم.';
    } else {
      const diagnostic = Array.isArray(state.searchDiagnostics)
        ? state.searchDiagnostics.find((item) => item.diagnostics?.message_ar)?.diagnostics?.message_ar
        : state.searchDiagnostics?.message_ar;
      empty.textContent = diagnostic || 'لا توجد نتائج اجتازت نمط البحث الحالي. راجع اكتمال بيانات الملابس أو وسّع نطاق الفهرس.';
    }
    target.append(empty);
    return;
  }
  if (blind) {
    const referencePanel = document.createElement('section');
    referencePanel.className = 'card inset blind-reference-panel';
    appendText(referencePanel, 'h3', 'الصورة المرجعية');
    if (state.blindReferenceObjectUrl) {
      const referenceImage = document.createElement('img');
      referenceImage.src = state.blindReferenceObjectUrl;
      referenceImage.alt = 'Reference image for blind visual-search review';
      referenceImage.className = 'blind-reference-image';
      referenceImage.loading = 'eager';
      referencePanel.append(referenceImage);
    }
    appendText(referencePanel, 'p', 'قيّم كل مرشح مقارنة بهذه الصورة. ترتيب المرشحين عشوائي، ولا تظهر أسماء النماذج أو درجاتها.');
    target.append(referencePanel);
    const progress = appendText(
      target, 'p',
      `مراجعة معماة · ${state.blindReviewedCandidateIds.size}/${state.blindReviewOrder.length} تم تقييمهم · ترتيب الصور عشوائي ولا يعرض ترتيب أو درجات أي نموذج.`,
      'fine-print',
    );
  }
  let lastComparisonModel = null;
  for (const { item, order } of renderItems) {
    if (!blind && item.comparison_model_key && item.comparison_model_key !== lastComparisonModel) {
      lastComparisonModel = item.comparison_model_key;
      appendText(target, 'h3', item.comparison_model_label, 'results-group-title');
    }
    const card = document.createElement('article');
    card.className = 'result-card';
    card.dataset.assetKey = item.asset_key;
    const image = document.createElement('img');
    image.alt = blind ? `Blind review candidate ${order + 1}` : `Telegram result ${item.chat_title || ''}`;
    image.loading = 'lazy';
    const thumbnailData = await localStore.getThumbnail(item.asset_key);
    if (isFreshThumbnailCache(thumbnailData, item.sha256)) {
      image.src = URL.createObjectURL(thumbnailData.blob);
    } else {
      if (thumbnailData) await localStore.deleteThumbnail(item.asset_key).catch(() => {});
      image.onerror = () => {
        image.onerror = null;
        image.src = '/static/icon.svg';
      };
      image.src = buildVersionedPreviewUrl(item.asset_id, item.sha256);
    }
    const copy = document.createElement('div');
    copy.className = 'result-copy';
    if (blind) {
      appendText(copy, 'h3', `مرشح ${order + 1}`);
      appendText(copy, 'p', 'قيّم التشابه مع صورة المرجع فقط. لا تظهر هنا أسماء المحركات أو درجات الترتيب.');
    } else {
      appendText(copy, 'h3', item.chat_title || 'Telegram message');
      appendText(copy, 'p', item.message_caption || 'لا يوجد نص مصاحب.');
      appendText(copy, 'p', item.message_date ? new Date(item.message_date).toLocaleString('ar-EG') : `Message ${item.message_id}`);
      renderAnalysisDetails(copy, item.annotation_json);
      appendText(copy, 'span', `Ranking ${Number(item.ranking_score).toFixed(3)}`, 'score');
      const fit = item.score_components || {};
      const fitParts = [
        ['الفئة', fit.attribute_category], ['اللون', fit.attribute_color],
        ['القَصّة', fit.attribute_cut], ['الستايل', fit.attribute_style],
        ['النقشة', fit.attribute_pattern],
      ].filter(([, value]) => Number.isFinite(Number(value)));
      if (fitParts.length) {
        appendText(copy, 'p', 'ملاءمة النمط: ' + fitParts.map(([label, value]) =>
          `${label} ${(Number(value) * 100).toFixed(0)}%`).join(' · '));
      }
      if (Number(item.duplicate_count || 1) > 1) {
        appendText(copy, 'p', `تم تجميع ${item.duplicate_count} نسخ مطابقة بالبايت من صور Telegram.`);
      }
    }
    const actions = document.createElement('div');
    actions.className = 'result-actions';
    if (blind) {
      const relevant = document.createElement('button');
      relevant.className = 'primary';
      relevant.textContent = 'مطابق';
      relevant.addEventListener('click', () => sendFeedback(reference.id, item, 'relevant', order));
      const partial = document.createElement('button');
      partial.className = 'secondary';
      partial.textContent = 'مطابق جزئيًا';
      partial.addEventListener('click', () => sendFeedback(reference.id, item, 'somewhat_relevant', order));
      const irrelevant = document.createElement('button');
      irrelevant.className = 'danger-ghost';
      irrelevant.textContent = 'غير مطابق';
      irrelevant.addEventListener('click', () => sendFeedback(reference.id, item, 'irrelevant', order));
      actions.append(relevant, partial, irrelevant);
    } else {
      const open = document.createElement('a');
      open.href = item.message_url;
      open.target = '_blank';
      open.rel = 'noopener noreferrer';
      open.textContent = 'فتح الرسالة';
      open.className = 'link-button';
      const inspect = document.createElement('button');
      inspect.className = 'secondary';
      inspect.textContent = 'تحليل عميق';
      inspect.disabled = !state.client;
      inspect.title = state.client ? '' : 'التحليل العميق يحتاج اتصال Telegram على هذا الجهاز';
      inspect.addEventListener('click', () => deepInspect(item, reference));
      const relevant = document.createElement('button');
      relevant.className = 'secondary';
      relevant.textContent = 'مطابق';
      relevant.addEventListener('click', () => sendFeedback(reference.id, item, 'relevant'));
      const irrelevant = document.createElement('button');
      irrelevant.className = 'danger-ghost';
      irrelevant.textContent = 'غير مطابق';
      irrelevant.addEventListener('click', () => sendFeedback(reference.id, item, 'irrelevant'));
      actions.append(open);
      if (!isMobileAnalysisDevice()) actions.append(inspect);
      actions.append(relevant, irrelevant);
      for (const source of (item.duplicate_sources || []).slice(1)) {
        if (!source.message_url) continue;
        const extra = document.createElement('a');
        extra.href = source.message_url;
        extra.target = '_blank';
        extra.rel = 'noopener noreferrer';
        extra.className = 'link-button';
        extra.textContent = `رسالة أخرى في ${source.chat_title || 'Telegram'}`;
        actions.append(extra);
      }
    }
    card.append(image, copy, actions);
    target.append(card);
  }
}

async function sendFeedback(referenceKey, item, rating, blindOrder = null) {
  try {
    const body = {
      reference_key: referenceKey,
      candidate_asset_id: item.asset_id,
      rating,
      reason: null,
      search_mode: state.currentMode,
      reviewer_id: 'owner',
    };
    if (state.blindReviewMode) {
      body.review_session_id = state.reviewSessionId;
      body.reviewed_candidate_order = blindOrder;
      body.candidate_pool_sha256 = state.reviewPoolSha256;
    }
    await api('/api/feedback', { method: 'POST', body });
    if (state.blindReviewMode) {
      state.blindReviewedCandidateIds.add(Number(item.asset_id));
      const total = state.blindReviewOrder.length;
      const completed = state.blindReviewedCandidateIds.size;
      $('results-meta').textContent = `مراجعة معماة: ${completed}/${total} مرشحًا تم تقييمهم.`;
      if (completed === total) {
        await localStore.deleteState('blind-review-session');
        state.reviewSessionPayload = null;
        $('blind-review-start').disabled = true;
        $('blind-review-start').textContent = 'اكتملت المراجعة';
        notify('اكتملت مراجعة كل المرشحين. الجلسة أصبحت قابلة للتصدير.', 'success');
      }
      const reference = state.references.find((entry) => entry.id === referenceKey);
      if (reference) await renderResults(reference);
    } else {
      notify(rating === 'relevant' ? 'تم حفظ نتيجة مطابقة.' : 'تم حفظ التقييم البشري.', 'success');
    }
  } catch (error) { notify(error.message, 'error'); }
}

async function deepInspect(item, reference) {
  if (isMobileAnalysisDevice()) {
    return notify('التحليل التفصيلي لصورة النتيجة يتم من اللابتوب فقط.', 'error');
  }
  if (!state.client) return notify('سجّل اتصال Telegram أولًا لتحليل الصورة الأصلية.', 'error');
  try {
    notify(`جارٍ تنزيل الصورة من ${item.chat_title} للتحليل محليًا…`);
    const entity = await state.client.getEntity(Number(item.chat_id));
    const messages = await state.client.getMessages(entity, { ids: Number(item.message_id) });
    const message = messages?.[0];
    if (!message) throw new Error('لم تعد الرسالة متاحة في Telegram');
    const mime = messageImageMime(message);
    if (!mime) throw new Error('الرسالة لم تعد تحتوي على صورة مدعومة');
    const blob = await downloadMessageBlob(message, mime);
    if (!blob) throw new Error('تعذر تنزيل الصورة من Telegram');
    state.modaReady = state.modaAvailable ? await checkModaModel() : false;
    state.safetyReady = state.safetyAvailable ? await checkImageSafetyModel() : false;
    const analysis = await analyzeFashionImage(blob, { deep: true, facets: true, makeCropEmbeddings: true });
    let cached = await localStore.getThumbnail(item.asset_key);
    const globalEmbedding = cached?.globalEmbedding || await embedFashionImage(blob);
    const modaEmbedding = state.modaReady ? await embedModaImage(blob) : (cached?.modaEmbedding || null);
    let safetyAnalysis = null;
    if (state.safetyReady) {
      try { safetyAnalysis = await analyzeImageSafety(blob); }
      catch (error) { console.warn('Image-safety deep inspection failed; keeping analysis results', error); }
    }
    if (safetyAnalysis) analysis.safety_analysis = safetyAnalysis;
    if (!cached?.blob) {
      cached = { ...(cached || {}), blob: await makeThumbnail(blob), globalEmbedding, modaEmbedding, mime_type: mime, byte_size: blob.size, width: analysis.dimensions.width, height: analysis.dimensions.height, sha256: await sha256(blob) };
    }
    const embeddings = [globalEmbedding, ...(modaEmbedding ? [modaEmbedding] : []), ...(analysis.crop_embeddings || [])].map((embedding) => ({
      model_key: embedding.model_key,
      model_revision: embedding.model_revision,
      preprocessing_key: embedding.preprocessing_key,
      embedding_kind: embedding.embedding_kind,
      crop_index: embedding.crop_index ?? -1,
      crop_label: embedding.crop_label ?? null,
      vector: embedding.vector,
      is_l2_normalized: true,
    }));
    await api('/api/assets/ingest', {
      method: 'POST',
      body: {
        source_type: 'telegram_message',
        asset_key: item.asset_key,
        chat_id: Number(item.chat_id),
        message_id: Number(item.message_id),
        chat_title: item.chat_title || '',
        message_date: item.message_date || null,
        message_url: item.message_url,
        message_caption: item.message_caption || '',
        mime_type: cached.mime_type || mime,
        width: cached.width || null,
        height: cached.height || null,
        byte_size: cached.byte_size || blob.size,
        sha256: cached.sha256 || await sha256(blob),
        annotation: analysis,
        attributes: {
          ...(analysis.attributes || {}),
          ...(safetyAnalysis ? { safety_analysis: safetyAnalysis } : {}),
        },
        embeddings,
      },
    });
    item.annotation_json = analysis;
    item.attributes_json = { ...(analysis.attributes || {}), ...(safetyAnalysis ? { safety_analysis: safetyAnalysis } : {}) };
    if (safetyAnalysis) item.safety_analysis = safetyAnalysis;
    await localStore.putThumbnail(item.asset_key, { ...cached, analysis, modaEmbedding, safetyAnalysis });
    const card = Array.from($('results-grid').children).find((node) => node.dataset.assetKey === item.asset_key);
    if (card) {
      const copy = card.querySelector('.result-copy');
      const paragraph = copy?.querySelector('p');
      if (paragraph) paragraph.textContent = analysis.detailed_description || analysis.caption || 'اكتمل التحليل التفصيلي دون وصف نصي.';
      if (copy) {
        copy.querySelector('.analysis-details')?.remove();
        renderAnalysisDetails(copy, analysis);
      }
    }
    notify('اكتمل التحليل التفصيلي وحُفظت السمات. الصورة الأصلية لم تُرفع إلى الخادم.', 'success');
  } catch (error) { notify(error.message || 'فشل التحليل العميق', 'error'); }
}

  return {
    formatModelIndexCoverage,
    runSearch,
    restoreBlindReviewSession,
    toggleBlindReview,
    runCompareSearch,
    appendText,
    renderAnalysisDetails,
    renderResults,
    sendFeedback,
    deepInspect,
  };
}
