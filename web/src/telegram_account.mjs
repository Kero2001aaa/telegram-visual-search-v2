import { getTelegramRuntime, getQrCodeRuntime } from './model_runtime.mjs';
import { bytesToBase64Url, describeTelegramError, formatQrExpiry } from './telegram_diagnostics.mjs';

/** Creates the Telegram connection, authentication and chat-selection controller. */
export function createTelegramAccountController(dependencies) {
  const {
    state, $, api, notify, busy, askUser, localStore, encryptVault,
    persistTelegramVault, setConnection,
  } = dependencies;
  const connectDiag = [];

function diagLog(message) {
  const stamp = new Date().toISOString().slice(11, 19);
  connectDiag.push(`${stamp} ${message}`);
  while (connectDiag.length > 28) connectDiag.shift();
  const button = document.getElementById('qr-button');
  if (!button || !button.parentElement) return;
  let box = document.getElementById('connect-diag');
  if (!box) {
    box = document.createElement('pre');
    box.id = 'connect-diag';
    box.setAttribute('dir', 'ltr');
    box.style.cssText = 'font-size:11px;white-space:pre-wrap;word-break:break-all;opacity:.85;margin:10px 0 0;text-align:left;';
    button.parentElement.append(box);
  }
  box.textContent = connectDiag.join('\n');
}

function installSocketDiagnostics() {
  if (window.__tvsSocketHooked || typeof window.WebSocket !== 'function') return;
  window.__tvsSocketHooked = true;
  const Native = window.WebSocket;
  const Wrapped = function (url, protocols) {
    const host = String(url).replace(/^wss?:\/\//, '').split('/')[0];
    diagLog(`WS open? ${host}`);
    const socket = protocols === undefined ? new Native(url) : new Native(url, protocols);
    socket.addEventListener('open', () => diagLog(`WS opened ${host}`));
    socket.addEventListener('error', () => diagLog(`WS error ${host}`));
    socket.addEventListener('close', (event) => diagLog(`WS closed code=${event.code} ${host}`));
    return socket;
  };
  Wrapped.prototype = Native.prototype;
  for (const key of ['CONNECTING', 'OPEN', 'CLOSING', 'CLOSED']) Wrapped[key] = Native[key];
  window.WebSocket = Wrapped;
}

async function buildClient(apiId, apiHash, session = '') {
  const id = Number(apiId);
  if (!Number.isInteger(id) || id <= 0 || !apiHash || apiHash.length < 20) {
    throw new Error('أدخل Telegram API ID وAPI HASH الصحيحين من my.telegram.org');
  }
  const { TelegramClient, StringSession, DiagnosticWebSocketTransport } = await getTelegramRuntime();
  const client = new TelegramClient(new StringSession(session), id, apiHash, {
    connectionRetries: 5,
    requestRetries: 2,
    timeout: 20,
    transport: new DiagnosticWebSocketTransport(),
    autoReconnect: true,
    reconnectRetries: 5,
  });
  await client.connect();
  return client;
}

async function hydrateTelegramClient(vault) {
  if (!vault?.session || !vault.apiId || !vault.apiHash) return false;
  const client = await buildClient(vault.apiId, vault.apiHash, vault.session);
  const authorized = await client.checkAuthorization();
  if (!authorized) {
    await client.disconnect();
    await encryptVault({ apiId: vault.apiId, apiHash: vault.apiHash, session: '', telegramUser: null });
    throw new Error('جلسة Telegram المحفوظة لم تعد صالحة. أنشئ QR جديدًا.');
  }
  state.client = client;
  state.apiId = vault.apiId;
  state.apiHash = vault.apiHash;
  state.telegramUser = await client.getMe();
  await persistTelegramVault();
  renderConnected();
  await loadDialogs();
  return true;
}

function renderConnected() {
  const user = state.telegramUser;
  const displayName = [user?.firstName, user?.lastName].filter(Boolean).join(' ') || user?.username || 'Telegram متصل';
  $('telegram-setup').classList.add('hidden');
  $('telegram-connected').classList.remove('hidden');
  $('tg-name').textContent = displayName;
  $('tg-user').textContent = user?.username ? `@${user.username} · ID ${user.id}` : `ID ${user?.id ?? ''}`;
  $('tg-badge').textContent = 'مصرّح';
  $('tg-badge').className = 'badge success';
  setConnection(true, 'Telegram متصل');
}

function renderDisconnected() {
  $('telegram-setup').classList.remove('hidden');
  $('telegram-connected').classList.add('hidden');
  $('tg-badge').textContent = 'غير مسجل';
  $('tg-badge').className = 'badge neutral';
  setConnection(false, 'غير متصل');
}

async function startQrLogin() {
  const button = $('qr-button');
  busy(button, true, 'جارٍ إنشاء اتصال…');
  let qrReceived = false;

  try {
    const apiId = $('api-id').value.trim();
    const apiHash = $('api-hash').value.trim();
    const client = await buildClient(apiId, apiHash, '');
    state.client = client;
    state.apiId = Number(apiId);
    state.apiHash = apiHash;
    // Save valid API credentials before QR approval. A refresh during login
    // must not force the user to re-enter these values.
    await encryptVault({
      apiId: state.apiId,
      apiHash: state.apiHash,
      session: '',
      telegramUser: null,
      savedAt: new Date().toISOString(),
    });

    // Do not tell the user to scan until Telegram has actually returned a token.
    $('qr-area').classList.remove('hidden');
    const canvas = $('qr-canvas');
    const context = canvas.getContext('2d');
    context?.clearRect(0, 0, canvas.width, canvas.height);
    $('qr-status').textContent = 'اتصل التطبيق بتليجرام. جارٍ طلب رمز تسجيل الدخول…';

    if (typeof client.onError === 'function') {
      client.onError((error) => {
        console.error('[TG_CLIENT_ERROR]', describeTelegramError(error));
      });
    }

    const qrModule = await getQrCodeRuntime();
    const QRCode = qrModule.default || qrModule;
    const user = await client.signInUserWithQrCode(
      { apiId: Number(apiId), apiHash },
      {
        qrCode: async (code) => {
          try {
            const token = bytesToBase64Url(code?.token);
            const loginUrl = `tg://login?token=${token}`;
            await QRCode.toCanvas(canvas, loginUrl, {
              width: 224, margin: 1, color: { dark: '#101827', light: '#ffffff' },
            });
            qrReceived = true;
            const expiry = formatQrExpiry(code.expires);
            $('qr-status').textContent = [
              'امسح الرمز من Telegram: Settings → Devices → Link Desktop Device',
              expiry,
              'سيتم تحديث الرمز تلقائيًا عند اقتراب انتهاء صلاحيته.',
            ].filter(Boolean).join(' ');
            busy(button, true, 'بانتظار الموافقة…');
            console.info('[TG_QR_RECEIVED]', {
              tokenBytes: code.token.byteLength ?? code.token.length,
              expiresAt: Number(code.expires) || null,
            });
          } catch (error) {
            console.error('[TG_QR_RENDER_ERROR]', describeTelegramError(error));
            $('qr-status').textContent = `وصل رمز Telegram لكن تعذر عرضه: ${describeTelegramError(error).message}`;
            throw error;
          }
        },
        password: async (hint) => {
          $('qr-status').textContent = hint
            ? `أدخل كلمة مرور التحقق بخطوتين · التلميح: ${hint}`
            : 'أدخل كلمة مرور التحقق بخطوتين';
          const value = await askUser('تحقق بخطوتين', 'Telegram يطلب كلمة مرور التحقق الإضافية.', 'كلمة مرور 2FA');
          if (value === null) throw new Error('ألغيت إدخال كلمة مرور التحقق بخطوتين');
          return value;
        },
        onError: async (error) => {
          const details = describeTelegramError(error);
          console.error('[TG_QR_AUTH_ERROR]', details);
          $('qr-status').textContent = `فشل التحقق من Telegram: ${details.errorMessage || details.message}`;
          notify(`Telegram: ${details.errorMessage || details.message}`, 'error');
          return true;
        },
      },
    );

    state.telegramUser = user || await client.getMe();
    await persistTelegramVault();
    renderConnected();
    $('qr-area').classList.add('hidden');
    notify('تم تسجيل Telegram وحفظ الجلسة محليًا بصورة مشفّرة.', 'success');
    await loadDialogs();
  } catch (error) {
    const details = describeTelegramError(error);
    console.error('[TG_QR_LOGIN_FAILED]', details);

    const activeClient = state.client;
    const authorized = activeClient
      ? await activeClient.checkAuthorization().catch(() => false)
      : false;

    if (activeClient && !authorized) {
      console.info('[TG_LOGIN_CLEANUP]', { reason: 'login failed; client is not authorized' });
      await activeClient.disconnect().catch((disconnectError) => {
        console.error('[TG_DISCONNECT_ERROR]', describeTelegramError(disconnectError));
      });
      state.client = null;
    }

    $('qr-area').classList.remove('hidden');
    $('qr-status').textContent = qrReceived
      ? `تعذر إكمال تسجيل الدخول بعد عرض الرمز: ${details.errorMessage || details.message}`
      : `لم يصل رمز QR من Telegram: ${details.errorMessage || details.message}. راجع [TG_WS_CLOSE] في سجل Console لمعرفة سبب إغلاق الاتصال.`;
    notify(`تعذر تسجيل الدخول عبر QR: ${details.errorMessage || details.message}`, 'error');
  } finally {
    busy(button, false);
  }
}

function isGroupOrChannel(dialog) {
  const entity = dialog.entity;
  const className = entity?.className || '';
  if (className === 'Chat') return 'group';
  if (className === 'Channel') return entity.broadcast ? 'channel' : 'group';
  if (dialog.isGroup) return 'group';
  if (dialog.isChannel) return entity?.broadcast ? 'channel' : 'group';
  return null;
}

async function loadDialogs() {
  if (!state.client) throw new Error('اتصل بـTelegram أولًا');
  const items = [];
  for await (const dialog of state.client.iterDialogs({ limit: 1000 })) {
    const kind = isGroupOrChannel(dialog);
    if (!kind) continue;
    const chatId = String(dialog.id);
    const numericId = Number(chatId);
    if (!Number.isSafeInteger(numericId) || numericId === 0) continue;
    items.push({
      id: chatId,
      title: dialog.title || dialog.name || chatId,
      kind,
      username: dialog.entity?.username || null,
      entityClass: dialog.entity?.className || '',
    });
  }
  state.dialogs = items;
  await api('/api/telegram/dialogs', {
    method: 'PUT',
    body: { items: items.map(({ id, title, kind, username, entityClass }) => ({
      id: Number(id), title, kind, username, entityClass,
    })) },
  });
  renderChats();
  $('group-count').textContent = String(items.filter((item) => item.kind === 'group').length);
  $('channel-count').textContent = String(items.filter((item) => item.kind === 'channel').length);
  $('chat-count').textContent = String(items.length);
  await localStore.putState('dialog-meta', items.map(({ id, title, kind, username, entityClass }) => ({ id, title, kind, username, entityClass })));
  return items;
}

function renderChats() {
  const target = $('chat-list');
  target.replaceChildren();
  if (!state.dialogs.length) {
    const empty = document.createElement('p'); empty.className = 'empty-state'; empty.textContent = 'لم يتم العثور على مجموعات أو قنوات في الحساب.'; target.append(empty); return;
  }
  const search = $('chat-search').value.trim().toLocaleLowerCase();
  const filtered = state.dialogs.filter((item) => item.title.toLocaleLowerCase().includes(search));
  if (!filtered.length) {
    const empty = document.createElement('p'); empty.className = 'empty-state'; empty.textContent = 'لا توجد محادثات تطابق البحث.'; target.append(empty); return;
  }
  for (const item of filtered) {
    const row = document.createElement('div'); row.className = 'chat-row';
    const checkbox = document.createElement('input'); checkbox.type = 'checkbox'; checkbox.id = `chat-${item.id}`; checkbox.checked = state.selectedChats.has(item.id);
    checkbox.addEventListener('change', () => {
      if (checkbox.checked) state.selectedChats.add(item.id); else state.selectedChats.delete(item.id);
      updateSelectionCount();
      localStore.putState('selected-chats', Array.from(state.selectedChats)).catch(console.error);
    });
    const label = document.createElement('label'); label.htmlFor = checkbox.id; label.textContent = item.title;
    const kind = document.createElement('small'); kind.textContent = item.kind === 'group' ? 'مجموعة' : 'قناة';
    row.append(checkbox, label, kind); target.append(row);
  }
  updateSelectionCount();
}

function updateSelectionCount() {
  $('selection-count').textContent = `${state.selectedChats.size} محدد`;
  $('rebuild-deep-index').disabled = state.selectedChats.size === 0 || !state.client || isMobileAnalysisDevice();
  $('start-scan').disabled = state.selectedChats.size === 0
    || (!state.client && !isMobileAnalysisDevice());
  $('search-chat-summary').textContent = state.selectedChats.size
    ? `سيتم البحث داخل ${state.selectedChats.size} محادثة محددة من حساب Telegram الحالي.`
    : 'لم يتم تحديد مجموعات؛ سيتم البحث في كل الصور المفهرسة.';
  updateSearchButton();
}

function referenceHasModel(reference, modelKey) {
  const available = Array.isArray(reference?.embedding_models) ? reference.embedding_models : [];
  if (available.includes(modelKey)) return true;
  return modelKey === 'fashionclip2_vision_512_v1' && Boolean(reference?.embedding_ready);
}

function updateSearchButton() {
  const modelKey = $('search-model').value;
  const referenceId = $('query-reference').value;
  const reference = state.references.find((item) => item.id === referenceId);
  $('run-search').disabled = !referenceHasModel(reference, modelKey);
}

function isMobileAnalysisDevice() {
  return /Android|iPhone|iPad|iPod/i.test(navigator.userAgent)
    || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
}

  return {
    diagLog,
    installSocketDiagnostics,
    buildClient,
    hydrateTelegramClient,
    renderConnected,
    renderDisconnected,
    startQrLogin,
    loadDialogs,
    renderChats,
    updateSelectionCount,
    referenceHasModel,
    updateSearchButton,
    isMobileAnalysisDevice,
  };
}
