/** Safe, testable helpers for Telegram WebSocket and QR-login diagnostics. */

export function safeWebSocketTarget(rawUrl) {
  try {
    const url = new URL(String(rawUrl));
    // Never log query strings or fragments: transports may include opaque values.
    return url.protocol + '//' + url.host + url.pathname;
  } catch {
    return 'unparseable-websocket-url';
  }
}

export function describeWebSocketClose(event) {
  return {
    code: Number.isFinite(event?.code) ? event.code : null,
    reason: typeof event?.reason === 'string' ? event.reason : '',
    wasClean: Boolean(event?.wasClean),
  };
}

export function describeTelegramError(error) {
  if (error instanceof Error) {
    return {
      name: error.name || 'Error',
      message: error.message || 'Unknown Telegram error',
      code: error.code ?? null,
      errorMessage: error.errorMessage ?? null,
    };
  }

  if (error && typeof error === 'object') {
    return {
      name: typeof error.name === 'string' ? error.name : 'TelegramError',
      message: typeof error.message === 'string' ? error.message : 'Unknown Telegram error',
      code: error.code ?? null,
      errorMessage: error.errorMessage ?? null,
    };
  }

  return { name: 'TelegramError', message: String(error ?? 'Unknown Telegram error'), code: null, errorMessage: null };
}

export function bytesToBase64Url(value) {
  if (!(value instanceof Uint8Array) && !ArrayBuffer.isView(value)) {
    throw new TypeError('Telegram QR token must be a byte array');
  }

  const bytes = new Uint8Array(value.buffer, value.byteOffset, value.byteLength);
  if (bytes.length === 0) throw new Error('Telegram returned an empty QR token');

  let binary = '';
  for (let offset = 0; offset < bytes.length; offset += 0x8000) {
    binary += String.fromCharCode(...bytes.subarray(offset, offset + 0x8000));
  }

  return btoa(binary).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/g, '');
}

export function formatQrExpiry(expires, now = Date.now()) {
  const seconds = Number(expires);
  if (!Number.isFinite(seconds) || seconds <= 0) return '';
  const remainingSeconds = Math.max(0, Math.ceil((seconds * 1000 - now) / 1000));
  if (remainingSeconds <= 0) return 'انتهت صلاحية الرمز؛ جارٍ طلب رمز جديد…';
  return 'صلاحية الرمز: ' + remainingSeconds + ' ثانية';
}
