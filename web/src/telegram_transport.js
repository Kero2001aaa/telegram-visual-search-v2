import { WebSocketTransport } from 'teleproto';
import { describeWebSocketClose, safeWebSocketTarget } from './telegram_diagnostics.mjs';

/**
 * Explicit browser WebSocket transport with useful close diagnostics.
 * The MTProto protocol framing and reconnect policy remain owned by Teleproto.
 */
export class DiagnosticWebSocketTransport extends WebSocketTransport {
  webSocket(url, protocols) {
    const BrowserWebSocket = globalThis.WebSocket;
    if (typeof BrowserWebSocket !== 'function') {
      throw new Error('WebSocket is unavailable in this browser');
    }

    const socket = protocols === undefined
      ? new BrowserWebSocket(url)
      : new BrowserWebSocket(url, protocols);
    const target = safeWebSocketTarget(url);
    socket.binaryType = 'arraybuffer';

    socket.addEventListener('open', () => {
      console.info('[TG_WS_OPEN]', { target });
    });
    socket.addEventListener('close', (event) => {
      console.warn('[TG_WS_CLOSE]', { target, ...describeWebSocketClose(event) });
    });
    socket.addEventListener('error', () => {
      // Browser WebSocket errors intentionally expose no useful detail. The
      // close event below provides the code, reason and clean/unclean status.
      console.error('[TG_WS_ERROR]', { target });
    });

    return socket;
  }
}
