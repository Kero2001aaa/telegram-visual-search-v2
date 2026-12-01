import test from 'node:test';
import assert from 'node:assert/strict';
import { createTelegramAccountController } from '../src/telegram_account.mjs';

test('Telegram account controller exposes stable connection and chat actions', () => {
  const controller = createTelegramAccountController({
    state: {}, $: () => null, api: async () => ({}), notify: () => {},
    busy: () => {}, askUser: async () => null, localStore: {},
    encryptVault: async () => {}, persistTelegramVault: async () => {},
    setConnection: () => {},
  });
  for (const name of [
    'diagLog', 'installSocketDiagnostics', 'buildClient', 'hydrateTelegramClient',
    'renderConnected', 'renderDisconnected', 'startQrLogin', 'loadDialogs',
    'renderChats', 'updateSelectionCount', 'referenceHasModel',
    'updateSearchButton', 'isMobileAnalysisDevice',
  ]) assert.equal(typeof controller[name], 'function', name);
});
