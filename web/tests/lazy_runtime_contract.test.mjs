import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';

const [app, runtime] = await Promise.all([
  readFile(new URL('../src/app.js', import.meta.url), 'utf8'),
  readFile(new URL('../src/model_runtime.mjs', import.meta.url), 'utf8'),
]);
const source = `${app}\\n${runtime}`;

test('inference, Telegram and QR runtimes are loaded lazily', () => {
  const eagerImports = [
    "from 'teleproto'",
    "from 'teleproto/sessions'",
    "from 'qrcode'",
    "from './telegram_transport.js'",
    "from './inference_fashionclip.js'",
    "from './inference_moda.js'",
    "from './inference_image_safety.js'",
    "from './image_analysis.js'",
  ];
  for (const specifier of eagerImports) assert.equal(source.includes(specifier), false, `Unexpected eager import: ${specifier}`);

  const lazyImports = [
    "import('teleproto')",
    "import('teleproto/sessions')",
    "import('qrcode')",
    "import('./telegram_transport.js')",
    "import('./inference_fashionclip.js')",
    "import('./inference_moda.js')",
    "import('./inference_image_safety.js')",
    "import('./image_analysis.js')",
  ];
  for (const specifier of lazyImports) assert.ok(source.includes(specifier), `Missing lazy import: ${specifier}`);
});
