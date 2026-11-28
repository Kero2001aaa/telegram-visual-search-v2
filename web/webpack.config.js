const path = require('path');
const CopyPlugin = require('copy-webpack-plugin');

module.exports = {
  entry: './src/app.js',
  output: {
    path: path.resolve(__dirname, '../app/static'),
    filename: 'app.bundle.js',
    clean: false,
    globalObject: 'globalThis',
  },
  resolve: {
    extensions: ['.js', '.mjs'],
    fallback: {
      buffer: require.resolve('buffer/'),
      process: false,
      fs: false,
      path: false,
      os: false,
      crypto: false,
      stream: false,
      http: false,
      https: false,
      zlib: false,
    },
  },
  module: {
    rules: [
      {
        // Force cifrante (teleproto crypto) onto its pure JS backend.
        // Its WASM backend stalls the Telegram handshake on iOS Safari.
        test: /[\\/]node_modules[\\/]cifrante[\\/]dist[\\/]cifrante\.(c|m)?js$/,
        loader: path.resolve(__dirname, 'strip-cifrante-wasm.js'),
      },
    ],
  },
  plugins: [new CopyPlugin({ patterns: [
    { from: path.resolve(__dirname, 'public/models'), to: path.resolve(__dirname, '../app/static/models'), noErrorOnMissing: true },
    // ONNX Runtime Web needs both the WASM binary and its matching ESM loader.
    // Use the dist folder as context so assets land directly under /static/ort/.
    // Keep binaries and loaders from the same installed package version.
    {
      context: path.resolve(__dirname, 'node_modules/onnxruntime-web/dist'),
      from: 'ort-wasm-*.wasm',
      to: path.resolve(__dirname, '../app/static/ort'),
    },
    {
      context: path.resolve(__dirname, 'node_modules/onnxruntime-web/dist'),
      from: 'ort-wasm-*.mjs',
      to: path.resolve(__dirname, '../app/static/ort'),
    },
  ] })],
  experiments: { asyncWebAssembly: true },
  performance: { hints: 'warning', maxAssetSize: 2_000_000, maxEntrypointSize: 3_000_000 },
  devtool: 'source-map',
};
