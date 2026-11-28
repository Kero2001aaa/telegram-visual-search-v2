// Forces cifrante (used by teleproto) onto its pure JavaScript crypto path.
// Its WebAssembly backend stalls the Telegram handshake on iOS Safari.
module.exports = function stripCifranteWasm(source) {
  return source.split('typeof WebAssembly === "undefined"').join('true');
};
