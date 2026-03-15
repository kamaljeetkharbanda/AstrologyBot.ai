/**
 * Playback AudioWorklet — continuous PCM streaming playback
 * Based on the official Google Gemini Live API audio pattern.
 *
 * Receives 24kHz Int16 PCM chunks from main thread, queues them,
 * and plays back as a continuous smooth audio stream.
 *
 * Place in: 5-frontend/public/playback-worklet.js
 */
class PlaybackProcessor extends AudioWorkletProcessor {
  constructor() {
    super()
    this._queue = []   // queue of Float32Array chunks
    this._cursor = 0   // position within current chunk

    this.port.onmessage = (e) => {
      if (e.data.type === 'clear') {
        // Interruption — flush everything
        this._queue = []
        this._cursor = 0
        return
      }

      // Receive PCM Int16 buffer, convert to Float32
      const pcm16 = new Int16Array(e.data)
      const float32 = new Float32Array(pcm16.length)
      for (let i = 0; i < pcm16.length; i++) {
        float32[i] = pcm16[i] / 32768
      }
      this._queue.push(float32)
    }
  }

  // FIX: correct Web Audio API signature is process(inputs, outputs, parameters)
  // Old code had process(outputs) — 'outputs' was actually bound to 'inputs'
  // (first argument). Since no audio input is connected to this sink node,
  // inputs[0][0] is undefined → the !output guard fired every frame →
  // queue filled up but nothing ever played.
  process(inputs, outputs) {
    const output = outputs[0][0]
    if (!output) return true

    let offset = 0

    while (offset < output.length && this._queue.length > 0) {
      const chunk = this._queue[0]
      const remaining = chunk.length - this._cursor
      const toCopy = Math.min(remaining, output.length - offset)

      output.set(chunk.subarray(this._cursor, this._cursor + toCopy), offset)
      offset += toCopy
      this._cursor += toCopy

      if (this._cursor >= chunk.length) {
        this._queue.shift()
        this._cursor = 0
      }
    }

    // Fill any remaining output with silence
    while (offset < output.length) {
      output[offset++] = 0
    }

    return true
  }
}

registerProcessor('playback-processor', PlaybackProcessor)