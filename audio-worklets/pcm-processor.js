/**
 * PCM Processor AudioWorklet
 * Captures microphone audio and converts to 16-bit PCM at 16kHz.
 * Place this file in: 5-frontend/public/pcm-processor.js
 */
class PCMProcessor extends AudioWorkletProcessor {
  constructor() {
    super()
    this.bufferSize = 2048
    this.buffer = new Float32Array(this.bufferSize)
    this.bufferIndex = 0
  }

  process(inputs) {
    const input = inputs[0]
    if (!input || !input[0]) return true

    const channelData = input[0] // mono

    for (let i = 0; i < channelData.length; i++) {
      this.buffer[this.bufferIndex++] = channelData[i]

      if (this.bufferIndex >= this.bufferSize) {
        // Downsample from AudioContext sampleRate (usually 48000) to 16000
        const inputSampleRate = sampleRate // global in AudioWorklet scope
        const outputSampleRate = 16000
        const ratio = inputSampleRate / outputSampleRate
        const outputLength = Math.floor(this.bufferSize / ratio)
        const pcm16 = new Int16Array(outputLength)

        for (let j = 0; j < outputLength; j++) {
          const srcIdx = Math.floor(j * ratio)
          // Clamp and convert float32 [-1, 1] to int16 [-32768, 32767]
          const sample = Math.max(-1, Math.min(1, this.buffer[srcIdx]))
          pcm16[j] = sample < 0 ? sample * 0x8000 : sample * 0x7fff
        }

        // Send PCM bytes to main thread
        this.port.postMessage({
          type: 'pcm',
          data: pcm16.buffer,
        }, [pcm16.buffer])

        this.buffer = new Float32Array(this.bufferSize)
        this.bufferIndex = 0
      }
    }

    return true
  }
}

registerProcessor('pcm-processor', PCMProcessor)