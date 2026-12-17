/**
 * SttClient — streaming Japanese transcription, by the local Kanaria model or
 * by Gemini Live.
 *
 * Audio arrives from the Rust pipeline as 50ms frames: byte 0 is Silero VAD's
 * speech flag, the rest 16kHz mono s16le PCM. While the speaker keeps going,
 * the growing buffer is re-transcribed every few hundred ms and pushed out via
 * onPartial() so text lands as it is spoken. (Gemini is sent the frames instead
 * and returns its own previews.) When the speaker pauses, the
 * buffer is committed once via onSegment(), with a speaker label when
 * diarization is on — and relabels of earlier utterances, since the backend
 * re-clusters the whole session as it learns the voices.
 *
 * How long a pause counts as "done" depends on how the last recognized text
 * ended — a finished sentence releases on a short breath, a clause trailing a
 * particle (「…ですが」) waits for a real stop. See endingClass().
 *
 * That wait is not wasted: 150ms into a pause the whole utterance is already
 * transcribed and handed to onSettled() (to start translating), and the commit
 * reuses that text unless speech resumed.
 *
 * Japanese only; translation is the caller's job.
 */

import { GeminiLive } from './gemini-live.js';

const { invoke } = window.__TAURI__.core;

// btoa takes a binary string, but spreading a 480KB array into
// String.fromCharCode blows the call stack — so build it in slices.
const B64_CHUNK = 0x8000;

function bytesToBase64(bytes) {
    let bin = '';
    for (let i = 0; i < bytes.length; i += B64_CHUNK) {
        bin += String.fromCharCode.apply(null, bytes.subarray(i, i + B64_CHUNK));
    }
    return btoa(bin);
}

const BYTES_PER_SEC = 32000; // 16kHz s16le

// Trailing text decides how long a pause means "done talking". The final 。 is
// often missing mid-speech, so the word-level rules below carry much weight.
const RE_SENTENCE_END = /[。．！？!?…]\s*$/;
// Words that merely end in a particle character: 「こんにちは」「初めて」
// 「ちょっと」 are complete, not a clause left hanging on は/て/と.
const RE_NOT_A_PARTICLE = /(こんにちは|こんばんは|初めて|はじめて|改めて|すべて|全て|かつて|とても|いつも|こと|ちょっと|もっと|きっと|ずっと|やっと|さっと|ほっと|もの)\s*$/;
// Clause still open: the speaker stopped mid-thought on a particle/connective.
// Multi-character alternatives come first so 「ですから」 reads as open, not 「です」.
const RE_OPEN_END = /(から|けど|けれど|ので|のに|ながら|あいだ|うちに|って|たり|なら|たら|ば|し|て|が|を|に|へ|と|で|も|は|の|や)\s*$/;
// Grammatically complete without punctuation: predicate-final forms, plain
// past/negative endings and common interjections.
const RE_WEAK_END = /(です|ます|でした|ました|ません|でしょう|でしょ|ましょう|ですね|ますね|ください|だろう|じゃん|もん|んだ|のだ|った|ない|たい|はい|うん|ええ|へえ|えっ|か|ね|よ|な|わ|ぞ|ぜ)\s*$/;

/**
 * Classify how the tail of `text` closes a sentence, so the segmenter can pick
 * a pause threshold. 'strong' | 'open' | 'weak' | null when unrecognized.
 */
export function endingClass(text) {
    if (!text) return null;
    if (RE_SENTENCE_END.test(text)) return 'strong';
    if (!RE_NOT_A_PARTICLE.test(text) && RE_OPEN_END.test(text)) return 'open';
    if (RE_WEAK_END.test(text)) return 'weak';
    return null;
}

/** The user's vocabulary field (commas or new lines) as a list of words. */
export function vocabularyWords(vocabulary) {
    return (vocabulary || '').split(/[\n,、，]+/).map((w) => w.trim()).filter(Boolean);
}

export class SttClient {
    constructor() {
        this.status = 'idle'; // 'idle' | 'starting' | 'ready' | 'error'

        // Callbacks
        this.onSegment = null;        // (text, { speaker, segmentId, relabel }) => {}  finalized utterance
        this.onPartial = null;        // (text) => {}  live preview, '' to clear
        this.onSettled = null;        // (text) => {}  likely final text, before the pause is over
        this.onFallback = null;       // (reason) => {}  Gemini failed, the local model took over
        this.onStatusChange = null;   // (status) => {}
        this.onError = null;          // (err) => {}

        this.vocabulary = [];
        this.diarize = false;

        // Audio buffering. Frames are 50ms, so the frame counts below are 50ms
        // units and the byte sizes are BYTES_PER_SEC-based.
        this._buffer = [];
        this._flags = [];         // VAD flag per buffered frame (parallel to _buffer)
        this._carried = false;    // buffer starts with speech carried over a HARD_MAX cut
        this._totalBytes = 0;
        this._speechBytes = 0;
        this._silenceCount = 0;
        this._bufferGen = 0;      // bumped on commit; voids in-flight previews
        this._queue = [];
        this._current = null;
        this._currentIsFinal = false;
        this._settled = null;     // { speechBytes, text } transcribed early in this pause
        this._gemini = null;      // GeminiLive when it does the recognition
        this._turn = null;        // the buffered utterance's Gemini turn
        this._sentFrames = 0;     // frames of the buffer already sent to it

        // Preview (streaming text) tuning. A preview costs ~50–200ms.
        this.PARTIAL_INTERVAL_MS = 300;      // min gap between preview inferences
        this.PARTIAL_MIN_GROWTH = BYTES_PER_SEC * 0.3; // need 0.3s of new audio to re-run
        this.PREVIEW_MAX_SILENCE = 4;        // 200ms — don't transcribe pure silence
        this.SETTLE_FRAMES = 3;              // 150ms of quiet: transcribe for the commit
        this._lastPreviewAt = 0;
        this._lastPreviewBytes = 0;
        this._lastPreviewText = '';

        // Segmentation tuning
        this.MIN_SPEECH_BYTES = BYTES_PER_SEC * 0.4;  // 400ms of speech — below is noise
        this.PRE_ROLL_BYTES = BYTES_PER_SEC * 0.5;    // audio kept ahead of speech onset
        // Shorter utterances are less likely to hold two speakers: 5s/12s vs
        // 8s/15s raised speaker-label accuracy on AMI meetings from 90% to 92%.
        this.SOFT_MAX_BYTES = BYTES_PER_SEC * 5.0;    // past 5s, accept a shorter pause
        this.HARD_MAX_BYTES = BYTES_PER_SEC * 12.0;   // past 12s, commit regardless...
        this.HARD_CUT_LOOKBACK = 60;          // ...at the last quiet frame of the final 3s
        this.SILENCE_FRAMES_STRONG = 8;       // 400ms — text ended with 。
        this.SILENCE_FRAMES_WEAK = 12;        // 600ms — predicate-final (です/ます/…た)
        this.SILENCE_FRAMES = 16;             // 800ms — no text hint yet
        // 1100ms — clause trailing a particle. Shorter than it used to be:
        // waiting longer glued the next speaker's reply onto this utterance,
        // which breaks diarization.
        this.SILENCE_FRAMES_OPEN = 22;
        this.SILENCE_FRAMES_LONG = 6;         // 300ms — already past SOFT_MAX
    }

    /** With a `geminiKey` Gemini does the recognition, else the local model. */
    async connect({ geminiKey = '', vocabulary = '', diarize = false }) {
        this.vocabulary = vocabularyWords(vocabulary);
        this.diarize = diarize;
        this._setStatus('starting');
        try {
            if (geminiKey) {
                this._gemini = new GeminiLive({
                    apiKey: geminiKey,
                    vocabulary: this.vocabulary,
                    onError: (reason) => this._reportFallback(reason),
                });
                this._gemini.open();
                // Warm up the fallback; a failure shows when it is needed.
                invoke('asr_load').catch((err) => console.warn('[SttClient] Preload failed:', err));
            } else {
                await invoke('asr_load');
            }
            this._setStatus('ready');
        } catch (err) {
            console.error('[SttClient] Connect error:', err);
            this._setStatus('error');
            throw err;
        }
    }

    /** Say so once per outage, not once per utterance. */
    _reportFallback(reason) {
        console.warn('[SttClient] Gemini unavailable:', reason);
        if (this._fallbackReported) return;
        this._fallbackReported = true;
        this.onFallback?.(reason);
    }

    /** Commit whatever is still buffered and wait for the queue to empty. */
    async drain() {
        this._flushBuffer();
        while (this._current) await this._current;
    }

    disconnect() {
        this._reset();
        this._gemini?.close();
        this._gemini = null;
        // Control jobs need no model; run them rather than drop them.
        const controls = this._queue.filter((j) => j.control);
        this._queue = [];
        controls.forEach((j) => j.control());
        this._setStatus('idle');
    }

    /**
     * Run `fn` after every transcription already queued and before any queued
     * later. A speaker-count change goes through here so its relabels can't
     * be overtaken by (and then overwritten with) an older answer.
     */
    runInOrder(fn) {
        return new Promise((resolve, reject) => {
            this._queue.push({
                control: () => Promise.resolve().then(fn).then(resolve, reject),
            });
            this._processQueue();
        });
    }

    /** One 50ms frame from the capture pipeline: [speech flag, ...s16le PCM]. */
    feedAudio(frame) {
        if (this.status !== 'ready') return;

        const bytes = frame instanceof Uint8Array ? frame : new Uint8Array(frame);
        if (bytes.length < 2) return;
        const isSpeech = bytes[0] === 1;
        this._append(bytes.subarray(1), isSpeech);
        if (this._gemini && this._hasUtterance()) this._streamToGemini();

        const reachedPause = this._hasUtterance() && this._silenceCount >= this._pauseFrames();

        if (reachedPause) {
            this._flushBuffer();
        } else if (this._totalBytes >= this.HARD_MAX_BYTES) {
            this._flushAtQuietPoint();
        } else if (this._speechBytes === 0) {
            // No speech yet — keep only a short pre-roll so the onset isn't clipped.
            while (this._totalBytes > this.PRE_ROLL_BYTES && this._buffer.length > 1) {
                this._totalBytes -= this._buffer.shift().length;
                this._flags.shift();
            }
        } else if (!this._gemini) {
            if (this._silenceCount === this.SETTLE_FRAMES && this._hasUtterance()) this._settle();
            else this._maybePreview();
        }
    }

    /** Send Gemini every buffered frame it hasn't had yet. */
    _streamToGemini() {
        if (!this._turn) {
            const gen = this._bufferGen;
            this._turn = this._gemini.begin((text) => {
                if (gen !== this._bufferGen) return; // already committed
                this._lastPreviewText = text;
                this.onPartial?.(text);
            });
        }
        while (this._sentFrames < this._buffer.length) {
            this._turn.send(bytesToBase64(this._buffer[this._sentFrames++]));
        }
    }

    /** Buffer one frame and update the speech/pause counters. */
    _append(pcm, isSpeech) {
        if (isSpeech) {
            this._silenceCount = 0;
        } else if (this._speechBytes > 0) {
            this._silenceCount++;
            // A blip too short to be an utterance, followed by a real pause:
            // it was noise. Forget it, or the buffer would stop trimming and
            // grow to HARD_MAX full of silence.
            // Speech carried over a HARD_MAX cut is the end of a real sentence,
            // however short — keep it.
            if (!this._carried && this._speechBytes < this.MIN_SPEECH_BYTES && this._silenceCount >= this.SILENCE_FRAMES) {
                this._speechBytes = 0;
                this._silenceCount = 0;
            }
        }
        this._buffer.push(pcm);
        this._flags.push(isSpeech);
        this._totalBytes += pcm.length;
        if (isSpeech) this._speechBytes += pcm.length;
    }

    /**
     * Speech has run to HARD_MAX without a pause long enough to commit. Cut
     * after the most recent quiet frame (Silero marks even ~100ms gaps between
     * words) instead of at an arbitrary sample, so no word is split in two;
     * the audio after the cut starts the next utterance.
     */
    _flushAtQuietPoint() {
        // Gemini already has every frame, so there is no going back to a gap.
        if (this._gemini) {
            this._flushBuffer();
            this._carried = true;
            return;
        }
        const n = this._flags.length;
        let cut = -1;
        for (let i = n - 1; i >= Math.max(1, n - this.HARD_CUT_LOOKBACK); i--) {
            if (!this._flags[i]) {
                cut = i + 1;
                break;
            }
        }
        // No quiet frame, or the newest one is quiet (the speaker just stopped):
        // a plain cut here splits nothing.
        if (cut < 0 || cut >= n) {
            this._flushBuffer();
            return;
        }
        const tail = this._buffer.slice(cut);
        const tailFlags = this._flags.slice(cut);
        this._buffer = this._buffer.slice(0, cut);
        this._flags = this._flags.slice(0, cut);
        this._totalBytes = this._buffer.reduce((sum, c) => sum + c.length, 0);
        this._speechBytes = this._buffer.reduce((sum, c, i) => sum + (this._flags[i] ? c.length : 0), 0);
        this._flushBuffer();
        this._carried = true;
        tail.forEach((pcm, i) => this._append(pcm, tailFlags[i]));
    }

    /** Enough speech buffered to commit (any, if carried over a cut). */
    _hasUtterance() {
        return this._speechBytes >= this.MIN_SPEECH_BYTES || (this._carried && this._speechBytes > 0);
    }

    /** Commit the buffered utterance, if it holds enough speech to be one. */
    _flushBuffer() {
        const spoken = this._hasUtterance();
        const merged = this._merge(this._buffer, this._totalBytes);
        const gen = ++this._bufferGen;
        const settled = this._settled?.speechBytes === this._speechBytes ? this._settled : null;
        const geminiText = this._turn?.end();

        this._reset();

        if (!spoken) return;
        this._enqueue({ pcm: merged, final: true, gen, settled, geminiText });
    }

    /**
     * Re-transcribe the buffer so far and emit it as a live preview. Skipped
     * while anything is in flight: requests are transcribed one at a time, so queueing more previews only delays the commit behind them.
     */
    _maybePreview() {
        if (this._current || this._queue.length) return;
        if (this._speechBytes < this.MIN_SPEECH_BYTES) return;
        // Nothing new to hear in a pause, and models invent words for silence.
        if (this._silenceCount > this.PREVIEW_MAX_SILENCE) return;

        const now = Date.now();
        if (now - this._lastPreviewAt < this.PARTIAL_INTERVAL_MS) return;
        if (this._totalBytes - this._lastPreviewBytes < this.PARTIAL_MIN_GROWTH) return;

        this._enqueuePreview();
    }

    /**
     * The speaker just went quiet. Transcribe the whole utterance now rather
     * than when the pause is judged long enough — the audio is the same.
     */
    _settle() {
        this._settled = { speechBytes: this._speechBytes, text: null };
        this._enqueuePreview(this._settled);
    }

    _enqueuePreview(settled = null) {
        this._lastPreviewAt = Date.now();
        this._lastPreviewBytes = this._totalBytes;
        this._enqueue({
            pcm: this._merge(this._buffer, this._totalBytes), final: false, gen: this._bufferGen, settled,
        });
    }

    _enqueue(job) {
        if (job.final) {
            // The commit supersedes any preview still queued for this buffer.
            this._queue = this._queue.filter((j) => j.final || j.control);
        }
        this._queue.push(job);
        this._processQueue();
    }

    _processQueue() {
        if (this._current || this._queue.length === 0) return;

        const job = this._queue.shift();
        this._currentIsFinal = !!job.final;
        this._current = (job.control ? job.control() : this._transcribe(job)).finally(() => {
            this._current = null;
            this._currentIsFinal = false;
            this._processQueue();
        });
    }

    /** Text already known for a commit, or null to run the local model. */
    async _knownText({ final, settled, geminiText }) {
        if (!final) return null;
        if (!geminiText) return settled?.text ?? null;
        const text = await geminiText;
        if (text === null) this._reportFallback('không có phản hồi');
        else this._fallbackReported = false;
        return text;
    }

    async _transcribe(job) {
        const { pcm, final, gen, settled } = job;
        try {
            const text = await this._knownText(job);
            // Base64, not a number array. Tauri JSON-serializes a nested Uint8Array
            // into a 480k-element array (~73ms blocked per preview); a base64
            // string costs ~4.6ms and ships a third of the bytes.
            const result = await invoke('asr_transcribe_pcm', {
                pcm: bytesToBase64(pcm),
                vocabulary: this.vocabulary,
                text,
                diarize: final && this.diarize,
            });
            this._errorReported = false;
            const cleaned = (result?.text || '').trim();

            if (!final) {
                if (settled) {
                    settled.text = cleaned;
                    this.onSettled?.(cleaned);
                }
                // A commit landed while this was in flight — its text wins.
                if (gen !== this._bufferGen) return;
                if (cleaned === this._lastPreviewText) return;
                this._lastPreviewText = cleaned;
                this.onPartial?.(cleaned);
                return;
            }

            this._lastPreviewText = '';
            this.onPartial?.('');
            if (!cleaned) return;

            this.onSegment?.(cleaned, {
                speaker: result?.speaker ?? null,
                segmentId: result?.segment_id ?? null,
                relabel: Array.isArray(result?.relabel) ? result.relabel : [],
            });
        } catch (err) {
            if (final) console.error('[SttClient] Transcribe error:', err);
            else console.warn('[SttClient] Preview error:', err);
            // Audio is being dropped — surface the first failure, then stay
            // quiet so a broken model can't fire a toast per chunk. Status stays
            // 'ready': marking it errored would gate feedAudio and go deaf
            // permanently on a single transient failure.
            if (!this._errorReported) {
                this._errorReported = true;
                this.onError?.(err);
            }
        }
    }

    /**
     * Quiet frames to wait before committing, given how the last recognized
     * text ended. Without a text hint we fall back to a plain 800ms pause.
     */
    _pauseFrames() {
        if (this._totalBytes >= this.SOFT_MAX_BYTES) return this.SILENCE_FRAMES_LONG;
        switch (endingClass(this._lastPreviewText)) {
            case 'strong': return this.SILENCE_FRAMES_STRONG;
            case 'weak': return this.SILENCE_FRAMES_WEAK;
            case 'open': return this.SILENCE_FRAMES_OPEN;
            default: return this.SILENCE_FRAMES;
        }
    }

    _merge(chunks, total) {
        const merged = new Uint8Array(total);
        let offset = 0;
        for (const chunk of chunks) {
            merged.set(chunk, offset);
            offset += chunk.length;
        }
        return merged;
    }

    _reset() {
        this._buffer = [];
        this._flags = [];
        this._carried = false;
        this._totalBytes = 0;
        this._speechBytes = 0;
        this._silenceCount = 0;
        this._settled = null;
        this._turn = null;
        this._sentFrames = 0;
        this._lastPreviewAt = 0;
        this._lastPreviewBytes = 0;
        this._lastPreviewText = '';
    }

    _setStatus(status) {
        this.status = status;
        this.onStatusChange?.(status);
    }
}
