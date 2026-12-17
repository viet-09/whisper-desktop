/**
 * GeminiLive — utterances over one Live API socket (gemini-transcribe-live-1).
 *
 * The app's own VAD marks each utterance (activityStart/activityEnd), so a
 * Gemini transcript lines up with exactly the audio the speaker label is
 * computed from. The server answers in order: interims, sometimes a final,
 * then ACTIVITY_END.
 */

const MODEL = 'models/gemini-transcribe-live-1';
const ENDPOINT = 'wss://generativelanguage.googleapis.com/ws/'
    + 'google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent';
const SESSION_MAX_MS = 8 * 60 * 1000; // the server ends a session at 10 min
const END_TIMEOUT_MS = 1500;          // measured: ACTIVITY_END lands in 100–660ms

/** Interims put spaces between words; Japanese has none. */
const tidy = (text) => (text || '').replace(/(?<=[^\x00-\x7F])\s+|\s+(?=[^\x00-\x7F])/g, '').trim();

/**
 * The text of one utterance. The server often holds back part of a final and
 * prepends it to a later one, so a final counts only when nothing is owed from
 * before and it is not clearly shorter than the interim.
 * @returns {{ text: string, owed: boolean }} owed: the next final carries leftovers
 */
export function settleText(interim, final, owed) {
    const isWhole = !!final && final.length >= interim.length * 0.8;
    if (isWhole && !owed) return { text: final, owed: false };
    return { text: interim || (owed ? '' : final), owed: !isWhole };
}

export class GeminiLive {
    /** @param {{ apiKey: string, vocabulary: string[], onError: (msg: string) => void }} options */
    constructor({ apiKey, vocabulary, onError }) {
        this._apiKey = apiKey;
        this._vocabulary = vocabulary;
        this._onError = onError;
        this._conn = null;
    }

    /** Connect ahead of the first utterance. */
    open() {
        const ws = new WebSocket(`${ENDPOINT}?key=${encodeURIComponent(this._apiKey)}`);
        const conn = { ws, outbox: [], turns: [], isReady: false, owed: false, openedAt: Date.now() };
        this._conn = conn;
        ws.onopen = () => ws.send(JSON.stringify({
            setup: {
                model: MODEL,
                generationConfig: { responseModalities: ['TEXT'] },
                realtimeInputConfig: { automaticActivityDetection: { disabled: true } },
                inputAudioTranscription: { languageCodes: ['ja-JP'], customVocabulary: this._vocabulary },
            },
        }));
        ws.onmessage = ({ data }) => {
            // Frames arrive as Blobs; chain them so they are handled in order.
            conn.inbox = (conn.inbox || Promise.resolve())
                .then(async () => this._receive(conn, JSON.parse(typeof data === 'string' ? data : await data.text())))
                .catch((err) => console.warn('[gemini-live] bad message:', err));
        };
        ws.onclose = ({ code, reason }) => {
            if (this._conn === conn) this._conn = null;
            // An idle or expired session closing between utterances is normal.
            if (!conn.isReady || conn.turns.some((turn) => !turn.isFinished)) this._onError(reason || `WebSocket ${code}`);
            conn.turns.splice(0).forEach((turn) => turn.finish(false));
        };
    }

    /** Start an utterance. `end()` resolves to its text, or null if Gemini failed. */
    begin(onInterim) {
        if (this._conn && (this._conn.isRetired || Date.now() - this._conn.openedAt > SESSION_MAX_MS)) {
            const old = this._conn;
            this._conn = null;
            old.isRetired = true;
            this._closeIfDone(old);
        }
        if (!this._conn) this.open();
        const conn = this._conn;
        const turn = { interim: '', final: '', onInterim };
        turn.done = new Promise((resolve) => {
            turn.finish = (isAnswered) => {
                if (turn.isFinished) return;
                turn.isFinished = true;
                const { text, owed } = settleText(turn.interim, turn.final, conn.owed);
                conn.owed = owed;
                // Answered but unusable (only leftovers came back) is a failure too.
                resolve(text || (isAnswered && !turn.final ? '' : null));
            };
        });
        conn.turns.push(turn);
        this._send(conn, { activityStart: {} });
        return {
            send: (base64) => this._send(conn, { audio: { mimeType: 'audio/pcm;rate=16000', data: base64 } }),
            end: () => {
                this._send(conn, { activityEnd: {} });
                setTimeout(() => {
                    turn.finish(false);
                    if (!conn.turns.includes(turn)) return;
                    // Without its ACTIVITY_END every later answer would be
                    // credited to this turn, so start over on a new socket.
                    conn.isRetired = true;
                    this._closeIfDone(conn);
                }, END_TIMEOUT_MS);
                return turn.done;
            },
        };
    }

    close() {
        const conn = this._conn;
        this._conn = null;
        if (!conn) return;
        conn.isReady = true; // closing on purpose is not a failure
        conn.turns.splice(0).forEach((turn) => turn.finish(false));
        conn.ws.close();
    }

    _send(conn, realtimeInput) {
        const message = JSON.stringify({ realtimeInput });
        if (!conn.isReady) conn.outbox.push(message);
        else if (conn.ws.readyState === WebSocket.OPEN) conn.ws.send(message);
    }

    _receive(conn, message) {
        if (message.setupComplete) {
            conn.isReady = true;
            conn.outbox.splice(0).forEach((m) => conn.ws.send(m));
            return;
        }
        const turn = conn.turns[0];
        if (!turn) return;
        const content = message.serverContent || {};
        if (content.interimInputTranscription) {
            turn.interim = tidy(content.interimInputTranscription.text);
            if (!turn.isFinished) turn.onInterim(turn.interim);
        }
        if (content.inputTranscription) turn.final += tidy(content.inputTranscription.text);
        if (message.voiceActivity?.type === 'ACTIVITY_END') {
            conn.turns.shift();
            turn.finish(true);
            this._closeIfDone(conn);
        }
    }

    _closeIfDone(conn) {
        if (conn.isRetired && conn.turns.every((turn) => turn.isFinished)) conn.ws.close();
    }
}
