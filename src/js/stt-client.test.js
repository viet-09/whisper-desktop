// Run: node src/js/stt-client.test.js
// Covers the VAD-flag segmentation (buffer bounds, pause thresholds, tail
// preservation), the sentence-ending classifier that picks them, early
// transcription in a pause, Gemini turns, and speaker labels passing through.
//
// Previews and commits both hit invoke, so counting calls would conflate them.
// Commits are counted through onSegment; previews through onPartial.

let lastArgs = null;
let lastPcmBytes = 0;
let reply = '';
let replySpeaker = null;
let replySegmentId = null;
let replyRelabel = [];

// Test 13 varies the stub's behaviour through these, which the closure below
// reads live. Reassigning core.invoke cannot work — the client destructures it
// at module load, so it holds the original reference forever.
let callDelayMs = 0;
let countCalls = null; // set to 0 to count invocations (test 13)

globalThis.window = {
    __TAURI__: {
        core: {
            invoke: async (cmd, args) => {
                if (countCalls !== null) countCalls++;
                if (callDelayMs) await new Promise((r) => setTimeout(r, callDelayMs));
                lastArgs = args;
                lastPcmBytes = Math.floor(atob(args.pcm).length);
                return {
                    text: args.text ?? reply,
                    speaker: args.diarize ? replySpeaker : null,
                    segment_id: args.diarize ? replySegmentId : null,
                    relabel: args.diarize ? replyRelabel : [],
                };
            },
        },
    },
};

const { SttClient, endingClass, vocabularyWords } = await import('./stt-client.js');
const assert = (cond, msg) => { if (!cond) { console.error('FAIL:', msg); process.exit(1); } };

const CHUNK = 1600; // 50ms @ 16kHz s16le PCM — one pipeline frame
// Frames as the Rust pipeline sends them: byte 0 = VAD speech flag.
const frame = (speech) => {
    const f = new Uint8Array(1 + CHUNK);
    f[0] = speech ? 1 : 0;
    if (speech) f.fill(0x40, 1);
    return f;
};
const SPEECH = frame(true);
const SILENCE = frame(false);

const feed = (c, chunk, times) => { for (let i = 0; i < times; i++) c.feedAudio(chunk); };
// Let in-flight jobs resolve without committing the buffer (drain() would).
const settle = async () => {
    for (let i = 0; i < 5; i++) await new Promise((r) => setTimeout(r, 0));
};

// Default reply is non-empty: a commit with no recognized text is dropped by
// design, so an empty reply would make every commit-counting assertion moot.
const newClient = ({ eager = false, text = 'テスト' } = {}) => {
    reply = text;
    const c = new SttClient();
    c.status = 'ready';
    c.finals = [];
    c.partials = [];
    c.onSegment = (text, meta) => c.finals.push({ text, ...meta });
    c.onPartial = (text) => c.partials.push(text);
    if (eager) {
        c.PARTIAL_INTERVAL_MS = 0;
        c.PARTIAL_MIN_GROWTH = 0;
    }
    return c;
};

// ─── endingClass: picks how long a pause must be to mean "done" ───────────
assert(endingClass('今日はいい天気ですね。') === 'strong', '。 should read as sentence-final');
assert(endingClass('本当ですか？') === 'strong', '？ should read as sentence-final');
assert(endingClass('ちょっと待ってください') === 'weak', 'ください should read as complete');
assert(endingClass('そうですね') === 'weak', 'ですね should read as complete');
assert(endingClass('私は学生ですが') === 'open', 'trailing が should read as unfinished');
assert(endingClass('明日行くから') === 'open', 'trailing から should read as unfinished');
// ですから must not be mistaken for the polite copula です.
assert(endingClass('忙しいですから') === 'open', 'ですから must not match the です rule');
assert(endingClass('') === null, 'empty text has no ending class');
// Words that only end in a particle character are complete, not open.
assert(endingClass('こんにちは') !== 'open', 'こんにちは is a greeting, not a clause on は');
assert(endingClass('今回が初めて') !== 'open', '初めて is not a clause on て');
assert(endingClass('ちょっと') !== 'open', 'ちょっと is not a clause on と');
// The final 。 is often missing — plain endings and interjections still read as complete.
assert(endingClass('分かるでしょ') === 'weak', 'でしょ should read as complete');
assert(endingClass('全然知らない') === 'weak', 'ない should read as complete');
assert(endingClass('ちゃんと取った') === 'weak', 'った should read as complete');
assert(endingClass('はい') === 'weak', 'はい should read as complete');

assert(vocabularyWords('田中, ホロライブ\n\nスパチャ、').join('|') === '田中|ホロライブ|スパチャ', 'vocabulary split');

// 1. A blip shorter than MIN_SPEECH_BYTES must not commit.
{
    const c = newClient();
    feed(c, SPEECH, 4);   // 200ms — below the 400ms speech floor
    feed(c, SILENCE, 40);
    await c.drain();
    assert(c.finals.length === 0, 'short blip committed a fragment');
}

// 2. Speech past the floor, then a full pause, commits exactly once.
{
    const c = newClient();
    feed(c, SPEECH, 40);  // 2s
    feed(c, SILENCE, 20); // 1s > SILENCE_FRAMES (800ms)
    await c.drain();
    assert(c.finals.length === 1, `expected 1 commit, got ${c.finals.length}`);
}

// 3. A 300ms breath mid-sentence must not split the utterance.
{
    const c = newClient();
    feed(c, SPEECH, 40);
    feed(c, SILENCE, 6);  // 300ms, under every threshold
    feed(c, SPEECH, 40);
    feed(c, SILENCE, 20);
    await c.drain();
    assert(c.finals.length === 1, `mid-sentence gap split the utterance (${c.finals.length})`);
}

// 4. Idle silence never commits and never grows the buffer unboundedly.
{
    const c = newClient();
    feed(c, SILENCE, 200); // 10s
    await c.drain();
    assert(c.finals.length === 0, 'silence produced a segment');
    assert(c._totalBytes <= c.PRE_ROLL_BYTES + CHUNK, `idle buffer grew to ${c._totalBytes} bytes`);
}

// 5. Past SOFT_MAX the pause threshold drops so long speech still segments.
{
    const c = newClient();
    feed(c, SPEECH, 180); // 9s: past SOFT_MAX_BYTES (5s), short of HARD_MAX (12s)
    feed(c, SILENCE, 8);  // 400ms ≥ SILENCE_FRAMES_LONG (300ms)
    await c.drain();
    assert(c.finals.length === 1, `long utterance did not segment (${c.finals.length})`);
}

// 6. drain() flushes the tail so Stop doesn't drop the final sentence.
{
    const c = newClient();
    feed(c, SPEECH, 40); // still buffered, no pause yet
    await c.drain();
    assert(c.finals.length === 1, `drain() dropped the buffered tail (${c.finals.length})`);
}

// 7. A completed sentence releases on a 400ms pause.
{
    const c = newClient({ eager: true });
    reply = '今日はいい天気ですね。';
    feed(c, SPEECH, 40);
    await settle();
    assert(c._lastPreviewText === reply, `preview text never reached the client (${c._lastPreviewText})`);
    feed(c, SILENCE, 8);   // exactly SILENCE_FRAMES_STRONG
    await settle();
    assert(c.finals.length === 1, `strong ending should commit at 400ms (${c.finals.length})`);
}

// 8. An unfinished clause waits past that same 400ms pause.
{
    const c = newClient({ eager: true });
    reply = '私は学生ですが';
    feed(c, SPEECH, 40);
    await settle();
    assert(c._lastPreviewText === reply, `preview text never reached the client (${c._lastPreviewText})`);
    feed(c, SILENCE, 8);   // 400ms — under SILENCE_FRAMES_OPEN (1400ms)
    await settle();
    assert(c.finals.length === 0, `open clause committed too early (${c.finals.length})`);
    feed(c, SILENCE, 20);  // total 1400ms
    await settle();
    assert(c.finals.length === 1, `open clause never committed (${c.finals.length})`);
}

// 9. 150ms into a pause the utterance is transcribed and announced; the commit
// reuses that text, so it costs no second recognition.
{
    const c = newClient();
    c.PARTIAL_MIN_GROWTH = Infinity; // no ordinary previews
    const settled = [];
    c.onSettled = (t) => settled.push(t);
    reply = '分かりました。';
    feed(c, SPEECH, 40);
    feed(c, SILENCE, 3);
    await settle();
    assert(settled.join() === '分かりました。' && c.finals.length === 0, `not announced early (${settled})`);
    reply = 'a second recognition';
    feed(c, SILENCE, 10);
    await settle();
    assert(c.finals[0]?.text === '分かりました。', `commit did not reuse the text (${c.finals[0]?.text})`);
    assert(lastArgs.text === '分かりました。', 'the backend was asked to transcribe again');
}

// 9b. Speech that resumes after such a pause makes that text stale.
{
    const c = newClient();
    c.PARTIAL_MIN_GROWTH = Infinity;
    reply = '前半';
    feed(c, SPEECH, 40);
    feed(c, SILENCE, 3);
    await settle();
    feed(c, SPEECH, 20);
    reply = '前半と後半';
    await c.drain();
    assert(c.finals.length === 1 && c.finals[0].text === '前半と後半', `stale text committed (${c.finals[0]?.text})`);
}

// 10. A live preview is emitted while the speaker is still going.
{
    const c = newClient({ eager: true });
    reply = '途中です';
    feed(c, SPEECH, 40);
    await settle();
    assert(c.partials.includes('途中です'), `no preview emitted (got ${JSON.stringify(c.partials)})`);
    assert(c.finals.length === 0, 'preview was emitted as a commit');
}

// 11. A commit clears the preview and emits the final text once.
{
    const c = newClient({ eager: true });
    reply = 'おはよう';
    feed(c, SPEECH, 40);
    feed(c, SILENCE, 20);
    await c.drain();
    assert(c.finals.length === 1, `expected 1 final, got ${c.finals.length}`);
    assert(c.partials[c.partials.length - 1] === '', 'preview was not cleared on commit');
}

// 12. A preview superseded by a commit must never reach the UI. Its text is
// about to be re-emitted as a permanent segment, so showing it as provisional
// would flash the same sentence twice.
{
    const c = newClient({ eager: true });
    c.finals = [];
    const order = [];
    c.onPartial = (t) => order.push(`partial:${t}`);
    c.onSegment = (t) => { c.finals.push(t); order.push(`final:${t}`); };
    reply = 'こんばんは';
    feed(c, SPEECH, 40);   // queues a preview
    feed(c, SILENCE, 20);  // commits before that preview resolves
    await c.drain();
    assert(c.finals.length === 1, `commit never landed (${c.finals.length})`);
    assert(
        !order.includes('partial:こんばんは'),
        `superseded preview reached the UI (${JSON.stringify(order)})`
    );
}

// 13. While an inference is in flight, feeding more audio must not issue
// another request. The server is single-threaded, so each extra preview pushes
// the commit further back — by the time the speaker stops, the final text
// would sit behind a queue of stale previews.
{
    // Throttle disabled so the interval, not the guard, isn't what's measured.
    const c = newClient({ eager: true });
    c.PARTIAL_INTERVAL_MS = 0;
    c.PARTIAL_MIN_GROWTH = 0;
    callDelayMs = 20;

    feed(c, SPEECH, 20); // 1s — issues the first preview
    await new Promise((r) => setTimeout(r, 0)); // let it reach invoke
    assert(c._current, 'no preview went in flight');
    assert(c._queue.length === 0, `queue started non-empty (${c._queue.length})`);

    // 1s more audio while that preview is still running. Every chunk passes the
    // (disabled) throttle, so without the in-flight guard each one would queue
    // another stale preview ahead of the eventual commit.
    feed(c, SPEECH, 20);
    assert(
        c._queue.length === 0,
        `${c._queue.length} previews piled up behind the in-flight one`
    );

    callDelayMs = 0;
    await c.drain();
}

// 17. A stray VAD blip followed by a real pause is noise: the idle trim must
// keep working, and the next utterance must commit on its own — not glued to
// 13s of silence and cut at HARD_MAX.
{
    const c = newClient();
    feed(c, SPEECH, 1);      // one 50ms blip
    feed(c, SILENCE, 270);   // 13.5s
    assert(c._totalBytes <= c.PRE_ROLL_BYTES + CHUNK, `buffer grew after a blip (${c._totalBytes} bytes)`);
    feed(c, SPEECH, 40);     // 2s utterance
    feed(c, SILENCE, 20);
    await c.drain();
    assert(c.finals.length === 1, `expected one commit, got ${c.finals.length}`);
    assert(lastPcmBytes <= (2 + 1 + 0.5) * 32000 + CHUNK, `commit carried ${lastPcmBytes} bytes of audio`);
}

// 14. A commit carries the speaker label and merge list from the backend;
// diarization is only requested on commits, never on previews.
{
    const c = newClient({ eager: true });
    c.diarize = true;
    replySpeaker = 2;
    replySegmentId = 7;
    replyRelabel = [[3, 1]];
    feed(c, SPEECH, 40);
    await settle();
    assert(lastArgs.diarize === false, 'preview must not request diarization');
    feed(c, SILENCE, 20);
    await c.drain();
    assert(c.finals.length === 1, `expected 1 commit, got ${c.finals.length}`);
    assert(lastArgs.diarize === true, 'commit must request diarization');
    assert(c.finals[0].speaker === 2, `speaker not passed through (${c.finals[0].speaker})`);
    assert(c.finals[0].segmentId === 7, `segment id not passed through (${c.finals[0].segmentId})`);
    assert(JSON.stringify(c.finals[0].relabel) === '[[3,1]]', 'relabels not passed through');
    replySpeaker = null;
    replySegmentId = null;
    replyRelabel = [];
}

// 15. Frames with the speech flag clear never count as speech, however loud —
// the VAD, not the level, decides (music under dialogue is loud but not speech).
{
    const c = newClient();
    const loudMusic = new Uint8Array(1 + CHUNK).fill(0x40);
    loudMusic[0] = 0;
    feed(c, loudMusic, 100); // 5s of loud non-speech
    await c.drain();
    assert(c.finals.length === 0, 'loud non-speech was committed as an utterance');
}

// 16. The vocabulary rides along with every request.
{
    const c = newClient();
    c.vocabulary = ['ホロライブ'];
    feed(c, SPEECH, 40);
    feed(c, SILENCE, 20);
    await c.drain();
    assert(lastArgs.vocabulary[0] === 'ホロライブ', 'vocabulary missing from the request');
}

// 18. Speech that never pauses long enough is cut at HARD_MAX — but after the
// last quiet frame, not mid-word; what follows starts the next utterance.
{
    const c = newClient();
    const committed = [];
    c.onSegment = () => committed.push(lastPcmBytes);
    feed(c, SPEECH, 220);   // 11s
    feed(c, SILENCE, 1);    // a 50ms gap between words
    feed(c, SPEECH, 19);    // reaches 12s → cut
    await settle();
    assert(committed.length === 1, `expected a cut at HARD_MAX, got ${committed.length}`);
    assert(committed[0] === 221 * CHUNK, `cut at ${committed[0] / CHUNK} frames, not after the gap (221)`);
    assert(c._totalBytes === 19 * CHUNK, `the words after the gap should stay buffered (${c._totalBytes / CHUNK})`);
    await c.drain();
    assert(committed.length === 2 && committed[1] === 19 * CHUNK, 'tail after the gap was lost');
}

// 19. With no quiet frame at all in the last 3s, the cut falls at HARD_MAX.
{
    const c = newClient();
    const committed = [];
    c.onSegment = () => committed.push(lastPcmBytes);
    feed(c, SPEECH, 240);   // exactly 12s, unbroken
    await settle();
    assert(committed.length === 1 && committed[0] === 240 * CHUNK, `unbroken speech not cut at 12s (${committed})`);
    assert(c._totalBytes === 0, 'nothing should remain after a plain cut');
}

// 20. The frame that reaches HARD_MAX is itself quiet (the speaker just
// stopped): cut right there, not back at an earlier gap — one sentence, one line.
{
    const c = newClient();
    const committed = [];
    c.onSegment = () => committed.push(lastPcmBytes);
    feed(c, SPEECH, 200);
    feed(c, SILENCE, 1);
    feed(c, SPEECH, 38);
    feed(c, SILENCE, 1);   // the 240th frame: quiet → plain cut
    feed(c, SILENCE, 20);
    await c.drain();
    assert(committed.length === 1 && committed[0] === 240 * CHUNK, `sentence split at an earlier gap (${committed.map((b) => b / CHUNK)})`);
}

// 21. A short tail carried over the cut (the last syllables) is kept and
// committed when the speaker stops, not dropped as a blip.
{
    const c = newClient();
    const committed = [];
    c.onSegment = () => committed.push(lastPcmBytes);
    feed(c, SPEECH, 236);
    feed(c, SILENCE, 1);
    feed(c, SPEECH, 3);    // reaches 12s: cut after the gap, 3 frames carried
    feed(c, SILENCE, 30);  // the speaker stops
    await c.drain();
    assert(committed.length === 2, `expected head + tail, got ${committed.length}`);
    assert(committed[0] === 237 * CHUNK, `head should end after the gap (${committed[0] / CHUNK})`);
    assert(committed[1] >= 3 * CHUNK, 'the carried syllables were lost');
}

// 22. runInOrder waits for the transcription already in flight, so its answer
// (and relabels) land before whatever the control job does.
{
    const c = newClient();
    const order = [];
    c.onSegment = () => order.push('segment');
    callDelayMs = 20;
    feed(c, SPEECH, 40);
    feed(c, SILENCE, 20);        // commit queued/in flight
    const done = c.runInOrder(() => { order.push('control'); return 'ok'; });
    const result = await done;
    callDelayMs = 0;
    await c.drain();
    assert(result === 'ok', 'runInOrder must resolve with the job result');
    assert(order.join(',') === 'segment,control', `control overtook the commit: ${order}`);
}

// 23. Queued control jobs still run if the client disconnects first.
{
    const c = newClient();
    callDelayMs = 20;
    feed(c, SPEECH, 40);
    feed(c, SILENCE, 20);
    let ran = false;
    const p = c.runInOrder(() => { ran = true; });
    c.disconnect();
    await p;
    callDelayMs = 0;
    await new Promise((r) => setTimeout(r, 30));
    assert(ran, 'control job dropped on disconnect');
}

// 24. Gemini mode: a turn gets the pre-roll and every frame exactly once, its
// text is committed without local recognition, and a null answer falls back.
{
    const fakeGemini = (answer) => ({
        sent: 0,
        begin(onInterim) {
            return {
                send: () => { this.sent++; onInterim('途中'); },
                end: async () => answer,
            };
        },
        close() {},
    });
    for (const [answer, expected] of [['ジェミニ', 'ジェミニ'], [null, 'ローカル']]) {
        const c = newClient({ text: 'ローカル' });
        let fallbacks = 0;
        c.onFallback = () => fallbacks++;
        c._gemini = fakeGemini(answer);
        feed(c, SILENCE, 5);
        feed(c, SPEECH, 40);
        feed(c, SILENCE, 20);
        await c.drain();
        assert(c.partials.includes('途中'), 'interim not shown');
        assert(c.finals.length === 1 && c.finals[0].text === expected, `expected ${expected}, got ${c.finals[0]?.text}`);
        assert(lastArgs.text === answer, 'wrong text sent to the backend');
        assert(c.finals.length === 1 && fallbacks === (answer === null ? 1 : 0), `fallback reported ${fallbacks} times`);
    }
    const c = newClient();
    c._gemini = fakeGemini('x');
    feed(c, SILENCE, 5);
    feed(c, SPEECH, 40);
    assert(c._gemini.sent === 45, `sent ${c._gemini.sent} frames, expected 45`);
    await c.drain();
}

console.log('stt-client: all checks passed');
