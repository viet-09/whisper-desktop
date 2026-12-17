// Run: node src/js/gemini.test.js
// Gemini Live turn handling and the two-model translation race, against fakes.

import { GeminiLive, settleText } from './gemini-live.js';
import { geminiTranslate, isRateLimited } from './gemini-translate.js';

const assert = (cond, msg) => { if (!cond) { console.error('FAIL:', msg); process.exit(1); } };
const tick = () => new Promise((r) => setTimeout(r, 5));

// ─── settleText: the server may hold back text and prepend it later ───────
assert(settleText('結構重いと思います', '結構重いと思います。', false).text === '結構重いと思います。', 'whole final wins');
{
    const cut = settleText('週間予報です。うちそこだから', '週間予報です。', false);
    assert(cut.text === '週間予報です。うちそこだから' && cut.owed, 'a shortened final must not drop speech');
    const next = settleText('はい', 'うちそこだから。はい。', true);
    assert(next.text === 'はい' && !next.owed, 'leftovers must not be shown twice');
}

// ─── GeminiLive ───────────────────────────────────────────────────────────
const sockets = [];
globalThis.WebSocket = class {
    static OPEN = 1;
    constructor() { this.readyState = 1; this.sent = []; sockets.push(this); setTimeout(() => this.onopen(), 0); }
    send(m) { this.sent.push(JSON.parse(m)); }
    reply(m) { this.onmessage({ data: new Blob([JSON.stringify(m)]) }); }
    close(code = 1000, reason = '') { this.readyState = 3; this.onclose({ code, reason }); }
};
const END = { serverContent: {}, voiceActivity: { type: 'ACTIVITY_END' } };
const interim = (text) => ({ serverContent: { interimInputTranscription: { text } } });

{
    const errors = [];
    const live = new GeminiLive({ apiKey: 'k', vocabulary: ['カネカ'], onError: (e) => errors.push(e) });
    const seen = [];
    const first = live.begin((t) => seen.push(t));
    first.send('AAAA');
    await tick();
    const ws = sockets[0];
    assert(ws.sent.length === 1 && ws.sent[0].setup, 'audio sent before setup completed');
    ws.reply({ setupComplete: {} });
    await tick();
    assert(ws.sent.length === 3, 'queued audio was not flushed after setup');
    ws.reply(interim(' 年齢 を 18 歳'));
    await tick();
    assert(seen[0] === '年齢を18歳', `interim spacing (${seen[0]})`);

    // The next utterance starts before the first is answered.
    const firstText = first.end();
    const second = live.begin(() => {});
    ws.reply(END);
    ws.reply(interim('二つ目'));
    const secondText = second.end();
    ws.reply(END);
    assert(await firstText === '年齢を18歳' && await secondText === '二つ目', 'answers went to the wrong utterance');

    // Idle close is silent and the next utterance reconnects.
    ws.close(1008);
    assert(errors.length === 0, 'idle close reported as an error');
    const third = live.begin(() => {});
    assert(sockets.length === 2, 'did not reconnect');
    const thirdText = third.end();
    sockets[1].close(1007, 'API key not valid');
    assert(await thirdText === null && errors[0] === 'API key not valid', 'failed setup must report and yield null');

    // The server never ends a turn: the next one must not inherit its answers.
    const stuck = live.begin(() => {});
    await tick();
    sockets[2].reply({ setupComplete: {} });
    await tick();
    assert(await stuck.end() === null, 'an unanswered turn must yield null');
    await tick();
    const next = live.begin(() => {});
    assert(sockets.length === 4 && sockets[2].readyState === 3, 'kept the out-of-step socket');
    assert(errors.length === 1, 'replacing the socket reported as an error');
    await tick();
    sockets[3].reply({ setupComplete: {} });
    sockets[3].reply(interim('次の文'));
    await tick();
    const nextText = next.end();
    sockets[3].reply(END);
    assert(await nextText === '次の文', 'did not recover after an unanswered turn');
}

// ─── geminiTranslate ──────────────────────────────────────────────────────
const answer = (text) => ({ ok: true, status: 200, json: async () => ({ candidates: [{ content: { parts: [{ text }] } }] }) });
let plan = {};
let calls = [];
globalThis.fetch = async (url, { headers }) => {
    const model = url.match(/models\/([^:]+)/)[1];
    assert(!url.includes('secret') && headers['x-goog-api-key'] === 'secret', 'the key must not be in the URL');
    calls.push(model);
    return plan[model]();
};
const [A, B] = ['gemini-3.1-flash-lite', 'gemini-3.5-flash-lite'];
const ask = () => { calls = []; return geminiTranslate({ apiKey: 'secret', text: 'はい', history: [] }); };
const fail = (status) => () => ({ ok: false, status });

plan = { [A]: () => new Promise((r) => setTimeout(() => r(answer('chậm')), 50)), [B]: () => answer('nhanh') };
assert(await ask() === 'nhanh', 'the faster model should win');
plan = { [A]: fail(500), [B]: () => answer('vâng') };
assert(await ask() === 'vâng', 'one failing model must not lose the line');
plan = { [A]: fail(429), [B]: () => answer('vâng') };
await ask();
assert(!isRateLimited(), 'one model still has quota');
assert(await ask() === 'vâng' && calls.join() === B, 'a limited model must be left alone');
plan = { [A]: fail(429), [B]: fail(429) };
assert(await ask() === null && isRateLimited(), 'total failure must be null');
plan = { [A]: () => answer('một'), [B]: () => answer('hai') };
assert(await ask() === 'một' && calls.length === 1, 'out of quota, only one request per line');

console.log('gemini: all checks passed');
