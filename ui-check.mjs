/**
 * Browser check for the two lag fixes: furigana conversion cost and scroll
 * pinning. Runs against the vite dev server on :3111, where tauri-mock.js
 * replaces the real IPC. Usage: node ui-check.mjs
 */
import { chromium } from 'playwright';

const URL = 'http://localhost:3111/';
const results = [];
const ok = (name, pass, detail) => results.push({ name, pass, detail });

const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1000, height: 600 } });
page.on('pageerror', (e) => console.error('[pageerror]', e.message));
await page.goto(URL, { waitUntil: 'load' });
await page.waitForTimeout(500);

// --- furigana: per-delta cost must not grow with the utterance -------------
//
// The shape a live preview produces: text appended, re-converted every few
// hundred ms. Converting the whole string each time is O(n^2) over an
// utterance; converting only the appended tail is flat. So the invariant to
// assert is flatness, not a wall-clock ratio — a ratio would need two
// tokenizer instances and a second 18MB dictionary load to set up.
const furigana = await page.evaluate(async () => {
    const mod = await import('/js/furigana.js');
    if (!(await mod.ensureFurigana())) return { loaded: false };

    const base = '私は昨日友達と一緒に映画を見ました。';
    let text = '';
    const times = [];
    for (let i = 0; i < 12; i++) {
        text += base;
        const t = performance.now();
        await mod.toRubyHtml(text);
        times.push(performance.now() - t);
    }
    // Call 0 is the unavoidable full convert. Calls 1..11 each convert one
    // `base`-length tail, so their cost should stay flat.
    const tail = times.slice(1);
    return {
        loaded: true,
        chars: text.length,
        first: times[0],
        minTail: Math.min(...tail),
        maxTail: Math.max(...tail),
        lastTail: tail.at(-1),
    };
});

if (!furigana.loaded) {
    ok('furigana loads in browser', false, 'ensureFurigana() returned false');
} else {
    // 3x headroom for JIT/GC noise. Converting the whole string would make the
    // last call ~10x the first, since the text grew 12x.
    ok(
        'preview furigana cost stays flat as the utterance grows',
        furigana.maxTail <= furigana.minTail * 3,
        `${furigana.chars} chars: first call ${furigana.first.toFixed(0)}ms (full), `
            + `then ${furigana.minTail.toFixed(0)}–${furigana.maxTail.toFixed(0)}ms per delta`
    );
}

// --- scroll pinning -------------------------------------------------------
const scroll = await page.evaluate(async () => {
    const { TranscriptUI } = await import('/js/ui.js');
    const host = document.createElement('div');
    host.style.cssText = 'height:200px;overflow:auto;position:absolute;top:-9999px';
    const el = document.createElement('div');
    host.appendChild(el);
    document.body.appendChild(host);
    const ui = new TranscriptUI(el);

    const lines = [];
    for (let i = 0; i < 60; i++) lines.push(`<div>line ${i} — 日本語テキスト ${i}</div>`);
    el.innerHTML = lines.join('');

    const scroller = ui._scroller();
    const bottom = () => scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight;
    const wait = () => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));

    // 1. New content while pinned must stay at the bottom.
    for (let i = 60; i < 80; i++) lines.push(`<div>line ${i} — 日本語テキスト ${i}</div>`);
    ui._renderSingle();
    await wait();
    const afterAppend = bottom();

    // 2. User scrolls up → pinning must release and the offset must survive
    //    the next re-render.
    scroller.scrollTop = scroller.scrollHeight / 3;
    scroller.dispatchEvent(new Event('scroll', { bubbles: false }));
    await wait();
    const pinnedAfterUserScroll = ui._pinned;
    const offsetBefore = scroller.scrollHeight - scroller.scrollTop;

    for (let i = 80; i < 100; i++) lines.push(`<div>line ${i} — 日本語テキスト ${i}</div>`);
    ui._renderSingle();
    await wait();
    const offsetAfter = scroller.scrollHeight - scroller.scrollTop;

    // 3. Scrolling back to the bottom re-arms pinning.
    scroller.scrollTop = scroller.scrollHeight;
    scroller.dispatchEvent(new Event('scroll', { bubbles: false }));
    await wait();
    const repinned = ui._pinned;

    host.remove();
    return { afterAppend, pinnedAfterUserScroll, offsetBefore, offsetAfter, repinned };
});

ok('stays pinned to bottom while new text streams in', scroll.afterAppend <= 4, `${scroll.afterAppend.toFixed(0)}px from bottom`);
ok('scrolling up releases pinning', scroll.pinnedAfterUserScroll === false, `pinned=${scroll.pinnedAfterUserScroll}`);
ok(
    'scroll position preserved across re-render when unpinned',
    Math.abs(scroll.offsetAfter - scroll.offsetBefore) <= 4,
    `offset ${scroll.offsetBefore.toFixed(0)}px → ${scroll.offsetAfter.toFixed(0)}px`
);
ok('scrolling back to bottom re-arms pinning', scroll.repinned === true, `pinned=${scroll.repinned}`);

await browser.close();

let failed = 0;
for (const r of results) {
    if (!r.pass) failed++;
    console.log(`${r.pass ? 'PASS' : 'FAIL'}  ${r.name}${r.detail ? ` — ${r.detail}` : ''}`);
}
process.exit(failed ? 1 : 0);
