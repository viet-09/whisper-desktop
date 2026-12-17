/**
 * Furigana — hiragana ruby annotations over kanji in Japanese source text.
 * Fully offline: kuroshiro + kuromoji UMD builds loaded via <script> tags in
 * index.html (globals `Kuroshiro`, `KuromojiAnalyzer`), IPADIC dictionary
 * vendored at /vendor/furigana/dict (~18MB, fetched lazily on first init).
 *
 * Init is lazy — call ensureFurigana() when Japanese text first appears so
 * non-Japanese sessions never pay the dictionary load (~1-3s).
 */

const JAPANESE_RE = /[぀-ヿ一-鿿]/;
const KANJI_RE = /[一-鿿]/;

let kuroshiro = null;
let initPromise = null;
let ready = false;

/** True if the text contains any kana or kanji. */
export function hasJapanese(text) {
    return !!text && JAPANESE_RE.test(text);
}

/** True if the text contains kanji (kana-only text needs no furigana). */
export function hasKanji(text) {
    return !!text && KANJI_RE.test(text);
}

export function isFuriganaReady() {
    return ready;
}

/**
 * Lazy-init the tokenizer + dictionary. Safe to call repeatedly; only the
 * first call starts the load. Resolves true when usable, false on failure
 * (missing vendor files, etc.) — callers just fall back to plain text.
 */
export function ensureFurigana() {
    if (ready) return Promise.resolve(true);
    if (initPromise) return initPromise;

    // UMD quirk: kuroshiro 1.2.0 exposes the class as Kuroshiro.default.
    const KuroshiroCtor =
        typeof window.Kuroshiro === 'function' ? window.Kuroshiro : window.Kuroshiro?.default;
    const AnalyzerCtor =
        typeof window.KuromojiAnalyzer === 'function'
            ? window.KuromojiAnalyzer
            : window.KuromojiAnalyzer?.default;

    if (!KuroshiroCtor || !AnalyzerCtor) {
        console.warn('[furigana] vendor scripts not loaded — furigana disabled');
        return Promise.resolve(false);
    }

    const instance = new KuroshiroCtor();
    initPromise = instance
        .init(new AnalyzerCtor({ dictPath: '/vendor/furigana/dict' }))
        .then(() => {
            kuroshiro = instance;
            ready = true;
            console.log('[furigana] dictionary loaded, ruby annotations active');
            return true;
        })
        .catch((err) => {
            console.warn('[furigana] init failed — furigana disabled:', err);
            initPromise = null;
            return false;
        });
    return initPromise;
}

const HTML_ESCAPES = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' };

function esc(text) {
    return String(text).replace(/[&<>"]/g, (c) => HTML_ESCAPES[c]);
}

const RUBY_OPTS = { mode: 'furigana', to: 'hiragana' };

// A live preview re-converts everything typed so far, every few hundred ms —
// the tokenizer's bill grows with the square of the utterance. Japanese scripts
// tokenize left to right, so a prefix's ruby survives new text being appended:
// convert only the tail and glue it on. Finalized segments are still converted
// whole by the caller, so a mid-token split never reaches a permanent segment.
let cache = { raw: '', html: '' };

/**
 * Convert raw Japanese text to HTML with <ruby>…<rt>…</rt></ruby> over kanji.
 * Input is escaped BEFORE conversion — escaped entities contain no kanji so
 * kuroshiro passes them through verbatim, keeping the output injection-safe.
 * Returns escaped plain text when the tokenizer isn't ready or on error.
 */
export async function toRubyHtml(rawText) {
    const escaped = esc(rawText);
    if (!ready || !kuroshiro || !hasKanji(rawText)) return escaped;
    try {
        if (rawText === cache.raw) return cache.html;

        // Only a genuine extension of the cached string can be appended. A
        // diverging edit (interleaved streams, cleared provisional) just
        // replaces the cache — same cost as before, no worse.
        if (cache.raw && rawText.startsWith(cache.raw)) {
            const tail = await kuroshiro.convert(
                esc(rawText.slice(cache.raw.length)),
                RUBY_OPTS
            );
            cache = { raw: rawText, html: cache.html + tail };
            return cache.html;
        }

        const html = await kuroshiro.convert(escaped, RUBY_OPTS);
        cache = { raw: rawText, html };
        return html;
    } catch (err) {
        console.warn('[furigana] convert failed:', err);
        return escaped;
    }
}
