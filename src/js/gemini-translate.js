/**
 * Gemini Translate — JP→VI over the REST API, tuned for live captions.
 *
 * Either Flash-Lite model usually answers in ~0.9s, but each one stalls for
 * 4–7s now and then. Asking both and taking the first answer measured 0.86s
 * median, 1.2s worst. (gemini-4-hydrogen is newer but takes ~5s; streaming
 * saves only ~0.1s on sentences this short.)
 */

const MODELS = ['gemini-3.1-flash-lite', 'gemini-3.5-flash-lite'];
const TIMEOUT_MS = 5000;
const RATE_LIMIT_COOLDOWN_MS = 60000;

const SYSTEM_PROMPT =
    'Bạn là công cụ dịch lời nói tiếng Nhật sang tiếng Việt tự nhiên.\n'
    + '- Đầu vào LUÔN là tiếng Nhật, đầu ra LUÔN là tiếng Việt\n'
    + '- CHỈ trả về bản dịch của câu cần dịch: KHÔNG giải thích, KHÔNG phiên âm, KHÔNG ghi chú';

const limitedUntil = {}; // model → when to try it again

const available = () => MODELS.filter((model) => !(Date.now() < limitedUntil[model]));

/** Every quota ran out within the last minute: spend requests on real lines only. */
export const isRateLimited = () => available().length === 0;

async function request(model, apiKey, prompt, signal) {
    const response = await fetch(
        `https://generativelanguage.googleapis.com/v1beta/models/${model}:generateContent`,
        {
            method: 'POST',
            headers: { 'Content-Type': 'application/json', 'x-goog-api-key': apiKey },
            signal,
            body: JSON.stringify({
                systemInstruction: { parts: [{ text: SYSTEM_PROMPT }] },
                contents: [{ role: 'user', parts: [{ text: prompt }] }],
                generationConfig: { maxOutputTokens: 512, thinkingConfig: { thinkingLevel: 'minimal' } },
            }),
        },
    );
    if (response.status === 429) limitedUntil[model] = Date.now() + RATE_LIMIT_COOLDOWN_MS;
    if (!response.ok) throw new Error(`${model}: HTTP ${response.status}`);
    const data = await response.json();
    const text = data?.candidates?.[0]?.content?.parts?.map((p) => p.text || '').join('').trim();
    if (!text) throw new Error(`${model}: empty answer`);
    return text;
}

/**
 * Translate one Japanese line to Vietnamese.
 * Returns null on failure (the caller keeps the original).
 *
 * @param {{ apiKey: string, text: string,
 *           history?: Array<{src: string, tgt: string}> }} params
 * @returns {Promise<string|null>}
 */
export async function geminiTranslate({ apiKey, text, history }) {
    if (!apiKey || !text?.trim()) return null;

    const context = (history || []).slice(-4).map((h) => `${h.src} → ${h.tgt}`).join('\n');
    const prompt = (context ? `Ngữ cảnh hội thoại trước đó:\n${context}\n\n` : '') + `Câu cần dịch: ${text}`;

    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), TIMEOUT_MS);
    const ask = (model) => request(model, apiKey, prompt, controller.signal);
    try {
        if (isRateLimited()) return await ask(MODELS[0]).catch(() => ask(MODELS[1]));
        return await Promise.any(available().map(ask));
    } catch (err) {
        console.warn('[gemini-translate]', ...(err.errors || [err]).map((e) => e.message));
        return null;
    } finally {
        clearTimeout(timer);
        controller.abort(); // drop the slower request
    }
}
