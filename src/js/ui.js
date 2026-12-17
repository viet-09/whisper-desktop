/**
 * Transcript UI — continuous paragraph flow display with speaker diarization
 * 
 * Design: All text flows as one continuous paragraph.
 * - Translated text: white (primary color)
 * - Original text (pending translation): cyan/accent color  
 * - Provisional text (being recognized): dimmed
 * - Speaker labels: shown when speaker changes ("Người 1"), one color per speaker
 * - Language badges: shown when detected language changes (e.g. "🇯🇵 JA")
 * - Confidence: low-confidence segments highlighted
 */

import { ensureFurigana, hasKanji, toRubyHtml } from './furigana.js';

export class TranscriptUI {
    constructor(container) {
        this.container = container;
        this.contentEl = null;
        // Per-line copy: one delegated listener survives contentEl being
        // replaced wholesale on every render (container itself never is).
        this.container.addEventListener('click', (e) => this._onCopyClick(e));
        this.maxChars = 1200;
        this.fontSize = 16;
        this.viewMode = 'single'; // 'single' or 'dual'

        // Segments: each has { original, translation, status, speaker, language, confidence }
        this.segments = [];
        // sessionLog: parallel array — never trimmed, holds complete session history
        this.sessionLog = [];
        this.provisionalText = '';
        this.provisionalSpeaker = null;
        this.provisionalLanguage = null;
        // Source-side provisional (OpenAI Realtime: source ASR is separate from target).
        // Soniox leaves this empty; its provisionalText carries the source-language ASR.
        this.sourceProvisionalText = '';
        // Provider hint — Soniox puts source-language in provisionalText; OpenAI
        // splits source/target streams; Qwen Live Flash emits target-only.
        // Backing field for the `provider` getter/setter below.
        this._provider = 'soniox';
        this.currentSpeaker = null; // Track current speaker to detect changes
        // False when no translator is configured: originals are final as-is,
        // so no "..." placeholder and nothing is pruned for lacking a translation.
        this.expectTranslation = true;
        this.currentLanguage = null; // Track current language to detect changes
        this.lastConfidence = null; // Last confidence score from Soniox
        // Furigana for streaming (provisional) text — one cache entry per
        // stream so ruby shows while speaking, not just after finalization.
        // Keyed by the exact text converted; stale entries never match.
        this._provRuby = { src: null, main: null };

        // Scroll pinning, tracked on the container (which survives re-renders)
        // rather than on the panels (which are replaced wholesale on every
        // render). `pinned` is sticky: once the user scrolls up it stays off
        // until they scroll back to the bottom, so a re-render mid-gesture
        // can't yank them back down.
        this._pinned = true;
        this._scrollFrame = 0;
        this._pinFrame = 0;
        this._syncPinned = this._syncPinned.bind(this);
        // scroll does not bubble, so capture phase is the only way the
        // container ever sees its panels' scrolling.
        this.container.addEventListener('scroll', this._syncPinned, { passive: true, capture: true });
    }

    /** Distance from the bottom below which the view counts as "pinned". */
    static get PIN_THRESHOLD() { return 48; }

    _isNearBottom(el) {
        return el.scrollHeight - el.scrollTop - el.clientHeight <= TranscriptUI.PIN_THRESHOLD;
    }

    _syncPinned() {
        if (this._scrollFrame) return;
        this._scrollFrame = requestAnimationFrame(() => {
            this._scrollFrame = 0;
            if (!this.contentEl) return;
            // Dual view scrolls two panels in lockstep; either one being at the
            // bottom means the view is pinned.
            const src = this.contentEl.querySelector('.panel-source');
            const tgt = this.contentEl.querySelector('.panel-translation');
            if (src && tgt) this._pinned = this._isNearBottom(src) && this._isNearBottom(tgt);
            else this._pinned = this._isNearBottom(this._scroller());
        });
    }

    /** The element that actually scrolls for the current layout. */
    _scroller() {
        const parent = this.container.parentElement;
        return (this.container.scrollHeight > this.container.clientHeight || !parent)
            ? this.container : parent;
    }

    /** Pin to the bottom after layout settles — heights are only final then. */
    _pinScroll() {
        if (this._pinFrame) cancelAnimationFrame(this._pinFrame);
        this._pinFrame = requestAnimationFrame(() => {
            this._pinFrame = 0;
            if (!this._pinned) return;
            const src = this.contentEl?.querySelector('.panel-source');
            const tgt = this.contentEl?.querySelector('.panel-translation');
            if (src && tgt) {
                src.scrollTop = src.scrollHeight;
                tgt.scrollTop = tgt.scrollHeight;
            } else {
                const s = this._scroller();
                s.scrollTop = s.scrollHeight;
            }
        });
    }

    get provider() {
        return this._provider;
    }

    set provider(value) {
        this._provider = value;
        const overlay = document.getElementById('overlay-view');
        if (overlay) {
            const wantsDual = this.viewMode === 'dual';
            overlay.classList.toggle('dual-view', wantsDual);
        }
    }

    /**
     * Update display settings
     */
    configure({ maxLines, showOriginal, fontSize, fontColor, viewMode, expectTranslation }) {
        if (maxLines !== undefined) this.maxChars = maxLines * 160;
        if (expectTranslation !== undefined && expectTranslation !== this.expectTranslation) {
            this.expectTranslation = expectTranslation;
            this._render();
        }
        if (fontSize !== undefined) {
            this.fontSize = fontSize;
            this.container.style.setProperty('--transcript-font-size', `${fontSize}px`);
        }
        if (fontColor !== undefined) {
            this.fontColor = fontColor;
            this.container.style.setProperty('--transcript-font-color', fontColor);
        }
        if (viewMode !== undefined) {
            this.viewMode = viewMode;
            const overlay = document.getElementById('overlay-view');
            if (overlay) {
                const wantsDual = viewMode === 'dual';
                overlay.classList.toggle('dual-view', wantsDual);
            }
            this._render();
        }
    }

    /**
     * Add finalized original text (pending translation)
     */
    addOriginal(text, speaker, language) {
        this._removeListening();
        const seg = {
            original: text,
            translation: null,
            status: 'original',
            speaker: speaker || null,
            language: language || null,
            confidence: this.lastConfidence,
            createdAt: Date.now(),
        };
        this.segments.push(seg);
        // Also push a separate copy to sessionLog (never trimmed). Keep a
        // direct reference on the live segment — createdAt has 1ms resolution
        // and bursts of finals (e.g. flush on stop) can collide, so identity
        // matching by timestamp could cross-wire later updates.
        const logSeg = {
            original: text,
            translation: null,
            status: 'original',
            speaker: speaker || null,
            language: language || null,
            confidence: this.lastConfidence,
            createdAt: seg.createdAt,
        };
        this.sessionLog.push(logSeg);
        seg._logRef = logSeg;
        if (speaker) this.currentSpeaker = speaker;
        if (language) this.currentLanguage = language;
        this._annotateFurigana(seg);
        this._cleanupStaleOriginals();
        this._render();
        return seg;
    }

    /**
     * Async: attach ruby (furigana) HTML to a segment's original text and
     * re-render when ready. First kanji-bearing segment triggers the lazy
     * dictionary load; earlier segments get annotated once it completes.
     */
    _annotateFurigana(seg) {
        if (!hasKanji(seg.original)) return;
        ensureFurigana().then((ok) => {
            if (!ok) return;
            toRubyHtml(seg.original).then((html) => {
                seg.originalRuby = html;
                this._render();
            });
        });
    }

    /**
     * Apply speaker labels the diarizer revised for earlier lines, as
     * [{ seg, speaker }] with segments returned by addOriginal. One render.
     */
    setSpeakers(updates) {
        if (!updates?.length) return;
        for (const { seg, speaker } of updates) {
            seg.speaker = speaker;
            if (seg._logRef) seg._logRef.speaker = speaker;
        }
        this._render();
    }

    /** No translation is coming (failed, or no translator): show the original as final. */
    markUntranslated(segRef) {
        if (!segRef || segRef.status !== 'original') return;
        segRef.status = 'untranslated';
        if (segRef._logRef) segRef._logRef.status = 'untranslated';
        this._render();
    }

    /** Label shown when the speaker changes; colored per speaker number. */
    _speakerLabel(speaker, tag = 'div') {
        const n = Number(speaker);
        const label = Number.isFinite(n) ? `Người ${n}` : `${this._esc(String(speaker))}`;
        const colorClass = Number.isFinite(n) ? ` spk-${((n - 1) % 8 + 8) % 8}` : '';
        return `<${tag} class="speaker-label${colorClass}">${label}</${tag}>`;
    }

    /**
     * Apply a translation. Pass the segment returned by addOriginal to pair
     * exactly; concurrent translations can land out of order, so falling back
     * to "oldest untranslated" would cross-wire the panels.
     */
    addTranslation(text, segRef) {
        if (segRef && !this.segments.includes(segRef)) {
            // Its line was cleared or trimmed off screen. Record the translation
            // on it anyway, but never hand it to some other pending line.
            segRef.translation = text;
            segRef.status = 'translated';
            if (segRef._logRef) {
                segRef._logRef.translation = text;
                segRef._logRef.status = 'translated';
            }
            return segRef;
        }
        let seg = (segRef && segRef.status === 'original')
            ? segRef
            : this.segments.find(s => s.status === 'original');
        if (seg) {
            seg.translation = text;
            seg.status = 'translated';
            // Mirror update in sessionLog via the direct reference captured
            // at addOriginal time (fallback to createdAt for older entries).
            const logSeg = seg._logRef || this.sessionLog.find(
                s => s.status === 'original' && s.createdAt === seg.createdAt
            );
            if (logSeg) {
                logSeg.translation = text;
                logSeg.status = 'translated';
            }
        } else {
            seg = {
                original: '',
                translation: text,
                status: 'translated',
                speaker: null,
                createdAt: Date.now(),
            };
            this.segments.push(seg);
            const logSeg = { ...seg };
            this.sessionLog.push(logSeg);
            seg._logRef = logSeg;
        }
        this._render();
        return seg;
    }

    /**
     * Replace the translation text of a segment previously returned by
     * addTranslation (context polish pass rewrites finals async).
     */
    updateTranslation(segRef, newText) {
        if (!segRef || !newText) return;
        segRef.translation = newText;
        if (segRef._logRef) segRef._logRef.translation = newText;
        this._render();
    }

    /**
     * Update provisional (in-progress) text
     */
    setProvisional(text, speaker, language) {
        this._removeListening();
        this.provisionalText = text;
        this.provisionalSpeaker = speaker || null;
        this.provisionalLanguage = language || null;
        // Soniox's and Whisper's provisional stream IS the source-language ASR —
        // annotate it. For split-stream providers (OpenAI/Gemini) provisionalText
        // is the target language; their source goes through setSourceProvisional.
        if (this._provider === 'soniox' || this._provider === 'whisper') {
            this._annotateProvisional(text, 'main');
        }
        this._render();
    }

    /**
     * Clear provisional text
     */
    clearProvisional() {
        this.provisionalText = '';
        this.provisionalSpeaker = null;
        this.provisionalLanguage = null;
        this._render();
    }

    /**
     * Set source-side provisional (OpenAI Realtime only). Renders on the source
     * panel in dual view; ignored in single view (which shows target only).
     */
    setSourceProvisional(text) {
        this._removeListening();
        this.sourceProvisionalText = text || '';
        this._annotateProvisional(this.sourceProvisionalText, 'src');
        this._render();
    }

    /**
     * Async furigana for streaming text. Converts the snapshot passed in and
     * applies it only if that exact text is still the live provisional value
     * (deltas arrive fast; stale conversions are dropped). Capped so a very
     * long unfinalized stream can't burn CPU on every delta.
     */
    _annotateProvisional(text, slot) {
        if (!text || text.length > 2000 || !hasKanji(text)) return;
        ensureFurigana().then((ok) => {
            if (!ok) return;
            toRubyHtml(text).then((html) => {
                const current = slot === 'src' ? this.sourceProvisionalText : this.provisionalText;
                if (current === text) {
                    this._provRuby[slot] = { forText: text, html };
                    this._render();
                }
            });
        });
    }

    /** Provisional HTML for a slot: ruby when the cache matches, else escaped. */
    _provHtml(slot, text) {
        const entry = this._provRuby[slot];
        return entry && entry.forText === text ? entry.html : this._esc(text);
    }

    clearSourceProvisional() {
        this.sourceProvisionalText = '';
        this._render();
    }

    /**
     * Check if there is any content to display
     */
    hasContent() {
        return this.segments.length > 0 || this.provisionalText ||
            !!this.container.querySelector('.listening-indicator');
    }

    /**
     * Show placeholder state
     */
    showPlaceholder() {
        this.container.innerHTML = `
      <div class="transcript-placeholder">
        <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" opacity="0.4">
          <path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z"/>
          <path d="M19 10v2a7 7 0 0 1-14 0v-2"/>
          <line x1="12" y1="19" x2="12" y2="23"/>
          <line x1="8" y1="23" x2="16" y2="23"/>
        </svg>
        <p>Press ▶ to start translating</p>
        <p class="shortcut-hint">⌘ Enter</p>
      </div>
    `;
        this.segments = [];
        this.sessionLog = [];
        this.provisionalText = '';
        this.provisionalSpeaker = null;
        this.provisionalLanguage = null;
        this.currentSpeaker = null;
        this.currentLanguage = null;
        this.lastConfidence = null;
        this.contentEl = null;
        this._pinned = true;
    }

    /**
     * Show listening state
     */
    showListening() {
        // Remove existing indicators first (prevent duplicates)
        this.container.querySelectorAll('.listening-indicator').forEach(el => el.remove());

        const placeholder = this.container.querySelector('.transcript-placeholder');
        if (placeholder) placeholder.remove();

        this._ensureContent();

        const indicator = document.createElement('div');
        indicator.className = 'listening-indicator';
        indicator.innerHTML = `
            <div class="listening-waves">
                <span></span><span></span><span></span><span></span><span></span>
            </div>
            <p>Listening...</p>
        `;
        this.contentEl.appendChild(indicator);
    }

    /**
     * Show status message in transcript area (e.g. loading model)
     */
    showStatusMessage(message) {
        this._ensureContent();
        let statusEl = this.contentEl.querySelector('.pipeline-status');
        if (!statusEl) {
            statusEl = document.createElement('div');
            statusEl.className = 'pipeline-status';
            statusEl.style.cssText = 'text-align:center; padding:8px; color:rgba(255,255,255,0.5); font-size:13px;';
            this.contentEl.appendChild(statusEl);
        }
        statusEl.textContent = message;
    }

    /**
     * Remove status message
     */
    removeStatusMessage() {
        if (this.contentEl) {
            const statusEl = this.contentEl.querySelector('.pipeline-status');
            if (statusEl) statusEl.remove();
        }
    }

    /**
     * Get transcript as plain text for copying
     */
    getPlainText() {
        let lines = [];
        for (const seg of this.segments) {
            const who = seg.speaker ? `Người ${seg.speaker}: ` : '';
            if (seg.original) lines.push(who + seg.original);
            if (seg.translation) lines.push(seg.original ? seg.translation : who + seg.translation);
            if (seg.original || seg.translation) lines.push('');
        }
        if (this.provisionalText) lines.push(this.provisionalText);
        return lines.join('\n').trim();
    }

    /**
     * Get formatted content for saving to file (markdown with metadata)
     */
    getFormattedContent(metadata = {}) {
        if (this.segments.length === 0) return null;

        const lines = [];

        // Metadata header
        lines.push('---');
        lines.push(`date: ${new Date().toISOString()}`);
        if (metadata.model) lines.push(`model: ${metadata.model}`);
        if (metadata.sourceLang) lines.push(`source_language: ${metadata.sourceLang}`);
        if (metadata.targetLang) lines.push(`target_language: ${metadata.targetLang}`);
        if (metadata.duration) lines.push(`recording_duration: ${metadata.duration}`);
        if (metadata.audioSource) lines.push(`audio_source: ${metadata.audioSource}`);
        lines.push(`segments: ${this.segments.length}`);
        lines.push('---');
        lines.push('');

        // Transcript entries
        for (const seg of this.segments) {
            if (seg.speaker) lines.push(`**Người ${seg.speaker}:**`);
            if (seg.original) lines.push(`> ${seg.original}`);
            if (seg.translation) lines.push(seg.translation);
            lines.push('');
        }

        return lines.join('\n').trim();
    }

    /**
     * Check if there are segments to save
     */
    hasSegments() {
        return this.segments.length > 0;
    }

    /**
     * Check if sessionLog has content (full session, not display buffer)
     */
    hasSessionContent() {
        return this.sessionLog.length > 0;
    }

    /**
     * Get full session text from sessionLog (never trimmed).
     * Returns formatted markdown with all segments.
     */
    getFullSessionText(metadata = {}) {
        if (this.sessionLog.length === 0) return null;

        const lines = [];

        // YAML frontmatter
        lines.push('---');
        const now = new Date();
        lines.push(`date: ${now.toISOString().slice(0, 10)}`);
        lines.push(`time: ${now.toTimeString().slice(0, 8)}`);
        if (metadata.duration) lines.push(`duration: ${metadata.duration}`);
        if (metadata.sourceLang) lines.push(`source_lang: ${metadata.sourceLang}`);
        if (metadata.targetLang) lines.push(`target_lang: ${metadata.targetLang}`);
        if (metadata.mode) lines.push(`mode: ${metadata.mode}`);
        if (metadata.audioSource) lines.push(`audio_source: ${metadata.audioSource}`);
        if (metadata.model) lines.push(`model: ${metadata.model}`);
        lines.push(`segments: ${this.sessionLog.length}`);
        lines.push('---');
        lines.push('');

        // Transcript entries
        for (const seg of this.sessionLog) {
            if (seg.speaker) lines.push(`**Người ${seg.speaker}:**`);
            if (seg.original) lines.push(`> ${seg.original}`);
            if (seg.translation) lines.push(seg.translation);
            lines.push('');
        }

        return lines.join('\n').trim();
    }

    /**
     * Clear session log (call after saving)
     */
    clearSession() {
        this.sessionLog = [];
    }

    /**
     * Clear display buffer only (segments array).
     * sessionLog is NOT cleared — use clearSession() explicitly.
     */
    clear() {
        this.container.innerHTML = '';
        this.segments = [];
        this.provisionalText = '';
        this.provisionalSpeaker = null;
        this.provisionalLanguage = null;
        this.currentSpeaker = null;
        this.currentLanguage = null;
        this.lastConfidence = null;
        this.contentEl = null;
        this._pinned = true;
    }

    /**
     * Update confidence score
     */
    setConfidence(confidence) {
        this.lastConfidence = confidence;
    }

    // ─── Internal ──────────────────────────────────────────

    _ensureContent() {
        if (!this.contentEl) {
            this.container.innerHTML = '';
            this.contentEl = document.createElement('div');
            this.contentEl.className = 'transcript-flow';
            this.container.appendChild(this.contentEl);
        }
    }

    _removeListening() {
        const indicator = this.container.querySelector('.listening-indicator');
        if (indicator) indicator.remove();
    }

    _render() {
        this._ensureContent();
        this._trimSegments();

        // Detect a NEW finalized segment before rendering, so the renderer can
        // fade in just that line. Comparing against the last-rendered count
        // (not a boolean) keeps re-renders (provisional deltas, furigana
        // arriving, polish updates) from replaying the animation.
        const translatedCount = this.segments.filter(s => s.status === 'translated').length;
        this._animateNewest = translatedCount > (this._lastTranslatedCount || 0);
        this._lastTranslatedCount = translatedCount;

        if (this.viewMode === 'dual') {
            this._renderDual();
        } else {
            this._renderSingle();
        }
        this._animateNewest = false;
    }

    /** Fade in the last finalized row matching `selector` after an innerHTML swap. */
    _applyNewSegAnimation(selector) {
        if (!this._animateNewest) return;
        const matches = this.contentEl.querySelectorAll(selector);
        if (matches.length) matches[matches.length - 1].classList.add('seg-new');
    }

    _renderSingle() {
        let html = '';
        let lastRenderedSpeaker = null;
        let lastRenderedLang = null;

        for (const seg of this.segments) {
            // Speaker label
            if (seg.speaker && seg.speaker !== lastRenderedSpeaker) {
                html += this._speakerLabel(seg.speaker, 'span') + ' ';
                lastRenderedSpeaker = seg.speaker;
            }

            // Language badge
            if (seg.language && seg.language !== lastRenderedLang) {
                html += `<span class="lang-badge">${this._langEmoji(seg.language)}</span> `;
                lastRenderedLang = seg.language;
            }

            if (seg.status === 'translated' && seg.translation) {
                const confidenceClass = (seg.confidence !== null && seg.confidence < 0.7) ? ' low-confidence' : '';
                const inner = `<div class="seg-translated${confidenceClass}">${this._sentenceLines(this._esc(seg.translation))}</div>`;
                html += `<div class="seg-block">${this._withCopyBtn(seg.translation, inner)}</div>`;
            }
            else if (seg.original && (seg.status === 'untranslated' || !this.expectTranslation)) {
                const inner = `<div class="seg-translated">${this._sentenceLines(this._srcHtml(seg))}</div>`;
                html += `<div class="seg-block">${this._withCopyBtn(seg.original, inner)}</div>`;
            }
            // Otherwise an 'original' is still waiting for its translation.
        }

        if (this.provisionalText) {
            if (this.provisionalSpeaker && this.provisionalSpeaker !== lastRenderedSpeaker) {
                html += this._speakerLabel(this.provisionalSpeaker, 'span') + ' ';
            }
            if (this.provisionalLanguage && this.provisionalLanguage !== lastRenderedLang) {
                html += `<span class="lang-badge">${this._langEmoji(this.provisionalLanguage)}</span> `;
            }
            // OpenAI splits source/target streams: when sourceProvisionalText is
            // present, provisionalText is already the translated stream → render
            // as bright translated text. Gemini Live Translate is target-first —
            // provisionalText is always the target language. Soniox uses
            // provisionalText for source ASR → keep dim italic.
            const isTargetStream = this.sourceProvisionalText || this.provider === 'gemini';
            const cls = isTargetStream ? 'seg-translated' : 'seg-provisional';
            const provHtml = isTargetStream
                ? this._esc(this.provisionalText)
                : this._provHtml('main', this.provisionalText);
            html += `<div class="seg-block seg-block-live"><div class="${cls}">${this._sentenceLines(provHtml)}</div></div>`;
        }

        this.contentEl.innerHTML = html;
        this._applyNewSegAnimation('.seg-block:not(.seg-block-live)');
        this._smartScroll();
    }

    _renderDual() {
        // Remember the user's offset in pixels from the bottom, not in
        // scrollTop: the panels are about to be replaced, and their content
        // grows, so a pixel offset survives the re-render where a raw
        // scrollTop would not.
        const oldSrcPanel = this.contentEl.querySelector('.panel-source');
        const oldTgtPanel = this.contentEl.querySelector('.panel-translation');
        const srcFromBottom = oldSrcPanel ? oldSrcPanel.scrollHeight - oldSrcPanel.scrollTop : 0;
        const tgtFromBottom = oldTgtPanel ? oldTgtPanel.scrollHeight - oldTgtPanel.scrollTop : 0;

        let srcHtml = '';
        let tgtHtml = '';
        let lastSpeaker = null;
        let lastLang = null;

        for (const seg of this.segments) {
            let speakerHtml = '';
            if (seg.speaker && seg.speaker !== lastSpeaker) {
                speakerHtml = this._speakerLabel(seg.speaker);
                lastSpeaker = seg.speaker;
            }

            let langHtml = '';
            if (seg.language && seg.language !== lastLang) {
                langHtml = `<span class="lang-badge">${this._langEmoji(seg.language)}</span> `;
                lastLang = seg.language;
            }

            if (seg.status === 'translated' && seg.translation) {
                const confidenceClass = (seg.confidence !== null && seg.confidence < 0.7) ? ' low-confidence' : '';
                srcHtml += speakerHtml + langHtml;
                srcHtml += this._withCopyBtn(seg.original, `<div class="seg-text">${this._sentenceLines(this._srcHtml(seg))}</div>`);
                tgtHtml += speakerHtml ? '<div class="speaker-label">&nbsp;</div>' : '';
                tgtHtml += this._withCopyBtn(seg.translation, `<div class="seg-text${confidenceClass}">${this._sentenceLines(this._esc(seg.translation))}</div>`);
            } else if ((seg.status === 'original' || seg.status === 'untranslated') && seg.original) {
                const waiting = seg.status === 'original' && this.expectTranslation;
                srcHtml += speakerHtml + langHtml;
                srcHtml += this._withCopyBtn(seg.original, `<div class="seg-text${waiting ? ' pending' : ''}">${this._sentenceLines(this._srcHtml(seg))}</div>`);
                if (waiting) {
                    tgtHtml += speakerHtml ? '<div class="speaker-label">&nbsp;</div>' : '';
                    tgtHtml += `<div class="seg-text pending">...</div>`;
                }
            }
        }

        // Providers feed provisional text differently:
        // - Soniox: provisionalText is the source-language ASR (no separate source channel).
        // - OpenAI Realtime / Gemini Live Translate: sourceProvisionalText is
        //   source ASR; provisionalText is target.
        // Use explicit provider flag — checking !!sourceProvisionalText fails when
        // the source stream lags behind translation, dumping target deltas into the source panel.
        if (this.sourceProvisionalText || this.provisionalText) {
            const usesSplitStreams = this.provider === 'openai' || this.provider === 'gemini';
            const srcText = usesSplitStreams ? this.sourceProvisionalText : this.provisionalText;
            const srcSlot = usesSplitStreams ? 'src' : 'main';
            const tgtText = usesSplitStreams ? this.provisionalText : '';
            if (srcText) {
                srcHtml += `<div class="seg-text pending">${this._sentenceLines(this._provHtml(srcSlot, srcText))}</div>`;
            }
            if (tgtText || this.expectTranslation) {
                tgtHtml += `<div class="seg-text pending">${tgtText ? this._sentenceLines(this._esc(tgtText)) : '...'}</div>`;
            }
        }

        this.contentEl.innerHTML = `
            <div class="panel-source">${srcHtml}</div>
            <div class="panel-translation">${tgtHtml}</div>
        `;
        this._applyNewSegAnimation('.panel-translation .seg-row');
        this._applyNewSegAnimation('.panel-source .seg-row');

        // Restore scroll. Pinned → stick to the bottom; scrolled up → keep the
        // same distance from the bottom so the same lines stay in view.
        const srcPanel = this.contentEl.querySelector('.panel-source');
        const tgtPanel = this.contentEl.querySelector('.panel-translation');
        if (this._pinned) {
            this._pinScroll();
        } else {
            if (srcPanel) srcPanel.scrollTop = Math.max(0, srcPanel.scrollHeight - srcFromBottom);
            if (tgtPanel) tgtPanel.scrollTop = Math.max(0, tgtPanel.scrollHeight - tgtFromBottom);
        }
    }

    _smartScroll() {
        if (this._pinned) this._pinScroll();
    }

    _trimSegments() {
        let totalLen = 0;
        for (const seg of this.segments) {
            totalLen += (seg.translation || seg.original || '').length;
        }
        while (totalLen > this.maxChars && this.segments.length > 2) {
            const removed = this.segments.shift();
            totalLen -= (removed.translation || removed.original || '').length;
        }
    }

    /**
     * Remove stale original segments that never received translation.
     * - Originals older than 10s are removed
     * - Max 3 pending originals allowed (oldest dropped)
     */
    _cleanupStaleOriginals() {
        // Whisper pairs every original with its own translation request (and
        // marks failures), so an original is never orphaned — pruning here only
        // deleted real transcript, e.g. everything after 10s without a Gemini key.
        if (this.provider === 'whisper') return;
        const now = Date.now();
        const STALE_MS = 10000; // 10 seconds
        const MAX_PENDING = 3;

        // Remove originals older than STALE_MS
        this.segments = this.segments.filter(seg => {
            if (seg.status === 'original' && (now - seg.createdAt) > STALE_MS) {
                return false; // drop stale
            }
            return true;
        });

        // If still too many pending originals, drop oldest
        let pending = this.segments.filter(s => s.status === 'original');
        while (pending.length > MAX_PENDING) {
            const oldest = pending.shift();
            const idx = this.segments.indexOf(oldest);
            if (idx !== -1) this.segments.splice(idx, 1);
        }
    }

    _esc(text) {
        const div = document.createElement('div');
        div.textContent = text;
        return div.innerHTML;
    }

    /** Escape for safe embedding inside a double-quoted HTML attribute (_esc alone leaves `"` unescaped). */
    _escAttr(text) {
        return this._esc(text).replace(/"/g, '&quot;');
    }

    /** Hover-reveal copy button wrapping the given inner HTML; click copies `rawText` verbatim. */
    _withCopyBtn(rawText, innerHtml, extraClass = '') {
        if (!rawText) return innerHtml;
        return (
            `<div class="seg-row ${extraClass}">` +
            innerHtml +
            `<button type="button" class="seg-copy-btn" title="Copy" data-copy-text="${this._escAttr(rawText)}"></button>` +
            `</div>`
        );
    }

    _onCopyClick(e) {
        const btn = e.target.closest('.seg-copy-btn');
        if (!btn) return;
        const text = btn.dataset.copyText;
        if (!text || !navigator.clipboard) return;
        navigator.clipboard.writeText(text).then(() => {
            btn.classList.add('copied');
            setTimeout(() => btn.classList.remove('copied'), 900);
        }).catch(() => {});
    }

    /**
     * Source-panel HTML for a segment: furigana ruby markup when available
     * (set async by _annotateFurigana), otherwise escaped plain text.
     */
    _srcHtml(seg) {
        return seg.originalRuby || this._esc(seg.original || '');
    }

    /**
     * Gemini turns often lump several sentences into one segment — break the
     * display (not the data) so each sentence sits on its own line. Operates
     * on already-safe HTML; sentence enders never occur inside our tags.
     */
    _sentenceLines(html) {
        if (this.provider !== 'gemini' && this.provider !== 'whisper') return html;
        return html
            .replace(/([。．！？])\s*/g, '$1<br>')
            .replace(/([.!?])\s+/g, '$1<br>')
            .replace(/(<br>)+$/, '');
    }

    /**
     * Get language flag emoji + code
     */
    _langEmoji(langCode) {
        const flags = {
            'en': '🇬🇧', 'ja': '🇯🇵', 'ko': '🇰🇷', 'zh': '🇨🇳',
            'vi': '🇻🇳', 'fr': '🇫🇷', 'de': '🇩🇪', 'es': '🇪🇸',
            'th': '🇹🇭', 'id': '🇮🇩', 'pt': '🇵🇹', 'ru': '🇷🇺',
            'ar': '🇸🇦', 'hi': '🇮🇳', 'it': '🇮🇹', 'nl': '🇳🇱',
            'pl': '🇵🇱', 'tr': '🇹🇷', 'sv': '🇸🇪', 'da': '🇩🇰',
            'no': '🇳🇴', 'fi': '🇫🇮', 'el': '🇬🇷', 'cs': '🇨🇿',
            'ro': '🇷🇴', 'hu': '🇭🇺', 'uk': '🇺🇦', 'he': '🇮🇱',
            'ms': '🇲🇾', 'tl': '🇵🇭', 'bn': '🇧🇩', 'ta': '🇱🇰',
        };
        const flag = flags[langCode] || '🌐';
        return `${flag} ${langCode.toUpperCase()}`;
    }
}
