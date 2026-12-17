/**
 * App — main application controller for Whisper Desktop
 * Japanese speech-to-text (local Kanaria or Gemini Live) with JP→VI translation
 */

import { settingsManager } from './settings.js';
import { TranscriptUI } from './ui.js';
import { SttClient, endingClass } from './stt-client.js';
import { geminiTranslate, isRateLimited } from './gemini-translate.js';
import { sessionStore } from './session-store.js';
import {
    initShell, setLiveBadge, bindMenu, initWindowModes,
    startAutoHideWatch, stopAutoHideWatch, toggleManualCompact, isAutoHideEnabled, setAutoHideEnabled,
} from './ui-shell.js';

const { invoke, Channel } = window.__TAURI__.core;
const { getCurrentWindow } = window.__TAURI__.window;

const ENGINE_NAMES = { local: 'Kanaria v1.0', gemini: 'Gemini Transcribe Live' };

/** Gemini STT needs the key; without one the local model does the work. */
function activeEngine(settings) {
    return settings.stt_engine === 'gemini' && settings.gemini_api_key ? 'gemini' : 'local';
}

class App {
    constructor() {
        this.isRunning = false;
        this.isStarting = false;
        this.currentSource = 'microphone'; // 'system' | 'microphone' | 'both'
        this.transcriptUI = null;
        this.sttClient = null;
        this.appWindow = getCurrentWindow();
        this.recordingStartTime = null;
        this.sessionStartTime = null;
        this.isPinned = true;
        this.isCompact = false;
        this._closing = false;
        this._recentSegments = [];      // last N segments for Gemini context
        this._speakerRefs = new Map();  // diarizer segment id → { ui, log } for relabels
        this._speakerConfigKey = null;  // "sensitivity|count" last sent to the diarizer
        this._pendingTranslations = new Set(); // in-flight Gemini calls
        this._ahead = null;             // { text, promise } translation started before the commit
    }

    async init() {
        // Load settings
        await settingsManager.load();

        // Init transcript UI
        const transcriptContainer = document.getElementById('transcript-content');
        this.transcriptUI = new TranscriptUI(transcriptContainer);

        // Init session store — JP→VI is the only supported mode
        const initSettings = settingsManager.get();
        sessionStore.init({
            engine: activeEngine(initSettings),
            sourceLang: 'ja',
            targetLang: 'vi',
        });

        // The first Start after launch continues this session rather than
        // starting a new one, so apply the saved speaker settings here as well.
        this._resetSpeakers(initSettings);

        // Apply saved settings to UI
        this._applySettings(initSettings);

        // Bind event listeners
        this._bindEvents();

        // Bind keyboard shortcuts
        this._bindKeyboardShortcuts();

        // Close hooks
        await this._bindCloseHooks();

        // Subscribe to settings changes
        settingsManager.onChange((settings) => this._applySettings(settings));

        // Init shell navigation & window mode
        initShell();
        document.addEventListener('activity-changed', (e) => this._onActivityChanged(e.detail));
        initWindowModes(this.appWindow);

        console.log('⚡ Whisper Desktop v1.0.0 initialized');
    }

    // ─── Event Binding ──────────────────────────────────────

    _bindEvents() {
        // Settings button
        document.getElementById('btn-settings').addEventListener('click', () => {
            this._showView('settings');
        });

        // Back from settings
        document.getElementById('btn-back').addEventListener('click', () => {
            this._showView('overlay');
        });

        // Back from session viewer to session list
        document.getElementById('btn-session-back-to-list').addEventListener('click', () => {
            document.getElementById('sessions-list-panel').style.display = '';
            document.getElementById('session-viewer').style.display = 'none';
        });

        // Copy session content
        document.getElementById('btn-session-copy').addEventListener('click', async () => {
            const content = document.getElementById('session-viewer-content')?.textContent || '';
            if (content) {
                await navigator.clipboard.writeText(content);
                this._showToast('Đã sao chép vào bộ nhớ tạm', 'success');
            }
        });

        // Session search box
        const searchInput = document.getElementById('input-session-search');
        if (searchInput) {
            let t;
            searchInput.addEventListener('input', (e) => {
                clearTimeout(t);
                const q = e.target.value;
                t = setTimeout(() => this._showSessions(q), 200);
            });
        }

        // Edit session title
        document.getElementById('btn-session-edit-title')?.addEventListener('click', async () => {
            const cur = this._currentViewedSession;
            if (!cur || cur.isLegacy) return;
            const titleEl = document.getElementById('session-viewer-title');
            const oldTitle = titleEl?.textContent || '';
            const newTitle = prompt('Đổi tên phiên:', oldTitle);
            if (newTitle == null || newTitle === oldTitle) return;
            try {
                await invoke('update_session_title', { id: cur.id, title: newTitle });
                if (titleEl) titleEl.textContent = newTitle;
                this._showToast('Đã đổi tên', 'success');
            } catch (err) {
                this._showToast(`Lỗi: ${err}`, 'error');
            }
        });

        // Export session
        document.getElementById('btn-session-export-srt')?.addEventListener('click', () => this._exportCurrentSession('srt'));
        document.getElementById('btn-session-export-txt')?.addEventListener('click', () => this._exportCurrentSession('txt'));

        // Close button
        document.getElementById('btn-close').addEventListener('click', async () => {
            await this.appWindow.close();
        });

        // Pin/Unpin button
        document.getElementById('btn-pin').addEventListener('click', () => {
            this._togglePin();
        });

        // Compact mode button
        document.getElementById('btn-compact').addEventListener('click', () => {
            this._toggleCompact();
        });

        // Number of speakers (quick control; also in Settings)
        document.getElementById('select-speaker-count-quick')?.addEventListener('change', (e) => {
            settingsManager.save({ speaker_count: parseInt(e.target.value, 10) || 0 });
        });

        // Font size quick controls
        document.getElementById('btn-font-up').addEventListener('click', () => this._adjustFontSize(2));
        document.getElementById('btn-font-down').addEventListener('click', () => this._adjustFontSize(-2));

        // Color dot controls
        document.querySelectorAll('.color-dot').forEach(dot => {
            dot.addEventListener('click', () => {
                document.querySelectorAll('.color-dot').forEach(d => d.classList.remove('active'));
                dot.classList.add('active');
                const color = dot.dataset.color;
                this.transcriptUI.configure({ fontColor: color });
            });
        });

        // Start/Stop button
        document.getElementById('btn-start').addEventListener('click', async () => {
            if (this.isStarting) return;
            try {
                if (this.isRunning) {
                    await this.stopSession();
                } else {
                    this.isStarting = true;
                    await this.start();
                }
            } catch (err) {
                console.error('[App] Start/Stop error:', err);
                this._showToast(`Lỗi: ${err}`, 'error');
                this.isRunning = false;
                this._updateStartButton();
                this._updateStatus('error');
            } finally {
                this.isStarting = false;
            }
        });

        // Pause button
        document.getElementById('btn-pause')?.addEventListener('click', async () => {
            if (this.isStarting || !this.isRunning) return;
            try {
                await this.pause();
            } catch (err) {
                console.error('[App] Pause error:', err);
                this._showToast(`Lỗi: ${err}`, 'error');
            }
        });

        // Audio source dropdown
        document.getElementById('select-audio-source')?.addEventListener('change', (e) => {
            this._setSource(e.target.value);
        });

        // Clear button
        document.getElementById('btn-clear').addEventListener('click', () => {
            this.transcriptUI.clear();
            this.transcriptUI.showPlaceholder();
            this.recordingStartTime = null;
        });

        // Copy transcript button
        document.getElementById('btn-copy').addEventListener('click', async () => {
            const text = this.transcriptUI.getPlainText();
            if (text) {
                await navigator.clipboard.writeText(text);
                this._showToast('Đã sao chép văn bản', 'success');
            } else {
                this._showToast('Chưa có nội dung để sao chép', 'info');
            }
        });

        // Open saved transcripts folder
        document.getElementById('btn-open-transcripts').addEventListener('click', async () => {
            try {
                await invoke('open_transcript_dir');
            } catch (err) {
                this._showToast('Lỗi mở thư mục: ' + err, 'error');
            }
        });

        // Overflow menu (⋯)
        this._moreMenu = bindMenu('btn-more', 'more-menu');
        ['btn-copy', 'btn-clear', 'btn-compact', 'btn-shortcuts'].forEach((id) => {
            document.getElementById(id)?.addEventListener('click', () => this._moreMenu.close());
        });

        // Shortcut sheet
        const sheet = document.getElementById('shortcut-sheet');
        const toggleSheet = (show) => { if (sheet) sheet.style.display = show ? '' : 'none'; };
        document.getElementById('btn-shortcuts')?.addEventListener('click', () => toggleSheet(true));
        sheet?.addEventListener('click', (e) => { if (e.target === sheet) toggleSheet(false); });
        this._toggleShortcutSheet = toggleSheet;

        // Auto-hide toolbar toggle
        const autoHideBtn = document.getElementById('btn-auto-hide');
        const renderAutoHide = () => {
            if (autoHideBtn) {
                autoHideBtn.textContent = `${isAutoHideEnabled() ? '✓' : '　'} Tự ẩn khi đang chạy`;
            }
        };
        renderAutoHide();
        autoHideBtn?.addEventListener('click', () => {
            setAutoHideEnabled(!isAutoHideEnabled());
            renderAutoHide();
        });

        // Save settings button
        document.getElementById('btn-save-settings').addEventListener('click', () => {
            this._saveSettingsFromForm();
        });
        document.getElementById('btn-save-settings-top')?.addEventListener('click', () => {
            this._saveSettingsFromForm();
        });

        // Slider live values
        document.getElementById('range-opacity').addEventListener('input', (e) => {
            document.getElementById('opacity-value').textContent = `${e.target.value}%`;
        });
        document.getElementById('range-font-size').addEventListener('input', (e) => {
            document.getElementById('font-size-value').textContent = `${e.target.value}px`;
        });
        document.getElementById('range-max-lines').addEventListener('input', (e) => {
            document.getElementById('max-lines-value').textContent = e.target.value;
        });
    }

    // ─── Keyboard Shortcuts ─────────────────────────────────

    _bindKeyboardShortcuts() {
        document.addEventListener('keydown', (e) => {
            if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA' || e.target.tagName === 'SELECT') {
                return;
            }

            // Cmd/Ctrl + Enter: Start/Stop
            if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
                e.preventDefault();
                if (this.isStarting) return;
                (async () => {
                    try {
                        if (this.isRunning) {
                            await this.stopSession();
                        } else {
                            this.isStarting = true;
                            await this.start();
                        }
                    } catch (err) {
                        this._showToast(`Lỗi: ${err}`, 'error');
                        this.isRunning = false;
                        this._updateStartButton();
                        this._updateStatus('error');
                    } finally {
                        this.isStarting = false;
                    }
                })();
            }

            // Escape: Back to overlay / close modal
            if (e.key === 'Escape') {
                e.preventDefault();
                const sheet = document.getElementById('shortcut-sheet');
                if (sheet && sheet.style.display !== 'none') {
                    this._toggleShortcutSheet?.(false);
                    return;
                }
                const settingsVisible = document.getElementById('settings-view').classList.contains('active');
                if (settingsVisible) {
                    this._showView('overlay');
                }
            }

            // "?": shortcut sheet
            if (e.key === '?' && !e.metaKey && !e.ctrlKey) {
                e.preventDefault();
                this._toggleShortcutSheet?.(true);
            }

            // Cmd/Ctrl + ,: Open settings
            if ((e.metaKey || e.ctrlKey) && e.key === ',') {
                e.preventDefault();
                this._showView('settings');
            }

            // Cmd/Ctrl + 1/2/3: Audio source
            if ((e.metaKey || e.ctrlKey) && e.key === '1') {
                e.preventDefault();
                this._setSource('system');
            }
            if ((e.metaKey || e.ctrlKey) && e.key === '2') {
                e.preventDefault();
                this._setSource('microphone');
            }
            if ((e.metaKey || e.ctrlKey) && e.key === '3') {
                e.preventDefault();
                this._setSource('both');
            }

            // Cmd/Ctrl + P: Toggle Pin
            if ((e.metaKey || e.ctrlKey) && e.key === 'p') {
                e.preventDefault();
                this._togglePin();
            }

            // Cmd/Ctrl + D: Toggle Compact
            if ((e.metaKey || e.ctrlKey) && e.key === 'd') {
                e.preventDefault();
                this._toggleCompact();
            }
        });
    }

    _showView(view) {
        document.getElementById('overlay-view').classList.toggle('active', view === 'overlay');
        document.getElementById('settings-view').classList.toggle('active', view === 'settings');

        if (view === 'settings') {
            this._populateSettingsForm();
        }
    }

    _populateSettingsForm() {
        const s = settingsManager.get();
        document.getElementById('select-stt-engine').value = s.stt_engine || 'local';

        const geminiKey = document.getElementById('input-gemini-key');
        if (geminiKey && s.gemini_api_key) geminiKey.value = s.gemini_api_key;

        const vocab = document.getElementById('input-vocabulary');
        if (vocab) vocab.value = s.vocabulary || '';
        const diarize = document.getElementById('check-diarization');
        if (diarize) diarize.checked = s.diarization !== false;
        const sensitivity = document.getElementById('select-speaker-sensitivity');
        if (sensitivity) sensitivity.value = s.speaker_sensitivity || 'medium';
        const count = document.getElementById('select-speaker-count');
        if (count) count.value = String(s.speaker_count || 0);

        const radioValue = s.audio_source || 'system';
        const radio = document.querySelector(`input[name="audio-source"][value="${radioValue}"]`);
        if (radio) radio.checked = true;

        const opacityPercent = Math.round((s.overlay_opacity || 0.85) * 100);
        document.getElementById('range-opacity').value = opacityPercent;
        document.getElementById('opacity-value').textContent = `${opacityPercent}%`;

        document.getElementById('range-font-size').value = s.font_size || 16;
        document.getElementById('font-size-value').textContent = `${s.font_size || 16}px`;

        document.getElementById('range-max-lines').value = s.max_lines || 6;
        document.getElementById('max-lines-value').textContent = s.max_lines || 6;
    }

    async _saveSettingsFromForm() {
        const settings = {
            stt_engine: document.getElementById('select-stt-engine').value,
            gemini_api_key: document.getElementById('input-gemini-key')?.value || '',
            vocabulary: document.getElementById('input-vocabulary')?.value.trim() || '',
            diarization: document.getElementById('check-diarization')?.checked ?? true,
            speaker_sensitivity: document.getElementById('select-speaker-sensitivity')?.value || 'medium',
            speaker_count: parseInt(document.getElementById('select-speaker-count')?.value, 10) || 0,
            audio_source: document.querySelector('input[name="audio-source"]:checked')?.value || 'system',
            overlay_opacity: parseInt(document.getElementById('range-opacity').value) / 100,
            font_size: parseInt(document.getElementById('range-font-size').value),
            max_lines: parseInt(document.getElementById('range-max-lines').value),
        };

        try {
            await settingsManager.save(settings);
            this._showToast('Đã lưu cài đặt', 'success');
            this._showView('overlay');
        } catch (err) {
            this._showToast(`Lỗi lưu cài đặt: ${err}`, 'error');
        }
    }

    _applySettings(settings) {
        const overlayView = document.getElementById('overlay-view');
        if (overlayView) overlayView.style.opacity = settings.overlay_opacity || 0.85;

        const langEl = document.getElementById('live-lang');
        if (langEl) {
            langEl.textContent = settings.gemini_api_key ? '🇯🇵 ja → 🇻🇳 vi' : '🇯🇵 ja';
        }

        const engineLabel = document.getElementById('engine-label');
        if (engineLabel) {
            engineLabel.textContent = `⚡ ${ENGINE_NAMES[activeEngine(settings)]}`;
        }

        if (this.transcriptUI) {
            this.transcriptUI.configure({
                maxLines: settings.max_lines || 6,
                fontSize: settings.font_size || 16,
                expectTranslation: !!settings.gemini_api_key,
            });
        }

        this.currentSource = settings.audio_source || 'microphone';
        const sourceSelect = document.getElementById('select-audio-source');
        if (sourceSelect) sourceSelect.value = this.currentSource;

        const countSelect = document.getElementById('select-speaker-count-quick');
        if (countSelect) countSelect.value = String(settings.speaker_count || 0);
        this._syncSpeakerConfig(settings);
    }

    // ─── Speakers ───────────────────────────────────────────

    _speakerParams(settings) {
        return {
            sensitivity: settings.speaker_sensitivity || 'medium',
            count: parseInt(settings.speaker_count, 10) || 0,
        };
    }

    /** New session: the diarizer forgets its speakers. */
    async _resetSpeakers(settings) {
        const params = this._speakerParams(settings);
        this._speakerRefs.clear();
        this._speakerConfigKey = `${params.sensitivity}|${params.count}`;
        try {
            await invoke('speaker_reset', params);
        } catch (err) {
            console.warn('[App] speaker_reset failed:', err);
        }
    }

    /**
     * Count or sensitivity changed: apply it to the running session. Setting
     * the count to 2 folds a spurious "Người 3" into the others right away.
     */
    _syncSpeakerConfig(settings) {
        const params = this._speakerParams(settings);
        const key = `${params.sensitivity}|${params.count}`;
        if (key === this._speakerConfigKey) return;
        this._speakerConfigKey = key;
        const configure = () => invoke('speaker_configure', params);
        // While transcribing, queue behind in-flight commits so their older
        // relabels can't land after (and undo) these.
        (this.sttClient ? this.sttClient.runInOrder(configure) : configure())
            .then((relabel) => this._applyRelabels(relabel))
            .catch((err) => console.warn('[App] speaker_configure failed:', err));
    }

    /** The diarizer revised earlier lines: [[segmentId, speaker], ...]. */
    _applyRelabels(pairs) {
        if (!Array.isArray(pairs) || pairs.length === 0) return;
        const updates = [];
        for (const [id, speaker] of pairs) {
            const ref = this._speakerRefs.get(id);
            if (!ref) continue;
            updates.push({ seg: ref.ui, speaker });
            sessionStore.setSegmentSpeaker(ref.log, speaker);
        }
        this.transcriptUI.setSpeakers(updates);
    }

    // ─── Start/Stop Session ─────────────────────────────────

    async start() {
        const settings = settingsManager.get();
        const engine = activeEngine(settings);
        console.log('[App] Starting session, engine:', engine, 'source:', this.currentSource);
        if (engine !== settings.stt_engine) {
            this._showToast('Gemini STT cần API key — đang dùng Kanaria trên máy', 'info');
        }

        this.isRunning = true;
        this._updateStartButton();
        if (!this.recordingStartTime) this.recordingStartTime = Date.now();

        if (!this.sessionStartTime) {
            this.sessionStartTime = new Date();
        }

        const isNewSession = sessionStore.ended;
        if (isNewSession) {
            sessionStore.init({
                engine,
                sourceLang: 'ja',
                targetLang: 'vi',
            });
            // Speaker numbers are per session; a Resume keeps them.
            await this._resetSpeakers(settings);
        }

        sessionStore.beginChunk({
            engine,
            sourceLang: 'ja',
            targetLang: 'vi',
        });

        if (isNewSession) this.transcriptUI.clearSession();
        if (isNewSession || !this.transcriptUI.hasContent()) {
            this.transcriptUI.clear();
            this.transcriptUI.showListening();
        }

        this._updateStatus('connecting');

        // Dual-panel view: Japanese source (left) + Vietnamese translation (right)
        this.transcriptUI.configure({ viewMode: 'dual' });
        // To the UI: provisional text is the Japanese source, lines pair one to one.
        this.transcriptUI.provider = 'whisper';
        this._ahead = null;

        this.sttClient = new SttClient();
        this.sttClient.onSegment = (originalText, meta) => this._onTranscribed(originalText, meta);
        // Live preview of the utterance still being spoken, so text lands as it
        // is said rather than one block at the end.
        this.sttClient.onPartial = (text) => {
            if (text) this.transcriptUI.setProvisional(text);
            else this.transcriptUI.clearProvisional();
        };
        this.sttClient.onSettled = (text) => this._translateAhead(text);
        this.sttClient.onFallback = (reason) => {
            this._showToast(`Gemini STT lỗi (${reason}) — tạm dùng Kanaria trên máy`, 'error');
        };
        this.sttClient.onStatusChange = (status) => {
            if (status === 'ready') this._updateStatus('connected');
            else if (status === 'starting') this._updateStatus('connecting');
            else if (status === 'error') this._updateStatus('error');
        };
        this.sttClient.onError = (err) => {
            this._showToast(`Lỗi nhận dạng: ${err}`, 'error');
            this._updateStatus('error');
        };

        try {
            await this.sttClient.connect({
                geminiKey: engine === 'gemini' ? settings.gemini_api_key : '',
                vocabulary: settings.vocabulary || '',
                diarize: settings.diarization !== false,
            });
        } catch (err) {
            this._showToast(`Không thể khởi động nhận dạng: ${err}`, 'error');
            await this.pause();
            return;
        }

        // Start Audio Capture via WASAPI/cpal
        try {
            const channel = new Channel();
            channel.onmessage = (pcmData) => {
                this.sttClient?.feedAudio(pcmData);
            };
            console.log('[App] Starting capture for:', this.currentSource);
            await invoke('start_capture', {
                source: this.currentSource,
                channel,
            });
            this._updateStatus('connected');
        } catch (err) {
            console.error('Audio capture error:', err);
            this._showToast(`Lỗi thu âm: ${err}`, 'error');
            await this.pause();
        }
    }

    async pause() {
        this.isRunning = false;
        this._updateStartButton();

        try {
            await invoke('stop_capture');
        } catch (err) {
            console.error('Failed to stop capture:', err);
        }

        if (this.sttClient) {
            await this.sttClient.drain(); // transcribe the tail before tearing down
            this.sttClient.disconnect();
            this.sttClient = null;
        }

        this._updateStatus('disconnected');

        // Let the tail of the pipeline land before persisting: the last
        // segments' translations are still in flight.
        await Promise.allSettled([...this._pendingTranslations]);

        sessionStore.endChunk();
        const result = await sessionStore.persist();
        if (result === 'saved') {
            const n = sessionStore.totalSegmentCount();
            this._showToast(`Đã lưu ${n} đoạn văn bản`, 'success');
        }
    }

    /**
     * Start translating while the pause is still being timed, so the Vietnamese
     * lands with (or right after) the Japanese. A clause left open will most
     * likely grow, so it isn't worth a request.
     */
    _translateAhead(text) {
        const apiKey = settingsManager.get().gemini_api_key;
        if (!apiKey || !text || text === this._ahead?.text) return;
        if (endingClass(text) === 'open' || isRateLimited()) return;
        this._ahead = { text, promise: this._requestTranslation(apiKey, text) };
    }

    _requestTranslation(apiKey, text) {
        return geminiTranslate({ apiKey, text, history: this._recentSegments });
    }

    async _translate(apiKey, text) {
        const ahead = this._ahead;
        this._ahead = null;
        const early = ahead?.text === text ? await ahead.promise : null;
        return early || this._requestTranslation(apiKey, text);
    }

    /**
     * A segment is final: render the Japanese source immediately, then
     * translate it with Gemini and fill the right panel when the answer lands.
     * The translation never blocks the next segment's transcription.
     */
    _onTranscribed(originalText, { speaker = null, segmentId = null, relabel = [] } = {}) {
        // The diarizer re-clusters the session on every line; apply what it
        // revised before adding the new one.
        this._applyRelabels(relabel);
        const seg = this.transcriptUI.addOriginal(originalText, speaker);
        const log = sessionStore.addSegment(originalText, '', speaker);
        if (segmentId != null) this._speakerRefs.set(segmentId, { ui: seg, log });

        const apiKey = settingsManager.get().gemini_api_key;
        if (!apiKey) {
            // Without a key the right panel would sit on "..." forever with no
            // explanation. Say why once per session, not once per segment.
            if (!this._warnedNoKey) {
                this._warnedNoKey = true;
                this._showToast('Chưa có Gemini API key — chỉ hiển thị tiếng Nhật', 'info');
            }
            this.transcriptUI.markUntranslated(seg);
            return;
        }

        const p = this._translate(apiKey, originalText).then((translated) => {
            // geminiTranslate reports failures (network, HTTP, timeout) as null.
            if (!translated) {
                this.transcriptUI.markUntranslated(seg);
                return;
            }
            this.transcriptUI.addTranslation(translated, seg);
            sessionStore.updateSegmentTgt(log, translated);
            this._recentSegments.push({ src: originalText, tgt: translated });
            if (this._recentSegments.length > 6) this._recentSegments.shift();
        }).catch((err) => {
            console.warn('[App] Translate failed:', err);
            this.transcriptUI.markUntranslated(seg);
        }).finally(() => {
            this._pendingTranslations.delete(p);
        });
        this._pendingTranslations.add(p);
    }

    async stopSession() {
        await this.pause();
        try {
            await sessionStore.endSession();
        } catch (err) {
            console.error('Failed to end session:', err);
        }
        this.recordingStartTime = null;
        this.sessionStartTime = null;
    }

    _setSource(source) {
        this.currentSource = source;
        const select = document.getElementById('select-audio-source');
        if (select) select.value = source;
        settingsManager.save({ audio_source: source });
        if (this.isRunning) {
            this._showToast(`Đổi nguồn sang: ${source}. Khởi động lại luồng...`, 'info');
            this.pause().then(() => this.start());
        }
    }

    _updateStartButton() {
        const btn = document.getElementById('btn-start');
        const iconPlay = document.getElementById('icon-play');
        const iconStop = document.getElementById('icon-stop');
        const label = document.getElementById('btn-start-label');

        btn.classList.toggle('recording', this.isRunning);
        iconPlay.style.display = this.isRunning ? 'none' : 'block';
        iconStop.style.display = this.isRunning ? 'block' : 'none';
        if (label) label.textContent = this.isRunning ? 'Dừng' : 'Bắt đầu';

        const btnPause = document.getElementById('btn-pause');
        if (btnPause) btnPause.disabled = !this.isRunning;
    }

    _updateStatus(status) {
        const dot = document.getElementById('status-indicator');
        const text = document.getElementById('status-text');
        dot.className = 'status-dot';

        switch (status) {
            case 'connecting':
                dot.classList.add('connecting');
                text.textContent = 'Đang khởi động...';
                break;
            case 'connected':
                dot.classList.add('connected');
                text.textContent = 'Đang nghe';
                break;
            case 'disconnected':
                dot.classList.add('disconnected');
                text.textContent = 'Sẵn sàng';
                break;
            case 'error':
                dot.classList.add('error');
                text.textContent = 'Lỗi';
                break;
        }

        setLiveBadge(this.isRunning);
        if (this.isRunning) startAutoHideWatch();
        else stopAutoHideWatch();
    }

    _togglePin() {
        this.isPinned = !this.isPinned;
        this.appWindow.setAlwaysOnTop(this.isPinned);
        document.getElementById('btn-pin')?.classList.toggle('active', this.isPinned);
        this._showToast(this.isPinned ? 'Đã ghim cửa sổ' : 'Đã bỏ ghim', 'info');
    }

    _toggleCompact() {
        const compact = toggleManualCompact();
        this._showToast(compact ? 'Chế độ Compact' : 'Chế độ đầy đủ', 'info');
    }

    _adjustFontSize(delta) {
        const current = parseInt(document.getElementById('font-size-display')?.textContent || '16');
        const next = Math.max(12, Math.min(64, current + delta));
        document.getElementById('font-size-display').textContent = next;
        this.transcriptUI.configure({ fontSize: next });
        settingsManager.save({ font_size: next });
    }

    _showToast(msg, type = 'info') {
        const existing = document.querySelector('.app-toast');
        if (existing) existing.remove();

        const toast = document.createElement('div');
        toast.className = `app-toast toast-${type}`;
        toast.textContent = msg;
        document.body.appendChild(toast);

        setTimeout(() => toast.classList.add('visible'), 10);
        setTimeout(() => {
            toast.classList.remove('visible');
            setTimeout(() => toast.remove(), 300);
        }, 3000);
    }

    // ─── Sessions Library ───────────────────────────────────

    _onActivityChanged({ activity }) {
        if (activity === 'library') this._showSessions();
    }

    async _showSessions(query = '') {
        const listEl = document.getElementById('sessions-list');
        if (!listEl) return;
        listEl.innerHTML = '<div class="sessions-loading">Đang tải lịch sử...</div>';

        try {
            const sessions = query
                ? await invoke('search_sessions', { query })
                : await invoke('list_sessions');

            if (!sessions || sessions.length === 0) {
                listEl.innerHTML = '<div class="sessions-empty">Chưa có phiên ghi âm nào</div>';
                return;
            }

            listEl.innerHTML = sessions.map(s => this._renderSessionItem(s)).join('');
            listEl.querySelectorAll('.session-item').forEach(item => {
                item.addEventListener('click', (e) => {
                    if (e.target.closest('.session-delete-btn')) return;
                    this._openSession(item.dataset.id, item.dataset.legacy === '1');
                });
            });
            listEl.querySelectorAll('.session-delete-btn').forEach(btn => {
                btn.addEventListener('click', async (e) => {
                    e.stopPropagation();
                    const id = btn.dataset.id;
                    if (id === sessionStore.id) {
                        this._showToast('Không thể xóa phiên đang hoạt động', 'error');
                        return;
                    }
                    if (!confirm('Xóa phiên ghi âm này?')) return;
                    try {
                        await invoke('delete_session', { id });
                        await this._showSessions();
                    } catch (err) {
                        this._showToast(`Xóa thất bại: ${err}`, 'error');
                    }
                });
            });
        } catch (err) {
            listEl.innerHTML = `<div class="sessions-empty">Lỗi: ${this._esc(err)}</div>`;
        }
    }

    _renderSessionItem(s) {
        const title = this._esc(s.title || 'Phiên chưa đặt tên');
        const created = this._esc(s.created_at || '').slice(0, 16);
        const duration = this._formatSeconds(s.duration_sec || 0);
        const engineBadge = `<span class="session-badge badge-engine">${this._esc(ENGINE_NAMES[s.engine] || 'Whisper')}</span>`;
        const segCount = s.segment_count > 0 ? `<span class="session-meta-dim">${s.segment_count} câu</span>` : '';
        const delBtn = `<button class="session-delete-btn" title="Xóa" data-id="${this._escAttr(s.id)}">×</button>`;
        return `<div class="session-item" data-id="${this._escAttr(s.id)}" data-legacy="0">
            <div class="session-item-row1">
                <span class="session-item-title">${title}</span>
                ${delBtn}
            </div>
            <div class="session-item-row2">
                ${engineBadge}
                <span class="session-meta-dim">${created}</span>
                ${duration ? `<span class="session-meta-dim">${duration}</span>` : ''}
                ${segCount}
            </div>
        </div>`;
    }

    async _openSession(id, isLegacy = false) {
        const listPanel = document.getElementById('sessions-list-panel');
        const viewer = document.getElementById('session-viewer');
        const title = document.getElementById('session-viewer-title');
        const content = document.getElementById('session-viewer-content');

        if (listPanel) listPanel.style.display = 'none';
        if (viewer) viewer.style.display = '';
        if (title) title.textContent = id;
        if (content) content.textContent = 'Đang tải...';
        this._currentViewedSession = { id, isLegacy };

        try {
            const result = await invoke('read_session', { id });
            if (content) content.textContent = result.md;
            if (title) title.textContent = result.json.title || id;
        } catch (err) {
            if (content) content.textContent = `Lỗi tải phiên: ${err}`;
        }
    }

    async _exportCurrentSession(format) {
        const cur = this._currentViewedSession;
        if (!cur) return;
        try {
            const cmd = format === 'srt' ? 'export_session_srt' : 'export_session_txt';
            const text = await invoke(cmd, { id: cur.id });
            const blob = new Blob([text], { type: 'text/plain;charset=utf-8' });
            const url = URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = `${cur.id}.${format}`;
            document.body.appendChild(a);
            a.click();
            document.body.removeChild(a);
            URL.revokeObjectURL(url);
            this._showToast(`Đã xuất file .${format}`, 'success');
        } catch (err) {
            this._showToast(`Xuất file thất bại: ${err}`, 'error');
        }
    }

    _formatSeconds(sec) {
        if (!sec) return '';
        const m = Math.floor(sec / 60);
        const s = sec % 60;
        return `${m}m ${s}s`;
    }

    _esc(str) {
        return String(str ?? '')
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;');
    }

    _escAttr(str) {
        return String(str ?? '').replace(/"/g, '&quot;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
    }

    async _bindCloseHooks() {
        await this.appWindow.onCloseRequested(async (event) => {
            if (this._closing) return;
            this._closing = true;
            event.preventDefault();
            try { await sessionStore.endSession(); } catch {}
            try { await invoke('stop_capture'); } catch {}
            try { await invoke('exit_app'); } catch {
                try { await this.appWindow.destroy(); } catch {}
            }
        });
    }
}

// Start application
const app = new App();
window.addEventListener('DOMContentLoaded', () => {
    app.init();
});
