mod audio;
mod commands;
mod paths;
mod settings;
mod speaker;

use audio::microphone::MicCapture;
use audio::SystemAudioCapture;
use commands::asr::AsrState;
use commands::audio::AudioState;
use settings::{Settings, SettingsState};
use speaker::SpeakerState;
use std::sync::Mutex;

#[tauri::command]
fn get_platform_info() -> String {
    format!(
        r#"{{"os":"{}","arch":"{}","version":"1.0.0"}}"#,
        std::env::consts::OS,
        std::env::consts::ARCH
    )
}

#[tauri::command]
fn exit_app(app: tauri::AppHandle) {
    app.exit(0);
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let initial_settings = Settings::load();

    tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
        .setup(|_app| {
            #[cfg(desktop)]
            {
                _app.handle().plugin(tauri_plugin_process::init())?;
            }
            Ok(())
        })
        .manage(SettingsState(Mutex::new(initial_settings)))
        .manage(AudioState {
            system_audio: Mutex::new(SystemAudioCapture::new()),
            microphone: Mutex::new(MicCapture::new()),
            active_receiver: Mutex::new(None),
        })
        .manage(AsrState::default())
        .manage(SpeakerState::default())
        .invoke_handler(tauri::generate_handler![
            commands::settings::get_settings,
            commands::settings::save_settings,
            commands::audio::start_capture,
            commands::audio::stop_capture,
            commands::audio::check_permissions,
            commands::transcript::save_transcript,
            commands::transcript::open_transcript_dir,
            commands::transcript::list_transcripts,
            commands::transcript::read_transcript,
            commands::session_store::save_session,
            commands::session_store::list_sessions,
            commands::session_store::read_session,
            commands::session_store::read_legacy_session,
            commands::session_store::delete_session,
            commands::session_store::update_session_title,
            commands::session_store::export_session_srt,
            commands::session_store::export_session_txt,
            commands::session_store::search_sessions,
            commands::asr::asr_load,
            commands::asr::asr_transcribe_pcm,
            speaker::speaker_reset,
            speaker::speaker_configure,
            get_platform_info,
            exit_app,
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
