# Whisper Desktop

App Windows hiện phụ đề tiếng Nhật trực tiếp từ âm thanh máy hoặc micro, kèm bản dịch tiếng Việt và nhãn người nói.

- Nhận dạng: Kanaria v1.0 chạy offline trên CPU (mặc định), hoặc Gemini Transcribe Live.
- Dịch: Gemini Flash-Lite, cần API key. Không có key thì app chỉ hiện tiếng Nhật.

## Cài trên máy mới

Cần Windows 10/11 x64, không cần GPU rời:

- [Git](https://git-scm.com/) và [Node.js](https://nodejs.org/) 20 trở lên
- [Rust](https://rustup.rs/) bản stable, toolchain `x86_64-pc-windows-msvc`
- Visual Studio Build Tools với workload "Desktop development with C++"
- WebView2 Runtime (Windows 11 có sẵn)

Trong thư mục repo:

```powershell
npm ci
npm run models   # tải khoảng 320 MB vào models/, có kiểm tra checksum
npm run dev      # build lần đầu mất vài phút
```

Nhập Gemini API key trong app ở phần Cài đặt. Key lưu ở `%APPDATA%\com.whisper.desktop\settings.json`, không nằm trong repo.

## Kiểm tra

```powershell
npm test
cargo test --manifest-path src-tauri/Cargo.toml
```

## Build bản dùng hằng ngày

```powershell
npm run build -- --no-bundle
```

File chạy nằm ở `src-tauri/target/release/whisper-desktop.exe`. Bộ cài của Tauri chưa kèm `models/`, nên hãy chạy file này ngay trong repo, hoặc đặt thư mục `models/` cạnh file exe.
