#include "app_gui.h"
#include "constants.h"
#include "gpu_compute.h"
#include "simd_dsp.h"

#include <psapi.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>

namespace {

const astro::GpuDeviceInfo& get_cached_gpu_compute_info() {
    static const astro::GpuDeviceInfo info =
        astro::GpuComputeEngine::instance().ensure_initialized(astro::GpuBackendPreference::Auto);
    return info;
}

void format_rec_mmss(double seconds, char* out, size_t out_sz) {
    if (!out || out_sz == 0) return;
    const int total = static_cast<int>(std::max(0.0, std::floor(seconds)));
    const int h = total / 3600;
    const int m = (total % 3600) / 60;
    const int s = total % 60;
    if (h > 0) {
        std::snprintf(out, out_sz, "%d:%02d:%02d", h, m, s);
    } else {
        std::snprintf(out, out_sz, "%02d:%02d", m, s);
    }
}

} // namespace

AppGui::AppGui()
    : writer_(ui_obs::win_fs::get_default_recordings_dir()),
      waterfall_(SdrConstants::DEFAULT_WATERFALL_WIDTH, SdrConstants::DEFAULT_WATERFALL_HEIGHT),
      record_panel_(sdr_, dsp_, writer_, waterfall_, state_),
      analyze_panel_(state_)
{
    cached_simd_name_ = SimdDsp::get_simd_level_name();

    // Route live SDR packets into real-time FFT + async CS16 recorder
    sdr_.add_sample_callback([this](const uint8_t* data, size_t len) {
        dsp_.feed_samples(data, len);
        writer_.feed_samples(data, len);
    });
    sdr_.set_freq_changed_callback([this](uint64_t) {
        dsp_.flush();
    });

    sdr_.initialize(false, 0);
    sdr_.start_streaming();
    record_panel_.sync_device_selection();

    setup_observatory_theme();
    load_fonts();
}

AppGui::~AppGui() {
    sdr_.clear_sample_callbacks();
    sdr_.set_freq_changed_callback(nullptr);
    sdr_.shutdown();
    writer_.stop_recording();
    release_d3d_resources();
}

void AppGui::set_owner_hwnd(HWND hwnd) {
    analyze_panel_.set_owner_hwnd(hwnd);
}

void AppGui::set_dx11_info(const std::string& adapter_name, bool is_warp) {
    dx11_adapter_name_ = adapter_name.empty() ? "DirectX 11" : adapter_name;
    dx11_is_warp_ = is_warp;
}

void AppGui::setup_observatory_theme() {
    ui_obs::apply_observatory_slate_style(ImGui::GetStyle().FontScaleDpi);
}

void AppGui::load_fonts() {
    ImGuiIO& io = ImGui::GetIO();
    io.Fonts->Clear();

    wchar_t win_dir_w[MAX_PATH] = {};
    UINT len = GetWindowsDirectoryW(win_dir_w, MAX_PATH);
    std::filesystem::path fonts_dir = (len > 0 && len < MAX_PATH)
        ? (std::filesystem::path(win_dir_w) / "Fonts")
        : std::filesystem::path("C:/Windows/Fonts");

    auto try_load = [&](const char* filename, float size_px, float raster_mult = 1.12f) -> ImFont* {
        std::filesystem::path p = fonts_dir / filename;
        std::error_code ec;
        if (std::filesystem::exists(p, ec)) {
            std::string utf8_p = ui_obs::win_fs::wide_to_utf8(p.c_str());
            if (!utf8_p.empty()) {
                ImFontConfig cfg;
                cfg.OversampleH = 2;
                cfg.OversampleV = 1;
                cfg.PixelSnapH = true;
                cfg.RasterizerMultiply = raster_mult;
                return io.Fonts->AddFontFromFileTTF(utf8_p.c_str(), std::round(size_px), &cfg);
            }
        }
        return nullptr;
    };

    // High-legibility technical UI & telemetry font stack (Calibri / Segoe UI Semibold + Bold + Consolas)
    fonts_.regular  = try_load("calibri.ttf", 16.0f, 1.16f);
    if (!fonts_.regular) {
        fonts_.regular = try_load("seguisb.ttf", 15.0f, 1.12f);
    }
    if (!fonts_.regular) {
        fonts_.regular = try_load("segoeui.ttf", 15.0f, 1.18f);
    }

    fonts_.semibold = try_load("calibrib.ttf", 16.0f, 1.08f);
    if (!fonts_.semibold) {
        fonts_.semibold = try_load("segoeuib.ttf", 15.0f, 1.08f);
    }
    if (!fonts_.semibold) {
        fonts_.semibold = try_load("seguisb.ttf", 16.0f, 1.12f);
    }

    // Crisp static TrueType monospace for numeric telemetry, axes, and KPI readouts
    fonts_.mono     = try_load("consola.ttf", 14.0f, 1.15f);
    if (!fonts_.mono) {
        fonts_.mono = try_load("CascadiaMono.ttf", 14.0f, 1.12f);
    }

    if (!fonts_.regular) {
        fonts_.regular = io.Fonts->AddFontDefault();
    }
    if (!fonts_.semibold) fonts_.semibold = fonts_.regular;
    if (!fonts_.mono)     fonts_.mono     = fonts_.regular;

    io.FontDefault = fonts_.regular;

    record_panel_.set_fonts(fonts_);
    analyze_panel_.set_fonts(fonts_);
}

void AppGui::init_d3d_resources(ID3D11Device* device) {
    d3d_device_ = device;
    record_panel_.init_d3d_resources(device);
    analyze_panel_.init_d3d_resources(device);
}

void AppGui::release_d3d_resources() {
    record_panel_.release_d3d_resources();
    analyze_panel_.release_d3d_resources();
}

size_t AppGui::poll_process_memory_mb() {
    auto now = std::chrono::steady_clock::now();
    if (last_ram_poll_.time_since_epoch().count() != 0) {
        auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - last_ram_poll_).count();
        if (elapsed_ms < 500) {
            return cached_ram_mb_;
        }
    }
    last_ram_poll_ = now;
    PROCESS_MEMORY_COUNTERS_EX pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof(pmc))) {
        cached_ram_mb_ = static_cast<size_t>(pmc.WorkingSetSize / (1024 * 1024));
    }
    return cached_ram_mb_;
}

void AppGui::render_top_navigation_bar(float width, float height) {
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ui_obs::palette::HeaderBg);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(ui_obs::dp(14.0f), 0.0f));
    ImGui::BeginChild("##ObsTopNav", ImVec2(width, height), false,
                      ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);

    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImVec2 win_pos = ImGui::GetWindowPos();
    dl->AddLineH(win_pos.x, win_pos.x + width, win_pos.y + height - 1.0f,
                 ui_obs::palette::U32(ui_obs::palette::BorderSubtle), 1.0f);

    const float mid_y = win_pos.y + height * 0.5f;

    // 1. Left Brand & Frequency Reference
    ui_obs::icons::draw_dish(dl, ImVec2(win_pos.x + ui_obs::dp(22.0f), mid_y),
                             ui_obs::dp(8.5f), ui_obs::palette::U32(ui_obs::palette::Cyan));
    float brand_right_local = 0.0f;
    {
        ui_obs::ScopedFont title_f(fonts_.semibold, 15.0f);
        ImGui::SetCursorPos(ImVec2(ui_obs::dp(38.0f), (height - ImGui::GetTextLineHeight()) * 0.5f));
        ImGui::TextColored(ui_obs::palette::TextPrimary, "HYDROGEN");
        brand_right_local = ImGui::GetItemRectMax().x - win_pos.x;
    }

    if (width >= ui_obs::dp(900.0f)) {
        ui_obs::ScopedFont tag_f(fonts_.mono, 11.0f);
        const char* band_txt = "21 cm";
        const ImVec2 bsz = ImGui::CalcTextSize(band_txt);
        const float bpad_x = ui_obs::dp(6.0f);
        const float pill_w = bsz.x + bpad_x * 2.0f;
        const float pill_h = std::max(ui_obs::dp(18.0f), bsz.y + ui_obs::dp(4.0f));
        const float px = std::floor(win_pos.x + brand_right_local + ui_obs::dp(8.0f));
        const float py = std::floor(mid_y - pill_h * 0.5f);
        const ImVec2 pmin(px, py);
        const ImVec2 pmax(px + pill_w, py + pill_h);

        dl->AddRectFilled(pmin, pmax, ui_obs::palette::U32(ui_obs::palette::BgWell),
                          ui_obs::dp(3.0f), ImDrawFlags_RoundAll);
        dl->AddRect(pmin, pmax, ui_obs::palette::U32(ui_obs::palette::BorderSubtle),
                    ui_obs::dp(3.0f), 1.0f, ImDrawFlags_RoundAll);
        dl->AddText(ImVec2(std::floor(px + bpad_x), std::floor(mid_y - bsz.y * 0.5f - 0.5f)),
                    ui_obs::palette::U32(ui_obs::palette::Cyan, 0.90f), band_txt);
        brand_right_local = pmax.x - win_pos.x;

        if (width >= ui_obs::dp(1060.0f)) {
            ui_obs::ScopedFont freq_f(fonts_.mono, 11.5f);
            const char* freq_txt = "1420.4 MHz";
            const ImVec2 fsz = ImGui::CalcTextSize(freq_txt);
            const float fx = std::floor(pmax.x + ui_obs::dp(8.0f));
            dl->AddText(ImVec2(fx, std::floor(mid_y - fsz.y * 0.5f - 0.5f)),
                        ui_obs::palette::U32(ui_obs::palette::TextMuted), freq_txt);
            brand_right_local = (fx + fsz.x) - win_pos.x;
        }
    }

    const float div_x = win_pos.x + brand_right_local + ui_obs::dp(14.0f);
    dl->AddLineV(div_x, win_pos.y + ui_obs::dp(11.0f), win_pos.y + height - ui_obs::dp(11.0f),
                 ui_obs::palette::U32(ui_obs::palette::BorderSubtle), 1.0f);

    // 2. Right Global Status Indicator & Live Recording Chip (visible across all tabs)
    const bool is_rec = writer_.is_recording();
    const bool is_ana = analyze_panel_.is_analyzing();
    const bool is_live = sdr_.is_streaming();

    static RecordingStats s_rec_stats;
    static std::chrono::steady_clock::time_point s_rec_poll{};
    static bool s_have_rec_stats = false;

    const float right_x = win_pos.x + width - ui_obs::dp(14.0f);
    float right_limit = right_x;

    if (is_rec) {
        const auto now = std::chrono::steady_clock::now();
        if (!s_have_rec_stats ||
            std::chrono::duration_cast<std::chrono::milliseconds>(now - s_rec_poll).count() >= 200) {
            s_rec_stats = writer_.get_stats();
            s_rec_poll = now;
            s_have_rec_stats = true;
        }

        const float chip_h = ui_obs::dp(24.0f);
        const float chip_y = std::floor(mid_y - chip_h * 0.5f);

        // Compact clickable Stop button on the far right
        float stop_left_x = right_x;
        {
            ui_obs::ScopedFont bf(fonts_.semibold, 12.0f);
            const char* stop_txt = "Stop";
            const ImVec2 stsz = ImGui::CalcTextSize(stop_txt);
            const float stop_pad_x = ui_obs::dp(8.0f);
            const float icon_slot = ui_obs::dp(12.0f);
            const float stop_w = stop_pad_x * 2.0f + icon_slot + stsz.x;
            const ImVec2 smin(std::floor(right_x - stop_w), chip_y);
            const ImVec2 smax(smin.x + stop_w, smin.y + chip_h);
            stop_left_x = smin.x;

            ImGui::SetCursorScreenPos(smin);
            const bool stop_clicked = ImGui::InvisibleButton("##TopRecStopBtn", ImVec2(stop_w, chip_h));
            const bool stop_hov = ImGui::IsItemHovered();
            const bool stop_act = ImGui::IsItemActive();
            if (stop_hov) {
                ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                ui_obs::widgets::SetWrappedTooltip(
                    "Stop the active CS16 recording and finalize metadata sidecar files.");
            }

            const ImU32 bg_col = stop_act ? ui_obs::palette::U32(ui_obs::palette::Red, 0.36f)
                               : (stop_hov ? ui_obs::palette::U32(ui_obs::palette::Red, 0.26f)
                                           : ui_obs::palette::U32(ui_obs::palette::Red, 0.16f));
            const ImU32 bd_col = stop_hov ? ui_obs::palette::U32(ui_obs::palette::Red, 0.90f)
                                          : ui_obs::palette::U32(ui_obs::palette::Red, 0.58f);
            dl->AddRectFilled(smin, smax, bg_col, ui_obs::dp(4.0f), ImDrawFlags_RoundAll);
            dl->AddRect(smin, smax, bd_col, ui_obs::dp(4.0f), 1.0f, ImDrawFlags_RoundAll);
            ui_obs::icons::draw_stop_square(
                dl, ImVec2(smin.x + stop_pad_x + ui_obs::dp(4.0f), mid_y),
                ui_obs::dp(5.5f), ui_obs::palette::U32(ui_obs::palette::Red));
            dl->AddText(ImVec2(std::floor(smin.x + stop_pad_x + icon_slot), std::floor(mid_y - stsz.y * 0.5f - 0.5f)),
                        ui_obs::palette::U32(ui_obs::palette::TextPrimary), stop_txt);

            if (stop_clicked) {
                writer_.stop_recording();
                state_.set_recording_active(false);
                const std::string last = writer_.get_last_recorded_filepath();
                if (!last.empty()) {
                    state_.set_last_recorded_file(last);
                }
                s_have_rec_stats = false;
                if (state_.get_section() == AppSection::Analyze) {
                    analyze_panel_.scan_files();
                }
            }
        }

        // Crisp live REC elapsed/countdown chip to the left of Stop
        {
            ui_obs::ScopedFont rf(fonts_.mono, 12.0f);
            char el_buf[24], dur_buf[24], rec_lbl[64];
            format_rec_mmss(s_rec_stats.elapsed_seconds, el_buf, sizeof(el_buf));
            if (s_rec_stats.max_duration_s > 0.5) {
                format_rec_mmss(s_rec_stats.max_duration_s, dur_buf, sizeof(dur_buf));
                std::snprintf(rec_lbl, sizeof(rec_lbl), "REC %s / %s", el_buf, dur_buf);
            } else {
                std::snprintf(rec_lbl, sizeof(rec_lbl), "REC %s", el_buf);
            }

            const ImVec2 rtsz = ImGui::CalcTextSize(rec_lbl);
            const float chip_pad_x = ui_obs::dp(8.0f);
            const float dot_r = ui_obs::dp(3.5f);
            const float dot_slot = ui_obs::dp(12.0f);
            const float chip_w = chip_pad_x * 2.0f + dot_slot + rtsz.x;
            const ImVec2 cmin(std::floor(stop_left_x - ui_obs::dp(6.0f) - chip_w), chip_y);
            const ImVec2 cmax(cmin.x + chip_w, cmin.y + chip_h);

            ImGui::SetCursorScreenPos(cmin);
            ImGui::InvisibleButton("##TopRecChip", ImVec2(chip_w, chip_h));
            if (ImGui::IsItemHovered()) {
                char tip[384];
                if (s_rec_stats.max_duration_s > 0.5) {
                    const double rem = std::max(0.0, s_rec_stats.max_duration_s - s_rec_stats.elapsed_seconds);
                    char rem_buf[24];
                    format_rec_mmss(rem, rem_buf, sizeof(rem_buf));
                    std::snprintf(tip, sizeof(tip),
                                  "Recording: %s\nElapsed: %s  (Remaining: %s)\nWritten: %s  |  Disk Free: %s",
                                  s_rec_stats.filename.c_str(), s_rec_stats.elapsed_str.c_str(), rem_buf,
                                  s_rec_stats.size_str.c_str(), s_rec_stats.free_space_str.c_str());
                } else {
                    std::snprintf(tip, sizeof(tip),
                                  "Recording: %s\nElapsed: %s\nWritten: %s  |  Disk Free: %s",
                                  s_rec_stats.filename.c_str(), s_rec_stats.elapsed_str.c_str(),
                                  s_rec_stats.size_str.c_str(), s_rec_stats.free_space_str.c_str());
                }
                ui_obs::widgets::SetWrappedTooltip(tip, 340.0f);
            }

            dl->AddRectFilled(cmin, cmax, ui_obs::palette::U32(ui_obs::palette::Red, 0.14f),
                              ui_obs::dp(4.0f), ImDrawFlags_RoundAll);
            dl->AddRect(cmin, cmax, ui_obs::palette::U32(ui_obs::palette::Red, 0.52f),
                        ui_obs::dp(4.0f), 1.0f, ImDrawFlags_RoundAll);
            const float pulse = 0.55f + 0.45f * static_cast<float>(std::sin(ImGui::GetTime() * 4.5));
            dl->AddCircleFilled(ImVec2(cmin.x + chip_pad_x + dot_r, mid_y), dot_r,
                                ui_obs::palette::U32(ui_obs::palette::Red, pulse), 12);
            dl->AddText(ImVec2(std::floor(cmin.x + chip_pad_x + dot_slot), std::floor(mid_y - rtsz.y * 0.5f - 0.5f)),
                        ui_obs::palette::U32(ui_obs::palette::TextPrimary), rec_lbl);

            right_limit = cmin.x - ui_obs::dp(12.0f);
        }
    } else {
        s_have_rec_stats = false;

        const char* status_label = "Idle";
        const char* status_tip = "Receiver is idle.";
        ImVec4 status_col = ui_obs::palette::TextMuted;
        if (is_ana) {
            status_label = "Analyzing";
            status_tip = "Streaming FFT & baseline analysis in progress.";
            status_col = ui_obs::palette::Cyan;
        } else if (is_live) {
            if (sdr_.is_simulated()) {
                status_label = "Simulated";
                status_tip = "Streaming from built-in 21 cm H I virtual SDR simulator.";
                status_col = ui_obs::palette::Amber;
            } else {
                status_label = "Live";
                status_tip = "Streaming live I/Q samples from RTL-SDR hardware.";
                status_col = ui_obs::palette::Emerald;
            }
        }

        const float dot_r = ui_obs::dp(3.5f);
        if (width < ui_obs::dp(680.0f)) {
            // Collapse status text cleanly to a dot + tooltip on narrow viewports
            const float hit_sz = ui_obs::dp(18.0f);
            const ImVec2 hmin(std::floor(right_x - hit_sz), std::floor(mid_y - hit_sz * 0.5f));
            ImGui::SetCursorScreenPos(hmin);
            ImGui::InvisibleButton("##TopStatusDot", ImVec2(hit_sz, hit_sz));
            if (ImGui::IsItemHovered()) {
                char tip_buf[160];
                std::snprintf(tip_buf, sizeof(tip_buf), "Status: %s\n%s", status_label, status_tip);
                ui_obs::widgets::SetWrappedTooltip(tip_buf, 260.0f);
            }
            const float dot_x = hmin.x + hit_sz * 0.5f;
            dl->AddCircleFilled(ImVec2(dot_x, mid_y), dot_r, ui_obs::palette::U32(status_col), 12);
            right_limit = hmin.x - ui_obs::dp(10.0f);
        } else {
            ui_obs::ScopedFont st_f(fonts_.regular, 13.0f);
            const ImVec2 tsz = ImGui::CalcTextSize(status_label);
            const float text_x = right_x - tsz.x;
            const float dot_x = text_x - dot_r - ui_obs::dp(7.0f);
            const float hit_left = dot_x - dot_r - ui_obs::dp(4.0f);
            const float hit_h = ui_obs::dp(22.0f);

            ImGui::SetCursorScreenPos(ImVec2(std::floor(hit_left), std::floor(mid_y - hit_h * 0.5f)));
            ImGui::InvisibleButton("##TopStatusBadge", ImVec2(std::max(ui_obs::dp(16.0f), right_x - hit_left), hit_h));
            if (ImGui::IsItemHovered()) {
                ui_obs::widgets::SetWrappedTooltip(status_tip, 260.0f);
            }

            right_limit = dot_x - dot_r - ui_obs::dp(12.0f);
            dl->AddCircleFilled(ImVec2(dot_x, mid_y), dot_r, ui_obs::palette::U32(status_col), 12);
            dl->AddText(ImVec2(std::floor(text_x), std::floor(mid_y - tsz.y * 0.5f - 0.5f)),
                        ui_obs::palette::U32(ui_obs::palette::TextPrimary), status_label);
        }
    }

    // 3. Center Mode Switcher Tabs
    const AppSection active_sec = state_.get_section();
    const int active_tab = (active_sec == AppSection::Record) ? 0 : 1;
    const bool compact_tabs = (width < ui_obs::dp(820.0f));

    const float seg_h = ui_obs::dp(32.0f);
    const float icon_slot = ui_obs::dp(20.0f);
    const float pad_side = compact_tabs ? ui_obs::dp(12.0f) : ui_obs::dp(16.0f);
    const char* label_rec = compact_tabs ? "Live" : "Live Receiver";
    const char* label_ana = "Analyze";
    float w_rec = 0.0f, w_ana = 0.0f;
    {
        ui_obs::ScopedFont seg_f(fonts_.semibold, 14.0f);
        w_rec = icon_slot + ImGui::CalcTextSize(label_rec).x + pad_side * 2.0f;
        w_ana = icon_slot + ImGui::CalcTextSize(label_ana).x + pad_side * 2.0f;
    }
    const float gap = ui_obs::dp(3.0f);
    const float inner_pad = ui_obs::dp(3.0f);
    const float trough_w = w_rec + w_ana + gap + inner_pad * 2.0f;
    const float min_tabs_x = brand_right_local + ui_obs::dp(20.0f);
    const float max_tabs_x = std::max(min_tabs_x, (right_limit - win_pos.x) - trough_w);
    const float tabs_x = std::clamp((width - trough_w) * 0.5f, min_tabs_x, max_tabs_x);

    const ImVec2 tr_min(win_pos.x + tabs_x, win_pos.y + (height - seg_h) * 0.5f);
    const ImVec2 tr_max(tr_min.x + trough_w, tr_min.y + seg_h);
    dl->AddRectFilled(tr_min, tr_max, ui_obs::palette::U32(ui_obs::palette::BgWell), ui_obs::dp(4.0f), ImDrawFlags_RoundAll);
    dl->AddRect(tr_min, tr_max, ui_obs::palette::U32(ui_obs::palette::BorderSubtle), ui_obs::dp(4.0f), 1.0f, ImDrawFlags_RoundAll);

    const float slot0_x = tr_min.x + inner_pad;
    const float slot1_x = slot0_x + w_rec + gap;

    auto draw_seg_slot = [&](const char* btn_id, const char* label, float abs_x, float slot_w,
                             bool selected, bool is_rec_tab) -> bool {
        const float slot_h = seg_h - inner_pad * 2.0f;
        const ImVec2 s_min(abs_x, tr_min.y + inner_pad);
        const ImVec2 s_max(abs_x + slot_w, tr_max.y - inner_pad);

        ImGui::SetCursorScreenPos(s_min);
        const bool clicked = ImGui::InvisibleButton(btn_id, ImVec2(slot_w, slot_h));
        const bool hov = ImGui::IsItemHovered();
        if (hov) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);

        if (selected) {
            dl->AddRectFilled(s_min, s_max, ui_obs::palette::U32(ui_obs::palette::SurfaceAlt),
                              ui_obs::dp(3.0f), ImDrawFlags_RoundAll);
            dl->AddRect(s_min, s_max, ui_obs::palette::U32(ui_obs::palette::Border),
                        ui_obs::dp(3.0f), 1.0f, ImDrawFlags_RoundAll);
            dl->AddLineH(s_min.x + ui_obs::dp(10.0f), s_max.x - ui_obs::dp(10.0f), s_max.y - 1.0f,
                         ui_obs::palette::U32(ui_obs::palette::AccentBlue), ui_obs::dp(2.0f));
        } else if (hov) {
            dl->AddRectFilled(s_min, s_max, ui_obs::palette::U32(ui_obs::palette::SurfaceHover, 0.55f),
                              ui_obs::dp(3.0f), ImDrawFlags_RoundAll);
        }

        ui_obs::ScopedFont seg_f(fonts_.semibold, 14.0f);
        const ImU32 fg = selected ? ui_obs::palette::U32(ui_obs::palette::TextPrimary)
                                  : ui_obs::palette::U32(hov ? ui_obs::palette::TextPrimary : ui_obs::palette::TextMuted);
        const ImVec2 ts = ImGui::CalcTextSize(label);
        const float content_w = icon_slot + ts.x;
        const float cx = abs_x + (slot_w - content_w) * 0.5f;
        const float cy = tr_min.y + seg_h * 0.5f;

        if (is_rec_tab) {
            ui_obs::icons::draw_dish(dl, ImVec2(cx + ui_obs::dp(7.0f), cy), ui_obs::dp(6.5f), fg);
        } else {
            ui_obs::icons::draw_spectrum_peak(dl, ImVec2(cx + ui_obs::dp(7.0f), cy), ui_obs::dp(7.0f), fg);
        }
        dl->AddText(ImVec2(cx + icon_slot, cy - ts.y * 0.5f - 0.5f), fg, label);
        return clicked;
    };

    if (draw_seg_slot("##TabRec", label_rec, slot0_x, w_rec, active_tab == 0, true)) {
        state_.switch_to_record();
    }
    if (draw_seg_slot("##TabAna", label_ana, slot1_x, w_ana, active_tab == 1, false)) {
        state_.set_section(AppSection::Analyze);
    }

    ImGui::EndChild();
    ImGui::PopStyleVar();
    ImGui::PopStyleColor();
}

void AppGui::render_status_bar(float width, float height) {
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ui_obs::palette::HeaderBg);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(ui_obs::dp(12.0f), 0.0f));
    ImGui::BeginChild("##ObsStatusBar", ImVec2(width, height), false,
                      ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);

    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImVec2 win_pos = ImGui::GetWindowPos();
    dl->AddLineH(win_pos.x, win_pos.x + width, win_pos.y,
                 ui_obs::palette::U32(ui_obs::palette::BorderSubtle), 1.0f);

    const AppSection sec = state_.get_section();
    const bool is_rec = writer_.is_recording();
    const bool is_ana = analyze_panel_.is_analyzing();

    const float mid_y = win_pos.y + height * 0.5f;
    auto draw_vdiv = [&](float x) {
        dl->AddLineV(x, win_pos.y + ui_obs::dp(5.0f), win_pos.y + height - ui_obs::dp(5.0f),
                     ui_obs::palette::U32(ui_obs::palette::BorderSubtle), 1.0f);
    };
    auto draw_seg_right = [&](float& rx, const char* txt, const ImVec4& col, bool divider = true) {
        const ImVec2 tsz = ImGui::CalcTextSize(txt);
        rx -= tsz.x;
        dl->AddText(ImVec2(std::floor(rx), std::floor(mid_y - tsz.y * 0.5f - 0.5f)), ui_obs::palette::U32(col), txt);
        rx -= ui_obs::dp(9.0f);
        if (divider) {
            draw_vdiv(rx);
            rx -= ui_obs::dp(9.0f);
        }
    };

    const char* kShortcutsPopupId = "##HydrogenShortcutsPopup";
    float right_cursor = win_pos.x + width - ui_obs::dp(10.0f);
    {
        ui_obs::ScopedFont rf(fonts_.mono, 11.5f);

        // 1. Far-right compact clickable '?' Shortcuts button
        {
            const float btn_w = ui_obs::dp(20.0f);
            const float btn_h = ui_obs::dp(18.0f);
            right_cursor -= btn_w;
            const ImVec2 qmin(std::floor(right_cursor), std::floor(mid_y - btn_h * 0.5f));
            const ImVec2 qmax(qmin.x + btn_w, qmin.y + btn_h);

            ImGui::SetCursorScreenPos(qmin);
            const bool q_clicked = ImGui::InvisibleButton("##StatusShortcutsBtn", ImVec2(btn_w, btn_h));
            const bool q_hov = ImGui::IsItemHovered();
            const bool q_open = ImGui::IsPopupOpen(kShortcutsPopupId);
            if (q_hov) {
                ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                if (!q_open) {
                    ui_obs::widgets::SetWrappedTooltip("Keyboard & mouse shortcuts", 220.0f);
                }
            }

            const ImU32 bg = q_open ? ui_obs::palette::U32(ui_obs::palette::AccentBlue, 0.24f)
                           : (q_hov ? ui_obs::palette::U32(ui_obs::palette::SurfaceHover)
                                    : ui_obs::palette::U32(ui_obs::palette::BgWell));
            const ImU32 bd = q_open ? ui_obs::palette::U32(ui_obs::palette::AccentBlue, 0.80f)
                           : (q_hov ? ui_obs::palette::U32(ui_obs::palette::Border)
                                    : ui_obs::palette::U32(ui_obs::palette::BorderSubtle));
            const ImU32 fg = (q_open || q_hov) ? ui_obs::palette::U32(ui_obs::palette::TextPrimary)
                                               : ui_obs::palette::U32(ui_obs::palette::TextMuted);

            dl->AddRectFilled(qmin, qmax, bg, ui_obs::dp(3.0f), ImDrawFlags_RoundAll);
            dl->AddRect(qmin, qmax, bd, ui_obs::dp(3.0f), 1.0f, ImDrawFlags_RoundAll);
            const ImVec2 qsz = ImGui::CalcTextSize("?");
            dl->AddText(ImVec2(std::floor(qmin.x + (btn_w - qsz.x) * 0.5f),
                               std::floor(qmin.y + (btn_h - qsz.y) * 0.5f - 0.5f)), fg, "?");

            if (q_clicked) {
                ImGui::OpenPopup(kShortcutsPopupId);
            }

            right_cursor -= ui_obs::dp(8.0f);
            draw_vdiv(right_cursor);
            right_cursor -= ui_obs::dp(8.0f);
        }

        // 2. Quick F1/F2 tab shortcuts
        auto draw_shortcut = [&](const char* btn_id, const char* label, bool active) -> bool {
            const ImVec2 tsz = ImGui::CalcTextSize(label);
            right_cursor -= tsz.x;
            const ImVec2 pos(std::floor(right_cursor), std::floor(mid_y - tsz.y * 0.5f - 0.5f));
            ImGui::SetCursorScreenPos(ImVec2(pos.x - ui_obs::dp(3.0f), win_pos.y));
            const bool clicked = ImGui::InvisibleButton(btn_id, ImVec2(tsz.x + ui_obs::dp(6.0f), height));
            const bool hov = ImGui::IsItemHovered();
            if (hov) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);

            const ImVec4 fg = active ? ui_obs::palette::TextPrimary
                                     : (hov ? ui_obs::palette::AccentBlue : ui_obs::palette::TextDim);
            dl->AddText(pos, ui_obs::palette::U32(fg), label);
            right_cursor -= ui_obs::dp(9.0f);
            return clicked;
        };

        if (draw_shortcut("##KeyF2", "F2 Analyze", sec == AppSection::Analyze)) {
            state_.set_section(AppSection::Analyze);
        }
        draw_vdiv(right_cursor + ui_obs::dp(3.0f));
        right_cursor -= ui_obs::dp(5.0f);
        if (draw_shortcut("##KeyF1", "F1 Live", sec == AppSection::Record)) {
            state_.switch_to_record();
        }

        // 3. Process RAM readout
        const bool show_gpu_badge = (width > ui_obs::dp(760.0f));
        if (width > ui_obs::dp(660.0f)) {
            draw_vdiv(right_cursor + ui_obs::dp(3.0f));
            right_cursor -= ui_obs::dp(6.0f);
            char ram_buf[32];
            std::snprintf(ram_buf, sizeof(ram_buf), "RAM %zu MB", poll_process_memory_mb());
            draw_seg_right(right_cursor, ram_buf, ui_obs::palette::TextMuted, show_gpu_badge);
        }

        // 4. GPU Compute & DX11 Display Badge (cached once lazily — never re-probed per frame)
        if (show_gpu_badge) {
            const astro::GpuDeviceInfo& gpu_info = get_cached_gpu_compute_info();

            char gpu_lbl[36];
            ImVec4 gpu_col = ui_obs::palette::TextMuted;
            bool gpu_highlight = false;
            if (gpu_info.is_verified && gpu_info.backend != astro::GpuBackendType::None) {
                switch (gpu_info.backend) {
                    case astro::GpuBackendType::Cuda:
                        std::snprintf(gpu_lbl, sizeof(gpu_lbl), "GPU CUDA");
                        gpu_col = ui_obs::palette::Emerald;
                        gpu_highlight = true;
                        break;
                    case astro::GpuBackendType::D3D11:
                        std::snprintf(gpu_lbl, sizeof(gpu_lbl),
                                      gpu_info.is_software_emulated ? "GPU D3D11 SW" : "GPU D3D11");
                        gpu_col = gpu_info.is_software_emulated ? ui_obs::palette::Amber : ui_obs::palette::Emerald;
                        gpu_highlight = true;
                        break;
                    case astro::GpuBackendType::OpenCL:
                        std::snprintf(gpu_lbl, sizeof(gpu_lbl),
                                      gpu_info.is_software_emulated ? "OpenCL CPU" : "GPU OpenCL");
                        gpu_col = gpu_info.is_software_emulated ? ui_obs::palette::Amber : ui_obs::palette::Emerald;
                        gpu_highlight = true;
                        break;
                    default:
                        std::snprintf(gpu_lbl, sizeof(gpu_lbl), "CPU %s", cached_simd_name_.c_str());
                        gpu_col = ui_obs::palette::TextMuted;
                        break;
                }
            } else {
                std::snprintf(gpu_lbl, sizeof(gpu_lbl), "CPU %s", cached_simd_name_.c_str());
                gpu_col = ui_obs::palette::TextMuted;
            }

            auto show_gpu_tooltip = [&]() {
                char parity_buf[80];
                if (gpu_info.is_verified) {
                    std::snprintf(parity_buf, sizeof(parity_buf), "%.2e (passed in %.1f ms)",
                                  gpu_info.self_test_max_rel_err, gpu_info.self_test_ms);
                } else {
                    std::snprintf(parity_buf, sizeof(parity_buf), "N/A (CPU %s reference)", cached_simd_name_.c_str());
                }
                char tip_buf[512];
                std::snprintf(
                    tip_buf, sizeof(tip_buf),
                    "Compute Backend: %s\n"
                    "Device Name: %s\n"
                    "Self-Test Parity Error: %s\n"
                    "DX11 Display Adapter: %s%s\n"
                    "CPU SIMD: %s",
                    gpu_info.backend_name.c_str(),
                    gpu_info.device_name.c_str(),
                    parity_buf,
                    dx11_adapter_name_.c_str(),
                    dx11_is_warp_ ? " (WARP Software)" : "",
                    cached_simd_name_.c_str()
                );
                ui_obs::widgets::SetWrappedTooltip(tip_buf, 360.0f);
            };

            auto draw_badge_pill_right = [&](const char* btn_id, const char* txt, const ImVec4& col, bool tinted) {
                const ImVec2 tsz = ImGui::CalcTextSize(txt);
                const float pad_x = ui_obs::dp(6.0f);
                const float pill_w = tsz.x + pad_x * 2.0f;
                const float pill_h = ui_obs::dp(17.0f);
                right_cursor -= pill_w;
                const ImVec2 pmin(std::floor(right_cursor), std::floor(mid_y - pill_h * 0.5f));
                const ImVec2 pmax(pmin.x + pill_w, pmin.y + pill_h);

                ImGui::SetCursorScreenPos(pmin);
                ImGui::InvisibleButton(btn_id, ImVec2(pill_w, pill_h));
                const bool hov = ImGui::IsItemHovered();
                if (hov) {
                    show_gpu_tooltip();
                }

                const ImU32 bg = tinted
                    ? ui_obs::palette::U32(col, hov ? 0.22f : 0.14f)
                    : ui_obs::palette::U32(hov ? ui_obs::palette::SurfaceAlt : ui_obs::palette::BgWell);
                const ImU32 bd = tinted
                    ? ui_obs::palette::U32(col, hov ? 0.78f : 0.48f)
                    : ui_obs::palette::U32(hov ? ui_obs::palette::Border : ui_obs::palette::BorderSubtle);
                dl->AddRectFilled(pmin, pmax, bg, ui_obs::dp(3.0f), ImDrawFlags_RoundAll);
                dl->AddRect(pmin, pmax, bd, ui_obs::dp(3.0f), 1.0f, ImDrawFlags_RoundAll);
                dl->AddText(ImVec2(std::floor(pmin.x + pad_x), std::floor(mid_y - tsz.y * 0.5f - 0.5f)),
                            ui_obs::palette::U32(col), txt);
                right_cursor -= ui_obs::dp(6.0f);
            };

            if (dx11_is_warp_) {
                draw_badge_pill_right("##StatusWarpBadge", "WARP", ui_obs::palette::Amber, true);
            }
            draw_badge_pill_right("##StatusGpuBadge", gpu_lbl, gpu_col, gpu_highlight);
        }
    }

    // Left cluster flat readouts separated by crisp 1px hairlines
    {
        ui_obs::ScopedFont lf(fonts_.mono, 11.5f);
        float cur_x = win_pos.x + ui_obs::dp(12.0f);

        auto draw_seg_left = [&](const char* txt, const ImVec4& col, bool with_dot = false,
                                 const ImVec4& dot_col = ui_obs::palette::TextMuted) {
            const ImVec2 tsz = ImGui::CalcTextSize(txt);
            const float dot_space = with_dot ? ui_obs::dp(12.0f) : 0.0f;
            const float div_space = (cur_x > win_pos.x + ui_obs::dp(14.0f)) ? ui_obs::dp(10.0f) : 0.0f;
            if (cur_x + div_space + dot_space + tsz.x >= right_cursor - ui_obs::dp(10.0f)) return false;
            if (div_space > 0.0f) {
                draw_vdiv(cur_x);
                cur_x += div_space;
            }
            if (with_dot) {
                dl->AddCircleFilled(ImVec2(cur_x + ui_obs::dp(3.0f), mid_y), ui_obs::dp(3.0f),
                                    ui_obs::palette::U32(dot_col), 10);
                cur_x += dot_space;
            }
            dl->AddText(ImVec2(std::floor(cur_x), std::floor(mid_y - tsz.y * 0.5f - 0.5f)),
                        ui_obs::palette::U32(col), txt);
            cur_x += tsz.x + ui_obs::dp(10.0f);
            return true;
        };

        if (sec == AppSection::Record) {
            const bool is_live = sdr_.is_streaming();
            const char* mode_lbl = is_rec ? "Recording"
                                          : (!is_live ? "Idle" : (sdr_.is_simulated() ? "Simulated" : "Live"));
            const ImVec4 mode_col = is_rec ? ui_obs::palette::Red
                                           : (!is_live ? ui_obs::palette::TextMuted
                                                       : (sdr_.is_simulated() ? ui_obs::palette::Amber : ui_obs::palette::Emerald));
            draw_seg_left(mode_lbl, ui_obs::palette::TextPrimary, true, mode_col);

            char dsp_buf[48];
            std::snprintf(dsp_buf, sizeof(dsp_buf), "DSP %.0f us | %.1f MSPS",
                          dsp_.get_last_latency_us(), dsp_.get_dsp_throughput_msps());
            draw_seg_left(dsp_buf, ui_obs::palette::TextMuted);

            char ring_buf[32];
            const float ring_pct = sdr_.get_ring_buffer_fill_pct();
            std::snprintf(ring_buf, sizeof(ring_buf), "Buffer %.1f%%", ring_pct);
            draw_seg_left(ring_buf, (ring_pct > 80.0f) ? ui_obs::palette::Amber : ui_obs::palette::TextMuted);

            const uint64_t drops = sdr_.get_dropped_samples_count();
            char drop_buf[32];
            std::snprintf(drop_buf, sizeof(drop_buf), "Drops %llu", static_cast<unsigned long long>(drops));
            draw_seg_left(drop_buf, drops > 0 ? ui_obs::palette::Red : ui_obs::palette::TextMuted);
        } else {
            const char* mode_lbl = is_ana ? "Analyzing" : "Ready";
            const ImVec4 mode_col = is_ana ? ui_obs::palette::Cyan : ui_obs::palette::Emerald;
            draw_seg_left(mode_lbl, ui_obs::palette::TextPrimary, true, mode_col);

            const double df_khz = analyze_panel_.get_channel_resolution_khz();
            const bool has_fft = analyze_panel_.has_cached_fft();
            const double refit_ms = analyze_panel_.get_last_refit_ms();

            if (df_khz > 0.0) {
                const bool has_delta = (fonts_.mono && fonts_.mono->IsGlyphInFont(0x0394));
                char df_buf[40];
                std::snprintf(df_buf, sizeof(df_buf),
                              has_delta ? "\xCE\x94" "f %.2f kHz" : "df %.2f kHz", df_khz);
                draw_seg_left(df_buf, ui_obs::palette::TextMuted);
            }
            if (has_fft) {
                draw_seg_left("FFT Cached", ui_obs::palette::Emerald);
                if (refit_ms > 0.0) {
                    char refit_buf[36];
                    std::snprintf(refit_buf, sizeof(refit_buf), "Refit %.1f ms", refit_ms);
                    draw_seg_left(refit_buf, ui_obs::palette::TextMuted);
                }
            } else if (!is_ana) {
                draw_seg_left("No Capture Loaded", ui_obs::palette::TextDim);
                draw_seg_left("Ctrl+O Open .cs16", ui_obs::palette::TextDim);
            }
        }
    }

    // Shortcuts reference popup anchored neatly above the far-right '?' button
    ImGui::SetNextWindowPos(
        ImVec2(win_pos.x + width - ui_obs::dp(10.0f), win_pos.y - ui_obs::dp(6.0f)),
        ImGuiCond_Appearing, ImVec2(1.0f, 1.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(ui_obs::dp(14.0f), ui_obs::dp(12.0f)));
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(ui_obs::dp(8.0f), ui_obs::dp(5.0f)));
    ImGui::PushStyleColor(ImGuiCol_PopupBg, ui_obs::palette::HeaderBg);
    ImGui::PushStyleColor(ImGuiCol_Border, ui_obs::palette::Border);
    if (ImGui::BeginPopup(kShortcutsPopupId)) {
        {
            ui_obs::ScopedFont tf(fonts_.semibold, 13.5f);
            ImGui::TextColored(ui_obs::palette::TextPrimary, "Keyboard & Mouse Shortcuts");
        }
        ImGui::Spacing();
        ImGui::Separator();
        ImGui::Spacing();

        struct ShortcutRow {
            const char* key;
            const char* desc;
        };

        auto render_shortcut_group = [&](const char* table_id, const char* heading,
                                         const ShortcutRow* rows, int count) {
            {
                ui_obs::ScopedFont hf(fonts_.semibold, 12.0f);
                ImGui::TextColored(ui_obs::palette::Cyan, "%s", heading);
            }
            ImGui::Dummy(ImVec2(0.0f, ui_obs::dp(2.0f)));
            if (ImGui::BeginTable(table_id, 2, ImGuiTableFlags_SizingFixedFit)) {
                ImGui::TableSetupColumn("Key", ImGuiTableColumnFlags_WidthFixed, ui_obs::dp(126.0f));
                ImGui::TableSetupColumn("Action", ImGuiTableColumnFlags_WidthFixed, ui_obs::dp(256.0f));
                for (int i = 0; i < count; ++i) {
                    ImGui::TableNextRow();
                    ImGui::TableSetColumnIndex(0);
                    {
                        ui_obs::ScopedFont kf(fonts_.mono, 11.5f);
                        ImGui::TextColored(ui_obs::palette::TextPrimary, "%s", rows[i].key);
                    }
                    ImGui::TableSetColumnIndex(1);
                    {
                        ui_obs::ScopedFont df(fonts_.regular, 12.0f);
                        ImGui::TextColored(ui_obs::palette::TextMuted, "%s", rows[i].desc);
                    }
                }
                ImGui::EndTable();
            }
        };

        static constexpr ShortcutRow kLiveRows[] = {
            {"F1 / F2",           "Switch Live Receiver / Analyze workspace"},
            {"Space",             "Start or stop SDR stream (when not recording)"},
            {"A",                 "Auto-fit vertical dBFS scale (active plot)"},
            {"P",                 "Toggle peak-hold envelope overlay"},
            {"W",                 "Toggle waterfall spectrogram view"},
            {"[  /  ]",           "Step center LO +/-100 kHz (Shift: +/-10 kHz)"},
            {"Ctrl + Click",      "Tune LO directly on spectrum or waterfall"},
            {"Wheel / Drag",      "Zoom X / pan plot (Right-drag: box zoom)"}
        };
        static constexpr ShortcutRow kAnalyzeRows[] = {
            {"F5 / Ctrl+Enter",   "Run streaming FFT & baseline analysis"},
            {"Ctrl + O",          "Open .cs16 I/Q recording file"},
            {"Ctrl + E",          "Export plots, CSV, JSON & summary"},
            {"1 - 4",             "Switch analysis visualization tabs"},
            {"H",                 "Center view on 1420.4 MHz H I line"},
            {"R / Dbl-Click",     "Reset active plot zoom and pan"},
            {"F",                 "Show full passband span"}
        };

        render_shortcut_group("##ScLiveTbl", "Live Receiver & Navigation",
                              kLiveRows, static_cast<int>(sizeof(kLiveRows) / sizeof(kLiveRows[0])));
        ImGui::Spacing();
        ImGui::Separator();
        ImGui::Spacing();
        render_shortcut_group("##ScAnaTbl", "Analyze Workspace",
                              kAnalyzeRows, static_cast<int>(sizeof(kAnalyzeRows) / sizeof(kAnalyzeRows[0])));

        ImGui::EndPopup();
    }
    ImGui::PopStyleColor(2);
    ImGui::PopStyleVar(2);

    ImGui::EndChild();
    ImGui::PopStyleVar();
    ImGui::PopStyleColor();
}

void AppGui::render_frame(ID3D11DeviceContext* context, float display_w, float display_h) {
    if (display_w < 100.0f || display_h < 100.0f) return;

    // Keep global REC ACTIVE badge and collision guards synchronized across tabs
    record_panel_.sync_recording_state();

    // Keyboard shortcuts when not editing a text box
    if (!ImGui::GetIO().WantTextInput) {
        if (ImGui::IsKeyPressed(ImGuiKey_F1)) {
            state_.switch_to_record();
        } else if (ImGui::IsKeyPressed(ImGuiKey_F2)) {
            state_.set_section(AppSection::Analyze);
        }
    }

    // Consume pending [Analyze This Capture] bridge trigger
    std::string target_path;
    if (state_.check_and_clear_auto_analyze(target_path)) {
        analyze_panel_.select_and_run_file(target_path, true);
    }

    ImGui::SetNextWindowPos(ImVec2(0, 0));
    ImGui::SetNextWindowSize(ImVec2(display_w, display_h));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(0, 0));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);

    ImGuiWindowFlags root_flags = ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize |
                                  ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoCollapse |
                                  ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoScrollbar |
                                  ImGuiWindowFlags_NoScrollWithMouse;

    ImGui::Begin("##ObsRootWindow", nullptr, root_flags);

    const float nav_h = ui_obs::dp(44.0f);
    const float status_h = ui_obs::dp(24.0f);
    const float body_h = std::max(80.0f, display_h - nav_h - status_h);

    render_top_navigation_bar(display_w, nav_h);

    // Auto-rescan recordings whenever switching into the Analyze workspace
    const AppSection active_sec = state_.get_section();
    if (active_sec == AppSection::Analyze && last_rendered_section_ != AppSection::Analyze) {
        analyze_panel_.scan_files();
    }
    last_rendered_section_ = active_sec;

    ImGui::PushStyleColor(ImGuiCol_ChildBg, ui_obs::palette::BgDeep);
    ImGui::BeginChild("##ObsWorkspace", ImVec2(display_w, body_h), false,
                      ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
    if (active_sec == AppSection::Record) {
        record_panel_.render_panel(context, display_w, body_h);
    } else {
        analyze_panel_.render_panel(context, display_w, body_h);
    }
    ImGui::EndChild();
    ImGui::PopStyleColor();

    render_status_bar(display_w, status_h);

    ImGui::End();
    ImGui::PopStyleVar(3);
}
