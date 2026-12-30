#include "ui_record_panel.h"
#include "constants.h"
#include "utf8_path.h"

#include <algorithm>
#include <cctype>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>

namespace {

constexpr float kAlignedLeftMarginBase  = 60.0f;
constexpr float kAlignedRightMarginBase = 76.0f;
constexpr float kSharedBarOffsetXBase   = 12.0f;
constexpr float kSharedBarWidthBase     = 14.0f;
constexpr const char* kRecLockTooltip   = "Stop recording before changing tuning or gain.";

static std::string build_timestamped_cs16_path(const std::string& output_dir,
                                               const std::string& prefix,
                                               uint64_t center_freq_hz) {
    std::string clean_prefix = prefix.empty() ? "capture" : prefix;
    for (char& ch : clean_prefix) {
        if (ch == '/' || ch == '\\' || ch == ':' || ch == '*' ||
            ch == '?' || ch == '"' || ch == '<' || ch == '>' || ch == '|' || ch == ' ') {
            ch = '_';
        }
    }

    auto now = std::chrono::system_clock::now();
    std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm tm_now{};
#ifdef _WIN32
    localtime_s(&tm_now, &tt);
#else
    tm_now = *std::localtime(&tt);
#endif
    char stamp[128];
    const double freq_mhz = static_cast<double>(center_freq_hz) / 1e6;
    std::snprintf(stamp, sizeof(stamp), "%s_%04d%02d%02d_%02d%02d%02d_%.3fMHz.cs16",
                  clean_prefix.c_str(),
                  tm_now.tm_year + 1900, tm_now.tm_mon + 1, tm_now.tm_mday,
                  tm_now.tm_hour, tm_now.tm_min, tm_now.tm_sec, freq_mhz);

    const std::filesystem::path dir = astro_fs::utf8_path(output_dir.empty() ? "recordings" : output_dir);
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    return astro_fs::path_to_utf8(dir / astro_fs::utf8_path(stamp));
}

static void set_wrapped_tooltip(const char* text) {
    if (!text || !text[0]) return;
    if (ImGui::BeginTooltip()) {
        ImGui::PushTextWrapPos(ImGui::GetFontSize() * 22.0f);
        ImGui::TextUnformatted(text);
        ImGui::PopTextWrapPos();
        ImGui::EndTooltip();
    }
}

static std::string format_title_case_status(const RecordingStats& st, bool is_rec) {
    if (st.io_error) return "I/O Error";
    if (is_rec) return "Recording";
    if (st.status.empty()) return "Idle";
    std::string out = st.status;
    bool new_word = true;
    for (char& ch : out) {
        const unsigned char uc = static_cast<unsigned char>(ch);
        if (std::isspace(uc) || ch == '_' || ch == '-') {
            if (ch == '_') ch = ' ';
            new_word = true;
        } else if (new_word) {
            ch = static_cast<char>(std::toupper(uc));
            new_word = false;
        } else {
            ch = static_cast<char>(std::tolower(uc));
        }
    }
    return out;
}

static const char* bg_source_human_label(astro::LiveBgSource src) {
    switch (src) {
        case astro::LiveBgSource::AutoFreqSwitch:    return "Auto Freq-Switch";
        case astro::LiveBgSource::AutoOffBandRetune: return "Auto Off-Band";
        case astro::LiveBgSource::ManualCapture:     return "Manual Ref";
        case astro::LiveBgSource::SelfCalibrated:    return "Self-Calibrated";
        default:                                     return "None";
    }
}

static bool is_error_status_text(const std::string& text) {
    if (text.empty()) return false;
    std::string low;
    low.reserve(text.size());
    for (char ch : text) {
        low.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    return low.find("error") != std::string::npos ||
           low.find("fail") != std::string::npos ||
           low.find("disconnect") != std::string::npos ||
           low.find("reject") != std::string::npos ||
           low.find("unavailable") != std::string::npos ||
           low.find("busy") != std::string::npos;
}

static bool render_collapsible_section(const char* id, const char* label, bool& open, ImFont* semibold) {
    ImGui::PushStyleColor(ImGuiCol_Header, ImVec4(0.0f, 0.0f, 0.0f, 0.0f));
    ImGui::PushStyleColor(ImGuiCol_HeaderHovered, ui_obs::palette::Tint(ui_obs::palette::SurfaceHover, 0.55f));
    ImGui::PushStyleColor(ImGuiCol_HeaderActive, ui_obs::palette::Tint(ui_obs::palette::SurfaceActive, 0.70f));
    ImGui::PushStyleColor(ImGuiCol_Text, open ? ui_obs::palette::TextPrimary : ui_obs::palette::TextMuted);
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(ui_obs::dp(4.0f), ui_obs::dp(3.0f)));
    {
        ui_obs::ScopedFont sf(semibold, 12.0f);
        ImGui::SetNextItemOpen(open, ImGuiCond_Once);
        open = ImGui::TreeNodeEx(
            id,
            ImGuiTreeNodeFlags_SpanAvailWidth | ImGuiTreeNodeFlags_Framed | ImGuiTreeNodeFlags_NoTreePushOnOpen,
            "%s", label);
        if (ImGui::IsItemHovered()) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
    }
    ImGui::PopStyleVar();
    ImGui::PopStyleColor(4);
    return open;
}

static void draw_empty_state_overlay(ImDrawList* dl, ImVec2 plot_min, ImVec2 plot_max,
                                     const char* title, const char* body,
                                     ImFont* title_font, ImFont* body_font) {
    const float plot_w = plot_max.x - plot_min.x;
    const float plot_h = plot_max.y - plot_min.y;
    if (plot_w < ui_obs::dp(180.0f) || plot_h < ui_obs::dp(76.0f)) return;

    ImFont* tf = title_font ? title_font : ImGui::GetFont();
    ImFont* bf = body_font ? body_font : ImGui::GetFont();
    const float tfs = ui_obs::font_dp(15.0f);
    const float bfs = ui_obs::font_dp(13.0f);

    const float pad_x = ui_obs::dp(20.0f);
    const float pad_y = ui_obs::dp(14.0f);
    const float gap_y = (title && title[0] && body && body[0]) ? ui_obs::dp(6.0f) : 0.0f;
    const float max_text_w = std::clamp(plot_w - ui_obs::dp(64.0f), ui_obs::dp(140.0f), ui_obs::dp(430.0f));

    const ImVec2 tsz = (title && title[0]) ? tf->CalcTextSizeA(tfs, max_text_w, max_text_w, title) : ImVec2(0.0f, 0.0f);
    const ImVec2 bsz = (body && body[0]) ? bf->CalcTextSizeA(bfs, max_text_w, max_text_w, body) : ImVec2(0.0f, 0.0f);

    const float content_w = std::max(tsz.x, bsz.x);
    const float card_w = std::min(plot_w - ui_obs::dp(24.0f), content_w + pad_x * 2.0f);
    const float card_h = tsz.y + gap_y + bsz.y + pad_y * 2.0f;
    if (card_h > plot_h - ui_obs::dp(12.0f)) return;

    const float cx = std::floor(plot_min.x + (plot_w - card_w) * 0.5f);
    const float cy = std::floor(plot_min.y + (plot_h - card_h) * 0.5f);
    const ImVec2 cmin(cx, cy);
    const ImVec2 cmax(cx + card_w, cy + card_h);

    dl->AddRectFilled(cmin, cmax, ui_obs::palette::CardBg32, ui_obs::dp(8.0f), ImDrawFlags_RoundAll);
    dl->AddRect(cmin, cmax, ui_obs::palette::BezelBorder32, ui_obs::dp(8.0f), 1.0f, ImDrawFlags_RoundAll);

    float y = cmin.y + pad_y;
    if (title && title[0]) {
        const float tx = std::floor(cmin.x + (card_w - tsz.x) * 0.5f);
        dl->AddText(tf, tfs, ImVec2(tx, y), ui_obs::palette::TextPrimary32, title, nullptr, max_text_w);
        y += tsz.y + gap_y;
    }
    if (body && body[0]) {
        const float bx = std::floor(cmin.x + (card_w - bsz.x) * 0.5f);
        dl->AddText(bf, bfs, ImVec2(bx, y), ui_obs::palette::TextMuted32, body, nullptr, max_text_w);
    }
}

static void draw_dashed_polyline(ImDrawList* dl, const std::vector<ImVec2>& pts,
                                 ImVec2 clip_min, ImVec2 clip_max,
                                 ImU32 col, float thickness,
                                 float dash_len, float gap_len) {
    if (!dl || pts.size() < 2 || dash_len <= 0.0f) return;
    const float period = dash_len + std::max(0.0f, gap_len);
    if (period <= 1e-3f) return;

    dl->PushClipRect(clip_min, clip_max, true);
    float accum = 0.0f;
    for (size_t i = 1; i < pts.size(); ++i) {
        const ImVec2 a = pts[i - 1];
        const ImVec2 b = pts[i];
        const float dx = b.x - a.x;
        const float dy = b.y - a.y;
        const float seg_len = std::hypot(dx, dy);
        if (!(seg_len > 1e-3f) || !std::isfinite(seg_len)) continue;

        float pos = 0.0f;
        while (pos < seg_len) {
            const float phase = std::fmod(accum, period);
            const bool in_dash = (phase < dash_len);
            const float rem_phase = in_dash ? (dash_len - phase) : (period - phase);
            const float step = std::min(seg_len - pos, std::max(0.25f, rem_phase));
            if (in_dash) {
                const float t0 = pos / seg_len;
                const float t1 = (pos + step) / seg_len;
                dl->AddLine(
                    ImVec2(a.x + dx * t0, a.y + dy * t0),
                    ImVec2(a.x + dx * t1, a.y + dy * t1),
                    col, thickness);
            }
            pos += step;
            accum += step;
        }
    }
    dl->PopClipRect();
}

static void resample_waterfall_row(const std::vector<float>& src, int target_w, float fallback_min,
                                   std::vector<float>& dst) {
    if (target_w <= 0) {
        dst.clear();
        return;
    }
    dst.resize(static_cast<size_t>(target_w));
    const size_t n_pwr = src.size();
    if (n_pwr == 0) {
        std::fill(dst.begin(), dst.end(), fallback_min);
        return;
    }

    if (n_pwr >= static_cast<size_t>(target_w)) {
        for (int x = 0; x < target_w; ++x) {
            size_t b0 = static_cast<size_t>(x) * n_pwr / static_cast<size_t>(target_w);
            size_t b1 = static_cast<size_t>(x + 1) * n_pwr / static_cast<size_t>(target_w);
            if (b1 <= b0) b1 = std::min(b0 + 1, n_pwr);
            float peak = fallback_min;
            bool has_finite = false;
            for (size_t b = b0; b < b1; ++b) {
                const float v = src[b];
                if (std::isfinite(v) && (!has_finite || v > peak)) {
                    peak = v;
                    has_finite = true;
                }
            }
            dst[static_cast<size_t>(x)] = peak;
        }
    } else {
        for (int x = 0; x < target_w; ++x) {
            const float pos = (target_w > 1)
                ? (static_cast<float>(x) / static_cast<float>(target_w - 1)) * static_cast<float>(n_pwr - 1)
                : 0.0f;
            const size_t b0 = static_cast<size_t>(pos);
            const size_t b1 = std::min(b0 + 1, n_pwr - 1);
            const float frac = pos - static_cast<float>(b0);
            const float v0 = src[b0];
            const float v1 = src[b1];
            if (std::isfinite(v0) && std::isfinite(v1)) {
                dst[static_cast<size_t>(x)] = v0 + frac * (v1 - v0);
            } else if (std::isfinite(v0)) {
                dst[static_cast<size_t>(x)] = v0;
            } else if (std::isfinite(v1)) {
                dst[static_cast<size_t>(x)] = v1;
            } else {
                dst[static_cast<size_t>(x)] = fallback_min;
            }
        }
    }
}

static bool compute_dc_free_trace_stats(const std::vector<float>& data,
                                        uint64_t fc_hz, uint32_t fs_hz,
                                        float& out_peak_val, double& out_peak_freq_hz,
                                        float& out_low_floor,
                                        bool& out_has_hi_peak, float& out_hi_peak) {
    const int n = static_cast<int>(data.size());
    out_has_hi_peak = false;
    out_hi_peak = 0.0f;
    if (n <= 0) return false;

    const int dc = n / 2;
    const int dc_lo = (n >= 64) ? std::max(0, dc - 3) : -1;
    const int dc_hi = (n >= 64) ? std::min(n - 1, dc + 3) : -1;
    const int skirt = (n >= 64) ? static_cast<int>(std::floor(static_cast<double>(n) * 0.06)) : 0;
    const int k_start = std::clamp(skirt, 0, n - 1);
    const int k_end = std::clamp(n - 1 - skirt, k_start, n - 1);

    const double start_f = static_cast<double>(fc_hz) - 0.5 * static_cast<double>(fs_hz);
    const double step_f = (fs_hz > 0) ? (static_cast<double>(fs_hz) / static_cast<double>(n)) : 0.0;

    int peak_idx = -1;
    float peak_v = -FLT_MAX;
    for (int k = k_start; k <= k_end; ++k) {
        if (k >= dc_lo && k <= dc_hi) continue;
        const float v = data[static_cast<size_t>(k)];
        if (std::isfinite(v) && (peak_idx < 0 || v > peak_v)) {
            peak_v = v;
            peak_idx = k;
        }
        if (fs_hz > 0) {
            const double f_hz = start_f + static_cast<double>(k) * step_f;
            if (std::abs(f_hz - SdrConstants::HI_REST_FREQ_HZ) <= 250000.0 && std::isfinite(v)) {
                if (!out_has_hi_peak || v > out_hi_peak) {
                    out_hi_peak = v;
                    out_has_hi_peak = true;
                }
            }
        }
    }
    if (peak_idx < 0) return false;

    out_peak_val = peak_v;
    out_peak_freq_hz = start_f + static_cast<double>(peak_idx) * step_f;

    std::vector<float> samples;
    samples.reserve(260);
    const int stride = std::max(1, (k_end - k_start + 1) / 256);
    for (int k = k_start; k <= k_end; k += stride) {
        if (k >= dc_lo && k <= dc_hi) continue;
        const float v = data[static_cast<size_t>(k)];
        if (std::isfinite(v)) samples.push_back(v);
    }
    if (samples.empty()) {
        out_low_floor = 0.0f;
        return true;
    }
    const size_t mid = samples.size() / 2;
    std::nth_element(samples.begin(), samples.begin() + static_cast<std::ptrdiff_t>(mid), samples.end());
    const float med = samples[mid];
    for (float& s : samples) s = std::abs(s - med);
    std::nth_element(samples.begin(), samples.begin() + static_cast<std::ptrdiff_t>(mid), samples.end());
    const float mad = 1.4826f * samples[mid];
    out_low_floor = med - 2.5f * mad;
    return true;
}

} // namespace

UiRecordPanel::UiRecordPanel(SdrController& controller, DspPipeline& dsp, Cs16Writer& writer,
                             Waterfall& waterfall, AppState& app_state)
    : sdr_(controller), dsp_(dsp), writer_(writer), waterfall_(waterfall), app_state_(app_state)
{
    spectrum_data_.reserve(16384);
    live_bg_data_.reserve(16384);
    flattened_data_.reserve(16384);
    kelvin_data_.reserve(16384);
    peak_hold_data_.reserve(16384);
    trace_scratch_.reserve(2048);
    bg_scratch_.reserve(2048);
    peak_scratch_.reserve(2048);
    wf_row_scratch_.reserve(2048);

    waterfall_.set_palette(WaterfallPalette::Viridis);
    refresh_devices();
    sync_device_selection();
}

UiRecordPanel::~UiRecordPanel() {
    release_d3d_resources();
}

void UiRecordPanel::init_d3d_resources(ID3D11Device* device) {
    release_d3d_resources();
    d3d_device_ = device;
    if (d3d_device_) {
        gpu_wf_.initialize(d3d_device_);
    }
    gpu_wf_need_clear_ = true;
    gpu_wf_need_recolor_ = true;
}

void UiRecordPanel::release_cpu_waterfall_texture() {
    if (waterfall_srv_) {
        waterfall_srv_->Release();
        waterfall_srv_ = nullptr;
    }
    if (waterfall_texture_) {
        waterfall_texture_->Release();
        waterfall_texture_ = nullptr;
    }
    tex_width_ = 0;
    tex_height_ = 0;
    wf_uploaded_rev_ = 0;
}

void UiRecordPanel::release_d3d_resources() {
    gpu_wf_.release();
    release_cpu_waterfall_texture();
}

void UiRecordPanel::refresh_devices() {
    device_entries_.clear();

    auto hw_names = RtlSdrDevice::scan_devices();
    for (size_t i = 0; i < hw_names.size(); ++i) {
        // RtlSdrDevice::scan_devices() returns a placeholder string when no hardware is present;
        // skip it so we don't show two Virtual SDR entries in the device combo.
        if (hw_names[i].find("Virtual SDR") != std::string::npos) {
            continue;
        }
        DeviceEntry entry;
        entry.label = hw_names[i];
        entry.is_virtual = false;
        entry.hw_index = static_cast<uint32_t>(i);
        device_entries_.push_back(entry);
    }

    DeviceEntry sim;
    sim.label = "Virtual SDR (21 cm H I Simulator)";
    sim.is_virtual = true;
    sim.hw_index = 0;
    device_entries_.push_back(sim);

    sync_device_selection();
}

void UiRecordPanel::update_preset_match(uint64_t freq_hz) {
    selected_preset_idx_ = -1;
    const auto& presets = SdrConstants::GetPresets();
    for (size_t i = 0; i < presets.size(); ++i) {
        if (presets[i].freq_hz == freq_hz) {
            selected_preset_idx_ = static_cast<int>(i);
            break;
        }
    }
}

void UiRecordPanel::sync_device_selection() {
    const bool sim_active = sdr_.is_simulated();
    selected_device_idx_ = static_cast<int>(device_entries_.size()) - 1;
    if (!sim_active) {
        for (size_t i = 0; i < device_entries_.size(); ++i) {
            if (!device_entries_[i].is_virtual) {
                selected_device_idx_ = static_cast<int>(i);
                break;
            }
        }
    }

    valid_gains_ = sdr_.get_valid_gains();
    if (valid_gains_.empty()) {
        valid_gains_ = {0.0f, 9.0f, 14.0f, 25.4f, 36.4f, 49.6f};
    }

    lna_gain_db_ = snap_gain_to_valid(sdr_.get_current_gain());
    agc_enabled_ = sdr_.is_auto_gain();
    bias_tee_enabled_ = sdr_.is_bias_tee_enabled();
    pending_bias_tee_sync_ = false;
    ppm_correction_ = sdr_.get_current_ppm();
    device_status_text_ = sdr_.get_status_detail();
    last_status_poll_ = std::chrono::steady_clock::now();

    const uint64_t f_hz = sdr_.get_current_frequency();
    target_freq_hz_ = f_hz;
    pending_freq_sync_ = false;
    if (!editing_freq_inline_) {
        std::snprintf(tune_input_buf_, sizeof(tune_input_buf_), "%.6f", static_cast<double>(f_hz) / 1e6);
    }
    update_preset_match(f_hz);

    const uint32_t rate_hz = sdr_.get_current_sample_rate();
    const auto& rates = SdrConstants::GetSampleRates();
    for (size_t i = 0; i < rates.size(); ++i) {
        if (rates[i].rate_hz == rate_hz) {
            selected_sample_rate_idx_ = static_cast<int>(i);
            break;
        }
    }

    const int cur_fft = dsp_.get_fft_size();
    const auto& ffts = SdrConstants::GetFftSizes();
    for (size_t i = 0; i < ffts.size(); ++i) {
        if (ffts[i] == cur_fft) {
            selected_fft_size_idx_ = static_cast<int>(i);
            break;
        }
    }
    avg_factor_ = dsp_.get_averaging();
    auto_scale_snap_next_ = true;
}

void UiRecordPanel::sync_hardware_state() {
    const auto now = std::chrono::steady_clock::now();

    // 1. Sync target_freq_hz_ with async SDR frequency without snapping back during queued updates
    const uint64_t hw_f = sdr_.get_current_frequency();
    if (bg_cal_state_ == BgCalState::Idle) {
        if (pending_freq_sync_) {
            const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - last_freq_req_time_).count();
            if (hw_f == target_freq_hz_ || elapsed_ms >= 300) {
                target_freq_hz_ = hw_f;
                pending_freq_sync_ = false;
                update_preset_match(hw_f);
                if (!editing_freq_inline_) {
                    std::snprintf(tune_input_buf_, sizeof(tune_input_buf_), "%.6f", static_cast<double>(hw_f) / 1e6);
                }
            }
        } else if (hw_f != target_freq_hz_) {
            target_freq_hz_ = hw_f;
            update_preset_match(hw_f);
            if (!editing_freq_inline_) {
                std::snprintf(tune_input_buf_, sizeof(tune_input_buf_), "%.6f", static_cast<double>(hw_f) / 1e6);
            }
        }
    }

    // 2. Sync Bias-T truthfully from hardware state so rejected requests never leave amber pill lit
    const bool hw_bt = sdr_.is_bias_tee_enabled();
    if (pending_bias_tee_sync_) {
        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - last_bias_req_time_).count();
        if (hw_bt == pending_bias_tee_target_ || !sdr_.is_streaming() || elapsed_ms >= 350) {
            bias_tee_enabled_ = hw_bt;
            pending_bias_tee_sync_ = false;
        }
    } else {
        bias_tee_enabled_ = hw_bt;
    }

    // 3. Periodically poll SDR status detail so runtime hardware/USB/tuning errors surface immediately
    if (last_status_poll_.time_since_epoch().count() == 0 ||
        std::chrono::duration_cast<std::chrono::milliseconds>(now - last_status_poll_).count() >= 400) {
        device_status_text_ = sdr_.get_status_detail();
        last_status_poll_ = now;
    }

    // 4. Notify DSP pipeline of live RF state every frame for automatic passive off-band reference capture
    dsp_.notify_rf_state(
        hw_f,
        sdr_.get_current_sample_rate(),
        sdr_.get_current_gain(),
        sdr_.is_auto_gain(),
        hw_bt,
        writer_.is_recording()
    );
}

float UiRecordPanel::snap_gain_to_valid(float requested_db) const {
    if (valid_gains_.empty()) return requested_db;
    float best = valid_gains_[0];
    float best_diff = std::abs(best - requested_db);
    for (float g : valid_gains_) {
        const float d = std::abs(g - requested_db);
        if (d < best_diff) {
            best_diff = d;
            best = g;
        }
    }
    return best;
}

void UiRecordPanel::clear_waterfall_history() {
    waterfall_.clear();
    gpu_wf_need_clear_ = true;
    wf_has_rows_ = false;
    last_wf_update_time_ = {};
}

void UiRecordPanel::set_display_mode(astro::LiveDisplayMode mode) {
    if (display_mode_ == mode) return;
    display_mode_ = mode;
    auto_scale_snap_next_ = true;
    spec_interact_zoom_.y_manual = false;
    spec_interact_zoom_.sync_active();
    peak_hold_data_.clear();
    clear_waterfall_history();
}

void UiRecordPanel::set_record_duration_s(float seconds) {
    record_duration_s_ = std::max(0.0f, seconds);
    if (record_duration_s_ <= 0.0f) {
        record_dur_buf_[0] = '\0';
    } else {
        std::snprintf(record_dur_buf_, sizeof(record_dur_buf_), "%.0f", record_duration_s_);
    }
}

void UiRecordPanel::start_bg_calibration() {
    if (!sdr_.is_streaming() || writer_.is_recording() || bg_cal_state_ != BgCalState::Idle) return;

    bg_cal_saved_fc_hz_ = target_freq_hz_;
    const uint32_t fs = sdr_.get_current_sample_rate();
    const uint64_t shift_hz = std::max<uint64_t>(2500000ULL, static_cast<uint64_t>(static_cast<double>(fs) * 1.05));
    uint64_t off_fc = bg_cal_saved_fc_hz_ + shift_hz;
    if (off_fc > 1766000000ULL) {
        off_fc = (bg_cal_saved_fc_hz_ > 24000000ULL + shift_hz)
            ? (bg_cal_saved_fc_hz_ - shift_hz)
            : 24000000ULL;
    }

    bg_cal_off_fc_hz_ = off_fc;
    sdr_.request_frequency(off_fc);
    dsp_.flush();
    bg_cal_state_ = BgCalState::Settling;
    bg_cal_stage_start_ = std::chrono::steady_clock::now();
}

void UiRecordPanel::abort_bg_calibration(bool restore_freq) {
    if (bg_cal_state_ == BgCalState::Idle) return;
    const uint64_t saved = bg_cal_saved_fc_hz_;
    bg_cal_state_ = BgCalState::Idle;
    if (restore_freq && saved >= 24000000ULL && saved <= 1766000000ULL) {
        target_freq_hz_ = saved;
        pending_freq_sync_ = true;
        last_freq_req_time_ = std::chrono::steady_clock::now();
        sdr_.request_frequency(saved);
        dsp_.flush();
        update_preset_match(saved);
        if (!editing_freq_inline_) {
            std::snprintf(tune_input_buf_, sizeof(tune_input_buf_), "%.6f", static_cast<double>(saved) / 1e6);
        }
    }
}

void UiRecordPanel::tick_bg_calibration() {
    if (bg_cal_state_ == BgCalState::Idle) return;
    if (!sdr_.is_streaming() || writer_.is_recording()) {
        abort_bg_calibration(true);
        return;
    }

    const auto now = std::chrono::steady_clock::now();
    const double elapsed_s = std::chrono::duration<double>(now - bg_cal_stage_start_).count();

    if (bg_cal_state_ == BgCalState::Settling) {
        if (elapsed_s >= 0.25) {
            dsp_.flush();
            bg_cal_state_ = BgCalState::Integrating;
            bg_cal_stage_start_ = now;
        }
    } else if (bg_cal_state_ == BgCalState::Integrating) {
        if (elapsed_s >= 5.0) {
            dsp_.capture_current_as_hardware_reference(astro::LiveBgSource::AutoFreqSwitch);
            const uint64_t saved = bg_cal_saved_fc_hz_;
            bg_cal_state_ = BgCalState::Idle;
            target_freq_hz_ = saved;
            pending_freq_sync_ = true;
            last_freq_req_time_ = now;
            sdr_.request_frequency(saved);
            dsp_.flush();
            update_preset_match(saved);
            if (!editing_freq_inline_) {
                std::snprintf(tune_input_buf_, sizeof(tune_input_buf_), "%.6f", static_cast<double>(saved) / 1e6);
            }
            auto_scale_snap_next_ = true;
        }
    }
}

void UiRecordPanel::set_frequency(uint64_t freq_hz) {
    if (writer_.is_recording()) return;

    const uint64_t clamped = std::clamp<uint64_t>(freq_hz, 24000000ULL, 1766000000ULL);
    if (bg_cal_state_ != BgCalState::Idle) {
        abort_bg_calibration(false);
    }

    const uint32_t fs = sdr_.get_current_sample_rate();
    if (wf_last_center_freq_hz_ != 0 && fs > 0) {
        const double df = std::abs(static_cast<double>(clamped) - static_cast<double>(wf_last_center_freq_hz_));
        if (df > 0.5 * static_cast<double>(fs)) {
            clear_waterfall_history();
            wf_last_center_freq_hz_ = clamped;
        }
    }

    target_freq_hz_ = clamped;
    pending_freq_sync_ = true;
    last_freq_req_time_ = std::chrono::steady_clock::now();
    sdr_.request_frequency(clamped);
    std::snprintf(tune_input_buf_, sizeof(tune_input_buf_), "%.6f", static_cast<double>(clamped) / 1e6);
    update_preset_match(clamped);
}

void UiRecordPanel::apply_tuned_frequency_hz(double new_freq_hz) {
    if (writer_.is_recording()) return;
    const double clamped = std::clamp(new_freq_hz, 24.0e6, 1766.0e6);
    set_frequency(static_cast<uint64_t>(std::llround(clamped)));
}

void UiRecordPanel::auto_fit_db_range() {
    auto_scale_y_ = true;
    auto_scale_snap_next_ = true;
    spec_interact_zoom_.y_manual = false;
    spec_interact_zoom_.sync_active();

    if (display_mode_ == astro::LiveDisplayMode::RawDbfs) {
        const float nf = dsp_.get_noise_floor_db();
        if (std::isfinite(nf) && nf > -150.0f && nf < 10.0f && !spectrum_data_.empty()) {
            fft_min_db_ = std::clamp(nf - 4.0f, -140.0f, -15.0f);
            fft_max_db_ = std::clamp(std::max(peak_dbfs_ + 8.0f, nf + 20.0f), fft_min_db_ + 10.0f, 10.0f);
            auto_scale_snap_next_ = false;
            waterfall_.recolor(fft_min_db_, fft_max_db_);
            gpu_wf_need_recolor_ = true;
        }
    } else if (display_mode_ == astro::LiveDisplayMode::FlattenedDb && !flattened_data_.empty()) {
        float pk = 0.0f, low = -1.5f, hi_pk = 0.0f;
        double pk_f = 0.0;
        bool has_hi = false;
        if (compute_dc_free_trace_stats(flattened_data_, sdr_.get_current_frequency(),
                                        sdr_.get_current_sample_rate(), pk, pk_f, low, has_hi, hi_pk)) {
            flat_min_db_ = std::clamp(std::min(-1.5f, low - 0.5f), -20.0f, -0.5f);
            flat_max_db_ = std::clamp(std::max(4.0f, pk + 1.5f), flat_min_db_ + 2.5f, 60.0f);
            auto_scale_snap_next_ = false;
            waterfall_.recolor(flat_min_db_, flat_max_db_);
            gpu_wf_need_recolor_ = true;
        }
    } else if (display_mode_ == astro::LiveDisplayMode::CalibratedKelvin && !kelvin_data_.empty()) {
        float pk = 0.0f, low = -15.0f, hi_pk = 0.0f;
        double pk_f = 0.0;
        bool has_hi = false;
        if (compute_dc_free_trace_stats(kelvin_data_, sdr_.get_current_frequency(),
                                        sdr_.get_current_sample_rate(), pk, pk_f, low, has_hi, hi_pk)) {
            kelvin_min_k_ = std::clamp(std::min(-15.0f, low - 8.0f), -120.0f, -5.0f);
            kelvin_max_k_ = std::clamp(std::max(45.0f, pk + 15.0f), kelvin_min_k_ + 25.0f, 1500.0f);
            auto_scale_snap_next_ = false;
            waterfall_.recolor(kelvin_min_k_, kelvin_max_k_);
            gpu_wf_need_recolor_ = true;
        }
    }
}

void UiRecordPanel::step_frequency(int64_t delta_hz) {
    if (writer_.is_recording()) return;
    const int64_t cur = static_cast<int64_t>(target_freq_hz_);
    const int64_t next = std::clamp<int64_t>(cur + delta_hz, 24000000LL, 1766000000LL);
    set_frequency(static_cast<uint64_t>(next));
}

void UiRecordPanel::update_active_trace_and_autoscale(bool has_new_fft, uint64_t f_hz, uint32_t rate_hz) {
    const bool need_bg_pull = has_new_fft ||
                              (!spectrum_data_.empty() && live_bg_data_.size() != spectrum_data_.size());
    if (need_bg_pull) {
        dsp_.get_live_background_db(live_bg_data_);
        dsp_.get_flattened_spectrum_db(flattened_data_);
        dsp_.get_calibrated_kelvin_spectrum(kelvin_data_, live_tsys_k_);
    }

    const bool streaming = sdr_.is_streaming();
    float low_floor = -1.5f;

    if (display_mode_ == astro::LiveDisplayMode::RawDbfs) {
        active_peak_val_ = peak_dbfs_;
        active_peak_freq_hz_ = peak_freq_hz_;
        has_hi_kelvin_peak_ = false;

        if (auto_scale_y_ && !spectrum_data_.empty() && (streaming || auto_scale_snap_next_)) {
            const float nf = dsp_.get_noise_floor_db();
            if (std::isfinite(nf) && nf > -150.0f && nf < 10.0f && std::isfinite(peak_dbfs_)) {
                const float target_min = std::clamp(nf - 4.0f, -140.0f, -15.0f);
                const float target_max = std::clamp(std::max(peak_dbfs_ + 8.0f, nf + 20.0f), target_min + 10.0f, 10.0f);
                const float prev_min = fft_min_db_;
                const float prev_max = fft_max_db_;
                if (auto_scale_snap_next_) {
                    fft_min_db_ = target_min;
                    fft_max_db_ = target_max;
                    auto_scale_snap_next_ = false;
                } else {
                    fft_min_db_ += (target_min - fft_min_db_) * 0.18f;
                    fft_max_db_ += (target_max - fft_max_db_) * 0.18f;
                }
                if (std::abs(fft_min_db_ - prev_min) >= 0.05f || std::abs(fft_max_db_ - prev_max) >= 0.05f) {
                    gpu_wf_need_recolor_ = true;
                    if (!gpu_wf_.is_ready() &&
                        (std::abs(fft_min_db_ - prev_min) >= 0.25f || std::abs(fft_max_db_ - prev_max) >= 0.25f)) {
                        waterfall_.recolor(fft_min_db_, fft_max_db_);
                    }
                }
            }
        }
    } else if (display_mode_ == astro::LiveDisplayMode::FlattenedDb) {
        has_hi_kelvin_peak_ = false;
        if (!flattened_data_.empty()) {
            bool dummy_hi = false;
            float dummy_hi_val = 0.0f;
            if (compute_dc_free_trace_stats(flattened_data_, f_hz, rate_hz,
                                            active_peak_val_, active_peak_freq_hz_, low_floor,
                                            dummy_hi, dummy_hi_val)) {
                if (auto_scale_y_ && (streaming || auto_scale_snap_next_)) {
                    const float target_min = std::clamp(std::min(-1.5f, low_floor - 0.5f), -20.0f, -0.5f);
                    const float target_max = std::clamp(std::max(4.0f, active_peak_val_ + 1.5f), target_min + 2.5f, 60.0f);
                    const float prev_min = flat_min_db_;
                    const float prev_max = flat_max_db_;
                    if (auto_scale_snap_next_) {
                        flat_min_db_ = target_min;
                        flat_max_db_ = target_max;
                        auto_scale_snap_next_ = false;
                    } else {
                        flat_min_db_ += (target_min - flat_min_db_) * 0.18f;
                        flat_max_db_ += (target_max - flat_max_db_) * 0.18f;
                    }
                    if (std::abs(flat_min_db_ - prev_min) >= 0.02f || std::abs(flat_max_db_ - prev_max) >= 0.02f) {
                        gpu_wf_need_recolor_ = true;
                        if (!gpu_wf_.is_ready() &&
                            (std::abs(flat_min_db_ - prev_min) >= 0.10f || std::abs(flat_max_db_ - prev_max) >= 0.10f)) {
                            waterfall_.recolor(flat_min_db_, flat_max_db_);
                        }
                    }
                }
            }
        }
    } else {
        if (!kelvin_data_.empty()) {
            if (compute_dc_free_trace_stats(kelvin_data_, f_hz, rate_hz,
                                            active_peak_val_, active_peak_freq_hz_, low_floor,
                                            has_hi_kelvin_peak_, hi_kelvin_peak_k_)) {
                if (auto_scale_y_ && (streaming || auto_scale_snap_next_)) {
                    const float target_min = std::clamp(std::min(-15.0f, low_floor - 8.0f), -120.0f, -5.0f);
                    const float target_max = std::clamp(std::max(45.0f, active_peak_val_ + 15.0f), target_min + 25.0f, 1500.0f);
                    const float prev_min = kelvin_min_k_;
                    const float prev_max = kelvin_max_k_;
                    if (auto_scale_snap_next_) {
                        kelvin_min_k_ = target_min;
                        kelvin_max_k_ = target_max;
                        auto_scale_snap_next_ = false;
                    } else {
                        kelvin_min_k_ += (target_min - kelvin_min_k_) * 0.18f;
                        kelvin_max_k_ += (target_max - kelvin_max_k_) * 0.18f;
                    }
                    if (std::abs(kelvin_min_k_ - prev_min) >= 0.25f || std::abs(kelvin_max_k_ - prev_max) >= 0.25f) {
                        gpu_wf_need_recolor_ = true;
                        if (!gpu_wf_.is_ready() &&
                            (std::abs(kelvin_min_k_ - prev_min) >= 1.0f || std::abs(kelvin_max_k_ - prev_max) >= 1.0f)) {
                            waterfall_.recolor(kelvin_min_k_, kelvin_max_k_);
                        }
                    }
                }
            }
        } else {
            has_hi_kelvin_peak_ = false;
        }
    }
}

void UiRecordPanel::update_peak_hold(double center_hz, double rate_hz, const std::vector<float>& active_trace) {
    if (active_trace.empty()) return;

    const bool invalidated =
        peak_hold_data_.size() != active_trace.size() ||
        peak_hold_bins_ != active_trace.size() ||
        peak_hold_mode_ != display_mode_ ||
        std::abs(center_hz - peak_hold_freq_hz_) > 1.0 ||
        std::abs(rate_hz - peak_hold_rate_hz_) > 1.0;

    if (invalidated) {
        peak_hold_data_.assign(active_trace.begin(), active_trace.end());
        peak_hold_freq_hz_ = center_hz;
        peak_hold_rate_hz_ = rate_hz;
        peak_hold_mode_ = display_mode_;
        peak_hold_bins_ = active_trace.size();
        peak_hold_max_val_ = *std::max_element(peak_hold_data_.begin(), peak_hold_data_.end());
        return;
    }

    if (show_peak_hold_) {
        const size_t n = active_trace.size();
        float max_v = peak_hold_max_val_;
        for (size_t i = 0; i < n; ++i) {
            if (active_trace[i] > peak_hold_data_[i]) {
                peak_hold_data_[i] = active_trace[i];
                if (active_trace[i] > max_v) {
                    max_v = active_trace[i];
                }
            }
        }
        peak_hold_max_val_ = max_v;
    }
}

void UiRecordPanel::sync_recording_state() {
    if (!writer_.is_recording() && app_state_.is_recording_active()) {
        std::string last = writer_.get_last_recorded_filepath();
        const bool io_err = writer_.has_io_error();
        const bool should_auto_analyze =
            !io_err &&
            !manual_stop_requested_ &&
            recording_started_timed_ &&
            auto_analyze_on_finish_ &&
            !last.empty();

        app_state_.set_recording_active(false);
        recording_started_timed_ = false;
        manual_stop_requested_ = false;
        if (!last.empty()) {
            app_state_.set_last_recorded_file(last);
        }
        if (should_auto_analyze) {
            app_state_.switch_to_analyze(last, true);
        }
    }
}

void UiRecordPanel::render_panel(ID3D11DeviceContext* context, float width, float height) {
    sync_recording_state();
    sync_hardware_state();
    tick_bg_calibration();

    // Live SDR keyboard shortcuts (guarded against text input, inline LO edit, and active popups)
    const ImGuiIO& io = ImGui::GetIO();
    const bool any_popup = ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopup);
    const bool rec_active = writer_.is_recording();
    if (!io.WantTextInput && !editing_freq_inline_ && !any_popup && !io.KeyCtrl && !io.KeyAlt) {
        if (ImGui::IsKeyPressed(ImGuiKey_Space) && !rec_active) {
            if (sdr_.is_streaming()) {
                abort_bg_calibration(true);
                sdr_.stop_streaming();
            } else {
                sdr_.start_streaming();
            }
        } else if (ImGui::IsKeyPressed(ImGuiKey_P)) {
            show_peak_hold_ = !show_peak_hold_;
        } else if (ImGui::IsKeyPressed(ImGuiKey_W)) {
            show_waterfall_ = !show_waterfall_;
        } else if (ImGui::IsKeyPressed(ImGuiKey_A)) {
            auto_fit_db_range();
        } else if (!rec_active && ImGui::IsKeyPressed(ImGuiKey_LeftBracket)) {
            step_frequency(io.KeyShift ? -10000LL : -100000LL);
        } else if (!rec_active && ImGui::IsKeyPressed(ImGuiKey_RightBracket)) {
            step_frequency(io.KeyShift ? +10000LL : +100000LL);
        }
    }

    const float pad_x = ui_obs::dp(10.0f);
    const float pad_y = ui_obs::dp(8.0f);
    const float gap = ui_obs::dp(8.0f);

    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(pad_x, pad_y));
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(gap, gap));
    ImGui::BeginChild("##RecPanelRoot", ImVec2(width, height), false,
                      ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);

    const float inner_w = std::max(ui_obs::dp(100.0f), width - pad_x * 2.0f);
    const float ribbon_h = ui_obs::dp(48.0f);
    const float content_h = std::max(ui_obs::dp(120.0f), height - ribbon_h - pad_y * 2.0f - gap);

    render_top_ribbon(inner_w, ribbon_h);

    const float sidebar_w = std::clamp(inner_w * 0.24f, ui_obs::dp(260.0f), ui_obs::dp(320.0f));
    const float main_w = std::max(ui_obs::dp(240.0f), inner_w - sidebar_w - gap);

    render_sidebar(sidebar_w, content_h);
    ImGui::SameLine();
    render_display_area(context, main_w, content_h);

    render_bias_tee_modal();

    ImGui::EndChild();
    ImGui::PopStyleVar(2);
}

void UiRecordPanel::render_segmented_lo_tuner(float box_h, bool locked) {
    static constexpr double kStepWeightsHz[10] = {
        1e9, 1e8, 1e7, 1e6,
        1e5, 1e4, 1e3,
        1e2, 1e1, 1e0
    };

    const float digit_w = ui_obs::dp(13.0f);
    const float dot_w   = ui_obs::dp(8.0f);
    const float unit_w  = ui_obs::dp(34.0f);
    const float pad_x   = ui_obs::dp(10.0f);
    const float total_w = pad_x * 2.0f + 10.0f * digit_w + 2.0f * dot_w + unit_w;

    if (locked) {
        editing_freq_inline_ = false;
        focus_freq_inline_ = false;
        has_pending_digit_click_ = false;
        pending_digit_idx_ = -1;
    }

    // Commit deferred single-click step once double-click window elapses without a 2nd click
    if (has_pending_digit_click_ && !locked && !editing_freq_inline_) {
        const double delay_s = std::clamp(static_cast<double>(ImGui::GetIO().MouseDoubleClickTime) * 0.65, 0.14, 0.24);
        if (ImGui::GetTime() - pending_digit_click_time_ >= delay_s) {
            apply_tuned_frequency_hz(static_cast<double>(target_freq_hz_) + pending_digit_step_hz_);
            has_pending_digit_click_ = false;
            pending_digit_idx_ = -1;
        }
    }

    const auto now = std::chrono::steady_clock::now();
    const double lo_hz = static_cast<double>(target_freq_hz_);
    const long long hz_int = std::llround(lo_hz);
    const ImVec2 bmin = ImGui::GetCursorScreenPos();
    const ImVec2 bmax(bmin.x + total_w, bmin.y + box_h);

    auto draw_range_note_overlay = [&](const char* note_txt) {
        ImDrawList* fg = ImGui::GetForegroundDrawList();
        if (!fg || !note_txt || !note_txt[0]) return;
        ImFont* nf = fonts_.semibold ? fonts_.semibold : ImGui::GetFont();
        const float nfs = ui_obs::font_dp(11.0f);
        const ImVec2 tsz = nf->CalcTextSizeA(nfs, FLT_MAX, 0.0f, note_txt);
        const float npad_x = ui_obs::dp(7.0f);
        const float npad_y = ui_obs::dp(3.0f);
        const ImVec2 nmin(std::floor(bmin.x), std::floor(bmax.y + ui_obs::dp(3.0f)));
        const ImVec2 nmax(std::floor(nmin.x + tsz.x + npad_x * 2.0f), std::floor(nmin.y + tsz.y + npad_y * 2.0f));
        fg->AddRectFilled(nmin, nmax, ui_obs::palette::CardBg32, ui_obs::dp(4.0f), ImDrawFlags_RoundAll);
        fg->AddRect(nmin, nmax, ui_obs::palette::U32(ui_obs::palette::Amber, 0.85f), ui_obs::dp(4.0f), 1.0f, ImDrawFlags_RoundAll);
        fg->AddText(nf, nfs, ImVec2(nmin.x + npad_x, nmin.y + npad_y), ui_obs::palette::U32(ui_obs::palette::Amber), note_txt);
    };

    if (editing_freq_inline_ && !locked) {
        char* live_end = nullptr;
        const double live_mhz = std::strtod(tune_input_buf_, &live_end);
        const bool live_out_of_range =
            (tune_input_buf_[0] != '\0' && live_end != tune_input_buf_ &&
             (!std::isfinite(live_mhz) || live_mhz < 24.0 || live_mhz > 1766.0));

        {
            ui_obs::ScopedFont edit_f(fonts_.mono, 18.0f);
            const float pad_y = std::max(ui_obs::dp(2.0f), std::floor((box_h - ImGui::GetTextLineHeight()) * 0.5f));
            ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, ui_obs::dp(6.0f));
            ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(pad_x, pad_y));
            ImGui::PushStyleColor(ImGuiCol_FrameBg, ui_obs::palette::BezelBg32);
            ImGui::PushStyleColor(ImGuiCol_Border,
                                  live_out_of_range ? ui_obs::palette::U32(ui_obs::palette::Amber)
                                                    : ui_obs::palette::U32(ui_obs::palette::Cyan));

            ImGui::SetNextItemWidth(total_w);
            if (focus_freq_inline_) {
                ImGui::SetKeyboardFocusHere();
                focus_freq_inline_ = false;
            }
            const bool committed = ImGui::InputText(
                "##InlineFreqMHz", tune_input_buf_, sizeof(tune_input_buf_),
                ImGuiInputTextFlags_EnterReturnsTrue | ImGuiInputTextFlags_CharsDecimal | ImGuiInputTextFlags_AutoSelectAll
            );
            const bool deactivated = ImGui::IsItemDeactivated();
            const bool deactivated_after_edit = ImGui::IsItemDeactivatedAfterEdit();
            const bool esc_pressed = ImGui::IsKeyPressed(ImGuiKey_Escape);

            auto try_commit_buf = [&]() {
                char* endptr = nullptr;
                const double mhz = std::strtod(tune_input_buf_, &endptr);
                if (endptr != tune_input_buf_ && std::isfinite(mhz) && mhz >= 24.0 && mhz <= 1766.0) {
                    apply_tuned_frequency_hz(mhz * 1.0e6);
                    freq_range_err_until_ = {};
                } else {
                    freq_range_err_until_ = now + std::chrono::milliseconds(2500);
                    std::snprintf(tune_input_buf_, sizeof(tune_input_buf_), "%.6f", lo_hz * 1e-6);
                }
            };

            if (committed) {
                try_commit_buf();
                editing_freq_inline_ = false;
            } else if (esc_pressed) {
                std::snprintf(tune_input_buf_, sizeof(tune_input_buf_), "%.6f", lo_hz * 1e-6);
                editing_freq_inline_ = false;
            } else if (deactivated) {
                if (deactivated_after_edit) {
                    try_commit_buf();
                } else {
                    std::snprintf(tune_input_buf_, sizeof(tune_input_buf_), "%.6f", lo_hz * 1e-6);
                }
                editing_freq_inline_ = false;
            }

            ImGui::PopStyleColor(2);
            ImGui::PopStyleVar(2);
        }

        if (live_out_of_range) {
            draw_range_note_overlay("Valid range: 24 - 1766 MHz");
        }
        return;
    }

    int digits[10]{};
    long long rem = std::clamp<long long>(hz_int, 0, 9999999999LL);
    for (int i = 9; i >= 0; --i) {
        digits[i] = static_cast<int>(rem % 10LL);
        rem /= 10LL;
    }

    int first_nonzero = 9;
    for (int i = 0; i < 10; ++i) {
        if (digits[i] != 0) {
            first_nonzero = i;
            break;
        }
    }

    ImDrawList* dl = ImGui::GetWindowDrawList();
    const bool bezel_hovered = ImGui::IsMouseHoveringRect(bmin, bmax, true);
    const bool cal_active = (bg_cal_state_ != BgCalState::Idle);
    const ImU32 border_col = cal_active
        ? ui_obs::palette::U32(ui_obs::palette::Amber, 0.80f)
        : ((!locked && bezel_hovered)
            ? ui_obs::palette::U32(ui_obs::palette::Cyan, 0.72f)
            : ui_obs::palette::BezelBorder32);

    dl->AddRectFilled(bmin, bmax, ui_obs::palette::BezelBg32, ui_obs::dp(6.0f), ImDrawFlags_RoundAll);
    dl->AddRect(bmin, bmax, border_col, ui_obs::dp(6.0f), 1.0f, ImDrawFlags_RoundAll);

    ImGui::BeginDisabled(locked);

    ImFont* mf = fonts_.mono ? fonts_.mono : ImGui::GetFont();
    const float mfs = ui_obs::font_dp(20.0f);
    float cx = bmin.x + pad_x;
    const float cy = std::floor(bmin.y + (box_h - mfs) * 0.5f);

    for (int d = 0; d < 10; ++d) {
        if (d == 4 || d == 7) {
            dl->AddText(mf, mfs, ImVec2(std::floor(cx + 1.0f), cy),
                        ui_obs::palette::U32(ui_obs::palette::TextMuted), ".");
            cx += dot_w;
        }

        const ImVec2 dmin(cx, bmin.y + ui_obs::dp(3.0f));
        const ImVec2 dmax(cx + digit_w, bmax.y - ui_obs::dp(3.0f));
        ImGui::SetCursorScreenPos(dmin);
        ImGui::PushID(d);
        ImGui::InvisibleButton("##LO_Dig", ImVec2(digit_w, box_h - ui_obs::dp(6.0f)));
        const bool d_hov = ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled);

        if (d_hov && locked) {
            set_wrapped_tooltip(kRecLockTooltip);
        } else if (d_hov && !locked) {
            ImGui::SetItemKeyOwner(ImGuiKey_MouseWheelY);
            ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
            dl->AddRectFilled(dmin, dmax, ui_obs::palette::U32(ui_obs::palette::Cyan, 0.16f),
                              ui_obs::dp(3.0f), ImDrawFlags_RoundAll);
            dl->AddRect(dmin, dmax, ui_obs::palette::U32(ui_obs::palette::Cyan, 0.48f),
                        ui_obs::dp(3.0f), 1.0f, ImDrawFlags_RoundAll);

            const ImVec2 mp = ImGui::GetMousePos();
            const float wheel = ImGui::GetIO().MouseWheel;
            double immediate_delta = 0.0;

            if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                // Cancel pending single-click so double-click opens inline edit with ZERO tunes/flushes
                has_pending_digit_click_ = false;
                pending_digit_idx_ = -1;
                std::snprintf(tune_input_buf_, sizeof(tune_input_buf_), "%.6f", lo_hz * 1e-6);
                editing_freq_inline_ = true;
                focus_freq_inline_ = true;
            } else if (ImGui::IsItemClicked(ImGuiMouseButton_Left)) {
                if (has_pending_digit_click_ && pending_digit_idx_ != d) {
                    apply_tuned_frequency_hz(static_cast<double>(target_freq_hz_) + pending_digit_step_hz_);
                }
                has_pending_digit_click_ = true;
                pending_digit_idx_ = d;
                pending_digit_step_hz_ = (mp.y < (dmin.y + dmax.y) * 0.5f) ? kStepWeightsHz[d] : -kStepWeightsHz[d];
                pending_digit_click_time_ = ImGui::GetTime();
            } else if (ImGui::IsItemClicked(ImGuiMouseButton_Right)) {
                has_pending_digit_click_ = false;
                pending_digit_idx_ = -1;
                immediate_delta = -kStepWeightsHz[d];
            } else if (wheel != 0.0f) {
                has_pending_digit_click_ = false;
                pending_digit_idx_ = -1;
                long long ticks = std::llround(static_cast<double>(wheel));
                if (ticks == 0) ticks = (wheel > 0.0f) ? 1LL : -1LL;
                immediate_delta = static_cast<double>(ticks) * kStepWeightsHz[d];
            }

            if (immediate_delta != 0.0 && !editing_freq_inline_) {
                apply_tuned_frequency_hz(static_cast<double>(target_freq_hz_) + immediate_delta);
            }

            char tip[128];
            if (kStepWeightsHz[d] >= 1e6) {
                std::snprintf(tip, sizeof(tip), "Scroll or click to adjust by %.0f MHz. Double-click to type a frequency.", kStepWeightsHz[d] * 1e-6);
            } else if (kStepWeightsHz[d] >= 1e3) {
                std::snprintf(tip, sizeof(tip), "Scroll or click to adjust by %.0f kHz. Double-click to type a frequency.", kStepWeightsHz[d] * 1e-3);
            } else {
                std::snprintf(tip, sizeof(tip), "Scroll or click to adjust by %.0f Hz. Double-click to type a frequency.", kStepWeightsHz[d]);
            }
            set_wrapped_tooltip(tip);
        }

        const char ch[2] = { static_cast<char>('0' + digits[d]), '\0' };
        const bool is_lead_zero = (d < first_nonzero && d < 3);
        const ImU32 dcol = (!locked && d_hov)
            ? ui_obs::palette::U32(ui_obs::palette::TextPrimary)
            : (is_lead_zero ? ui_obs::palette::U32(ui_obs::palette::TextMuted, 0.35f)
                            : (d >= 7 ? ui_obs::palette::U32(ui_obs::palette::TextMuted, 0.90f)
                                      : ui_obs::palette::U32(ui_obs::palette::Cyan)));
        dl->AddText(mf, mfs, ImVec2(std::floor(cx + 1.0f), cy), dcol, ch);
        ImGui::PopID();
        cx += digit_w;
    }

    const float ufs = ui_obs::font_dp(13.0f);
    ImGui::SetCursorScreenPos(ImVec2(cx, bmin.y + ui_obs::dp(3.0f)));
    if (ImGui::InvisibleButton("##LO_Unit", ImVec2(unit_w, box_h - ui_obs::dp(6.0f))) && !locked) {
        has_pending_digit_click_ = false;
        pending_digit_idx_ = -1;
        std::snprintf(tune_input_buf_, sizeof(tune_input_buf_), "%.6f", lo_hz * 1e-6);
        editing_freq_inline_ = true;
        focus_freq_inline_ = true;
    }
    const bool unit_hov = ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled);
    if (unit_hov) {
        if (locked) {
            set_wrapped_tooltip(kRecLockTooltip);
        } else {
            ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
            set_wrapped_tooltip("Click to type a center frequency in MHz (24 - 1766 MHz).");
        }
    }
    dl->AddText(ImGui::GetFont(), ufs,
                ImVec2(std::floor(cx + ui_obs::dp(4.0f)), std::floor(bmin.y + (box_h - ufs) * 0.5f + ui_obs::dp(1.5f))),
                (!locked && unit_hov) ? ui_obs::palette::U32(ui_obs::palette::Cyan)
                                      : ui_obs::palette::U32(ui_obs::palette::TextMuted),
                "MHz");

    ImGui::EndDisabled();

    if (freq_range_err_until_.time_since_epoch().count() != 0 && now < freq_range_err_until_) {
        draw_range_note_overlay("Frequency out of range (24 - 1766 MHz)");
    }

    ImGui::SetCursorScreenPos(bmin);
    ImGui::Dummy(ImVec2(total_w, box_h));
}

void UiRecordPanel::render_top_ribbon(float width, float height) {
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ui_obs::palette::Surface);
    ImGui::PushStyleColor(ImGuiCol_Border, ui_obs::palette::BorderSubtle);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(ui_obs::dp(10.0f), ui_obs::dp(6.0f)));
    ImGui::BeginChild("##RecTopRibbon", ImVec2(width, height), ImGuiChildFlags_Borders,
                      ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);

    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImVec2 wpos = ImGui::GetWindowPos();

    const bool streaming = sdr_.is_streaming();
    const bool rec_active = writer_.is_recording();
    const float control_h = std::max(ui_obs::dp(28.0f), height - ui_obs::dp(12.0f));
    const float row_top = ImGui::GetCursorScreenPos().y;
    const bool compact_ribbon = (width < ui_obs::dp(860.0f));

    // 1. Start / Stop Receiver Toggle (stable ### ID, vector icon without leading-space hacks)
    const float rx_btn_w = compact_ribbon ? ui_obs::dp(110.0f) : ui_obs::dp(142.0f);
    const ImVec4 rx_col = streaming ? ui_obs::palette::Red : ui_obs::palette::Emerald;
    ImGui::BeginDisabled(streaming && rec_active);
    ImGui::PushStyleColor(ImGuiCol_Button, ui_obs::palette::Tint(rx_col, 0.18f));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ui_obs::palette::Tint(rx_col, 0.30f));
    ImGui::PushStyleColor(ImGuiCol_Border, rx_col);
    {
        ui_obs::ScopedFont btn_f(fonts_.semibold, 13.5f);
        const char* rx_text = compact_ribbon
            ? (streaming ? "Stop Rx" : "Start Rx")
            : (streaming ? "Stop Receiver" : "Start Receiver");
        if (ImGui::Button("###RxToggleBtn", ImVec2(rx_btn_w, control_h))) {
            if (streaming) {
                abort_bg_calibration(true);
                sdr_.stop_streaming();
            } else {
                sdr_.start_streaming();
            }
        }
        const ImVec2 bmin = ImGui::GetItemRectMin();
        const ImVec2 bmax = ImGui::GetItemRectMax();
        const ImVec2 tsz = ImGui::CalcTextSize(rx_text);
        const float icon_r = ui_obs::dp(6.0f);
        const float icon_gap = ui_obs::dp(7.0f);
        const float group_w = icon_r * 2.0f + icon_gap + tsz.x;
        const float group_x = std::floor(bmin.x + (rx_btn_w - group_w) * 0.5f);
        const ImVec2 ic(group_x + icon_r, (bmin.y + bmax.y) * 0.5f);
        if (streaming) {
            ui_obs::icons::draw_stop_square(dl, ic, icon_r, ui_obs::palette::U32(ui_obs::palette::Red));
        } else {
            ui_obs::icons::draw_play_triangle(dl, ic, ui_obs::dp(6.5f), ui_obs::palette::U32(ui_obs::palette::Emerald));
        }
        dl->AddText(ImVec2(std::floor(group_x + icon_r * 2.0f + icon_gap),
                           std::floor(bmin.y + (control_h - tsz.y) * 0.5f)),
                    ui_obs::palette::U32(ui_obs::palette::TextPrimary), rx_text);
    }
    ImGui::PopStyleColor(3);
    ImGui::EndDisabled();
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
        if (streaming && rec_active) {
            set_wrapped_tooltip("Stop the active recording before stopping the receiver.");
        } else {
            set_wrapped_tooltip(streaming
                ? "Stop the live receiver stream (Space)."
                : "Start receiving live signal from the selected device (Space).");
        }
    }

    // 2. Segmented Clickable/Scrollable 10-Digit Center Frequency Display
    ImGui::SameLine(0.0f, ui_obs::dp(10.0f));
    render_segmented_lo_tuner(control_h, rec_active);

    // Reserve exact room for the right-aligned Bias-T pill so it NEVER clips on narrow windows
    const float bias_pill_w = (width < ui_obs::dp(780.0f)) ? ui_obs::dp(88.0f) : ui_obs::dp(110.0f);
    const float bias_right_x = wpos.x + width - bias_pill_w - ui_obs::dp(10.0f);
    const float after_lo_x = ImGui::GetItemRectMax().x;
    const float mid_budget = bias_right_x - after_lo_x - ui_obs::dp(20.0f);
    const float min_preset_w = ui_obs::dp(108.0f);
    const float step_budget = mid_budget - min_preset_w;

    // 3. Responsive Step Pills (locked while recording)
    const float step_btn_w = ui_obs::dp(44.0f);
    const float step_gap = ui_obs::dp(3.0f);
    const float need_6 = 6.0f * step_btn_w + 6.0f * step_gap + ui_obs::dp(8.0f);
    const float need_4 = 4.0f * step_btn_w + 4.0f * step_gap + ui_obs::dp(4.0f);
    const float need_2 = 2.0f * step_btn_w + 2.0f * step_gap + ui_obs::dp(4.0f);

    if (step_budget >= need_2) {
        ImGui::SameLine(0.0f, ui_obs::dp(8.0f));
        ImGui::BeginDisabled(rec_active);
        ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, ui_obs::dp(4.0f));
        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(step_gap, 0.0f));
        {
            ui_obs::ScopedFont step_f(fonts_.mono, 12.0f);
            auto step_btn = [&](const char* lbl, int64_t delta, bool trailing_same_line = true) {
                if (ImGui::Button(lbl, ImVec2(step_btn_w, control_h))) {
                    step_frequency(delta);
                }
                if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
                    if (rec_active) {
                        set_wrapped_tooltip(kRecLockTooltip);
                    } else {
                        ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                        char stip[64];
                        std::snprintf(stip, sizeof(stip), "Step center frequency by %s.", lbl);
                        set_wrapped_tooltip(stip);
                    }
                }
                if (trailing_same_line) {
                    ImGui::SameLine();
                }
            };
            if (step_budget >= need_6) {
                step_btn("-1M", -1000000LL);
                step_btn("-100k", -100000LL);
                step_btn("-10k", -10000LL);
                ImGui::Dummy(ImVec2(ui_obs::dp(4.0f), 0.0f));
                ImGui::SameLine();
                step_btn("+10k", 10000LL);
                step_btn("+100k", 100000LL);
                step_btn("+1M", 1000000LL, false);
            } else if (step_budget >= need_4) {
                step_btn("-100k", -100000LL);
                step_btn("-10k", -10000LL);
                step_btn("+10k", 10000LL);
                step_btn("+100k", 100000LL, false);
            } else {
                step_btn("-100k", -100000LL);
                step_btn("+100k", 100000LL, false);
            }
        }
        ImGui::PopStyleVar(2);
        ImGui::EndDisabled();
    }

    // 4. Band Preset Selector (vertically aligned to control_h, locked while recording)
    const float cur_right_x = ImGui::GetItemRectMax().x;
    const float avail_preset_w = bias_right_x - cur_right_x - ui_obs::dp(18.0f);
    if (avail_preset_w >= ui_obs::dp(76.0f)) {
        ImGui::SameLine(0.0f, ui_obs::dp(8.0f));
        const auto& presets = SdrConstants::GetPresets();
        const char* cur_preset_name = (selected_preset_idx_ >= 0 && selected_preset_idx_ < static_cast<int>(presets.size()))
            ? presets[static_cast<size_t>(selected_preset_idx_)].name
            : "Custom Frequency";
        const float combo_pad_y = std::max(ui_obs::dp(2.0f), std::floor((control_h - ImGui::GetTextLineHeight()) * 0.5f));
        ImGui::BeginDisabled(rec_active);
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(ImGui::GetStyle().FramePadding.x, combo_pad_y));
        ImGui::SetNextItemWidth(std::clamp(avail_preset_w, ui_obs::dp(76.0f), ui_obs::dp(220.0f)));
        if (ImGui::BeginCombo("##BandPresets", cur_preset_name)) {
            for (int i = 0; i < static_cast<int>(presets.size()); ++i) {
                const bool is_sel = (selected_preset_idx_ == i);
                if (ImGui::Selectable(presets[static_cast<size_t>(i)].name, is_sel)) {
                    set_frequency(presets[static_cast<size_t>(i)].freq_hz);
                }
                if (is_sel) ImGui::SetItemDefaultFocus();
            }
            ImGui::EndCombo();
        }
        ImGui::PopStyleVar();
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            set_wrapped_tooltip(rec_active
                ? kRecLockTooltip
                : "Quick presets for 21 cm neutral hydrogen and common test bands.");
        }
    }

    // 5. Right-aligned live Bias-T Indicator Pill (always visible, locked while recording)
    const float clamped_bias_x = std::max(ImGui::GetItemRectMax().x + ui_obs::dp(6.0f), bias_right_x);
    if (clamped_bias_x + bias_pill_w <= wpos.x + width - ui_obs::dp(6.0f)) {
        ImGui::SetCursorScreenPos(ImVec2(clamped_bias_x, row_top));
    } else {
        ImGui::SetCursorScreenPos(ImVec2(std::max(wpos.x + ui_obs::dp(6.0f), bias_right_x), row_top));
    }

    ImGui::BeginDisabled(rec_active);
    const ImVec2 bp_min = ImGui::GetCursorScreenPos();
    const ImVec2 bp_max(bp_min.x + bias_pill_w, bp_min.y + control_h);
    ImGui::InvisibleButton("##TopBiasPill", ImVec2(bias_pill_w, control_h));
    const bool bp_hov = ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled);
    if (bp_hov && !rec_active) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
    if (!rec_active && ImGui::IsItemClicked(ImGuiMouseButton_Left)) {
        if (bias_tee_enabled_) {
            abort_bg_calibration(true);
            bias_tee_enabled_ = false;
            pending_bias_tee_sync_ = true;
            pending_bias_tee_target_ = false;
            last_bias_req_time_ = std::chrono::steady_clock::now();
            sdr_.request_bias_tee(false);
        } else {
            open_bias_modal_ = true;
        }
    }
    const char* bias_txt = (bias_pill_w < ui_obs::dp(100.0f))
        ? (bias_tee_enabled_ ? "Bias 4.5V" : "Bias Off")
        : (bias_tee_enabled_ ? "Bias-T 4.5V" : "Bias-T Off");
    const ImU32 bp_bg = bias_tee_enabled_
        ? ui_obs::palette::U32(ui_obs::palette::Amber, (!rec_active && bp_hov) ? 0.24f : 0.16f)
        : ((!rec_active && bp_hov) ? ui_obs::palette::U32(ui_obs::palette::SurfaceHover)
                                   : ui_obs::palette::PillBg32);
    const ImU32 bp_bd = bias_tee_enabled_ ? ui_obs::palette::U32(ui_obs::palette::Amber) : ui_obs::palette::PlotBorder32;
    const ImU32 bp_tx = bias_tee_enabled_ ? ui_obs::palette::U32(ui_obs::palette::Amber)
                                          : ui_obs::palette::U32(ui_obs::palette::TextMuted);
    const ImU32 bp_dot = bias_tee_enabled_ ? ui_obs::palette::U32(ui_obs::palette::Amber)
                                           : ui_obs::palette::U32(ui_obs::palette::TextDim);
    dl->AddRectFilled(bp_min, bp_max, bp_bg, ui_obs::dp(4.0f), ImDrawFlags_RoundAll);
    dl->AddRect(bp_min, bp_max, bp_bd, ui_obs::dp(4.0f), 1.0f, ImDrawFlags_RoundAll);
    ui_obs::icons::draw_bolt(dl, ImVec2(bp_min.x + ui_obs::dp(13.0f), (bp_min.y + bp_max.y) * 0.5f),
                             ui_obs::dp(6.0f), bp_dot);
    {
        ui_obs::ScopedFont bf(fonts_.semibold, 12.0f);
        const ImVec2 bts = ImGui::CalcTextSize(bias_txt);
        dl->AddText(ImVec2(bp_min.x + ui_obs::dp(23.0f), bp_min.y + (control_h - bts.y) * 0.5f - 0.5f),
                    bp_tx, bias_txt);
    }
    ImGui::EndDisabled();
    if (bp_hov) {
        if (rec_active) {
            set_wrapped_tooltip(kRecLockTooltip);
        } else {
            set_wrapped_tooltip(bias_tee_enabled_
                ? "Bias-T 4.5V is ON. Powers an inline 4.5V LNA through the coax cable. Click to turn off."
                : "Powers an inline 4.5V LNA through the coax cable. Only enable if your antenna has a bias-tee LNA.");
        }
    }

    ImGui::EndChild();
    ImGui::PopStyleVar();
    ImGui::PopStyleColor(2);
}

void UiRecordPanel::render_sidebar(float width, float height) {
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(ui_obs::dp(6.0f), ui_obs::dp(6.0f)));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(ui_obs::dp(8.0f), ui_obs::dp(6.0f)));
    ImGui::BeginChild("##RecSidebar", ImVec2(width, height), false,
                      ImGuiWindowFlags_AlwaysVerticalScrollbar);
    render_device_card();
    render_radio_card();
    render_recording_card();
    render_dsp_card();
    ImGui::EndChild();
    ImGui::PopStyleVar(2);
}

void UiRecordPanel::render_device_card() {
    const bool sim = sdr_.is_simulated();
    if (ui_obs::widgets::BeginCard(
            "##CardSource", fonts_.semibold, "Receiver",
            ui_obs::palette::Cyan,
            sim ? "Virtual SDR" : "RTL-SDR",
            sim ? ui_obs::palette::Amber : ui_obs::palette::Emerald)) {
        const char* cur_label = (!device_entries_.empty() && selected_device_idx_ >= 0 &&
                                 selected_device_idx_ < static_cast<int>(device_entries_.size()))
            ? device_entries_[static_cast<size_t>(selected_device_idx_)].label.c_str()
            : "No Device";

        const float refresh_w = ui_obs::dp(64.0f);
        const bool is_rec_busy = writer_.is_recording();
        ImGui::BeginDisabled(is_rec_busy);
        ImGui::SetNextItemWidth(std::max(ui_obs::dp(100.0f), ImGui::GetContentRegionAvail().x - refresh_w - ui_obs::dp(6.0f)));
        if (ImGui::BeginCombo("##SdrDeviceCombo", cur_label)) {
            for (int i = 0; i < static_cast<int>(device_entries_.size()); ++i) {
                ImGui::PushID(i);
                const bool is_sel = (selected_device_idx_ == i);
                if (ImGui::Selectable(device_entries_[static_cast<size_t>(i)].label.c_str(), is_sel)) {
                    if (selected_device_idx_ != i) {
                        abort_bg_calibration(false);
                        const auto& entry = device_entries_[static_cast<size_t>(i)];
                        const bool was_streaming = sdr_.is_streaming();
                        sdr_.stop_streaming();
                        sdr_.initialize(entry.is_virtual, entry.hw_index);
                        if (was_streaming) sdr_.start_streaming();
                        clear_waterfall_history();
                        sync_device_selection();
                    }
                }
                if (is_sel) ImGui::SetItemDefaultFocus();
                ImGui::PopID();
            }
            ImGui::EndCombo();
        }
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            if (is_rec_busy) {
                set_wrapped_tooltip("Stop the active recording before switching receivers.");
            } else {
                set_wrapped_tooltip("Choose a connected RTL-SDR receiver, or select Virtual SDR to simulate a 21 cm neutral hydrogen (H I) signal without hardware.");
            }
        }
        ImGui::SameLine();
        ImGui::BeginDisabled(is_rec_busy);
        if (ImGui::Button("Refresh", ImVec2(refresh_w, 0.0f))) {
            refresh_devices();
        }
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            set_wrapped_tooltip(is_rec_busy
                ? "Stop the active recording before scanning devices."
                : "Scan for connected RTL-SDR USB receivers.");
        }

        const bool has_err = is_error_status_text(device_status_text_);
        const ImVec4 st_col = has_err ? ui_obs::palette::Red
                                      : (sim ? ui_obs::palette::TextMuted : ui_obs::palette::Emerald);
        ImGui::PushStyleColor(ImGuiCol_Text, st_col);
        ImGui::TextWrapped("%s", device_status_text_.c_str());
        ImGui::PopStyleColor();

        const auto now = std::chrono::steady_clock::now();
        if (last_blocker_check_.time_since_epoch().count() == 0 ||
            std::chrono::duration_cast<std::chrono::milliseconds>(now - last_blocker_check_).count() >= 1500) {
            cached_blockers_ = SdrController::check_blocking_apps();
            last_blocker_check_ = now;
        }
        if (!cached_blockers_.empty()) {
            ImGui::PushStyleColor(ImGuiCol_Text, ui_obs::palette::Red);
            ImGui::TextWrapped("Device in use by: %s", cached_blockers_[0].c_str());
            ImGui::PopStyleColor();
        }
    }
    ui_obs::widgets::EndCard();
}

void UiRecordPanel::render_radio_card() {
    const bool rec_busy = writer_.is_recording();

    if (ui_obs::widgets::BeginCard(
            "##CardRadio", fonts_.semibold, "Tuning & Gain",
            ui_obs::palette::Cyan,
            rec_busy ? "Locked" : (agc_enabled_ ? "Auto Gain" : "Manual Gain"),
            rec_busy ? ui_obs::palette::Red : (agc_enabled_ ? ui_obs::palette::Emerald : ui_obs::palette::TextMuted))) {
        // Primary Gain & AGC controls (all locked during active recording)
        const float g_min = valid_gains_.empty() ? 0.0f : valid_gains_.front();
        const float g_max = valid_gains_.empty() ? 49.6f : valid_gains_.back();
        const float g_def = snap_gain_to_valid(SdrConstants::DEFAULT_GAIN_DB);

        ImGui::BeginDisabled(agc_enabled_ || rec_busy);
        ImGui::SetNextItemWidth(-1.0f);
        if (ui_obs::widgets::SliderFloatAccent("##LnaGain", &lna_gain_db_, g_min, g_max,
                                               "RF Gain: %.1f dB", ui_obs::palette::Cyan,
                                               0, true, g_def)) {
            abort_bg_calibration(true);
            lna_gain_db_ = snap_gain_to_valid(lna_gain_db_);
            sdr_.request_gain(lna_gain_db_, false);
        }
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            if (rec_busy) {
                set_wrapped_tooltip(kRecLockTooltip);
            } else {
                set_wrapped_tooltip(agc_enabled_
                    ? "Turn off Auto Gain (AGC) to adjust RF gain manually."
                    : "Manual RF front-end gain in dB. Right-click to reset to default.");
            }
        }

        ImGui::BeginDisabled(rec_busy);
        if (ui_obs::widgets::ToggleSwitch("Auto Gain (AGC)", &agc_enabled_, ui_obs::palette::Emerald)) {
            abort_bg_calibration(true);
            sdr_.request_gain(lna_gain_db_, agc_enabled_);
        }
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            set_wrapped_tooltip(rec_busy
                ? kRecLockTooltip
                : "Automatic Gain Control adjusts receiver gain automatically. Turn off for manual gain when observing weak radio astronomy signals.");
        }

        // Primary Sample Rate selector (locked while recording)
        const auto& rates = SdrConstants::GetSampleRates();
        const char* cur_rate = (selected_sample_rate_idx_ >= 0 && selected_sample_rate_idx_ < static_cast<int>(rates.size()))
            ? rates[static_cast<size_t>(selected_sample_rate_idx_)].label
            : "2.4 Msps";

        ImGui::TextColored(ui_obs::palette::TextMuted, "Sample Rate");
        ImGui::BeginDisabled(rec_busy);
        ImGui::SetNextItemWidth(-1.0f);
        if (ImGui::BeginCombo("##SampleRate", cur_rate)) {
            for (int i = 0; i < static_cast<int>(rates.size()); ++i) {
                const bool is_sel = (selected_sample_rate_idx_ == i);
                if (ImGui::Selectable(rates[static_cast<size_t>(i)].label, is_sel)) {
                    if (selected_sample_rate_idx_ != i) {
                        abort_bg_calibration(true);
                        selected_sample_rate_idx_ = i;
                        sdr_.request_sample_rate(rates[static_cast<size_t>(i)].rate_hz);
                        dsp_.flush();
                        clear_waterfall_history();
                    }
                }
                if (is_sel) ImGui::SetItemDefaultFocus();
            }
            ImGui::EndCombo();
        }
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            set_wrapped_tooltip(rec_busy
                ? kRecLockTooltip
                : "Receiver bandwidth in million samples per second (Msps). Higher rates show a wider frequency span and create larger recordings.");
        }

        // Progressive disclosure: secondary hardware tuning options (locked while recording)
        if (render_collapsible_section("##HwOptions", "Hardware Options", show_hw_options_, fonts_.semibold)) {
            ImGui::TextColored(ui_obs::palette::TextMuted, "Frequency Calibration (PPM)");
            ImGui::BeginDisabled(rec_busy);
            ImGui::SetNextItemWidth(-1.0f);
            if (ui_obs::widgets::SliderIntAccent("##PpmOffset", &ppm_correction_, -100, 100,
                                                 "%d ppm", ui_obs::palette::AccentBlue,
                                                 0, true, SdrConstants::DEFAULT_PPM)) {
                abort_bg_calibration(true);
                sdr_.request_ppm(ppm_correction_);
            }
            ImGui::EndDisabled();
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
                set_wrapped_tooltip(rec_busy
                    ? kRecLockTooltip
                    : "Fine-tunes the receiver oscillator in parts per million (ppm) to correct frequency drift. Right-click to reset to 0 ppm.");
            }

            bool bias_ui = bias_tee_enabled_;
            ImGui::BeginDisabled(rec_busy);
            if (ui_obs::widgets::ToggleSwitch("Bias-T Power (4.5V)", &bias_ui, ui_obs::palette::Amber)) {
                if (bias_ui && !bias_tee_enabled_) {
                    open_bias_modal_ = true;
                } else if (!bias_ui) {
                    abort_bg_calibration(true);
                    bias_tee_enabled_ = false;
                    pending_bias_tee_sync_ = true;
                    pending_bias_tee_target_ = false;
                    last_bias_req_time_ = std::chrono::steady_clock::now();
                    sdr_.request_bias_tee(false);
                }
            }
            ImGui::EndDisabled();
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
                set_wrapped_tooltip(rec_busy
                    ? kRecLockTooltip
                    : "Powers an inline 4.5V LNA through the coax cable. Only enable if your antenna has a bias-tee LNA.");
            }
        }
    }
    ui_obs::widgets::EndCard();
}

void UiRecordPanel::render_dsp_card() {
    const auto& ffts = SdrConstants::GetFftSizes();
    char fft_info[24];
    std::snprintf(fft_info, sizeof(fft_info), "%d bins", ffts[static_cast<size_t>(selected_fft_size_idx_)]);

    if (ui_obs::widgets::BeginCard(
            "##CardDsp", fonts_.semibold, "Display",
            ui_obs::palette::Cyan, fft_info, ui_obs::palette::TextMuted)) {
        // Quick everyday display controls
        ui_obs::widgets::ToggleSwitch("Show Waterfall", &show_waterfall_, ui_obs::palette::AccentBlue);
        if (ImGui::IsItemHovered()) {
            set_wrapped_tooltip("Show or hide the scrolling waterfall history below the spectrum (W).");
        }
        const float fit_w = ui_obs::dp(72.0f);
        ImGui::SameLine();
        const float rem_w = ImGui::GetContentRegionAvail().x;
        if (rem_w > fit_w + ui_obs::dp(4.0f)) {
            ImGui::SetCursorPosX(ImGui::GetCursorPosX() + rem_w - fit_w);
        }
        if (ImGui::Button("Auto Fit", ImVec2(fit_w, 0.0f))) {
            auto_fit_db_range();
        }
        if (ImGui::IsItemHovered()) {
            set_wrapped_tooltip("Re-engage automatic vertical scaling to track the noise floor and peak signal (A).");
        }

        // Progressive disclosure: expert spectrum & waterfall controls
        if (render_collapsible_section("##DisplayOptions", "Display & Waterfall Options", show_display_options_, fonts_.semibold)) {
            // Clean 2-column table for FFT Resolution & Color Palette (no SameLine offset drift)
            ImGui::PushStyleVar(ImGuiStyleVar_CellPadding, ImVec2(ui_obs::dp(3.0f), ui_obs::dp(2.0f)));
            if (ImGui::BeginTable("##DspFftPalTbl", 2, ImGuiTableFlags_SizingStretchSame)) {
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                ImGui::TextColored(ui_obs::palette::TextMuted, "FFT Resolution");
                ImGui::TableSetColumnIndex(1);
                ImGui::TextColored(ui_obs::palette::TextMuted, "Color Palette");

                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                char fft_lbl[24];
                std::snprintf(fft_lbl, sizeof(fft_lbl), "%d", ffts[static_cast<size_t>(selected_fft_size_idx_)]);
                ImGui::SetNextItemWidth(-FLT_MIN);
                if (ImGui::BeginCombo("##FftBins", fft_lbl)) {
                    for (int i = 0; i < static_cast<int>(ffts.size()); ++i) {
                        char opt[24];
                        std::snprintf(opt, sizeof(opt), "%d bins", ffts[static_cast<size_t>(i)]);
                        const bool is_sel = (selected_fft_size_idx_ == i);
                        if (ImGui::Selectable(opt, is_sel)) {
                            selected_fft_size_idx_ = i;
                            dsp_.set_fft_size(ffts[static_cast<size_t>(i)]);
                        }
                        if (is_sel) ImGui::SetItemDefaultFocus();
                    }
                    ImGui::EndCombo();
                }
                if (ImGui::IsItemHovered()) {
                    set_wrapped_tooltip("Number of frequency bins per spectrum frame. Higher values show finer detail with a slightly slower update rate.");
                }

                ImGui::TableSetColumnIndex(1);
                const auto& palettes = Waterfall::get_palette_names();
                const char* cur_pal = (selected_palette_idx_ >= 0 && selected_palette_idx_ < static_cast<int>(palettes.size()))
                    ? palettes[static_cast<size_t>(selected_palette_idx_)].c_str()
                    : "Viridis";
                ImGui::SetNextItemWidth(-FLT_MIN);
                if (ImGui::BeginCombo("##WfPalette", cur_pal)) {
                    for (int i = 0; i < static_cast<int>(palettes.size()); ++i) {
                        const bool is_sel = (selected_palette_idx_ == i);
                        if (ImGui::Selectable(palettes[static_cast<size_t>(i)].c_str(), is_sel)) {
                            selected_palette_idx_ = i;
                            waterfall_.set_palette(static_cast<WaterfallPalette>(i));
                            gpu_wf_need_recolor_ = true;
                        }
                        if (is_sel) ImGui::SetItemDefaultFocus();
                    }
                    ImGui::EndCombo();
                }
                if (ImGui::IsItemHovered()) {
                    set_wrapped_tooltip("Color map used to draw signal strength in the waterfall history.");
                }
                ImGui::EndTable();
            }
            ImGui::PopStyleVar();

            // Full-width spectrum smoothing with right-click reset
            ImGui::SetNextItemWidth(-1.0f);
            if (ui_obs::widgets::SliderFloatAccent("##AvgFactor", &avg_factor_, 0.0f, 0.95f,
                                                   "Smoothing: %.2f", ui_obs::palette::Cyan,
                                                   0, true, SdrConstants::DEFAULT_AVG_FACTOR)) {
                dsp_.set_averaging(avg_factor_);
            }
            if (ImGui::IsItemHovered()) {
                set_wrapped_tooltip("Averages successive spectrum frames together. Higher values smooth out noise but respond more slowly. Right-click to reset.");
            }

            // Dynamic range Min / Max sliders (mode-aware, 2-column table, disengages Auto Scale & y_manual)
            float* cur_min = &fft_min_db_;
            float* cur_max = &fft_max_db_;
            float s_min_lo = -140.0f, s_min_hi = -15.0f;
            float s_max_lo = -130.0f, s_max_hi = 10.0f;
            float min_gap = 5.0f;
            float def_min = SdrConstants::DEFAULT_FFT_MIN_DB;
            float def_max = SdrConstants::DEFAULT_FFT_MAX_DB;
            const char* range_hdr = "Level Range (dBFS)";
            const char* min_fmt = "Min %.0f dB";
            const char* max_fmt = "Max %.0f dB";

            if (display_mode_ == astro::LiveDisplayMode::FlattenedDb) {
                cur_min = &flat_min_db_;
                cur_max = &flat_max_db_;
                s_min_lo = -25.0f; s_min_hi = 10.0f;
                s_max_lo = -5.0f;  s_max_hi = 60.0f;
                min_gap = 1.0f;
                def_min = -1.5f;
                def_max = 4.0f;
                range_hdr = "Level Range (Flat dB)";
                min_fmt = "Min %.1f dB";
                max_fmt = "Max %.1f dB";
            } else if (display_mode_ == astro::LiveDisplayMode::CalibratedKelvin) {
                cur_min = &kelvin_min_k_;
                cur_max = &kelvin_max_k_;
                s_min_lo = -150.0f; s_min_hi = 100.0f;
                s_max_lo = 10.0f;   s_max_hi = 1500.0f;
                min_gap = 10.0f;
                def_min = -15.0f;
                def_max = 60.0f;
                range_hdr = "Level Range (T_A K)";
                min_fmt = "Min %.0f K";
                max_fmt = "Max %.0f K";
            }

            ImGui::TextColored(ui_obs::palette::TextMuted, "%s", range_hdr);
            ImGui::PushStyleVar(ImGuiStyleVar_CellPadding, ImVec2(ui_obs::dp(3.0f), ui_obs::dp(2.0f)));
            if (ImGui::BeginTable("##DspRangeTbl", 2, ImGuiTableFlags_SizingStretchSame)) {
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                ImGui::SetNextItemWidth(-FLT_MIN);
                if (ui_obs::widgets::SliderFloatAccent("##MinDb", cur_min, s_min_lo, s_min_hi, min_fmt,
                                                       ui_obs::palette::AccentBlue, 0, true, def_min)) {
                    if (*cur_min > *cur_max - min_gap) *cur_min = *cur_max - min_gap;
                    auto_scale_y_ = false;
                    spec_interact_zoom_.y_manual = false;
                    spec_interact_zoom_.sync_active();
                    waterfall_.recolor(*cur_min, *cur_max);
                    gpu_wf_need_recolor_ = true;
                }
                if (ImGui::IsItemHovered()) {
                    set_wrapped_tooltip("Lowest level shown at the bottom of the spectrum and darkest waterfall color. Right-click to reset.");
                }

                ImGui::TableSetColumnIndex(1);
                ImGui::SetNextItemWidth(-FLT_MIN);
                if (ui_obs::widgets::SliderFloatAccent("##MaxDb", cur_max, s_max_lo, s_max_hi, max_fmt,
                                                       ui_obs::palette::AccentBlue, 0, true, def_max)) {
                    if (*cur_max < *cur_min + min_gap) *cur_max = *cur_min + min_gap;
                    auto_scale_y_ = false;
                    spec_interact_zoom_.y_manual = false;
                    spec_interact_zoom_.sync_active();
                    waterfall_.recolor(*cur_min, *cur_max);
                    gpu_wf_need_recolor_ = true;
                }
                if (ImGui::IsItemHovered()) {
                    set_wrapped_tooltip("Highest level shown at the top of the spectrum and brightest waterfall color. Right-click to reset.");
                }
                ImGui::EndTable();
            }
            ImGui::PopStyleVar();

            if (ImGui::BeginTable("##DspToggles", 2, ImGuiTableFlags_SizingStretchSame)) {
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                ui_obs::widgets::ToggleSwitch("Fill Trace", &fill_spectrum_, ui_obs::palette::Cyan);
                if (ImGui::IsItemHovered()) {
                    set_wrapped_tooltip("Shade the area underneath the live spectrum trace.");
                }
                ImGui::TableSetColumnIndex(1);
                ui_obs::widgets::ToggleSwitch("Peak Hold", &show_peak_hold_, ui_obs::palette::Amber);
                if (ImGui::IsItemHovered()) {
                    set_wrapped_tooltip("Keep an amber envelope showing the strongest signal seen at each frequency (P).");
                }

                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                ui_obs::widgets::ToggleSwitch("Bg Curve", &show_live_bg_overlay_, ui_obs::palette::Orange);
                if (ImGui::IsItemHovered()) {
                    set_wrapped_tooltip("Show the subtle dashed orange live background estimate in Raw dBFS mode.");
                }
                ImGui::TableSetColumnIndex(1);
                if (ui_obs::widgets::ToggleSwitch("Auto Scale", &auto_scale_y_, ui_obs::palette::Cyan)) {
                    if (auto_scale_y_) {
                        auto_scale_snap_next_ = true;
                        spec_interact_zoom_.y_manual = false;
                        spec_interact_zoom_.sync_active();
                    }
                }
                if (ImGui::IsItemHovered()) {
                    set_wrapped_tooltip("Smoothly keep the vertical scale fitted to the DC-free noise floor and peak signal (A).");
                }
                ImGui::EndTable();
            }
        }
    }
    ui_obs::widgets::EndCard();
}

void UiRecordPanel::render_recording_card() {
    auto now = std::chrono::steady_clock::now();
    if (last_stats_time_.time_since_epoch().count() == 0 ||
        std::chrono::duration_cast<std::chrono::milliseconds>(now - last_stats_time_).count() >= 180) {
        last_stats_ = writer_.get_stats();
        last_stats_time_ = now;
    }

    const bool is_rec = writer_.is_recording();
    const bool has_io_err = last_stats_.io_error || writer_.has_io_error();

    if (ui_obs::widgets::BeginCard(
            "##CardRecord", fonts_.semibold, "Recording",
            is_rec ? ui_obs::palette::Red : ui_obs::palette::Emerald,
            has_io_err ? "I/O Error" : (is_rec ? "Recording" : "CS16 I/Q"),
            (is_rec || has_io_err) ? ui_obs::palette::Red : ui_obs::palette::TextMuted)) {
        // Inline red I/O error banner
        if (has_io_err) {
            ImGui::PushStyleColor(ImGuiCol_ChildBg, ui_obs::palette::Tint(ui_obs::palette::Red, 0.16f));
            ImGui::PushStyleColor(ImGuiCol_Border, ui_obs::palette::Tint(ui_obs::palette::Red, 0.72f));
            ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(ui_obs::dp(8.0f), ui_obs::dp(6.0f)));
            ImGui::BeginChild("##RecIoErrBanner", ImVec2(-1.0f, 0.0f),
                              ImGuiChildFlags_Borders | ImGuiChildFlags_AutoResizeY);
            {
                ui_obs::ScopedFont ef(fonts_.semibold, 12.0f);
                ImGui::TextColored(ui_obs::palette::Red, "Disk Write Error");
            }
            ImGui::TextWrapped("Recording halted due to a disk write error or low free space. Check destination folder permissions and available storage.");
            ImGui::EndChild();
            ImGui::PopStyleVar();
            ImGui::PopStyleColor(2);
        }

        // Clean 2-column table for File Prefix + Duration (s) with "Manual" placeholder when 0
        ImGui::BeginDisabled(is_rec);
        ImGui::PushStyleVar(ImGuiStyleVar_CellPadding, ImVec2(ui_obs::dp(3.0f), ui_obs::dp(2.0f)));
        if (ImGui::BeginTable("##RecPrefixDurTbl", 2, ImGuiTableFlags_SizingStretchProp)) {
            ImGui::TableSetupColumn("Prefix", ImGuiTableColumnFlags_WidthStretch, 0.64f);
            ImGui::TableSetupColumn("Dur",    ImGuiTableColumnFlags_WidthStretch, 0.36f);

            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::TextColored(ui_obs::palette::TextMuted, "File Prefix");
            ImGui::TableSetColumnIndex(1);
            ImGui::TextColored(ui_obs::palette::TextMuted, "Duration (s)");
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
                set_wrapped_tooltip("Auto-stop duration in seconds. Leave blank or 0 to stop recording manually.");
            }

            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::SetNextItemWidth(-FLT_MIN);
            ImGui::InputText("##RecPrefix", record_prefix_buf_, sizeof(record_prefix_buf_));
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
                set_wrapped_tooltip("Name prefix added to the timestamped .cs16 recording file.");
            }

            ImGui::TableSetColumnIndex(1);
            ImGui::SetNextItemWidth(-FLT_MIN);
            if (ImGui::InputTextWithHint("##RecDur", "Manual", record_dur_buf_, sizeof(record_dur_buf_),
                                         ImGuiInputTextFlags_CharsDecimal)) {
                char* endp = nullptr;
                const double v = std::strtod(record_dur_buf_, &endp);
                if (record_dur_buf_[0] == '\0' || endp == record_dur_buf_ || !std::isfinite(v) || v <= 0.0) {
                    record_duration_s_ = 0.0f;
                } else {
                    record_duration_s_ = static_cast<float>(std::clamp(v, 1.0, 86400.0));
                }
            }
            if (ImGui::IsItemDeactivatedAfterEdit()) {
                set_record_duration_s(record_duration_s_);
            }
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
                set_wrapped_tooltip("Optional auto-stop timer in seconds. Leave blank (Manual) to stop recording yourself.");
            }
            ImGui::EndTable();
        }
        ImGui::PopStyleVar();

        // 1-Click Duration Preset Chips: Manual | 15s | 30s | 60s | 5m
        static constexpr struct { const char* lbl; float secs; } kDurPresets[5] = {
            {"Manual", 0.0f},
            {"15s",   15.0f},
            {"30s",   30.0f},
            {"60s",   60.0f},
            {"5m",   300.0f}
        };
        ImGui::PushStyleVar(ImGuiStyleVar_CellPadding, ImVec2(ui_obs::dp(2.0f), ui_obs::dp(1.0f)));
        ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, ui_obs::dp(3.0f));
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(ui_obs::dp(2.0f), ui_obs::dp(2.5f)));
        if (ImGui::BeginTable("##RecDurPresets", 5, ImGuiTableFlags_SizingStretchSame)) {
            ImGui::TableNextRow();
            ui_obs::ScopedFont chip_f(fonts_.semibold, 11.0f);
            for (int i = 0; i < 5; ++i) {
                ImGui::TableSetColumnIndex(i);
                const bool active = std::abs(record_duration_s_ - kDurPresets[i].secs) < 0.5f;
                ImGui::PushStyleColor(ImGuiCol_Button, active
                    ? ui_obs::palette::Tint(ui_obs::palette::AccentBlue, 0.28f)
                    : ui_obs::palette::BgWell);
                ImGui::PushStyleColor(ImGuiCol_ButtonHovered, active
                    ? ui_obs::palette::Tint(ui_obs::palette::AccentBlue, 0.38f)
                    : ui_obs::palette::SurfaceHover);
                ImGui::PushStyleColor(ImGuiCol_Border, active
                    ? ui_obs::palette::AccentBlue
                    : ui_obs::palette::BorderSubtle);
                ImGui::PushStyleColor(ImGuiCol_Text, active
                    ? ui_obs::palette::TextPrimary
                    : ui_obs::palette::TextMuted);
                if (ImGui::Button(kDurPresets[i].lbl, ImVec2(-FLT_MIN, 0.0f))) {
                    set_record_duration_s(kDurPresets[i].secs);
                }
                ImGui::PopStyleColor(4);
            }
            ImGui::EndTable();
        }
        ImGui::PopStyleVar(3);
        ImGui::EndDisabled();

        // Auto-analyze handoff checkbox
        ImGui::Checkbox("Auto-analyze when finished", &auto_analyze_on_finish_);
        if (ImGui::IsItemHovered()) {
            set_wrapped_tooltip("Automatically switch to the Analyzer tab and run analysis when a timed recording finishes cleanly.");
        }

        // Start / Stop Recording CTA (stable ###RecToggleBtn ID, crisp vector icon)
        const ImVec4 cap_col = is_rec ? ui_obs::palette::Red : ui_obs::palette::AccentBlue;
        ImGui::PushStyleColor(ImGuiCol_Button, ui_obs::palette::Tint(cap_col, 0.24f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ui_obs::palette::Tint(cap_col, 0.42f));
        ImGui::PushStyleColor(ImGuiCol_Border, cap_col);
        {
            ui_obs::ScopedFont bf(fonts_.semibold, 13.5f);
            const char* rec_btn_txt = is_rec ? "Stop Recording" : "Start Recording";
            const float btn_h = ui_obs::dp(30.0f);
            if (ImGui::Button("###RecToggleBtn", ImVec2(-1.0f, btn_h))) {
                if (!is_rec) {
                    if (bg_cal_state_ != BgCalState::Idle) {
                        abort_bg_calibration(true);
                    }
                    if (!sdr_.is_streaming()) sdr_.start_streaming();
                    const uint64_t rec_fc = target_freq_hz_;
                    const uint32_t rec_fs = sdr_.get_current_sample_rate();
                    const float rec_gain = sdr_.get_current_gain();
                    const bool rec_agc = sdr_.is_auto_gain();
                    const bool rec_bt = sdr_.is_bias_tee_enabled();
                    const auto bg_ref = dsp_.get_hardware_reference_snapshot();
                    const bool bg_ref_ok = bg_ref.valid &&
                                           dsp_.has_matching_hardware_reference(rec_fs, rec_gain, rec_agc, rec_bt);

                    const std::string custom_path = build_timestamped_cs16_path(
                        writer_.get_output_dir(), record_prefix_buf_, rec_fc);
                    const std::string path = writer_.start_recording(
                        rec_fs,
                        rec_fc,
                        sdr_.get_device_name(),
                        rec_gain,
                        rec_bt,
                        custom_path,
                        static_cast<double>(record_duration_s_),
                        bg_ref_ok ? &bg_ref : nullptr
                    );
                    if (!path.empty()) {
                        recording_started_timed_ = (record_duration_s_ > 0.0f);
                        manual_stop_requested_ = false;
                        app_state_.set_recording_active(true, path);
                        app_state_.set_last_recorded_file(path);
                    }
                } else {
                    manual_stop_requested_ = true;
                    recording_started_timed_ = false;
                    writer_.stop_recording();
                    app_state_.set_recording_active(false);
                    const std::string last = writer_.get_last_recorded_filepath();
                    if (!last.empty()) app_state_.set_last_recorded_file(last);
                }
                last_stats_ = writer_.get_stats();
                last_stats_time_ = now;
            }
            const ImVec2 bmin = ImGui::GetItemRectMin();
            const ImVec2 bmax = ImGui::GetItemRectMax();
            const ImVec2 tsz = ImGui::CalcTextSize(rec_btn_txt);
            const float icon_r = ui_obs::dp(5.0f);
            const float icon_gap = ui_obs::dp(8.0f);
            const float group_w = icon_r * 2.0f + icon_gap + tsz.x;
            const float gx = std::floor(bmin.x + (bmax.x - bmin.x - group_w) * 0.5f);
            const float cy = (bmin.y + bmax.y) * 0.5f;
            ImDrawList* dl = ImGui::GetWindowDrawList();
            if (is_rec) {
                ui_obs::icons::draw_stop_square(dl, ImVec2(gx + icon_r, cy), ui_obs::dp(5.5f),
                                                ui_obs::palette::U32(ui_obs::palette::Red));
            } else {
                dl->AddCircleFilled(ImVec2(gx + icon_r, cy), ui_obs::dp(4.2f),
                                    ui_obs::palette::U32(ui_obs::palette::Red), 16);
            }
            dl->AddText(ImVec2(std::floor(gx + icon_r * 2.0f + icon_gap),
                               std::floor(bmin.y + (btn_h - tsz.y) * 0.5f)),
                        ui_obs::palette::U32(ui_obs::palette::TextPrimary), rec_btn_txt);
        }
        ImGui::PopStyleColor(3);
        if (ImGui::IsItemHovered()) {
            set_wrapped_tooltip(is_rec
                ? "Stop the active recording and finalize the .cs16 file."
                : "Records raw 16-bit signed I/Q samples (.cs16) with metadata (and active passband background calibration) for offline analysis.");
        }

        if (is_rec && record_duration_s_ > 0.0f) {
            const float target_s = std::max(0.1f, record_duration_s_);
            const float el_s = static_cast<float>(std::max(0.0, last_stats_.elapsed_seconds));
            const float frac = std::clamp(el_s / target_s, 0.0f, 1.0f);
            const float rem_s = std::max(0.0f, target_s - el_s);
            char prog_lbl[64];
            std::snprintf(prog_lbl, sizeof(prog_lbl), "%.1f / %.0f s (%.0f%%)  |  -%.1f s",
                          el_s, target_s, frac * 100.0f, rem_s);
            ImGui::PushStyleColor(ImGuiCol_PlotHistogram, ui_obs::palette::Tint(ui_obs::palette::Red, 0.72f));
            ImGui::PushStyleColor(ImGuiCol_FrameBg, ui_obs::palette::BgDeep);
            ImGui::ProgressBar(frac, ImVec2(-1.0f, ui_obs::dp(18.0f)), prog_lbl);
            ImGui::PopStyleColor(2);
        }

        const std::string status_tc = format_title_case_status(last_stats_, is_rec);
        const ImVec4 status_col = has_io_err ? ui_obs::palette::Red
                                             : (is_rec ? ui_obs::palette::Red : ui_obs::palette::TextMuted);
        const ImVec4 free_col = (last_stats_.free_space_gb > 0.0 && last_stats_.free_space_gb < 0.5)
            ? ui_obs::palette::Red
            : ((last_stats_.free_space_gb > 0.0 && last_stats_.free_space_gb < 2.0)
                ? ui_obs::palette::Amber
                : ui_obs::palette::TextMuted);

        if (ImGui::BeginTable("##RecStatsTbl", 2, ImGuiTableFlags_BordersInnerV | ImGuiTableFlags_SizingStretchSame)) {
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::TextColored(status_col, "Status: %s", status_tc.c_str());
            ImGui::TableSetColumnIndex(1);
            ImGui::TextColored(ui_obs::palette::TextMuted, "Size: %s", last_stats_.size_str.c_str());

            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::TextColored(ui_obs::palette::TextMuted, "Elapsed: %s", last_stats_.elapsed_str.c_str());
            ImGui::TableSetColumnIndex(1);
            ImGui::TextColored(last_stats_.dropped_blocks > 0 ? ui_obs::palette::Red : ui_obs::palette::TextMuted,
                               "Dropped: %llu", static_cast<unsigned long long>(last_stats_.dropped_blocks));

            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::TextColored(free_col, "Free: %s",
                               last_stats_.free_space_str.empty() ? "--" : last_stats_.free_space_str.c_str());
            ImGui::TableSetColumnIndex(1);
            ImGui::TextColored(ui_obs::palette::TextMuted, "Left: %s",
                               last_stats_.time_left_str.empty() ? "--:--:--" : last_stats_.time_left_str.c_str());
            ImGui::EndTable();
        }

        std::string last_file = app_state_.get_last_recorded_file();
        if (last_file.empty()) last_file = writer_.get_last_recorded_filepath();
        const bool can_bridge = (!is_rec && !last_file.empty());

        const float folder_w = ui_obs::dp(88.0f);
        ImGui::BeginDisabled(!can_bridge);
        ImGui::PushStyleColor(ImGuiCol_Button, ui_obs::palette::Tint(ui_obs::palette::AccentBlue, 0.22f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ui_obs::palette::Tint(ui_obs::palette::AccentBlue, 0.40f));
        ImGui::PushStyleColor(ImGuiCol_Border, ui_obs::palette::AccentBlue);
        if (ImGui::Button("Open in Analyzer",
                          ImVec2(std::max(ui_obs::dp(80.0f), ImGui::GetContentRegionAvail().x - folder_w - ui_obs::dp(6.0f)),
                                 ui_obs::dp(28.0f)))) {
            app_state_.switch_to_analyze(last_file, true);
        }
        ImGui::PopStyleColor(3);
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            set_wrapped_tooltip(can_bridge
                ? "Load the latest .cs16 recording into the Analyzer tab."
                : "Record a signal first to open it in the Analyzer.");
        }

        ImGui::SameLine();
        if (ImGui::Button("Open Folder", ImVec2(folder_w, ui_obs::dp(28.0f)))) {
            ui_obs::win_fs::open_folder_in_explorer(writer_.get_output_dir());
        }
        if (ImGui::IsItemHovered()) {
            set_wrapped_tooltip("Open the recordings output folder in Explorer.");
        }
    }
    ui_obs::widgets::EndCard();
}

void UiRecordPanel::render_bias_tee_modal() {
    if (open_bias_modal_) {
        if (!writer_.is_recording()) {
            ImGui::OpenPopup("Enable 4.5V Bias-T Power?");
        }
        open_bias_modal_ = false;
    }
    const ImVec2 center = ImGui::GetMainViewport()->GetCenter();
    ImGui::SetNextWindowPos(center, ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
    if (ImGui::BeginPopupModal("Enable 4.5V Bias-T Power?", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
        const bool rec_busy = writer_.is_recording();
        ImGui::TextColored(ui_obs::palette::Amber, "Caution: +4.5V DC Power on Antenna Port");
        ImGui::Spacing();
        ImGui::TextWrapped("Enabling Bias-T powers an inline 4.5V LNA through the coax cable via the receiver's antenna connector.");
        ImGui::TextWrapped("Only enable this if your antenna feed has a bias-tee LNA or DC block. Connecting a DC-shorted antenna can damage the receiver.");
        ImGui::Separator();

        ImGui::BeginDisabled(rec_busy);
        if (ImGui::Button("Enable 4.5V Bias-T", ImVec2(ui_obs::dp(165.0f), ui_obs::dp(30.0f)))) {
            abort_bg_calibration(true);
            bias_tee_enabled_ = true;
            pending_bias_tee_sync_ = true;
            pending_bias_tee_target_ = true;
            last_bias_req_time_ = std::chrono::steady_clock::now();
            sdr_.request_bias_tee(true);
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled) && rec_busy) {
            set_wrapped_tooltip(kRecLockTooltip);
        }
        ImGui::SameLine();
        if (ImGui::Button("Cancel", ImVec2(ui_obs::dp(100.0f), ui_obs::dp(30.0f)))) {
            bias_tee_enabled_ = sdr_.is_bias_tee_enabled();
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndPopup();
    }
}

void UiRecordPanel::render_display_area(ID3D11DeviceContext* context, float width, float height) {
    ImGui::BeginChild("##RecDisplayCol", ImVec2(width, height), false,
                      ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);

    const uint64_t f_hz = sdr_.get_current_frequency();
    const uint32_t rate_hz = sdr_.get_current_sample_rate();
    const bool has_new = dsp_.get_power_spectrum(spectrum_data_, peak_freq_hz_, peak_dbfs_, f_hz, rate_hz);
    if (has_new) {
        pending_wf_sample_ = true;
    }

    update_active_trace_and_autoscale(has_new, f_hz, rate_hz);

    const std::vector<float>& active_trace =
        (display_mode_ == astro::LiveDisplayMode::FlattenedDb && !flattened_data_.empty())
            ? flattened_data_
            : ((display_mode_ == astro::LiveDisplayMode::CalibratedKelvin && !kelvin_data_.empty())
                ? kelvin_data_
                : spectrum_data_);

    if (has_new || peak_hold_data_.empty() || peak_hold_mode_ != display_mode_) {
        update_peak_hold(static_cast<double>(f_hz), static_cast<double>(rate_hz), active_trace);
    }

    const float gap = ui_obs::dp(6.0f);
    if (!show_waterfall_) hover_wf_active_ = false;

    if (show_waterfall_) {
        const float spec_h = std::max(ui_obs::dp(160.0f), std::floor((height - gap) * 0.52f));
        const float wf_h   = std::max(ui_obs::dp(140.0f), height - spec_h - gap);
        render_spectrum_card(width, spec_h);
        ImGui::Dummy(ImVec2(0.0f, gap));
        render_waterfall_card(context, width, wf_h);
    } else {
        render_spectrum_card(width, height);
    }

    ImGui::EndChild();
}

void UiRecordPanel::render_spectrum_card(float width, float height) {
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ui_obs::palette::Surface);
    ImGui::PushStyleColor(ImGuiCol_Border, ui_obs::palette::BorderSubtle);
    ImGui::BeginChild("##RecSpectrumCard", ImVec2(width, height), ImGuiChildFlags_Borders,
                      ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);

    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImVec2 wpos = ImGui::GetWindowPos();

    const bool streaming = sdr_.is_streaming();
    const bool rec_active = writer_.is_recording();
    const bool cal_active = (bg_cal_state_ != BgCalState::Idle);
    const std::vector<float>& active_trace =
        (display_mode_ == astro::LiveDisplayMode::FlattenedDb)
            ? flattened_data_
            : ((display_mode_ == astro::LiveDisplayMode::CalibratedKelvin)
                ? kelvin_data_
                : spectrum_data_);
    const bool has_trace = !active_trace.empty();

    const bool has_hw_ref = dsp_.has_matching_hardware_reference(
        sdr_.get_current_sample_rate(),
        sdr_.get_current_gain(),
        sdr_.is_auto_gain(),
        sdr_.is_bias_tee_enabled());
    const astro::LiveBgSource active_bg_src = dsp_.get_active_bg_source();

    // Build header telemetry strings
    char telem_primary[96] = "";
    char telem_secondary[128] = "";
    if (has_trace) {
        if (display_mode_ == astro::LiveDisplayMode::RawDbfs) {
            std::snprintf(telem_primary, sizeof(telem_primary),
                          "Peak: %.4f MHz (%.1f dBFS)", peak_freq_hz_ / 1e6, peak_dbfs_);
            std::snprintf(telem_secondary, sizeof(telem_secondary),
                          "Noise Floor: %.1f dBFS  |  SNR: %.1f dB%s",
                          dsp_.get_noise_floor_db(), dsp_.get_snr_db(), streaming ? "" : "  |  Stopped");
        } else if (display_mode_ == astro::LiveDisplayMode::FlattenedDb) {
            std::snprintf(telem_primary, sizeof(telem_primary),
                          "Peak: %+.2f dB (%.4f MHz)", active_peak_val_, active_peak_freq_hz_ / 1e6);
            std::snprintf(telem_secondary, sizeof(telem_secondary),
                          "Bg: %s%s", bg_source_human_label(active_bg_src), streaming ? "" : "  |  Stopped");
        } else {
            if (has_hi_kelvin_peak_) {
                std::snprintf(telem_primary, sizeof(telem_primary), "H I Peak: %+.1f K", hi_kelvin_peak_k_);
            } else {
                std::snprintf(telem_primary, sizeof(telem_primary),
                              "Peak: %+.1f K (%.4f MHz)", active_peak_val_, active_peak_freq_hz_ / 1e6);
            }
            std::snprintf(telem_secondary, sizeof(telem_secondary),
                          "T_sys %.0f K  |  Bg: %s%s",
                          live_tsys_k_, bg_source_human_label(active_bg_src), streaming ? "" : "  |  Stopped");
        }
    } else {
        std::snprintf(telem_primary, sizeof(telem_primary), "%s",
                      streaming ? "Waiting for samples..." : "Stopped");
    }

    // Measure header groups to choose responsive 1-row vs 2-row layout (controls NEVER silently clip)
    const float ctrl_h = ui_obs::dp(21.0f);
    const float seg_w_raw = ui_obs::dp(38.0f);
    const float seg_w_flat = ui_obs::dp(54.0f);
    const float seg_w_k = ui_obs::dp(54.0f);
    const float mode_seg_w = seg_w_raw + seg_w_flat + seg_w_k + ui_obs::dp(4.0f);
    const float auto_w = ui_obs::dp(70.0f);
    const float pk_w = ui_obs::dp(68.0f);
    const float clr_w = show_peak_hold_ ? ui_obs::dp(44.0f) : 0.0f;
    const float cal_btn_w = cal_active ? (ui_obs::dp(106.0f) + ui_obs::dp(4.0f) + ui_obs::dp(50.0f)) : ui_obs::dp(84.0f);
    const float ref_chip_w = (has_hw_ref && !cal_active) ? (ui_obs::dp(50.0f) + ui_obs::dp(18.0f) + ui_obs::dp(2.0f)) : 0.0f;
    const float grp_gap = ui_obs::dp(6.0f);

    const float view_and_scale_w = mode_seg_w + grp_gap + auto_w + grp_gap + pk_w + (clr_w > 0.0f ? ui_obs::dp(4.0f) + clr_w : 0.0f);
    const float bg_ctrl_w = cal_btn_w + (ref_chip_w > 0.0f ? grp_gap + ref_chip_w : 0.0f);
    const float all_ctrl_w = view_and_scale_w + grp_gap + bg_ctrl_w;

    float title_w = 0.0f;
    {
        ui_obs::ScopedFont hf(fonts_.semibold, 13.0f);
        title_w = ImGui::CalcTextSize("Live Spectrum").x;
    }
    float telem_w = 0.0f;
    {
        ui_obs::ScopedFont mf(fonts_.mono, 12.0f);
        telem_w = ImGui::CalcTextSize(telem_primary).x +
                  (telem_secondary[0] ? (ui_obs::dp(10.0f) + ImGui::CalcTextSize(telem_secondary).x) : 0.0f);
    }

    const float row_avail_w = ImGui::GetContentRegionAvail().x;
    const bool fit_single_row = (title_w + ui_obs::dp(12.0f) + telem_w + ui_obs::dp(12.0f) + all_ctrl_w <= row_avail_w);
    const bool fit_ctrl_row1  = (title_w + ui_obs::dp(10.0f) + all_ctrl_w <= row_avail_w);

    auto draw_mode_selector = [&]() {
        const ImVec2 tmin = ImGui::GetCursorScreenPos();
        const ImVec2 tmax(tmin.x + mode_seg_w, tmin.y + ctrl_h);
        dl->AddRectFilled(tmin, tmax, ui_obs::palette::U32(ui_obs::palette::BgWell), ui_obs::dp(4.0f), ImDrawFlags_RoundAll);
        dl->AddRect(tmin, tmax, ui_obs::palette::PlotBorder32, ui_obs::dp(4.0f), 1.0f, ImDrawFlags_RoundAll);

        struct ModeOpt { const char* id; const char* lbl; astro::LiveDisplayMode mode; float w; const char* tip; };
        const ModeOpt opts[3] = {
            {"##ModeRaw",  "Raw",     astro::LiveDisplayMode::RawDbfs,          seg_w_raw,
             "Raw live spectrum in dBFS with optional dashed orange live background estimate."},
            {"##ModeFlat", "Flat dB", astro::LiveDisplayMode::FlattenedDb,      seg_w_flat,
             "Background-flattened spectrum (0 dB continuum) and flattened waterfall for spotting weak H I emission."},
            {"##ModeK",    "T_A (K)", astro::LiveDisplayMode::CalibratedKelvin, seg_w_k,
             "Approximate antenna temperature spectrum scaled by T_sys = 100 K above the live background."}
        };

        float sx = tmin.x + ui_obs::dp(2.0f);
        ui_obs::ScopedFont sf(fonts_.semibold, 11.0f);
        for (int i = 0; i < 3; ++i) {
            const ImVec2 smin(sx, tmin.y + ui_obs::dp(2.0f));
            const ImVec2 smax(sx + opts[i].w, tmax.y - ui_obs::dp(2.0f));
            ImGui::SetCursorScreenPos(smin);
            if (ImGui::InvisibleButton(opts[i].id, ImVec2(opts[i].w, ctrl_h - ui_obs::dp(4.0f)))) {
                set_display_mode(opts[i].mode);
            }
            const bool hov = ImGui::IsItemHovered();
            const bool active = (display_mode_ == opts[i].mode);
            if (hov) {
                ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                set_wrapped_tooltip(opts[i].tip);
            }
            if (active) {
                dl->AddRectFilled(smin, smax, ui_obs::palette::U32(ui_obs::palette::Cyan, 0.24f),
                                  ui_obs::dp(3.0f), ImDrawFlags_RoundAll);
                dl->AddRect(smin, smax, ui_obs::palette::U32(ui_obs::palette::Cyan, 0.72f),
                            ui_obs::dp(3.0f), 1.0f, ImDrawFlags_RoundAll);
            } else if (hov) {
                dl->AddRectFilled(smin, smax, ui_obs::palette::U32(ui_obs::palette::SurfaceHover, 0.65f),
                                  ui_obs::dp(3.0f), ImDrawFlags_RoundAll);
            }
            const ImVec2 lsz = ImGui::CalcTextSize(opts[i].lbl);
            const ImU32 lcol = active ? ui_obs::palette::U32(ui_obs::palette::Cyan)
                                      : ui_obs::palette::U32(hov ? ui_obs::palette::TextPrimary : ui_obs::palette::TextMuted);
            dl->AddText(ImVec2(std::floor(smin.x + (opts[i].w - lsz.x) * 0.5f),
                               std::floor(smin.y + (smax.y - smin.y - lsz.y) * 0.5f)),
                        lcol, opts[i].lbl);
            sx += opts[i].w;
        }
        ImGui::SetCursorScreenPos(tmin);
        ImGui::Dummy(ImVec2(mode_seg_w, ctrl_h));
    };

    auto draw_bg_controls = [&]() {
        ui_obs::ScopedFont bf(fonts_.semibold, 11.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, ui_obs::dp(3.0f));
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(ui_obs::dp(5.0f), ui_obs::dp(2.0f)));

        if (cal_active) {
            const double el_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - bg_cal_stage_start_).count();
            const float prog = (bg_cal_state_ == BgCalState::Settling)
                ? 0.05f
                : static_cast<float>(std::clamp(el_s / 5.0, 0.0, 1.0));
            const double rem_s = (bg_cal_state_ == BgCalState::Settling)
                ? 5.0
                : std::max(0.0, 5.0 - el_s);

            const float pill_w = ui_obs::dp(106.0f);
            const ImVec2 pmin = ImGui::GetCursorScreenPos();
            const ImVec2 pmax(pmin.x + pill_w, pmin.y + ctrl_h);
            dl->AddRectFilled(pmin, pmax, ui_obs::palette::U32(ui_obs::palette::Amber, 0.14f),
                              ui_obs::dp(3.0f), ImDrawFlags_RoundAll);
            dl->AddRectFilled(pmin, ImVec2(pmin.x + pill_w * prog, pmax.y),
                              ui_obs::palette::U32(ui_obs::palette::Amber, 0.28f),
                              ui_obs::dp(3.0f), ImDrawFlags_RoundAll);
            dl->AddRect(pmin, pmax, ui_obs::palette::U32(ui_obs::palette::Amber, 0.78f),
                        ui_obs::dp(3.0f), 1.0f, ImDrawFlags_RoundAll);

            char cal_txt[32];
            if (bg_cal_state_ == BgCalState::Settling) {
                std::snprintf(cal_txt, sizeof(cal_txt), "Settling...");
            } else {
                std::snprintf(cal_txt, sizeof(cal_txt), "Calibrating %.1fs", rem_s);
            }
            const ImVec2 csz = ImGui::CalcTextSize(cal_txt);
            dl->AddText(ImVec2(std::floor(pmin.x + (pill_w - csz.x) * 0.5f),
                               std::floor(pmin.y + (ctrl_h - csz.y) * 0.5f)),
                        ui_obs::palette::U32(ui_obs::palette::Amber), cal_txt);
            ImGui::InvisibleButton("##BgCalProgressPill", ImVec2(pill_w, ctrl_h));
            if (ImGui::IsItemHovered()) {
                char tip[128];
                std::snprintf(tip, sizeof(tip),
                              "Integrating off-band reference at %.3f MHz. Will return to %.3f MHz automatically.",
                              static_cast<double>(bg_cal_off_fc_hz_) * 1e-6,
                              static_cast<double>(bg_cal_saved_fc_hz_) * 1e-6);
                set_wrapped_tooltip(tip);
            }

            ImGui::SameLine(0.0f, ui_obs::dp(4.0f));
            ImGui::PushStyleColor(ImGuiCol_Button, ui_obs::palette::Tint(ui_obs::palette::Red, 0.20f));
            ImGui::PushStyleColor(ImGuiCol_Border, ui_obs::palette::Tint(ui_obs::palette::Red, 0.65f));
            ImGui::PushStyleColor(ImGuiCol_Text, ui_obs::palette::Red);
            if (ImGui::Button("Cancel##BgCalCancel", ImVec2(ui_obs::dp(50.0f), ctrl_h))) {
                abort_bg_calibration(true);
            }
            ImGui::PopStyleColor(3);
            if (ImGui::IsItemHovered()) {
                set_wrapped_tooltip("Cancel background calibration and immediately return to the original frequency.");
            }
        } else {
            const bool cal_disabled = !streaming || rec_active;
            ImGui::BeginDisabled(cal_disabled);
            ImGui::PushStyleColor(ImGuiCol_Button, ui_obs::palette::BgWell);
            ImGui::PushStyleColor(ImGuiCol_Border, ui_obs::palette::Border);
            ImGui::PushStyleColor(ImGuiCol_Text, ui_obs::palette::TextPrimary);
            if (ImGui::Button("Calibrate Bg", ImVec2(cal_btn_w, ctrl_h))) {
                start_bg_calibration();
            }
            ImGui::PopStyleColor(3);
            ImGui::EndDisabled();
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
                if (rec_active) {
                    set_wrapped_tooltip(kRecLockTooltip);
                } else if (!streaming) {
                    set_wrapped_tooltip("Start the receiver first to run a 5 s automatic off-band background calibration.");
                } else {
                    set_wrapped_tooltip("Automatically tunes off-band for 5 seconds to measure the hardware passband shape, returns to your frequency, and attaches the reference to recordings.");
                }
            }

            if (has_hw_ref) {
                const auto ref_snap = dsp_.get_hardware_reference_snapshot();
                ImGui::SameLine(0.0f, grp_gap);

                const float chip_w = ui_obs::dp(50.0f);
                const float x_w = ui_obs::dp(18.0f);
                const ImVec2 rmin = ImGui::GetCursorScreenPos();
                const ImVec2 rmax(rmin.x + chip_w, rmin.y + ctrl_h);
                dl->AddRectFilled(rmin, rmax, ui_obs::palette::U32(ui_obs::palette::Emerald, 0.16f),
                                  ui_obs::dp(3.0f), ImDrawFlags_RoundAll);
                dl->AddRect(rmin, rmax, ui_obs::palette::U32(ui_obs::palette::Emerald, 0.65f),
                            ui_obs::dp(3.0f), 1.0f, ImDrawFlags_RoundAll);
                const ImVec2 rsz = ImGui::CalcTextSize("Bg Ref");
                dl->AddText(ImVec2(std::floor(rmin.x + (chip_w - rsz.x) * 0.5f),
                                   std::floor(rmin.y + (ctrl_h - rsz.y) * 0.5f)),
                            ui_obs::palette::U32(ui_obs::palette::Emerald), "Bg Ref");
                ImGui::InvisibleButton("##BgRefChip", ImVec2(chip_w, ctrl_h));
                if (ImGui::IsItemHovered()) {
                    char rtip[224];
                    std::snprintf(rtip, sizeof(rtip),
                                  "Hardware passband reference active (%s).\nRef LO: %.3f MHz  |  Integration: %.1f s.\nAutomatically saved (.bgcal.json) with recordings.",
                                  bg_source_human_label(ref_snap.source),
                                  static_cast<double>(ref_snap.ref_center_freq_hz) * 1e-6,
                                  ref_snap.integration_s);
                    set_wrapped_tooltip(rtip);
                }

                ImGui::SameLine(0.0f, ui_obs::dp(2.0f));
                ImGui::PushStyleColor(ImGuiCol_Button, ui_obs::palette::Tint(ui_obs::palette::Emerald, 0.12f));
                ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ui_obs::palette::Tint(ui_obs::palette::Red, 0.28f));
                ImGui::PushStyleColor(ImGuiCol_Border, ui_obs::palette::Tint(ui_obs::palette::Emerald, 0.55f));
                ImGui::PushStyleColor(ImGuiCol_Text, ui_obs::palette::Emerald);
                if (ImGui::Button("x##ClearBgRef", ImVec2(x_w, ctrl_h))) {
                    dsp_.clear_hardware_reference();
                    auto_scale_snap_next_ = true;
                }
                ImGui::PopStyleColor(4);
                if (ImGui::IsItemHovered()) {
                    set_wrapped_tooltip("Clear hardware passband reference and revert to live self-calibrated background.");
                }
            }
        }
        ImGui::PopStyleVar(2);
    };

    auto draw_scale_and_peak_controls = [&]() {
        ui_obs::ScopedFont bf(fonts_.semibold, 11.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, ui_obs::dp(3.0f));
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(ui_obs::dp(5.0f), ui_obs::dp(2.0f)));

        ImGui::PushStyleColor(ImGuiCol_Button, auto_scale_y_
            ? ui_obs::palette::Tint(ui_obs::palette::Cyan, 0.22f)
            : ui_obs::palette::BgWell);
        ImGui::PushStyleColor(ImGuiCol_Border, auto_scale_y_
            ? ui_obs::palette::Tint(ui_obs::palette::Cyan, 0.68f)
            : ui_obs::palette::BorderSubtle);
        ImGui::PushStyleColor(ImGuiCol_Text, auto_scale_y_ ? ui_obs::palette::Cyan : ui_obs::palette::TextMuted);
        if (ImGui::Button("Auto Scale", ImVec2(auto_w, ctrl_h))) {
            auto_scale_y_ = !auto_scale_y_;
            if (auto_scale_y_) {
                auto_scale_snap_next_ = true;
                spec_interact_zoom_.y_manual = false;
                spec_interact_zoom_.sync_active();
            }
        }
        if (ImGui::IsItemHovered()) {
            set_wrapped_tooltip(auto_scale_y_
                ? "DC-free automatic vertical scaling is ON. Click to lock current Y scale, or press A anytime to re-engage."
                : "Click (or press A) to re-engage smooth DC-free automatic vertical scaling.");
        }
        ImGui::PopStyleColor(3);

        ImGui::SameLine(0.0f, grp_gap);
        ImGui::PushStyleColor(ImGuiCol_Button, show_peak_hold_
            ? ui_obs::palette::Tint(ui_obs::palette::Amber, 0.22f)
            : ui_obs::palette::BgWell);
        ImGui::PushStyleColor(ImGuiCol_Border, show_peak_hold_
            ? ui_obs::palette::Tint(ui_obs::palette::Amber, 0.65f)
            : ui_obs::palette::BorderSubtle);
        ImGui::PushStyleColor(ImGuiCol_Text, show_peak_hold_ ? ui_obs::palette::Amber : ui_obs::palette::TextMuted);
        if (ImGui::Button("Peak Hold", ImVec2(pk_w, ctrl_h))) {
            show_peak_hold_ = !show_peak_hold_;
        }
        if (ImGui::IsItemHovered()) {
            set_wrapped_tooltip("Show or hide the amber peak-hold envelope (P).");
        }
        ImGui::PopStyleColor(3);

        if (show_peak_hold_) {
            ImGui::SameLine(0.0f, ui_obs::dp(4.0f));
            if (ImGui::Button("Clear##PeakClr", ImVec2(clr_w, ctrl_h))) {
                peak_hold_data_.clear();
            }
            if (ImGui::IsItemHovered()) {
                set_wrapped_tooltip("Reset the peak-hold trace.");
            }
        }
        ImGui::PopStyleVar(2);
    };

    auto draw_telemetry_text = [&]() {
        ui_obs::ScopedFont mf(fonts_.mono, 12.0f);
        const ImVec4 pri_col = (display_mode_ == astro::LiveDisplayMode::CalibratedKelvin && has_hi_kelvin_peak_)
            ? ui_obs::palette::Amber
            : (has_trace ? ui_obs::palette::Cyan : ui_obs::palette::TextMuted);
        ImGui::TextColored(pri_col, "%s", telem_primary);
        if (telem_secondary[0]) {
            ImGui::SameLine(0.0f, ui_obs::dp(10.0f));
            ImGui::TextColored(ui_obs::palette::TextMuted, "%s", telem_secondary);
        }
    };

    const float row1_y = ImGui::GetCursorScreenPos().y;
    const float right_edge_x = wpos.x + width - ui_obs::dp(10.0f);

    if (fit_single_row) {
        {
            ui_obs::ScopedFont hf(fonts_.semibold, 13.0f);
            ImGui::TextColored(ui_obs::palette::TextPrimary, "Live Spectrum");
        }
        ImGui::SameLine(0.0f, ui_obs::dp(12.0f));
        draw_telemetry_text();

        ImGui::SameLine();
        ImGui::SetCursorScreenPos(ImVec2(std::max(ImGui::GetItemRectMax().x + ui_obs::dp(8.0f), right_edge_x - all_ctrl_w),
                                         row1_y - ui_obs::dp(1.0f)));
        draw_mode_selector();
        ImGui::SameLine(0.0f, grp_gap);
        draw_bg_controls();
        ImGui::SameLine(0.0f, grp_gap);
        draw_scale_and_peak_controls();
    } else if (fit_ctrl_row1) {
        {
            ui_obs::ScopedFont hf(fonts_.semibold, 13.0f);
            ImGui::TextColored(ui_obs::palette::TextPrimary, "Live Spectrum");
        }
        ImGui::SameLine();
        ImGui::SetCursorScreenPos(ImVec2(std::max(ImGui::GetItemRectMax().x + ui_obs::dp(8.0f), right_edge_x - all_ctrl_w),
                                         row1_y - ui_obs::dp(1.0f)));
        draw_mode_selector();
        ImGui::SameLine(0.0f, grp_gap);
        draw_bg_controls();
        ImGui::SameLine(0.0f, grp_gap);
        draw_scale_and_peak_controls();

        draw_telemetry_text();
    } else {
        // Ultra-narrow window: Row 1 = Title + Mode + Auto Scale + Peak Hold; Row 2 = Telemetry + Calibrate Bg / Bg Ref
        {
            ui_obs::ScopedFont hf(fonts_.semibold, 13.0f);
            ImGui::TextColored(ui_obs::palette::TextPrimary, "Spectrum");
        }
        ImGui::SameLine();
        ImGui::SetCursorScreenPos(ImVec2(std::max(ImGui::GetItemRectMax().x + ui_obs::dp(6.0f), right_edge_x - view_and_scale_w),
                                         row1_y - ui_obs::dp(1.0f)));
        draw_mode_selector();
        ImGui::SameLine(0.0f, grp_gap);
        draw_scale_and_peak_controls();

        const float row2_y = ImGui::GetCursorScreenPos().y;
        {
            ui_obs::ScopedFont mf(fonts_.mono, 11.5f);
            const ImVec4 pri_col = (display_mode_ == astro::LiveDisplayMode::CalibratedKelvin && has_hi_kelvin_peak_)
                ? ui_obs::palette::Amber
                : (has_trace ? ui_obs::palette::Cyan : ui_obs::palette::TextMuted);
            ImGui::TextColored(pri_col, "%s", telem_primary);
        }
        ImGui::SameLine();
        ImGui::SetCursorScreenPos(ImVec2(std::max(ImGui::GetItemRectMax().x + ui_obs::dp(6.0f), right_edge_x - bg_ctrl_w),
                                         row2_y - ui_obs::dp(1.0f)));
        draw_bg_controls();
    }

    const ImVec2 avail = ImGui::GetContentRegionAvail();
    if (avail.x > ui_obs::dp(100.0f) && avail.y > ui_obs::dp(54.0f)) {
        const ImVec2 origin = ImGui::GetCursorScreenPos();

        const double fc_mhz = static_cast<double>(sdr_.get_current_frequency()) / 1e6;
        const double bw_mhz = std::max(1e-6, static_cast<double>(sdr_.get_current_sample_rate()) / 1e6);
        const double full_x_min = fc_mhz - 0.5 * bw_mhz;
        const double full_x_max = fc_mhz + 0.5 * bw_mhz;

        double view_x_min = full_x_min;
        double view_x_max = full_x_max;
        if (live_zoom_.x_active) {
            live_zoom_.x_min = std::clamp(live_zoom_.x_min, 0.0, 1.0);
            live_zoom_.x_max = std::clamp(live_zoom_.x_max, 0.0, 1.0);
            if (live_zoom_.x_max - live_zoom_.x_min < 1e-4) {
                live_zoom_.reset();
            } else {
                view_x_min = full_x_min + live_zoom_.x_min * bw_mhz;
                view_x_max = full_x_min + live_zoom_.x_max * bw_mhz;
            }
        }

        // Select mode-specific Y axis parameters
        float& y_min_ref = (display_mode_ == astro::LiveDisplayMode::FlattenedDb)
            ? flat_min_db_
            : ((display_mode_ == astro::LiveDisplayMode::CalibratedKelvin) ? kelvin_min_k_ : fft_min_db_);
        float& y_max_ref = (display_mode_ == astro::LiveDisplayMode::FlattenedDb)
            ? flat_max_db_
            : ((display_mode_ == astro::LiveDisplayMode::CalibratedKelvin) ? kelvin_max_k_ : fft_max_db_);
        const double y_bound_min = (display_mode_ == astro::LiveDisplayMode::FlattenedDb)
            ? -30.0
            : ((display_mode_ == astro::LiveDisplayMode::CalibratedKelvin) ? -200.0 : -140.0);
        const double y_bound_max = (display_mode_ == astro::LiveDisplayMode::FlattenedDb)
            ? 60.0
            : ((display_mode_ == astro::LiveDisplayMode::CalibratedKelvin) ? 2000.0 : 10.0);
        const float y_min_span = (display_mode_ == astro::LiveDisplayMode::FlattenedDb)
            ? 1.0f
            : ((display_mode_ == astro::LiveDisplayMode::CalibratedKelvin) ? 10.0f : 5.0f);
        const char* y_unit_lbl = (display_mode_ == astro::LiveDisplayMode::FlattenedDb)
            ? "dB"
            : ((display_mode_ == astro::LiveDisplayMode::CalibratedKelvin) ? "T_A (K)" : "dBFS");
        const char* y_tick_fmt = (display_mode_ == astro::LiveDisplayMode::FlattenedDb) ? "%+.1f" : "%.0f";
        const char* y_auto_lbl = (display_mode_ == astro::LiveDisplayMode::CalibratedKelvin) ? "Auto K" : "Auto dB";

        ui_obs::PlotMargin m;
        m.left   = ui_obs::dp(kAlignedLeftMarginBase);
        m.right  = ui_obs::dp(kAlignedRightMarginBase);
        m.top    = ui_obs::dp(14.0f);
        m.bottom = ui_obs::dp(30.0f);

        auto vp = ui_obs::PlotViewport2D::create(origin, avail, view_x_min, view_x_max, y_min_ref, y_max_ref, m);
        vp.plot_min.x = std::floor(vp.plot_min.x);
        vp.plot_max.x = std::floor(vp.plot_max.x);
        vp.plot_w = std::max(1.0f, vp.plot_max.x - vp.plot_min.x);

        vp.draw_background_and_grid(dl, 7, 5, "%.2f", y_tick_fmt,
                                    show_waterfall_ ? nullptr : "Frequency (MHz)",
                                    y_unit_lbl, fonts_.mono);

        // Subtle 0-reference continuum line in Flat dB and T_A (K) modes
        if (display_mode_ != astro::LiveDisplayMode::RawDbfs && y_min_ref < 0.0f && y_max_ref > 0.0f) {
            const float y0_px = std::floor(vp.map_y(0.0)) + 0.5f;
            ui_obs::widgets::draw_dashed_hline(dl, vp.plot_min.x, vp.plot_max.x, y0_px,
                                               ui_obs::palette::U32(ui_obs::palette::TextMuted, 0.42f),
                                               1.0f, 5.0f, 4.0f);
        }

        const ImU32 trace_stroke = ui_obs::palette::U32(
            display_mode_ == astro::LiveDisplayMode::CalibratedKelvin ? ui_obs::palette::Emerald : ui_obs::palette::Cyan);
        const ImU32 peak_top_fill = ui_obs::palette::WithAlphaF(trace_stroke, 0.36f);
        const ImU32 base_top_fill = ui_obs::palette::WithAlphaF(trace_stroke, 0.12f);
        const ImU32 floor_fill    = ui_obs::palette::WithAlphaF(trace_stroke, 0.015f);

        // Accurate N-bin FFT x_max: bin i is at fc - Fs/2 + i * (Fs / N), NOT linspace to fc + Fs/2
        if (active_trace.size() >= 2) {
            const size_t n_pts = active_trace.size();
            const double trace_x_max = fc_mhz + 0.5 * bw_mhz * (1.0 - 2.0 / static_cast<double>(n_pts));
            vp.draw_decimated_trace_with_fill(
                dl, n_pts, full_x_min, trace_x_max,
                [&active_trace](size_t i) -> double { return static_cast<double>(active_trace[i]); },
                trace_stroke, 1.65f,
                fill_spectrum_, peak_top_fill, base_top_fill, floor_fill,
                trace_scratch_
            );
        }

        // Subtle dashed orange Live Background trace overlay in Raw mode
        if (display_mode_ == astro::LiveDisplayMode::RawDbfs &&
            show_live_bg_overlay_ &&
            live_bg_data_.size() >= 2 &&
            live_bg_data_.size() == spectrum_data_.size()) {
            const size_t n_bg = live_bg_data_.size();
            const double bg_x_max = fc_mhz + 0.5 * bw_mhz * (1.0 - 2.0 / static_cast<double>(n_bg));
            vp.decimate_trace(
                n_bg, full_x_min, bg_x_max,
                [this](size_t i) -> double { return static_cast<double>(live_bg_data_[i]); },
                bg_scratch_
            );
            draw_dashed_polyline(
                dl, bg_scratch_, vp.plot_min, vp.plot_max,
                ui_obs::palette::U32(ui_obs::palette::Orange, 0.72f),
                1.35f, ui_obs::dp(6.0f), ui_obs::dp(4.0f)
            );
        }

        if (show_peak_hold_ && peak_hold_data_.size() == active_trace.size() && peak_hold_data_.size() >= 2) {
            const size_t n_ph = peak_hold_data_.size();
            const double ph_x_max = fc_mhz + 0.5 * bw_mhz * (1.0 - 2.0 / static_cast<double>(n_ph));
            vp.draw_decimated_trace_with_fill(
                dl, n_ph, full_x_min, ph_x_max,
                [this](size_t i) -> double { return static_cast<double>(peak_hold_data_[i]); },
                ui_obs::palette::U32(ui_obs::palette::Amber, 0.85f), 1.25f,
                false, 0, 0, 0,
                peak_scratch_
            );
        }

        // Top-right zoom toolbar avoidance zone for top tags
        const float tb_zone_left = (last_spec_toolbar_min_.x > vp.plot_min.x && last_spec_toolbar_max_.x > last_spec_toolbar_min_.x)
            ? (last_spec_toolbar_min_.x - ui_obs::dp(6.0f))
            : (vp.plot_max.x - ui_obs::dp(255.0f));
        const float tb_zone_bottom = vp.plot_min.y + ui_obs::dp(32.0f);

        // Dashed H I Rest Frequency Marker (unified Amber token matching Analyze)
        const double hi_mhz = SdrConstants::HI_REST_FREQ_HZ * 1e-6;
        ImVec2 hi_box_min(0, 0), hi_box_max(0, 0);
        bool has_hi_tag = false;
        if (hi_mhz >= view_x_min && hi_mhz <= view_x_max) {
            const float hx = std::floor(vp.map_x(hi_mhz)) + 0.5f;
            const ImU32 hi_col = ui_obs::palette::U32(ui_obs::palette::Amber, 0.92f);
            ui_obs::widgets::draw_dashed_vline(dl, hx, vp.plot_min.y, vp.plot_max.y,
                                               ui_obs::palette::U32(ui_obs::palette::Amber, 0.65f), 1.15f, 5.0f, 4.0f);
            ImFont* mf = fonts_.mono ? fonts_.mono : ImGui::GetFont();
            const float mfs = ui_obs::font_dp(11.0f);
            const char* hi_lbl = "H I 1420.406 MHz";
            const ImVec2 hsz = mf->CalcTextSizeA(mfs, FLT_MAX, 0.0f, hi_lbl);
            const float hi_lo_x = vp.plot_min.x + ui_obs::dp(4.0f);
            const float tx = std::floor(std::clamp(hx + ui_obs::dp(4.0f), hi_lo_x, std::max(hi_lo_x, vp.plot_max.x - hsz.x - ui_obs::dp(6.0f))));
            float ty = std::floor(vp.plot_min.y + ui_obs::dp(4.0f));
            if (tx + hsz.x + ui_obs::dp(4.0f) > tb_zone_left && ty < tb_zone_bottom) {
                ty = std::floor(std::min(tb_zone_bottom, std::max(vp.plot_min.y + ui_obs::dp(4.0f), vp.plot_max.y - hsz.y - ui_obs::dp(4.0f))));
            }
            hi_box_min = ImVec2(tx - ui_obs::dp(3.0f), ty - ui_obs::dp(1.0f));
            hi_box_max = ImVec2(tx + hsz.x + ui_obs::dp(3.0f), ty + hsz.y + ui_obs::dp(1.0f));
            dl->AddRectFilled(hi_box_min, hi_box_max, ui_obs::palette::WithAlphaF(ui_obs::palette::CardBg32, 0.86f), ui_obs::dp(2.0f));
            dl->AddText(mf, mfs, ImVec2(tx, ty), hi_col, hi_lbl);
            has_hi_tag = true;
        }

        // Peak Diamond Marker + Collision-Free Flat Readout Tag
        const double pk_mhz = active_peak_freq_hz_ * 1e-6;
        if (has_trace && pk_mhz >= view_x_min && pk_mhz <= view_x_max && std::isfinite(active_peak_val_)) {
            const float px = std::clamp(vp.map_x(pk_mhz), vp.plot_min.x, vp.plot_max.x);
            const float py = std::clamp(vp.map_y(active_peak_val_), vp.plot_min.y, vp.plot_max.y);
            const ImU32 pk_col = ui_obs::palette::U32(ui_obs::palette::Pink);

            const float r = ui_obs::dp(4.5f);
            dl->AddQuadFilled(ImVec2(px, py - r), ImVec2(px + r, py),
                              ImVec2(px, py + r), ImVec2(px - r, py), pk_col);

            char pk_buf[64];
            if (display_mode_ == astro::LiveDisplayMode::RawDbfs) {
                std::snprintf(pk_buf, sizeof(pk_buf), "Peak %.1f dB | %.3f MHz", active_peak_val_, pk_mhz);
            } else if (display_mode_ == astro::LiveDisplayMode::FlattenedDb) {
                std::snprintf(pk_buf, sizeof(pk_buf), "Peak %+.2f dB | %.3f MHz", active_peak_val_, pk_mhz);
            } else {
                std::snprintf(pk_buf, sizeof(pk_buf), "Peak %+.1f K | %.3f MHz", active_peak_val_, pk_mhz);
            }
            ImFont* mf = fonts_.mono ? fonts_.mono : ImGui::GetFont();
            const float mfs = ui_obs::font_dp(11.0f);
            const ImVec2 psz = mf->CalcTextSizeA(mfs, FLT_MAX, 0.0f, pk_buf);
            float tx = px + ui_obs::dp(7.0f);
            if (tx + psz.x + ui_obs::dp(6.0f) > vp.plot_max.x) {
                tx = px - psz.x - ui_obs::dp(7.0f);
            }
            const float pk_lo_x = vp.plot_min.x + ui_obs::dp(4.0f);
            const float pk_lo_y = vp.plot_min.y + ui_obs::dp(4.0f);
            tx = std::floor(std::clamp(tx, pk_lo_x, std::max(pk_lo_x, vp.plot_max.x - psz.x - ui_obs::dp(4.0f))));
            float ty = std::floor(std::clamp(py - psz.y * 0.5f, pk_lo_y, std::max(pk_lo_y, vp.plot_max.y - psz.y - ui_obs::dp(4.0f))));

            if (tx + psz.x + ui_obs::dp(4.0f) > tb_zone_left && ty < tb_zone_bottom) {
                ty = std::floor(std::min(tb_zone_bottom, std::max(pk_lo_y, vp.plot_max.y - psz.y - ui_obs::dp(4.0f))));
            }

            if (has_hi_tag) {
                const bool x_ov = tx < (hi_box_max.x + ui_obs::dp(6.0f)) && (tx + psz.x) > (hi_box_min.x - ui_obs::dp(6.0f));
                const bool y_ov = ty < (hi_box_max.y + ui_obs::dp(4.0f)) && (ty + psz.y) > (hi_box_min.y - ui_obs::dp(4.0f));
                if (x_ov && y_ov) {
                    ty = std::floor(std::min(std::max(pk_lo_y, vp.plot_max.y - psz.y - ui_obs::dp(4.0f)), hi_box_max.y + ui_obs::dp(5.0f)));
                }
            }
            dl->AddRectFilled(ImVec2(tx - ui_obs::dp(3.0f), ty - ui_obs::dp(1.0f)),
                              ImVec2(tx + psz.x + ui_obs::dp(3.0f), ty + psz.y + ui_obs::dp(1.0f)),
                              ui_obs::palette::WithAlphaF(ui_obs::palette::CardBg32, 0.88f), ui_obs::dp(2.0f));
            dl->AddText(mf, mfs, ImVec2(tx, ty), pk_col, pk_buf);
        }

        // Welcoming empty state when receiver is stopped and no signal has been captured yet
        if (!streaming && !has_trace) {
            draw_empty_state_overlay(
                dl, vp.plot_min, vp.plot_max,
                "Receiver is stopped",
                "Pick a device on the left and click Start Receiver to view live signal, or use Virtual SDR to test without hardware.",
                fonts_.semibold, fonts_.regular
            );
        }

        // Right-gutter live Signal Level Meter (skip fake -110 dB numbers when stopped with no trace)
        const ImVec2 meter_min(vp.plot_max.x + ui_obs::dp(kSharedBarOffsetXBase), vp.plot_min.y + ui_obs::dp(12.0f));
        const ImVec2 meter_max(meter_min.x + ui_obs::dp(kSharedBarWidthBase), vp.plot_max.y);
        if (has_trace) {
            const float floor_val = (display_mode_ == astro::LiveDisplayMode::RawDbfs)
                ? dsp_.get_noise_floor_db()
                : 0.0f;
            ui_obs::draw_signal_level_bar(
                dl, meter_min, meter_max, y_min_ref, y_max_ref,
                active_peak_val_, floor_val, peak_hold_max_val_,
                show_peak_hold_, waterfall_.get_palette_lut(), fonts_.mono
            );
        } else if (meter_max.y - meter_min.y >= ui_obs::dp(14.0f)) {
            dl->AddRectFilled(meter_min, meter_max, ui_obs::palette::BezelBg32, ui_obs::dp(2.0f), ImDrawFlags_RoundAll);
            dl->AddRect(meter_min, meter_max, ui_obs::palette::PlotBorder32, ui_obs::dp(2.0f), 1.0f, ImDrawFlags_RoundAll);
        }

        // Interactive 2D Zoom/Pan, Floating Toolbar, Context Menu & Ctrl+Click LO re-tune
        ui_obs::PlotInteractConfig icfg;
        icfg.def_xmin = full_x_min;
        icfg.def_xmax = full_x_max;
        icfg.bound_xmin = full_x_min;
        icfg.bound_xmax = full_x_max;
        icfg.def_ymin = y_min_ref;
        icfg.def_ymax = y_max_ref;
        icfg.bound_ymin = y_bound_min;
        icfg.bound_ymax = y_bound_max;
        icfg.clamp_x = true;
        icfg.clamp_y = true;
        icfg.x_unit = "MHz";
        icfg.y_unit = y_unit_lbl;
        icfg.auto_y_label = y_auto_lbl;
        icfg.ignore_ctrl_left_drag = true;
        icfg.has_hi_focus = (hi_mhz >= full_x_min && hi_mhz <= full_x_max);
        icfg.hi_xmin = std::max(full_x_min, hi_mhz - 0.22);
        icfg.hi_xmax = std::min(full_x_max, hi_mhz + 0.22);

        spec_interact_zoom_.x_active = live_zoom_.x_active;
        spec_interact_zoom_.x_min = view_x_min;
        spec_interact_zoom_.x_max = view_x_max;
        spec_interact_zoom_.y_min = y_min_ref;
        spec_interact_zoom_.y_max = y_max_ref;
        spec_interact_zoom_.sync_active();

        // Only capture context tune frequency when right-clicking INSIDE the plot area (never Y-axis gutter)
        if (ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
            if (ImGui::IsMouseHoveringRect(vp.plot_min, vp.plot_max, true)) {
                context_tune_freq_mhz_ = std::clamp(vp.unmap_x(ImGui::GetMousePos().x), full_x_min, full_x_max);
            } else {
                context_tune_freq_mhz_ = 0.0;
            }
        }

        const auto ires = ui_obs::handle_plot_interaction(
            "##SpecCanvas", origin, avail, vp.plot_min, vp.plot_max,
            icfg, spec_interact_zoom_, dl, fonts_.semibold, fonts_.mono,
            [&]() {
                const bool tune_enabled = !writer_.is_recording();
                if (context_tune_freq_mhz_ > 0.0) {
                    char tune_lbl[64];
                    std::snprintf(tune_lbl, sizeof(tune_lbl), "Tune to %.4f MHz", context_tune_freq_mhz_);
                    if (ImGui::MenuItem(tune_lbl, "Ctrl+Click", false, tune_enabled)) {
                        apply_tuned_frequency_hz(context_tune_freq_mhz_ * 1.0e6);
                    }
                    if (!tune_enabled && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
                        set_wrapped_tooltip(kRecLockTooltip);
                    }
                }
                if (active_peak_freq_hz_ > 0.0 && has_trace) {
                    char pk_lbl[64];
                    std::snprintf(pk_lbl, sizeof(pk_lbl), "Tune to Peak (%.4f MHz)", active_peak_freq_hz_ * 1e-6);
                    if (ImGui::MenuItem(pk_lbl, nullptr, false, tune_enabled)) {
                        apply_tuned_frequency_hz(active_peak_freq_hz_);
                    }
                    if (!tune_enabled && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
                        set_wrapped_tooltip(kRecLockTooltip);
                    }
                }
                if (ImGui::MenuItem("Tune to 21 cm H I Band (1420.500 MHz)", nullptr, false, tune_enabled)) {
                    apply_tuned_frequency_hz(1420.5e6);
                }
                if (!tune_enabled && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
                    set_wrapped_tooltip(kRecLockTooltip);
                }
                if (ImGui::MenuItem(show_peak_hold_ ? "Hide Peak Hold" : "Show Peak Hold", "P")) {
                    show_peak_hold_ = !show_peak_hold_;
                }
            },
            true
        );

        last_spec_toolbar_min_ = ires.toolbar_min;
        last_spec_toolbar_max_ = ires.toolbar_max;

        if (ires.x_changed) {
            if (spec_interact_zoom_.x_active) {
                const double u0 = std::clamp((spec_interact_zoom_.x_min - full_x_min) / bw_mhz, 0.0, 1.0);
                const double u1 = std::clamp((spec_interact_zoom_.x_max - full_x_min) / bw_mhz, 0.0, 1.0);
                if (u1 - u0 > 1e-4 && (u1 - u0) < 0.9995) {
                    live_zoom_.x_min = u0;
                    live_zoom_.x_max = u1;
                    live_zoom_.x_active = true;
                } else {
                    live_zoom_.x_active = false;
                    live_zoom_.x_min = 0.0;
                    live_zoom_.x_max = 1.0;
                }
            } else {
                live_zoom_.x_active = false;
                live_zoom_.x_min = 0.0;
                live_zoom_.x_max = 1.0;
            }
            live_zoom_.sync_active();
        }
        if (ires.requested_auto_y) {
            auto_fit_db_range();
        } else if (ires.requested_reset) {
            if (has_trace) {
                auto_fit_db_range();
            } else {
                fft_min_db_ = SdrConstants::DEFAULT_FFT_MIN_DB;
                fft_max_db_ = SdrConstants::DEFAULT_FFT_MAX_DB;
                flat_min_db_ = -1.5f;
                flat_max_db_ = 4.0f;
                kelvin_min_k_ = -15.0f;
                kelvin_max_k_ = 60.0f;
                waterfall_.recolor(y_min_ref, y_max_ref);
                gpu_wf_need_recolor_ = true;
            }
        } else if (ires.y_changed) {
            // Manual Y zoom/pan disengages Auto Scale
            auto_scale_y_ = false;
            const double next_ymin = spec_interact_zoom_.y_manual ? spec_interact_zoom_.y_min : y_bound_min;
            const double next_ymax = spec_interact_zoom_.y_manual ? spec_interact_zoom_.y_max : y_bound_max;
            y_min_ref = static_cast<float>(std::clamp(next_ymin, y_bound_min, y_bound_max - static_cast<double>(y_min_span)));
            y_max_ref = static_cast<float>(std::clamp(next_ymax, static_cast<double>(y_min_ref + y_min_span), y_bound_max));
            waterfall_.recolor(y_min_ref, y_max_ref);
            gpu_wf_need_recolor_ = true;
        }

        hover_spec_active_ = false;
        if (ires.hovered_plot) {
            const ImVec2 mp = ImGui::GetMousePos();
            const double hover_mhz = std::clamp(vp.unmap_x(mp.x), view_x_min, view_x_max);
            if (!rec_active && ImGui::GetIO().KeyCtrl && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                apply_tuned_frequency_hz(hover_mhz * 1.0e6);
            }

            if (!ires.box_active) {
                hover_spec_active_ = true;
                hover_spec_freq_mhz_ = hover_mhz;

                ui_obs::widgets::draw_dashed_hline(dl, vp.plot_min.x, vp.plot_max.x, mp.y,
                                                   ui_obs::palette::PlotCrosshair, 1.0f, 4.0f, 4.0f);
                ui_obs::widgets::draw_dashed_vline(dl, mp.x, vp.plot_min.y, vp.plot_max.y,
                                                   ui_obs::palette::PlotCrosshair, 1.0f, 4.0f, 4.0f);

                float bin_val = static_cast<float>(vp.unmap_y(mp.y));
                float hold_val = bin_val;
                if (!active_trace.empty()) {
                    const size_t n_pts = active_trace.size();
                    const double bin_step_mhz = bw_mhz / static_cast<double>(n_pts);
                    const long long raw_idx = std::llround((hover_mhz - full_x_min) / std::max(1e-12, bin_step_mhz));
                    const size_t idx = static_cast<size_t>(std::clamp<long long>(raw_idx, 0LL, static_cast<long long>(n_pts) - 1LL));
                    bin_val = active_trace[idx];
                    const float sy = std::clamp(vp.map_y(bin_val), vp.plot_min.y, vp.plot_max.y);
                    dl->AddCircleFilled(ImVec2(mp.x, sy), ui_obs::dp(3.5f), trace_stroke, 12);
                    if (show_peak_hold_ && peak_hold_data_.size() == n_pts) {
                        hold_val = peak_hold_data_[idx];
                    }
                }

                char b_freq[32], b_off[32], b_pwr[32], b_vrad[32], b_hold[32];
                std::snprintf(b_freq, sizeof(b_freq), "%.6f MHz", hover_mhz);
                std::snprintf(b_off,  sizeof(b_off),  "%+.1f kHz", (hover_mhz - fc_mhz) * 1000.0);
                if (display_mode_ == astro::LiveDisplayMode::RawDbfs) {
                    std::snprintf(b_pwr,  sizeof(b_pwr),  "%.2f dBFS", bin_val);
                    std::snprintf(b_hold, sizeof(b_hold), "%.2f dBFS", hold_val);
                } else if (display_mode_ == astro::LiveDisplayMode::FlattenedDb) {
                    std::snprintf(b_pwr,  sizeof(b_pwr),  "%+.2f dB", bin_val);
                    std::snprintf(b_hold, sizeof(b_hold), "%+.2f dB", hold_val);
                } else {
                    std::snprintf(b_pwr,  sizeof(b_pwr),  "%+.1f K", bin_val);
                    std::snprintf(b_hold, sizeof(b_hold), "%+.1f K", hold_val);
                }
                std::snprintf(b_vrad, sizeof(b_vrad), "%+.1f km/s", SdrConstants::CalculateDopplerVelocityKmS(hover_mhz * 1.0e6));

                const char* level_lbl = (display_mode_ == astro::LiveDisplayMode::CalibratedKelvin) ? "T_A" : "Level";
                ui_obs::widgets::TelemetryRow rows[5] = {
                    {"Frequency",    b_freq, ui_obs::palette::TextPrimary32},
                    {"Offset",       b_off,  ui_obs::palette::TextMuted32},
                    {level_lbl,      b_pwr,  trace_stroke},
                    {"Peak Hold",    b_hold, ui_obs::palette::U32(ui_obs::palette::Amber)},
                    {"H I Velocity", b_vrad, ui_obs::palette::U32(ui_obs::palette::Emerald)},
                };
                int row_cnt = 4;
                if (show_peak_hold_ && !peak_hold_data_.empty()) {
                    row_cnt = 5;
                } else {
                    rows[3] = rows[4];
                }
                ui_obs::widgets::draw_crosshair_card(
                    dl, mp, vp.plot_min, vp.plot_max,
                    "Spectrum", trace_stroke,
                    rows, row_cnt, fonts_.semibold, fonts_.mono
                );
            }
        } else if (hover_wf_active_ && hover_wf_freq_mhz_ >= view_x_min && hover_wf_freq_mhz_ <= view_x_max) {
            const float gx = std::floor(vp.map_x(hover_wf_freq_mhz_)) + 0.5f;
            ui_obs::widgets::draw_dashed_vline(dl, gx, vp.plot_min.y, vp.plot_max.y,
                                               ui_obs::palette::U32(ui_obs::palette::Cyan, 0.45f),
                                               1.0f, 4.0f, 4.0f);
        }
    }

    ImGui::EndChild();
    ImGui::PopStyleColor(2);
}

void UiRecordPanel::render_waterfall_card(ID3D11DeviceContext* context, float width, float height) {
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ui_obs::palette::Surface);
    ImGui::PushStyleColor(ImGuiCol_Border, ui_obs::palette::BorderSubtle);
    ImGui::BeginChild("##RecWaterfallCard", ImVec2(width, height), ImGuiChildFlags_Borders,
                      ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);

    ImDrawList* dl = ImGui::GetWindowDrawList();

    const bool streaming = sdr_.is_streaming();
    const bool rec_active = writer_.is_recording();
    const uint64_t cur_fc_hz = sdr_.get_current_frequency();
    const uint32_t cur_fs_hz = sdr_.get_current_sample_rate();

    const std::vector<float>& wf_src =
        (display_mode_ == astro::LiveDisplayMode::FlattenedDb)
            ? flattened_data_
            : ((display_mode_ == astro::LiveDisplayMode::CalibratedKelvin)
                ? kelvin_data_
                : spectrum_data_);
    const float wf_min_val = (display_mode_ == astro::LiveDisplayMode::FlattenedDb)
        ? flat_min_db_
        : ((display_mode_ == astro::LiveDisplayMode::CalibratedKelvin) ? kelvin_min_k_ : fft_min_db_);
    const float wf_max_val = (display_mode_ == astro::LiveDisplayMode::FlattenedDb)
        ? flat_max_db_
        : ((display_mode_ == astro::LiveDisplayMode::CalibratedKelvin) ? kelvin_max_k_ : fft_max_db_);
    const char* wf_unit = (display_mode_ == astro::LiveDisplayMode::FlattenedDb)
        ? "dB"
        : ((display_mode_ == astro::LiveDisplayMode::CalibratedKelvin) ? "K" : "dBFS");
    const char* wf_fmt = (display_mode_ == astro::LiveDisplayMode::FlattenedDb) ? "%+.1f" : "%.0f";
    const char* wf_mode_tag = (display_mode_ == astro::LiveDisplayMode::FlattenedDb)
        ? "  |  Flattened (dB)"
        : ((display_mode_ == astro::LiveDisplayMode::CalibratedKelvin) ? "  |  T_A (K)" : "");

    // Clear stale waterfall history on large retune (> 0.5 * Fs), sample rate change, or mode change
    const bool large_pending_sync =
        pending_freq_sync_ && cur_fs_hz > 0 &&
        std::abs(static_cast<double>(cur_fc_hz) - static_cast<double>(target_freq_hz_)) > 0.5 * static_cast<double>(cur_fs_hz);
    if (bg_cal_state_ == BgCalState::Idle && !large_pending_sync) {
        if (wf_last_center_freq_hz_ != 0 && cur_fs_hz > 0) {
            const double df = std::abs(static_cast<double>(cur_fc_hz) - static_cast<double>(wf_last_center_freq_hz_));
            if (df > 0.5 * static_cast<double>(cur_fs_hz) ||
                cur_fs_hz != wf_last_sample_rate_hz_ ||
                display_mode_ != wf_last_display_mode_) {
                clear_waterfall_history();
            }
        }
        wf_last_center_freq_hz_ = cur_fc_hz;
        wf_last_sample_rate_hz_ = cur_fs_hz;
        wf_last_display_mode_ = display_mode_;
    }

    {
        ui_obs::ScopedFont hf(fonts_.semibold, 13.0f);
        ImGui::TextColored(ui_obs::palette::TextPrimary, "Waterfall");
    }
    ImGui::SameLine(0.0f, ui_obs::dp(12.0f));
    {
        ui_obs::ScopedFont mf(fonts_.mono, 12.0f);
        if (streaming || wf_has_rows_) {
            const auto& p_names = Waterfall::get_palette_names();
            const char* p_lbl = (selected_palette_idx_ >= 0 && selected_palette_idx_ < static_cast<int>(p_names.size()))
                ? p_names[static_cast<size_t>(selected_palette_idx_)].c_str()
                : "Viridis";
            const float hist_s = static_cast<float>(wf_active_height_) * wf_row_dt_s_;
            ImGui::TextColored(ui_obs::palette::TextMuted, "%s  |  %.0f s history%s%s",
                               p_lbl, hist_s, wf_mode_tag, gpu_wf_.is_ready() ? "  |  GPU" : "");
        } else {
            ImGui::TextColored(ui_obs::palette::TextMuted, "Waiting for signal");
        }
    }

    const ImVec2 avail = ImGui::GetContentRegionAvail();
    const float left_m = ui_obs::dp(kAlignedLeftMarginBase);
    const float right_m = ui_obs::dp(kAlignedRightMarginBase);
    if (avail.x > left_m + right_m + ui_obs::dp(60.0f) && avail.y > ui_obs::dp(48.0f)) {
        const ImVec2 origin = ImGui::GetCursorScreenPos();
        const float wf_left  = std::floor(origin.x + left_m);
        const float wf_right = std::floor(origin.x + avail.x - right_m);
        const float wf_w     = std::max(ui_obs::dp(64.0f), wf_right - wf_left);
        const float wf_top   = std::floor(origin.y + ui_obs::dp(16.0f));
        const float wf_h     = std::max(ui_obs::dp(40.0f), std::floor(avail.y - ui_obs::dp(22.0f)));
        const ImVec2 wf_min(wf_left, wf_top);
        const ImVec2 wf_max(wf_left + wf_w, wf_top + wf_h);

        const int target_w = std::clamp(static_cast<int>(std::lround(wf_w)), 256, 2048);
        const int target_h = std::clamp(static_cast<int>(std::lround(wf_h)), 128, 512);

        // Push a new row ONLY when a genuinely new FFT frame arrived (never duplicate stale rows)
        const std::vector<float>* new_row_ptr = nullptr;
        const auto now = std::chrono::steady_clock::now();
        if (pending_wf_sample_ && !wf_src.empty() && bg_cal_state_ == BgCalState::Idle && !large_pending_sync) {
            if (last_wf_update_time_.time_since_epoch().count() != 0) {
                const float elapsed_s = std::chrono::duration<float>(now - last_wf_update_time_).count();
                wf_row_dt_s_ = 0.85f * wf_row_dt_s_ + 0.15f * std::clamp(elapsed_s, 0.010f, 0.50f);
            }
            last_wf_update_time_ = now;
            new_row_ptr = &wf_src;
            pending_wf_sample_ = false;
            wf_has_rows_ = true;
        } else if (bg_cal_state_ != BgCalState::Idle || large_pending_sync) {
            pending_wf_sample_ = false;
        } else if (!streaming) {
            last_wf_update_time_ = {};
        }

        ID3D11ShaderResourceView* active_srv = update_waterfall_texture(
            context, target_w, target_h, new_row_ptr, wf_min_val, wf_max_val);

        const double fc_mhz = static_cast<double>(cur_fc_hz) / 1e6;
        const double bw_mhz = std::max(1e-6, static_cast<double>(cur_fs_hz) / 1e6);
        const double full_x_min = fc_mhz - 0.5 * bw_mhz;
        const double full_x_max = fc_mhz + 0.5 * bw_mhz;
        const double u0 = live_zoom_.x_active ? std::clamp(live_zoom_.x_min, 0.0, 1.0) : 0.0;
        const double u1 = live_zoom_.x_active ? std::clamp(live_zoom_.x_max, 0.0, 1.0) : 1.0;
        const double view_x_min = full_x_min + u0 * bw_mhz;
        const double view_x_max = full_x_min + u1 * bw_mhz;
        const double view_bw_mhz = std::max(1e-9, view_x_max - view_x_min);

        if (active_srv && wf_has_rows_) {
            dl->AddImage(reinterpret_cast<ImTextureID>(active_srv), wf_min, wf_max,
                         ImVec2(static_cast<float>(u0), 0.0f), ImVec2(static_cast<float>(u1), 1.0f));
        } else {
            dl->AddRectFilled(wf_min, wf_max, ui_obs::palette::PlotBg32);
        }

        // Left Time-Axis Ticks inside aligned 60dp gutter (hidden when stopped & empty)
        const float hist_s = static_cast<float>(wf_active_height_) * wf_row_dt_s_;
        if (streaming || wf_has_rows_) {
            ImFont* mf = fonts_.mono ? fonts_.mono : ImGui::GetFont();
            const float mfs = ui_obs::font_dp(11.0f);
            constexpr int kTimeTicks = 4;
            for (int t = 0; t < kTimeTicks; ++t) {
                const float frac = static_cast<float>(t) / static_cast<float>(kTimeTicks - 1);
                const float ty = std::floor(wf_min.y + frac * wf_h);
                dl->AddLineH(wf_min.x - ui_obs::dp(4.0f), wf_min.x, ty, ui_obs::palette::PlotBorder32, 1.0f);
                char tbuf[16];
                if (t == 0) std::snprintf(tbuf, sizeof(tbuf), "now");
                else        std::snprintf(tbuf, sizeof(tbuf), "-%.0fs", frac * hist_s);
                const ImVec2 tsz = mf->CalcTextSizeA(mfs, FLT_MAX, 0.0f, tbuf);
                const float t_lo_y = wf_min.y - ui_obs::dp(2.0f);
                dl->AddText(mf, mfs, ImVec2(std::floor(wf_min.x - tsz.x - ui_obs::dp(6.0f)),
                                            std::floor(std::clamp(ty - tsz.y * 0.5f, t_lo_y, std::max(t_lo_y, wf_max.y - tsz.y)))),
                            ui_obs::palette::TextMuted32, tbuf);
            }
        }

        // Unified Amber H I ticks
        const double hi_mhz = SdrConstants::HI_REST_FREQ_HZ * 1e-6;
        if (hi_mhz >= view_x_min && hi_mhz <= view_x_max) {
            const float hx = std::floor(wf_min.x + static_cast<float>((hi_mhz - view_x_min) / view_bw_mhz) * wf_w) + 0.5f;
            const ImU32 hi_col = ui_obs::palette::U32(ui_obs::palette::Amber, 0.90f);
            dl->AddLineV(hx, wf_min.y, wf_min.y + ui_obs::dp(5.0f), hi_col, 1.5f);
            dl->AddLineV(hx, wf_max.y - ui_obs::dp(5.0f), wf_max.y, hi_col, 1.5f);
        }

        dl->AddRect(wf_min, wf_max, ui_obs::palette::PlotBorder32, 0.0f, 1.0f, ImDrawFlags_None);

        if (!streaming && !wf_has_rows_) {
            draw_empty_state_overlay(
                dl, wf_min, wf_max,
                nullptr,
                "Waterfall history will appear here once the receiver is running.",
                fonts_.semibold, fonts_.regular
            );
        }

        // Shared 1:1 right-gutter colorbar aligned with spectrum level meter above
        ui_obs::draw_vertical_colorbar(
            dl,
            ImVec2(wf_max.x + ui_obs::dp(kSharedBarOffsetXBase), wf_min.y),
            ImVec2(wf_max.x + ui_obs::dp(kSharedBarOffsetXBase + kSharedBarWidthBase), wf_max.y),
            wf_min_val, wf_max_val, wf_fmt,
            waterfall_.get_palette_lut(), fonts_.mono, wf_unit
        );

        ui_obs::PlotInteractConfig wcfg;
        wcfg.def_xmin = full_x_min;
        wcfg.def_xmax = full_x_max;
        wcfg.bound_xmin = full_x_min;
        wcfg.bound_xmax = full_x_max;
        wcfg.def_ymin = 0.0;
        wcfg.def_ymax = std::max(1.0, static_cast<double>(hist_s));
        wcfg.bound_ymin = 0.0;
        wcfg.bound_ymax = std::max(1.0, static_cast<double>(hist_s));
        wcfg.clamp_x = true;
        wcfg.allow_y_zoom = false;
        wcfg.y_inverted = true;
        wcfg.x_unit = "MHz";
        wcfg.y_unit = "s";
        wcfg.ignore_ctrl_left_drag = true;
        wcfg.has_hi_focus = (hi_mhz >= full_x_min && hi_mhz <= full_x_max);
        wcfg.hi_xmin = std::max(full_x_min, hi_mhz - 0.22);
        wcfg.hi_xmax = std::min(full_x_max, hi_mhz + 0.22);
        wcfg.is_compact = true;

        wf_interact_zoom_.x_active = live_zoom_.x_active;
        wf_interact_zoom_.x_min = view_x_min;
        wf_interact_zoom_.x_max = view_x_max;
        wf_interact_zoom_.y_manual = false;
        wf_interact_zoom_.sync_active();

        // Only capture context tune frequency when right-clicking INSIDE [wf_min, wf_max]
        if (ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
            if (ImGui::IsMouseHoveringRect(wf_min, wf_max, true)) {
                const double u_rc = std::clamp(static_cast<double>(ImGui::GetMousePos().x - wf_min.x) / static_cast<double>(wf_w), 0.0, 1.0);
                context_tune_freq_mhz_ = view_x_min + u_rc * view_bw_mhz;
            } else {
                context_tune_freq_mhz_ = 0.0;
            }
        }

        const auto wres = ui_obs::handle_plot_interaction(
            "##WfCanvas", origin, avail, wf_min, wf_max,
            wcfg, wf_interact_zoom_, dl, fonts_.semibold, fonts_.mono,
            [&]() {
                const bool tune_enabled = !writer_.is_recording();
                if (context_tune_freq_mhz_ > 0.0) {
                    char tune_lbl[64];
                    std::snprintf(tune_lbl, sizeof(tune_lbl), "Tune to %.4f MHz", context_tune_freq_mhz_);
                    if (ImGui::MenuItem(tune_lbl, "Ctrl+Click", false, tune_enabled)) {
                        apply_tuned_frequency_hz(context_tune_freq_mhz_ * 1.0e6);
                    }
                    if (!tune_enabled && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
                        set_wrapped_tooltip(kRecLockTooltip);
                    }
                }
                if (active_peak_freq_hz_ > 0.0 && !wf_src.empty()) {
                    char pk_lbl[64];
                    std::snprintf(pk_lbl, sizeof(pk_lbl), "Tune to Peak (%.4f MHz)", active_peak_freq_hz_ * 1e-6);
                    if (ImGui::MenuItem(pk_lbl, nullptr, false, tune_enabled)) {
                        apply_tuned_frequency_hz(active_peak_freq_hz_);
                    }
                    if (!tune_enabled && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
                        set_wrapped_tooltip(kRecLockTooltip);
                    }
                }
                if (ImGui::MenuItem("Tune to 21 cm H I Band (1420.500 MHz)", nullptr, false, tune_enabled)) {
                    apply_tuned_frequency_hz(1420.5e6);
                }
                if (!tune_enabled && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
                    set_wrapped_tooltip(kRecLockTooltip);
                }
            },
            true
        );

        if (wres.x_changed) {
            if (wf_interact_zoom_.x_active) {
                const double nu0 = std::clamp((wf_interact_zoom_.x_min - full_x_min) / bw_mhz, 0.0, 1.0);
                const double nu1 = std::clamp((wf_interact_zoom_.x_max - full_x_min) / bw_mhz, 0.0, 1.0);
                if (nu1 - nu0 > 1e-4 && (nu1 - nu0) < 0.9995) {
                    live_zoom_.x_min = nu0;
                    live_zoom_.x_max = nu1;
                    live_zoom_.x_active = true;
                } else {
                    live_zoom_.x_active = false;
                    live_zoom_.x_min = 0.0;
                    live_zoom_.x_max = 1.0;
                }
            } else {
                live_zoom_.x_active = false;
                live_zoom_.x_min = 0.0;
                live_zoom_.x_max = 1.0;
            }
            live_zoom_.sync_active();
        }

        hover_wf_active_ = false;
        if (wres.hovered_plot) {
            const ImVec2 mp = ImGui::GetMousePos();
            const double u = std::clamp(static_cast<double>(mp.x - wf_min.x) / static_cast<double>(wf_w), 0.0, 1.0);
            const double freq = view_x_min + u * view_bw_mhz;
            if (!rec_active && ImGui::GetIO().KeyCtrl && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                apply_tuned_frequency_hz(freq * 1.0e6);
            }

            if (!wres.box_active) {
                const float age_s = std::clamp((mp.y - wf_min.y) / wf_h, 0.0f, 1.0f) * hist_s;
                hover_wf_active_ = true;
                hover_wf_freq_mhz_ = freq;

                ui_obs::widgets::draw_dashed_vline(dl, mp.x, wf_min.y, wf_max.y,
                                                   ui_obs::palette::PlotCrosshair, 1.0f, 4.0f, 4.0f);
                ui_obs::widgets::draw_dashed_hline(dl, wf_min.x, wf_max.x, mp.y,
                                                   ui_obs::palette::PlotCrosshair, 1.0f, 4.0f, 4.0f);

                char w_freq[32], w_off[32], w_age[24], w_vrad[32];
                std::snprintf(w_freq, sizeof(w_freq), "%.6f MHz", freq);
                std::snprintf(w_off,  sizeof(w_off),  "%+.1f kHz", (freq - fc_mhz) * 1000.0);
                std::snprintf(w_age,  sizeof(w_age),  "-%.1f s", age_s);
                std::snprintf(w_vrad, sizeof(w_vrad), "%+.1f km/s", SdrConstants::CalculateDopplerVelocityKmS(freq * 1.0e6));
                ui_obs::widgets::TelemetryRow rows[4] = {
                    {"Frequency",    w_freq, ui_obs::palette::TextPrimary32},
                    {"Offset",       w_off,  ui_obs::palette::TextMuted32},
                    {"Time",         w_age,  ui_obs::palette::U32(ui_obs::palette::Cyan)},
                    {"H I Velocity", w_vrad, ui_obs::palette::U32(ui_obs::palette::Emerald)},
                };
                ui_obs::widgets::draw_crosshair_card(
                    dl, mp, wf_min, wf_max,
                    "Waterfall", ui_obs::palette::U32(ui_obs::palette::Cyan),
                    rows, 4, fonts_.semibold, fonts_.mono
                );
            }
        } else if (hover_spec_active_ && hover_spec_freq_mhz_ >= view_x_min && hover_spec_freq_mhz_ <= view_x_max) {
            const float gx = std::floor(wf_min.x + static_cast<float>((hover_spec_freq_mhz_ - view_x_min) / view_bw_mhz) * wf_w) + 0.5f;
            ui_obs::widgets::draw_dashed_vline(dl, gx, wf_min.y, wf_max.y,
                                               ui_obs::palette::U32(ui_obs::palette::Cyan, 0.45f),
                                               1.0f, 4.0f, 4.0f);
        }
    }

    ImGui::EndChild();
    ImGui::PopStyleColor(2);
}

ID3D11ShaderResourceView* UiRecordPanel::update_waterfall_texture(
    ID3D11DeviceContext* context,
    int target_w,
    int target_h,
    const std::vector<float>* new_row_src,
    float wf_min,
    float wf_max
) {
    if (!d3d_device_ || !context || target_w <= 0 || target_h <= 0) return nullptr;

    const uint32_t* lut = waterfall_.get_palette_lut();
    const bool scale_or_pal_changed =
        (selected_palette_idx_ != wf_last_palette_idx_) ||
        (std::abs(wf_min - wf_last_min_val_) > 1e-3f) ||
        (std::abs(wf_max - wf_last_max_val_) > 1e-3f);

    // 1. Primary D3D11 Compute-Shader GPU Ring Path (only uploads 1 row of R32_FLOAT = ~4 KB/frame)
    if (gpu_wf_.is_ready()) {
        const bool need_resize =
            !gpu_wf_.output_srv() ||
            std::abs(gpu_wf_.width() - target_w) >= 4 ||
            std::abs(gpu_wf_.height() - target_h) >= 4;

        bool gpu_ok = true;
        if (need_resize) {
            gpu_ok = gpu_wf_.resize_ring(context, target_w, target_h, ui_obs::palette::PlotBg32);
            if (gpu_ok) {
                gpu_wf_need_clear_ = false;
                gpu_wf_need_recolor_ = true;
            }
        }

        if (gpu_ok && gpu_wf_need_clear_) {
            gpu_wf_.clear_ring(context);
            gpu_wf_.recolor_ring(context, wf_min, wf_max, lut);
            gpu_wf_need_clear_ = false;
            gpu_wf_need_recolor_ = false;
        }

        if (gpu_ok) {
            const int ring_w = gpu_wf_.width();
            wf_active_height_ = gpu_wf_.height();
            if (new_row_src && !new_row_src->empty()) {
                resample_waterfall_row(*new_row_src, ring_w, wf_min, wf_row_scratch_);
                gpu_ok = gpu_wf_.push_ring_row_and_render(
                    context, wf_row_scratch_.data(), ring_w, wf_min, wf_max, lut);
                if (gpu_ok) {
                    gpu_wf_need_recolor_ = false;
                }
            } else if (scale_or_pal_changed || gpu_wf_need_recolor_) {
                gpu_ok = gpu_wf_.recolor_ring(context, wf_min, wf_max, lut);
                if (gpu_ok) {
                    gpu_wf_need_recolor_ = false;
                }
            }
        }

        if (gpu_ok && gpu_wf_.output_srv()) {
            wf_last_min_val_ = wf_min;
            wf_last_max_val_ = wf_max;
            wf_last_palette_idx_ = selected_palette_idx_;
            return gpu_wf_.output_srv();
        }
    }

    // 2. Seamless Dynamic-Texture CPU Fallback Path (Map WRITE_DISCARD)
    if (std::abs(waterfall_.get_width() - target_w) >= 4 ||
        std::abs(waterfall_.get_height() - target_h) >= 4) {
        waterfall_.resize_preserving_history(target_w, target_h);
    }
    if (new_row_src && !new_row_src->empty()) {
        waterfall_.add_line(*new_row_src, wf_min, wf_max);
    } else if (scale_or_pal_changed) {
        waterfall_.recolor(wf_min, wf_max);
    }
    wf_last_min_val_ = wf_min;
    wf_last_max_val_ = wf_max;
    wf_last_palette_idx_ = selected_palette_idx_;

    const int w = waterfall_.get_width();
    const int h = waterfall_.get_height();
    wf_active_height_ = h;
    if (w <= 0 || h <= 0) return nullptr;

    const uint64_t rev = waterfall_.get_revision();
    if (waterfall_texture_ && w == tex_width_ && h == tex_height_ && rev == wf_uploaded_rev_) {
        return waterfall_srv_;
    }

    if (!waterfall_texture_ || w != tex_width_ || h != tex_height_) {
        release_cpu_waterfall_texture();

        D3D11_TEXTURE2D_DESC desc{};
        desc.Width = static_cast<UINT>(w);
        desc.Height = static_cast<UINT>(h);
        desc.MipLevels = 1;
        desc.ArraySize = 1;
        desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        desc.SampleDesc.Count = 1;
        desc.Usage = D3D11_USAGE_DYNAMIC;
        desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        desc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;

        if (SUCCEEDED(d3d_device_->CreateTexture2D(&desc, nullptr, &waterfall_texture_)) && waterfall_texture_) {
            D3D11_SHADER_RESOURCE_VIEW_DESC srv_desc{};
            srv_desc.Format = desc.Format;
            srv_desc.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
            srv_desc.Texture2D.MipLevels = 1;
            if (FAILED(d3d_device_->CreateShaderResourceView(waterfall_texture_, &srv_desc, &waterfall_srv_)) || !waterfall_srv_) {
                release_cpu_waterfall_texture();
                return nullptr;
            }
            tex_width_ = w;
            tex_height_ = h;
        }
    }

    if (waterfall_texture_) {
        D3D11_MAPPED_SUBRESOURCE mapped{};
        if (SUCCEEDED(context->Map(waterfall_texture_, 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) {
            const size_t row_bytes = static_cast<size_t>(w) * sizeof(uint32_t);
            if (mapped.RowPitch == row_bytes) {
                waterfall_.copy_linear_pixels(static_cast<uint32_t*>(mapped.pData));
            } else {
                const uint32_t* src = waterfall_.get_pixel_data();
                uint8_t* dst = static_cast<uint8_t*>(mapped.pData);
                for (int y = 0; y < h; ++y) {
                    std::memcpy(dst + static_cast<size_t>(y) * mapped.RowPitch,
                                src + static_cast<size_t>(y) * static_cast<size_t>(w),
                                row_bytes);
                }
            }
            context->Unmap(waterfall_texture_, 0);
            wf_uploaded_rev_ = rev;
        }
    }
    return waterfall_srv_;
}
