#include "ui_analyze_panel.h"
#include "baseline_fitter.h"
#include "exporter.h"
#include "gpu_compute.h"
#include "rfi_filter.h"
#include "simd_dsp.h"
#include "utf8_path.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <filesystem>

namespace fs = std::filesystem;

namespace astro {

namespace {

static constexpr const char* kColormapNames[5] = {
    "Classic", "Viridis", "Turbo", "Inferno", "Magma"
};

static void set_wrapped_tooltip(const char* text, float wrap_dp = 310.0f) {
    if (!text || text[0] == '\0') return;
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(ui_obs::dp(10.0f), ui_obs::dp(7.0f)));
    if (ImGui::BeginTooltip()) {
        ImGui::PushTextWrapPos(ui_obs::dp(wrap_dp));
        ImGui::TextUnformatted(text);
        ImGui::PopTextWrapPos();
        ImGui::EndTooltip();
    }
    ImGui::PopStyleVar();
}

#if defined(__clang__) || defined(__GNUC__)
__attribute__((format(printf, 2, 3)))
#endif
static void set_wrapped_tooltip_fmt(float wrap_dp, const char* fmt, ...) {
    if (!fmt || fmt[0] == '\0') return;
    char buf[1024];
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);
    set_wrapped_tooltip(buf, wrap_dp);
}

static bool draw_collapsible_drawer(const char* id, const char* label, bool* open,
                                    ImFont* font = nullptr, const char* badge_text = nullptr,
                                    const ImVec4& badge_col = ui_obs::palette::Amber) {
    if (!open) return false;
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImVec2 pos = ImGui::GetCursorScreenPos();
    const float avail_w = std::max(ui_obs::dp(48.0f), ImGui::GetContentRegionAvail().x);

    ImFont* hdr_font = font ? font : ImGui::GetFont();
    const float hdr_fs = ui_obs::font_dp(11.5f);
    const char* safe_label = label ? label : "";
    const ImVec2 lbl_sz = hdr_font->CalcTextSizeA(hdr_fs, FLT_MAX, 0.0f, safe_label);

    const float pad_x = ui_obs::dp(6.0f);
    const float pad_y = ui_obs::dp(4.0f);
    const float h = std::max(ui_obs::dp(24.0f), lbl_sz.y + pad_y * 2.0f);

    const char* safe_id = (id && id[0] != '\0') ? id : "##ExpertDrawer";
    if (ImGui::InvisibleButton(safe_id, ImVec2(avail_w, h))) {
        *open = !(*open);
    }
    const bool hovered = ImGui::IsItemHovered();
    const bool active = ImGui::IsItemActive();
    const bool focused = ImGui::IsItemFocused();
    if (hovered) {
        ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
    }

    const ImVec2 rmin = pos;
    const ImVec2 rmax(pos.x + avail_w, pos.y + h);
    const float mid_y = std::floor(rmin.y + h * 0.5f);

    if (active) {
        dl->AddRectFilled(rmin, rmax, ui_obs::palette::U32(ui_obs::palette::SurfaceActive, 0.78f), ui_obs::dp(4.0f), ImDrawFlags_RoundAll);
    } else if (hovered) {
        dl->AddRectFilled(rmin, rmax, ui_obs::palette::U32(ui_obs::palette::SurfaceHover, 0.60f), ui_obs::dp(4.0f), ImDrawFlags_RoundAll);
    } else if (*open) {
        dl->AddRectFilled(rmin, rmax, ui_obs::palette::U32(ui_obs::palette::SurfaceAlt, 0.42f), ui_obs::dp(4.0f), ImDrawFlags_RoundAll);
    } else {
        dl->AddRectFilled(rmin, rmax, ui_obs::palette::U32(ui_obs::palette::BgWell, 0.85f), ui_obs::dp(4.0f), ImDrawFlags_RoundAll);
    }
    dl->AddRect(rmin, rmax,
                ui_obs::palette::U32(focused ? ui_obs::palette::AccentBlue : ui_obs::palette::BorderSubtle),
                ui_obs::dp(4.0f), 1.0f, ImDrawFlags_RoundAll);

    // Crisp chevron (down when open, right when collapsed)
    const float chev_cx = std::floor(rmin.x + pad_x + ui_obs::dp(4.5f));
    const float chev_r = ui_obs::dp(3.5f);
    const ImU32 chev_col = (*open || hovered) ? ui_obs::palette::U32(ui_obs::palette::TextPrimary)
                                              : ui_obs::palette::U32(ui_obs::palette::TextMuted);
    if (*open) {
        dl->AddTriangleFilled(
            ImVec2(chev_cx - chev_r, mid_y - chev_r * 0.55f),
            ImVec2(chev_cx + chev_r, mid_y - chev_r * 0.55f),
            ImVec2(chev_cx,          mid_y + chev_r * 0.75f),
            chev_col);
    } else {
        dl->AddTriangleFilled(
            ImVec2(chev_cx - chev_r * 0.55f, mid_y - chev_r),
            ImVec2(chev_cx + chev_r * 0.75f, mid_y),
            ImVec2(chev_cx - chev_r * 0.55f, mid_y + chev_r),
            chev_col);
    }

    const float lbl_x = std::floor(rmin.x + pad_x + ui_obs::dp(14.0f));
    const float lbl_y = std::floor(rmin.y + (h - lbl_sz.y) * 0.5f);

    float right_limit = rmax.x - pad_x;
    if (badge_text && badge_text[0] != '\0') {
        const float bfs = ui_obs::font_dp(10.0f);
        const ImVec2 bsz = hdr_font->CalcTextSizeA(bfs, FLT_MAX, 0.0f, badge_text);
        const float bpad_x = ui_obs::dp(5.5f);
        const float pill_w = bsz.x + bpad_x * 2.0f;
        const float pill_h = std::min(h - ui_obs::dp(4.0f), bsz.y + ui_obs::dp(3.0f));
        const float pill_x = std::floor(rmax.x - pad_x - pill_w);
        const float pill_y = std::floor(rmin.y + (h - pill_h) * 0.5f);
        if (pill_x > lbl_x + ui_obs::dp(24.0f)) {
            const ImVec2 pmin(pill_x, pill_y);
            const ImVec2 pmax(pill_x + pill_w, pill_y + pill_h);
            dl->AddRectFilled(pmin, pmax, ui_obs::palette::U32(badge_col, 0.16f), pill_h * 0.5f, ImDrawFlags_RoundAll);
            dl->AddRect(pmin, pmax, ui_obs::palette::U32(badge_col, 0.58f), pill_h * 0.5f, 1.0f, ImDrawFlags_RoundAll);
            dl->AddText(hdr_font, bfs,
                        ImVec2(std::floor(pill_x + bpad_x), std::floor(pill_y + (pill_h - bsz.y) * 0.5f)),
                        ui_obs::palette::U32(badge_col), badge_text);
            right_limit = pill_x - ui_obs::dp(6.0f);
        }
    }

    const ImU32 lbl_col = (*open || hovered) ? ui_obs::palette::U32(ui_obs::palette::TextPrimary)
                                             : ui_obs::palette::U32(ui_obs::palette::TextMuted);
    if (lbl_x + lbl_sz.x > right_limit) {
        dl->PushClipRect(ImVec2(lbl_x, rmin.y), ImVec2(std::max(lbl_x, right_limit), rmax.y), true);
        dl->AddText(hdr_font, hdr_fs, ImVec2(lbl_x, lbl_y), lbl_col, safe_label);
        dl->PopClipRect();
    } else {
        dl->AddText(hdr_font, hdr_fs, ImVec2(lbl_x, lbl_y), lbl_col, safe_label);
    }

    return *open;
}

static bool has_ext_ci(const std::string& path, const char* ext) {
    if (!ext) return false;
    const size_t elen = std::strlen(ext);
    if (path.size() < elen) return false;
    const size_t off = path.size() - elen;
    for (size_t i = 0; i < elen; ++i) {
        if (std::tolower(static_cast<unsigned char>(path[off + i])) !=
            std::tolower(static_cast<unsigned char>(ext[i]))) {
            return false;
        }
    }
    return true;
}

static void format_duration_compact(double sec, char* out, size_t out_sz) {
    if (!std::isfinite(sec) || sec <= 0.0) {
        std::snprintf(out, out_sz, "--");
        return;
    }
    if (sec >= 3600.0) {
        const int h = static_cast<int>(sec / 3600.0);
        const int m = static_cast<int>(std::fmod(sec, 3600.0) / 60.0);
        const int s = static_cast<int>(std::fmod(sec, 60.0));
        std::snprintf(out, out_sz, "%dh %02dm %02ds", h, m, s);
    } else if (sec >= 60.0) {
        const int m = static_cast<int>(sec / 60.0);
        const double s = std::fmod(sec, 60.0);
        std::snprintf(out, out_sz, "%dm %.0fs", m, s);
    } else {
        std::snprintf(out, out_sz, "%.1f s", sec);
    }
}

static std::string get_exe_parent_output_dir() {
    fs::path dir = ui_obs::win_fs::get_exe_dir() / "output";
    std::error_code ec;
    fs::create_directories(dir, ec);
    return astro_fs::path_to_utf8(dir);
}

static void build_normalized_waterfall(const StreamingResults& stream,
                                       int& out_w, int& out_h,
                                       std::vector<uint8_t>& out_u8,
                                       double& out_vmin_db, double& out_vmax_db) {
    out_w = 0;
    out_h = 0;
    out_u8.clear();
    out_vmin_db = -10.0;
    out_vmax_db = 10.0;

    const int src_r = stream.waterfall_rows;
    const int src_c = stream.waterfall_cols;
    if (src_r <= 0 || src_c <= 0 || stream.waterfall_data.size() < static_cast<size_t>(src_r) * src_c) {
        return;
    }

    // Estimate median passband reference power for relative dB scale
    std::vector<double> valid_p;
    valid_p.reserve(stream.averaged_power.size());
    for (double p : stream.averaged_power) {
        if (std::isfinite(p) && p > 1e-18) valid_p.push_back(p);
    }
    double ref_power = 1.0;
    if (!valid_p.empty()) {
        size_t mid = valid_p.size() / 2;
        std::nth_element(valid_p.begin(), valid_p.begin() + mid, valid_p.end());
        ref_power = std::max(valid_p[mid], 1e-18);
    }
    const double inv_ref = 1.0 / ref_power;

    // Downsample cleanly within DX11 safe texture caps (<= 2048 x 1024)
    out_w = std::min(src_c, 2048);
    out_h = std::min(src_r, 1024);

    const size_t n = static_cast<size_t>(out_w) * static_cast<size_t>(out_h);
    std::vector<float> rel_db;
    const bool accel_ok = GpuComputeEngine::instance().compute_waterfall_downsample_db(
        stream.waterfall_data.data(), src_r, src_c, out_w, out_h, inv_ref, rel_db);
    if (!accel_ok || rel_db.size() != n) {
        rel_db.assign(n, 0.0f);
        for (int r = 0; r < out_h; ++r) {
            int r0 = static_cast<int>((static_cast<double>(r) / out_h) * src_r);
            int r1 = std::max(r0 + 1, static_cast<int>((static_cast<double>(r + 1) / out_h) * src_r));
            r1 = std::min(r1, src_r);

            float* dst_row = rel_db.data() + static_cast<size_t>(r) * out_w;
            for (int c = 0; c < out_w; ++c) {
                int c0 = static_cast<int>((static_cast<double>(c) / out_w) * src_c);
                int c1 = std::max(c0 + 1, static_cast<int>((static_cast<double>(c + 1) / out_w) * src_c));
                c1 = std::min(c1, src_c);

                // Max-pool over sub-bins so narrow H I/RFI peaks remain crisp when downsampled
                float peak_val = 0.0f;
                for (int sr = r0; sr < r1; ++sr) {
                    const float* row_ptr = stream.waterfall_data.data() + static_cast<size_t>(sr) * src_c;
                    for (int sc = c0; sc < c1; ++sc) {
                        const float v = row_ptr[sc];
                        if (v > peak_val) peak_val = v;
                    }
                }
                const double scaled = std::max(static_cast<double>(peak_val) * inv_ref, 1e-12);
                dst_row[c] = static_cast<float>(10.0 * std::log10(scaled));
            }
        }
    }

    // Compute 5th .. 99.5th percentile contrast window in O(S) over <= 65536 strided samples
    const size_t stride = std::max<size_t>(1, n / 65536);
    std::vector<float> sample_vals;
    sample_vals.reserve((n + stride - 1) / stride);
    for (size_t i = 0; i < n; i += stride) {
        sample_vals.push_back(rel_db[i]);
    }
    const size_t ns = sample_vals.size();
    const size_t idx_low = static_cast<size_t>(0.05 * static_cast<double>(ns - 1));
    const size_t idx_high = static_cast<size_t>(0.995 * static_cast<double>(ns - 1));
    std::nth_element(sample_vals.begin(), sample_vals.begin() + idx_low, sample_vals.end());
    out_vmin_db = static_cast<double>(sample_vals[idx_low]);
    std::nth_element(sample_vals.begin() + idx_low, sample_vals.begin() + idx_high, sample_vals.end());
    out_vmax_db = std::max(out_vmin_db + 1.0, static_cast<double>(sample_vals[idx_high]));

    const float vmin_f = static_cast<float>(out_vmin_db);
    const float inv_span = 255.0f / static_cast<float>(out_vmax_db - out_vmin_db);
    out_u8.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const float scaled = (rel_db[i] - vmin_f) * inv_span;
        out_u8[i] = static_cast<uint8_t>(std::clamp(scaled, 0.0f, 255.0f));
    }
}

static void format_byte_size(uint64_t bytes, char* out, size_t out_sz) {
    if (bytes >= (1024ULL * 1024ULL * 1024ULL)) {
        std::snprintf(out, out_sz, "%.2f GB", static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0));
    } else if (bytes >= (1024ULL * 1024ULL)) {
        std::snprintf(out, out_sz, "%.1f MB", static_cast<double>(bytes) / (1024.0 * 1024.0));
    } else if (bytes >= 1024ULL) {
        std::snprintf(out, out_sz, "%.0f KB", static_cast<double>(bytes) / 1024.0);
    } else {
        std::snprintf(out, out_sz, "%llu B", static_cast<unsigned long long>(bytes));
    }
}

struct QuadSwatch {
    const char* label;
    ImVec4      color;
};

static void draw_quad_header(ImDrawList* dl, ImFont* semibold, ImFont* regular,
                             const char* title, const QuadSwatch* items, int count,
                             ui_obs::PlotZoomState* zoom_to_reset = nullptr,
                             const char* reset_id = nullptr,
                             int* out_open_tab = nullptr,
                             int target_tab_idx = -1,
                             const char* tab_btn_id = nullptr,
                             bool* out_reset_clicked = nullptr) {
    if (out_reset_clicked) *out_reset_clicked = false;
    const ImVec2 pos = ImGui::GetCursorScreenPos();
    const float avail_w = ImGui::GetContentRegionAvail().x;
    float row_h = ui_obs::dp(18.0f);

    float title_right = pos.x;
    {
        ui_obs::ScopedFont tf(semibold, 12.0f);
        row_h = std::max(row_h, ImGui::GetFontSize() + ui_obs::dp(2.0f));
        dl->AddText(pos, ui_obs::palette::U32(ui_obs::palette::TextPrimary), title);
        title_right = pos.x + ImGui::CalcTextSize(title).x;
    }

    float rx = pos.x + avail_w;

    // Optional clickable [Expand] chip to jump to full-screen tab preserving current zoom
    if (out_open_tab && target_tab_idx >= 0 && tab_btn_id) {
        ui_obs::ScopedFont rf(semibold, 10.5f);
        const char* t_lbl = "Expand";
        const ImVec2 tsz = ImGui::CalcTextSize(t_lbl);
        const float bw = tsz.x + ui_obs::dp(10.0f);
        const float bh = row_h - ui_obs::dp(2.0f);
        rx -= bw;
        if (rx > title_right + ui_obs::dp(8.0f)) {
            const ImVec2 bmin(rx, pos.y + ui_obs::dp(1.0f));
            const ImVec2 bmax(rx + bw, bmin.y + bh);
            ImGui::SetCursorScreenPos(bmin);
            if (ImGui::InvisibleButton(tab_btn_id, ImVec2(bw, bh))) {
                *out_open_tab = target_tab_idx;
            }
            const bool hov = ImGui::IsItemHovered();
            if (hov) {
                ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                set_wrapped_tooltip("Open this plot in full-screen tab view (preserves zoom).");
            }
            dl->AddRectFilled(bmin, bmax, ui_obs::palette::U32(ui_obs::palette::AccentBlue, hov ? 0.28f : 0.14f), ui_obs::dp(3.0f));
            dl->AddRect(bmin, bmax, ui_obs::palette::U32(ui_obs::palette::AccentBlue, 0.55f), ui_obs::dp(3.0f), 1.0f, ImDrawFlags_RoundAll);
            dl->AddText(ImVec2(bmin.x + ui_obs::dp(5.0f), bmin.y + (bh - tsz.y) * 0.5f),
                        ui_obs::palette::U32(ui_obs::palette::TextPrimary), t_lbl);
        }
        rx -= ui_obs::dp(6.0f);
    }

    // Optional clickable Reset chip when quadrant is zoomed
    if (zoom_to_reset && zoom_to_reset->is_zoomed() && reset_id) {
        ui_obs::ScopedFont rf(semibold, 10.5f);
        const char* r_lbl = "Reset";
        const ImVec2 rsz = ImGui::CalcTextSize(r_lbl);
        const float bw = rsz.x + ui_obs::dp(10.0f);
        const float bh = row_h - ui_obs::dp(2.0f);
        rx -= bw;
        if (rx > title_right + ui_obs::dp(8.0f)) {
            const ImVec2 bmin(rx, pos.y + ui_obs::dp(1.0f));
            const ImVec2 bmax(rx + bw, bmin.y + bh);
            ImGui::SetCursorScreenPos(bmin);
            if (ImGui::InvisibleButton(reset_id, ImVec2(bw, bh))) {
                zoom_to_reset->reset();
                if (out_reset_clicked) *out_reset_clicked = true;
            }
            const bool hov = ImGui::IsItemHovered();
            if (hov) {
                ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                set_wrapped_tooltip("Reset zoom and pan for this quadrant.");
            }
            dl->AddRectFilled(bmin, bmax, ui_obs::palette::U32(ui_obs::palette::Cyan, hov ? 0.24f : 0.14f), ui_obs::dp(3.0f));
            dl->AddRect(bmin, bmax, ui_obs::palette::U32(ui_obs::palette::Cyan, 0.55f), ui_obs::dp(3.0f), 1.0f, ImDrawFlags_RoundAll);
            dl->AddText(ImVec2(bmin.x + ui_obs::dp(5.0f), bmin.y + (bh - rsz.y) * 0.5f),
                        ui_obs::palette::U32(ui_obs::palette::Cyan), r_lbl);
        }
        rx -= ui_obs::dp(8.0f);
    }

    if (items && count > 0) {
        ui_obs::ScopedFont lf(regular, 11.0f);
        const float lfs = ImGui::GetFontSize();
        const float text_y = pos.y + (row_h - lfs) * 0.5f;
        const float sw_w = ui_obs::dp(10.0f);
        const float sw_h = ui_obs::dp(2.5f);

        for (int i = count - 1; i >= 0; --i) {
            const ImVec2 tsz = ImGui::CalcTextSize(items[i].label);
            const float need_w = tsz.x + ui_obs::dp(4.0f) + sw_w;
            if (rx - need_w < title_right + ui_obs::dp(8.0f)) break;
            rx -= tsz.x;
            dl->AddText(ImVec2(rx, text_y), ui_obs::palette::U32(ui_obs::palette::TextMuted), items[i].label);
            rx -= ui_obs::dp(4.0f) + sw_w;
            const float sy = pos.y + row_h * 0.5f - sw_h * 0.5f;
            dl->AddRectFilled(ImVec2(rx, sy), ImVec2(rx + sw_w, sy + sw_h),
                              ui_obs::palette::U32(items[i].color), ui_obs::dp(1.2f));
            rx -= ui_obs::dp(10.0f);
        }
    }

    ImGui::SetCursorScreenPos(pos);
    ImGui::Dummy(ImVec2(avail_w, row_h));
}

static size_t find_nearest_index(const std::vector<double>& axis, double x) {
    if (axis.size() <= 1) return 0;
    const bool ascending = axis.back() >= axis.front();
    if (ascending) {
        auto it = std::lower_bound(axis.begin(), axis.end(), x);
        if (it == axis.begin()) return 0;
        if (it == axis.end()) return axis.size() - 1;
        size_t hi = static_cast<size_t>(it - axis.begin());
        return (std::abs(axis[hi] - x) < std::abs(axis[hi - 1] - x)) ? hi : (hi - 1);
    }
    auto it = std::lower_bound(axis.begin(), axis.end(), x, std::greater<double>());
    if (it == axis.begin()) return 0;
    if (it == axis.end()) return axis.size() - 1;
    size_t hi = static_cast<size_t>(it - axis.begin());
    return (std::abs(axis[hi] - x) < std::abs(axis[hi - 1] - x)) ? hi : (hi - 1);
}

static void draw_gradient_progress_bar(ImDrawList* dl, ImVec2 pmin, ImVec2 pmax,
                                       float frac, const char* label, ImFont* mono_font) {
    const float w = pmax.x - pmin.x;
    const float h = pmax.y - pmin.y;
    const float rounding = ui_obs::dp(5.0f);
    dl->AddRectFilled(pmin, pmax, ui_obs::palette::U32(ui_obs::palette::BgWell), rounding);
    dl->AddRect(pmin, pmax, ui_obs::palette::U32(ui_obs::palette::Border), rounding, 1.0f, ImDrawFlags_None);

    const float clamped = std::clamp(frac, 0.0f, 1.0f);
    const float fill_w = w * clamped;
    if (fill_w > 2.0f) {
        const ImVec2 fmax(pmin.x + fill_w, pmax.y);
        dl->PushClipRect(pmin, fmax, true);
        dl->AddRectFilled(pmin, fmax, ui_obs::palette::U32(ui_obs::palette::AccentBlue, 0.85f), rounding);
        dl->PopClipRect();
    }

    if (label && label[0] != '\0') {
        ui_obs::ScopedFont mf(mono_font, 11.5f);
        const ImVec2 tsz = ImGui::CalcTextSize(label);
        const ImVec2 tpos(pmin.x + (w - tsz.x) * 0.5f, pmin.y + (h - tsz.y) * 0.5f);
        dl->AddText(ImVec2(tpos.x + 1.0f, tpos.y + 1.0f), IM_COL32(0, 0, 0, 150), label);
        dl->AddText(tpos, ui_obs::palette::U32(ui_obs::palette::TextPrimary), label);
    }
}

} // namespace

UiAnalyzePanel::UiAnalyzePanel(AppState& app_state)
    : app_state_(app_state)
{
    trace_scratch_.reserve(16384);
    fill_scratch_.reserve(8192);
    active_lut256_ = ui_obs::build_colormap_lut256(ui_colormap_idx_);
    refit_thread_ = std::make_unique<std::thread>(&UiAnalyzePanel::refit_worker_loop, this);
    scan_files();
    if (!discovered_files_.empty()) {
        on_file_selected(discovered_files_[0]);
        selected_file_idx_ = 0;
    }
}

UiAnalyzePanel::~UiAnalyzePanel() {
    cancel_requested_ = true;
    {
        std::lock_guard<std::mutex> lk(refit_mutex_);
        refit_stop_ = true;
    }
    refit_cv_.notify_all();
    if (refit_thread_ && refit_thread_->joinable()) {
        refit_thread_->join();
    }
    if (worker_thread_ && worker_thread_->joinable()) {
        worker_thread_->join();
    }
    if (export_thread_ && export_thread_->joinable()) {
        export_thread_->join();
    }
    release_d3d_resources();
}

void UiAnalyzePanel::init_d3d_resources(ID3D11Device* device) {
    release_d3d_resources();
    d3d_device_ = device;
    if (d3d_device_) {
        gpu_wf_.initialize(d3d_device_);
    }
}

void UiAnalyzePanel::release_cpu_waterfall_texture() {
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
    last_uploaded_stream_id_ = 0;
    last_colormap_idx_ = -1;
}

void UiAnalyzePanel::release_d3d_resources() {
    gpu_wf_.release();
    gpu_wf_stream_id_ = 0;
    gpu_wf_tex_w_ = 0;
    gpu_wf_tex_h_ = 0;
    gpu_wf_colormap_idx_ = -1;
    release_cpu_waterfall_texture();
    d3d_device_ = nullptr;
}

std::shared_ptr<const AnalysisSnapshot> UiAnalyzePanel::get_snapshot() {
    std::lock_guard<std::mutex> lock(snapshot_mutex_);
    return active_snapshot_;
}

std::shared_ptr<const CachedStreamData> UiAnalyzePanel::get_cached_stream() {
    std::lock_guard<std::mutex> lock(snapshot_mutex_);
    return cached_stream_;
}

std::string UiAnalyzePanel::get_status_message() {
    std::lock_guard<std::mutex> lock(status_mutex_);
    return status_message_;
}

void UiAnalyzePanel::set_status_message(const std::string& msg) {
    std::lock_guard<std::mutex> lock(status_mutex_);
    status_message_ = msg;
}

std::string UiAnalyzePanel::get_export_message() {
    std::lock_guard<std::mutex> lock(status_mutex_);
    return export_status_msg_;
}

void UiAnalyzePanel::set_export_message(const std::string& msg) {
    std::lock_guard<std::mutex> lock(status_mutex_);
    export_status_msg_ = msg;
}

void UiAnalyzePanel::reset_advanced_defaults() {
    const AstroConfig def;
    ui_baseline_idx_ = 0; // Auto (Adaptive)
    ui_auto_use_reference_ = def.auto_use_reference;
    ui_gpu_backend_idx_ = 0; // Auto
    ui_live_refit_enabled_ = true;
    ui_fft_size_idx_ = 2; // 8192
    ui_duration_s_ = 0.0f;
    ui_dc_clear_khz_ = static_cast<float>(def.dc_clear_hz * 1e-3);
    ui_rfi_mad_thresh_ = static_cast<float>(def.rfi_threshold_mad);
    ui_hi_protect_khz_ = static_cast<float>(def.hi_protection_half_width_khz);
    ui_smooth_sigma_khz_ = static_cast<float>(def.filter_smoothing_sigma_khz);
    ui_passband_edge_pct_ = static_cast<float>(def.passband_edge_fraction * 100.0);
    ui_auto_skirt_trim_ = def.auto_skirt_trim;
    ui_als_lambda_ = static_cast<float>(def.als_lambda);
    ui_als_p_ = static_cast<float>(def.als_p);
    ui_poly_deg_ = def.poly_degree;
    ui_sw_order_ = 4;
    ui_line_free_vel_kms_ = static_cast<float>(def.line_free_velocity_kms);
    ui_spin_temp_k_ = static_cast<float>(def.spin_temp_k);
}

int UiAnalyzePanel::count_modified_expert_settings() const {
    const AstroConfig def;
    int count = 0;
    if (ui_fft_size_idx_ != 2) ++count;
    if (std::abs(ui_duration_s_) > 1e-3f) ++count;
    if (ui_gpu_backend_idx_ != 0) ++count;
    if (!ui_live_refit_enabled_) ++count;
    if (std::abs(ui_dc_clear_khz_ - static_cast<float>(def.dc_clear_hz * 1e-3)) > 1e-2f) ++count;
    if (std::abs(ui_rfi_mad_thresh_ - static_cast<float>(def.rfi_threshold_mad)) > 1e-2f) ++count;
    if (std::abs(ui_hi_protect_khz_ - static_cast<float>(def.hi_protection_half_width_khz)) > 0.5f) ++count;
    if (std::abs(ui_smooth_sigma_khz_ - static_cast<float>(def.filter_smoothing_sigma_khz)) > 0.1f) ++count;
    if (std::abs(ui_als_lambda_ - static_cast<float>(def.als_lambda)) > 0.5f) ++count;
    if (std::abs(ui_als_p_ - static_cast<float>(def.als_p)) > 1e-3f) ++count;
    if (ui_poly_deg_ != def.poly_degree) ++count;
    if (ui_sw_order_ != 4) ++count;
    if (ui_auto_skirt_trim_ != def.auto_skirt_trim) ++count;
    if (std::abs(ui_passband_edge_pct_ - static_cast<float>(def.passband_edge_fraction * 100.0)) > 0.05f) ++count;
    if (std::abs(ui_line_free_vel_kms_ - static_cast<float>(def.line_free_velocity_kms)) > 0.5f) ++count;
    if (std::abs(ui_spin_temp_k_ - static_cast<float>(def.spin_temp_k)) > 0.5f) ++count;
    return count;
}

void UiAnalyzePanel::scan_files() {
    std::vector<std::string> search_dirs = {
        ui_obs::win_fs::get_default_recordings_dir(),
        "recordings",
        "bin/recordings",
        "../recordings",
        "."
    };

    if (custom_file_path_[0] != '\0') {
        std::error_code ec;
        fs::path p = astro_fs::utf8_path(custom_file_path_);
        if (p.has_parent_path() && fs::exists(p.parent_path(), ec)) {
            search_dirs.push_back(astro_fs::path_to_utf8(p.parent_path()));
        }
    }

    discovered_files_ = SidecarReader::scan_cs16_files(search_dirs);

    selected_file_idx_ = -1;
    if (custom_file_path_[0] != '\0') {
        std::error_code ec;
        fs::path cur_can = fs::weakly_canonical(astro_fs::utf8_path(custom_file_path_), ec);
        for (size_t i = 0; i < discovered_files_.size(); ++i) {
            std::error_code ec2;
            fs::path cand = fs::weakly_canonical(astro_fs::utf8_path(discovered_files_[i]), ec2);
            if ((!ec && !ec2 && cur_can == cand) || discovered_files_[i] == custom_file_path_) {
                selected_file_idx_ = static_cast<int>(i);
                break;
            }
        }
    }
}

void UiAnalyzePanel::select_and_run_file(const std::string& path, bool auto_run) {
    scan_files();
    on_file_selected(path);

    selected_file_idx_ = -1;
    std::error_code ec;
    fs::path target_can = fs::weakly_canonical(astro_fs::utf8_path(path), ec);
    for (size_t i = 0; i < discovered_files_.size(); ++i) {
        std::error_code ec2;
        fs::path cand = fs::weakly_canonical(astro_fs::utf8_path(discovered_files_[i]), ec2);
        if ((!ec && !ec2 && target_can == cand) || discovered_files_[i] == path) {
            selected_file_idx_ = static_cast<int>(i);
            break;
        }
    }

    if (auto_run) {
        start_analysis();
    }
}

void UiAnalyzePanel::select_file_with_smart_autorun(const std::string& path) {
    select_and_run_file(path, false);
    const bool has_rf_meta = current_sidecar_.found_sidecar ||
                             current_sidecar_.center_freq_hz > 0.0 ||
                             current_sidecar_.sample_rate_hz > 0.0;
    std::string val_err;
    if (has_rf_meta && !app_state_.is_file_actively_recording(path) && validate_inputs(val_err)) {
        start_analysis();
    }
}

void UiAnalyzePanel::on_file_selected(const std::string& path) {
    std::snprintf(custom_file_path_, sizeof(custom_file_path_), "%s", path.c_str());
    set_export_message("");

    selected_filename_[0] = '\0';
    selected_file_size_bytes_ = 0;
    if (!path.empty()) {
        std::error_code ec;
        fs::path p = astro_fs::utf8_path(path);
        const std::string fn = astro_fs::path_to_utf8(p.filename());
        std::snprintf(selected_filename_, sizeof(selected_filename_), "%s", fn.c_str());
        const auto sz = fs::file_size(p, ec);
        if (!ec) {
            selected_file_size_bytes_ = static_cast<uint64_t>(sz);
        }
    }

    current_sidecar_ = SidecarReader::parse(path);
    ui_center_freq_mhz_ = 1420.5;
    ui_sample_rate_msps_ = 2.4;
    if (current_sidecar_.found_sidecar || current_sidecar_.center_freq_hz > 0.0 || current_sidecar_.sample_rate_hz > 0.0) {
        if (current_sidecar_.center_freq_hz > 0.0) {
            ui_center_freq_mhz_ = current_sidecar_.center_freq_hz / 1e6;
        }
        if (current_sidecar_.sample_rate_hz > 0.0) {
            ui_sample_rate_msps_ = current_sidecar_.sample_rate_hz / 1e6;
        }
        if (current_sidecar_.found_sidecar) {
            set_status_message("Loaded recording info (" + current_sidecar_.sidecar_source + "). Ready.");
        } else {
            set_status_message("Read frequency and sample rate from filename. Ready.");
        }
    } else {
        set_status_message("Recording selected. Check frequency and sample rate, then click Analyze.");
    }
}

AstroConfig UiAnalyzePanel::build_run_config() const {
    static constexpr int fft_choices[] = {2048, 4096, 8192, 16384, 32768};
    static constexpr BaselineMethod kBaseMethods[] = {
        BaselineMethod::Auto,
        BaselineMethod::RippleFilter,
        BaselineMethod::ALS,
        BaselineMethod::Poly,
        BaselineMethod::SavitzkyGolay,
        BaselineMethod::StandingWave
    };
    static constexpr LineAnalysisMethod kLineMethods[] = {
        LineAnalysisMethod::GaussianLS,
        LineAnalysisMethod::DoubleGaussian,
        LineAnalysisMethod::TripleGaussian,
        LineAnalysisMethod::VoigtProfile,
        LineAnalysisMethod::GaussHermite,
        LineAnalysisMethod::SpectralMoments,
        LineAnalysisMethod::BusyFunction
    };
    static constexpr GpuBackendPreference kGpuBackends[] = {
        GpuBackendPreference::Auto,
        GpuBackendPreference::Cuda,
        GpuBackendPreference::D3D11,
        GpuBackendPreference::OpenCL,
        GpuBackendPreference::Cpu
    };

    AstroConfig run_cfg = config_;
    run_cfg.center_freq_hz = ui_center_freq_mhz_ * 1e6;
    run_cfg.sample_rate_hz = ui_sample_rate_msps_ * 1e6;
    run_cfg.fft_size = fft_choices[std::clamp(ui_fft_size_idx_, 0, 4)];
    run_cfg.gpu_backend = kGpuBackends[std::clamp(ui_gpu_backend_idx_, 0, 4)];
    run_cfg.system_temp_k = static_cast<double>(std::max(1.0f, ui_tsys_k_));
    run_cfg.spin_temp_k = static_cast<double>(std::clamp(ui_spin_temp_k_, 20.0f, 500.0f));
    run_cfg.max_duration_s = static_cast<double>(std::max(0.0f, ui_duration_s_));
    run_cfg.dc_clear_hz = static_cast<double>(std::max(0.0f, ui_dc_clear_khz_)) * 1000.0;
    run_cfg.rfi_threshold_mad = static_cast<double>(std::clamp(ui_rfi_mad_thresh_, 2.0f, 12.0f));
    run_cfg.hi_protection_half_width_khz = static_cast<double>(std::clamp(ui_hi_protect_khz_, 40.0f, 500.0f));
    run_cfg.filter_smoothing_sigma_khz = static_cast<double>(std::clamp(ui_smooth_sigma_khz_, 5.0f, 200.0f));
    run_cfg.passband_edge_fraction = static_cast<double>(std::clamp(ui_passband_edge_pct_, 0.0f, 22.0f)) * 0.01;
    run_cfg.auto_skirt_trim = ui_auto_skirt_trim_;
    run_cfg.als_lambda = static_cast<double>(std::clamp(ui_als_lambda_, 10.0f, 5000.0f));
    run_cfg.als_p = static_cast<double>(std::clamp(ui_als_p_, 0.01f, 0.50f));
    run_cfg.baseline_method = kBaseMethods[std::clamp(ui_baseline_idx_, 0, 5)];
    run_cfg.auto_hi_support = true;
    run_cfg.auto_use_reference = ui_auto_use_reference_;
    run_cfg.poly_degree = (run_cfg.baseline_method == BaselineMethod::StandingWave)
        ? std::clamp(ui_sw_order_, 4, 6)
        : std::clamp(ui_poly_deg_, 3, 20);
    run_cfg.line_free_velocity_kms = static_cast<double>(std::clamp(ui_line_free_vel_kms_, 15.0f, 120.0f));
    run_cfg.line_method = kLineMethods[std::clamp(ui_line_method_idx_, 0, 6)];
    run_cfg.output_dir = get_output_dir_for_source(custom_file_path_);
    run_cfg.verbose = false;
    return run_cfg;
}

StreamCacheKey UiAnalyzePanel::current_stream_key() const {
    static constexpr GpuBackendPreference kGpuBackends[] = {
        GpuBackendPreference::Auto,
        GpuBackendPreference::Cuda,
        GpuBackendPreference::D3D11,
        GpuBackendPreference::OpenCL,
        GpuBackendPreference::Cpu
    };
    StreamCacheKey key;
    key.filepath = custom_file_path_;
    key.file_size_bytes = selected_file_size_bytes_;
    key.sample_rate_msps = ui_sample_rate_msps_;
    key.fft_size_idx = ui_fft_size_idx_;
    key.duration_s = ui_duration_s_;
    key.window = config_.window;
    key.enable_welch_overlap = config_.enable_welch_overlap;
    key.gpu_backend = kGpuBackends[std::clamp(ui_gpu_backend_idx_, 0, 4)];
    return key;
}

StageBParamsSig UiAnalyzePanel::current_stage_b_sig() const {
    StageBParamsSig sig;
    sig.center_freq_mhz = ui_center_freq_mhz_;
    sig.dc_clear_khz = ui_dc_clear_khz_;
    sig.rfi_threshold_mad = ui_rfi_mad_thresh_;
    sig.baseline_idx = ui_baseline_idx_;
    sig.auto_use_reference = ui_auto_use_reference_;
    sig.hi_protection_half_width_khz = ui_hi_protect_khz_;
    sig.filter_smoothing_sigma_khz = ui_smooth_sigma_khz_;
    sig.passband_edge_pct = ui_passband_edge_pct_;
    sig.auto_skirt_trim = ui_auto_skirt_trim_;
    sig.als_lambda = ui_als_lambda_;
    sig.als_p = ui_als_p_;
    sig.poly_degree = ui_poly_deg_;
    sig.sw_continuum_order = ui_sw_order_;
    sig.line_free_velocity_kms = ui_line_free_vel_kms_;
    sig.line_method_idx = ui_line_method_idx_;
    sig.tsys_k = ui_tsys_k_;
    sig.spin_temp_k = ui_spin_temp_k_;
    return sig;
}

bool UiAnalyzePanel::validate_inputs(std::string& out_error) const {
    val_cache_path_.clear(); // Force fresh check before execution
    return validate_inputs_cached(out_error);
}

bool UiAnalyzePanel::validate_inputs_cached(std::string& out_error) const {
    const std::string target = custom_file_path_;
    if (target.empty()) {
        out_error = "Select a .cs16 recording first.";
        return false;
    }
    if (app_state_.is_file_actively_recording(target)) {
        out_error = "File is currently being recorded in Live Receiver.";
        return false;
    }
#ifdef _WIN32
    const uint64_t now_ms = GetTickCount64();
#else
    const uint64_t now_ms = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
#endif
    if (target != val_cache_path_ || (now_ms - val_cache_tick_ms_) >= 500ULL) {
        std::error_code ec;
        const fs::path tp = astro_fs::utf8_path(target);
        val_cache_file_ok_ = fs::exists(tp, ec) && !fs::is_directory(tp, ec);
        val_cache_path_ = target;
        val_cache_tick_ms_ = now_ms;
    }
    if (!val_cache_file_ok_) {
        out_error = "Selected .cs16 file was not found on disk.";
        return false;
    }
    if (!std::isfinite(ui_center_freq_mhz_) || ui_center_freq_mhz_ < 1.0 || ui_center_freq_mhz_ > 6000.0) {
        out_error = "Center frequency must be between 1 and 6000 MHz.";
        return false;
    }
    if (!std::isfinite(ui_sample_rate_msps_) || ui_sample_rate_msps_ < 0.1 || ui_sample_rate_msps_ > 20.0) {
        out_error = "Sample rate must be between 0.1 and 20.0 MSPS.";
        return false;
    }
    if (!std::isfinite(ui_tsys_k_) || ui_tsys_k_ < 1.0f) {
        out_error = "System temperature (T_sys) must be at least 1.0 K.";
        return false;
    }
    return true;
}

std::string UiAnalyzePanel::get_output_dir_for_source(const std::string& src_path) const {
    std::string stem = astro_fs::path_to_utf8(astro_fs::utf8_path(src_path).stem());
    if (stem.empty()) stem = "analysis";
    fs::path out_dir = astro_fs::utf8_path(get_exe_parent_output_dir()) / astro_fs::utf8_path(stem);
    std::error_code ec;
    fs::create_directories(out_dir, ec);
    return astro_fs::path_to_utf8(out_dir);
}

std::shared_ptr<AnalysisSnapshot> UiAnalyzePanel::run_post_processing(
    const std::shared_ptr<const CachedStreamData>& cached,
    const AstroConfig& run_cfg) {
    if (!cached || cached->stream.averaged_power.empty()) return nullptr;

    const auto t0 = std::chrono::steady_clock::now();
    const size_t n = cached->stream.averaged_power.size();

    auto snap = std::make_shared<AnalysisSnapshot>();
    snap->stream_data = cached;
    snap->source_filepath = cached->key.filepath;
    snap->config_used = run_cfg;

    // Shift frequency axes cheaply if center_freq_hz changed since Stage-A
    const double df_hz = run_cfg.center_freq_hz - cached->base_center_freq_hz;
    if (std::abs(df_hz) < 1e-6) {
        snap->freq_hz = cached->stream.freq_hz;
        snap->freq_mhz = cached->stream.freq_mhz;
    } else {
        const double df_mhz = df_hz * 1e-6;
        snap->freq_hz.resize(n);
        snap->freq_mhz.resize(n);
        for (size_t i = 0; i < n; ++i) {
            snap->freq_hz[i] = cached->stream.freq_hz[i] + df_hz;
            snap->freq_mhz[i] = cached->stream.freq_mhz[i] + df_mhz;
        }
    }

    // 1. DC Notch Excision
    DCExcisionInfo dc_info;
    auto dc_clean = DCExcision::excise(cached->stream.averaged_power, run_cfg, dc_info);
    snap->dc_cleared_bins = dc_info.cleared_bins;

    // 2. Slope-invariant IF passband skirt detection prior to RFI filtering
    std::vector<uint8_t> pb_mask;
    int e_l = 0, e_r = 0;
    BaselineFitter::detect_usable_passband(dc_clean, snap->freq_mhz, run_cfg, pb_mask, e_l, e_r);

    // 3. Mask-aware RFI mitigation
    int num_rfi = 0;
    std::vector<uint8_t> rfi_mask;
    snap->rfi_clean_power = RFIFilter::mitigate(
        dc_clean, snap->freq_mhz, run_cfg, num_rfi, &pb_mask, true, &rfi_mask);
    snap->rfi_mitigated_bins = num_rfi;

    // 4. Combined DC + RFI exclusion mask
    std::vector<uint8_t> excluded_mask(n, 0);
    if (dc_info.excised_mask.size() == n) {
        for (size_t i = 0; i < n; ++i) {
            if (dc_info.excised_mask[i]) excluded_mask[i] = 1;
        }
    }
    if (rfi_mask.size() == n) {
        for (size_t i = 0; i < n; ++i) {
            if (rfi_mask[i]) excluded_mask[i] = 1;
        }
    }

    snap->raw_db.resize(n);
    SimdDsp::power_to_db_f64(snap->rfi_clean_power.data(), snap->raw_db.data(), n, 1e-30);

    // 5. Stage-1 Baseline Modeling (Hybrid Reference Calibration or Automatic/Selected Self-Calibration)
    BaselineResults base_res;
    if (run_cfg.auto_use_reference && cached->has_ref_data &&
        !cached->ref_power_or_gain.empty() && cached->ref_power_or_gain.size() == n) {
        base_res = BaselineFitter::fit_with_reference(
            snap->rfi_clean_power,
            cached->ref_power_or_gain,
            cached->ref_is_normalized_gain,
            snap->freq_mhz,
            run_cfg,
            &excluded_mask);
    } else {
        base_res = BaselineFitter::fit(
            snap->rfi_clean_power,
            snap->freq_mhz,
            run_cfg,
            &excluded_mask);
    }

    snap->baseline_power = std::move(base_res.baseline_power);
    snap->baseline_db = std::move(base_res.baseline_db);
    snap->effective_passband_mask = std::move(base_res.effective_passband_mask);
    snap->effective_hi_mask = std::move(base_res.effective_hi_mask);
    snap->effective_edge_left_bins = base_res.effective_edge_left_bins;
    snap->effective_edge_right_bins = base_res.effective_edge_right_bins;
    snap->resolved_method = base_res.resolved_method;
    snap->auto_summary = std::move(base_res.auto_summary);
    snap->auto_hi_detected = base_res.auto_hi_detected;
    snap->detected_hi_vel_min_kms = base_res.detected_hi_vel_min_kms;
    snap->detected_hi_vel_max_kms = base_res.detected_hi_vel_max_kms;
    snap->used_reference_cal = base_res.used_reference_cal;
    snap->reference_rejected = base_res.reference_rejected;
    snap->reference_status = std::move(base_res.reference_status);
    snap->cv_gap_rmse_db = base_res.cv_gap_rmse_db;
    snap->base_off_line_rms_db = base_res.off_line_rms_db;
    snap->base_thermal_rms_db = base_res.thermal_rms_db;
    snap->base_quality_ratio = base_res.baseline_quality_ratio;
    snap->base_lag1_autocorr = base_res.residual_lag1_autocorr;
    snap->standing_wave_components_used = base_res.standing_wave_components_used;
    snap->standing_wave_period1_mhz = base_res.standing_wave_period1_mhz;
    snap->standing_wave_period2_mhz = base_res.standing_wave_period2_mhz;

    // 6. Calibration with 1e-30 floor + algebraically consistent Stage-2 local refinement
    snap->vel_kms = Astrophysics::compute_doppler_velocity(snap->freq_hz);
    snap->calibrated_k.resize(n);
    snap->calibrated_db.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const double base_safe = std::max(1e-30, snap->baseline_power[i]);
        const double ratio = std::max(1e-30, snap->rfi_clean_power[i] / base_safe);
        snap->calibrated_k[i] = run_cfg.system_temp_k * (snap->rfi_clean_power[i] - snap->baseline_power[i]) / base_safe;
        snap->calibrated_db[i] = 10.0 * std::log10(ratio);
    }

    const std::vector<uint8_t>* pb_mask_ptr = snap->effective_passband_mask.empty()
        ? nullptr : &snap->effective_passband_mask;
    const std::vector<uint8_t>* hi_mask_ptr = snap->effective_hi_mask.empty()
        ? nullptr : &snap->effective_hi_mask;

    double local_slope = 0.0, local_intercept = 0.0;
    BaselineFitter::refine_local(
        snap->vel_kms, snap->calibrated_k, snap->calibrated_db,
        run_cfg, local_slope, local_intercept,
        pb_mask_ptr, hi_mask_ptr,
        run_cfg.baseline_method == BaselineMethod::Auto,
        &snap->baseline_power, &snap->baseline_db);

    // 7. Recompute residual_db from updated baseline_db so Raw - Baseline == Calibrated holds algebraically
    snap->residual_db.resize(n);
    for (size_t i = 0; i < n; ++i) {
        snap->residual_db[i] = snap->raw_db[i] - snap->baseline_db[i];
    }

    // 8. Comprehensive astrophysical metrics & line profile fitting
    snap->metrics = Astrophysics::calculate_metrics(
        snap->freq_mhz, snap->vel_kms, snap->calibrated_k, snap->calibrated_db,
        run_cfg, pb_mask_ptr, hi_mask_ptr, &excluded_mask, cached->stream.total_duration_s);

    const auto t1 = std::chrono::steady_clock::now();
    snap->post_process_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return snap;
}

void UiAnalyzePanel::schedule_live_refit(const std::shared_ptr<const CachedStreamData>& stream,
                                         const AstroConfig& cfg,
                                         const StageBParamsSig& sig) {
    if (!stream) return;
    {
        std::lock_guard<std::mutex> lk(refit_mutex_);
        pending_refit_stream_ = stream;
        pending_refit_cfg_ = cfg;
        pending_refit_sig_ = sig;
        ++refit_gen_;
    }
    refit_cv_.notify_one();
    last_submitted_stage_b_sig_ = sig;
}

void UiAnalyzePanel::refit_worker_loop() {
    uint64_t last_seen_gen = 0;
    while (true) {
        std::shared_ptr<const CachedStreamData> stream;
        AstroConfig cfg;
        StageBParamsSig sig;
        {
            std::unique_lock<std::mutex> lk(refit_mutex_);
            refit_cv_.wait(lk, [&]() { return refit_stop_ || refit_gen_ != last_seen_gen; });
            if (refit_stop_) break;
            last_seen_gen = refit_gen_;
            stream = pending_refit_stream_;
            cfg = pending_refit_cfg_;
            sig = pending_refit_sig_;
        }

        if (!stream || is_analyzing_.load()) continue;

        try {
            auto new_snap = run_post_processing(stream, cfg);
            if (!new_snap) continue;

            if (!is_analyzing_.load()) {
                last_refit_ms_.store(new_snap->post_process_ms, std::memory_order_relaxed);
                bool published = false;
                {
                    std::lock_guard<std::mutex> slk(snapshot_mutex_);
                    if (cached_stream_ == stream) {
                        active_snapshot_ = new_snap;
                        last_run_stage_b_sig_ = sig;
                        published = true;
                    }
                }
                if (published) {
                    set_export_message("");
                    char msg[256];
                    std::snprintf(msg, sizeof(msg),
                                  "Updated in %.1f ms  |  Peak: %.4f MHz (%.2f K, %.1f sig)",
                                  new_snap->post_process_ms,
                                  new_snap->metrics.peak_freq_mhz,
                                  new_snap->metrics.peak_temp_k,
                                  new_snap->metrics.snr);
                    set_status_message(msg);
                }
            }
        } catch (const std::exception& ex) {
            set_status_message(std::string("Update error: ") + ex.what());
        }
    }
}

void UiAnalyzePanel::start_analysis() {
    if (is_analyzing_.load()) return;

    std::string err;
    if (!validate_inputs(err)) {
        set_status_message("Blocked: " + err);
        return;
    }

    // Refresh actual file size from disk so modified files always re-stream
    {
        std::error_code ec;
        const auto sz = fs::file_size(astro_fs::utf8_path(custom_file_path_), ec);
        if (!ec) selected_file_size_bytes_ = static_cast<uint64_t>(sz);
    }

    const StreamCacheKey target_key = current_stream_key();
    const AstroConfig run_cfg = build_run_config();
    const StageBParamsSig run_b_sig = current_stage_b_sig();

    // Instant <5ms fast-path if Stage-A cached stream already matches
    auto existing_stream = get_cached_stream();
    if (existing_stream && existing_stream->key == target_key) {
        schedule_live_refit(existing_stream, run_cfg, run_b_sig);
        return;
    }

    if (worker_thread_ && worker_thread_->joinable()) {
        worker_thread_->join();
    }

    const std::string target_file = custom_file_path_;
    const ObservationMetadata sidecar_copy = current_sidecar_;

    cancel_requested_ = false;
    is_analyzing_ = true;
    analysis_stage_.store(0, std::memory_order_relaxed);
    progress_pct_ = 0.0;
    progress_speed_ = 0.0;
    progress_eta_ = 0.0;
    set_status_message("Reading recording & computing spectrum...");
    set_export_message("");

    worker_thread_ = std::make_unique<std::thread>([this, target_file, target_key, run_cfg, run_b_sig, sidecar_copy]() {
        try {
            StreamingProcessor processor(target_file, run_cfg);
            processor.set_cancel_token(&cancel_requested_);

            auto cached = std::make_shared<CachedStreamData>();
            cached->stream_id = next_stream_id_.fetch_add(1, std::memory_order_relaxed);
            cached->key = target_key;
            cached->base_center_freq_hz = run_cfg.center_freq_hz;
            cached->stream = processor.process([this](double pct, double mbps, double eta) {
                progress_pct_.store(pct);
                progress_speed_.store(mbps);
                progress_eta_.store(eta);
            });

            if (cancel_requested_.load() || cached->stream.averaged_power.empty()) {
                set_status_message(cancel_requested_.load() ? "Analysis cancelled." : "Analysis failed: recording appears empty.");
                is_analyzing_ = false;
                return;
            }

            // Stage 1: GPU/AVX2 Waterfall Downsampling
            analysis_stage_.store(1, std::memory_order_relaxed);
            progress_pct_.store(100.0);
            set_status_message("Building waterfall...");
            build_normalized_waterfall(cached->stream, cached->wf_tex_w, cached->wf_tex_h,
                                       cached->wf_norm_u8, cached->wf_vmin_db, cached->wf_vmax_db);
            cached->wf_duration_s = cached->stream.total_duration_s;

            if (cancel_requested_.load()) {
                set_status_message("Analysis cancelled.");
                is_analyzing_ = false;
                return;
            }

            // Stage 2: Automatic Background Reference Resolution + Calibration & Fit
            analysis_stage_.store(2, std::memory_order_relaxed);
            const size_t nfft = cached->stream.averaged_power.size();

            if (run_cfg.auto_use_reference && nfft > 0) {
                auto exists_regular = [](const std::string& p) -> bool {
                    if (p.empty()) return false;
                    std::error_code ec;
                    const auto fp = astro_fs::utf8_path(p);
                    return fs::exists(fp, ec) && !ec && fs::is_regular_file(fp, ec) && !ec;
                };

                std::vector<std::string> ref_candidates;
                if (exists_regular(sidecar_copy.bg_ref_spectrum_path)) {
                    ref_candidates.push_back(sidecar_copy.bg_ref_spectrum_path);
                }
                if (exists_regular(sidecar_copy.bg_ref_cs16_path)) {
                    ref_candidates.push_back(sidecar_copy.bg_ref_cs16_path);
                }
                const std::string sibling = SidecarReader::find_matching_reference_cs16(target_file, sidecar_copy);
                if (exists_regular(sibling) &&
                    std::find(ref_candidates.begin(), ref_candidates.end(), sibling) == ref_candidates.end()) {
                    ref_candidates.push_back(sibling);
                }

                for (const std::string& ref_path : ref_candidates) {
                    if (cancel_requested_.load() || cached->has_ref_data) break;
                    if (has_ext_ci(ref_path, ".json")) {
                        set_status_message("Loading passband reference (.bgcal.json)...");
                        HardwarePassbandReference bg_ref;
                        if (SidecarReader::load_bgcal_json(ref_path, bg_ref) && bg_ref.valid) {
                            const bool sr_ok = (bg_ref.sample_rate_hz == 0) ||
                                (std::abs(static_cast<double>(bg_ref.sample_rate_hz) - run_cfg.sample_rate_hz) <= 1.0);
                            if (sr_ok) {
                                auto gain_resampled = SidecarReader::resample_passband_gain(
                                    bg_ref.norm_gain_linear, static_cast<int>(nfft));
                                if (gain_resampled.size() == nfft) {
                                    cached->has_ref_data = true;
                                    cached->ref_is_normalized_gain = true;
                                    cached->ref_source_label = astro_fs::path_to_utf8(astro_fs::utf8_path(ref_path).filename());
                                    cached->ref_power_or_gain = std::move(gain_resampled);
                                }
                            }
                        }
                    } else if (has_ext_ci(ref_path, ".cs16")) {
                        set_status_message("Streaming OFF-source reference recording...");
                        AstroConfig ref_cfg = run_cfg;
                        ref_cfg.verbose = false;
                        ObservationMetadata ref_sidecar = SidecarReader::parse(ref_path);
                        if (ref_sidecar.found_sidecar) {
                            SidecarReader::apply_to_config(ref_sidecar, ref_cfg);
                        }
                        ref_cfg.fft_size = run_cfg.fft_size;
                        ref_cfg.window = run_cfg.window;
                        ref_cfg.enable_welch_overlap = run_cfg.enable_welch_overlap;
                        ref_cfg.gpu_backend = run_cfg.gpu_backend;

                        StreamingProcessor ref_proc(ref_path, ref_cfg);
                        ref_proc.set_cancel_token(&cancel_requested_);
                        StreamingResults ref_stream = ref_proc.process(nullptr);
                        if (cancel_requested_.load()) {
                            set_status_message("Analysis cancelled.");
                            is_analyzing_ = false;
                            return;
                        }
                        if (ref_stream.averaged_power.size() == nfft && ref_stream.freq_mhz.size() == nfft) {
                            DCExcisionInfo ref_dc_info;
                            auto ref_dc = DCExcision::excise(ref_stream.averaged_power, ref_cfg, ref_dc_info);
                            std::vector<uint8_t> ref_pb;
                            int ref_el = 0, ref_er = 0;
                            BaselineFitter::detect_usable_passband(ref_dc, ref_stream.freq_mhz, ref_cfg, ref_pb, ref_el, ref_er);
                            int ref_rfi = 0;
                            auto ref_clean = RFIFilter::mitigate(
                                ref_dc, ref_stream.freq_mhz, ref_cfg, ref_rfi, &ref_pb, false, nullptr);
                            if (ref_clean.size() == nfft) {
                                cached->has_ref_data = true;
                                cached->ref_is_normalized_gain = false;
                                cached->ref_source_label = astro_fs::path_to_utf8(astro_fs::utf8_path(ref_path).filename());
                                cached->ref_power_or_gain = std::move(ref_clean);
                            }
                        }
                    }
                }
            }

            if (cancel_requested_.load()) {
                set_status_message("Analysis cancelled.");
                is_analyzing_ = false;
                return;
            }

            set_status_message("Calibrating & fitting baseline...");
            auto snap = run_post_processing(cached, run_cfg);
            if (!snap) {
                set_status_message("Analysis failed: could not compute spectrum.");
                is_analyzing_ = false;
                return;
            }

            const double chan_khz = (run_cfg.fft_size > 0)
                ? (run_cfg.sample_rate_hz / static_cast<double>(run_cfg.fft_size) * 1e-3)
                : 0.0;
            has_cached_fft_.store(true, std::memory_order_relaxed);
            cached_chan_res_khz_.store(chan_khz, std::memory_order_relaxed);
            last_refit_ms_.store(snap->post_process_ms, std::memory_order_relaxed);

            {
                std::lock_guard<std::mutex> lock(snapshot_mutex_);
                cached_stream_ = cached;
                active_snapshot_ = snap;
                last_run_stage_b_sig_ = run_b_sig;
                last_submitted_stage_b_sig_ = run_b_sig;
            }

            char done_msg[288];
            const std::string backend_lbl = cached->stream.compute_backend.empty()
                ? std::string("CPU")
                : cached->stream.compute_backend;
            std::snprintf(done_msg, sizeof(done_msg),
                          "Done in %.2fs (%s, %.0f MB/s)  |  Peak: %.4f MHz (%.2f K, %.1f sig)",
                          cached->stream.elapsed_processing_time_s,
                          backend_lbl.c_str(),
                          cached->stream.throughput_mb_s,
                          snap->metrics.peak_freq_mhz,
                          snap->metrics.peak_temp_k,
                          snap->metrics.snr);
            set_status_message(done_msg);
        } catch (const std::exception& ex) {
            set_status_message(std::string("Analysis error: ") + ex.what());
        }
        is_analyzing_ = false;
    });
}

void UiAnalyzePanel::cancel_analysis() {
    if (is_analyzing_.load()) {
        cancel_requested_ = true;
        set_status_message("Cancelling...");
    }
}

void UiAnalyzePanel::start_export(const std::shared_ptr<const AnalysisSnapshot>& snap) {
    if (!snap || !snap->stream_data || is_exporting_.load() || is_analyzing_.load()) return;

    if (export_thread_ && export_thread_->joinable()) {
        export_thread_->join();
    }

    is_exporting_ = true;
    set_export_message("Exporting plots & data...");

    try {
        export_thread_ = std::make_unique<std::thread>([this, snap]() {
            struct ExportGuard {
                std::atomic<bool>& flag;
                ~ExportGuard() { flag.store(false); }
            } guard{is_exporting_};

            try {
                const auto& base_stream = snap->stream_data->stream;
                FileMetadata meta;
                meta.filepath = snap->source_filepath;
                meta.filesize = base_stream.file_size_bytes;
                meta.total_samples = base_stream.total_samples;
                meta.duration_s = base_stream.total_duration_s;
                meta.processing_time_s = base_stream.elapsed_processing_time_s;
                meta.throughput_mb_s = base_stream.throughput_mb_s;

                std::string out_dir = get_output_dir_for_source(snap->source_filepath);
                bool ok = false;
                const bool freq_shifted = std::abs(snap->config_used.center_freq_hz - snap->stream_data->base_center_freq_hz) >= 1e-6;
                if (!freq_shifted) {
                    ok = Exporter::export_all_artifacts(
                        out_dir, snap->source_filepath, snap->config_used, meta,
                        base_stream, snap->rfi_clean_power, snap->baseline_power,
                        snap->calibrated_k, snap->calibrated_db, snap->metrics);
                } else {
                    StreamingResults shifted = base_stream;
                    shifted.freq_hz = snap->freq_hz;
                    shifted.freq_mhz = snap->freq_mhz;
                    ok = Exporter::export_all_artifacts(
                        out_dir, snap->source_filepath, snap->config_used, meta,
                        shifted, snap->rfi_clean_power, snap->baseline_power,
                        snap->calibrated_k, snap->calibrated_db, snap->metrics);
                }

                set_export_message(ok ? ("Saved plots & data to " + out_dir)
                                      : "Export failed (check folder permissions).");
            } catch (const std::exception& ex) {
                set_export_message(std::string("Export error: ") + ex.what());
            } catch (...) {
                set_export_message("Export failed with an unexpected error.");
            }
        });
    } catch (const std::exception& ex) {
        is_exporting_ = false;
        set_export_message(std::string("Could not start export: ") + ex.what());
    }
}

void UiAnalyzePanel::render_panel(ID3D11DeviceContext* ctx, float width, float height) {
    auto snap = get_snapshot();

    // Preserve plot zoom states across Stage-B live re-fits; only reset when stream domain changes!
    if (snap && snap->stream_data) {
        const bool domain_changed =
            (snap->stream_data->stream_id != last_zoom_stream_id_) ||
            (std::abs(snap->config_used.center_freq_hz - last_zoom_center_freq_hz_) > 1.0);
        if (domain_changed) {
            zoom_cal_spec_.reset();
            zoom_raw_top_.reset();
            zoom_raw_bot_.reset();
            zoom_waterfall_.reset();
            zoom_q1_raw_.reset();
            zoom_q2_db_.reset();
            zoom_q3_cal_.reset();
            zoom_q4_wf_.reset();
            last_zoom_stream_id_ = snap->stream_data->stream_id;
            last_zoom_center_freq_hz_ = snap->config_used.center_freq_hz;
        }
    }

    // Analysis panel keyboard shortcuts
    const ImGuiIO& io = ImGui::GetIO();
    const bool any_popup = ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopup);
    if (!io.WantTextInput && !any_popup) {
        if ((io.KeyCtrl && (ImGui::IsKeyPressed(ImGuiKey_Enter) || ImGui::IsKeyPressed(ImGuiKey_KeypadEnter))) ||
            ImGui::IsKeyPressed(ImGuiKey_F5)) {
            start_analysis();
        } else if (io.KeyCtrl && ImGui::IsKeyPressed(ImGuiKey_O) && !is_analyzing_.load()) {
            std::string picked;
            if (ui_obs::win_fs::browse_for_cs16_file(owner_hwnd_, ui_obs::win_fs::get_default_recordings_dir(), picked)) {
                select_file_with_smart_autorun(picked);
            }
        } else if (io.KeyCtrl && ImGui::IsKeyPressed(ImGuiKey_E) && snap && !is_analyzing_.load() && !is_exporting_.load()) {
            start_export(snap);
        } else if (!io.KeyCtrl && !io.KeyAlt && snap && !is_analyzing_.load()) {
            if (ImGui::IsKeyPressed(ImGuiKey_1)) pending_tab_select_ = 0;
            else if (ImGui::IsKeyPressed(ImGuiKey_2)) pending_tab_select_ = 1;
            else if (ImGui::IsKeyPressed(ImGuiKey_3)) pending_tab_select_ = 2;
            else if (ImGui::IsKeyPressed(ImGuiKey_4)) pending_tab_select_ = 3;
        }
    }

    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(ui_obs::dp(10.0f), ui_obs::dp(8.0f)));
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(ui_obs::dp(8.0f), ui_obs::dp(8.0f)));
    ImGui::BeginChild("##AnalyzeRoot", ImVec2(width, height), false,
                      ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);

    const float inner_w = width - ui_obs::dp(20.0f);
    const float top_h = ui_obs::dp(48.0f);
    render_top_bar(inner_w, top_h, snap);

    const float rem_h = std::max(ui_obs::dp(120.0f), height - top_h - ui_obs::dp(24.0f));
    const float sidebar_w = std::min(ui_obs::dp(324.0f), std::max(ui_obs::dp(268.0f), inner_w * 0.24f));
    const float main_w = std::max(ui_obs::dp(260.0f), inner_w - sidebar_w - ui_obs::dp(8.0f));

    render_sidebar_controls(sidebar_w, rem_h, snap);

    // Coalesced <5ms Stage-B Live Re-Fit whenever Stage-A stream is cached & Stage-B params changed
    // (skip while numeric Freq/Rate/Tsys/Duration fields are actively being typed or out-of-range)
    auto cached_stream = get_cached_stream();
    const bool stage_b_inputs_valid =
        !numeric_input_active_ &&
        std::isfinite(ui_center_freq_mhz_) && ui_center_freq_mhz_ >= 1.0 && ui_center_freq_mhz_ <= 6000.0 &&
        std::isfinite(ui_tsys_k_) && ui_tsys_k_ >= 1.0f;
    if (cached_stream && !is_analyzing_.load() && stage_b_inputs_valid && current_stream_key() == cached_stream->key) {
        const StageBParamsSig cur_b = current_stage_b_sig();
        if (ui_live_refit_enabled_ && cur_b != last_submitted_stage_b_sig_) {
            schedule_live_refit(cached_stream, build_run_config(), cur_b);
        }
    }

    ImGui::SameLine();

    ImGui::BeginChild("##AnalyzeMainCol", ImVec2(main_w, rem_h), false,
                      ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);

    const bool running = is_analyzing_.load();

    // Non-occluding Pinned KPI Strip + Unified Stale Banner (never duplicated in top bar)
    if (snap) {
        const bool stage_a_dirty = (!snap->stream_data || current_stream_key() != snap->stream_data->key);
        bool stage_b_manual_dirty = false;
        if (!stage_a_dirty && !ui_live_refit_enabled_) {
            std::lock_guard<std::mutex> lk(snapshot_mutex_);
            stage_b_manual_dirty = (current_stage_b_sig() != last_run_stage_b_sig_);
        }

        if ((stage_a_dirty || stage_b_manual_dirty) && !running) {
            ImGui::PushStyleColor(ImGuiCol_ChildBg, ui_obs::palette::Tint(ui_obs::palette::Amber, 0.08f));
            ImGui::PushStyleColor(ImGuiCol_Border, ui_obs::palette::Tint(ui_obs::palette::Amber, 0.40f));
            ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(ui_obs::dp(10.0f), ui_obs::dp(4.0f)));
            ImGui::BeginChild("##StaleBanner", ImVec2(main_w, ui_obs::dp(28.0f)), ImGuiChildFlags_Borders,
                              ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);

            ImDrawList* bdl = ImGui::GetWindowDrawList();
            const ImVec2 bmin = ImGui::GetWindowPos();
            const ImVec2 bmax(bmin.x + ImGui::GetWindowWidth(), bmin.y + ImGui::GetWindowHeight());
            bdl->AddCircleFilled(ImVec2(bmin.x + ui_obs::dp(13.0f), (bmin.y + bmax.y) * 0.5f),
                                 ui_obs::dp(3.0f), ui_obs::palette::U32(ui_obs::palette::Amber), 12);

            const float rerun_w = ui_obs::dp(86.0f);
            const float btn_x = std::max(ui_obs::dp(140.0f), main_w - rerun_w - ui_obs::dp(10.0f));
            bdl->PushClipRect(ImVec2(bmin.x + ui_obs::dp(22.0f), bmin.y),
                              ImVec2(bmin.x + btn_x - ui_obs::dp(6.0f), bmax.y), true);
            ImGui::SetCursorPos(ImVec2(ui_obs::dp(24.0f), ui_obs::dp(4.5f)));
            {
                ui_obs::ScopedFont bf(fonts_.regular, 12.0f);
                ImGui::TextColored(ui_obs::palette::Amber, "%s",
                                   stage_a_dirty
                                       ? "Recording, sample rate, FFT size, time window, or compute backend changed - click Analyze to update."
                                       : "Live preview updates are paused - click Apply to recompute the spectrum.");
            }
            bdl->PopClipRect();

            ImGui::SameLine(btn_x);
            ImGui::SetCursorPosY(ui_obs::dp(3.0f));
            ImGui::PushStyleColor(ImGuiCol_Button, ui_obs::palette::Tint(ui_obs::palette::Amber, 0.22f));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ui_obs::palette::Tint(ui_obs::palette::Amber, 0.36f));
            ImGui::PushStyleColor(ImGuiCol_Border, ui_obs::palette::Tint(ui_obs::palette::Amber, 0.65f));
            if (ImGui::Button(stage_a_dirty ? "Analyze###StaleRunBtn" : "Apply###StaleRunBtn",
                              ImVec2(rerun_w, ui_obs::dp(22.0f)))) {
                start_analysis();
            }
            ImGui::PopStyleColor(3);

            ImGui::EndChild();
            ImGui::PopStyleVar();
            ImGui::PopStyleColor(2);
        }

        if (running) {
            ImGui::PushStyleVar(ImGuiStyleVar_Alpha, ImGui::GetStyle().Alpha * 0.52f);
        }
        render_kpi_strip(main_w, snap->metrics, snap->config_used);
        if (running) {
            ImGui::PopStyleVar();
        }
    }

    // Tabs Viewport
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ui_obs::palette::Surface);
    ImGui::PushStyleColor(ImGuiCol_Border, ui_obs::palette::BorderSubtle);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(ui_obs::dp(10.0f), ui_obs::dp(8.0f)));
    ImGui::BeginChild("##AnalyzePlotArea", ImVec2(main_w, std::max(ui_obs::dp(100.0f), ImGui::GetContentRegionAvail().y)),
                      ImGuiChildFlags_Borders,
                      ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);

    if (!snap || running) {
        const ImVec2 avail = ImGui::GetContentRegionAvail();
        render_empty_state(avail.x, avail.y);
    } else if (ImGui::BeginTabBar("##AnalyzeTabs")) {
        const ImGuiTabItemFlags f0 = (pending_tab_select_ == 0) ? ImGuiTabItemFlags_SetSelected : ImGuiTabItemFlags_None;
        const ImGuiTabItemFlags f1 = (pending_tab_select_ == 1) ? ImGuiTabItemFlags_SetSelected : ImGuiTabItemFlags_None;
        const ImGuiTabItemFlags f2 = (pending_tab_select_ == 2) ? ImGuiTabItemFlags_SetSelected : ImGuiTabItemFlags_None;
        const ImGuiTabItemFlags f3 = (pending_tab_select_ == 3) ? ImGuiTabItemFlags_SetSelected : ImGuiTabItemFlags_None;
        pending_tab_select_ = -1;

        if (ImGui::BeginTabItem("Spectrum", nullptr, f0)) {
            render_tab_calibrated_spectrum(snap);
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Raw & Baseline", nullptr, f1)) {
            render_tab_raw_and_baseline(snap);
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Waterfall", nullptr, f2)) {
            render_tab_waterfall(ctx, snap);
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Overview", nullptr, f3)) {
            render_tab_master_dashboard(ctx, snap);
            ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
    }

    ImGui::EndChild();
    ImGui::PopStyleVar();
    ImGui::PopStyleColor(2);

    ImGui::EndChild(); // ##AnalyzeMainCol

    ImGui::EndChild(); // ##AnalyzeRoot
    ImGui::PopStyleVar(2);
}

void UiAnalyzePanel::render_empty_state(float width, float height) {
    if (width < ui_obs::dp(180.0f) || height < ui_obs::dp(160.0f)) return;

    const bool running = is_analyzing_.load();
    const float card_w = std::min(width - ui_obs::dp(32.0f), ui_obs::dp(540.0f));
    const float card_x = std::max(0.0f, (width - card_w) * 0.5f);
    const float card_y = std::max(ui_obs::dp(12.0f), (height - ui_obs::dp(290.0f)) * 0.36f);

    ImGui::SetCursorPos(ImVec2(card_x, card_y));
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ui_obs::palette::SurfaceAlt);
    ImGui::PushStyleColor(ImGuiCol_Border, ui_obs::palette::Border);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(ui_obs::dp(24.0f), ui_obs::dp(20.0f)));
    ImGui::BeginChild("##EmptyOnboarding", ImVec2(card_w, 0.0f),
                      ImGuiChildFlags_Borders | ImGuiChildFlags_AutoResizeY,
                      ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);

    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImVec2 wmin = ImGui::GetWindowPos();
    const float ww = ImGui::GetWindowWidth();

    const ImVec2 emblem_c(wmin.x + ww * 0.5f, wmin.y + ui_obs::dp(34.0f));
    const ImVec4 emblem_col = running ? ui_obs::palette::AccentBlue : ui_obs::palette::Cyan;
    ui_obs::icons::draw_spectrum_peak(dl, emblem_c, ui_obs::dp(14.0f), ui_obs::palette::U32(emblem_col));

    ImGui::Dummy(ImVec2(0.0f, ui_obs::dp(42.0f)));

    auto center_text = [&](const char* txt, const ImVec4& col, ImFont* font, float size) {
        ui_obs::ScopedFont sf(font, size);
        const ImVec2 tsz = ImGui::CalcTextSize(txt);
        const float avail = ImGui::GetContentRegionAvail().x;
        ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.0f, (avail - tsz.x) * 0.5f));
        ImGui::TextColored(col, "%s", txt);
    };

    if (running) {
        center_text("Analyzing 21 cm Hydrogen Recording", ui_obs::palette::TextPrimary, fonts_.semibold, 17.0f);
        ImGui::Dummy(ImVec2(0.0f, ui_obs::dp(4.0f)));
        const std::string st = get_status_message();
        center_text(st.c_str(), ui_obs::palette::TextMuted, fonts_.regular, 13.0f);

        ImGui::Dummy(ImVec2(0.0f, ui_obs::dp(12.0f)));
        const int active_stage = std::clamp(analysis_stage_.load(std::memory_order_relaxed), 0, 2);
        const ImVec2 pmin = ImGui::GetCursorScreenPos();
        const float bar_w = ImGui::GetContentRegionAvail().x;
        const float bar_h = ui_obs::dp(24.0f);
        const ImVec2 pmax(pmin.x + bar_w, pmin.y + bar_h);
        const float pct = (active_stage == 0) ? static_cast<float>(progress_pct_.load() / 100.0) : 1.0f;
        char prog_lbl[96];
        if (active_stage == 0) {
            std::snprintf(prog_lbl, sizeof(prog_lbl), "%.1f%%  |  %.0f MB/s  |  ETA %.1fs",
                          progress_pct_.load(), progress_speed_.load(), progress_eta_.load());
        } else if (active_stage == 1) {
            std::snprintf(prog_lbl, sizeof(prog_lbl), "Building Waterfall...");
        } else {
            std::snprintf(prog_lbl, sizeof(prog_lbl), "Calibrating & Fitting Baseline...");
        }
        draw_gradient_progress_bar(dl, pmin, pmax, pct, prog_lbl, fonts_.mono);
        ImGui::Dummy(ImVec2(bar_w, bar_h));

        ImGui::Dummy(ImVec2(0.0f, ui_obs::dp(10.0f)));
        static const char* stages[3] = {"1. Spectrum", "2. Waterfall", "3. Calibration & Fit"};
        if (ImGui::BeginTable("##PipeStages", 3, ImGuiTableFlags_SizingStretchSame)) {
            ImGui::TableNextRow();
            for (int i = 0; i < 3; ++i) {
                ImGui::TableSetColumnIndex(i);
                const bool done = (i < active_stage);
                const bool cur = (i == active_stage);
                const ImVec4 c = done ? ui_obs::palette::Emerald : (cur ? ui_obs::palette::Cyan : ui_obs::palette::TextDim);
                ImGui::PushStyleColor(ImGuiCol_ChildBg, done || cur ? ui_obs::palette::Tint(c, 0.12f) : ui_obs::palette::BgDeep);
                ImGui::PushStyleColor(ImGuiCol_Border, done || cur ? ui_obs::palette::Tint(c, 0.48f) : ui_obs::palette::BorderSubtle);
                ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(ui_obs::dp(6.0f), ui_obs::dp(5.0f)));
                ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(ui_obs::dp(4.0f), ui_obs::dp(2.0f)));
                ImGui::BeginChild(stages[i], ImVec2(-1.0f, ui_obs::dp(28.0f)), ImGuiChildFlags_Borders,
                                  ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
                center_text(stages[i], c, fonts_.semibold, 11.5f);
                ImGui::EndChild();
                ImGui::PopStyleVar(2);
                ImGui::PopStyleColor(2);
            }
            ImGui::EndTable();
        }
    } else {
        center_text("Offline 21 cm Hydrogen Analysis", ui_obs::palette::TextPrimary, fonts_.semibold, 17.0f);
        ImGui::Dummy(ImVec2(0.0f, ui_obs::dp(4.0f)));
        {
            ui_obs::ScopedFont df(fonts_.regular, 13.0f);
            ImGui::PushStyleColor(ImGuiCol_Text, ui_obs::palette::TextMuted);
            ImGui::TextWrapped(
                "Inspect a recorded .cs16 file to automatically calibrate the passband, remove interference, "
                "and measure Galactic neutral hydrogen emission at 1420.406 MHz.");
            ImGui::PopStyleColor();
        }

        const std::string cur_status = get_status_message();
        if (cur_status.rfind("Blocked:", 0) == 0 ||
            cur_status.rfind("Analysis error:", 0) == 0 ||
            cur_status.rfind("Analysis failed", 0) == 0) {
            ImGui::Dummy(ImVec2(0.0f, ui_obs::dp(6.0f)));
            center_text(cur_status.c_str(), ui_obs::palette::Amber, fonts_.semibold, 12.0f);
        }

        ImGui::Dummy(ImVec2(0.0f, ui_obs::dp(12.0f)));
        if (ImGui::BeginTable("##WorkflowSteps", 2, ImGuiTableFlags_SizingStretchSame)) {
            struct StepSpec { const char* id; const char* heading; const char* detail; ImVec4 col; };
            static const StepSpec steps[2] = {
                {"##St1", "1. Choose a .cs16 recording",
                 "Select a file above, or record one in Live Receiver.",
                 ui_obs::palette::Cyan},
                {"##St2", "2. Automatic Calibration",
                 "Auto selects the best passband model (and OFF reference if found).",
                 ui_obs::palette::Emerald}
            };
            ImGui::TableNextRow();
            for (int i = 0; i < 2; ++i) {
                ImGui::TableSetColumnIndex(i);
                ImGui::PushStyleColor(ImGuiCol_ChildBg, ui_obs::palette::BgDeep);
                ImGui::PushStyleColor(ImGuiCol_Border, ui_obs::palette::BorderSubtle);
                ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(ui_obs::dp(10.0f), ui_obs::dp(8.0f)));
                ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(ui_obs::dp(4.0f), ui_obs::dp(3.0f)));
                ImGui::BeginChild(steps[i].id, ImVec2(-1.0f, ui_obs::dp(64.0f)), ImGuiChildFlags_Borders,
                                  ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
                {
                    ui_obs::ScopedFont sf(fonts_.semibold, 12.0f);
                    ImGui::TextColored(steps[i].col, "%s", steps[i].heading);
                }
                {
                    ui_obs::ScopedFont rf(fonts_.regular, 11.5f);
                    ImGui::PushStyleColor(ImGuiCol_Text, ui_obs::palette::TextMuted);
                    ImGui::TextWrapped("%s", steps[i].detail);
                    ImGui::PopStyleColor();
                }
                ImGui::EndChild();
                ImGui::PopStyleVar(2);
                ImGui::PopStyleColor(2);
            }
            ImGui::EndTable();
        }

        ImGui::Dummy(ImVec2(0.0f, ui_obs::dp(14.0f)));
        std::string val_err;
        const bool valid = validate_inputs_cached(val_err);
        const bool locked_rec = app_state_.is_file_actively_recording(custom_file_path_);
        const float avail_w = ImGui::GetContentRegionAvail().x;
        const float btn_h = ui_obs::dp(34.0f);

        if (valid && !locked_rec && selected_filename_[0] != '\0') {
            std::string short_fn(selected_filename_);
            if (short_fn.size() > 26) {
                short_fn = short_fn.substr(0, 15) + "..." + short_fn.substr(short_fn.size() - 8);
            }
            char cta[160];
            std::snprintf(cta, sizeof(cta), "Analyze: %s###EmptyRunBtn", short_fn.c_str());
            const float pri_w = std::min(avail_w - ui_obs::dp(116.0f), ui_obs::dp(320.0f));
            const float sec_w = ui_obs::dp(106.0f);
            ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.0f, (avail_w - (pri_w + sec_w + ui_obs::dp(10.0f))) * 0.5f));

            ImGui::PushStyleColor(ImGuiCol_Button, ui_obs::palette::Tint(ui_obs::palette::AccentBlue, 0.30f));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ui_obs::palette::Tint(ui_obs::palette::AccentBlue, 0.50f));
            ImGui::PushStyleColor(ImGuiCol_Border, ui_obs::palette::AccentBlue);
            {
                ui_obs::ScopedFont cf(fonts_.semibold, 13.0f);
                if (ImGui::Button(cta, ImVec2(pri_w, btn_h))) {
                    start_analysis();
                }
                if (ImGui::IsItemHovered() && std::strlen(selected_filename_) > 26) {
                    set_wrapped_tooltip(selected_filename_);
                }
            }
            ImGui::PopStyleColor(3);

            ImGui::SameLine(0.0f, ui_obs::dp(10.0f));
            if (ImGui::Button("Browse...###EmptyBrowseBtn", ImVec2(sec_w, btn_h))) {
                std::string picked;
                if (ui_obs::win_fs::browse_for_cs16_file(owner_hwnd_, ui_obs::win_fs::get_default_recordings_dir(), picked)) {
                    select_file_with_smart_autorun(picked);
                }
            }
        } else {
            const float pri_w = ui_obs::dp(190.0f);
            const float sec_w = ui_obs::dp(170.0f);
            ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.0f, (avail_w - (pri_w + sec_w + ui_obs::dp(10.0f))) * 0.5f));

            ImGui::PushStyleColor(ImGuiCol_Button, ui_obs::palette::Tint(ui_obs::palette::AccentBlue, 0.28f));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ui_obs::palette::Tint(ui_obs::palette::AccentBlue, 0.48f));
            ImGui::PushStyleColor(ImGuiCol_Border, ui_obs::palette::AccentBlue);
            {
                ui_obs::ScopedFont cf(fonts_.semibold, 13.0f);
                if (ImGui::Button("Browse Recording...###EmptyBrowseRecBtn", ImVec2(pri_w, btn_h))) {
                    std::string picked;
                    if (ui_obs::win_fs::browse_for_cs16_file(owner_hwnd_, ui_obs::win_fs::get_default_recordings_dir(), picked)) {
                        select_file_with_smart_autorun(picked);
                    }
                }
            }
            ImGui::PopStyleColor(3);

            ImGui::SameLine(0.0f, ui_obs::dp(10.0f));
            if (ImGui::Button("Open Live Receiver###EmptyLiveBtn", ImVec2(sec_w, btn_h))) {
                app_state_.switch_to_record();
            }
        }
    }

    ImGui::EndChild();
    ImGui::PopStyleVar();
    ImGui::PopStyleColor(2);
}

bool UiAnalyzePanel::begin_sidebar_card(const char* id, const char* title, const ImVec4& accent,
                                          const char* badge_text, const ImVec4& badge_col) {
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(ui_obs::dp(10.0f), ui_obs::dp(8.0f)));
    return ui_obs::widgets::BeginCard(id, fonts_.semibold, title, accent, badge_text, badge_col);
}

void UiAnalyzePanel::end_sidebar_card() {
    ui_obs::widgets::EndCard();
    ImGui::PopStyleVar();
}

void UiAnalyzePanel::render_top_bar(float width, float height, const std::shared_ptr<const AnalysisSnapshot>& snap) {
    const float btn_h = std::max(ImGui::GetFrameHeight(), height - ui_obs::dp(12.0f));
    const float pad_y = std::max(ui_obs::dp(4.0f), (height - btn_h) * 0.5f);

    ImGui::PushStyleColor(ImGuiCol_ChildBg, ui_obs::palette::Surface);
    ImGui::PushStyleColor(ImGuiCol_Border, ui_obs::palette::BorderSubtle);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(ui_obs::dp(10.0f), pad_y));
    ImGui::BeginChild("##AnalyzeTopBar", ImVec2(width, height), ImGuiChildFlags_Borders,
                      ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);

    const bool running = is_analyzing_.load();
    const bool exporting = is_exporting_.load();
    const bool locked_rec = app_state_.is_file_actively_recording(custom_file_path_);

    // 1. Recording Combo (height matched to btn_h) + Browse + Refresh
    ImGui::BeginDisabled(running);
    const float combo_w = std::clamp(width * 0.24f, ui_obs::dp(156.0f), ui_obs::dp(300.0f));
    const char* disp_name = (selected_filename_[0] != '\0') ? selected_filename_ : "Select a .cs16 recording...";

    ImGui::SetNextItemWidth(combo_w);
    const float combo_pad_y = std::max(ImGui::GetStyle().FramePadding.y,
                                       std::floor((btn_h - ImGui::GetTextLineHeight()) * 0.5f));
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding,
                        ImVec2(ImGui::GetStyle().FramePadding.x, combo_pad_y));
    const bool combo_open = ImGui::BeginCombo("##Cs16Selector", disp_name);
    ImGui::PopStyleVar();
    if (combo_open) {
        for (int i = 0; i < static_cast<int>(discovered_files_.size()); ++i) {
            ImGui::PushID(i);
            const std::string& full_p = discovered_files_[static_cast<size_t>(i)];
            std::string fn = astro_fs::path_to_utf8(astro_fs::utf8_path(full_p).filename());
            bool active_rec = app_state_.is_file_actively_recording(full_p);
            std::string label = active_rec ? (fn + " (Recording)") : fn;
            bool is_sel = (selected_file_idx_ == i);
            if (ImGui::Selectable(label.c_str(), is_sel)) {
                const std::string chosen = full_p;
                selected_file_idx_ = i;
                on_file_selected(chosen);
                const bool has_rf_meta = current_sidecar_.found_sidecar ||
                                         current_sidecar_.center_freq_hz > 0.0 ||
                                         current_sidecar_.sample_rate_hz > 0.0;
                std::string val_err;
                if (!active_rec && has_rf_meta && validate_inputs(val_err)) {
                    start_analysis();
                }
            }
            if (is_sel) ImGui::SetItemDefaultFocus();
            ImGui::PopID();
        }
        ImGui::EndCombo();
    }
    if (!combo_open && ImGui::IsItemHovered() && selected_filename_[0] != '\0') {
        set_wrapped_tooltip(selected_filename_);
    }

    ImGui::SameLine(0.0f, ui_obs::dp(6.0f));
    if (ImGui::Button("Browse...###TopBrowseBtn", ImVec2(ui_obs::dp(74.0f), btn_h))) {
        std::string picked;
        if (ui_obs::win_fs::browse_for_cs16_file(owner_hwnd_, ui_obs::win_fs::get_default_recordings_dir(), picked)) {
            select_file_with_smart_autorun(picked);
        }
    }
    if (ImGui::IsItemHovered()) set_wrapped_tooltip("Browse for a .cs16 recording (Ctrl+O).");
    ImGui::SameLine(0.0f, ui_obs::dp(6.0f));
    if (ImGui::Button("Refresh###TopRefreshBtn", ImVec2(ui_obs::dp(66.0f), btn_h))) {
        scan_files();
    }
    if (ImGui::IsItemHovered()) set_wrapped_tooltip("Rescan the recordings folder for new .cs16 files.");
    ImGui::EndDisabled();

    // 2. Analyze / Cancel CTA + Status Pill + Promoted Export / Open Folder Controls
    ImGui::SameLine(0.0f, ui_obs::dp(8.0f));
    if (!running) {
        std::string val_err;
        const bool valid = validate_inputs_cached(val_err);
        ImGui::BeginDisabled(!valid || locked_rec);
        ImGui::PushStyleColor(ImGuiCol_Button, ui_obs::palette::Tint(ui_obs::palette::AccentBlue, 0.34f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ui_obs::palette::Tint(ui_obs::palette::AccentBlue, 0.52f));
        ImGui::PushStyleColor(ImGuiCol_Border, ui_obs::palette::Tint(ui_obs::palette::AccentBlue, 0.75f));
        {
            ui_obs::ScopedFont cf(fonts_.semibold, 13.0f);
            if (ImGui::Button("Analyze###RunBtn", ImVec2(ui_obs::dp(96.0f), btn_h))) {
                start_analysis();
            }
        }
        ImGui::PopStyleColor(3);
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            if (locked_rec) {
                set_wrapped_tooltip("Recording is currently active in Live Receiver. Stop recording before analyzing.");
            } else if (!valid) {
                set_wrapped_tooltip(val_err.c_str());
            } else {
                set_wrapped_tooltip("Run streaming FFT, automatic background calibration, and 21 cm H I line fit (F5 / Ctrl+Enter).");
            }
        }

        const bool wide_folder_lbl = (width >= ui_obs::dp(1060.0f));
        const float exp_w = exporting ? ui_obs::dp(96.0f) : ui_obs::dp(76.0f);
        const float fld_w = wide_folder_lbl ? ui_obs::dp(94.0f) : ui_obs::dp(64.0f);
        const float right_group_w = exp_w + ui_obs::dp(6.0f) + fld_w + ui_obs::dp(8.0f);

        ImGui::SameLine(0.0f, ui_obs::dp(8.0f));
        const float avail_mid = ImGui::GetContentRegionAvail().x;
        const float pill_w = avail_mid - right_group_w;
        if (pill_w > ui_obs::dp(54.0f)) {
            const std::string exp_msg = get_export_message();
            ImVec4 dot_col = ui_obs::palette::TextMuted;
            ImVec4 border_col = ui_obs::palette::BorderSubtle;
            ImVec4 text_col = ui_obs::palette::TextMuted;
            std::string status_txt;

            if (locked_rec) {
                dot_col = ui_obs::palette::Red;
                border_col = ui_obs::palette::Tint(ui_obs::palette::Red, 0.40f);
                text_col = ui_obs::palette::Red;
                status_txt = "Recording is in progress - stop Live Receiver before analyzing.";
            } else if (!valid) {
                dot_col = ui_obs::palette::Amber;
                border_col = ui_obs::palette::Tint(ui_obs::palette::Amber, 0.40f);
                text_col = ui_obs::palette::Amber;
                status_txt = val_err;
            } else if (!exp_msg.empty()) {
                const bool is_err = (exp_msg.find("fail") != std::string::npos) ||
                                    (exp_msg.find("error") != std::string::npos) ||
                                    (exp_msg.find("Error") != std::string::npos) ||
                                    (exp_msg.find("Could not") != std::string::npos);
                dot_col = is_err ? ui_obs::palette::Red : ui_obs::palette::Emerald;
                border_col = ui_obs::palette::Tint(dot_col, 0.44f);
                text_col = dot_col;
                status_txt = exp_msg;
            } else if (snap) {
                dot_col = ui_obs::palette::Emerald;
                status_txt = get_status_message();
            } else {
                status_txt = get_status_message();
            }

            ImDrawList* dl = ImGui::GetWindowDrawList();
            const ImVec2 pmin = ImGui::GetCursorScreenPos();
            const ImVec2 pmax(pmin.x + pill_w, pmin.y + btn_h);
            dl->AddRectFilled(pmin, pmax, ui_obs::palette::BezelBg32, ui_obs::dp(4.0f));
            dl->AddRect(pmin, pmax, ui_obs::palette::U32(border_col), ui_obs::dp(4.0f));
            dl->AddCircleFilled(ImVec2(pmin.x + ui_obs::dp(11.0f), (pmin.y + pmax.y) * 0.5f),
                                ui_obs::dp(3.0f), ui_obs::palette::U32(dot_col), 12);

            const ImVec2 tclip_min(pmin.x + ui_obs::dp(21.0f), pmin.y);
            const ImVec2 tclip_max(pmax.x - ui_obs::dp(8.0f), pmax.y);
            dl->PushClipRect(tclip_min, tclip_max, true);
            {
                ui_obs::ScopedFont sf(fonts_.regular, 12.0f);
                const float th = ImGui::GetTextLineHeight();
                dl->AddText(ImVec2(tclip_min.x, pmin.y + (btn_h - th) * 0.5f),
                            ui_obs::palette::U32(text_col),
                            status_txt.c_str());
            }
            dl->PopClipRect();
            ImGui::Dummy(ImVec2(pill_w, btn_h));
            if (ImGui::IsItemHovered() && !status_txt.empty()) {
                set_wrapped_tooltip(status_txt.c_str(), 360.0f);
            }
            ImGui::SameLine(0.0f, ui_obs::dp(8.0f));
        }

        // Promoted Export + Open Folder buttons (always 1 click away without scrolling)
        const bool can_export = (snap != nullptr && !running && !exporting);
        ImGui::BeginDisabled(!can_export);
        ImGui::PushStyleColor(ImGuiCol_Button, ui_obs::palette::Tint(ui_obs::palette::Emerald, 0.26f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ui_obs::palette::Tint(ui_obs::palette::Emerald, 0.44f));
        ImGui::PushStyleColor(ImGuiCol_Border, ui_obs::palette::Tint(ui_obs::palette::Emerald, 0.65f));
        {
            ui_obs::ScopedFont ef(fonts_.semibold, 12.5f);
            if (ImGui::Button(exporting ? "Exporting...###ExportBtn" : "Export###ExportBtn", ImVec2(exp_w, btn_h))) {
                start_export(snap);
            }
        }
        ImGui::PopStyleColor(3);
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            if (exporting) {
                set_wrapped_tooltip("Exporting plots, CSV, JSON, and summary...");
            } else if (!snap) {
                set_wrapped_tooltip("Run an analysis first to export PNG plots, CSV spectrum, JSON metrics, and text summary.");
            } else {
                set_wrapped_tooltip("Save PNG plots, CSV spectrum, JSON metrics, and text summary (Ctrl+E).");
            }
        }

        ImGui::SameLine(0.0f, ui_obs::dp(6.0f));
        if (ImGui::Button(wide_folder_lbl ? "Open Folder###OpenOutBtn" : "Folder###OpenOutBtn",
                          ImVec2(fld_w, btn_h))) {
            std::string out_dir = snap ? get_output_dir_for_source(snap->source_filepath) : get_exe_parent_output_dir();
            ui_obs::win_fs::open_folder_in_explorer(out_dir);
        }
        if (ImGui::IsItemHovered()) {
            set_wrapped_tooltip("Open the analysis output folder in File Explorer.");
        }
    } else {
        ImGui::PushStyleColor(ImGuiCol_Button, ui_obs::palette::Tint(ui_obs::palette::Red, 0.30f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ui_obs::palette::Tint(ui_obs::palette::Red, 0.48f));
        ImGui::PushStyleColor(ImGuiCol_Border, ui_obs::palette::Tint(ui_obs::palette::Red, 0.70f));
        if (ImGui::Button("Cancel###CancelBtn", ImVec2(ui_obs::dp(80.0f), btn_h))) {
            cancel_analysis();
        }
        ImGui::PopStyleColor(3);

        ImGui::SameLine(0.0f, ui_obs::dp(8.0f));
        const int active_stage = std::clamp(analysis_stage_.load(std::memory_order_relaxed), 0, 2);
        const float prog_w = std::max(ui_obs::dp(140.0f), ImGui::GetContentRegionAvail().x);
        const ImVec2 pmin = ImGui::GetCursorScreenPos();
        const ImVec2 pmax(pmin.x + prog_w, pmin.y + btn_h);
        const float pct = (active_stage == 0) ? static_cast<float>(progress_pct_.load() / 100.0) : 1.0f;
        char prog_lbl[96];
        if (active_stage == 0) {
            std::snprintf(prog_lbl, sizeof(prog_lbl), "%.1f%%  |  %.0f MB/s  |  ETA %.1fs",
                          progress_pct_.load(), progress_speed_.load(), progress_eta_.load());
        } else if (active_stage == 1) {
            std::snprintf(prog_lbl, sizeof(prog_lbl), "Building Waterfall...");
        } else {
            std::snprintf(prog_lbl, sizeof(prog_lbl), "Calibrating & Fitting...");
        }
        draw_gradient_progress_bar(ImGui::GetWindowDrawList(), pmin, pmax, pct, prog_lbl, fonts_.mono);
        ImGui::Dummy(ImVec2(prog_w, btn_h));
    }

    ImGui::EndChild();
    ImGui::PopStyleVar();
    ImGui::PopStyleColor(2);
}

void UiAnalyzePanel::render_sidebar_controls(float width, float height, const std::shared_ptr<const AnalysisSnapshot>& snap) {
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(ui_obs::dp(6.0f), ui_obs::dp(6.0f)));
    ImGui::BeginChild("##AnalyzeSidebar", ImVec2(width, height), false, ImGuiWindowFlags_AlwaysVerticalScrollbar);

    const bool running = is_analyzing_.load();
    auto cached_stream = get_cached_stream();
    numeric_input_active_ = false;

    auto param_label = [&](const char* lbl) {
        ui_obs::ScopedFont lf(fonts_.regular, 11.5f);
        ImGui::TextColored(ui_obs::palette::TextMuted, "%s", lbl);
    };
    auto param_gap = [&]() { ImGui::Dummy(ImVec2(0.0f, ui_obs::dp(2.0f))); };

    // Card 1: Recording Info (truthful RF metadata + duration + active compute backend)
    if (begin_sidebar_card("##CardMeta", "Recording", ui_obs::palette::TextMuted)) {
        ImGui::PushStyleVar(ImGuiStyleVar_CellPadding, ImVec2(ui_obs::dp(3.0f), ui_obs::dp(1.5f)));
        if (ImGui::BeginTable("##MetaTbl", 2, ImGuiTableFlags_SizingStretchProp)) {
            ImGui::TableSetupColumn("K", ImGuiTableColumnFlags_WidthFixed, ui_obs::dp(64.0f));
            ImGui::TableSetupColumn("V", ImGuiTableColumnFlags_WidthStretch);

            auto meta_row = [&](const char* key, const char* val, const ImVec4& col = ui_obs::palette::TextPrimary) {
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                {
                    ui_obs::ScopedFont kf(fonts_.regular, 11.5f);
                    ImGui::TextColored(ui_obs::palette::TextMuted, "%s", key);
                }
                ImGui::TableSetColumnIndex(1);
                {
                    ui_obs::ScopedFont vf(fonts_.mono, 11.5f);
                    ImGui::TextColored(col, "%s", val);
                }
            };

            std::string meta_fn = selected_filename_[0] != '\0' ? std::string(selected_filename_) : std::string("None selected");
            if (meta_fn.size() > 23) {
                meta_fn = meta_fn.substr(0, 12) + "..." + meta_fn.substr(meta_fn.size() - 8);
            }
            meta_row("File", meta_fn.c_str(),
                     selected_filename_[0] != '\0' ? ui_obs::palette::TextPrimary : ui_obs::palette::TextMuted);
            if (ImGui::IsItemHovered() && std::strlen(selected_filename_) > 23) {
                set_wrapped_tooltip(selected_filename_);
            }

            if (selected_file_size_bytes_ > 0) {
                char sz_buf[32], dur_buf[32], combined[72];
                format_byte_size(selected_file_size_bytes_, sz_buf, sizeof(sz_buf));
                double dur_s = 0.0;
                if (snap && snap->stream_data && snap->source_filepath == custom_file_path_ &&
                    snap->stream_data->stream.total_duration_s > 0.0) {
                    dur_s = snap->stream_data->stream.total_duration_s;
                } else if (current_sidecar_.duration_s > 0.0) {
                    dur_s = current_sidecar_.duration_s;
                } else if (std::isfinite(ui_sample_rate_msps_) && ui_sample_rate_msps_ > 0.05) {
                    // CS16: 4 bytes per complex sample
                    dur_s = static_cast<double>(selected_file_size_bytes_) / (4.0 * ui_sample_rate_msps_ * 1e6);
                }
                if (dur_s > 0.0) {
                    format_duration_compact(dur_s, dur_buf, sizeof(dur_buf));
                    std::snprintf(combined, sizeof(combined), "%s  (%s)", sz_buf, dur_buf);
                    meta_row("Size/Dur", combined);
                } else {
                    meta_row("Size", sz_buf);
                }
            }

            if (current_sidecar_.found_sidecar) {
                meta_row("Source", current_sidecar_.sidecar_source.c_str(), ui_obs::palette::Emerald);
                if (!current_sidecar_.device_name.empty()) {
                    std::string dev_str = current_sidecar_.device_name;
                    if (dev_str.size() > 23) {
                        dev_str = dev_str.substr(0, 20) + "...";
                    }
                    meta_row("Device", dev_str.c_str());
                    if (ImGui::IsItemHovered() && current_sidecar_.device_name.size() > 23) {
                        set_wrapped_tooltip(current_sidecar_.device_name.c_str());
                    }
                }
                // Truthful RF metadata: never print "0.0 dB" when has_gain == false!
                const bool has_lo = (std::abs(current_sidecar_.lo_offset_khz) > 1e-3);
                if (current_sidecar_.has_gain && has_lo) {
                    char g_buf[48];
                    std::snprintf(g_buf, sizeof(g_buf), "%.1f dB | LO %+.0f kHz",
                                  current_sidecar_.gain_db, current_sidecar_.lo_offset_khz);
                    meta_row("Gain/LO", g_buf);
                } else if (current_sidecar_.has_gain) {
                    char g_buf[32];
                    std::snprintf(g_buf, sizeof(g_buf), "%.1f dB", current_sidecar_.gain_db);
                    meta_row("RF Gain", g_buf);
                } else if (has_lo) {
                    char lo_buf[32];
                    std::snprintf(lo_buf, sizeof(lo_buf), "%+.1f kHz", current_sidecar_.lo_offset_khz);
                    meta_row("LO Offset", lo_buf);
                }
                meta_row("Bias-T", current_sidecar_.bias_tee ? "ON (4.5 V)" : "OFF",
                         current_sidecar_.bias_tee ? ui_obs::palette::Amber : ui_obs::palette::TextMuted);
            } else if (current_sidecar_.center_freq_hz > 0.0 || current_sidecar_.sample_rate_hz > 0.0) {
                meta_row("Metadata", "From filename", ui_obs::palette::Cyan);
            } else {
                meta_row("Metadata", "Manual settings", ui_obs::palette::Amber);
            }

            // Active compute backend readout (GPU CUDA / GPU D3D11 / GPU OpenCL / CPU AVX2)
            std::string comp_name;
            std::string comp_dev;
            bool comp_gpu = false;
            if (snap && snap->stream_data && !snap->stream_data->stream.compute_backend.empty()) {
                comp_name = snap->stream_data->stream.compute_backend;
                comp_dev = snap->stream_data->stream.compute_device;
                comp_gpu = snap->stream_data->stream.used_gpu;
            } else {
                const GpuDeviceInfo di = GpuComputeEngine::instance().get_device_info();
                comp_name = di.backend_name.empty() ? std::string("CPU AVX2") : di.backend_name;
                comp_dev = di.device_name;
                comp_gpu = di.is_verified && di.is_gpu;
            }
            meta_row("Compute", comp_name.c_str(),
                     comp_gpu ? ui_obs::palette::Emerald : ui_obs::palette::TextMuted);
            if (ImGui::IsItemHovered() && !comp_dev.empty()) {
                set_wrapped_tooltip_fmt(310.0f, "Active FFT compute backend: %s\nDevice: %s",
                                        comp_name.c_str(), comp_dev.c_str());
            }

            ImGui::EndTable();
        }
        ImGui::PopStyleVar();
    }
    end_sidebar_card();

    // Card 2: Essential RF & Calibration Parameters
    if (begin_sidebar_card("##CardCalib", "Calibration", ui_obs::palette::TextMuted)) {
        ImGui::BeginDisabled(running);
        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(ui_obs::dp(6.0f), ui_obs::dp(2.5f)));
        ImGui::PushStyleVar(ImGuiStyleVar_CellPadding, ImVec2(ui_obs::dp(3.0f), ui_obs::dp(2.0f)));

        if (ImGui::BeginTable("##CalibGrid", 2, ImGuiTableFlags_SizingStretchSame)) {
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            param_label("Center Freq (MHz)");
            ImGui::SetNextItemWidth(-1.0f);
            ImGui::InputDouble("##AnaFreq", &ui_center_freq_mhz_, 0.0, 0.0, "%.4f");
            if (ImGui::IsItemActive()) {
                numeric_input_active_ = true;
            } else if (!std::isfinite(ui_center_freq_mhz_) || ui_center_freq_mhz_ < 1.0 || ui_center_freq_mhz_ > 6000.0) {
                ui_center_freq_mhz_ = std::isfinite(ui_center_freq_mhz_)
                    ? std::clamp(ui_center_freq_mhz_, 1.0, 6000.0)
                    : 1420.5;
            }
            if (ImGui::IsItemHovered()) {
                set_wrapped_tooltip("SDR center frequency during recording (typically 1420.5 MHz for 21 cm hydrogen).");
            }

            ImGui::TableSetColumnIndex(1);
            param_label("Sample Rate (MSPS)");
            ImGui::SetNextItemWidth(-1.0f);
            ImGui::InputDouble("##AnaRate", &ui_sample_rate_msps_, 0.0, 0.0, "%.3f");
            if (ImGui::IsItemActive()) {
                numeric_input_active_ = true;
            } else if (!std::isfinite(ui_sample_rate_msps_) || ui_sample_rate_msps_ < 0.1 || ui_sample_rate_msps_ > 20.0) {
                ui_sample_rate_msps_ = std::isfinite(ui_sample_rate_msps_)
                    ? std::clamp(ui_sample_rate_msps_, 0.1, 20.0)
                    : 2.4;
            }
            if (ImGui::IsItemHovered()) {
                set_wrapped_tooltip("Recording sample rate in million samples per second (MSPS).");
            }

            ImGui::EndTable();
        }
        param_gap();

        param_label("System Temp T_sys (K)");
        ImGui::SetNextItemWidth(-1.0f);
        ImGui::InputFloat("##AnaTsys", &ui_tsys_k_, 0.0f, 0.0f, "%.1f");
        if (ImGui::IsItemActive()) {
            numeric_input_active_ = true;
        } else if (!std::isfinite(ui_tsys_k_) || ui_tsys_k_ < 1.0f) {
            ui_tsys_k_ = 1.0f;
        }
        if (ImGui::IsItemHovered()) {
            set_wrapped_tooltip("Combined receiver and sky system temperature in Kelvin, used to calibrate antenna temperature (T_A).");
        }

        ImGui::PopStyleVar(2);
        ImGui::EndDisabled();
    }
    end_sidebar_card();

    // Card 3: Background & Fit (Auto status summary, Hybrid Reference toggle, Baseline & Line Model, Expert Drawer)
    if (begin_sidebar_card("##CardPipe", "Background & Fit", ui_obs::palette::TextMuted)) {
        ImGui::BeginDisabled(running);
        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(ui_obs::dp(6.0f), ui_obs::dp(3.0f)));
        ImGui::PushStyleVar(ImGuiStyleVar_CellPadding, ImVec2(ui_obs::dp(3.0f), ui_obs::dp(2.0f)));

        // 1. Crisp Auto / Baseline Quality Summary Strip (shown whenever a snapshot is loaded)
        if (snap) {
            const double q_ratio = (snap->metrics.baseline_quality_ratio > 0.0)
                ? snap->metrics.baseline_quality_ratio
                : snap->base_quality_ratio;
            const ImVec4 q_col = (q_ratio < 1.20) ? ui_obs::palette::Emerald
                               : (q_ratio < 1.50) ? ui_obs::palette::Amber
                                                  : ui_obs::palette::Red;

            // Build concise line 1 summary of what Auto (or manual method) chose
            std::string auto_lbl;
            if (snap->config_used.baseline_method == BaselineMethod::Auto) {
                if (snap->used_reference_cal) {
                    auto_lbl = "Auto + Ref Cal";
                } else if (snap->resolved_method == BaselineMethod::StandingWave && snap->standing_wave_period1_mhz > 0.0) {
                    char swb[64];
                    std::snprintf(swb, sizeof(swb), "Auto: Standing-Wave (%.2f MHz)", snap->standing_wave_period1_mhz);
                    auto_lbl = swb;
                } else {
                    auto_lbl = "Auto: " + baseline_method_display_name(snap->resolved_method);
                }
            } else {
                auto_lbl = baseline_method_display_name(snap->config_used.baseline_method);
                if (snap->used_reference_cal) auto_lbl += " + Ref";
            }

            ImGui::PushStyleColor(ImGuiCol_ChildBg, ui_obs::palette::Tint(q_col, 0.08f));
            ImGui::PushStyleColor(ImGuiCol_Border, ui_obs::palette::Tint(q_col, 0.36f));
            ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(ui_obs::dp(8.0f), ui_obs::dp(5.0f)));
            ImGui::BeginChild("##BaseQualStrip", ImVec2(-1.0f, ui_obs::dp(42.0f)), ImGuiChildFlags_Borders,
                              ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);

            ImDrawList* qdl = ImGui::GetWindowDrawList();
            const ImVec2 qmin = ImGui::GetWindowPos();
            const float qw = ImGui::GetWindowWidth();
            qdl->AddCircleFilled(ImVec2(qmin.x + ui_obs::dp(10.0f), qmin.y + ui_obs::dp(11.5f)),
                                 ui_obs::dp(3.0f), ui_obs::palette::U32(q_col), 10);

            char q_right[40];
            std::snprintf(q_right, sizeof(q_right), "Q=%.2fx | %.1fms", q_ratio, snap->post_process_ms);
            float right_x = qmin.x + qw - ui_obs::dp(8.0f);
            {
                ui_obs::ScopedFont qmf(fonts_.mono, 10.5f);
                const ImVec2 rsz = ImGui::CalcTextSize(q_right);
                right_x = qmin.x + qw - rsz.x - ui_obs::dp(8.0f);
                qdl->AddText(ImVec2(right_x, qmin.y + ui_obs::dp(5.5f)),
                             ui_obs::palette::TextMuted32, q_right);
            }
            {
                ui_obs::ScopedFont qf(fonts_.semibold, 11.0f);
                const float lx = qmin.x + ui_obs::dp(18.0f);
                qdl->PushClipRect(ImVec2(lx, qmin.y), ImVec2(std::max(lx, right_x - ui_obs::dp(6.0f)), qmin.y + ui_obs::dp(22.0f)), true);
                qdl->AddText(ImVec2(lx, qmin.y + ui_obs::dp(5.0f)),
                             ui_obs::palette::U32(q_col), auto_lbl.c_str());
                qdl->PopClipRect();
            }

            {
                ui_obs::ScopedFont qmf(fonts_.mono, 10.5f);
                char q_line2[96];
                if (snap->used_reference_cal) {
                    std::snprintf(q_line2, sizeof(q_line2), "Ref Cal active | Noise %.3f dB",
                                  snap->base_off_line_rms_db);
                } else if (snap->reference_rejected) {
                    std::snprintf(q_line2, sizeof(q_line2), "Ref rejected (self-cal) | %.3f dB",
                                  snap->base_off_line_rms_db);
                } else if (snap->auto_hi_detected) {
                    std::snprintf(q_line2, sizeof(q_line2), "H I [%+.0f..%+.0f km/s] | DC:%d RFI:%d",
                                  snap->detected_hi_vel_min_kms, snap->detected_hi_vel_max_kms,
                                  snap->dc_cleared_bins, snap->rfi_mitigated_bins);
                } else {
                    std::snprintf(q_line2, sizeof(q_line2), "Noise %.3f dB | DC:%d RFI:%d",
                                  snap->base_off_line_rms_db,
                                  snap->dc_cleared_bins, snap->rfi_mitigated_bins);
                }
                qdl->PushClipRect(ImVec2(qmin.x + ui_obs::dp(8.0f), qmin.y + ui_obs::dp(20.0f)),
                                  ImVec2(qmin.x + qw - ui_obs::dp(8.0f), qmin.y + ui_obs::dp(40.0f)), true);
                qdl->AddText(ImVec2(qmin.x + ui_obs::dp(8.0f), qmin.y + ui_obs::dp(23.0f)),
                             ui_obs::palette::TextMuted32, q_line2);
                qdl->PopClipRect();
            }

            if (ImGui::IsWindowHovered()) {
                const std::string summary_str = snap->auto_summary.empty()
                    ? baseline_method_display_name(snap->resolved_method)
                    : snap->auto_summary;
                const char* summary_c = summary_str.c_str();
                char hi_line[96] = "Static protection band";
                if (snap->auto_hi_detected) {
                    std::snprintf(hi_line, sizeof(hi_line), "Auto-detected [%.1f .. %.1f km/s]",
                                  snap->detected_hi_vel_min_kms, snap->detected_hi_vel_max_kms);
                }
                const char* ref_line = snap->reference_status.empty()
                    ? (snap->used_reference_cal ? "Applied" : "Self-calibrated (no OFF reference)")
                    : snap->reference_status.c_str();
                set_wrapped_tooltip_fmt(
                    340.0f,
                    "Background Calibration Diagnostics\n"
                    "Summary:        %s\n"
                    "Quality Ratio:  Q=%.3fx (1.0x = thermal-limited)\n"
                    "Off-line RMS:   %.4f dB (%.3f K)\n"
                    "Thermal RMS:    %.4f dB (%.3f K)\n"
                    "CV Gap RMSE:    %.4f dB | Lag-1: %+.3f\n"
                    "H I Support:    %s\n"
                    "Reference Cal:  %s\n"
                    "Edge Trim:      L=%d, R=%d bins | DC=%d | RFI=%d",
                    summary_c,
                    q_ratio,
                    snap->base_off_line_rms_db, snap->metrics.off_line_rms_k,
                    snap->base_thermal_rms_db, snap->metrics.thermal_noise_std_k,
                    snap->cv_gap_rmse_db, snap->base_lag1_autocorr,
                    hi_line,
                    ref_line,
                    snap->effective_edge_left_bins, snap->effective_edge_right_bins,
                    snap->dc_cleared_bins, snap->rfi_mitigated_bins);
            }

            ImGui::EndChild();
            ImGui::PopStyleVar();
            ImGui::PopStyleColor(2);
            param_gap();
        }

        // 2. Reference Calibration toggle (highlighted when a reference is loaded/linked; calm status otherwise)
        const bool has_loaded_ref = (cached_stream && cached_stream->has_ref_data && !cached_stream->ref_power_or_gain.empty());
        const bool has_sidecar_ref = current_sidecar_.has_bg_ref ||
                                     !current_sidecar_.bg_ref_spectrum_path.empty() ||
                                     !current_sidecar_.bg_ref_cs16_path.empty();
        if (has_loaded_ref || has_sidecar_ref) {
            ui_obs::widgets::ToggleSwitch("Use Reference Calibration", &ui_auto_use_reference_, ui_obs::palette::Emerald);
            if (ImGui::IsItemHovered()) {
                if (has_loaded_ref) {
                    set_wrapped_tooltip_fmt(
                        310.0f,
                        "Toggle hybrid reference calibration live (<5 ms).\nReference: %s\nStatus: %s",
                        cached_stream->ref_source_label.c_str(),
                        (snap && !snap->reference_status.empty()) ? snap->reference_status.c_str() : "Ready");
                } else {
                    set_wrapped_tooltip("Automatically divide out the linked passband reference spectrum during analysis.");
                }
            }
            if (has_loaded_ref) {
                ui_obs::ScopedFont rf(fonts_.mono, 10.5f);
                const ImVec4 rcol = !ui_auto_use_reference_ ? ui_obs::palette::TextDim
                                  : (snap && snap->reference_rejected) ? ui_obs::palette::Amber
                                  : ui_obs::palette::Emerald;
                std::string rlbl = cached_stream->ref_source_label;
                if (rlbl.size() > 26) rlbl = rlbl.substr(0, 14) + "..." + rlbl.substr(rlbl.size() - 9);
                ImGui::TextColored(rcol, "  Ref: %s%s", rlbl.c_str(),
                                   !ui_auto_use_reference_ ? " (off)"
                                   : (snap && snap->reference_rejected) ? " (rejected)" : "");
            }
            param_gap();
        } else {
            ui_obs::ScopedFont sf(fonts_.regular, 11.0f);
            ImGui::TextColored(ui_obs::palette::TextDim, "Calibration: Auto (Self-Calibrated)");
            if (ImGui::IsItemHovered()) {
                set_wrapped_tooltip(
                    "No separate .bgcal.json or sibling OFF-source .cs16 reference was found for this recording. "
                    "Auto mode estimates the passband background directly from line-free channels.");
            }
            param_gap();
        }

        // 3. Baseline Method (0: Auto (Adaptive) default)
        static const char* base_labels[] = {
            "Auto (Adaptive)",
            "Ripple Filter",
            "Whittaker / ALS",
            "Polynomial (Chebyshev)",
            "Savitzky-Golay",
            "Standing-Wave Model"
        };
        param_label("Baseline Method");
        ImGui::SetNextItemWidth(-1.0f);
        ImGui::Combo("##AnaBase", &ui_baseline_idx_, base_labels, 6);
        if (ImGui::IsItemHovered()) {
            set_wrapped_tooltip(
                "Auto (Adaptive) automatically detects filter skirts, protects the H I line, and selects the cleanest passband model "
                "using blocked cross-validation and residual whiteness.");
        }

        param_gap();
        static const char* line_method_labels[] = {
            "Single Gaussian",
            "Double Gaussian (2 components)",
            "Triple Gaussian (3 components)",
            "Voigt Profile",
            "Gauss-Hermite (Asymmetric)",
            "Spectral Moments",
            "Busy Function"
        };
        param_label("Line Profile Model");
        ImGui::SetNextItemWidth(-1.0f);
        ImGui::Combo("##AnaLineMethod", &ui_line_method_idx_, line_method_labels, 7);
        if (ImGui::IsItemHovered()) {
            set_wrapped_tooltip("Mathematical curve fitted to the hydrogen line to measure its velocity, width, and peak temperature.");
        }

        // 4. Collapsed-by-default Expert DSP & Compute Settings drawer with Modified (N) amber badge + Reset to Auto
        param_gap();
        const int mod_count = count_modified_expert_settings();
        char mod_badge[24] = "";
        if (mod_count > 0) {
            std::snprintf(mod_badge, sizeof(mod_badge), "Modified (%d)", mod_count);
        }
        const bool expert_open = draw_collapsible_drawer(
            "##ExpertDspDrawer", "Expert DSP & Compute Settings", &ui_expert_open_,
            fonts_.semibold, mod_count > 0 ? mod_badge : nullptr, ui_obs::palette::Amber);
        if (ImGui::IsItemHovered()) {
            set_wrapped_tooltip("Advanced FFT resolution, GPU compute backend, RFI/DC cleaning, and manual baseline parameters.");
        }

        if (!expert_open && (mod_count > 0 || ui_baseline_idx_ != 0)) {
            ImGui::PushStyleColor(ImGuiCol_Button, ui_obs::palette::Tint(ui_obs::palette::Amber, 0.14f));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ui_obs::palette::Tint(ui_obs::palette::Amber, 0.28f));
            ImGui::PushStyleColor(ImGuiCol_Border, ui_obs::palette::Tint(ui_obs::palette::Amber, 0.50f));
            ImGui::PushStyleColor(ImGuiCol_Text, ui_obs::palette::Amber);
            if (ImGui::Button("Reset to Auto###ResetAutoQuick", ImVec2(-1.0f, ui_obs::dp(22.0f)))) {
                reset_advanced_defaults();
            }
            ImGui::PopStyleColor(4);
        }

        if (expert_open) {
            ImGui::Indent(ui_obs::dp(4.0f));
            param_gap();

            // Compute Backend selector (Stage-A)
            static const char* gpu_labels[] = {
                "Auto (CUDA / D3D11 / OpenCL / CPU)",
                "CUDA (NVIDIA)",
                "DirectX 11 Compute",
                "OpenCL GPU",
                "CPU Only (AVX2)"
            };
            param_label("Compute Backend");
            ImGui::SetNextItemWidth(-1.0f);
            ImGui::Combo("##AnaGpuBackend", &ui_gpu_backend_idx_, gpu_labels, 5);
            if (ImGui::IsItemHovered()) {
                set_wrapped_tooltip("Select hardware acceleration backend for Stage-A FFT streaming & waterfall generation. Changing this requires clicking Analyze.");
            }
            param_gap();

            // Live preview updates toggle (moved cleanly inside Expert drawer, default true)
            ui_obs::widgets::ToggleSwitch("Live preview updates", &ui_live_refit_enabled_, ui_obs::palette::Emerald);
            if (ImGui::IsItemHovered()) {
                set_wrapped_tooltip("When ON, baseline and line-fit controls recompute the spectrum automatically in <5 ms without re-reading the file.");
            }
            param_gap();

            // FFT size & Time window (Stage-A)
            if (ImGui::BeginTable("##AdvStreamGrid", 2, ImGuiTableFlags_SizingStretchSame)) {
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                static const char* fft_labels[] = {"2048", "4096", "8192", "16384", "32768"};
                param_label("FFT Size");
                ImGui::SetNextItemWidth(-1.0f);
                ImGui::Combo("##AnaFft", &ui_fft_size_idx_, fft_labels, 5);
                if (ImGui::IsItemHovered()) {
                    set_wrapped_tooltip("Number of frequency channels. Higher values give finer velocity resolution.");
                }

                ImGui::TableSetColumnIndex(1);
                param_label("Time Window (s)");
                ImGui::SetNextItemWidth(-1.0f);
                ImGui::InputFloat("##AnaDur", &ui_duration_s_, 0.0f, 0.0f, "%.1f");
                if (ImGui::IsItemActive()) {
                    numeric_input_active_ = true;
                } else if (!std::isfinite(ui_duration_s_) || ui_duration_s_ < 0.0f) {
                    ui_duration_s_ = 0.0f;
                }
                if (ImGui::IsItemHovered()) {
                    set_wrapped_tooltip("Analyze only the first N seconds of the recording (0 = entire file).");
                }
                ImGui::EndTable();
            }
            param_gap();

            // DC notch & RFI threshold
            if (ImGui::BeginTable("##AdvCleanGrid", 2, ImGuiTableFlags_SizingStretchSame)) {
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                param_label("DC Notch (kHz)");
                ImGui::SetNextItemWidth(-1.0f);
                if (ui_obs::widgets::SliderFloatAccent("##AnaDc", &ui_dc_clear_khz_, 0.0f, 30.0f, "%.1f",
                                                       ui_obs::palette::AccentBlue, 0, true, 5.0f)) {
                    if (ui_dc_clear_khz_ < 0.0f) ui_dc_clear_khz_ = 0.0f;
                }
                if (ImGui::IsItemHovered()) {
                    set_wrapped_tooltip("Width of the center DC spike removal notch. Right-click to reset (5.0 kHz).");
                }

                ImGui::TableSetColumnIndex(1);
                param_label("RFI Threshold (MAD)");
                ImGui::SetNextItemWidth(-1.0f);
                ui_obs::widgets::SliderFloatAccent("##RfiMad", &ui_rfi_mad_thresh_, 2.0f, 12.0f, "%.1f",
                                                   ui_obs::palette::Red, 0, true, 4.5f);
                if (ImGui::IsItemHovered()) {
                    set_wrapped_tooltip("Sensitivity for removing narrowband interference spikes (lower = stricter). Right-click to reset (4.5).");
                }
                ImGui::EndTable();
            }
            param_gap();

            // Hide method-specific baseline sliders when Auto (0) is active!
            if (ui_baseline_idx_ == 0) {
                ui_obs::ScopedFont af(fonts_.regular, 11.0f);
                ImGui::TextColored(ui_obs::palette::TextDim, "Auto mode selects model order & H I mask automatically.");
                param_gap();
            } else {
                // H I protection window (manual modes)
                param_label("H I Protection Window");
                ImGui::SetNextItemWidth(-1.0f);
                ui_obs::widgets::SliderFloatAccent("##HiProtectKhz", &ui_hi_protect_khz_, 40.0f, 500.0f, "+/- %.0f kHz",
                                                   ui_obs::palette::Amber, 0, true, 190.0f);
                if (ImGui::IsItemHovered()) {
                    const double kms = (ui_hi_protect_khz_ * 1e-3 / HYDROGEN_REST_FREQ_MHZ) * SPEED_OF_LIGHT_KMS;
                    set_wrapped_tooltip_fmt(
                        310.0f,
                        "Region around 1420.406 MHz (+/- %.1f km/s) excluded from baseline fitting so the hydrogen line isn't subtracted. Right-click to reset.",
                        kms);
                }
                param_gap();

                // Method-specific baseline tuning (1: RippleFilter, 2: ALS, 3: Poly, 4: SavitzkyGolay, 5: StandingWave)
                if (ui_baseline_idx_ == 1 || ui_baseline_idx_ == 4) {
                    param_label("Smoothing Sigma (kHz)");
                    ImGui::SetNextItemWidth(-1.0f);
                    ui_obs::widgets::SliderFloatAccent("##SmoothSig", &ui_smooth_sigma_khz_, 5.0f, 200.0f, "%.1f kHz",
                                                       ui_obs::palette::Orange, ImGuiSliderFlags_Logarithmic, true, 35.0f);
                    if (ImGui::IsItemHovered()) {
                        set_wrapped_tooltip("Baseline smoothing scale (smaller follows tighter ripples). Right-click to reset (35.0 kHz).");
                    }
                    param_gap();
                } else if (ui_baseline_idx_ == 2) {
                    if (ImGui::BeginTable("##AlsGrid", 2, ImGuiTableFlags_SizingStretchSame)) {
                        ImGui::TableNextRow();
                        ImGui::TableSetColumnIndex(0);
                        param_label("ALS Smoothness");
                        ImGui::SetNextItemWidth(-1.0f);
                        ui_obs::widgets::SliderFloatAccent("##AlsLam", &ui_als_lambda_, 10.0f, 5000.0f, "%.0f",
                                                           ui_obs::palette::Orange, ImGuiSliderFlags_Logarithmic, true, 200.0f);
                        if (ImGui::IsItemHovered()) {
                            set_wrapped_tooltip("Baseline stiffness penalty (higher = smoother). Right-click to reset (200).");
                        }

                        ImGui::TableSetColumnIndex(1);
                        param_label("ALS Asymmetry (p)");
                        ImGui::SetNextItemWidth(-1.0f);
                        ui_obs::widgets::SliderFloatAccent("##AlsP", &ui_als_p_, 0.01f, 0.50f, "%.2f",
                                                           ui_obs::palette::Orange, 0, true, 0.50f);
                        if (ImGui::IsItemHovered()) {
                            set_wrapped_tooltip("0.50 = symmetric fit; lower values hug the underside of emission. Right-click to reset.");
                        }
                        ImGui::EndTable();
                    }
                    param_gap();
                } else if (ui_baseline_idx_ == 3) {
                    param_label("Polynomial Degree");
                    ImGui::SetNextItemWidth(-1.0f);
                    ui_obs::widgets::SliderIntAccent("##PolyDeg", &ui_poly_deg_, 3, 20, "Degree %d",
                                                     ui_obs::palette::Orange, 0, true, 12);
                    if (ImGui::IsItemHovered()) {
                        set_wrapped_tooltip("Chebyshev polynomial order for passband fitting (3 to 20). Right-click to reset (12).");
                    }
                    param_gap();
                } else if (ui_baseline_idx_ == 5) {
                    param_label("Standing-Wave Order");
                    ImGui::SetNextItemWidth(-1.0f);
                    ui_obs::widgets::SliderIntAccent("##SwOrder", &ui_sw_order_, 4, 6, "Order %d",
                                                     ui_obs::palette::Orange, 0, true, 4);
                    if (ImGui::IsItemHovered()) {
                        set_wrapped_tooltip("Continuum polynomial order used alongside standing-wave sinusoids (4 to 6). Right-click to reset.");
                    }
                    if (snap && snap->resolved_method == BaselineMethod::StandingWave) {
                        ui_obs::ScopedFont swf(fonts_.mono, 10.5f);
                        if (snap->standing_wave_components_used >= 2) {
                            ImGui::TextColored(ui_obs::palette::Cyan, "Detected ripples: %.2f, %.2f MHz",
                                               snap->standing_wave_period1_mhz, snap->standing_wave_period2_mhz);
                        } else if (snap->standing_wave_components_used == 1) {
                            ImGui::TextColored(ui_obs::palette::Cyan, "Detected ripple: %.2f MHz",
                                               snap->standing_wave_period1_mhz);
                        } else {
                            ImGui::TextColored(ui_obs::palette::TextMuted, "No standing-wave ripples detected");
                        }
                    }
                    param_gap();
                }
            }

            // Passband edge trim
            ui_obs::widgets::ToggleSwitch("Auto Edge Trim", &ui_auto_skirt_trim_, ui_obs::palette::Cyan);
            if (ImGui::IsItemHovered()) {
                set_wrapped_tooltip("Automatically trim steep IF filter roll-off at both edges of the passband.");
            }
            param_gap();

            param_label("Passband Edge Trim (%)");
            ImGui::SetNextItemWidth(-1.0f);
            ui_obs::widgets::SliderFloatAccent("##MinSkirtPct", &ui_passband_edge_pct_, 0.0f, 22.0f, "%.1f%%",
                                               ui_obs::palette::AccentBlue, 0, true, 8.0f);
            if (ImGui::IsItemHovered()) {
                set_wrapped_tooltip("Minimum percentage trimmed from each side of the spectrum. Right-click to reset (8.0%).");
            }
            param_gap();

            // Line-free velocity & Spin temperature
            if (ImGui::BeginTable("##AdvPhysGrid", 2, ImGuiTableFlags_SizingStretchSame)) {
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                param_label("Line-Free |v|");
                ImGui::SetNextItemWidth(-1.0f);
                ui_obs::widgets::SliderFloatAccent("##LineFreeV", &ui_line_free_vel_kms_, 15.0f, 120.0f, "%.0f km/s",
                                                   ui_obs::palette::Cyan, 0, true, 40.0f);
                if (ImGui::IsItemHovered()) {
                    set_wrapped_tooltip("Minimum topocentric velocity offset used to measure off-line background noise. Right-click to reset.");
                }

                ImGui::TableSetColumnIndex(1);
                param_label("Spin Temp T_s (K)");
                ImGui::SetNextItemWidth(-1.0f);
                ui_obs::widgets::SliderFloatAccent("##SpinTemp", &ui_spin_temp_k_, 20.0f, 500.0f, "%.0f K",
                                                   ui_obs::palette::Purple, 0, true, static_cast<float>(DEFAULT_HI_SPIN_TEMP_K));
                if (ImGui::IsItemHovered()) {
                    set_wrapped_tooltip("Assumed hydrogen spin temperature for optical-depth column density correction (with T_bg = 2.73 K).");
                }
                ImGui::EndTable();
            }

            param_gap();
            const bool any_changed = (mod_count > 0 || ui_baseline_idx_ != 0);
            ImGui::PushStyleColor(ImGuiCol_Button, any_changed ? ui_obs::palette::Tint(ui_obs::palette::Amber, 0.16f) : ui_obs::palette::BgWell);
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, any_changed ? ui_obs::palette::Tint(ui_obs::palette::Amber, 0.30f) : ui_obs::palette::SurfaceAlt);
            ImGui::PushStyleColor(ImGuiCol_Text, any_changed ? ui_obs::palette::Amber : ui_obs::palette::TextMuted);
            if (ImGui::Button("Reset to Auto###ResetAutoBtn", ImVec2(-1.0f, ui_obs::dp(24.0f)))) {
                reset_advanced_defaults();
            }
            ImGui::PopStyleColor(3);
            ImGui::Unindent(ui_obs::dp(4.0f));
        }

        ImGui::PopStyleVar(2);
        ImGui::EndDisabled();
    }
    end_sidebar_card();

    ImGui::EndChild(); // ##AnalyzeSidebar
    ImGui::PopStyleVar();
}

void UiAnalyzePanel::render_kpi_strip(float width, const AstrophysicalMetrics& m, const AstroConfig& cfg) {
    // Responsive layout: 6x1 on wide displays, 3x2 compact (48 dp) on half-screen (<860 dp) so units never vanish
    const bool two_rows = (width < ui_obs::dp(860.0f));
    const int num_cols = two_rows ? 3 : 6;
    const float card_h = two_rows ? ui_obs::dp(48.0f) : ui_obs::dp(60.0f);

    ImGui::PushStyleVar(ImGuiStyleVar_CellPadding, ImVec2(ui_obs::dp(4.0f), two_rows ? ui_obs::dp(2.5f) : 0.0f));
    if (!ImGui::BeginTable(two_rows ? "##AnaKpiStrip3x2" : "##AnaKpiStrip6x1", num_cols, ImGuiTableFlags_SizingStretchSame)) {
        ImGui::PopStyleVar();
        return;
    }

    auto kpi_card = [&](int idx, const char* child_id, const char* label,
                        const char* val_str, const char* unit_str, const char* sub_str,
                        ImVec4 val_col,
                        const std::function<void()>& tooltip_fn,
                        const char* status_tag = nullptr, ImVec4 tag_col = ui_obs::palette::TextMuted) {
        if (idx == 0 || (two_rows && idx == 3)) {
            ImGui::TableNextRow();
        }
        ImGui::TableSetColumnIndex(two_rows ? (idx % 3) : idx);

        ImGui::PushStyleColor(ImGuiCol_ChildBg, ui_obs::palette::Surface);
        ImGui::PushStyleColor(ImGuiCol_Border, ui_obs::palette::BorderSubtle);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(ui_obs::dp(8.0f), ui_obs::dp(4.0f)));
        ImGui::BeginChild(child_id, ImVec2(-1.0f, card_h), ImGuiChildFlags_Borders,
                          ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);

        ImDrawList* dl = ImGui::GetWindowDrawList();
        const ImVec2 cmin = ImGui::GetWindowPos();
        const float cw = ImGui::GetWindowWidth();
        const ImVec2 cmax(cmin.x + cw, cmin.y + ImGui::GetWindowHeight());
        const float pad_l = (cw < ui_obs::dp(135.0f)) ? ui_obs::dp(6.0f) : ui_obs::dp(9.0f);

        const float lbl_fs = two_rows ? 9.5f : ((cw < ui_obs::dp(145.0f)) ? 9.5f : 10.5f);
        const float val_fs = two_rows
            ? ((cw < ui_obs::dp(130.0f)) ? 13.0f : 14.5f)
            : ((cw < ui_obs::dp(138.0f)) ? 14.0f : (cw < ui_obs::dp(168.0f)) ? 16.0f : 18.0f);
        const float sub_fs = two_rows ? 9.0f : ((cw < ui_obs::dp(145.0f)) ? 9.5f : 10.5f);
        const float unit_fs = two_rows ? 9.5f : 10.5f;

        dl->PushClipRect(cmin, cmax, true);

        // Row 1: Micro-label + collision-guarded inline status tag
        const float row1_y = cmin.y + (two_rows ? ui_obs::dp(3.5f) : ui_obs::dp(6.0f));
        {
            ui_obs::ScopedFont lf(fonts_.semibold, lbl_fs);
            const ImVec2 lsz = ImGui::CalcTextSize(label);
            dl->AddText(ImVec2(cmin.x + pad_l, row1_y),
                        ui_obs::palette::U32(ui_obs::palette::TextMuted), label);
            if (status_tag && *status_tag) {
                const ImVec2 psz = ImGui::CalcTextSize(status_tag);
                const float tag_x = cmax.x - psz.x - pad_l;
                if (tag_x > cmin.x + pad_l + lsz.x + ui_obs::dp(4.0f)) {
                    dl->AddText(ImVec2(tag_x, row1_y),
                                ui_obs::palette::U32(tag_col), status_tag);
                } else if (cw > ui_obs::dp(90.0f)) {
                    dl->AddCircleFilled(ImVec2(cmax.x - pad_l - ui_obs::dp(3.0f), row1_y + lsz.y * 0.5f),
                                        ui_obs::dp(3.0f), ui_obs::palette::U32(tag_col), 10);
                }
            }
        }

        // Row 2: Mono primary readout + muted unit (guaranteed visible)
        ImVec2 vsz(0.0f, 0.0f);
        const ImVec2 vpos(cmin.x + pad_l, cmin.y + (two_rows ? ui_obs::dp(15.5f) : ui_obs::dp(21.0f)));
        {
            ui_obs::ScopedFont vf(fonts_.mono, val_fs);
            vsz = ImGui::CalcTextSize(val_str);
            dl->AddText(vpos, ui_obs::palette::U32(val_col), val_str);
        }
        if (unit_str && *unit_str) {
            ui_obs::ScopedFont uf(fonts_.regular, unit_fs);
            const ImVec2 usz = ImGui::CalcTextSize(unit_str);
            const float ux = vpos.x + vsz.x + ui_obs::dp(3.0f);
            if (ux + usz.x <= cmax.x - ui_obs::dp(3.0f)) {
                dl->AddText(ImVec2(ux, vpos.y + vsz.y - usz.y - ui_obs::dp(1.0f)),
                            ui_obs::palette::U32(ui_obs::palette::TextMuted), unit_str);
            }
        }

        // Row 3: Physical diagnostic sub-caption
        if (sub_str && *sub_str) {
            ui_obs::ScopedFont sf(fonts_.mono, sub_fs);
            dl->AddText(ImVec2(cmin.x + pad_l, cmax.y - ImGui::GetFontSize() - (two_rows ? ui_obs::dp(3.0f) : ui_obs::dp(5.0f))),
                        ui_obs::palette::U32(ui_obs::palette::TextDim), sub_str);
        }
        dl->PopClipRect();

        if (ImGui::IsWindowHovered() && tooltip_fn) {
            if (ImGui::BeginTooltip()) {
                tooltip_fn();
                ImGui::EndTooltip();
            }
        }

        ImGui::EndChild();
        ImGui::PopStyleVar();
        ImGui::PopStyleColor(2);
    };

    char val[48], sub[64];

    std::snprintf(val, sizeof(val), "%.4f", m.peak_freq_mhz);
    std::snprintf(sub, sizeof(sub), "LO %+.1f kHz", m.lo_offset_khz);
    kpi_card(0, "##KpiFreq", "Peak Frequency", val, "MHz", sub, ui_obs::palette::TextPrimary, [&]() {
        ImGui::PushTextWrapPos(ui_obs::dp(320.0f));
        ImGui::TextColored(ui_obs::palette::Cyan, "21 cm Hydrogen Peak Frequency");
        ImGui::TextColored(ui_obs::palette::TextMuted, "Frequency where the strongest neutral hydrogen emission was measured (rest frequency is 1420.406 MHz).");
        ImGui::Separator();
        ImGui::Text("Observed Peak:   %.6f MHz", m.peak_freq_mhz);
        ImGui::Text("Rest Frequency:  %.6f MHz", HYDROGEN_REST_FREQ_MHZ);
        ImGui::Text("LO Offset:       %+.2f kHz", m.lo_offset_khz);
        ImGui::Text("FFT Bins:        HI=%d | DC=%d (sep %d)", m.hi_bin, m.dc_bin, m.bin_separation);
        ImGui::PopTextWrapPos();
    });

    std::snprintf(val, sizeof(val), "%+.2f", m.peak_vel_kms);
    std::snprintf(sub, sizeof(sub), "Sep %d bins", m.bin_separation);
    kpi_card(1, "##KpiVel", "Radial Velocity", val, "km/s", sub, ui_obs::palette::TextPrimary, [&]() {
        ImGui::PushTextWrapPos(ui_obs::dp(320.0f));
        ImGui::TextColored(ui_obs::palette::Cyan, "Topocentric Radial Velocity (v_topo)");
        ImGui::TextColored(ui_obs::palette::TextMuted, "Topocentric Doppler radial velocity (IAU radio definition, not LSR-corrected). Negative approaches the receiver; positive recedes.");
        ImGui::Separator();
        ImGui::Text("Peak v_topo:       %+.2f km/s", m.peak_vel_kms);
        ImGui::Text("Matched Peak Vel:  %+.2f km/s", m.peak_vel_smoothed_kms);
        ImGui::Text("Moment-1 Centroid: %+.2f km/s", m.gauss_fit.moment1_kms);
        ImGui::Text("Moment-2 Sigma:    %.2f km/s", m.gauss_fit.moment2_sigma_kms);
        ImGui::PopTextWrapPos();
    });

    std::snprintf(val, sizeof(val), "%.2f", m.peak_temp_k);
    std::snprintf(sub, sizeof(sub), "%+.2f dB | rms %.2f K", m.peak_power_db, m.noise_std_k);
    kpi_card(2, "##KpiTa", "Peak Brightness", val, "K", sub, ui_obs::palette::TextPrimary, [&]() {
        ImGui::PushTextWrapPos(ui_obs::dp(320.0f));
        ImGui::TextColored(ui_obs::palette::Cyan, "Antenna Temperature (T_A)");
        ImGui::TextColored(ui_obs::palette::TextMuted, "Calibrated brightness of the hydrogen line above the background noise floor, expressed in Kelvin.");
        ImGui::Separator();
        ImGui::Text("Peak T_A (raw):       %.3f K (%+.3f dB)", m.peak_temp_k, m.peak_power_db);
        ImGui::Text("Matched Peak T_A:     %.3f K", m.peak_temp_smoothed_k);
        ImGui::Text("Off-Line Noise RMS:   %.3f K (%.4f dB)", m.off_line_rms_k > 0.0 ? m.off_line_rms_k : m.noise_std_k, m.noise_std_db);
        ImGui::Text("Thermal Noise RMS:    %.3f K", m.thermal_noise_std_k);
        ImGui::Text("Baseline Sys Error:   %.3f K", m.baseline_sys_error_k);
        ImGui::Text("Baseline Quality Q:   %.2fx", m.baseline_quality_ratio);
        ImGui::PopTextWrapPos();
    });

    // Strict m.is_detected gating — never show green Detected when !m.is_detected!
    const bool weak_cand = (!m.is_detected && (m.snr_matched >= 3.0 || m.snr >= 3.0));
    const ImVec4 snr_col = m.is_detected ? ui_obs::palette::Emerald
                         : weak_cand     ? ui_obs::palette::Amber
                                         : ui_obs::palette::Red;
    const char* snr_tag  = m.is_detected ? "Detected"
                         : weak_cand     ? "Weak signal"
                                         : "No signal";
    std::snprintf(val, sizeof(val), "%.2f", m.snr);
    std::snprintf(sub, sizeof(sub), "Match %.1f | Q %.2f", m.snr_matched, m.baseline_quality_ratio);
    kpi_card(3, "##KpiSnr", "Signal SNR", val, "sig", sub, snr_col, [&]() {
        ImGui::PushTextWrapPos(ui_obs::dp(320.0f));
        ImGui::TextColored(snr_col, "Signal-to-Noise Ratio: %s", snr_tag);
        ImGui::TextColored(ui_obs::palette::TextMuted, "Signal-to-noise ratio of the detected line compared to the off-line background noise.");
        ImGui::Separator();
        ImGui::Text("Matched-Filter SNR: %.2f sig", m.snr_matched);
        ImGui::Text("Single-Bin SNR:     %.2f sig", m.snr_single_bin);
        ImGui::Text("Integrated SNR:     %.2f sig", m.snr_integrated);
        ImGui::Text("Delta BIC (vs 0):   %.1f", m.gauss_fit.delta_bic);
        ImGui::Text("Reduced Chi^2:      %.2f", m.gauss_fit.reduced_chi2);
        ImGui::Text("Window Corr F_corr: %.2f", m.window_corr_factor);
        ImGui::Text("Baseline Quality Q: %.2fx", m.baseline_quality_ratio);
        ImGui::PopTextWrapPos();
    }, snr_tag, snr_col);

    std::snprintf(val, sizeof(val), "%.2f", m.fwhm_kms);
    if (!m.gauss_fit.success) {
        std::snprintf(sub, sizeof(sub), "W50 %.1f | W20 %.1f", m.w50_kms, m.w20_kms);
    } else if (m.gauss_fit.method == LineAnalysisMethod::TripleGaussian && m.gauss_fit.has_tertiary) {
        std::snprintf(sub, sizeof(sub), "3-Arm: %+.0f/%+.0f/%+.0f",
                      m.gauss_fit.v_center_kms, m.gauss_fit.v2_center_kms, m.gauss_fit.v3_center_kms);
    } else if ((m.gauss_fit.method == LineAnalysisMethod::DoubleGaussian ||
                m.gauss_fit.method == LineAnalysisMethod::TripleGaussian) && m.gauss_fit.has_secondary) {
        std::snprintf(sub, sizeof(sub), "2-Arm: %+.1f / %+.1f", m.gauss_fit.v_center_kms, m.gauss_fit.v2_center_kms);
    } else if (m.gauss_fit.method == LineAnalysisMethod::VoigtProfile) {
        std::snprintf(sub, sizeof(sub), "Voigt eta:%.2f sig:%.1f", m.gauss_fit.voigt_eta, m.sigma_kms);
    } else if (m.gauss_fit.method == LineAnalysisMethod::GaussHermite) {
        std::snprintf(sub, sizeof(sub), "h3:%+.2f h4:%+.2f", m.gauss_fit.gh_h3, m.gauss_fit.gh_h4);
    } else if (m.gauss_fit.method == LineAnalysisMethod::SpectralMoments) {
        std::snprintf(sub, sizeof(sub), "M2:%.2f | M1:%+.1f", m.gauss_fit.moment2_sigma_kms, m.gauss_fit.moment1_kms);
    } else if (m.gauss_fit.method == LineAnalysisMethod::BusyFunction) {
        std::snprintf(sub, sizeof(sub), "w:%.1f c:%.4f", m.gauss_fit.busy_half_width_kms, m.gauss_fit.busy_trough_c);
    } else {
        std::snprintf(sub, sizeof(sub), "W20 %.1f | Tk %.0fK", m.w20_kms, m.doppler_temp_max_k);
    }
    kpi_card(4, "##KpiFwhm", "Line Width", val, "km/s", sub, ui_obs::palette::TextPrimary, [&]() {
        ImGui::PushTextWrapPos(ui_obs::dp(320.0f));
        ImGui::TextColored(ui_obs::palette::Pink, "Line Width (FWHM)");
        ImGui::TextColored(ui_obs::palette::TextMuted, "Full width at half maximum of the hydrogen line. Broader lines reflect gas turbulence, thermal motion, or overlapping spiral arms.");
        ImGui::Separator();
        ImGui::Text("Model FWHM:        %.2f km/s (sigma %.2f)", m.fwhm_kms, m.sigma_kms);
        ImGui::Text("W50 / W20:         %.2f / %.2f km/s", m.w50_kms, m.w20_kms);
        ImGui::Text("Equivalent Width:  %.2f km/s", m.equivalent_width_kms);
        ImGui::Text("Doppler T_k,max:   %.0f K", m.doppler_temp_max_k);
        ImGui::Text("Fit RMSE:          %.3f K | dBIC: %.1f", m.gauss_fit.rmse_k, m.gauss_fit.delta_bic);
        ImGui::PopTextWrapPos();
    });

    const bool has_tsys = (cfg.system_temp_k > 0.0);
    std::snprintf(val, sizeof(val), "%.2e", m.column_density_cm2);
    std::snprintf(sub, sizeof(sub), m.optical_depth_saturated ? "W %.0f | tau>=%.2f" : "W %.0f | tau %.3f",
                  m.integrated_flux_k_kms, m.peak_optical_depth);
    kpi_card(5, "##KpiNhi", "Column Density", val, "cm^-2", sub,
             has_tsys ? ui_obs::palette::TextPrimary : ui_obs::palette::TextMuted, [&]() {
        ImGui::PushTextWrapPos(ui_obs::dp(330.0f));
        ImGui::TextColored(ui_obs::palette::Emerald, "Neutral Hydrogen Column Density (N_HI)");
        ImGui::TextColored(ui_obs::palette::TextMuted, "Estimated neutral hydrogen column density along the line of sight (atoms per square centimeter), accounting for continuum background T_bg = %.2f K.", cfg.background_temp_k);
        ImGui::Separator();
        ImGui::Text("N_HI (thin):   %.3e +/- %.2e cm^-2", m.column_density_cm2, m.column_density_err_cm2);
        if (m.optical_depth_saturated) {
            ImGui::TextColored(ui_obs::palette::Amber, "N_HI (thick):  >= %.3e cm^-2 (lower bound - saturated)", m.column_density_thick_cm2);
            ImGui::TextColored(ui_obs::palette::Amber, "Peak tau_max:  >= %.4f (T_s=%.0f K, T_bg=%.2f K)",
                               m.peak_optical_depth, cfg.spin_temp_k, cfg.background_temp_k);
        } else {
            ImGui::Text("N_HI (thick):  %.3e cm^-2 (T_s=%.0f K, T_bg=%.2f K)",
                        m.column_density_thick_cm2, cfg.spin_temp_k, cfg.background_temp_k);
            ImGui::Text("Peak tau_max:  %.4f", m.peak_optical_depth);
        }
        ImGui::Text("Int. Flux W:   %.2f +/- %.2f K*km/s", m.integrated_flux_k_kms, m.integrated_flux_err_k_kms);
        ImGui::Text("Assumed T_sys: %.1f K", cfg.system_temp_k);
        ImGui::PopTextWrapPos();
    });

    ImGui::EndTable();
    ImGui::PopStyleVar();
}

void UiAnalyzePanel::render_tab_calibrated_spectrum(const std::shared_ptr<const AnalysisSnapshot>& snap) {
    render_calibrated_spectrum_plot(snap, ImGui::GetContentRegionAvail(), false, "##CalSpecHit", zoom_cal_spec_);
}

void UiAnalyzePanel::render_calibrated_spectrum_plot(const std::shared_ptr<const AnalysisSnapshot>& snap,
                                                     ImVec2 avail, bool compact,
                                                     const char* hit_id, ui_obs::PlotZoomState& zoom) {
    if (avail.x < ui_obs::dp(80.0f) || avail.y < ui_obs::dp(60.0f) || snap->vel_kms.size() < 2) return;

    const size_t n = snap->vel_kms.size();
    const size_t left_edge = (snap->effective_edge_left_bins > 0)
        ? std::min(n / 4, static_cast<size_t>(snap->effective_edge_left_bins))
        : std::min(n / 4, static_cast<size_t>(n * std::clamp(snap->config_used.passband_edge_fraction, 0.0, 0.45)));
    const size_t right_edge = (snap->effective_edge_right_bins > 0)
        ? std::min(n / 4, static_cast<size_t>(snap->effective_edge_right_bins))
        : left_edge;

    const double v_a = snap->vel_kms[left_edge];
    const double v_b = snap->vel_kms[n - 1 - right_edge];
    const double v_lo_valid = std::min(v_a, v_b);
    const double v_hi_valid = std::max(v_a, v_b);
    const double v_lo_full = std::min(snap->vel_kms.front(), snap->vel_kms.back());
    const double v_hi_full = std::max(snap->vel_kms.front(), snap->vel_kms.back());
    const double crop_lo = std::max(v_lo_valid, -200.0);
    const double crop_hi = std::min(v_hi_valid,  200.0);
    const bool can_crop_hi = (v_hi_valid - v_lo_valid > 400.0) && (crop_hi - crop_lo > 20.0);
    const double def_xmin = can_crop_hi ? crop_lo : v_lo_valid;
    const double def_xmax = can_crop_hi ? crop_hi : v_hi_valid;

    const double x_min = zoom.x_active ? zoom.x_min : def_xmin;
    const double x_max = zoom.x_active ? zoom.x_max : def_xmax;

    // Auto-fit Y to VISIBLE [x_min, x_max] when !zoom.y_manual
    const auto& gfit = snap->metrics.gauss_fit;
    double auto_ymin = 1e9, auto_ymax = -1e9;
    for (size_t i = 0; i < n && i < snap->calibrated_k.size(); ++i) {
        const double v = snap->vel_kms[i];
        if (v < x_min || v > x_max) continue;
        const double y = snap->calibrated_k[i];
        if (std::isfinite(y)) {
            auto_ymin = std::min(auto_ymin, y);
            auto_ymax = std::max(auto_ymax, y);
        }
        if (gfit.success && i < gfit.fitted_curve.size() && std::isfinite(gfit.fitted_curve[i])) {
            auto_ymin = std::min(auto_ymin, gfit.fitted_curve[i]);
            auto_ymax = std::max(auto_ymax, gfit.fitted_curve[i]);
        }
    }
    if (auto_ymin >= auto_ymax) { auto_ymin = -5.0; auto_ymax = 15.0; }
    const double pad = std::max(0.5, (auto_ymax - auto_ymin) * 0.14);
    auto_ymin -= pad;
    auto_ymax += pad;

    const double ymin = zoom.y_manual ? zoom.y_min : auto_ymin;
    const double ymax = zoom.y_manual ? zoom.y_max : auto_ymax;

    const ImVec2 origin = ImGui::GetCursorScreenPos();
    ImDrawList* dl = ImGui::GetWindowDrawList();

    ui_obs::PlotMargin m;
    if (compact) {
        m.left = ui_obs::dp(54.0f); m.right = ui_obs::dp(16.0f);
        m.top  = ui_obs::dp(22.0f); m.bottom = ui_obs::dp(28.0f);
    } else {
        m.left = ui_obs::dp(72.0f); m.right = ui_obs::dp(22.0f);
        m.top  = ui_obs::dp(42.0f); m.bottom = ui_obs::dp(38.0f);
    }

    auto vp = ui_obs::PlotViewport2D::create(origin, avail, x_min, x_max, ymin, ymax, m);
    vp.draw_background_and_grid(dl, compact ? 5 : 7, compact ? 4 : 5, "%.0f", "%.1f",
                                compact ? "v_topo (km/s)" : "Topocentric Radial Velocity v_topo (km/s)",
                                "T_A (K)", fonts_.mono);

    if (!compact) {
        const double f_top_left  = HYDROGEN_REST_FREQ_MHZ * (1.0 - x_min / SPEED_OF_LIGHT_KMS);
        const double f_top_right = HYDROGEN_REST_FREQ_MHZ * (1.0 - x_max / SPEED_OF_LIGHT_KMS);
        vp.draw_top_axis(dl, f_top_left, f_top_right, 7, "%.3f", "Sky Frequency (MHz)", fonts_.mono);
    }

    // 1. Reference 0 K line & 0 km/s rest-frame marker
    dl->PushClipRect(vp.plot_min, vp.plot_max, true);
    if (ymin < 0.0 && ymax > 0.0) {
        const float zy = vp.map_y(0.0);
        dl->AddLine(ImVec2(vp.plot_min.x, zy), ImVec2(vp.plot_max.x, zy),
                    ui_obs::palette::U32(ui_obs::palette::TextDim, 0.78f), 1.0f);
    }
    if (0.0 >= x_min && 0.0 <= x_max) {
        const float zx = vp.map_x(0.0);
        ui_obs::widgets::draw_dashed_vline(dl, zx, vp.plot_min.y, vp.plot_max.y,
                                           ui_obs::palette::U32(ui_obs::palette::Amber, 0.65f), 1.2f);
    }

    auto vel_at = [&](size_t i) { return snap->vel_kms[i]; };
    auto ta_at  = [&](size_t i) { return snap->calibrated_k[i]; };

    // 2. +T_A gradient glow fill
    vp.draw_area_fill_above_ref(dl, n, vel_at, ta_at, 0.0,
                                ui_obs::palette::Cyan, 0.02f, 0.34f, fill_scratch_);

    // 3. Main calibrated spectrum trace
    vp.draw_decimated_xy(dl, n, vel_at, ta_at,
                         ui_obs::palette::U32(ui_obs::palette::Cyan), ui_obs::dp(1.6f), trace_scratch_);

    // 4. Line profile fit overlay + multi-component curves + FWHM half-max bracket
    if (gfit.success && gfit.fitted_curve.size() == n) {
        if ((gfit.method == LineAnalysisMethod::DoubleGaussian ||
             gfit.method == LineAnalysisMethod::TripleGaussian) &&
            gfit.has_secondary &&
            gfit.component1_curve.size() == n && gfit.component2_curve.size() == n) {
            vp.draw_decimated_xy(dl, n, vel_at,
                                 [&](size_t i) { return gfit.component1_curve[i]; },
                                 ui_obs::palette::U32(ui_obs::palette::Orange, 0.80f), ui_obs::dp(1.3f), trace_scratch_);
            vp.draw_decimated_xy(dl, n, vel_at,
                                 [&](size_t i) { return gfit.component2_curve[i]; },
                                 ui_obs::palette::U32(ui_obs::palette::Purple, 0.85f), ui_obs::dp(1.3f), trace_scratch_);
            if (gfit.has_tertiary && gfit.component3_curve.size() == n) {
                vp.draw_decimated_xy(dl, n, vel_at,
                                     [&](size_t i) { return gfit.component3_curve[i]; },
                                     ui_obs::palette::U32(ui_obs::palette::Emerald, 0.85f), ui_obs::dp(1.3f), trace_scratch_);
            }
        }

        vp.draw_decimated_xy(dl, n, vel_at,
                             [&](size_t i) { return gfit.fitted_curve[i]; },
                             ui_obs::palette::U32(ui_obs::palette::Pink), ui_obs::dp(1.8f), trace_scratch_);

        if (gfit.fwhm_kms > 0.0 && gfit.amplitude_k > 0.0) {
            const bool has_exact_bracket = (gfit.fwhm_right_kms > gfit.fwhm_left_kms && gfit.fwhm_half_temp_k > 0.0);
            const float hy = vp.map_y(has_exact_bracket ? gfit.fwhm_half_temp_k : (0.5 * gfit.amplitude_k));
            const float x_l = vp.map_x(has_exact_bracket ? gfit.fwhm_left_kms : (gfit.v_center_kms - 0.5 * gfit.fwhm_kms));
            const float x_r = vp.map_x(has_exact_bracket ? gfit.fwhm_right_kms : (gfit.v_center_kms + 0.5 * gfit.fwhm_kms));
            if (std::isfinite(hy) && std::isfinite(x_l) && std::isfinite(x_r)) {
                const ImU32 brk_col = ui_obs::palette::U32(ui_obs::palette::Pink, 0.80f);
                ui_obs::widgets::draw_dashed_hline(dl, std::min(x_l, x_r), std::max(x_l, x_r), hy, brk_col, 1.3f, 4.0f, 3.0f);
                dl->AddLine(ImVec2(x_l, hy - ui_obs::dp(4.0f)), ImVec2(x_l, hy + ui_obs::dp(4.0f)), brk_col, 1.3f);
                dl->AddLine(ImVec2(x_r, hy - ui_obs::dp(4.0f)), ImVec2(x_r, hy + ui_obs::dp(4.0f)), brk_col, 1.3f);
            }
        }
    }

    // 5. Peak marker drop-line & dot
    const double pk_v = snap->metrics.peak_vel_kms;
    const double pk_t = snap->metrics.peak_temp_k;
    if (pk_v >= x_min && pk_v <= x_max && pk_t >= ymin && pk_t <= ymax) {
        const float px = vp.map_x(pk_v);
        const float py = vp.map_y(pk_t);
        const float py0 = std::clamp(vp.map_y(0.0), vp.plot_min.y, vp.plot_max.y);
        if (py0 > py) {
            ui_obs::widgets::draw_dashed_vline(dl, px, py, py0, ui_obs::palette::U32(ui_obs::palette::Red, 0.50f), 1.0f);
        }
        dl->AddCircleFilled(ImVec2(px, py), ui_obs::dp(3.8f), ui_obs::palette::U32(ui_obs::palette::Red), 16);
        dl->AddCircle(ImVec2(px, py), ui_obs::dp(4.2f), IM_COL32(255, 255, 255, 220), 16, 1.1f);
    }
    dl->PopClipRect();

    // 6. Unified Interactive Zoom/Pan/Box-Zoom/Toolbar (submitted BEFORE Fit Card so AllowOverlap & toolbar rect are exact)
    const double hi_center_v = (snap->metrics.is_detected && std::abs(pk_v) < 150.0) ? pk_v : 0.0;
    ui_obs::PlotInteractConfig icfg;
    icfg.def_xmin = def_xmin;
    icfg.def_xmax = def_xmax;
    icfg.def_ymin = auto_ymin;
    icfg.def_ymax = auto_ymax;
    icfg.bound_xmin = v_lo_full;
    icfg.bound_xmax = v_hi_full;
    icfg.clamp_x = true;
    icfg.clamp_y = false;
    icfg.allow_y_zoom = true;
    icfg.x_unit = "km/s";
    icfg.y_unit = "K";
    icfg.hi_xmin = std::max(v_lo_full, hi_center_v - 80.0);
    icfg.hi_xmax = std::min(v_hi_full, hi_center_v + 80.0);
    icfg.has_hi_focus = (icfg.hi_xmax > icfg.hi_xmin + 1.0);
    icfg.show_full_btn = true;
    icfg.is_compact = compact;

    const auto ires = ui_obs::handle_plot_interaction(
        hit_id, origin, avail, vp.plot_min, vp.plot_max,
        icfg, zoom, dl, fonts_.semibold, fonts_.mono,
        [&]() {
            if (!compact) {
                ImGui::MenuItem("Collapse Fit Summary", nullptr, &ui_collapse_fit_card_);
            } else {
                ImGui::MenuItem("Link Overview X-Zoom", nullptr, &ui_link_dashboard_x_);
            }
        },
        true);

    // 7. Smart Fit Summary Card with clickable [-]/[+] toggle & exact toolbar collision avoidance
    bool over_fit_card_ctl = false;
    if (!compact && vp.plot_w > ui_obs::dp(340.0f) && vp.plot_h > ui_obs::dp(180.0f)) {
        const float cw = ui_obs::dp(250.0f);
        const float ch = ui_collapse_fit_card_ ? ui_obs::dp(24.0f) : ui_obs::dp(130.0f);
        const bool peak_on_left = (pk_v < 0.5 * (x_min + x_max));
        const float cx = peak_on_left ? (vp.plot_max.x - cw - ui_obs::dp(10.0f)) : (vp.plot_min.x + ui_obs::dp(10.0f));
        const bool has_tb = (ires.toolbar_max.x > ires.toolbar_min.x && ires.toolbar_max.y > ires.toolbar_min.y);
        const bool overlaps_tb_x = has_tb &&
            (cx + cw >= ires.toolbar_min.x - ui_obs::dp(6.0f)) &&
            (cx <= ires.toolbar_max.x + ui_obs::dp(6.0f));
        const float cy = overlaps_tb_x
            ? std::max(vp.plot_min.y + ui_obs::dp(36.0f), ires.toolbar_max.y + ui_obs::dp(6.0f))
            : (vp.plot_min.y + ui_obs::dp(10.0f));
        const ImVec2 cmin(cx, cy), cmax(cx + cw, cy + ch);

        dl->PushClipRect(vp.plot_min, vp.plot_max, true);
        dl->AddRectFilled(cmin, cmax, ui_obs::palette::CardBg32, ui_obs::dp(4.0f));
        dl->AddRect(cmin, cmax, ui_obs::palette::PlotBorder32, ui_obs::dp(4.0f), 1.0f, ImDrawFlags_None);
        const ImVec4 title_col = gfit.success ? ui_obs::palette::Pink : ui_obs::palette::Cyan;

        const char* card_hdr = "Peak Estimate";
        if (gfit.success) {
            switch (gfit.method) {
                case LineAnalysisMethod::DoubleGaussian:  card_hdr = "Double Gaussian Fit"; break;
                case LineAnalysisMethod::TripleGaussian:  card_hdr = "Triple Gaussian Fit"; break;
                case LineAnalysisMethod::VoigtProfile:    card_hdr = "Voigt Profile Fit"; break;
                case LineAnalysisMethod::GaussHermite:    card_hdr = "Gauss-Hermite Fit"; break;
                case LineAnalysisMethod::SpectralMoments: card_hdr = "Spectral Moments"; break;
                case LineAnalysisMethod::BusyFunction:    card_hdr = "Busy Function Fit"; break;
                default:                                  card_hdr = "Gaussian Line Fit"; break;
            }
        }

        // Clickable [-]/[+] toggle in far top-right of Fit Card header (and full collapsed bar click-to-expand)
        const float tog_w = ui_obs::dp(18.0f);
        const float tog_h = ui_obs::dp(15.0f);
        const ImVec2 tmin(cmax.x - tog_w - ui_obs::dp(6.0f), cmin.y + ui_obs::dp(4.5f));
        const ImVec2 tmax(tmin.x + tog_w, tmin.y + tog_h);

        bool fit_clicked = false;
        bool tog_hov = false;
        if (ui_collapse_fit_card_) {
            ImGui::SetCursorScreenPos(cmin);
            fit_clicked = ImGui::InvisibleButton("##FitCardExpandHdr", ImVec2(cw, ch));
            tog_hov = ImGui::IsItemHovered();
        } else {
            ImGui::SetCursorScreenPos(tmin);
            fit_clicked = ImGui::InvisibleButton("##FitCardToggle", ImVec2(tog_w, tog_h));
            tog_hov = ImGui::IsItemHovered();
        }
        if (tog_hov) {
            over_fit_card_ctl = true;
            ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
            set_wrapped_tooltip(ui_collapse_fit_card_ ? "Expand fit summary card." : "Collapse fit summary card.");
        }
        if (fit_clicked) {
            ui_collapse_fit_card_ = !ui_collapse_fit_card_;
            zoom.drag_mode = 0;
            zoom.box_dragging = false;
        }

        // Draw [-] / [+] toggle glyph
        dl->AddRectFilled(tmin, tmax,
                          ui_obs::palette::U32(tog_hov ? ui_obs::palette::SurfaceHover : ui_obs::palette::BgWell, 0.90f),
                          ui_obs::dp(3.0f), ImDrawFlags_RoundAll);
        dl->AddRect(tmin, tmax,
                    ui_obs::palette::U32(tog_hov ? ui_obs::palette::Border : ui_obs::palette::BorderSubtle),
                    ui_obs::dp(3.0f), 1.0f, ImDrawFlags_RoundAll);
        {
            const char* tog_lbl = ui_collapse_fit_card_ ? "+" : "-";
            ui_obs::ScopedFont tf(fonts_.mono, 11.5f);
            const ImVec2 tsz = ImGui::CalcTextSize(tog_lbl);
            dl->AddText(ImVec2(std::floor(tmin.x + (tog_w - tsz.x) * 0.5f),
                               std::floor(tmin.y + (tog_h - tsz.y) * 0.5f - 0.5f)),
                        ui_obs::palette::U32(tog_hov ? ui_obs::palette::TextPrimary : ui_obs::palette::TextMuted),
                        tog_lbl);
        }

        // 6-gate verdict micro-badge placed cleanly left of toggle button (aligned with KPI strip)
        const bool is_det = snap->metrics.is_detected;
        const bool is_weak = (!is_det && (snap->metrics.snr_matched >= 3.0 || snap->metrics.snr >= 3.0));
        float badge_left = tmin.x - ui_obs::dp(5.0f);
        {
            const char* gate_txt = is_det ? "Detected" : (is_weak ? "Weak signal" : "No signal");
            const ImVec4 gate_col = is_det ? ui_obs::palette::Emerald
                                  : (is_weak ? ui_obs::palette::Amber : ui_obs::palette::Red);
            ui_obs::ScopedFont bf(fonts_.semibold, 9.5f);
            const ImVec2 gsz = ImGui::CalcTextSize(gate_txt);
            const float gw = gsz.x + ui_obs::dp(8.0f);
            const float gh = ui_obs::dp(14.0f);
            const ImVec2 gmin(tmin.x - gw - ui_obs::dp(5.0f), cmin.y + ui_obs::dp(5.0f));
            const ImVec2 gmax(gmin.x + gw, gmin.y + gh);
            badge_left = gmin.x - ui_obs::dp(6.0f);
            dl->AddRectFilled(gmin, gmax, ui_obs::palette::U32(gate_col, 0.18f), ui_obs::dp(3.0f));
            dl->AddRect(gmin, gmax, ui_obs::palette::U32(gate_col, 0.60f), ui_obs::dp(3.0f), 1.0f, ImDrawFlags_RoundAll);
            dl->AddText(ImVec2(gmin.x + ui_obs::dp(4.0f), gmin.y + (gh - gsz.y) * 0.5f),
                        ui_obs::palette::U32(gate_col), gate_txt);
        }

        {
            ui_obs::ScopedFont hf(fonts_.semibold, 11.0f);
            const float hx0 = cmin.x + ui_obs::dp(10.0f);
            dl->PushClipRect(ImVec2(hx0, cmin.y), ImVec2(std::max(hx0, badge_left), cmin.y + ui_obs::dp(24.0f)), true);
            dl->AddText(ImVec2(hx0, cmin.y + ui_obs::dp(6.0f)),
                        ui_obs::palette::U32(title_col), card_hdr);
            dl->PopClipRect();
        }

        if (!ui_collapse_fit_card_) {
            char v1[32], v2[32], v3[32], v4[40], v5[32], v6[32];
            const char* k6 = "RMSE";
            std::snprintf(v1, sizeof(v1), "%.2f K", gfit.success ? gfit.amplitude_k : snap->metrics.peak_temp_k);
            std::snprintf(v2, sizeof(v2), "%+.2f km/s", gfit.success ? gfit.v_center_kms : snap->metrics.peak_vel_kms);
            std::snprintf(v3, sizeof(v3), "%.2f km/s", snap->metrics.fwhm_kms);
            if (gfit.success && std::isfinite(gfit.delta_bic)) {
                std::snprintf(v4, sizeof(v4), "%.1f sig (BIC%+.0f)", snap->metrics.snr, gfit.delta_bic);
            } else {
                std::snprintf(v4, sizeof(v4), "%.2f sig", snap->metrics.snr);
            }
            std::snprintf(v5, sizeof(v5), "%.2e", snap->metrics.column_density_cm2);
            if (!gfit.success) {
                k6 = "W50/20";
                std::snprintf(v6, sizeof(v6), "%.1f / %.1f", snap->metrics.w50_kms, snap->metrics.w20_kms);
            } else if (gfit.method == LineAnalysisMethod::TripleGaussian && gfit.has_tertiary) {
                k6 = "Arm2/3";
                std::snprintf(v6, sizeof(v6), "%+.1f / %+.1f", gfit.v2_center_kms, gfit.v3_center_kms);
            } else if ((gfit.method == LineAnalysisMethod::DoubleGaussian ||
                        gfit.method == LineAnalysisMethod::TripleGaussian) && gfit.has_secondary) {
                k6 = "Arm 2";
                std::snprintf(v6, sizeof(v6), "%.1fK @ %+.1f", gfit.amp2_k, gfit.v2_center_kms);
            } else if (gfit.method == LineAnalysisMethod::VoigtProfile) {
                k6 = "Wings";
                std::snprintf(v6, sizeof(v6), "eta=%.2f g=%.1f", gfit.voigt_eta, gfit.lorentz_gamma_kms);
            } else if (gfit.method == LineAnalysisMethod::GaussHermite) {
                k6 = "h3/h4";
                std::snprintf(v6, sizeof(v6), "%+.2f / %+.2f", gfit.gh_h3, gfit.gh_h4);
            } else if (gfit.method == LineAnalysisMethod::SpectralMoments) {
                k6 = "M1/M2";
                std::snprintf(v6, sizeof(v6), "%+.1f / %.1f", gfit.moment1_kms, gfit.moment2_sigma_kms);
            } else if (gfit.method == LineAnalysisMethod::BusyFunction) {
                k6 = "Busy";
                std::snprintf(v6, sizeof(v6), "w=%.1f c=%.4f", gfit.busy_half_width_kms, gfit.busy_trough_c);
            } else {
                std::snprintf(v6, sizeof(v6), "%.3f K", gfit.rmse_k);
            }

            const ImVec4 snr_c = is_det ? ui_obs::palette::Emerald
                               : (is_weak ? ui_obs::palette::Amber : ui_obs::palette::Red);
            const struct { const char* k; const char* v; ImU32 c; } rows[6] = {
                {"Amp",    v1, ui_obs::palette::TextPrimary32},
                {"v_topo", v2, ui_obs::palette::TextPrimary32},
                {"FWHM",   v3, ui_obs::palette::TextPrimary32},
                {k6,       v6, ui_obs::palette::U32(ui_obs::palette::Orange)},
                {"SNR",    v4, ui_obs::palette::U32(snr_c)},
                {"N_HI",   v5, ui_obs::palette::TextPrimary32}
            };

            float ry = cmin.y + ui_obs::dp(25.0f);
            const float row_h = ui_obs::dp(16.0f);
            for (int r = 0; r < 6; ++r) {
                {
                    ui_obs::ScopedFont uf(fonts_.regular, 12.0f);
                    dl->AddText(ImVec2(cmin.x + ui_obs::dp(10.0f), ry), ui_obs::palette::TextMuted32, rows[r].k);
                }
                {
                    ui_obs::ScopedFont mf(fonts_.mono, 12.0f);
                    const ImVec2 vsz = ImGui::CalcTextSize(rows[r].v);
                    dl->AddText(ImVec2(cmax.x - ui_obs::dp(10.0f) - vsz.x, ry), rows[r].c, rows[r].v);
                }
                ry += row_h;
            }
        }
        dl->PopClipRect();
    }

    if (ires.hovered_plot && !ires.over_toolbar && !over_fit_card_ctl && !ires.box_active && !ires.context_open) {
        const ImVec2 mp = ImGui::GetIO().MousePos;
        ui_obs::widgets::draw_dashed_vline(dl, mp.x, vp.plot_min.y, vp.plot_max.y, ui_obs::palette::PlotCrosshair, 1.0f);
        ui_obs::widgets::draw_dashed_hline(dl, vp.plot_min.x, vp.plot_max.x, mp.y, ui_obs::palette::PlotCrosshair, 1.0f);

        const double vh = vp.unmap_x(mp.x);
        const size_t idx = find_nearest_index(snap->vel_kms, vh);
        const double v_bin = snap->vel_kms[idx];
        const double ta_bin = snap->calibrated_k[idx];
        const double fh = HYDROGEN_REST_FREQ_MHZ * (1.0 - v_bin / SPEED_OF_LIGHT_KMS);

        char b_vel[32], b_freq[32], b_ta[32], b_fit[32];
        std::snprintf(b_vel,  sizeof(b_vel),  "%+.2f km/s", v_bin);
        std::snprintf(b_freq, sizeof(b_freq), "%.4f MHz",  fh);
        std::snprintf(b_ta,   sizeof(b_ta),   "%.2f K",    ta_bin);

        ui_obs::widgets::TelemetryRow rows[4] = {
            {"v_topo", b_vel,  ui_obs::palette::TextPrimary32},
            {"Freq",   b_freq, ui_obs::palette::U32(ui_obs::palette::Cyan)},
            {"T_A",    b_ta,   ui_obs::palette::U32(ui_obs::palette::Emerald)},
            {"Fit",    b_fit,  ui_obs::palette::U32(ui_obs::palette::Pink)}
        };
        int num_rows = 3;
        if (gfit.success && gfit.fitted_curve.size() == n) {
            std::snprintf(b_fit, sizeof(b_fit), "%.2f K", gfit.fitted_curve[idx]);
            num_rows = 4;
        }
        ui_obs::widgets::draw_crosshair_card(dl, mp, vp.plot_min, vp.plot_max,
                                             "Hydrogen Spectrum", ui_obs::palette::U32(ui_obs::palette::Cyan),
                                             rows, num_rows, fonts_.regular, fonts_.mono);
    }
}

void UiAnalyzePanel::render_tab_raw_and_baseline(const std::shared_ptr<const AnalysisSnapshot>& snap) {
    render_raw_baseline_plot(snap, ImGui::GetContentRegionAvail(), false, "##RawBaseHit", zoom_raw_top_, &zoom_raw_bot_);
}

void UiAnalyzePanel::render_raw_baseline_plot(const std::shared_ptr<const AnalysisSnapshot>& snap,
                                              ImVec2 avail, bool compact,
                                              const char* hit_id,
                                              ui_obs::PlotZoomState& zoom_top,
                                              ui_obs::PlotZoomState* zoom_bot) {
    if (avail.x < ui_obs::dp(80.0f) || avail.y < ui_obs::dp(60.0f) || snap->freq_mhz.size() < 2) return;

    const size_t n = snap->freq_mhz.size();
    const double f_min_full = snap->freq_mhz.front();
    const double f_max_full = snap->freq_mhz.back();
    const double x_min = zoom_top.x_active ? zoom_top.x_min : f_min_full;
    const double x_max = zoom_top.x_active ? zoom_top.x_max : f_max_full;

    size_t i_lo = find_nearest_index(snap->freq_mhz, x_min);
    size_t i_hi = find_nearest_index(snap->freq_mhz, x_max);
    if (i_lo > i_hi) std::swap(i_lo, i_hi);
    if (i_hi <= i_lo) { i_lo = 0; i_hi = n - 1; }

    double y1_min = 1e9, y1_max = -1e9;
    double y2_min = 1e9, y2_max = -1e9;
    const bool has_base = (snap->baseline_db.size() == n);
    const bool has_res  = (snap->residual_db.size() == n);
    for (size_t i = i_lo; i <= i_hi; ++i) {
        const double r = snap->raw_db[i];
        y1_min = std::min(y1_min, r);
        y1_max = std::max(y1_max, r);
        if (has_base) {
            const double b = snap->baseline_db[i];
            y1_min = std::min(y1_min, b);
            y1_max = std::max(y1_max, b);
            const double d = has_res ? snap->residual_db[i] : (r - b);
            y2_min = std::min(y2_min, d);
            y2_max = std::max(y2_max, d);
        }
    }
    if (y1_min >= y1_max) { y1_min = -80.0; y1_max = 0.0; }
    const double y1_pad = std::max(0.5, (y1_max - y1_min) * 0.10);
    const double def_y1_min = y1_min - y1_pad;
    const double def_y1_max = y1_max + y1_pad;

    if (y2_min >= y2_max) { y2_min = -0.5; y2_max = 0.8; }
    else {
        const double y2_pad = std::max(0.10, (y2_max - y2_min) * 0.14);
        y2_min = std::min(y2_min - y2_pad, -0.25);
        y2_max = std::max(y2_max + y2_pad,  0.35);
    }
    const double def_y2_min = y2_min;
    const double def_y2_max = y2_max;

    const double plot_y1_min = zoom_top.y_manual ? zoom_top.y_min : def_y1_min;
    const double plot_y1_max = zoom_top.y_manual ? zoom_top.y_max : def_y1_max;
    const double plot_y2_min = (zoom_bot && zoom_bot->y_manual) ? zoom_bot->y_min : def_y2_min;
    const double plot_y2_max = (zoom_bot && zoom_bot->y_manual) ? zoom_bot->y_max : def_y2_max;

    const ImVec2 origin = ImGui::GetCursorScreenPos();
    ImDrawList* dl = ImGui::GetWindowDrawList();

    const bool has_hi_in_band = (HYDROGEN_REST_FREQ_MHZ >= f_min_full && HYDROGEN_REST_FREQ_MHZ <= f_max_full);
    const double hi_hw = snap->config_used.hi_protection_half_width_khz * 1e-3;
    const double hi_focus_hw = std::max(0.35, hi_hw * 2.2);
    const bool has_eff_hi_mask = (snap->effective_hi_mask.size() == n);

    // Effective skirt edges from BaselineFitter (fallback to passband_edge_fraction)
    const size_t left_bins = (snap->effective_edge_left_bins > 0)
        ? std::min(n / 2, static_cast<size_t>(snap->effective_edge_left_bins))
        : static_cast<size_t>(n * std::clamp(snap->config_used.passband_edge_fraction, 0.0, 0.25));
    const size_t right_bins = (snap->effective_edge_right_bins > 0)
        ? std::min(n / 2, static_cast<size_t>(snap->effective_edge_right_bins))
        : left_bins;
    const double skirt_l_mhz = (left_bins > 0 && left_bins < n) ? snap->freq_mhz[left_bins] : f_min_full;
    const double skirt_r_mhz = (right_bins > 0 && right_bins < n) ? snap->freq_mhz[n - 1 - right_bins] : f_max_full;

    auto draw_passband_overlays = [&](const ui_obs::PlotViewport2D& vp, bool draw_skirt_label, bool avoid_top_left_legend) {
        dl->PushClipRect(vp.plot_min, vp.plot_max, true);
        const ImU32 skirt_col = ui_obs::palette::U32(ui_obs::palette::TextDim, 0.12f);
        if (skirt_l_mhz > x_min && left_bins > 0) {
            const float xr = std::min(vp.plot_max.x, vp.map_x(skirt_l_mhz));
            dl->AddRectFilled(vp.plot_min, ImVec2(xr, vp.plot_max.y), skirt_col);
            dl->AddLineV(xr, vp.plot_min.y, vp.plot_max.y, ui_obs::palette::U32(ui_obs::palette::TextDim, 0.35f), 1.0f);
            if (draw_skirt_label && (xr - vp.plot_min.x) > ui_obs::dp(64.0f)) {
                ui_obs::ScopedFont mf(fonts_.semibold, 10.5f);
                const float lbl_y = avoid_top_left_legend ? (vp.plot_min.y + ui_obs::dp(34.0f)) : (vp.plot_min.y + ui_obs::dp(6.0f));
                dl->AddText(ImVec2(vp.plot_min.x + ui_obs::dp(6.0f), lbl_y),
                            ui_obs::palette::TextMuted32, "Filter Skirt");
            }
        }
        if (skirt_r_mhz < x_max && right_bins > 0) {
            const float xl = std::max(vp.plot_min.x, vp.map_x(skirt_r_mhz));
            dl->AddRectFilled(ImVec2(xl, vp.plot_min.y), vp.plot_max, skirt_col);
            dl->AddLineV(xl, vp.plot_min.y, vp.plot_max.y, ui_obs::palette::U32(ui_obs::palette::TextDim, 0.35f), 1.0f);
        }

        // Data-driven H I protection band shading using snap->effective_hi_mask (falls back to static window if empty)
        const double hi_mhz = HYDROGEN_REST_FREQ_MHZ;
        if (has_eff_hi_mask) {
            const double bin_half = (n > 1) ? (0.5 * std::abs(f_max_full - f_min_full) / static_cast<double>(n - 1)) : 0.0;
            size_t idx = 0;
            while (idx < n) {
                if (snap->effective_hi_mask[idx] == 0) {
                    ++idx;
                    continue;
                }
                const size_t run_start = idx;
                while (idx + 1 < n && snap->effective_hi_mask[idx + 1] != 0) ++idx;
                const size_t run_end = idx;
                ++idx;

                const double f_a = std::min(snap->freq_mhz[run_start], snap->freq_mhz[run_end]) - bin_half;
                const double f_b = std::max(snap->freq_mhz[run_start], snap->freq_mhz[run_end]) + bin_half;
                if (f_b >= x_min && f_a <= x_max) {
                    const float x0 = std::clamp(vp.map_x(f_a), vp.plot_min.x, vp.plot_max.x);
                    const float x1 = std::clamp(vp.map_x(f_b), vp.plot_min.x, vp.plot_max.x);
                    if (x1 > x0 + 0.5f) {
                        dl->AddRectFilled(ImVec2(x0, vp.plot_min.y), ImVec2(x1, vp.plot_max.y),
                                          ui_obs::palette::U32(ui_obs::palette::Amber, 0.09f));
                        dl->AddLineV(x0, vp.plot_min.y, vp.plot_max.y, ui_obs::palette::U32(ui_obs::palette::Amber, 0.28f), 1.0f);
                        dl->AddLineV(x1, vp.plot_min.y, vp.plot_max.y, ui_obs::palette::U32(ui_obs::palette::Amber, 0.28f), 1.0f);
                    }
                }
            }
        } else if (hi_mhz + hi_hw >= x_min && hi_mhz - hi_hw <= x_max) {
            const float x0 = std::clamp(vp.map_x(hi_mhz - hi_hw), vp.plot_min.x, vp.plot_max.x);
            const float x1 = std::clamp(vp.map_x(hi_mhz + hi_hw), vp.plot_min.x, vp.plot_max.x);
            dl->AddRectFilled(ImVec2(x0, vp.plot_min.y), ImVec2(x1, vp.plot_max.y),
                              ui_obs::palette::U32(ui_obs::palette::Amber, 0.08f));
        }
        if (hi_mhz >= x_min && hi_mhz <= x_max) {
            const float hx = vp.map_x(hi_mhz);
            ui_obs::widgets::draw_dashed_vline(dl, hx, vp.plot_min.y, vp.plot_max.y,
                                               ui_obs::palette::U32(ui_obs::palette::Amber, 0.72f), 1.2f);
        }

        const double lo_mhz = snap->config_used.center_freq_hz / 1e6;
        const double dc_half_mhz = std::max(0.0, snap->config_used.dc_clear_hz * 0.5e-6);
        if (dc_half_mhz > 0.0 && lo_mhz + dc_half_mhz >= x_min && lo_mhz - dc_half_mhz <= x_max) {
            const float dx0 = std::clamp(vp.map_x(lo_mhz - dc_half_mhz), vp.plot_min.x, vp.plot_max.x);
            const float dx1 = std::clamp(vp.map_x(lo_mhz + dc_half_mhz), vp.plot_min.x, vp.plot_max.x);
            if (dx1 > dx0 + 1.0f) {
                dl->AddRectFilled(ImVec2(dx0, vp.plot_min.y), ImVec2(dx1, vp.plot_max.y),
                                  ui_obs::palette::U32(ui_obs::palette::Red, 0.10f));
            }
        }
        if (lo_mhz >= x_min && lo_mhz <= x_max) {
            const float lox = vp.map_x(lo_mhz);
            ui_obs::widgets::draw_dashed_vline(dl, lox, vp.plot_min.y, vp.plot_max.y,
                                               ui_obs::palette::U32(ui_obs::palette::Red, 0.55f), 1.0f);
        }
        dl->PopClipRect();
    };

    if (compact) {
        ui_obs::PlotMargin m{ui_obs::dp(54.0f), ui_obs::dp(16.0f), ui_obs::dp(22.0f), ui_obs::dp(28.0f)};
        auto vp = ui_obs::PlotViewport2D::create(origin, avail, x_min, x_max, plot_y1_min, plot_y1_max, m);
        vp.draw_background_and_grid(dl, 5, 4, "%.2f", "%.1f", "Frequency (MHz)", "dB", fonts_.mono);
        draw_passband_overlays(vp, false, false);

        vp.draw_decimated_trace(dl, n, f_min_full, f_max_full,
                                [&](size_t i) { return snap->raw_db[i]; },
                                ui_obs::palette::U32(ui_obs::palette::Cyan), ui_obs::dp(1.5f), trace_scratch_);
        if (has_base) {
            vp.draw_decimated_trace(dl, n, f_min_full, f_max_full,
                                    [&](size_t i) { return snap->baseline_db[i]; },
                                    ui_obs::palette::U32(ui_obs::palette::Orange), ui_obs::dp(2.0f), trace_scratch_);
        }

        ui_obs::PlotInteractConfig icfg;
        icfg.def_xmin = icfg.bound_xmin = f_min_full;
        icfg.def_xmax = icfg.bound_xmax = f_max_full;
        icfg.def_ymin = def_y1_min;
        icfg.def_ymax = def_y1_max;
        icfg.clamp_x = true;
        icfg.clamp_y = false;
        icfg.x_unit = "MHz";
        icfg.y_unit = "dB";
        icfg.has_hi_focus = has_hi_in_band;
        icfg.hi_xmin = std::max(f_min_full, HYDROGEN_REST_FREQ_MHZ - hi_focus_hw);
        icfg.hi_xmax = std::min(f_max_full, HYDROGEN_REST_FREQ_MHZ + hi_focus_hw);
        icfg.show_full_btn = false;
        icfg.is_compact = true;

        const auto ires = ui_obs::handle_plot_interaction(
            hit_id, origin, avail, vp.plot_min, vp.plot_max,
            icfg, zoom_top, dl, fonts_.semibold, fonts_.mono,
            [&]() {
                ImGui::MenuItem("Link Overview X-Zoom", nullptr, &ui_link_dashboard_x_);
            },
            true);

        if (ires.hovered_plot && !ires.over_toolbar && !ires.box_active && !ires.context_open) {
            const ImVec2 mp = ImGui::GetIO().MousePos;
            ui_obs::widgets::draw_dashed_vline(dl, mp.x, vp.plot_min.y, vp.plot_max.y, ui_obs::palette::PlotCrosshair, 1.0f);
            ui_obs::widgets::draw_dashed_hline(dl, vp.plot_min.x, vp.plot_max.x, mp.y, ui_obs::palette::PlotCrosshair, 1.0f);
            const size_t idx = find_nearest_index(snap->freq_mhz, vp.unmap_x(mp.x));
            char b_f[32], b_r[32], b_b[32], b_d[32];
            std::snprintf(b_f, sizeof(b_f), "%.4f MHz", snap->freq_mhz[idx]);
            std::snprintf(b_r, sizeof(b_r), "%.2f dB",  snap->raw_db[idx]);
            const double bval = has_base ? snap->baseline_db[idx] : 0.0;
            std::snprintf(b_b, sizeof(b_b), "%.2f dB",  bval);
            std::snprintf(b_d, sizeof(b_d), "%+.2f dB", snap->raw_db[idx] - bval);
            const ui_obs::widgets::TelemetryRow rows[4] = {
                {"Freq",  b_f, ui_obs::palette::U32(ui_obs::palette::Cyan)},
                {"Raw",   b_r, ui_obs::palette::TextPrimary32},
                {"Base",  b_b, ui_obs::palette::U32(ui_obs::palette::Orange)},
                {"Delta", b_d, ui_obs::palette::U32(ui_obs::palette::Emerald)}
            };
            ui_obs::widgets::draw_crosshair_card(dl, mp, vp.plot_min, vp.plot_max,
                                                 "Passband", ui_obs::palette::U32(ui_obs::palette::Orange),
                                                 rows, has_base ? 4 : 2, fonts_.regular, fonts_.mono);
        }
        return;
    }

    // Full mode: synchronized-X, independent-Y 64% Top (Passband + Baseline) / 36% Bottom (Flattened Residuals)
    ui_obs::PlotZoomState fallback_bot;
    ui_obs::PlotZoomState& z_bot = zoom_bot ? *zoom_bot : fallback_bot;
    z_bot.x_active = zoom_top.x_active;
    z_bot.x_min = zoom_top.x_min;
    z_bot.x_max = zoom_top.x_max;
    z_bot.sync_active();

    const float split_gap = ui_obs::dp(6.0f);
    const float top_h = std::floor((avail.y - split_gap) * 0.64f);
    const float bot_h = std::max(ui_obs::dp(40.0f), avail.y - split_gap - top_h);
    const ImVec2 bot_origin(origin.x, origin.y + top_h + split_gap);

    ui_obs::PlotMargin m_top{ui_obs::dp(66.0f), ui_obs::dp(22.0f), ui_obs::dp(16.0f), ui_obs::dp(18.0f)};
    ui_obs::PlotMargin m_bot{ui_obs::dp(66.0f), ui_obs::dp(22.0f), ui_obs::dp(16.0f), ui_obs::dp(36.0f)};

    auto vp_top = ui_obs::PlotViewport2D::create(origin, ImVec2(avail.x, top_h), x_min, x_max, plot_y1_min, plot_y1_max, m_top);
    vp_top.draw_background_and_grid(dl, 7, 5, "%.2f", "%.1f", nullptr, "Power (dB)", fonts_.mono);
    draw_passband_overlays(vp_top, true, true);

    vp_top.draw_decimated_trace(dl, n, f_min_full, f_max_full,
                                [&](size_t i) { return snap->raw_db[i]; },
                                ui_obs::palette::U32(ui_obs::palette::Cyan), ui_obs::dp(1.5f), trace_scratch_);
    if (has_base) {
        vp_top.draw_decimated_trace(dl, n, f_min_full, f_max_full,
                                    [&](size_t i) { return snap->baseline_db[i]; },
                                    ui_obs::palette::U32(ui_obs::palette::Orange), ui_obs::dp(1.8f), trace_scratch_);
    }

    // Compact legend pill in TOP-LEFT (track bounds so H I badge never collides with it)
    const bool show_legend = (vp_top.plot_w > ui_obs::dp(300.0f));
    const ImVec2 leg_min(vp_top.plot_min.x + ui_obs::dp(8.0f), vp_top.plot_min.y + ui_obs::dp(6.0f));
    const ImVec2 leg_max(leg_min.x + ui_obs::dp(248.0f), leg_min.y + ui_obs::dp(22.0f));
    if (show_legend) {
        dl->AddRectFilled(leg_min, leg_max, ui_obs::palette::PillBg32, ui_obs::dp(4.0f));
        dl->AddRect(leg_min, leg_max, ui_obs::palette::PlotBorder32, ui_obs::dp(4.0f), 1.0f, ImDrawFlags_None);
        ui_obs::ScopedFont lf(fonts_.regular, 11.0f);
        const struct { const char* lbl; ImVec4 col; float dx; } leg_items[3] = {
            {"Raw (dB)",  ui_obs::palette::Cyan,    ui_obs::dp(8.0f)},
            {"Baseline",  ui_obs::palette::Orange,  ui_obs::dp(82.0f)},
            {"Residuals", ui_obs::palette::Emerald, ui_obs::dp(162.0f)}
        };
        const float cy = leg_min.y + (leg_max.y - leg_min.y) * 0.5f;
        const float ty = leg_min.y + ((leg_max.y - leg_min.y) - ImGui::GetTextLineHeight()) * 0.5f;
        for (int k = 0; k < 3; ++k) {
            dl->AddLine(ImVec2(leg_min.x + leg_items[k].dx, cy),
                        ImVec2(leg_min.x + leg_items[k].dx + ui_obs::dp(10.0f), cy),
                        ui_obs::palette::U32(leg_items[k].col), ui_obs::dp(2.2f));
            dl->AddText(ImVec2(leg_min.x + leg_items[k].dx + ui_obs::dp(14.0f), ty),
                        ui_obs::palette::TextPrimary32, leg_items[k].lbl);
        }
    }

    auto vp_bot = ui_obs::PlotViewport2D::create(bot_origin, ImVec2(avail.x, bot_h), x_min, x_max, plot_y2_min, plot_y2_max, m_bot);
    vp_bot.draw_background_and_grid(dl, 7, 4, "%.2f", "%+.2f", "Frequency (MHz)", "Delta (dB)", fonts_.mono);
    draw_passband_overlays(vp_bot, false, false);

    dl->PushClipRect(vp_bot.plot_min, vp_bot.plot_max, true);
    if (snap->base_off_line_rms_db > 1e-5) {
        const double sig_db = snap->base_off_line_rms_db;
        const float y_hi = std::clamp(vp_bot.map_y(+sig_db), vp_bot.plot_min.y, vp_bot.plot_max.y);
        const float y_lo = std::clamp(vp_bot.map_y(-sig_db), vp_bot.plot_min.y, vp_bot.plot_max.y);
        if (y_lo > y_hi + 1.0f) {
            dl->AddRectFilled(ImVec2(vp_bot.plot_min.x, y_hi), ImVec2(vp_bot.plot_max.x, y_lo),
                              ui_obs::palette::U32(ui_obs::palette::Cyan, 0.05f));
        }
        const ImU32 sig_col = ui_obs::palette::U32(ui_obs::palette::Cyan, 0.42f);
        if (+sig_db > plot_y2_min && +sig_db < plot_y2_max) {
            ui_obs::widgets::draw_dashed_hline(dl, vp_bot.plot_min.x, vp_bot.plot_max.x, vp_bot.map_y(+sig_db), sig_col, 1.0f, 4.0f, 4.0f);
        }
        if (-sig_db > plot_y2_min && -sig_db < plot_y2_max) {
            ui_obs::widgets::draw_dashed_hline(dl, vp_bot.plot_min.x, vp_bot.plot_max.x, vp_bot.map_y(-sig_db), sig_col, 1.0f, 4.0f, 4.0f);
        }
    }
    if (plot_y2_min < 0.0 && plot_y2_max > 0.0) {
        const float zy = vp_bot.map_y(0.0);
        dl->AddLine(ImVec2(vp_bot.plot_min.x, zy), ImVec2(vp_bot.plot_max.x, zy),
                    ui_obs::palette::U32(ui_obs::palette::TextDim, 0.80f), 1.0f);
    }
    if (has_base) {
        const double df = (f_max_full - f_min_full) / static_cast<double>(n - 1);
        auto res_at = [&](size_t i) {
            return has_res ? snap->residual_db[i] : (snap->raw_db[i] - snap->baseline_db[i]);
        };
        vp_bot.draw_area_fill_above_ref(dl, n,
                                        [&](size_t i) { return f_min_full + static_cast<double>(i) * df; },
                                        res_at,
                                        0.0, ui_obs::palette::Emerald, 0.02f, 0.24f, fill_scratch_);
        vp_bot.draw_decimated_trace(dl, n, f_min_full, f_max_full,
                                    res_at,
                                    ui_obs::palette::U32(ui_obs::palette::Emerald), ui_obs::dp(1.4f), trace_scratch_);
    }
    dl->PopClipRect();

    // Respect hit_id parameter by deriving unique top/bottom hit IDs from hit_id
    const char* base_hit = (hit_id && hit_id[0] != '\0') ? hit_id : "##RawBaseHit";
    char top_hit_id[96], bot_hit_id[96];
    std::snprintf(top_hit_id, sizeof(top_hit_id), "%s_Top", base_hit);
    std::snprintf(bot_hit_id, sizeof(bot_hit_id), "%s_Bot", base_hit);

    // Independent Hit Area 1: Top Passband & Baseline
    ui_obs::PlotInteractConfig cfg_top;
    cfg_top.def_xmin = cfg_top.bound_xmin = f_min_full;
    cfg_top.def_xmax = cfg_top.bound_xmax = f_max_full;
    cfg_top.def_ymin = def_y1_min;
    cfg_top.def_ymax = def_y1_max;
    cfg_top.clamp_x = true;
    cfg_top.clamp_y = false;
    cfg_top.allow_y_zoom = true;
    cfg_top.x_unit = "MHz";
    cfg_top.y_unit = "dB";
    cfg_top.has_hi_focus = has_hi_in_band;
    cfg_top.hi_xmin = std::max(f_min_full, HYDROGEN_REST_FREQ_MHZ - hi_focus_hw);
    cfg_top.hi_xmax = std::min(f_max_full, HYDROGEN_REST_FREQ_MHZ + hi_focus_hw);
    cfg_top.show_full_btn = false;

    const auto res_top = ui_obs::handle_plot_interaction(
        top_hit_id, origin, ImVec2(avail.x, top_h), vp_top.plot_min, vp_top.plot_max,
        cfg_top, zoom_top, dl, fonts_.semibold, fonts_.mono);

    // Draw H I tag pill cleanly stepped clear of BOTH top-left legend pill AND top-right zoom toolbar!
    if (HYDROGEN_REST_FREQ_MHZ >= x_min && HYDROGEN_REST_FREQ_MHZ <= x_max) {
        const float hx = vp_top.map_x(HYDROGEN_REST_FREQ_MHZ);
        const char* hi_lbl = snap->auto_hi_detected ? "Auto H I 1420.406" : "H I 1420.406";
        auto p = ui_obs::widgets::compute_clamped_pill_rect(
            hi_lbl, fonts_.mono, 10.5f, hx, vp_top.plot_min.y + ui_obs::dp(6.0f),
            vp_top.plot_min, vp_top.plot_max);

        const bool hit_legend = show_legend &&
            (p.min.x <= leg_max.x + ui_obs::dp(4.0f)) && (p.max.x >= leg_min.x - ui_obs::dp(4.0f));
        const bool has_tb = (res_top.toolbar_max.x > res_top.toolbar_min.x && res_top.toolbar_max.y > res_top.toolbar_min.y);
        const bool hit_tb = has_tb &&
            (p.min.x <= res_top.toolbar_max.x + ui_obs::dp(4.0f)) && (p.max.x >= res_top.toolbar_min.x - ui_obs::dp(4.0f));
        if (hit_legend || hit_tb) {
            float clear_y = vp_top.plot_min.y + ui_obs::dp(32.0f);
            if (hit_legend) clear_y = std::max(clear_y, leg_max.y + ui_obs::dp(4.0f));
            if (hit_tb) clear_y = std::max(clear_y, res_top.toolbar_max.y + ui_obs::dp(4.0f));
            p = ui_obs::widgets::compute_clamped_pill_rect(
                hi_lbl, fonts_.mono, 10.5f, hx, clear_y, vp_top.plot_min, vp_top.plot_max);
        }
        dl->PushClipRect(vp_top.plot_min, vp_top.plot_max, true);
        ui_obs::widgets::draw_pill_badge(dl, p, hi_lbl, fonts_.mono, 10.5f,
                                         ui_obs::palette::PillBg32,
                                         ui_obs::palette::U32(ui_obs::palette::Amber, 0.55f),
                                         ui_obs::palette::U32(ui_obs::palette::Amber));
        dl->PopClipRect();
    }

    if (res_top.x_changed || res_top.requested_reset || res_top.requested_hi_focus || res_top.requested_full) {
        z_bot.x_active = zoom_top.x_active;
        z_bot.x_min = zoom_top.x_min;
        z_bot.x_max = zoom_top.x_max;
        if (res_top.requested_reset || res_top.requested_hi_focus || res_top.requested_full) z_bot.y_manual = false;
        z_bot.sync_active();
    }

    // Independent Hit Area 2: Bottom Residual Delta
    ui_obs::PlotInteractConfig cfg_bot;
    cfg_bot.def_xmin = cfg_bot.bound_xmin = f_min_full;
    cfg_bot.def_xmax = cfg_bot.bound_xmax = f_max_full;
    cfg_bot.def_ymin = def_y2_min;
    cfg_bot.def_ymax = def_y2_max;
    cfg_bot.clamp_x = true;
    cfg_bot.clamp_y = false;
    cfg_bot.allow_y_zoom = true;
    cfg_bot.x_unit = "MHz";
    cfg_bot.y_unit = "dB";
    cfg_bot.has_hi_focus = has_hi_in_band;
    cfg_bot.hi_xmin = std::max(f_min_full, HYDROGEN_REST_FREQ_MHZ - hi_focus_hw);
    cfg_bot.hi_xmax = std::min(f_max_full, HYDROGEN_REST_FREQ_MHZ + hi_focus_hw);
    cfg_bot.show_full_btn = false;
    cfg_bot.is_compact = true;

    const auto res_bot = ui_obs::handle_plot_interaction(
        bot_hit_id, bot_origin, ImVec2(avail.x, bot_h), vp_bot.plot_min, vp_bot.plot_max,
        cfg_bot, z_bot, dl, fonts_.semibold, fonts_.mono);

    if (res_bot.x_changed || res_bot.requested_reset || res_bot.requested_hi_focus || res_bot.requested_full) {
        zoom_top.x_active = z_bot.x_active;
        zoom_top.x_min = z_bot.x_min;
        zoom_top.x_max = z_bot.x_max;
        if (res_bot.requested_reset || res_bot.requested_hi_focus || res_bot.requested_full) zoom_top.y_manual = false;
        zoom_top.sync_active();
    }

    // Synchronized vertical crosshair across BOTH top & bottom plots
    const bool show_top_xhair = res_top.hovered_plot && !res_top.over_toolbar && !res_top.box_active && !res_top.context_open;
    const bool show_bot_xhair = res_bot.hovered_plot && !res_bot.over_toolbar && !res_bot.box_active && !res_bot.context_open;
    if (show_top_xhair || show_bot_xhair) {
        const ImVec2 mp = ImGui::GetIO().MousePos;
        ui_obs::widgets::draw_dashed_vline(dl, mp.x, vp_top.plot_min.y, vp_top.plot_max.y, ui_obs::palette::PlotCrosshair, 1.0f);
        ui_obs::widgets::draw_dashed_vline(dl, mp.x, vp_bot.plot_min.y, vp_bot.plot_max.y, ui_obs::palette::PlotCrosshair, 1.0f);
        if (show_top_xhair) {
            ui_obs::widgets::draw_dashed_hline(dl, vp_top.plot_min.x, vp_top.plot_max.x, mp.y, ui_obs::palette::PlotCrosshair, 1.0f);
        } else {
            ui_obs::widgets::draw_dashed_hline(dl, vp_bot.plot_min.x, vp_bot.plot_max.x, mp.y, ui_obs::palette::PlotCrosshair, 1.0f);
        }

        const double freq_h = show_top_xhair ? vp_top.unmap_x(mp.x) : vp_bot.unmap_x(mp.x);
        const size_t idx = find_nearest_index(snap->freq_mhz, freq_h);
        const double f_bin = snap->freq_mhz[idx];
        const double raw_v = snap->raw_db[idx];
        const double base_v = has_base ? snap->baseline_db[idx] : 0.0;
        char b_f[32], b_r[32], b_b[32], b_d[32];
        std::snprintf(b_f, sizeof(b_f), "%.4f MHz", f_bin);
        std::snprintf(b_r, sizeof(b_r), "%.2f dB",  raw_v);
        std::snprintf(b_b, sizeof(b_b), "%.2f dB",  base_v);
        std::snprintf(b_d, sizeof(b_d), "%+.3f dB", raw_v - base_v);

        const double lo_mhz = snap->config_used.center_freq_hz / 1e6;
        const double dc_half_mhz = std::max(0.0, snap->config_used.dc_clear_hz * 0.5e-6);
        const bool in_skirt = (snap->effective_passband_mask.size() == n && snap->effective_passband_mask[idx] == 0);
        const bool in_dc = (dc_half_mhz > 0.0 && std::abs(f_bin - lo_mhz) <= dc_half_mhz);
        const bool in_hi = has_eff_hi_mask
            ? (snap->effective_hi_mask[idx] != 0)
            : (std::abs(f_bin - HYDROGEN_REST_FREQ_MHZ) <= hi_hw);
        const char* reg_hdr = in_skirt ? "Filter Edge (Trimmed)"
                            : (in_dc   ? "DC Notch (Removed)"
                            : (in_hi   ? (snap->auto_hi_detected ? "Auto H I Mask" : "H I Protection Band")
                                       : "Passband"));
        const ImVec4 reg_col = in_skirt ? ui_obs::palette::TextMuted
                             : (in_dc   ? ui_obs::palette::Red
                             : (in_hi   ? ui_obs::palette::Amber : ui_obs::palette::Orange));

        const ui_obs::widgets::TelemetryRow rows[4] = {
            {"Freq",  b_f, ui_obs::palette::U32(ui_obs::palette::Cyan)},
            {"Raw",   b_r, ui_obs::palette::TextPrimary32},
            {"Base",  b_b, ui_obs::palette::U32(ui_obs::palette::Orange)},
            {"Delta", b_d, ui_obs::palette::U32(ui_obs::palette::Emerald)}
        };
        const ImVec2 b_min = show_top_xhair ? vp_top.plot_min : vp_bot.plot_min;
        const ImVec2 b_max = show_top_xhair ? vp_top.plot_max : vp_bot.plot_max;
        ui_obs::widgets::draw_crosshair_card(dl, mp, b_min, b_max,
                                             reg_hdr,
                                             ui_obs::palette::U32(reg_col),
                                             rows, has_base ? 4 : 2, fonts_.regular, fonts_.mono);
    }
}

void UiAnalyzePanel::render_q2_calibrated_db_plot(const std::shared_ptr<const AnalysisSnapshot>& snap,
                                                  ImVec2 avail, const char* hit_id, ui_obs::PlotZoomState& zoom) {
    if (avail.x < ui_obs::dp(60.0f) || avail.y < ui_obs::dp(40.0f) ||
        snap->freq_mhz.size() < 2 || snap->calibrated_db.size() != snap->freq_mhz.size()) {
        return;
    }

    const size_t n = snap->freq_mhz.size();
    const double f_full0 = snap->freq_mhz.front();
    const double f_full1 = snap->freq_mhz.back();
    const size_t edge_l = (snap->effective_edge_left_bins > 0)
        ? std::min(n / 4, static_cast<size_t>(snap->effective_edge_left_bins))
        : std::min(n / 4, static_cast<size_t>(n * std::clamp(snap->config_used.passband_edge_fraction, 0.0, 0.45)));
    const size_t edge_r = (snap->effective_edge_right_bins > 0)
        ? std::min(n / 4, static_cast<size_t>(snap->effective_edge_right_bins))
        : edge_l;
    const double f0 = snap->freq_mhz[edge_l];
    const double f1 = snap->freq_mhz[n - 1 - edge_r];
    const bool has_hi = (HYDROGEN_REST_FREQ_MHZ >= f0 && HYDROGEN_REST_FREQ_MHZ <= f1);
    const double def_xmin = has_hi ? std::max(f0, HYDROGEN_REST_FREQ_MHZ - 0.6) : f0;
    const double def_xmax = has_hi ? std::min(f1, HYDROGEN_REST_FREQ_MHZ + 0.6) : f1;

    const double x_min = zoom.x_active ? zoom.x_min : def_xmin;
    const double x_max = zoom.x_active ? zoom.x_max : def_xmax;

    double def_ymin = 1e9, def_ymax = -1e9;
    for (size_t i = 0; i < n; ++i) {
        const double f = snap->freq_mhz[i];
        if (f < x_min || f > x_max) continue;
        def_ymin = std::min(def_ymin, snap->calibrated_db[i]);
        def_ymax = std::max(def_ymax, snap->calibrated_db[i]);
    }
    if (def_ymin >= def_ymax) { def_ymin = -0.2; def_ymax = 0.5; }
    const double pad = std::max(0.06, (def_ymax - def_ymin) * 0.14);
    def_ymin = std::min(def_ymin - pad, -0.08);
    def_ymax = def_ymax + pad;

    const double ymin = zoom.y_manual ? zoom.y_min : def_ymin;
    const double ymax = zoom.y_manual ? zoom.y_max : def_ymax;

    const ImVec2 origin = ImGui::GetCursorScreenPos();
    ImDrawList* dl = ImGui::GetWindowDrawList();

    ui_obs::PlotMargin m{ui_obs::dp(54.0f), ui_obs::dp(16.0f), ui_obs::dp(22.0f), ui_obs::dp(28.0f)};
    auto vp = ui_obs::PlotViewport2D::create(origin, avail, x_min, x_max, ymin, ymax, m);
    vp.draw_background_and_grid(dl, 5, 4, "%.2f", "%.2f", "Frequency (MHz)", "dB", fonts_.mono);

    dl->PushClipRect(vp.plot_min, vp.plot_max, true);
    if (ymin < 0.0 && ymax > 0.0) {
        const float zy = vp.map_y(0.0);
        dl->AddLine(ImVec2(vp.plot_min.x, zy), ImVec2(vp.plot_max.x, zy),
                    ui_obs::palette::U32(ui_obs::palette::TextDim, 0.80f), 1.0f);
    }
    if (HYDROGEN_REST_FREQ_MHZ >= x_min && HYDROGEN_REST_FREQ_MHZ <= x_max) {
        const float hx = vp.map_x(HYDROGEN_REST_FREQ_MHZ);
        ui_obs::widgets::draw_dashed_vline(dl, hx, vp.plot_min.y, vp.plot_max.y,
                                           ui_obs::palette::U32(ui_obs::palette::Amber, 0.72f), 1.2f);
    }

    const double df = (f_full1 - f_full0) / static_cast<double>(n - 1);
    vp.draw_area_fill_above_ref(dl, n,
                                [&](size_t i) { return f_full0 + static_cast<double>(i) * df; },
                                [&](size_t i) { return snap->calibrated_db[i]; },
                                0.0, ui_obs::palette::Emerald, 0.02f, 0.30f, fill_scratch_);
    vp.draw_decimated_trace(dl, n, f_full0, f_full1,
                            [&](size_t i) { return snap->calibrated_db[i]; },
                            ui_obs::palette::U32(ui_obs::palette::Emerald), ui_obs::dp(1.6f), trace_scratch_);

    if (snap->metrics.peak_freq_mhz >= x_min && snap->metrics.peak_freq_mhz <= x_max &&
        snap->metrics.peak_power_db >= ymin && snap->metrics.peak_power_db <= ymax) {
        const float px = vp.map_x(snap->metrics.peak_freq_mhz);
        const float py = vp.map_y(snap->metrics.peak_power_db);
        dl->AddCircleFilled(ImVec2(px, py), ui_obs::dp(3.5f), ui_obs::palette::U32(ui_obs::palette::Red), 14);
        dl->AddCircle(ImVec2(px, py), ui_obs::dp(4.0f), IM_COL32(255, 255, 255, 220), 14, 1.0f);
    }
    dl->PopClipRect();

    ui_obs::PlotInteractConfig icfg;
    icfg.def_xmin = def_xmin;
    icfg.def_xmax = def_xmax;
    icfg.def_ymin = def_ymin;
    icfg.def_ymax = def_ymax;
    icfg.bound_xmin = f_full0;
    icfg.bound_xmax = f_full1;
    icfg.clamp_x = true;
    icfg.clamp_y = false;
    icfg.x_unit = "MHz";
    icfg.y_unit = "dB";
    icfg.has_hi_focus = has_hi;
    icfg.hi_xmin = std::max(f_full0, HYDROGEN_REST_FREQ_MHZ - 0.35);
    icfg.hi_xmax = std::min(f_full1, HYDROGEN_REST_FREQ_MHZ + 0.35);
    icfg.is_compact = true;

    const auto ires = ui_obs::handle_plot_interaction(
        hit_id, origin, avail, vp.plot_min, vp.plot_max,
        icfg, zoom, dl, fonts_.semibold, fonts_.mono,
        [&]() {
            ImGui::MenuItem("Link Overview X-Zoom", nullptr, &ui_link_dashboard_x_);
        },
        true);

    if (ires.hovered_plot && !ires.over_toolbar && !ires.box_active && !ires.context_open) {
        const ImVec2 mp = ImGui::GetIO().MousePos;
        ui_obs::widgets::draw_dashed_vline(dl, mp.x, vp.plot_min.y, vp.plot_max.y, ui_obs::palette::PlotCrosshair, 1.0f);
        ui_obs::widgets::draw_dashed_hline(dl, vp.plot_min.x, vp.plot_max.x, mp.y, ui_obs::palette::PlotCrosshair, 1.0f);
        const size_t idx = find_nearest_index(snap->freq_mhz, vp.unmap_x(mp.x));
        const double f_bin = snap->freq_mhz[idx];
        const double v_bin = SPEED_OF_LIGHT_KMS * (HYDROGEN_REST_FREQ_MHZ - f_bin) / HYDROGEN_REST_FREQ_MHZ;
        char b_f[32], b_v[32], b_d[32];
        std::snprintf(b_f, sizeof(b_f), "%.4f MHz", f_bin);
        std::snprintf(b_v, sizeof(b_v), "%+.1f km/s", v_bin);
        std::snprintf(b_d, sizeof(b_d), "%+.3f dB", snap->calibrated_db[idx]);
        const ui_obs::widgets::TelemetryRow rows[3] = {
            {"Freq",   b_f, ui_obs::palette::U32(ui_obs::palette::Cyan)},
            {"v_topo", b_v, ui_obs::palette::TextPrimary32},
            {"Power",  b_d, ui_obs::palette::U32(ui_obs::palette::Emerald)}
        };
        ui_obs::widgets::draw_crosshair_card(dl, mp, vp.plot_min, vp.plot_max,
                                             "Hydrogen Line (dB)", ui_obs::palette::U32(ui_obs::palette::Emerald),
                                             rows, 3, fonts_.regular, fonts_.mono);
    }
}

void UiAnalyzePanel::render_waterfall_view(ID3D11DeviceContext* ctx, ImVec2 avail,
                                           const std::shared_ptr<const AnalysisSnapshot>& snap,
                                           const char* img_id,
                                           ui_obs::PlotZoomState& zoom,
                                           bool compact) {
    update_waterfall_texture(ctx, snap);
    ID3D11ShaderResourceView* active_srv = nullptr;
    if (snap && snap->stream_data) {
        const auto& sd_chk = *snap->stream_data;
        if (gpu_wf_.is_ready() && gpu_wf_.output_srv() &&
            gpu_wf_stream_id_ != 0 && gpu_wf_stream_id_ == sd_chk.stream_id &&
            gpu_wf_tex_w_ == sd_chk.wf_tex_w && gpu_wf_tex_h_ == sd_chk.wf_tex_h) {
            active_srv = gpu_wf_.output_srv();
        } else {
            active_srv = waterfall_srv_;
        }
    }

    if (!active_srv || !snap || !snap->stream_data || avail.x < ui_obs::dp(120.0f) || avail.y < ui_obs::dp(60.0f)) {
        ImGui::TextColored(ui_obs::palette::TextMuted, "No waterfall integration data available.");
        return;
    }

    const auto& sd = *snap->stream_data;
    const float axis_left = ui_obs::dp(58.0f);
    const float colorbar_right = ui_obs::dp(72.0f);
    const float top_pad = compact ? ui_obs::dp(22.0f) : ui_obs::dp(26.0f);
    const float bottom_axis = compact ? ui_obs::dp(28.0f) : ui_obs::dp(38.0f);

    const float img_w = std::max(ui_obs::dp(40.0f), avail.x - axis_left - colorbar_right);
    const float img_h = std::max(ui_obs::dp(40.0f), avail.y - top_pad - bottom_axis);
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    const ImVec2 img_min(std::floor(origin.x + axis_left), std::floor(origin.y + top_pad));
    const ImVec2 img_max(img_min.x + img_w, img_min.y + img_h);

    // Map [0, N)-binned waterfall texture onto bin EDGES [f_first - 0.5*df, f_last + 0.5*df] (width = N * df)
    double f_full0 = 0.0;
    double f_full1 = 1.0;
    if (snap->freq_mhz.size() >= 2) {
        const size_t n_f = snap->freq_mhz.size();
        const double f_first = snap->freq_mhz.front();
        const double f_last  = snap->freq_mhz.back();
        const double df = (f_last - f_first) / static_cast<double>(n_f - 1);
        f_full0 = f_first - 0.5 * df;
        f_full1 = f_last  + 0.5 * df;
    } else if (snap->freq_mhz.size() == 1) {
        f_full0 = snap->freq_mhz.front() - 0.5;
        f_full1 = snap->freq_mhz.front() + 0.5;
    }
    const double f_span_full = std::max(1e-9, f_full1 - f_full0);
    const double t_full = std::max(1e-3, sd.wf_duration_s);

    const double f0 = zoom.x_active ? std::clamp(zoom.x_min, f_full0, f_full1) : f_full0;
    const double f1 = zoom.x_active ? std::clamp(zoom.x_max, f_full0, f_full1) : f_full1;
    const double t0 = zoom.y_manual ? std::clamp(zoom.y_min, 0.0, t_full) : 0.0;
    const double t1 = zoom.y_manual ? std::clamp(zoom.y_max, 0.0, t_full) : t_full;

    const double u0 = std::clamp((f0 - f_full0) / f_span_full, 0.0, 1.0);
    const double u1 = std::clamp((f1 - f_full0) / f_span_full, 0.0, 1.0);
    const double v0 = std::clamp(t0 / t_full, 0.0, 1.0);
    const double v1 = std::clamp(t1 / t_full, 0.0, 1.0);

    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddImage(reinterpret_cast<ImTextureID>(active_srv), img_min, img_max,
                 ImVec2(static_cast<float>(u0), static_cast<float>(v0)),
                 ImVec2(static_cast<float>(u1), static_cast<float>(v1)));
    dl->AddRect(img_min, img_max, ui_obs::palette::PlotBorder32, ui_obs::dp(2.0f), 1.0f, ImDrawFlags_None);

    // Clipped 1420.406 MHz rest marker + small "H I" pill in top margin (clear of Time (s) label)
    const bool has_hi = (HYDROGEN_REST_FREQ_MHZ >= f_full0 && HYDROGEN_REST_FREQ_MHZ <= f_full1);
    if (HYDROGEN_REST_FREQ_MHZ >= f0 && HYDROGEN_REST_FREQ_MHZ <= f1 && (f1 > f0)) {
        const float hx = img_min.x + static_cast<float>((HYDROGEN_REST_FREQ_MHZ - f0) / (f1 - f0)) * img_w;
        dl->PushClipRect(img_min, img_max, true);
        ui_obs::widgets::draw_dashed_vline(dl, hx, img_min.y, img_max.y,
                                           ui_obs::palette::U32(ui_obs::palette::Amber, 0.62f), 1.2f);
        dl->PopClipRect();

        const ImVec2 pill_bounds_min(img_min.x, origin.y);
        const ImVec2 pill_bounds_max(img_max.x, img_min.y);
        const auto p = ui_obs::widgets::compute_clamped_pill_rect(
            "H I", fonts_.semibold, 10.5f, hx, img_min.y - ui_obs::dp(20.0f),
            pill_bounds_min, pill_bounds_max, 5.0f, 1.5f);
        ui_obs::widgets::draw_pill_badge(dl, p, "H I", fonts_.semibold, 10.5f,
                                         ui_obs::palette::PillBg32,
                                         ui_obs::palette::U32(ui_obs::palette::Amber, 0.55f),
                                         ui_obs::palette::U32(ui_obs::palette::Amber), 0, 5.0f, 1.5f);
    }

    // Adaptive precision axis ticks & titles
    {
        ui_obs::ScopedFont tf(fonts_.mono, 11.5f);
        const float tick_h = ImGui::GetFontSize();
        char num_buf[32], buf[40];

        const int x_ticks = compact ? 5 : 6;
        const double fx_step = std::abs(f1 - f0) / static_cast<double>(x_ticks - 1);
        float last_right = -1e9f;
        for (int i = 0; i < x_ticks; ++i) {
            const double frac = static_cast<double>(i) / static_cast<double>(x_ticks - 1);
            const float px = img_min.x + static_cast<float>(frac) * img_w;
            dl->AddLine(ImVec2(px, img_max.y), ImVec2(px, img_max.y + ui_obs::dp(3.5f)),
                        ui_obs::palette::PlotBorder32, 1.0f);
            ui_obs::format_adaptive_tick(f0 + frac * (f1 - f0), fx_step, num_buf, sizeof(num_buf), false, 2);
            const ImVec2 ts = ImGui::CalcTextSize(num_buf);
            const float lx = std::clamp(px - ts.x * 0.5f, img_min.x, std::max(img_min.x, img_max.x - ts.x));
            if (lx >= last_right + ui_obs::dp(6.0f)) {
                dl->AddText(ImVec2(lx, img_max.y + ui_obs::dp(3.5f)), ui_obs::palette::TextMuted32, num_buf);
                last_right = lx + ts.x;
            }
        }

        const int y_ticks = compact ? 4 : 5;
        const double ty_step = std::abs(t1 - t0) / static_cast<double>(y_ticks - 1);
        for (int i = 0; i < y_ticks; ++i) {
            const double frac = static_cast<double>(i) / static_cast<double>(y_ticks - 1);
            const float py = img_min.y + static_cast<float>(frac) * img_h;
            dl->AddLine(ImVec2(img_min.x - ui_obs::dp(3.5f), py), ImVec2(img_min.x, py),
                        ui_obs::palette::PlotBorder32, 1.0f);
            ui_obs::format_adaptive_tick(t0 + frac * (t1 - t0), ty_step, num_buf, sizeof(num_buf), false, 0);
            std::snprintf(buf, sizeof(buf), "%ss", num_buf);
            const ImVec2 ts = ImGui::CalcTextSize(buf);
            dl->AddText(ImVec2(img_min.x - ts.x - ui_obs::dp(6.0f), py - ts.y * 0.5f),
                        ui_obs::palette::TextMuted32, buf);
        }

        if (!compact) {
            ui_obs::ScopedFont lf(fonts_.regular, 12.0f);
            const ImVec2 xts = ImGui::CalcTextSize("Frequency (MHz)");
            dl->AddText(ImVec2(img_min.x + (img_w - xts.x) * 0.5f, img_max.y + tick_h + ui_obs::dp(4.5f)),
                        ui_obs::palette::U32(ui_obs::palette::TextDim), "Frequency (MHz)");
        }
    }
    {
        ui_obs::ScopedFont ylf(fonts_.regular, 11.5f);
        const ImVec2 yts = ImGui::CalcTextSize("Time (s)");
        dl->AddText(ImVec2(std::max(origin.x + ui_obs::dp(2.0f), img_min.x - ui_obs::dp(6.0f) - yts.x),
                           std::max(origin.y + ui_obs::dp(1.0f), img_min.y - yts.y - ui_obs::dp(3.0f))),
                    ui_obs::palette::TextMuted32, "Time (s)");
    }

    const uint32_t* lut_ptr = (active_lut256_.size() >= 256) ? active_lut256_.data() : nullptr;
    ui_obs::draw_vertical_colorbar(
        dl,
        ImVec2(img_max.x + ui_obs::dp(10.0f), img_min.y),
        ImVec2(img_max.x + ui_obs::dp(22.0f), img_max.y),
        sd.wf_vmin_db, sd.wf_vmax_db, "%.1f", lut_ptr, fonts_.mono, "Rel dB"
    );

    // Unified Interactive Zoom/Pan/Box-Zoom/Toolbar with y_inverted = true + Colormap & Link X context menu
    ui_obs::PlotInteractConfig icfg;
    icfg.def_xmin = icfg.bound_xmin = f_full0;
    icfg.def_xmax = icfg.bound_xmax = f_full1;
    icfg.def_ymin = icfg.bound_ymin = 0.0;
    icfg.def_ymax = icfg.bound_ymax = t_full;
    icfg.clamp_x = true;
    icfg.clamp_y = true;
    icfg.y_inverted = true;
    icfg.allow_y_zoom = true;
    icfg.min_x_span_frac = 0.005;
    icfg.min_y_span_frac = 0.01;
    icfg.x_unit = "MHz";
    icfg.y_unit = "s";
    icfg.has_hi_focus = has_hi;
    icfg.hi_xmin = std::max(f_full0, HYDROGEN_REST_FREQ_MHZ - 0.35);
    icfg.hi_xmax = std::min(f_full1, HYDROGEN_REST_FREQ_MHZ + 0.35);
    icfg.show_full_btn = false;
    icfg.is_compact = compact;
    icfg.auto_y_label = "Full T";

    const ImVec2 hit_size(img_max.x - origin.x, avail.y);
    const auto ires = ui_obs::handle_plot_interaction(
        img_id, origin, hit_size, img_min, img_max,
        icfg, zoom, dl, fonts_.semibold, fonts_.mono,
        [&]() {
            if (compact) {
                ImGui::MenuItem("Link Overview X-Zoom", nullptr, &ui_link_dashboard_x_);
                ImGui::Separator();
            }
            if (ImGui::BeginMenu("Waterfall Palette")) {
                for (int c = 0; c < 5; ++c) {
                    const bool sel = (ui_colormap_idx_ == c);
                    if (ImGui::MenuItem(kColormapNames[c], nullptr, sel)) {
                        ui_colormap_idx_ = c;
                        active_lut256_ = ui_obs::build_colormap_lut256(ui_colormap_idx_);
                    }
                }
                ImGui::EndMenu();
            }
        },
        true);

    if (ires.hovered_plot && !ires.over_toolbar && !ires.box_active && !ires.context_open) {
        const ImVec2 mp = ImGui::GetIO().MousePos;
        ui_obs::widgets::draw_dashed_vline(dl, mp.x, img_min.y, img_max.y, ui_obs::palette::PlotCrosshair, 1.0f);
        ui_obs::widgets::draw_dashed_hline(dl, img_min.x, img_max.x, mp.y, ui_obs::palette::PlotCrosshair, 1.0f);

        const double u = std::clamp(u0 + ((mp.x - img_min.x) / img_w) * (u1 - u0), 0.0, 1.0);
        const double v = std::clamp(v0 + ((mp.y - img_min.y) / img_h) * (v1 - v0), 0.0, 1.0);
        const double freq = f_full0 + u * f_span_full;
        const double v_topo = SPEED_OF_LIGHT_KMS * (HYDROGEN_REST_FREQ_MHZ - freq) / HYDROGEN_REST_FREQ_MHZ;
        const double t_s = v * sd.wf_duration_s;

        double rel_db = sd.wf_vmin_db;
        if (sd.wf_tex_w > 0 && sd.wf_tex_h > 0 &&
            sd.wf_norm_u8.size() >= static_cast<size_t>(sd.wf_tex_w) * static_cast<size_t>(sd.wf_tex_h)) {
            const int col = std::clamp(static_cast<int>(std::floor(u * static_cast<double>(sd.wf_tex_w))), 0, sd.wf_tex_w - 1);
            const int row = std::clamp(static_cast<int>(std::floor(v * static_cast<double>(sd.wf_tex_h))), 0, sd.wf_tex_h - 1);
            const uint8_t q = sd.wf_norm_u8[static_cast<size_t>(row) * static_cast<size_t>(sd.wf_tex_w) + static_cast<size_t>(col)];
            rel_db = sd.wf_vmin_db + (static_cast<double>(q) / 255.0) * (sd.wf_vmax_db - sd.wf_vmin_db);
        }

        char b_f[32], b_v[32], b_t[32], b_db[32];
        std::snprintf(b_f,  sizeof(b_f),  "%.4f MHz",  freq);
        std::snprintf(b_v,  sizeof(b_v),  "%+.1f km/s", v_topo);
        std::snprintf(b_t,  sizeof(b_t),  "%.1f s",    t_s);
        std::snprintf(b_db, sizeof(b_db), "%+.1f dB",  rel_db);
        const ui_obs::widgets::TelemetryRow rows[4] = {
            {"Freq",   b_f,  ui_obs::palette::U32(ui_obs::palette::Cyan)},
            {"v_topo", b_v,  ui_obs::palette::TextPrimary32},
            {"Time",   b_t,  ui_obs::palette::TextPrimary32},
            {"Power",  b_db, ui_obs::palette::U32(ui_obs::palette::Amber)}
        };
        ui_obs::widgets::draw_crosshair_card(dl, mp, img_min, img_max,
                                             "Waterfall", ui_obs::palette::U32(ui_obs::palette::Amber),
                                             rows, 4, fonts_.regular, fonts_.mono);
    }
}

void UiAnalyzePanel::render_tab_waterfall(ID3D11DeviceContext* ctx, const std::shared_ptr<const AnalysisSnapshot>& snap) {
    // Sleek header bar hosting Waterfall Colors (removed from sidebar) & GPU Compute badge
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(ui_obs::dp(6.0f), ui_obs::dp(2.5f)));
    const float row_left_x = ImGui::GetCursorPosX();
    const float avail_w = ImGui::GetContentRegionAvail().x;
    const float row_right_x = row_left_x + avail_w;
    const float combo_w = ui_obs::dp(118.0f);
    const float lbl_w = ui_obs::dp(52.0f);
    bool drew_left = false;

    if (snap && snap->stream_data) {
        const auto& sd = *snap->stream_data;
        ImGui::AlignTextToFramePadding();
        {
            ui_obs::ScopedFont mf(fonts_.mono, 11.5f);
            ImGui::TextColored(ui_obs::palette::TextMuted,
                               "%d rows x %d ch  |  %.1f s  |  Contrast %.1f..%+.1f dB",
                               sd.stream.waterfall_rows, sd.stream.waterfall_cols,
                               sd.wf_duration_s, sd.wf_vmin_db, sd.wf_vmax_db);
        }
        drew_left = true;
        if (gpu_wf_.is_ready() && avail_w > ui_obs::dp(520.0f)) {
            ImGui::SameLine(0.0f, ui_obs::dp(10.0f));
            ui_obs::ScopedFont gf(fonts_.semibold, 10.5f);
            ImGui::TextColored(ui_obs::palette::Emerald, "GPU Compute LUT");
            if (ImGui::IsItemHovered()) {
                set_wrapped_tooltip("D3D11 compute shader renders waterfall palettes directly on the GPU with zero CPU upload.");
            }
        }
    }

    const float prev_end_x = drew_left
        ? (ImGui::GetItemRectMax().x - ImGui::GetWindowPos().x + ui_obs::dp(10.0f))
        : row_left_x;
    const float right_x = std::max(prev_end_x, row_right_x - combo_w - lbl_w - ui_obs::dp(6.0f));
    if (drew_left) {
        ImGui::SameLine(right_x);
    } else {
        ImGui::SetCursorPosX(right_x);
    }
    {
        ui_obs::ScopedFont lf(fonts_.regular, 11.5f);
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(ui_obs::palette::TextMuted, "Palette");
    }
    ImGui::SameLine(0.0f, ui_obs::dp(6.0f));
    ImGui::SetNextItemWidth(combo_w);
    if (ImGui::Combo("##WfTabCmap", &ui_colormap_idx_, kColormapNames, 5)) {
        active_lut256_ = ui_obs::build_colormap_lut256(ui_colormap_idx_);
    }
    if (ImGui::IsItemHovered()) {
        set_wrapped_tooltip("Waterfall color palette (unified 5-palette set). Switches instantly on GPU.");
    }
    ImGui::PopStyleVar();

    render_waterfall_view(ctx, ImGui::GetContentRegionAvail(), snap, "##TabWfImg", zoom_waterfall_, false);
}

void UiAnalyzePanel::render_tab_master_dashboard(ID3D11DeviceContext* ctx, const std::shared_ptr<const AnalysisSnapshot>& snap) {
    const ImVec2 full_avail = ImGui::GetContentRegionAvail();
    if (full_avail.x < ui_obs::dp(160.0f) || full_avail.y < ui_obs::dp(160.0f)) return;

    // Slim Overview Top Strip: visible Link X Axes toggle + Reset All + Waterfall Palette
    {
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(ui_obs::dp(5.0f), ui_obs::dp(2.0f)));
        const float strip_right_x = ImGui::GetCursorPosX() + full_avail.x;
        {
            ui_obs::ScopedFont cf(fonts_.regular, 11.5f);
            ImGui::Checkbox("Link X Axes", &ui_link_dashboard_x_);
            if (ImGui::IsItemHovered()) {
                set_wrapped_tooltip("Synchronize horizontal frequency/v_topo zoom and pan across all 4 Overview quadrants in real time.");
            }
        }

        const bool any_zoomed = zoom_q1_raw_.is_zoomed() || zoom_q2_db_.is_zoomed() ||
                                zoom_q3_cal_.is_zoomed() || zoom_q4_wf_.is_zoomed();
        if (any_zoomed) {
            ImGui::SameLine(0.0f, ui_obs::dp(10.0f));
            ImGui::PushStyleColor(ImGuiCol_Button, ui_obs::palette::Tint(ui_obs::palette::Cyan, 0.14f));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ui_obs::palette::Tint(ui_obs::palette::Cyan, 0.26f));
            ImGui::PushStyleColor(ImGuiCol_Border, ui_obs::palette::Tint(ui_obs::palette::Cyan, 0.50f));
            {
                ui_obs::ScopedFont bf(fonts_.semibold, 11.0f);
                if (ImGui::Button("Reset All###OvResetAll")) {
                    zoom_q1_raw_.reset();
                    zoom_q2_db_.reset();
                    zoom_q3_cal_.reset();
                    zoom_q4_wf_.reset();
                }
            }
            ImGui::PopStyleColor(3);
            if (ImGui::IsItemHovered()) {
                set_wrapped_tooltip("Reset zoom and pan on all 4 Overview quadrants.");
            }
        }

        const float cmap_w = ui_obs::dp(106.0f);
        const float lbl_w = ui_obs::dp(48.0f);
        const float prev_end_x = ImGui::GetItemRectMax().x - ImGui::GetWindowPos().x + ui_obs::dp(10.0f);
        const float rx = std::max(prev_end_x, strip_right_x - cmap_w - lbl_w - ui_obs::dp(6.0f));
        ImGui::SameLine(rx);
        {
            ui_obs::ScopedFont lf(fonts_.regular, 11.5f);
            ImGui::AlignTextToFramePadding();
            ImGui::TextColored(ui_obs::palette::TextMuted, "Palette");
        }
        ImGui::SameLine(0.0f, ui_obs::dp(4.0f));
        ImGui::SetNextItemWidth(cmap_w);
        if (ImGui::Combo("##OvWfCmap", &ui_colormap_idx_, kColormapNames, 5)) {
            active_lut256_ = ui_obs::build_colormap_lut256(ui_colormap_idx_);
        }
        if (ImGui::IsItemHovered()) {
            set_wrapped_tooltip("Waterfall color palette.");
        }
        ImGui::PopStyleVar();
    }

    const ImVec2 avail = ImGui::GetContentRegionAvail();
    if (avail.x < ui_obs::dp(160.0f) || avail.y < ui_obs::dp(120.0f)) return;

    const ImVec2 sp = ImGui::GetStyle().ItemSpacing;
    const float cell_w = std::floor((avail.x - sp.x) * 0.5f);
    const float cell_h = std::floor((avail.y - sp.y) * 0.5f);

    int open_tab = -1;
    int open_from_quad = -1;
    auto begin_quad = [&](const char* child_id, const char* title, const QuadSwatch* sw, int sw_count,
                          ui_obs::PlotZoomState* z_ptr, const char* rst_id,
                          int target_tab, int quad_id, const char* exp_id, bool& out_reset_clicked) {
        ImGui::PushStyleColor(ImGuiCol_ChildBg, ui_obs::palette::BgDeep);
        ImGui::PushStyleColor(ImGuiCol_Border, ui_obs::palette::BorderSubtle);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(ui_obs::dp(8.0f), ui_obs::dp(6.0f)));
        ImGui::BeginChild(child_id, ImVec2(cell_w, cell_h), ImGuiChildFlags_Borders,
                          ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
        int clicked_tab = -1;
        draw_quad_header(ImGui::GetWindowDrawList(), fonts_.semibold, fonts_.regular, title, sw, sw_count,
                         z_ptr, rst_id, &clicked_tab, target_tab, exp_id, &out_reset_clicked);
        if (clicked_tab >= 0) {
            open_tab = clicked_tab;
            open_from_quad = quad_id;
        }
    };
    auto end_quad = [&]() {
        ImGui::EndChild();
        ImGui::PopStyleVar();
        ImGui::PopStyleColor(2);
    };

    struct XSnap { bool active; double xmin; double xmax; };
    auto snapshot_x = [](const ui_obs::PlotZoomState& z) {
        return XSnap{z.x_active, z.x_min, z.x_max};
    };
    auto x_diff = [](const XSnap& before, const ui_obs::PlotZoomState& cur) {
        return (before.active != cur.x_active) ||
               (cur.x_active && (std::abs(before.xmin - cur.x_min) > 1e-9 || std::abs(before.xmax - cur.x_max) > 1e-9));
    };
    auto apply_freq_to_siblings = [&](bool active, double f0, double f1, const ui_obs::PlotZoomState* src) {
        if (!ui_link_dashboard_x_ || !snap || snap->freq_mhz.size() < 2) return;
        auto set_f = [&](ui_obs::PlotZoomState& z) {
            if (&z == src) return;
            z.x_active = active;
            z.x_min = f0;
            z.x_max = f1;
            z.sync_active();
        };
        set_f(zoom_q1_raw_);
        set_f(zoom_q2_db_);
        set_f(zoom_q4_wf_);
        if (&zoom_q3_cal_ != src) {
            if (!active) {
                zoom_q3_cal_.x_active = false;
                zoom_q3_cal_.sync_active();
            } else {
                const double v_a = SPEED_OF_LIGHT_KMS * (1.0 - f1 / HYDROGEN_REST_FREQ_MHZ);
                const double v_b = SPEED_OF_LIGHT_KMS * (1.0 - f0 / HYDROGEN_REST_FREQ_MHZ);
                zoom_q3_cal_.x_active = true;
                zoom_q3_cal_.x_min = std::min(v_a, v_b);
                zoom_q3_cal_.x_max = std::max(v_a, v_b);
                zoom_q3_cal_.sync_active();
            }
        }
    };
    auto sync_after_freq_quad = [&](const XSnap& before, ui_obs::PlotZoomState& cur, bool reset_clicked) {
        if (!ui_link_dashboard_x_) return;
        if (reset_clicked || x_diff(before, cur)) {
            apply_freq_to_siblings(cur.x_active, cur.x_min, cur.x_max, &cur);
        }
    };
    auto sync_after_vel_quad = [&](const XSnap& before, ui_obs::PlotZoomState& cur, bool reset_clicked) {
        if (!ui_link_dashboard_x_) return;
        if (reset_clicked || x_diff(before, cur)) {
            if (!cur.x_active) {
                apply_freq_to_siblings(false, 0.0, 0.0, &cur);
            } else {
                const double f_a = HYDROGEN_REST_FREQ_MHZ * (1.0 - cur.x_max / SPEED_OF_LIGHT_KMS);
                const double f_b = HYDROGEN_REST_FREQ_MHZ * (1.0 - cur.x_min / SPEED_OF_LIGHT_KMS);
                apply_freq_to_siblings(true, std::min(f_a, f_b), std::max(f_a, f_b), &cur);
            }
        }
    };

    // Q1: Passband & Baseline (sync immediately after Q1 so Q2/Q3/Q4 update on the SAME frame!)
    {
        const XSnap b1 = snapshot_x(zoom_q1_raw_);
        bool rst1 = false;
        const QuadSwatch q1_sw[2] = {{"Raw", ui_obs::palette::Cyan}, {"Base", ui_obs::palette::Orange}};
        begin_quad("##Q1", "Passband & Baseline", q1_sw, 2, &zoom_q1_raw_, "##Q1Rst", 1, 1, "##Q1Exp", rst1);
        render_raw_baseline_plot(snap, ImGui::GetContentRegionAvail(), true, "##Q1RawHit", zoom_q1_raw_, nullptr);
        end_quad();
        sync_after_freq_quad(b1, zoom_q1_raw_, rst1);
    }

    ImGui::SameLine();

    // Q2: Hydrogen Line (dB)
    {
        const XSnap b2 = snapshot_x(zoom_q2_db_);
        bool rst2 = false;
        const QuadSwatch q2_sw[2] = {{"+dB", ui_obs::palette::Emerald}, {"1420.4", ui_obs::palette::Amber}};
        begin_quad("##Q2", "Hydrogen Line (dB)", q2_sw, 2, &zoom_q2_db_, "##Q2Rst", 0, 2, "##Q2Exp", rst2);
        render_q2_calibrated_db_plot(snap, ImGui::GetContentRegionAvail(), "##Q2DbHit", zoom_q2_db_);
        end_quad();
        sync_after_freq_quad(b2, zoom_q2_db_, rst2);
    }

    // Q3: Doppler Spectrum (K)
    {
        const XSnap b3 = snapshot_x(zoom_q3_cal_);
        bool rst3 = false;
        const QuadSwatch q3_sw[2] = {{"T_A", ui_obs::palette::Cyan}, {"Fit", ui_obs::palette::Pink}};
        begin_quad("##Q3", "Doppler Spectrum (K)", q3_sw, 2, &zoom_q3_cal_, "##Q3Rst", 0, 3, "##Q3Exp", rst3);
        render_calibrated_spectrum_plot(snap, ImGui::GetContentRegionAvail(), true, "##Q3CalHit", zoom_q3_cal_);
        end_quad();
        sync_after_vel_quad(b3, zoom_q3_cal_, rst3);
    }

    ImGui::SameLine();

    // Q4: Waterfall
    {
        const XSnap b4 = snapshot_x(zoom_q4_wf_);
        bool rst4 = false;
        const QuadSwatch q4_sw[1] = {{"5%-99.5%", ui_obs::palette::Amber}};
        begin_quad("##Q4", "Waterfall", q4_sw, 1, &zoom_q4_wf_, "##Q4Rst", 2, 4, "##Q4Exp", rst4);
        render_waterfall_view(ctx, ImGui::GetContentRegionAvail(), snap, "##Q4WfImg", zoom_q4_wf_, true);
        end_quad();
        sync_after_freq_quad(b4, zoom_q4_wf_, rst4);
    }

    if (open_tab >= 0) {
        auto copy_zoom_view = [](ui_obs::PlotZoomState& dst, const ui_obs::PlotZoomState& src) {
            dst.reset();
            dst.x_active = src.x_active;
            dst.x_min = src.x_min;
            dst.x_max = src.x_max;
            dst.y_manual = src.y_manual;
            dst.y_min = src.y_min;
            dst.y_max = src.y_max;
            dst.sync_active();
        };
        pending_tab_select_ = open_tab;
        if (open_from_quad == 1) {
            copy_zoom_view(zoom_raw_top_, zoom_q1_raw_);
            zoom_raw_bot_.reset();
            zoom_raw_bot_.x_active = zoom_q1_raw_.x_active;
            zoom_raw_bot_.x_min = zoom_q1_raw_.x_min;
            zoom_raw_bot_.x_max = zoom_q1_raw_.x_max;
            zoom_raw_bot_.sync_active();
        } else if (open_from_quad == 2) {
            // Convert Q2 MHz X-zoom to Tab 1 topocentric velocity (km/s); keep Y auto-fit (dB vs Kelvin)
            zoom_cal_spec_.reset();
            if (zoom_q2_db_.x_active) {
                const double v_a = SPEED_OF_LIGHT_KMS * (1.0 - zoom_q2_db_.x_max / HYDROGEN_REST_FREQ_MHZ);
                const double v_b = SPEED_OF_LIGHT_KMS * (1.0 - zoom_q2_db_.x_min / HYDROGEN_REST_FREQ_MHZ);
                zoom_cal_spec_.x_active = true;
                zoom_cal_spec_.x_min = std::min(v_a, v_b);
                zoom_cal_spec_.x_max = std::max(v_a, v_b);
                zoom_cal_spec_.sync_active();
            }
        } else if (open_from_quad == 3) {
            copy_zoom_view(zoom_cal_spec_, zoom_q3_cal_);
        } else if (open_from_quad == 4) {
            copy_zoom_view(zoom_waterfall_, zoom_q4_wf_);
        }
    }
}

void UiAnalyzePanel::update_waterfall_texture(ID3D11DeviceContext* ctx, const std::shared_ptr<const AnalysisSnapshot>& snap) {
    if (!d3d_device_ || !ctx || !snap || !snap->stream_data) return;
    const auto& sd = *snap->stream_data;
    if (sd.wf_tex_w <= 0 || sd.wf_tex_h <= 0 || sd.wf_norm_u8.empty()) {
        return;
    }

    if (active_lut256_.size() < 256) {
        active_lut256_ = ui_obs::build_colormap_lut256(ui_colormap_idx_);
    }

    const int w = sd.wf_tex_w;
    const int h = sd.wf_tex_h;

    // Primary Path: GPU Direct3D 11 Compute Shader Colormap (R8_UINT upload ONCE per stream_id;
    // palette changes dispatch CS in <0.05 ms with ZERO 8 MB CPU re-upload!)
    if (gpu_wf_.is_ready()) {
        const bool need_upload = (gpu_wf_stream_id_ == 0 || gpu_wf_stream_id_ != sd.stream_id ||
                                  gpu_wf_tex_w_ != w || gpu_wf_tex_h_ != h || !gpu_wf_.output_srv());
        const bool need_colormap = need_upload || (gpu_wf_colormap_idx_ != ui_colormap_idx_);
        if (!need_upload && !need_colormap) {
            return;
        }

        bool gpu_ok = true;
        if (need_upload) {
            gpu_ok = gpu_wf_.upload_analyze_u8(ctx, sd.wf_norm_u8.data(), w, h);
            if (gpu_ok) {
                gpu_wf_stream_id_ = sd.stream_id;
                gpu_wf_tex_w_ = w;
                gpu_wf_tex_h_ = h;
            }
        }
        if (gpu_ok && need_colormap) {
            gpu_ok = gpu_wf_.apply_analyze_colormap(ctx, active_lut256_.data());
            if (gpu_ok) {
                gpu_wf_colormap_idx_ = ui_colormap_idx_;
            }
        }
        if (gpu_ok && gpu_wf_.output_srv()) {
            return;
        }
        gpu_wf_stream_id_ = 0;
        gpu_wf_colormap_idx_ = -1;
    }

    // Fallback Path: CPU LUT expansion into dynamic RGBA8 texture (FL < 11_0 or d3dcompiler unavailable)
    // Fast early-out: Stage-B live re-fits share the exact same monotonic stream_id -> ZERO GPU re-upload!
    if (waterfall_texture_ && waterfall_srv_ &&
        last_uploaded_stream_id_ != 0 && last_uploaded_stream_id_ == sd.stream_id &&
        last_colormap_idx_ == ui_colormap_idx_ &&
        tex_width_ == w && tex_height_ == h) {
        return;
    }

    if (!waterfall_texture_ || !waterfall_srv_ || tex_width_ != w || tex_height_ != h) {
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
            const HRESULT hr_srv = d3d_device_->CreateShaderResourceView(waterfall_texture_, &srv_desc, &waterfall_srv_);
            if (SUCCEEDED(hr_srv) && waterfall_srv_) {
                tex_width_ = w;
                tex_height_ = h;
            } else {
                release_cpu_waterfall_texture();
            }
        }
    }

    if (waterfall_texture_ && waterfall_srv_) {
        const uint32_t* lut = active_lut256_.data();
        const uint8_t* src = sd.wf_norm_u8.data();

        D3D11_MAPPED_SUBRESOURCE mapped{};
        if (SUCCEEDED(ctx->Map(waterfall_texture_, 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) {
            uint8_t* dst = static_cast<uint8_t*>(mapped.pData);
            for (int y = 0; y < h; ++y) {
                const uint8_t* srow = src + static_cast<size_t>(y) * static_cast<size_t>(w);
                uint32_t* drow = reinterpret_cast<uint32_t*>(dst + static_cast<size_t>(y) * mapped.RowPitch);
                for (int x = 0; x < w; ++x) {
                    drow[x] = lut[srow[x]];
                }
            }
            ctx->Unmap(waterfall_texture_, 0);
            last_uploaded_stream_id_ = sd.stream_id;
            last_colormap_idx_ = ui_colormap_idx_;
        }
    }
}

} // namespace astro
