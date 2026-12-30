#pragma once

#include "sdr_controller.h"
#include "dsp_pipeline.h"
#include "cs16_writer.h"
#include "waterfall.h"
#include "gpu_waterfall_d3d11.h"
#include "app_state.h"
#include "ui_observatory.h"

#include <d3d11.h>
#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

class UiRecordPanel {
public:
    UiRecordPanel(SdrController& controller, DspPipeline& dsp, Cs16Writer& writer, Waterfall& waterfall, AppState& app_state);
    ~UiRecordPanel();

    void set_fonts(const ui_obs::UiFonts& fonts) { fonts_ = fonts; }
    void init_d3d_resources(ID3D11Device* device);
    void release_d3d_resources();

    void render_panel(ID3D11DeviceContext* context, float width, float height);

    void set_frequency(uint64_t freq_hz);
    void step_frequency(int64_t delta_hz);
    void sync_device_selection();
    void sync_recording_state();

private:
    struct DeviceEntry {
        std::string label;
        bool is_virtual = true;
        uint32_t hw_index = 0;
    };

    enum class BgCalState {
        Idle = 0,
        Settling,
        Integrating
    };

    void refresh_devices();
    float snap_gain_to_valid(float requested_db) const;
    void sync_hardware_state();
    void update_preset_match(uint64_t freq_hz);

    void start_bg_calibration();
    void tick_bg_calibration();
    void abort_bg_calibration(bool restore_freq = true);

    void set_display_mode(astro::LiveDisplayMode mode);
    void clear_waterfall_history();
    void set_record_duration_s(float seconds);

    void render_top_ribbon(float width, float height);
    void render_sidebar(float width, float height);
    void render_device_card();
    void render_radio_card();
    void render_dsp_card();
    void render_recording_card();
    void render_bias_tee_modal();

    void render_display_area(ID3D11DeviceContext* context, float width, float height);
    void render_spectrum_card(float width, float height);
    void render_waterfall_card(ID3D11DeviceContext* context, float width, float height);
    void release_cpu_waterfall_texture();
    ID3D11ShaderResourceView* update_waterfall_texture(
        ID3D11DeviceContext* context,
        int target_w,
        int target_h,
        const std::vector<float>* new_row_src,
        float wf_min,
        float wf_max
    );
    void render_segmented_lo_tuner(float box_h, bool locked);
    void apply_tuned_frequency_hz(double new_freq_hz);
    void auto_fit_db_range();
    void update_active_trace_and_autoscale(bool has_new_fft, uint64_t f_hz, uint32_t rate_hz);
    void update_peak_hold(double center_hz, double rate_hz, const std::vector<float>& active_trace);

    SdrController& sdr_;
    DspPipeline& dsp_;
    Cs16Writer& writer_;
    Waterfall& waterfall_;
    AppState& app_state_;
    ui_obs::UiFonts fonts_;

    // DirectX 11 GPU compute waterfall & dynamic-texture CPU fallback
    ID3D11Device* d3d_device_ = nullptr;
    astro::GpuWaterfallRendererD3D11 gpu_wf_;
    ID3D11Texture2D* waterfall_texture_ = nullptr;
    ID3D11ShaderResourceView* waterfall_srv_ = nullptr;
    int tex_width_ = 0;
    int tex_height_ = 0;
    uint64_t wf_uploaded_rev_ = 0;
    std::vector<float> wf_row_scratch_;
    bool gpu_wf_need_clear_ = false;
    bool gpu_wf_need_recolor_ = false;
    bool wf_has_rows_ = false;
    int wf_active_height_ = SdrConstants::DEFAULT_WATERFALL_HEIGHT;
    uint64_t wf_last_center_freq_hz_ = 0;
    uint32_t wf_last_sample_rate_hz_ = 0;
    astro::LiveDisplayMode wf_last_display_mode_ = astro::LiveDisplayMode::RawDbfs;
    float wf_last_min_val_ = SdrConstants::DEFAULT_FFT_MIN_DB;
    float wf_last_max_val_ = SdrConstants::DEFAULT_FFT_MAX_DB;
    int wf_last_palette_idx_ = -1;

    // Hardware & Simulator entries
    std::vector<DeviceEntry> device_entries_;
    int selected_device_idx_ = 0;
    std::vector<float> valid_gains_;
    std::string device_status_text_;
    std::vector<std::string> cached_blockers_;
    std::chrono::steady_clock::time_point last_blocker_check_{};
    std::chrono::steady_clock::time_point last_status_poll_{};

    // Radio tuning & frontend parameters (optimistic target synced with async SDR hardware)
    uint64_t target_freq_hz_ = SdrConstants::DEFAULT_CENTER_FREQ_HZ;
    bool pending_freq_sync_ = false;
    std::chrono::steady_clock::time_point last_freq_req_time_{};
    bool pending_bias_tee_sync_ = false;
    bool pending_bias_tee_target_ = false;
    std::chrono::steady_clock::time_point last_bias_req_time_{};

    char tune_input_buf_[32] = "1420.500000";
    int selected_preset_idx_ = 0;
    int selected_sample_rate_idx_ = 2; // 2.4 Msps
    int ppm_correction_ = 0;
    float lna_gain_db_ = SdrConstants::DEFAULT_GAIN_DB;
    bool agc_enabled_ = false;
    bool bias_tee_enabled_ = false;
    bool open_bias_modal_ = false;

    // FFT, Live Display Mode & Auto-Scale controls
    int selected_fft_size_idx_ = 1; // 4096
    astro::LiveDisplayMode display_mode_ = astro::LiveDisplayMode::RawDbfs;
    bool auto_scale_y_ = true;
    bool auto_scale_snap_next_ = true;
    bool show_live_bg_overlay_ = true;
    float fft_max_db_ = SdrConstants::DEFAULT_FFT_MAX_DB;
    float fft_min_db_ = SdrConstants::DEFAULT_FFT_MIN_DB;
    float flat_min_db_ = -1.5f;
    float flat_max_db_ = 4.0f;
    float kelvin_min_k_ = -15.0f;
    float kelvin_max_k_ = 60.0f;
    double live_tsys_k_ = 100.0;
    float avg_factor_ = SdrConstants::DEFAULT_AVG_FACTOR;
    int selected_palette_idx_ = 1; // Viridis
    bool show_waterfall_ = true;
    bool fill_spectrum_ = true;
    bool show_hw_options_ = false;
    bool show_display_options_ = false;

    // 1-Click Auto Frequency-Switch Background Calibration state machine
    BgCalState bg_cal_state_ = BgCalState::Idle;
    uint64_t bg_cal_saved_fc_hz_ = 0;
    uint64_t bg_cal_off_fc_hz_ = 0;
    std::chrono::steady_clock::time_point bg_cal_stage_start_{};

    // Recording settings, timed auto-analyze handoff & live telemetry
    char record_prefix_buf_[64] = "hi_21cm";
    char record_dur_buf_[24] = "";
    float record_duration_s_ = 0.0f;
    bool auto_analyze_on_finish_ = true;
    bool recording_started_timed_ = false;
    bool manual_stop_requested_ = false;
    RecordingStats last_stats_;
    std::chrono::steady_clock::time_point last_stats_time_{};
    std::chrono::steady_clock::time_point last_wf_update_time_{};

    // Cached spectrum traces, peak-hold envelope & preallocated scratch buffers
    std::vector<float> spectrum_data_;
    std::vector<float> live_bg_data_;
    std::vector<float> flattened_data_;
    std::vector<float> kelvin_data_;
    std::vector<ImVec2> trace_scratch_;
    std::vector<ImVec2> bg_scratch_;
    std::vector<float> peak_hold_data_;
    std::vector<ImVec2> peak_scratch_;
    bool pending_wf_sample_ = false;
    double peak_freq_hz_ = 0.0;
    float peak_dbfs_ = -110.0f;
    double active_peak_freq_hz_ = 0.0;
    float active_peak_val_ = -110.0f;
    bool has_hi_kelvin_peak_ = false;
    float hi_kelvin_peak_k_ = 0.0f;
    bool show_peak_hold_ = false;
    double peak_hold_freq_hz_ = 0.0;
    double peak_hold_rate_hz_ = 0.0;
    astro::LiveDisplayMode peak_hold_mode_ = astro::LiveDisplayMode::RawDbfs;
    size_t peak_hold_bins_ = 0;
    float peak_hold_max_val_ = -110.0f;

    // Inline segmented LO edit, deferred single-click guard & cross-plot cursor sync
    bool editing_freq_inline_ = false;
    bool focus_freq_inline_ = false;
    bool has_pending_digit_click_ = false;
    int pending_digit_idx_ = -1;
    double pending_digit_step_hz_ = 0.0;
    double pending_digit_click_time_ = -10.0;
    std::chrono::steady_clock::time_point freq_range_err_until_{};
    bool hover_spec_active_ = false;
    double hover_spec_freq_mhz_ = 0.0;
    bool hover_wf_active_ = false;
    double hover_wf_freq_mhz_ = 0.0;
    float wf_row_dt_s_ = 0.033f;
    ImVec2 last_spec_toolbar_min_{0.0f, 0.0f};
    ImVec2 last_spec_toolbar_max_{0.0f, 0.0f};

    // Synchronized Live SDR X-Zoom (normalized [0, 1] passband span) + per-panel interaction state
    ui_obs::PlotZoomState live_zoom_;
    ui_obs::PlotZoomState spec_interact_zoom_;
    ui_obs::PlotZoomState wf_interact_zoom_;
    double context_tune_freq_mhz_ = 0.0;
};
