#include "baseline_fitter.h"
#include "simd_dsp.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace astro {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kTwoPi = 6.28318530717958647692;
constexpr double kSqrt2Minus1 = 0.41421356237309504880;
constexpr double kTwicingCutoffFactor = 1.1795;

double median_of_inplace(std::vector<double>& v) {
    if (v.empty()) return 0.0;
    const size_t n = v.size();
    const size_t mid = n / 2;
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid), v.end());
    if (n % 2 != 0) {
        return v[mid];
    }
    auto left_max = std::max_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid));
    return 0.5 * (*left_max + v[mid]);
}

double quantile_sorted(const std::vector<double>& sorted_vals, double q) {
    if (sorted_vals.empty()) return 0.0;
    if (sorted_vals.size() == 1) return sorted_vals[0];
    const double clamped_q = std::clamp(q, 0.0, 1.0);
    const double pos = clamped_q * static_cast<double>(sorted_vals.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = std::min(sorted_vals.size() - 1, lo + 1);
    const double frac = pos - static_cast<double>(lo);
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]);
}

bool solve_3x3(const double A_in[3][3], const double b_in[3], double x_out[3]) {
    double M[3][4];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) M[r][c] = A_in[r][c];
        M[r][3] = b_in[r];
    }

    for (int col = 0; col < 3; ++col) {
        int piv = col;
        double max_abs = std::abs(M[col][col]);
        for (int r = col + 1; r < 3; ++r) {
            const double a = std::abs(M[r][col]);
            if (a > max_abs) {
                max_abs = a;
                piv = r;
            }
        }
        if (!std::isfinite(max_abs) || max_abs < 1e-14) return false;
        if (piv != col) {
            for (int c = col; c < 4; ++c) std::swap(M[col][c], M[piv][c]);
        }
        const double inv_piv = 1.0 / M[col][col];
        for (int r = col + 1; r < 3; ++r) {
            const double factor = M[r][col] * inv_piv;
            for (int c = col + 1; c < 4; ++c) {
                M[r][c] -= factor * M[col][c];
            }
            M[r][col] = 0.0;
        }
    }

    for (int r = 2; r >= 0; --r) {
        double sum = M[r][3];
        for (int c = r + 1; c < 3; ++c) sum -= M[r][c] * x_out[c];
        if (!std::isfinite(M[r][r]) || std::abs(M[r][r]) < 1e-14) return false;
        x_out[r] = sum / M[r][r];
        if (!std::isfinite(x_out[r])) return false;
    }
    return true;
}

// Smooth, C1-continuous, bounded tangent extrapolation away from a passband edge.
// sign_dir = -1.0 when extrapolating to the left (x < x_edge, dist_pos = x_edge - x > 0)
// sign_dir = +1.0 when extrapolating to the right (x > x_edge, dist_pos = x - x_edge > 0)
inline double smooth_tangent_extrap(
    double y_edge,
    double slope_per_unit,
    double dist_pos,
    double sign_dir,
    double scale_len,
    double max_excursion
) {
    if (dist_pos <= 0.0 || std::abs(slope_per_unit) < 1e-15) return y_edge;
    double eff_scale = std::max(1e-6, scale_len);
    const double abs_slope = std::abs(slope_per_unit);
    if (abs_slope * eff_scale > max_excursion) {
        eff_scale = max_excursion / abs_slope;
    }
    return y_edge + sign_dir * slope_per_unit * eff_scale * std::tanh(dist_pos / eff_scale);
}

// Compact L1/L2-resident Chunked Householder QR least-squares solver.
// Mathematically identical to full-matrix Householder QR (preserves condition number kappa(A),
// NOT kappa(A)^2) with O(p * 256) memory footprint regardless of N_fft.
struct ChunkedHouseholderQR {
    static constexpr int kBlockRows = 256;
    int p = 0;
    int cols = 0;
    int max_rows = 0;
    int cur_rows = 0;
    double rss = 0.0;
    std::vector<double> buf;

    void reset(int num_cols) {
        p = num_cols;
        cols = p + 1;
        max_rows = p + kBlockRows;
        cur_rows = p;
        rss = 0.0;
        buf.assign(static_cast<size_t>(max_rows) * static_cast<size_t>(cols), 0.0);
    }

    void flush() {
        if (cur_rows <= p || p <= 0) return;
        double* M = buf.data();
        for (int col = 0; col < p; ++col) {
            double tail_norm2 = 0.0;
            for (int r = col + 1; r < cur_rows; ++r) {
                const double val = M[r * cols + col];
                tail_norm2 += val * val;
            }
            if (tail_norm2 <= 1e-30) continue;

            const double x0 = M[col * cols + col];
            const double norm = std::sqrt(x0 * x0 + tail_norm2);
            const double alpha = (x0 >= 0.0) ? -norm : norm;
            const double v0 = x0 - alpha;
            const double v_norm2 = v0 * v0 + tail_norm2;
            if (v_norm2 <= 1e-30) continue;

            const double beta = 2.0 / v_norm2;
            M[col * cols + col] = alpha;

            double dots_stack[32];
            std::vector<double> dots_heap;
            double* dots = dots_stack;
            if (cols > 32) {
                dots_heap.resize(static_cast<size_t>(cols), 0.0);
                dots = dots_heap.data();
            }

            double* row_col = M + col * cols;
            for (int c = col + 1; c < cols; ++c) {
                dots[c] = v0 * row_col[c];
            }
            for (int r = col + 1; r < cur_rows; ++r) {
                const double* row_r = M + r * cols;
                const double mr = row_r[col];
                for (int c = col + 1; c < cols; ++c) {
                    dots[c] += mr * row_r[c];
                }
            }
            for (int c = col + 1; c < cols; ++c) {
                dots[c] *= beta;
                row_col[c] -= dots[c] * v0;
            }
            for (int r = col + 1; r < cur_rows; ++r) {
                double* row_r = M + r * cols;
                const double mr = row_r[col];
                for (int c = col + 1; c < cols; ++c) {
                    row_r[c] -= dots[c] * mr;
                }
            }
        }

        // Accumulate exact residual sum of squares from rows [p .. cur_rows - 1]
        for (int r = p; r < cur_rows; ++r) {
            const double rv = M[r * cols + p];
            rss += rv * rv;
        }

        // Restore clean zero strict lower triangle of upper-triangular factor R
        for (int r = 1; r < p; ++r) {
            for (int c = 0; c < r; ++c) {
                M[r * cols + c] = 0.0;
            }
        }
        cur_rows = p;
    }

    inline void add_row(const double* phi, double y, double sqrt_w) {
        if (sqrt_w <= 0.0) return;
        double* dst = buf.data() + static_cast<size_t>(cur_rows) * static_cast<size_t>(cols);
        for (int c = 0; c < p; ++c) {
            dst[c] = sqrt_w * phi[c];
        }
        dst[p] = sqrt_w * y;
        ++cur_rows;
        if (cur_rows == max_rows) {
            flush();
        }
    }

    inline void add_reg_diag(int col_idx, double reg_weight) {
        if (col_idx < 0 || col_idx >= p || reg_weight <= 0.0) return;
        double* dst = buf.data() + static_cast<size_t>(cur_rows) * static_cast<size_t>(cols);
        std::fill_n(dst, cols, 0.0);
        dst[col_idx] = reg_weight;
        ++cur_rows;
        if (cur_rows == max_rows) {
            flush();
        }
    }

    bool solve(double* out_coeffs, double* out_rss = nullptr) {
        flush();
        const double* M = buf.data();
        for (int r = p - 1; r >= 0; --r) {
            double sum = M[r * cols + p];
            for (int c = r + 1; c < p; ++c) {
                sum -= M[r * cols + c] * out_coeffs[c];
            }
            const double diag = M[r * cols + r];
            if (std::abs(diag) < 1e-13) {
                out_coeffs[r] = 0.0;
            } else {
                out_coeffs[r] = sum / diag;
            }
        }
        if (out_rss) *out_rss = rss;
        return true;
    }
};

inline void eval_chebyshev_basis(double u, int deg, double* T) {
    T[0] = 1.0;
    if (deg >= 1) T[1] = u;
    const double two_u = 2.0 * u;
    for (int k = 2; k <= deg; ++k) {
        T[k] = two_u * T[k - 1] - T[k - 2];
    }
}

inline double eval_chebyshev_clenshaw(double u, const double* c, int deg) {
    double b1 = 0.0;
    double b2 = 0.0;
    const double two_u = 2.0 * u;
    for (int k = deg; k >= 1; --k) {
        const double b0 = two_u * b1 - b2 + c[k];
        b2 = b1;
        b1 = b0;
    }
    return u * b1 - b2 + c[0];
}

// Exact derivative of sum_{k=0..deg} c_k T_k(u) at u = sign_pm1 (+1 or -1):
// T_k'(+1) = k^2, T_k'(-1) = (-1)^(k-1) * k^2
inline double eval_chebyshev_endpoint_deriv(const double* c, int deg, double sign_pm1) {
    double deriv = 0.0;
    double sgn = 1.0;
    for (int k = 1; k <= deg; ++k) {
        deriv += sgn * static_cast<double>(k * k) * c[k];
        sgn *= sign_pm1;
    }
    return deriv;
}

// Double-precision AVX2+FMA Stockham Auto-Sort Complex FFT (Radix-4 first pass + Radix-2 upper passes).
// Twiddles stored with +sin for inverse; forward uses -sin. Unscaled on inverse.
struct DoubleFftPlan {
    int n = 0;
    std::vector<double> st_wr;
    std::vector<double> st_wi;
    std::vector<int> st_s;
    std::vector<double> re_a, im_a, re_b, im_b;

    void prepare(int nfft) {
        if (n == nfft) return;
        n = nfft;
        re_a.resize(static_cast<size_t>(nfft));
        im_a.resize(static_cast<size_t>(nfft));
        re_b.resize(static_cast<size_t>(nfft));
        im_b.resize(static_cast<size_t>(nfft));
        st_wr.clear();
        st_wi.clear();
        st_s.clear();

        for (int s = 4; s < nfft; s <<= 1) {
            st_s.push_back(s);
            const double base_ang = kTwoPi / static_cast<double>(2 * s);
            for (int j = 0; j < s; ++j) {
                const double ang = base_ang * static_cast<double>(j);
                st_wr.push_back(std::cos(ang));
                st_wi.push_back(std::sin(ang));
            }
        }
    }

    void run(const double* __restrict in_re, const double* __restrict in_im,
             double* __restrict out_re, double* __restrict out_im, bool inverse) {
        const int M = n / 4;
        double* dst_r = st_s.empty() ? out_re : re_a.data();
        double* dst_i = st_s.empty() ? out_im : im_a.data();
        double* alt_r = re_b.data();
        double* alt_i = im_b.data();

#if defined(__AVX2__)
        if (M >= 4) {
            for (int k = 0; k < M; k += 4) {
                __m256d x0r = _mm256_loadu_pd(in_re + 0 * M + k), x0i = _mm256_loadu_pd(in_im + 0 * M + k);
                __m256d x1r = _mm256_loadu_pd(in_re + 1 * M + k), x1i = _mm256_loadu_pd(in_im + 1 * M + k);
                __m256d x2r = _mm256_loadu_pd(in_re + 2 * M + k), x2i = _mm256_loadu_pd(in_im + 2 * M + k);
                __m256d x3r = _mm256_loadu_pd(in_re + 3 * M + k), x3i = _mm256_loadu_pd(in_im + 3 * M + k);

                __m256d t0r = _mm256_add_pd(x0r, x2r), t0i = _mm256_add_pd(x0i, x2i);
                __m256d t1r = _mm256_sub_pd(x0r, x2r), t1i = _mm256_sub_pd(x0i, x2i);
                __m256d t2r = _mm256_add_pd(x1r, x3r), t2i = _mm256_add_pd(x1i, x3i);
                __m256d t3r = _mm256_sub_pd(x1r, x3r), t3i = _mm256_sub_pd(x1i, x3i);

                __m256d y0r = _mm256_add_pd(t0r, t2r), y0i = _mm256_add_pd(t0i, t2i);
                __m256d y2r = _mm256_sub_pd(t0r, t2r), y2i = _mm256_sub_pd(t0i, t2i);
                __m256d y1r, y1i, y3r, y3i;
                if (inverse) {
                    y1r = _mm256_sub_pd(t1r, t3i); y1i = _mm256_add_pd(t1i, t3r);
                    y3r = _mm256_add_pd(t1r, t3i); y3i = _mm256_sub_pd(t1i, t3r);
                } else {
                    y1r = _mm256_add_pd(t1r, t3i); y1i = _mm256_sub_pd(t1i, t3r);
                    y3r = _mm256_sub_pd(t1r, t3i); y3i = _mm256_add_pd(t1i, t3r);
                }

                auto transpose4x4 = [](__m256d& r0, __m256d& r1, __m256d& r2, __m256d& r3) {
                    __m256d u0 = _mm256_unpacklo_pd(r0, r1);
                    __m256d u1 = _mm256_unpackhi_pd(r0, r1);
                    __m256d u2 = _mm256_unpacklo_pd(r2, r3);
                    __m256d u3 = _mm256_unpackhi_pd(r2, r3);
                    r0 = _mm256_permute2f128_pd(u0, u2, 0x20);
                    r1 = _mm256_permute2f128_pd(u1, u3, 0x20);
                    r2 = _mm256_permute2f128_pd(u0, u2, 0x31);
                    r3 = _mm256_permute2f128_pd(u1, u3, 0x31);
                };
                transpose4x4(y0r, y1r, y2r, y3r);
                transpose4x4(y0i, y1i, y2i, y3i);

                _mm256_storeu_pd(dst_r + 4 * (k + 0), y0r); _mm256_storeu_pd(dst_i + 4 * (k + 0), y0i);
                _mm256_storeu_pd(dst_r + 4 * (k + 1), y1r); _mm256_storeu_pd(dst_i + 4 * (k + 1), y1i);
                _mm256_storeu_pd(dst_r + 4 * (k + 2), y2r); _mm256_storeu_pd(dst_i + 4 * (k + 2), y2i);
                _mm256_storeu_pd(dst_r + 4 * (k + 3), y3r); _mm256_storeu_pd(dst_i + 4 * (k + 3), y3i);
            }
        } else
#endif
        {
            for (int k = 0; k < M; ++k) {
                const double x0r = in_re[0 * M + k], x0i = in_im[0 * M + k];
                const double x1r = in_re[1 * M + k], x1i = in_im[1 * M + k];
                const double x2r = in_re[2 * M + k], x2i = in_im[2 * M + k];
                const double x3r = in_re[3 * M + k], x3i = in_im[3 * M + k];
                const double t0r = x0r + x2r, t0i = x0i + x2i;
                const double t1r = x0r - x2r, t1i = x0i - x2i;
                const double t2r = x1r + x3r, t2i = x1i + x3i;
                const double t3r = x1r - x3r, t3i = x1i - x3i;
                dst_r[4 * k + 0] = t0r + t2r; dst_i[4 * k + 0] = t0i + t2i;
                dst_r[4 * k + 2] = t0r - t2r; dst_i[4 * k + 2] = t0i - t2i;
                if (inverse) {
                    dst_r[4 * k + 1] = t1r - t3i; dst_i[4 * k + 1] = t1i + t3r;
                    dst_r[4 * k + 3] = t1r + t3i; dst_i[4 * k + 3] = t1i - t3r;
                } else {
                    dst_r[4 * k + 1] = t1r + t3i; dst_i[4 * k + 1] = t1i - t3r;
                    dst_r[4 * k + 3] = t1r - t3i; dst_i[4 * k + 3] = t1i + t3r;
                }
            }
        }

        double* cur_r = dst_r;
        double* cur_i = dst_i;
        double* nxt_r = alt_r;
        double* nxt_i = alt_i;
        const int half_n = n >> 1;
        size_t tw_off = 0;

        for (size_t st = 0; st < st_s.size(); ++st) {
            const int s = st_s[st];
            const int rem = n / (2 * s);
            const double* wr_ptr = st_wr.data() + tw_off;
            const double* wi_ptr = st_wi.data() + tw_off;
            tw_off += static_cast<size_t>(s);

            const bool is_last = (st + 1 == st_s.size());
            double* write_r = is_last ? out_re : nxt_r;
            double* write_i = is_last ? out_im : nxt_i;

            for (int k = 0; k < rem; ++k) {
                const int in_off = k * s;
                const int out_off = k * (2 * s);
                int j = 0;
#if defined(__AVX2__)
                for (; j + 4 <= s; j += 4) {
                    __m256d ar = _mm256_loadu_pd(cur_r + in_off + j);
                    __m256d ai = _mm256_loadu_pd(cur_i + in_off + j);
                    __m256d br0 = _mm256_loadu_pd(cur_r + in_off + half_n + j);
                    __m256d bi0 = _mm256_loadu_pd(cur_i + in_off + half_n + j);
                    __m256d wr = _mm256_loadu_pd(wr_ptr + j);
                    __m256d wi = _mm256_loadu_pd(wi_ptr + j);
                    __m256d br, bi;
                    if (inverse) {
#if SIMD_HAS_FMA
                        br = _mm256_fmsub_pd(br0, wr, _mm256_mul_pd(bi0, wi));
                        bi = _mm256_fmadd_pd(br0, wi, _mm256_mul_pd(bi0, wr));
#else
                        br = _mm256_sub_pd(_mm256_mul_pd(br0, wr), _mm256_mul_pd(bi0, wi));
                        bi = _mm256_add_pd(_mm256_mul_pd(br0, wi), _mm256_mul_pd(bi0, wr));
#endif
                    } else {
#if SIMD_HAS_FMA
                        br = _mm256_fmadd_pd(br0, wr, _mm256_mul_pd(bi0, wi));
                        bi = _mm256_fmsub_pd(bi0, wr, _mm256_mul_pd(br0, wi));
#else
                        br = _mm256_add_pd(_mm256_mul_pd(br0, wr), _mm256_mul_pd(bi0, wi));
                        bi = _mm256_sub_pd(_mm256_mul_pd(bi0, wr), _mm256_mul_pd(br0, wi));
#endif
                    }
                    _mm256_storeu_pd(write_r + out_off + j,     _mm256_add_pd(ar, br));
                    _mm256_storeu_pd(write_i + out_off + j,     _mm256_add_pd(ai, bi));
                    _mm256_storeu_pd(write_r + out_off + s + j, _mm256_sub_pd(ar, br));
                    _mm256_storeu_pd(write_i + out_off + s + j, _mm256_sub_pd(ai, bi));
                }
#endif
                for (; j < s; ++j) {
                    const double ar = cur_r[in_off + j], ai = cur_i[in_off + j];
                    const double br0 = cur_r[in_off + half_n + j], bi0 = cur_i[in_off + half_n + j];
                    const double wr = wr_ptr[j], wi = wi_ptr[j];
                    const double br = inverse ? (br0 * wr - bi0 * wi) : (br0 * wr + bi0 * wi);
                    const double bi = inverse ? (br0 * wi + bi0 * wr) : (bi0 * wr - br0 * wi);
                    write_r[out_off + j]     = ar + br;
                    write_i[out_off + j]     = ai + bi;
                    write_r[out_off + s + j] = ar - br;
                    write_i[out_off + s + j] = ai - bi;
                }
            }
            if (!is_last) {
                std::swap(cur_r, nxt_r);
                std::swap(cur_i, nxt_i);
            }
        }
    }
};

// Fill padded signal [0 .. n + 2*radius - 1] with smooth edge-slope continuation, flat clamp, or zero padding
void fill_padded_signal(
    const std::vector<double>& input,
    int radius,
    bool slope_pad,
    double* dst,
    bool zero_pad = false
) {
    const int n = static_cast<int>(input.size());
    std::memcpy(dst + radius, input.data(), static_cast<size_t>(n) * sizeof(double));

    if (zero_pad) {
        std::fill_n(dst, radius, 0.0);
        std::fill_n(dst + radius + n, radius, 0.0);
        return;
    }

    if (!slope_pad || n < 4) {
        std::fill_n(dst, radius, input.front());
        std::fill_n(dst + radius + n, radius, input.back());
        return;
    }

    const int K = std::clamp(n / 64, 2, 16);
    const double mean_k = 0.5 * static_cast<double>(K - 1);
    const double var_k = static_cast<double>(K) * (static_cast<double>(K) * static_cast<double>(K) - 1.0) / 12.0;
    const double inv_var = (var_k > 1e-12) ? (1.0 / var_k) : 0.0;

    // Left edge linear fit over [0 .. K - 1]
    double sum_yl = 0.0, sum_xyl = 0.0;
    for (int k = 0; k < K; ++k) {
        const double y = input[static_cast<size_t>(k)];
        sum_yl += y;
        sum_xyl += (static_cast<double>(k) - mean_k) * y;
    }
    const double s_l = sum_xyl * inv_var;
    const double a_l = (sum_yl / static_cast<double>(K)) - s_l * mean_k;

    // Right edge linear fit over [n - K .. n - 1]
    double sum_yr = 0.0, sum_xyr = 0.0;
    for (int k = 0; k < K; ++k) {
        const double y = input[static_cast<size_t>(n - K + k)];
        sum_yr += y;
        sum_xyr += (static_cast<double>(k) - mean_k) * y;
    }
    const double s_r = sum_xyr * inv_var;
    const double a_r = (sum_yr / static_cast<double>(K)) + s_r * (static_cast<double>(K - 1) - mean_k);

    const double pad_scale = std::max(32.0, static_cast<double>(radius));
    for (int j = 1; j <= radius; ++j) {
        dst[radius - j] = smooth_tangent_extrap(a_l, s_l, static_cast<double>(j), -1.0, pad_scale * 2.0, 20.0);
        dst[radius + n - 1 + j] = smooth_tangent_extrap(a_r, s_r, static_cast<double>(j), +1.0, pad_scale * 2.0, 20.0);
    }
}

// Symmetric 1D convolution with O(N log N) AVX2+FMA DoubleFftPlan for radius > 24
// and direct vectorized AVX2+FMA loop for radius <= 24.
std::vector<double> convolve_symmetric_kernel_1d(
    const std::vector<double>& input,
    const std::vector<double>& half_kernel,
    bool slope_pad,
    bool zero_pad = false
) {
    const int n = static_cast<int>(input.size());
    const int radius = static_cast<int>(half_kernel.size()) - 1;
    if (n < 2 || radius <= 0) return input;

    std::vector<double> output(static_cast<size_t>(n));
    const double* hk = half_kernel.data();

    if (radius > 24) {
        const int L = n + 2 * radius;
        int nfft = 64;
        while (nfft < L) nfft <<= 1;

        thread_local DoubleFftPlan plan;
        thread_local std::vector<double> cached_hk;
        thread_local std::vector<double> k_spec_re, k_spec_im;
        thread_local std::vector<double> sig_re, sig_im, s_re, s_im, out_re, out_im;
        thread_local int cached_nfft = 0;

        plan.prepare(nfft);
        sig_re.resize(static_cast<size_t>(nfft));
        sig_im.resize(static_cast<size_t>(nfft));
        s_re.resize(static_cast<size_t>(nfft));
        s_im.resize(static_cast<size_t>(nfft));
        out_re.resize(static_cast<size_t>(nfft));
        out_im.resize(static_cast<size_t>(nfft));

        const bool kernel_matches =
            (cached_nfft == nfft) &&
            (cached_hk.size() == half_kernel.size()) &&
            (std::memcmp(cached_hk.data(), half_kernel.data(), half_kernel.size() * sizeof(double)) == 0);

        if (!kernel_matches) {
            cached_nfft = nfft;
            cached_hk = half_kernel;
            k_spec_re.resize(static_cast<size_t>(nfft));
            k_spec_im.resize(static_cast<size_t>(nfft));

            const double inv_nfft = 1.0 / static_cast<double>(nfft);
            std::fill(sig_re.begin(), sig_re.end(), 0.0);
            std::fill(sig_im.begin(), sig_im.end(), 0.0);
            sig_re[static_cast<size_t>(radius)] = hk[0] * inv_nfft;
            for (int m = 1; m <= radius; ++m) {
                const double w = hk[m] * inv_nfft;
                sig_re[static_cast<size_t>(radius - m)] = w;
                sig_re[static_cast<size_t>(radius + m)] = w;
            }
            plan.run(sig_re.data(), sig_im.data(), k_spec_re.data(), k_spec_im.data(), false);
        }

        fill_padded_signal(input, radius, slope_pad, sig_re.data(), zero_pad);
        std::fill_n(sig_re.data() + L, nfft - L, 0.0);
        std::fill_n(sig_im.data(), nfft, 0.0);

        plan.run(sig_re.data(), sig_im.data(), s_re.data(), s_im.data(), false);

        int idx = 0;
#if defined(__AVX2__)
        for (; idx + 4 <= nfft; idx += 4) {
            __m256d ar = _mm256_loadu_pd(s_re.data() + idx);
            __m256d ai = _mm256_loadu_pd(s_im.data() + idx);
            __m256d br = _mm256_loadu_pd(k_spec_re.data() + idx);
            __m256d bi = _mm256_loadu_pd(k_spec_im.data() + idx);
#if SIMD_HAS_FMA
            __m256d pr = _mm256_fmsub_pd(ar, br, _mm256_mul_pd(ai, bi));
            __m256d pi = _mm256_fmadd_pd(ar, bi, _mm256_mul_pd(ai, br));
#else
            __m256d pr = _mm256_sub_pd(_mm256_mul_pd(ar, br), _mm256_mul_pd(ai, bi));
            __m256d pi = _mm256_add_pd(_mm256_mul_pd(ar, bi), _mm256_mul_pd(ai, br));
#endif
            _mm256_storeu_pd(sig_re.data() + idx, pr);
            _mm256_storeu_pd(sig_im.data() + idx, pi);
        }
#endif
        for (; idx < nfft; ++idx) {
            const double ar = s_re[static_cast<size_t>(idx)];
            const double ai = s_im[static_cast<size_t>(idx)];
            const double br = k_spec_re[static_cast<size_t>(idx)];
            const double bi = k_spec_im[static_cast<size_t>(idx)];
            sig_re[static_cast<size_t>(idx)] = ar * br - ai * bi;
            sig_im[static_cast<size_t>(idx)] = ar * bi + ai * br;
        }

        plan.run(sig_re.data(), sig_im.data(), out_re.data(), out_im.data(), true);
        std::memcpy(output.data(), out_re.data() + 2 * radius, static_cast<size_t>(n) * sizeof(double));
        return output;
    }

    // Direct symmetric AVX2+FMA convolution for small kernels (radius <= 24)
    thread_local std::vector<double> tl_padded;
    const size_t pad_len = static_cast<size_t>(n) + 2ULL * static_cast<size_t>(radius);
    if (tl_padded.size() < pad_len) tl_padded.resize(pad_len);
    fill_padded_signal(input, radius, slope_pad, tl_padded.data(), zero_pad);

    const double* center_base = tl_padded.data() + radius;
    double* out = output.data();
    int i = 0;

#if defined(__AVX2__)
    const __m256d k0 = _mm256_set1_pd(hk[0]);
    for (; i + 8 <= n; i += 8) {
        const double* c = center_base + i;
        __m256d acc0 = _mm256_mul_pd(k0, _mm256_loadu_pd(c));
        __m256d acc1 = _mm256_mul_pd(k0, _mm256_loadu_pd(c + 4));
        for (int k = 1; k <= radius; ++k) {
            const __m256d kv = _mm256_set1_pd(hk[k]);
            const __m256d s0 = _mm256_add_pd(_mm256_loadu_pd(c - k), _mm256_loadu_pd(c + k));
            const __m256d s1 = _mm256_add_pd(_mm256_loadu_pd(c + 4 - k), _mm256_loadu_pd(c + 4 + k));
#if SIMD_HAS_FMA
            acc0 = _mm256_fmadd_pd(kv, s0, acc0);
            acc1 = _mm256_fmadd_pd(kv, s1, acc1);
#else
            acc0 = _mm256_add_pd(acc0, _mm256_mul_pd(kv, s0));
            acc1 = _mm256_add_pd(acc1, _mm256_mul_pd(kv, s1));
#endif
        }
        _mm256_storeu_pd(out + i, acc0);
        _mm256_storeu_pd(out + i + 4, acc1);
    }
    for (; i + 4 <= n; i += 4) {
        const double* c = center_base + i;
        __m256d acc = _mm256_mul_pd(k0, _mm256_loadu_pd(c));
        for (int k = 1; k <= radius; ++k) {
            const __m256d kv = _mm256_set1_pd(hk[k]);
            const __m256d s = _mm256_add_pd(_mm256_loadu_pd(c - k), _mm256_loadu_pd(c + k));
#if SIMD_HAS_FMA
            acc = _mm256_fmadd_pd(kv, s, acc);
#else
            acc = _mm256_add_pd(acc, _mm256_mul_pd(kv, s));
#endif
        }
        _mm256_storeu_pd(out + i, acc);
    }
#endif
    for (; i < n; ++i) {
        const double* c = center_base + i;
        double acc = hk[0] * c[0];
        for (int k = 1; k <= radius; ++k) {
            acc += hk[k] * (c[-k] + c[k]);
        }
        out[i] = acc;
    }
    return output;
}

std::vector<double> gaussian_smooth_1d(const std::vector<double>& input, double sigma, bool slope_pad = true) {
    if (sigma <= 0.0 || input.size() < 3) return input;
    const int radius = std::max(1, static_cast<int>(std::ceil(3.0 * sigma)));
    std::vector<double> half_kernel(static_cast<size_t>(radius) + 1);
    const double inv_2sig2 = -0.5 / (sigma * sigma);
    double sum = 1.0;
    half_kernel[0] = 1.0;
    for (int k = 1; k <= radius; ++k) {
        const double kd = static_cast<double>(k);
        const double g = std::exp(inv_2sig2 * kd * kd);
        half_kernel[static_cast<size_t>(k)] = g;
        sum += 2.0 * g;
    }
    const double inv_sum = 1.0 / sum;
    for (int k = 0; k <= radius; ++k) {
        half_kernel[static_cast<size_t>(k)] *= inv_sum;
    }
    return convolve_symmetric_kernel_1d(input, half_kernel, slope_pad);
}

inline int compute_macro_bin_count(int valid_span) {
    if (valid_span <= 48) return valid_span;
    return std::clamp(valid_span / 16, 48, 192);
}

// Compute Whittaker penalty parameter lambda from physical half-power (-3 dB) cutoff period.
// Accounts for Tukey twicing transfer function 2*H - H^2 (cutoff factor 1.1795 vs sqrt(2)-1).
double compute_whittaker_lambda(
    int m,
    double passband_span_khz,
    double cutoff_khz,
    int diff_order,
    double scale_mult,
    double twicing_scale = 1.0
) {
    const double dm_khz = passband_span_khz / static_cast<double>(std::max(1, m - 1));
    const double safe_cutoff = std::clamp(
        cutoff_khz, 2.5 * dm_khz, std::max(3.0 * dm_khz, 0.95 * passband_span_khz)
    );
    const double half_omega = kPi * dm_khz / safe_cutoff;
    const double s2 = std::max(1e-4, 2.0 * std::sin(std::min(1.5, half_omega)));
    const double exponent = (diff_order == 2) ? 4.0 : 6.0;
    const double tw = std::clamp(twicing_scale, 0.0, 1.0);
    const double cutoff_factor = kSqrt2Minus1 + tw * (kTwicingCutoffFactor - kSqrt2Minus1);
    const double lam_phys = cutoff_factor / std::pow(s2, exponent);
    const double max_lam = (diff_order == 2) ? 1e8 : 1e9;
    return std::clamp(lam_phys * std::clamp(scale_mult, 1e-3, 1e4), 1.0, max_lam);
}

// Convert p_db[first_pass..last_pass] into shifted linear power 10^((p_db - ref_db)/10)
// via AVX2 db_to_power_f64 so macro-bin linear averaging avoids Jensen log bias and overflow/underflow.
void build_shifted_linear_slice(
    const std::vector<double>& p_db,
    int first_pass,
    int last_pass,
    const std::vector<uint8_t>& passband_mask,
    const std::vector<uint8_t>& hi_window,
    double& out_ref_db,
    std::vector<double>& out_lin
) {
    const int valid_span = last_pass - first_pass + 1;
    std::vector<double> samples;
    samples.reserve(17);
    const int step = std::max(1, valid_span / 17);
    for (int i = first_pass; i <= last_pass && samples.size() < 17; i += step) {
        const size_t idx = static_cast<size_t>(i);
        if (passband_mask[idx] && !hi_window[idx] && std::isfinite(p_db[idx])) {
            samples.push_back(p_db[idx]);
        }
    }
    if (samples.empty()) {
        for (int i = first_pass; i <= last_pass && samples.size() < 17; i += step) {
            if (std::isfinite(p_db[static_cast<size_t>(i)])) {
                samples.push_back(p_db[static_cast<size_t>(i)]);
            }
        }
    }
    out_ref_db = samples.empty() ? 0.0 : std::clamp(median_of_inplace(samples), -250.0, 250.0);

    thread_local std::vector<double> tl_shifted;
    tl_shifted.resize(static_cast<size_t>(valid_span));
    for (int i = 0; i < valid_span; ++i) {
        const double v = p_db[static_cast<size_t>(first_pass + i)];
        tl_shifted[static_cast<size_t>(i)] = std::isfinite(v)
            ? std::clamp(v - out_ref_db, -150.0, 150.0)
            : -150.0;
    }
    out_lin.resize(static_cast<size_t>(valid_span));
    SimdDsp::db_to_power_f64(tl_shifted.data(), out_lin.data(), static_cast<size_t>(valid_span));
}

// Estimate unbiased single-bin thermal noise RMS in dB via lag-6 difference MAD,
// falling back to lags 4..1 with exact window_autocorr_lag correction.
double estimate_lag_thermal_rms_db(
    const double* arr_db,
    const uint8_t* ok_mask,
    int n,
    const AstroConfig& config,
    bool center_diffs = true
) {
    thread_local std::vector<double> diffs;
    static constexpr int kLags[5] = {6, 4, 3, 2, 1};

    size_t best_cnt = 0;
    double best_sigma = -1.0;

    for (int lag : kLags) {
        diffs.clear();
        if (diffs.capacity() < static_cast<size_t>(n)) {
            diffs.reserve(static_cast<size_t>(n));
        }

        int clean_run = 0;
        for (int i = 0; i < n; ++i) {
            if (ok_mask[i] && std::isfinite(arr_db[i])) {
                ++clean_run;
                if (clean_run >= lag + 1) {
                    diffs.push_back(arr_db[i] - arr_db[i - lag]);
                }
            } else {
                clean_run = 0;
            }
        }
        if (diffs.empty()) continue;

        double mad_d = 0.0;
        if (center_diffs) {
            const double med_d = median_of_inplace(diffs);
            for (double& d : diffs) d = std::abs(d - med_d);
            mad_d = median_of_inplace(diffs);
        } else {
            for (double& d : diffs) d = std::abs(d);
            mad_d = median_of_inplace(diffs);
        }

        const double rho = (lag >= 5)
            ? 0.0
            : window_autocorr_lag(config.window, lag, config.enable_welch_overlap);
        const double denom = std::sqrt(2.0 * std::max(0.05, 1.0 - rho));
        const double sigma = 1.4826 * mad_d / denom;

        if (diffs.size() >= 16) {
            return sigma;
        }
        if (diffs.size() > best_cnt || best_sigma < 0.0) {
            best_cnt = diffs.size();
            best_sigma = sigma;
        }
    }

    return (best_sigma >= 0.0) ? best_sigma : 0.0;
}

// Compute D3 (or D2) symmetric Whittaker penalty matrix diagonals on grid of size m.
void assemble_whittaker_stencil(
    int m,
    bool use_d2,
    std::vector<double>& s_d,
    std::vector<double>& s_e1,
    std::vector<double>& s_e2,
    std::vector<double>& s_e3
) {
    s_d.assign(static_cast<size_t>(m), 0.0);
    s_e1.assign(static_cast<size_t>(std::max(1, m - 1)), 0.0);
    s_e2.assign(static_cast<size_t>(std::max(1, m - 2)), 0.0);
    if (use_d2) {
        static constexpr double c2[3] = {1.0, -2.0, 1.0};
        for (int k = 0; k <= m - 3; ++k) {
            for (int a = 0; a < 3; ++a) {
                s_d[static_cast<size_t>(k + a)] += c2[a] * c2[a];
                if (a + 1 < 3) s_e1[static_cast<size_t>(k + a)] += c2[a] * c2[a + 1];
                if (a + 2 < 3) s_e2[static_cast<size_t>(k + a)] += c2[a] * c2[a + 2];
            }
        }
    } else {
        s_e3.assign(static_cast<size_t>(std::max(1, m - 3)), 0.0);
        static constexpr double c3[4] = {1.0, -3.0, 3.0, -1.0};
        for (int k = 0; k <= m - 4; ++k) {
            for (int a = 0; a < 4; ++a) {
                s_d[static_cast<size_t>(k + a)] += c3[a] * c3[a];
                if (a + 1 < 4) s_e1[static_cast<size_t>(k + a)] += c3[a] * c3[a + 1];
                if (a + 2 < 4) s_e2[static_cast<size_t>(k + a)] += c3[a] * c3[a + 2];
                if (a + 3 < 4) s_e3[static_cast<size_t>(k + a)] += c3[a] * c3[a + 3];
            }
        }
    }
}

// Fast Whittaker solver on pre-built macro-bins (used by both gap bridge and Auto CV folds)
void solve_whittaker_on_macro(
    int m,
    const double* m_y,
    const double* base_w,
    const std::vector<double>& s_d,
    const std::vector<double>& s_e1,
    const std::vector<double>& s_e2,
    const std::vector<double>& s_e3,
    double lam,
    double asym_p,
    bool use_huber,
    bool use_d2,
    int max_iters,
    std::vector<double>& z_out
) {
    const double safe_lam = std::max(1.0, lam);
    thread_local std::vector<double> w, z_prev, rhs, dz, A_d, A_e1, A_e2, A_e3, res_scratch;

    w.assign(base_w, base_w + m);
    z_out.assign(static_cast<size_t>(m), 0.0);
    z_prev.assign(static_cast<size_t>(m), 0.0);
    rhs.assign(static_cast<size_t>(m), 0.0);
    A_d.resize(static_cast<size_t>(m));
    A_e1.resize(static_cast<size_t>(std::max(1, m - 1)));
    A_e2.resize(static_cast<size_t>(std::max(1, m - 2)));
    for (int i = 0; i < m - 1; ++i) A_e1[static_cast<size_t>(i)] = safe_lam * s_e1[static_cast<size_t>(i)];
    for (int i = 0; i < m - 2; ++i) A_e2[static_cast<size_t>(i)] = safe_lam * s_e2[static_cast<size_t>(i)];
    if (!use_d2) {
        A_e3.resize(static_cast<size_t>(std::max(1, m - 3)));
        for (int i = 0; i < m - 3; ++i) A_e3[static_cast<size_t>(i)] = safe_lam * s_e3[static_cast<size_t>(i)];
    }

    const bool huber_mode = use_huber || (std::abs(asym_p - 0.5) < 0.005);
    const int iterations = (max_iters > 0) ? max_iters : (huber_mode ? 5 : 18);
    const double p_asym = std::clamp(asym_p, 1e-4, 0.9999);

    for (int iter = 0; iter < iterations; ++iter) {
        for (int b = 0; b < m; ++b) {
            A_d[static_cast<size_t>(b)] = w[static_cast<size_t>(b)] + safe_lam * s_d[static_cast<size_t>(b)] + 1e-12;
            rhs[static_cast<size_t>(b)] = w[static_cast<size_t>(b)] * m_y[b];
        }

        if (use_d2) {
            solve_pentadiagonal_symmetric(m, A_d.data(), A_e1.data(), A_e2.data(), rhs.data(), z_out.data());
        } else {
            solve_heptadiagonal_symmetric(m, A_d.data(), A_e1.data(), A_e2.data(), A_e3.data(), rhs.data(), z_out.data());
        }

        if (iter >= 1) {
            double max_dz = 0.0;
            for (int b = 0; b < m; ++b) {
                max_dz = std::max(max_dz, std::abs(z_out[static_cast<size_t>(b)] - z_prev[static_cast<size_t>(b)]));
            }
            if (max_dz < 1e-4) break;
        }
        if (iter + 1 >= iterations) break;
        z_prev = z_out;

        if (huber_mode) {
            res_scratch.clear();
            for (int b = 0; b < m; ++b) {
                if (base_w[b] > 0.0) {
                    res_scratch.push_back(m_y[b] - z_out[static_cast<size_t>(b)]);
                }
            }
            const double med_r = median_of_inplace(res_scratch);
            for (double& r : res_scratch) r = std::abs(r - med_r);
            const double mad_sigma = std::max(1e-4, 1.4826 * median_of_inplace(res_scratch));
            const double delta = 1.345 * mad_sigma;
            for (int b = 0; b < m; ++b) {
                if (base_w[b] > 0.0) {
                    const double a = std::abs(m_y[b] - z_out[static_cast<size_t>(b)]);
                    w[static_cast<size_t>(b)] = base_w[b] * ((a <= delta) ? 1.0 : (delta / a));
                } else {
                    w[static_cast<size_t>(b)] = 0.0;
                }
            }
        } else {
            for (int b = 0; b < m; ++b) {
                if (base_w[b] > 0.0) {
                    const double asym_w = (m_y[b] > z_out[static_cast<size_t>(b)]) ? p_asym : (1.0 - p_asym);
                    w[static_cast<size_t>(b)] = base_w[b] * 2.0 * asym_w;
                } else {
                    w[static_cast<size_t>(b)] = 0.0;
                }
            }
        }
    }

    // Tukey twicing pass: solve for the smooth residual on clean macro-bins so transfer function
    // becomes 2*H - H^2 = 1 - (1 - H)^2 (scaled by symmetry so lower-envelope p << 0.5 is preserved)
    const double twicing_scale = huber_mode ? 1.0 : std::clamp(1.0 - std::abs(1.0 - 2.0 * p_asym), 0.0, 1.0);
    if (twicing_scale > 1e-4) {
        for (int b = 0; b < m; ++b) {
            A_d[static_cast<size_t>(b)] = w[static_cast<size_t>(b)] + safe_lam * s_d[static_cast<size_t>(b)] + 1e-12;
            rhs[static_cast<size_t>(b)] = w[static_cast<size_t>(b)] * (m_y[b] - z_out[static_cast<size_t>(b)]);
        }
        dz.assign(static_cast<size_t>(m), 0.0);
        if (use_d2) {
            solve_pentadiagonal_symmetric(m, A_d.data(), A_e1.data(), A_e2.data(), rhs.data(), dz.data());
        } else {
            solve_heptadiagonal_symmetric(m, A_d.data(), A_e1.data(), A_e2.data(), A_e3.data(), rhs.data(), dz.data());
        }
        for (int b = 0; b < m; ++b) {
            z_out[static_cast<size_t>(b)] += twicing_scale * dz[static_cast<size_t>(b)];
        }
    }
}

// Shared curvature-preserving Whittaker gap bridge (default 3rd-order D3^T D3 quintic Hermite bridge).
// Macro-bins strictly over [first_pass, last_pass] using linear-power averaging (eliminating Jensen
// log bias), tracks exact centers of mass of clean bins, assigns zero weight inside hi_window,
// solves via heptadiagonal (D3) or pentadiagonal (D2) LDL^T, applies symmetric Huber IRLS or
// asymmetric ALS weights (up to 18 iterations with 1e-4 dB early exit), and upsamples smoothly
// with Catmull-Rom cubic interpolation inside [first_pass, last_pass] and bounded C1 tangent
// continuation on outer skirts.
std::vector<double> solve_whittaker_d3_gap_bridge(
    const std::vector<double>& p_db,
    const std::vector<uint8_t>& passband_mask,
    const std::vector<uint8_t>& hi_window,
    double lam,
    double asym_p,
    bool use_huber,
    int diff_order = 3
) {
    const int n = static_cast<int>(p_db.size());
    if (n < 4) return p_db;

    int first_pass = -1;
    int last_pass = -1;
    for (int i = 0; i < n; ++i) {
        if (passband_mask[static_cast<size_t>(i)]) {
            if (first_pass < 0) first_pass = i;
            last_pass = i;
        }
    }
    if (first_pass < 0 || last_pass - first_pass < 3) return p_db;

    const int valid_span = last_pass - first_pass + 1;
    const int m = compute_macro_bin_count(valid_span);
    if (m < 4) return p_db;

    double ref_db = 0.0;
    thread_local std::vector<double> p_lin_slice;
    build_shifted_linear_slice(p_db, first_pass, last_pass, passband_mask, hi_window, ref_db, p_lin_slice);

    thread_local std::vector<double> m_y, m_center, grid_center, base_w, z;
    thread_local std::vector<double> s_d, s_e1, s_e2, s_e3;

    m_y.assign(static_cast<size_t>(m), 0.0);
    m_center.assign(static_cast<size_t>(m), 0.0);
    grid_center.assign(static_cast<size_t>(m), 0.0);
    base_w.assign(static_cast<size_t>(m), 0.0);

    int active_macro = 0;
    std::vector<int> clean_counts(static_cast<size_t>(m), 0);
    std::vector<int> bin_counts(static_cast<size_t>(m), 1);

    for (int b = 0; b < m; ++b) {
        const int i0 = first_pass + static_cast<int>((static_cast<int64_t>(b) * valid_span) / m);
        int i1 = first_pass + static_cast<int>((static_cast<int64_t>(b + 1) * valid_span) / m);
        if (i1 <= i0) i1 = std::min(last_pass + 1, i0 + 1);
        const int b_cnt = std::max(1, i1 - i0);
        bin_counts[static_cast<size_t>(b)] = b_cnt;
        grid_center[static_cast<size_t>(b)] = 0.5 * static_cast<double>(i0 + i1 - 1);

        double sum_lin = 0.0;
        double sum_idx = 0.0;
        int cnt_clean = 0;
        for (int i = i0; i < i1; ++i) {
            const size_t idx = static_cast<size_t>(i);
            if (passband_mask[idx] && !hi_window[idx]) {
                sum_lin += p_lin_slice[static_cast<size_t>(i - first_pass)];
                sum_idx += static_cast<double>(i);
                ++cnt_clean;
            }
        }
        clean_counts[static_cast<size_t>(b)] = cnt_clean;
        if (cnt_clean == b_cnt) {
            m_y[static_cast<size_t>(b)] = ref_db + 10.0 * std::log10(std::max(1e-30, sum_lin / static_cast<double>(cnt_clean)));
            m_center[static_cast<size_t>(b)] = sum_idx / static_cast<double>(cnt_clean);
            base_w[static_cast<size_t>(b)] = 1.0;
            ++active_macro;
        } else if (cnt_clean > 0) {
            // Partially masked macro-bin straddling hi_window boundary: store true linear mean
            // for fragmented-mask fallback, but default to w = 0 so shifted slivers never bias
            // uniform-grid D3 gap-edge derivatives.
            m_y[static_cast<size_t>(b)] = ref_db + 10.0 * std::log10(std::max(1e-30, sum_lin / static_cast<double>(cnt_clean)));
            m_center[static_cast<size_t>(b)] = grid_center[static_cast<size_t>(b)];
            base_w[static_cast<size_t>(b)] = 0.0;
        } else {
            m_y[static_cast<size_t>(b)] = 0.0;
            m_center[static_cast<size_t>(b)] = grid_center[static_cast<size_t>(b)];
            base_w[static_cast<size_t>(b)] = 0.0;
        }
    }

    if (active_macro < 8) {
        active_macro = 0;
        for (int b = 0; b < m; ++b) {
            if (clean_counts[static_cast<size_t>(b)] > 0) {
                const int i0 = first_pass + static_cast<int>((static_cast<int64_t>(b) * valid_span) / m);
                int i1 = first_pass + static_cast<int>((static_cast<int64_t>(b + 1) * valid_span) / m);
                if (i1 <= i0) i1 = std::min(last_pass + 1, i0 + 1);
                double sum_idx = 0.0;
                for (int i = i0; i < i1; ++i) {
                    if (passband_mask[static_cast<size_t>(i)] && !hi_window[static_cast<size_t>(i)]) {
                        sum_idx += static_cast<double>(i);
                    }
                }
                m_center[static_cast<size_t>(b)] = sum_idx / static_cast<double>(clean_counts[static_cast<size_t>(b)]);
                base_w[static_cast<size_t>(b)] =
                    static_cast<double>(clean_counts[static_cast<size_t>(b)]) /
                    static_cast<double>(bin_counts[static_cast<size_t>(b)]);
                ++active_macro;
            }
        }
    }
    if (active_macro < 4) return p_db;

    const bool use_d2 = (diff_order == 2) || (m < 5);
    assemble_whittaker_stencil(m, use_d2, s_d, s_e1, s_e2, s_e3);
    solve_whittaker_on_macro(m, m_y.data(), base_w.data(), s_d, s_e1, s_e2, s_e3, lam, asym_p, use_huber, use_d2, 0, z);

    // Upsample z[0..m-1] smoothly via Catmull-Rom cubic interpolation inside [first_pass, last_pass]
    // and smooth bounded C1 tangent continuation on outer skirts.
    const double* xk = m_center.data();
    const double s_left = (z[1] - z[0]) / std::max(1.0, xk[1] - xk[0]);
    const double s_right = (z[static_cast<size_t>(m - 1)] - z[static_cast<size_t>(m - 2)]) /
                           std::max(1.0, xk[m - 1] - xk[m - 2]);
    const double scale_left = std::max(16.0, 0.5 * std::max<double>(static_cast<double>(first_pass), static_cast<double>(n) / 16.0));
    const double scale_right = std::max(16.0, 0.5 * std::max<double>(static_cast<double>(n - 1 - last_pass), static_cast<double>(n) / 16.0));

    std::vector<double> out(static_cast<size_t>(n));
    int b = 0;
    for (int i = 0; i < n; ++i) {
        const double x = static_cast<double>(i);
        if (x <= xk[0]) {
            out[static_cast<size_t>(i)] = smooth_tangent_extrap(z[0], s_left, xk[0] - x, -1.0, scale_left, 6.0);
        } else if (x >= xk[m - 1]) {
            out[static_cast<size_t>(i)] = smooth_tangent_extrap(z[static_cast<size_t>(m - 1)], s_right, x - xk[m - 1], +1.0, scale_right, 6.0);
        } else {
            while (b + 1 < m - 1 && x > xk[b + 1]) ++b;
            const double span = std::max(1e-9, xk[b + 1] - xk[b]);
            const double t = std::clamp((x - xk[b]) / span, 0.0, 1.0);
            const double p1 = z[static_cast<size_t>(b)];
            const double p2 = z[static_cast<size_t>(b + 1)];
            const double p0 = (b > 0) ? z[static_cast<size_t>(b - 1)] : (2.0 * p1 - p2);
            const double p3 = (b + 2 < m) ? z[static_cast<size_t>(b + 2)] : (2.0 * p2 - p1);
            const double t2 = t * t;
            const double t3 = t2 * t;
            out[static_cast<size_t>(i)] = 0.5 * (
                2.0 * p1 +
                (-p0 + p2) * t +
                (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2 +
                (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            );
        }
    }

    return out;
}

double compute_passband_span_khz(
    const std::vector<double>& freqs_mhz,
    int first_pass,
    int last_pass,
    int n,
    double sample_rate_hz
) {
    if (first_pass >= 0 && last_pass > first_pass &&
        static_cast<int>(freqs_mhz.size()) == n) {
        const double span = std::abs(freqs_mhz[static_cast<size_t>(last_pass)] -
                                     freqs_mhz[static_cast<size_t>(first_pass)]) * 1e3;
        if (span > 1e-3) return span;
    }
    const double valid_frac = static_cast<double>(std::max(1, last_pass - first_pass + 1)) /
                              static_cast<double>(std::max(1, n));
    return std::max(1.0, sample_rate_hz * 1e-3 * valid_frac);
}

// Compute widest contiguous masked gap fraction g = W_gap / W_pb inside [first_pass, last_pass].
double compute_gap_fraction(
    const std::vector<uint8_t>& passband_mask,
    const std::vector<uint8_t>& hi_window,
    int first_pass,
    int last_pass
) {
    const int valid_span = std::max(1, last_pass - first_pass + 1);
    int max_gap = 0;
    int cur_gap = 0;
    for (int i = first_pass; i <= last_pass; ++i) {
        const size_t idx = static_cast<size_t>(i);
        if (passband_mask[idx] && hi_window[idx]) {
            ++cur_gap;
            if (cur_gap > max_gap) max_gap = cur_gap;
        } else {
            cur_gap = 0;
        }
    }
    return static_cast<double>(max_gap) / static_cast<double>(valid_span);
}

// Helper for RippleFilter and SavitzkyGolay: build a curvature-inpainted continuum array where
// masked hi_window and outer skirt bins use bridge[idx] directly (zero +med_r pedestal /
// negative H I bowl), while clean passband bins are level-matched to the linear-unbiased bridge
// mean and symmetric 3.5*sigma_MAD outliers are replaced by bridge[idx].
std::vector<double> build_inpainted_work_spectrum(
    const std::vector<double>& p_db,
    const std::vector<double>& freqs_mhz,
    const std::vector<uint8_t>& passband_mask,
    const std::vector<uint8_t>& hi_window,
    const AstroConfig& config
) {
    const int n = static_cast<int>(p_db.size());
    int first_pass = -1, last_pass = -1;
    for (int i = 0; i < n; ++i) {
        if (passband_mask[static_cast<size_t>(i)]) {
            if (first_pass < 0) first_pass = i;
            last_pass = i;
        }
    }
    if (first_pass < 0 || last_pass - first_pass < 3) return p_db;

    const int valid_span = last_pass - first_pass + 1;
    const int m = compute_macro_bin_count(valid_span);
    const double passband_span_khz = compute_passband_span_khz(freqs_mhz, first_pass, last_pass, n, config.sample_rate_hz);
    const double bridge_cutoff_khz = std::clamp(
        std::max(3.0 * config.filter_smoothing_sigma_khz, 250.0),
        100.0,
        std::max(120.0, 0.85 * passband_span_khz)
    );
    const double lam3 = compute_whittaker_lambda(m, passband_span_khz, bridge_cutoff_khz, 3, 1.0, 1.0);

    std::vector<double> bridge = solve_whittaker_d3_gap_bridge(
        p_db, passband_mask, hi_window, lam3, 0.5, true, 3
    );

    thread_local std::vector<double> res_clean;
    res_clean.clear();
    if (res_clean.capacity() < static_cast<size_t>(n)) res_clean.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        const size_t idx = static_cast<size_t>(i);
        if (passband_mask[idx] && !hi_window[idx]) {
            res_clean.push_back(p_db[idx] - bridge[idx]);
        }
    }
    if (res_clean.empty()) return bridge;

    const double med_r = median_of_inplace(res_clean);
    for (double& r : res_clean) r = std::abs(r - med_r);
    const double mad_sigma = std::max(1e-4, 1.4826 * median_of_inplace(res_clean));
    const double clip_thresh = 3.5 * mad_sigma;

    // Align raw log-space clean bins to the linear-averaged bridge DC level (removing Jensen step
    // between clean bins and bridge[idx] on short integrations without adding any +med_r pedestal)
    double sum_inlier_r = 0.0;
    int inlier_cnt = 0;
    for (int i = 0; i < n; ++i) {
        const size_t idx = static_cast<size_t>(i);
        if (passband_mask[idx] && !hi_window[idx]) {
            const double r = p_db[idx] - bridge[idx];
            if (std::abs(r - med_r) <= clip_thresh) {
                sum_inlier_r += r;
                ++inlier_cnt;
            }
        }
    }
    const double jensen_shift = (inlier_cnt > 0) ? (sum_inlier_r / static_cast<double>(inlier_cnt)) : 0.0;

    std::vector<double> work(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        const size_t idx = static_cast<size_t>(i);
        const double b_val = bridge[idx];
        if (passband_mask[idx] && !hi_window[idx]) {
            const double r = p_db[idx] - b_val;
            work[idx] = (std::abs(r - med_r) <= clip_thresh) ? (p_db[idx] - jensen_shift) : b_val;
        } else {
            work[idx] = b_val;
        }
    }
    return work;
}

// =========================================================================
// Shared Standing-Wave Mode Discovery (Linear-Averaged Macro-Bins, Exact
// window_corr_factor, 2-Pass Alternating Golden-Section Refinement)
// =========================================================================
struct StandingWaveDiscoveryResult {
    std::vector<double> accepted_taus;
    double coeffs[16] = {};
    double full_rss = 0.0;
    double poly_only_full_rss = 0.0;
};

StandingWaveDiscoveryResult discover_standing_wave_modes(
    const std::vector<double>& p_db,
    const std::vector<double>& u_vec,
    const std::vector<uint8_t>& passband_mask,
    const std::vector<uint8_t>& hi_window,
    int first_pass,
    int last_pass,
    int hi_first,
    int clean_count,
    double passband_span_mhz,
    double gap_mhz,
    double clean_span_db,
    int d_c,
    const std::vector<double>& macro_u,
    const std::vector<double>& macro_y,
    const std::vector<double>& macro_w,
    double total_macro_w,
    const AstroConfig& config
) {
    StandingWaveDiscoveryResult out;
    const int p_poly = d_c + 1;
    const int m_clean = static_cast<int>(macro_u.size());
    if (m_clean < p_poly + 6) return out;

    auto tau_to_omega_u = [&](double tau_cyc_per_mhz) -> double {
        return kPi * passband_span_mhz * tau_cyc_per_mhz;
    };

    auto eval_model = [&](double u, const double* coeffs, const std::vector<double>& taus) -> double {
        double val = eval_chebyshev_clenshaw(u, coeffs, d_c);
        for (size_t k = 0; k < taus.size(); ++k) {
            const double ang = tau_to_omega_u(taus[k]) * u;
            const int base = p_poly + 2 * static_cast<int>(k);
            val += coeffs[base] * std::cos(ang) + coeffs[base + 1] * std::sin(ang);
        }
        return val;
    };

    // Precompute Chebyshev basis T_0..T_{d_c} on macro_u and constant polynomial Gram block
    // so all golden-section evaluations run in ~3 microseconds via exact SPD LDL^T Cholesky.
    std::vector<double> T_mat(static_cast<size_t>(m_clean) * static_cast<size_t>(p_poly));
    double G_poly[16][16] = {};
    double b_poly[16] = {};
    for (int b = 0; b < m_clean; ++b) {
        double* Tb = T_mat.data() + static_cast<size_t>(b) * static_cast<size_t>(p_poly);
        eval_chebyshev_basis(macro_u[static_cast<size_t>(b)], d_c, Tb);
        const double wb = macro_w[static_cast<size_t>(b)];
        const double yb = macro_y[static_cast<size_t>(b)];
        for (int r = 0; r < p_poly; ++r) {
            const double wtr = wb * Tb[r];
            b_poly[r] += wtr * yb;
            for (int c = 0; c <= r; ++c) {
                G_poly[r][c] += wtr * Tb[c];
            }
        }
    }
    const double poly_reg_base = 1e-8 * std::max(1.0, total_macro_w);
    for (int k = 2; k <= d_c; ++k) {
        const double k2 = static_cast<double>(k * k);
        G_poly[k][k] += poly_reg_base * k2 * k2;
    }
    G_poly[0][0] += 1e-14;
    if (p_poly > 1) G_poly[1][1] += 1e-14;
    for (int r = 0; r < p_poly; ++r) {
        for (int c = r + 1; c < p_poly; ++c) G_poly[r][c] = G_poly[c][r];
    }

    auto solve_spd_small = [](int dim, const double A_in[16][16], const double rhs_in[16], double* x_out) -> bool {
        double L[16][16] = {};
        double D[16] = {};
        for (int i = 0; i < dim; ++i) {
            double sum = A_in[i][i];
            for (int k = 0; k < i; ++k) sum -= L[i][k] * L[i][k] * D[k];
            if (!std::isfinite(sum) || sum < 1e-14) sum = 1e-14;
            D[i] = sum;
            const double inv_d = 1.0 / sum;
            L[i][i] = 1.0;
            for (int j = i + 1; j < dim; ++j) {
                double s = A_in[j][i];
                for (int k = 0; k < i; ++k) s -= L[j][k] * L[i][k] * D[k];
                L[j][i] = s * inv_d;
            }
        }
        double y[16] = {};
        for (int i = 0; i < dim; ++i) {
            double s = rhs_in[i];
            for (int k = 0; k < i; ++k) s -= L[i][k] * y[k];
            y[i] = s;
        }
        for (int i = 0; i < dim; ++i) y[i] /= D[i];
        for (int i = dim - 1; i >= 0; --i) {
            double s = y[i];
            for (int k = i + 1; k < dim; ++k) s -= L[k][i] * x_out[k];
            x_out[i] = s;
            if (!std::isfinite(x_out[i])) return false;
        }
        return true;
    };

    thread_local std::vector<double> cs_buf;
    auto solve_macro_joint = [&](const std::vector<double>& taus, double* out_coeffs, double& out_macro_rss) {
        const int n_modes = std::min(2, static_cast<int>(taus.size()));
        const int p_tot = p_poly + 2 * n_modes;
        double omegas[4] = {};
        for (int k = 0; k < n_modes; ++k) omegas[k] = tau_to_omega_u(taus[static_cast<size_t>(k)]);

        double A[16][16] = {};
        double rhs_vec[16] = {};
        for (int r = 0; r < p_poly; ++r) {
            rhs_vec[r] = b_poly[r];
            for (int c = 0; c <= r; ++c) A[r][c] = G_poly[r][c];
        }

        if (n_modes > 0) {
            cs_buf.resize(static_cast<size_t>(m_clean) * static_cast<size_t>(2 * n_modes));
            const double sin_reg = 1e-10 * std::max(1.0, total_macro_w);
            for (int b = 0; b < m_clean; ++b) {
                const double ub = macro_u[static_cast<size_t>(b)];
                const double wb = macro_w[static_cast<size_t>(b)];
                const double yb = macro_y[static_cast<size_t>(b)];
                const double* Tb = T_mat.data() + static_cast<size_t>(b) * static_cast<size_t>(p_poly);
                double* sb_row = cs_buf.data() + static_cast<size_t>(b) * static_cast<size_t>(2 * n_modes);

                for (int k = 0; k < n_modes; ++k) {
                    const double ang = omegas[k] * ub;
                    sb_row[2 * k] = std::cos(ang);
                    sb_row[2 * k + 1] = std::sin(ang);
                }
                for (int s = 0; s < 2 * n_modes; ++s) {
                    const int r = p_poly + s;
                    const double ws = wb * sb_row[s];
                    rhs_vec[r] += ws * yb;
                    for (int c = 0; c < p_poly; ++c) A[r][c] += ws * Tb[c];
                    for (int s2 = 0; s2 <= s; ++s2) A[r][p_poly + s2] += ws * sb_row[s2];
                }
            }
            for (int s = 0; s < 2 * n_modes; ++s) {
                A[p_poly + s][p_poly + s] += sin_reg;
            }
        }
        for (int r = 0; r < p_tot; ++r) {
            for (int c = r + 1; c < p_tot; ++c) A[r][c] = A[c][r];
        }

        std::fill_n(out_coeffs, 16, 0.0);
        if (!solve_spd_small(p_tot, A, rhs_vec, out_coeffs)) {
            out_macro_rss = 1e300;
            return;
        }

        // Exact weighted residual sum of squares (avoids catastrophic cancellation)
        double rss = 0.0;
        for (int b = 0; b < m_clean; ++b) {
            const double* Tb = T_mat.data() + static_cast<size_t>(b) * static_cast<size_t>(p_poly);
            double pred = 0.0;
            for (int c = 0; c < p_poly; ++c) pred += out_coeffs[c] * Tb[c];
            if (n_modes > 0) {
                const double* sb_row = cs_buf.data() + static_cast<size_t>(b) * static_cast<size_t>(2 * n_modes);
                for (int s = 0; s < 2 * n_modes; ++s) pred += out_coeffs[p_poly + s] * sb_row[s];
            }
            const double diff = macro_y[static_cast<size_t>(b)] - pred;
            rss += macro_w[static_cast<size_t>(b)] * diff * diff;
        }
        out_macro_rss = rss;
    };

    auto compute_full_rss = [&](const double* coeffs, const std::vector<double>& taus) -> double {
        double omegas[4] = {};
        for (size_t k = 0; k < taus.size(); ++k) omegas[k] = tau_to_omega_u(taus[k]);
        double rss_full = 0.0;
        for (int i = first_pass; i <= last_pass; ++i) {
            const size_t idx = static_cast<size_t>(i);
            if (!passband_mask[idx] || hi_window[idx]) continue;
            const double u = u_vec[idx];
            double pred = eval_chebyshev_clenshaw(u, coeffs, d_c);
            for (size_t k = 0; k < taus.size(); ++k) {
                const double ang = omegas[k] * u;
                const int base = p_poly + 2 * static_cast<int>(k);
                pred += coeffs[base] * std::cos(ang) + coeffs[base + 1] * std::sin(ang);
            }
            const double r = p_db[idx] - pred;
            rss_full += r * r;
        }
        return rss_full;
    };

    auto check_gap_and_amp_ok = [&](const double* cand_coeffs, const std::vector<double>& cand_taus,
                                    double max_allowed_amp) -> bool {
        for (size_t k = 0; k < cand_taus.size(); ++k) {
            const int base = p_poly + 2 * static_cast<int>(k);
            const double amp = std::hypot(cand_coeffs[base], cand_coeffs[base + 1]);
            if (!std::isfinite(amp) || amp > max_allowed_amp) {
                return false;
            }
        }
        if (hi_first < 0) return true;

        double max_abs_sin_clean = 0.0;
        double max_abs_sin_gap = 0.0;
        double min_clean_m = 1e300, max_clean_m = -1e300;
        double min_gap_m = 1e300, max_gap_m = -1e300;
        double min_gap_poly = 1e300, max_gap_poly = -1e300;

        const int check_step = std::max(1, (last_pass - first_pass + 1) / 512);
        for (int i = first_pass; i <= last_pass; i += check_step) {
            const size_t idx = static_cast<size_t>(i);
            if (!passband_mask[idx]) continue;
            const double u = u_vec[idx];
            double sin_sum = 0.0;
            for (size_t k = 0; k < cand_taus.size(); ++k) {
                const double ang = tau_to_omega_u(cand_taus[k]) * u;
                const int base = p_poly + 2 * static_cast<int>(k);
                sin_sum += cand_coeffs[base] * std::cos(ang) + cand_coeffs[base + 1] * std::sin(ang);
            }
            const double poly_val = eval_chebyshev_clenshaw(u, cand_coeffs, d_c);
            const double m_new = poly_val + sin_sum;

            if (hi_window[idx]) {
                max_abs_sin_gap = std::max(max_abs_sin_gap, std::abs(sin_sum));
                min_gap_m = std::min(min_gap_m, m_new);
                max_gap_m = std::max(max_gap_m, m_new);
                min_gap_poly = std::min(min_gap_poly, poly_val);
                max_gap_poly = std::max(max_gap_poly, poly_val);
            } else {
                max_abs_sin_clean = std::max(max_abs_sin_clean, std::abs(sin_sum));
                min_clean_m = std::min(min_clean_m, m_new);
                max_clean_m = std::max(max_clean_m, m_new);
            }
        }

        const double env_pad = std::max(1.5, 0.75 * clean_span_db);
        const double poly_pad = std::max(2.0, 1.25 * clean_span_db);
        if (max_abs_sin_gap > std::max(0.25, 1.8 * max_abs_sin_clean) ||
            min_gap_m < min_clean_m - env_pad ||
            max_gap_m > max_clean_m + env_pad ||
            min_gap_poly < min_clean_m - poly_pad ||
            max_gap_poly > max_clean_m + poly_pad) {
            return false;
        }
        return true;
    };

    // Stage A: Fit Chebyshev degree d_c strictly on clean macro-bins
    double cur_macro_rss = 0.0;
    solve_macro_joint(out.accepted_taus, out.coeffs, cur_macro_rss);
    out.poly_only_full_rss = compute_full_rss(out.coeffs, out.accepted_taus);
    out.full_rss = out.poly_only_full_rss;

    // Also compute quadratic-detrended macro residuals so a wide-gap degree-4/6 Stage-A polynomial
    // cannot absorb and hide a standing-wave mode from the mode-0 periodogram scan.
    std::vector<double> macro_res_q2(static_cast<size_t>(m_clean), 0.0);
    {
        double q2_c[16] = {};
        if (solve_spd_small(std::min(3, p_poly), G_poly, b_poly, q2_c)) {
            for (int b = 0; b < m_clean; ++b) {
                const double* Tb = T_mat.data() + static_cast<size_t>(b) * static_cast<size_t>(p_poly);
                double p2 = q2_c[0] * Tb[0];
                if (p_poly > 1) p2 += q2_c[1] * Tb[1];
                if (p_poly > 2) p2 += q2_c[2] * Tb[2];
                macro_res_q2[static_cast<size_t>(b)] = macro_y[static_cast<size_t>(b)] - p2;
            }
        }
    }

    // Stage B: Physical standing-wave period search & BIC + gap-stability gating
    // Use physical standing_wave_min_period_mhz (Nyquist-guarded on macro-bins) so wide multi-arm
    // Galactic H I complexes do not artificially block real coax periods (gap stability is gated explicitly).
    const double min_nyquist_p = 4.0 * passband_span_mhz / static_cast<double>(std::max(8, m_clean));
    const double P_min = std::max({0.02, config.standing_wave_min_period_mhz, min_nyquist_p});
    const double P_max = 0.85 * passband_span_mhz;
    (void)gap_mhz;
    const int max_comp = std::clamp(config.standing_wave_max_components, 1, 2);
    const double min_sep_tau = 0.75 / std::max(1e-6, passband_span_mhz);
    const double f_corr = std::max(1.0, window_corr_factor(config.window, config.enable_welch_overlap));
    const double n_eff = std::max(10.0, static_cast<double>(clean_count) / f_corr);
    const double max_allowed_amp = std::max(1.5, 1.5 * clean_span_db);

    constexpr double kInvPhi = 0.61803398874989484820;
    constexpr double kInvPhi2 = 0.38196601125010515180;

    if (P_min < P_max && std::sqrt(out.full_rss / static_cast<double>(clean_count)) > 1e-6) {
        const double tau_min = 1.0 / P_max;
        const double tau_max = 1.0 / P_min;
        const double d_tau = 1.0 / (12.0 * std::max(1e-6, passband_span_mhz));
        const double raw_grid = std::ceil((tau_max - tau_min) / d_tau) + 1.0;
        const int n_grid = static_cast<int>(std::isfinite(raw_grid) ? std::clamp(raw_grid, 16.0, 2000.0) : 2000.0);
        const double step_tau = (n_grid > 1) ? ((tau_max - tau_min) / static_cast<double>(n_grid - 1)) : 0.0;
        const double half_bracket = std::max(2.0 * step_tau, 0.30 / std::max(1e-6, passband_span_mhz));

        std::vector<double> macro_res(static_cast<size_t>(m_clean));
        std::vector<double> grid_scores(static_cast<size_t>(n_grid), 0.0);
        std::vector<double> grid_scores_q2(static_cast<size_t>(n_grid), 0.0);

        auto scan_wls_periodogram = [&](const std::vector<double>& res_vec, std::vector<double>& scores_out) {
            double W0 = 0.0, Wy = 0.0;
            for (int b = 0; b < m_clean; ++b) {
                W0 += macro_w[static_cast<size_t>(b)];
                Wy += macro_w[static_cast<size_t>(b)] * res_vec[static_cast<size_t>(b)];
            }
            const double mean_term = (W0 > 1e-12) ? (Wy * Wy / W0) : 0.0;

            for (int g = 0; g < n_grid; ++g) {
                const double tau = tau_min + static_cast<double>(g) * step_tau;
                bool too_close = false;
                for (double at : out.accepted_taus) {
                    if (std::abs(tau - at) < min_sep_tau) {
                        too_close = true;
                        break;
                    }
                }
                if (too_close) {
                    scores_out[static_cast<size_t>(g)] = -1.0;
                    continue;
                }

                const double om = tau_to_omega_u(tau);
                double Wc = 0.0, Ws = 0.0, Wcc = 0.0, Wcs = 0.0, Wss = 0.0;
                double Wcy = 0.0, Wsy = 0.0;
                for (int b = 0; b < m_clean; ++b) {
                    const double wb = macro_w[static_cast<size_t>(b)];
                    const double ang = om * macro_u[static_cast<size_t>(b)];
                    const double cb = std::cos(ang);
                    const double sb = std::sin(ang);
                    const double rb = res_vec[static_cast<size_t>(b)];
                    Wc  += wb * cb;
                    Ws  += wb * sb;
                    Wcc += wb * cb * cb;
                    Wcs += wb * cb * sb;
                    Wss += wb * sb * sb;
                    Wcy += wb * cb * rb;
                    Wsy += wb * sb * rb;
                }
                const double reg = 1e-12 * std::max(1.0, W0);
                const double A3[3][3] = {
                    {W0 + reg, Wc,        Ws},
                    {Wc,       Wcc + reg, Wcs},
                    {Ws,       Wcs,       Wss + reg}
                };
                const double b3[3] = {Wy, Wcy, Wsy};
                double sol[3] = {};
                if (solve_3x3(A3, b3, sol)) {
                    scores_out[static_cast<size_t>(g)] = std::max(0.0, sol[0] * Wy + sol[1] * Wcy + sol[2] * Wsy - mean_term);
                } else {
                    scores_out[static_cast<size_t>(g)] = 0.0;
                }
            }
        };

        auto collect_top_peaks = [&](const std::vector<double>& scores, int max_add, std::vector<int>& out_peaks) {
            int added = 0;
            while (added < max_add) {
                int best_g = -1;
                double best_s = 0.0;
                for (int g = 0; g < n_grid; ++g) {
                    if (scores[static_cast<size_t>(g)] <= best_s) continue;
                    const double tau_g = tau_min + static_cast<double>(g) * step_tau;
                    bool near_prev = false;
                    for (int prev_g : out_peaks) {
                        const double tau_p = tau_min + static_cast<double>(prev_g) * step_tau;
                        if (std::abs(tau_g - tau_p) < 0.45 / std::max(1e-6, passband_span_mhz)) {
                            near_prev = true;
                            break;
                        }
                    }
                    if (!near_prev) {
                        best_s = scores[static_cast<size_t>(g)];
                        best_g = g;
                    }
                }
                if (best_g < 0) break;
                out_peaks.push_back(best_g);
                ++added;
            }
        };

        for (int mode_idx = 0; mode_idx < max_comp; ++mode_idx) {
            for (int b = 0; b < m_clean; ++b) {
                macro_res[static_cast<size_t>(b)] =
                    macro_y[static_cast<size_t>(b)] - eval_model(macro_u[static_cast<size_t>(b)], out.coeffs, out.accepted_taus);
            }

            scan_wls_periodogram(macro_res, grid_scores);
            std::vector<int> top_peaks;
            if (mode_idx == 0) {
                scan_wls_periodogram(macro_res_q2, grid_scores_q2);
                collect_top_peaks(grid_scores_q2, 2, top_peaks);
                collect_top_peaks(grid_scores, 2, top_peaks);
            } else {
                collect_top_peaks(grid_scores, 3, top_peaks);
            }
            if (top_peaks.empty()) break;

            double best_cand_tau = -1.0;
            double best_cand_macro_rss = 1e300;
            double best_cand_coeffs[16] = {};

            for (int g_peak : top_peaks) {
                const double tau0 = tau_min + static_cast<double>(g_peak) * step_tau;
                double lo = std::max(tau_min, tau0 - half_bracket);
                double hi = std::min(tau_max, tau0 + half_bracket);
                for (double at : out.accepted_taus) {
                    if (at < tau0) lo = std::max(lo, at + min_sep_tau);
                    if (at > tau0) hi = std::min(hi, at - min_sep_tau);
                }
                if (hi <= lo) continue;

                auto eval_joint_obj = [&](double tau_val) -> double {
                    std::vector<double> trial_taus = out.accepted_taus;
                    trial_taus.push_back(tau_val);
                    double tmp_c[16] = {};
                    double tmp_rss = 1e300;
                    solve_macro_joint(trial_taus, tmp_c, tmp_rss);
                    return tmp_rss;
                };

                double c = lo + kInvPhi2 * (hi - lo);
                double d = lo + kInvPhi * (hi - lo);
                double fc = eval_joint_obj(c);
                double fd = eval_joint_obj(d);
                for (int gs = 0; gs < 15; ++gs) {
                    if (fc < fd) {
                        hi = d;
                        d = c;
                        fd = fc;
                        c = lo + kInvPhi2 * (hi - lo);
                        fc = eval_joint_obj(c);
                    } else {
                        lo = c;
                        c = d;
                        fc = fd;
                        d = lo + kInvPhi * (hi - lo);
                        fd = eval_joint_obj(d);
                    }
                }
                const double refined_tau = (fc < fd) ? c : d;
                std::vector<double> trial_taus = out.accepted_taus;
                trial_taus.push_back(refined_tau);
                double trial_c[16] = {};
                double trial_rss = 1e300;
                solve_macro_joint(trial_taus, trial_c, trial_rss);

                if (trial_rss < best_cand_macro_rss &&
                    check_gap_and_amp_ok(trial_c, trial_taus, max_allowed_amp)) {
                    best_cand_macro_rss = trial_rss;
                    best_cand_tau = refined_tau;
                    std::memcpy(best_cand_coeffs, trial_c, sizeof(best_cand_coeffs));
                }
            }

            if (best_cand_tau <= 0.0) break;

            // Evaluate strict delta-BIC > 12.0 on full-resolution clean bins (N_eff = N_clean / F_corr)
            std::vector<double> cand_taus = out.accepted_taus;
            cand_taus.push_back(best_cand_tau);
            const double cand_full_rss = compute_full_rss(best_cand_coeffs, cand_taus);

            const double safe_rss0 = std::max(1e-30, out.full_rss);
            const double safe_rss1 = std::max(1e-30, cand_full_rss);
            const double delta_bic = n_eff * std::log(safe_rss0 / safe_rss1) - 3.0 * std::log(n_eff);
            if (!(delta_bic > 12.0)) break;

            out.accepted_taus = std::move(cand_taus);
            std::memcpy(out.coeffs, best_cand_coeffs, sizeof(out.coeffs));
            out.full_rss = cand_full_rss;
            cur_macro_rss = best_cand_macro_rss;

            if (std::sqrt(out.full_rss / static_cast<double>(clean_count)) <= 1e-6) break;
        }

        // 2 passes of alternating golden-section refinement on (tau1, tau2) when 2 modes are accepted
        if (out.accepted_taus.size() == 2) {
            for (int pass = 0; pass < 2; ++pass) {
                for (int idx_opt = 0; idx_opt < 2; ++idx_opt) {
                    const double cur_tau = out.accepted_taus[static_cast<size_t>(idx_opt)];
                    const double other_tau = out.accepted_taus[static_cast<size_t>(1 - idx_opt)];
                    double lo = std::max(tau_min, cur_tau - half_bracket);
                    double hi = std::min(tau_max, cur_tau + half_bracket);
                    if (other_tau < cur_tau) lo = std::max(lo, other_tau + min_sep_tau);
                    if (other_tau > cur_tau) hi = std::min(hi, other_tau - min_sep_tau);
                    if (hi <= lo) continue;

                    auto eval_alt_obj = [&](double tau_val) -> double {
                        std::vector<double> trial_taus = out.accepted_taus;
                        trial_taus[static_cast<size_t>(idx_opt)] = tau_val;
                        double tmp_c[16] = {};
                        double tmp_rss = 1e300;
                        solve_macro_joint(trial_taus, tmp_c, tmp_rss);
                        return tmp_rss;
                    };

                    double c = lo + kInvPhi2 * (hi - lo);
                    double d = lo + kInvPhi * (hi - lo);
                    double fc = eval_alt_obj(c);
                    double fd = eval_alt_obj(d);
                    for (int gs = 0; gs < 15; ++gs) {
                        if (fc < fd) {
                            hi = d;
                            d = c;
                            fd = fc;
                            c = lo + kInvPhi2 * (hi - lo);
                            fc = eval_alt_obj(c);
                        } else {
                            lo = c;
                            c = d;
                            fc = fd;
                            d = lo + kInvPhi * (hi - lo);
                            fd = eval_alt_obj(d);
                        }
                    }
                    const double ref_tau = (fc < fd) ? c : d;
                    std::vector<double> trial_taus = out.accepted_taus;
                    trial_taus[static_cast<size_t>(idx_opt)] = ref_tau;
                    double trial_c[16] = {};
                    double trial_macro_rss = 1e300;
                    solve_macro_joint(trial_taus, trial_c, trial_macro_rss);

                    if (trial_macro_rss < cur_macro_rss &&
                        check_gap_and_amp_ok(trial_c, trial_taus, max_allowed_amp)) {
                        const double trial_full_rss = compute_full_rss(trial_c, trial_taus);
                        if (trial_full_rss <= out.full_rss) {
                            out.accepted_taus[static_cast<size_t>(idx_opt)] = ref_tau;
                            std::memcpy(out.coeffs, trial_c, sizeof(out.coeffs));
                            out.full_rss = trial_full_rss;
                            cur_macro_rss = trial_macro_rss;
                        }
                    }
                }
            }
        }
    }

    return out;
}

// =========================================================================
// Data-Driven Multi-Scale H I Support Detection (Pass 1 & Pass 2 of Auto)
// =========================================================================
struct HiSupportResult {
    std::vector<uint8_t> mask;
    bool detected = false;
    double vel_min_kms = 0.0;
    double vel_max_kms = 0.0;
};

HiSupportResult detect_hi_support_from_residual(
    const std::vector<double>& r_db,
    const std::vector<double>& vel_kms,
    const std::vector<uint8_t>& passband_mask,
    const std::vector<uint8_t>* excluded_mask,
    int first_pass,
    int last_pass,
    double sigma_th_db,
    const AstroConfig& config
) {
    HiSupportResult out;
    const int n = static_cast<int>(r_db.size());
    out.mask.assign(static_cast<size_t>(n), 0);
    if (first_pass < 0 || last_pass - first_pass < 8) return out;

    const int valid_span = last_pass - first_pass + 1;
    const double usable_vel_span = std::abs(vel_kms[static_cast<size_t>(last_pass)] - vel_kms[static_cast<size_t>(first_pass)]);
    const double dv_kms = usable_vel_span / static_cast<double>(std::max(1, last_pass - first_pass));
    if (dv_kms <= 1e-9 || !std::isfinite(dv_kms)) return out;

    const bool has_excl = (excluded_mask != nullptr && static_cast<int>(excluded_mask->size()) == n);
    int usable_bins = 0;
    for (int i = first_pass; i <= last_pass; ++i) {
        if (passband_mask[static_cast<size_t>(i)]) ++usable_bins;
    }

    // Build decimated residual array inside [first_pass, last_pass] so all 4 matched-filter scales
    // run in < 0.25 ms even at N = 8192 or 16384 while preserving full accuracy for s >= 2.0 km/s.
    const double min_sigma_bins = 2.0 / dv_kms;
    int ds = 1;
    if (valid_span > 2048 && min_sigma_bins >= 8.0) {
        ds = std::clamp(valid_span / 2048, 1, std::max(1, static_cast<int>(min_sigma_bins / 4.0)));
    }
    const int n_sub = (valid_span + ds - 1) / ds;

    std::vector<double> sub_r(static_cast<size_t>(n_sub), 0.0);
    std::vector<uint8_t> sub_valid(static_cast<size_t>(n_sub), 0);
    for (int j = 0; j < n_sub; ++j) {
        const int i0 = first_pass + j * ds;
        const int i1 = std::min(last_pass + 1, i0 + ds);
        double sum = 0.0;
        int cnt = 0;
        for (int i = i0; i < i1; ++i) {
            const size_t idx = static_cast<size_t>(i);
            if (passband_mask[idx] && !(has_excl && (*excluded_mask)[idx]) && std::isfinite(r_db[idx])) {
                sum += r_db[idx];
                ++cnt;
            }
        }
        if (cnt > 0) {
            sub_r[static_cast<size_t>(j)] = sum / static_cast<double>(cnt);
            sub_valid[static_cast<size_t>(j)] = 1;
        }
    }

    // Fill isolated invalid sub-bins (e.g. DC notch) linearly so matched filter has no holes
    for (int j = 0; j < n_sub; ++j) {
        if (sub_valid[static_cast<size_t>(j)]) continue;
        int jl = j - 1;
        while (jl >= 0 && !sub_valid[static_cast<size_t>(jl)]) --jl;
        int jr = j + 1;
        while (jr < n_sub && !sub_valid[static_cast<size_t>(jr)]) ++jr;
        if (jl >= 0 && jr < n_sub) {
            const double t = static_cast<double>(j - jl) / static_cast<double>(jr - jl);
            sub_r[static_cast<size_t>(j)] = sub_r[static_cast<size_t>(jl)] + t * (sub_r[static_cast<size_t>(jr)] - sub_r[static_cast<size_t>(jl)]);
        } else if (jl >= 0) {
            sub_r[static_cast<size_t>(j)] = sub_r[static_cast<size_t>(jl)];
        } else if (jr < n_sub) {
            sub_r[static_cast<size_t>(j)] = sub_r[static_cast<size_t>(jr)];
        }
    }

    const double f_corr = std::max(1.0, window_corr_factor(config.window, config.enable_welch_overlap));
    double rho[5] = {1.0, 0.0, 0.0, 0.0, 0.0};
    for (int lag = 1; lag <= 4; ++lag) {
        rho[lag] = window_autocorr_lag(config.window, lag, config.enable_welch_overlap);
    }

    static constexpr double kScalesKms[4] = {2.0, 5.0, 12.0, 25.0};
    std::vector<double> z_max_sub(static_cast<size_t>(n_sub), -1e9);
    std::vector<double> scratch;
    scratch.reserve(static_cast<size_t>(n_sub));

    for (double s_kms : kScalesKms) {
        if (s_kms > 0.35 * usable_vel_span) continue;
        const double sigma_full = s_kms / dv_kms;
        const double sigma_sub = sigma_full / static_cast<double>(ds);
        if (sigma_sub < 0.35) continue;

        const int rad = std::min(n_sub / 2, std::max(1, static_cast<int>(std::ceil(3.0 * sigma_sub))));
        std::vector<double> half_k(static_cast<size_t>(rad) + 1);
        const double inv_2s2 = -0.5 / (sigma_sub * sigma_sub);
        double k_sum = 1.0;
        half_k[0] = 1.0;
        for (int k = 1; k <= rad; ++k) {
            const double g = std::exp(inv_2s2 * static_cast<double>(k) * static_cast<double>(k));
            half_k[static_cast<size_t>(k)] = g;
            k_sum += 2.0 * g;
        }
        const double inv_ksum = 1.0 / k_sum;
        for (int k = 0; k <= rad; ++k) half_k[static_cast<size_t>(k)] *= inv_ksum;

        std::vector<double> mf = convolve_symmetric_kernel_1d(sub_r, half_k, false, true);

        // Exact thermal variance factor of the Gaussian matched filter
        double var_factor = 0.0;
        if (ds == 1) {
            for (int k = -rad; k <= rad; ++k) {
                const double wk = half_k[static_cast<size_t>(std::abs(k))];
                var_factor += wk * wk;
                for (int lag = 1; lag <= 4; ++lag) {
                    if (k + lag <= rad) {
                        var_factor += 2.0 * rho[lag] * wk * half_k[static_cast<size_t>(std::abs(k + lag))];
                    }
                }
            }
        } else {
            double sum_w2 = half_k[0] * half_k[0];
            for (int k = 1; k <= rad; ++k) sum_w2 += 2.0 * half_k[static_cast<size_t>(k)] * half_k[static_cast<size_t>(k)];
            var_factor = std::min(1.0, (f_corr * sum_w2) / static_cast<double>(ds));
        }
        const double sigma_th_s = sigma_th_db * std::sqrt(std::max(1e-12, var_factor));

        // Macro-continuum scatter via lower half-MAD (immune to positive H I emission,
        // sensitive to unmodeled standing-wave/continuum ripples)
        scratch.clear();
        for (int j = 0; j < n_sub; ++j) {
            if (sub_valid[static_cast<size_t>(j)] && std::isfinite(mf[static_cast<size_t>(j)])) {
                scratch.push_back(mf[static_cast<size_t>(j)]);
            }
        }
        double sigma_cont_s = 0.0;
        if (scratch.size() >= 8) {
            const double med_mf = median_of_inplace(scratch);
            std::vector<double> neg_devs;
            neg_devs.reserve(scratch.size());
            for (double v : scratch) {
                if (v <= med_mf) neg_devs.push_back(med_mf - v);
            }
            if (!neg_devs.empty()) {
                sigma_cont_s = 1.4826 * median_of_inplace(neg_devs);
            }
        }

        const double sigma_tot_s = std::max({sigma_th_s, sigma_cont_s, 1e-4});
        const double inv_sig = 1.0 / sigma_tot_s;
        for (int j = 0; j < n_sub; ++j) {
            const double z = mf[static_cast<size_t>(j)] * inv_sig;
            if (z > z_max_sub[static_cast<size_t>(j)]) {
                z_max_sub[static_cast<size_t>(j)] = z;
            }
        }
    }

    // Upsample Z_max to full bin resolution on [first_pass, last_pass]
    std::vector<double> z_max(static_cast<size_t>(n), 0.0);
    for (int i = first_pass; i <= last_pass; ++i) {
        if (!passband_mask[static_cast<size_t>(i)]) continue;
        const int j = std::clamp((i - first_pass) / ds, 0, n_sub - 1);
        z_max[static_cast<size_t>(i)] = z_max_sub[static_cast<size_t>(j)];
    }

    // Hysteresis segmentation: seed >= 3.5 (width >= max(2 bins, 1.5 km/s)), grow to >= 1.2
    struct Island {
        int raw_lo = 0;
        int raw_hi = 0;
        int pad_lo = 0;
        int pad_hi = 0;
        double peak_z = 0.0;
    };
    const int min_seed_bins = std::max(2, static_cast<int>(std::ceil(1.5 / dv_kms)));
    std::vector<Island> islands;

    for (int i = first_pass; i <= last_pass; ) {
        if (passband_mask[static_cast<size_t>(i)] && z_max[static_cast<size_t>(i)] >= 3.5) {
            const int s0 = i;
            int s1 = i;
            double pk_z = z_max[static_cast<size_t>(i)];
            while (s1 + 1 <= last_pass &&
                   passband_mask[static_cast<size_t>(s1 + 1)] &&
                   z_max[static_cast<size_t>(s1 + 1)] >= 3.5) {
                ++s1;
                pk_z = std::max(pk_z, z_max[static_cast<size_t>(s1)]);
            }
            if (s1 - s0 + 1 >= min_seed_bins) {
                int g0 = s0;
                int g1 = s1;
                while (g0 > first_pass &&
                       passband_mask[static_cast<size_t>(g0 - 1)] &&
                       z_max[static_cast<size_t>(g0 - 1)] >= 1.2) {
                    --g0;
                }
                while (g1 < last_pass &&
                       passband_mask[static_cast<size_t>(g1 + 1)] &&
                       z_max[static_cast<size_t>(g1 + 1)] >= 1.2) {
                    ++g1;
                }
                const double w_kms = std::abs(vel_kms[static_cast<size_t>(g1)] - vel_kms[static_cast<size_t>(g0)]);
                const double pad_kms = std::clamp(0.6 * w_kms, 12.0, 35.0);
                const int pad_bins = static_cast<int>(std::ceil(pad_kms / dv_kms));
                Island isl;
                isl.raw_lo = g0;
                isl.raw_hi = g1;
                isl.pad_lo = std::max(first_pass, g0 - pad_bins);
                isl.pad_hi = std::min(last_pass, g1 + pad_bins);
                isl.peak_z = pk_z;
                islands.push_back(isl);
                i = std::max(s1 + 1, g1 + 1);
            } else {
                i = s1 + 1;
            }
        } else {
            ++i;
        }
    }

    if (islands.empty()) {
        // Fallback: compact centered protection mask |v| <= min(40.1, 0.16 * usable_vel_span)
        out.detected = false;
        out.vel_min_kms = 0.0;
        out.vel_max_kms = 0.0;
        const double fallback_v = std::min(40.1, 0.16 * usable_vel_span);
        for (int i = first_pass; i <= last_pass; ++i) {
            const size_t idx = static_cast<size_t>(i);
            if (passband_mask[idx] && std::abs(vel_kms[idx]) <= fallback_v) {
                out.mask[idx] = 1;
            }
        }
        return out;
    }

    out.detected = true;
    double vmin = 1e300;
    double vmax = -1e300;
    for (const auto& isl : islands) {
        const double va = vel_kms[static_cast<size_t>(isl.raw_lo)];
        const double vb = vel_kms[static_cast<size_t>(isl.raw_hi)];
        vmin = std::min(vmin, std::min(va, vb));
        vmax = std::max(vmax, std::max(va, vb));
    }
    out.vel_min_kms = vmin;
    out.vel_max_kms = vmax;

    // Sort & merge overlapping islands or inter-arm gaps < 25 km/s
    std::sort(islands.begin(), islands.end(), [](const Island& a, const Island& b) {
        return a.pad_lo < b.pad_lo;
    });
    const int merge_gap_bins = static_cast<int>(std::ceil(25.0 / dv_kms));
    std::vector<Island> merged;
    merged.push_back(islands[0]);
    for (size_t k = 1; k < islands.size(); ++k) {
        auto& prev = merged.back();
        if (islands[k].pad_lo <= prev.pad_hi + merge_gap_bins) {
            prev.pad_hi = std::max(prev.pad_hi, islands[k].pad_hi);
            prev.raw_lo = std::min(prev.raw_lo, islands[k].raw_lo);
            prev.raw_hi = std::max(prev.raw_hi, islands[k].raw_hi);
            prev.peak_z = std::max(prev.peak_z, islands[k].peak_z);
        } else {
            merged.push_back(islands[k]);
        }
    }

    // Cap total masked fraction at <= 45% of usable passband
    const int max_mask_bins = std::max(4, static_cast<int>(std::floor(0.45 * static_cast<double>(usable_bins))));
    auto count_merged = [&]() -> int {
        int tot = 0;
        for (const auto& isl : merged) tot += (isl.pad_hi - isl.pad_lo + 1);
        return tot;
    };

    int total_masked = count_merged();
    if (total_masked > max_mask_bins) {
        // First shrink padding evenly toward raw_lo..raw_hi
        int excess = total_masked - max_mask_bins;
        int avail_pad = 0;
        for (const auto& isl : merged) {
            avail_pad += (isl.raw_lo - isl.pad_lo) + (isl.pad_hi - isl.raw_hi);
        }
        if (avail_pad > 0) {
            const double keep_frac = std::max(0.0, 1.0 - static_cast<double>(excess) / static_cast<double>(avail_pad));
            for (auto& isl : merged) {
                const int lp = static_cast<int>(std::floor((isl.raw_lo - isl.pad_lo) * keep_frac));
                const int rp = static_cast<int>(std::floor((isl.pad_hi - isl.raw_hi) * keep_frac));
                isl.pad_lo = isl.raw_lo - lp;
                isl.pad_hi = isl.raw_hi + rp;
            }
        }
        total_masked = count_merged();
    }

    if (total_masked > max_mask_bins) {
        // Still over 45%: keep highest-Z islands first up to cap
        std::sort(merged.begin(), merged.end(), [](const Island& a, const Island& b) {
            return a.peak_z > b.peak_z;
        });
        int used = 0;
        for (const auto& isl : merged) {
            const int len = isl.pad_hi - isl.pad_lo + 1;
            if (used + len <= max_mask_bins) {
                for (int i = isl.pad_lo; i <= isl.pad_hi; ++i) {
                    if (passband_mask[static_cast<size_t>(i)]) out.mask[static_cast<size_t>(i)] = 1;
                }
                used += len;
            } else if (used < max_mask_bins) {
                const int rem = max_mask_bins - used;
                const int center = (isl.raw_lo + isl.raw_hi) / 2;
                const int lo = std::max(first_pass, center - rem / 2);
                const int hi = std::min(last_pass, lo + rem - 1);
                for (int i = lo; i <= hi; ++i) {
                    if (passband_mask[static_cast<size_t>(i)]) out.mask[static_cast<size_t>(i)] = 1;
                }
                used += (hi - lo + 1);
                break;
            }
        }
    } else {
        for (const auto& isl : merged) {
            for (int i = isl.pad_lo; i <= isl.pad_hi; ++i) {
                if (passband_mask[static_cast<size_t>(i)]) out.mask[static_cast<size_t>(i)] = 1;
            }
        }
    }

    return out;
}

// Compute Pearson lag-1 autocorrelation on adjacent clean bins of an array
double compute_masked_lag1_autocorr(
    const double* resid,
    const uint8_t* ok_mask,
    int n
) {
    double sum_x = 0.0, sum_y = 0.0;
    int pair_cnt = 0;
    for (int i = 1; i < n; ++i) {
        if (ok_mask[i] && ok_mask[i - 1] && std::isfinite(resid[i]) && std::isfinite(resid[i - 1])) {
            sum_x += resid[i - 1];
            sum_y += resid[i];
            ++pair_cnt;
        }
    }
    if (pair_cnt < 3) return 0.0;
    const double mx = sum_x / static_cast<double>(pair_cnt);
    const double my = sum_y / static_cast<double>(pair_cnt);
    double num = 0.0, vx = 0.0, vy = 0.0;
    for (int i = 1; i < n; ++i) {
        if (ok_mask[i] && ok_mask[i - 1] && std::isfinite(resid[i]) && std::isfinite(resid[i - 1])) {
            const double dx = resid[i - 1] - mx;
            const double dy = resid[i] - my;
            num += dx * dy;
            vx += dx * dx;
            vy += dy * dy;
        }
    }
    const double denom = std::sqrt(vx * vy);
    return (denom > 1e-18) ? std::clamp(num / denom, -1.0, 1.0) : 0.0;
}

// Compute macro-bin lag-1 autocorrelation (window-independent continuum whiteness metric)
double compute_macro_residual_lag1(
    const std::vector<double>& p_db,
    const std::vector<double>& base_db,
    const std::vector<uint8_t>& passband_mask,
    const std::vector<uint8_t>& mask_exclude,
    int first_pass,
    int last_pass
) {
    if (first_pass < 0 || last_pass - first_pass < 16) return 0.0;
    const int valid_span = last_pass - first_pass + 1;
    const int m = (valid_span <= 128) ? std::max(16, valid_span / 4) : std::clamp(valid_span / 24, 128, 160);
    std::vector<double> m_res(static_cast<size_t>(m), 0.0);
    std::vector<uint8_t> m_ok(static_cast<size_t>(m), 0);

    for (int b = 0; b < m; ++b) {
        const int i0 = first_pass + static_cast<int>((static_cast<int64_t>(b) * valid_span) / m);
        int i1 = first_pass + static_cast<int>((static_cast<int64_t>(b + 1) * valid_span) / m);
        if (i1 <= i0) i1 = std::min(last_pass + 1, i0 + 1);
        double sum = 0.0;
        int cnt = 0;
        for (int i = i0; i < i1; ++i) {
            const size_t idx = static_cast<size_t>(i);
            if (passband_mask[idx] && !mask_exclude[idx] && std::isfinite(p_db[idx]) && std::isfinite(base_db[idx])) {
                sum += (p_db[idx] - base_db[idx]);
                ++cnt;
            }
        }
        if (cnt > 0 && cnt * 2 >= (i1 - i0)) {
            m_res[static_cast<size_t>(b)] = sum / static_cast<double>(cnt);
            m_ok[static_cast<size_t>(b)] = 1;
        }
    }
    return compute_masked_lag1_autocorr(m_res.data(), m_ok.data(), m);
}

// Format concise auto_summary string
std::string format_auto_summary(
    BaselineMethod resolved_method,
    int poly_deg_used,
    double cutoff_khz_used,
    double sigma_khz_used,
    int sw_comps,
    double sw_p1_mhz,
    double sw_p2_mhz,
    double quality_ratio
) {
    char buf[160];
    if (resolved_method == BaselineMethod::StandingWave) {
        if (sw_comps >= 2 && sw_p1_mhz > 0.0 && sw_p2_mhz > 0.0) {
            std::snprintf(buf, sizeof(buf), "Standing-Wave (%.2f/%.2f MHz, Q=%.2fx)", sw_p1_mhz, sw_p2_mhz, quality_ratio);
        } else if (sw_comps == 1 && sw_p1_mhz > 0.0) {
            std::snprintf(buf, sizeof(buf), "Standing-Wave (%.2f MHz, Q=%.2fx)", sw_p1_mhz, quality_ratio);
        } else {
            std::snprintf(buf, sizeof(buf), "Standing-Wave Poly-%d (Q=%.2fx)", poly_deg_used, quality_ratio);
        }
    } else if (resolved_method == BaselineMethod::Poly) {
        std::snprintf(buf, sizeof(buf), "Chebyshev Poly-%d (Q=%.2fx)", poly_deg_used, quality_ratio);
    } else if (resolved_method == BaselineMethod::ALS) {
        std::snprintf(buf, sizeof(buf), "Whittaker D3 (%.0f kHz, Q=%.2fx)", cutoff_khz_used, quality_ratio);
    } else if (resolved_method == BaselineMethod::RippleFilter) {
        std::snprintf(buf, sizeof(buf), "Ripple Filter (%.0f kHz, Q=%.2fx)", sigma_khz_used, quality_ratio);
    } else if (resolved_method == BaselineMethod::SavitzkyGolay) {
        std::snprintf(buf, sizeof(buf), "Savitzky-Golay (Q=%.2fx)", quality_ratio);
    } else {
        std::snprintf(buf, sizeof(buf), "Auto (Q=%.2fx)", quality_ratio);
    }
    return std::string(buf);
}

// Compute linear-detrended RMS (in dB) of arr_db on clean passband bins (for hybrid reference quality gate)
double compute_detrended_rms_db(
    const std::vector<double>& arr_db,
    const std::vector<uint8_t>& clean_mask,
    int first_pass,
    int last_pass
) {
    if (first_pass < 0 || last_pass <= first_pass) return 0.0;
    const double inv_span = 1.0 / static_cast<double>(last_pass - first_pass);
    double sw = 0.0, sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
    for (int i = first_pass; i <= last_pass; ++i) {
        const size_t idx = static_cast<size_t>(i);
        if (!clean_mask[idx] || !std::isfinite(arr_db[idx])) continue;
        const double x = 2.0 * static_cast<double>(i - first_pass) * inv_span - 1.0;
        const double y = arr_db[idx];
        sw += 1.0;
        sx += x;
        sy += y;
        sxx += x * x;
        sxy += x * y;
    }
    if (sw < 4.0) return 0.0;
    const double det = sw * sxx - sx * sx;
    double a = sy / sw;
    double b = 0.0;
    if (std::abs(det) > 1e-12) {
        b = (sw * sxy - sx * sy) / det;
        a = (sy - b * sx) / sw;
    }
    double sum_r2 = 0.0;
    for (int i = first_pass; i <= last_pass; ++i) {
        const size_t idx = static_cast<size_t>(i);
        if (!clean_mask[idx] || !std::isfinite(arr_db[idx])) continue;
        const double x = 2.0 * static_cast<double>(i - first_pass) * inv_span - 1.0;
        const double r = arr_db[idx] - (a + b * x);
        sum_r2 += r * r;
    }
    return std::sqrt(sum_r2 / sw);
}

// Forward declaration for internal fit implementation
BaselineResults fit_impl(
    const std::vector<double>& power,
    const std::vector<double>& freqs_mhz,
    const AstroConfig& config,
    const std::vector<uint8_t>* excluded_mask,
    const std::vector<uint8_t>* override_pb_mask,
    int override_edge_left,
    int override_edge_right
);

} // anonymous namespace

// =========================================================================
// Fast O(N) Symmetric Positive-Definite Pentadiagonal LDL^T Solver (BW=2)
// =========================================================================
void solve_pentadiagonal_symmetric(
    int n,
    const double* diag,   // A[i, i]
    const double* sub1,   // A[i+1, i]
    const double* sub2,   // A[i+2, i]
    const double* rhs,
    double* x
) {
    if (n <= 0) return;
    if (n == 1) {
        const double d0 = (std::abs(diag[0]) < 1e-15) ? 1e-15 : diag[0];
        x[0] = rhs[0] / d0;
        return;
    }

    thread_local std::vector<double> tl_D;
    thread_local std::vector<double> tl_invD;
    thread_local std::vector<double> tl_L1;
    thread_local std::vector<double> tl_L2;

    if (static_cast<int>(tl_D.size()) < n) {
        tl_D.resize(static_cast<size_t>(n));
        tl_invD.resize(static_cast<size_t>(n));
    }
    if (static_cast<int>(tl_L1.size()) < std::max(1, n - 1)) tl_L1.resize(static_cast<size_t>(std::max(1, n - 1)));
    if (static_cast<int>(tl_L2.size()) < std::max(1, n - 2)) tl_L2.resize(static_cast<size_t>(std::max(1, n - 2)));

    double* D = tl_D.data();
    double* invD = tl_invD.data();
    double* L1 = tl_L1.data();
    double* L2 = tl_L2.data();

    for (int i = 0; i < n; ++i) {
        double d_val = diag[i];
        if (i >= 1) d_val -= L1[i - 1] * L1[i - 1] * D[i - 1];
        if (i >= 2) d_val -= L2[i - 2] * L2[i - 2] * D[i - 2];
        if (d_val < 1e-15) d_val = 1e-15;
        D[i] = d_val;
        const double inv_d = 1.0 / d_val;
        invD[i] = inv_d;

        if (i < n - 1) {
            double num1 = sub1[i];
            if (i >= 1) num1 -= L2[i - 1] * L1[i - 1] * D[i - 1];
            L1[i] = num1 * inv_d;
        }
        if (i < n - 2) {
            L2[i] = sub2[i] * inv_d;
        }
    }

    for (int i = 0; i < n; ++i) {
        double val = rhs[i];
        if (i >= 1) val -= L1[i - 1] * x[i - 1];
        if (i >= 2) val -= L2[i - 2] * x[i - 2];
        x[i] = val;
    }

    for (int i = 0; i < n; ++i) {
        x[i] *= invD[i];
    }

    for (int i = n - 1; i >= 0; --i) {
        double val = x[i];
        if (i < n - 1) val -= L1[i] * x[i + 1];
        if (i < n - 2) val -= L2[i] * x[i + 2];
        x[i] = val;
    }
}

// =========================================================================
// Fast O(N) Symmetric Positive-Definite Heptadiagonal LDL^T Solver (BW=3)
// =========================================================================
void solve_heptadiagonal_symmetric(
    int n,
    const double* d,    // main diagonal [0..n-1]
    const double* e1,   // sub/super diagonal 1 [0..n-2]
    const double* e2,   // sub/super diagonal 2 [0..n-3]
    const double* e3,   // sub/super diagonal 3 [0..n-4]
    const double* rhs,  // right-hand side [0..n-1]
    double* x           // solution output [0..n-1]
) {
    if (n <= 0) return;
    if (n == 1) {
        const double d0 = (d[0] < 1e-14) ? 1e-14 : d[0];
        x[0] = rhs[0] / d0;
        return;
    }

    thread_local std::vector<double> tl_D;
    thread_local std::vector<double> tl_invD;
    thread_local std::vector<double> tl_L1;
    thread_local std::vector<double> tl_L2;
    thread_local std::vector<double> tl_L3;

    if (static_cast<int>(tl_D.size()) < n) {
        tl_D.resize(static_cast<size_t>(n));
        tl_invD.resize(static_cast<size_t>(n));
    }
    if (static_cast<int>(tl_L1.size()) < std::max(1, n - 1)) tl_L1.resize(static_cast<size_t>(std::max(1, n - 1)));
    if (static_cast<int>(tl_L2.size()) < std::max(1, n - 2)) tl_L2.resize(static_cast<size_t>(std::max(1, n - 2)));
    if (static_cast<int>(tl_L3.size()) < std::max(1, n - 3)) tl_L3.resize(static_cast<size_t>(std::max(1, n - 3)));

    double* D = tl_D.data();
    double* invD = tl_invD.data();
    double* L1 = tl_L1.data();
    double* L2 = tl_L2.data();
    double* L3 = tl_L3.data();

    // Factorization: A = L * D * L^T (bandwidth 3)
    for (int i = 0; i < n; ++i) {
        double d_val = d[i];
        if (i >= 1) d_val -= L1[i - 1] * L1[i - 1] * D[i - 1];
        if (i >= 2) d_val -= L2[i - 2] * L2[i - 2] * D[i - 2];
        if (i >= 3) d_val -= L3[i - 3] * L3[i - 3] * D[i - 3];
        if (d_val < 1e-14) d_val = 1e-14;
        D[i] = d_val;
        const double inv_d = 1.0 / d_val;
        invD[i] = inv_d;

        if (i < n - 1) {
            double num1 = e1[i];
            if (i >= 1) num1 -= L2[i - 1] * L1[i - 1] * D[i - 1];
            if (i >= 2) num1 -= L3[i - 2] * L2[i - 2] * D[i - 2];
            L1[i] = num1 * inv_d;
        }
        if (i < n - 2) {
            double num2 = e2[i];
            if (i >= 1) num2 -= L3[i - 1] * L1[i - 1] * D[i - 1];
            L2[i] = num2 * inv_d;
        }
        if (i < n - 3) {
            L3[i] = e3[i] * inv_d;
        }
    }

    // Forward substitution: L * y = rhs
    for (int i = 0; i < n; ++i) {
        double val = rhs[i];
        if (i >= 1) val -= L1[i - 1] * x[i - 1];
        if (i >= 2) val -= L2[i - 2] * x[i - 2];
        if (i >= 3) val -= L3[i - 3] * x[i - 3];
        x[i] = val;
    }

    // Diagonal scaling: z = D^-1 * y
    for (int i = 0; i < n; ++i) {
        x[i] *= invD[i];
    }

    // Back substitution: L^T * x = z
    for (int i = n - 1; i >= 0; --i) {
        double val = x[i];
        if (i < n - 1) val -= L1[i] * x[i + 1];
        if (i < n - 2) val -= L2[i] * x[i + 2];
        if (i < n - 3) val -= L3[i] * x[i + 3];
        x[i] = val;
    }
}

// =========================================================================
// Slope-Invariant IF Skirt Detector (callable prior to RFIFilter)
// Fits an asymmetric-lower robust quadratic trend T(u) over interior blocks
// |u| <= 0.55, measures detrended drop D(i) + interior ripple sigma_pb +
// relative inward slope S_loc(i), trims up to 30% with shoulder margin.
// =========================================================================
void BaselineFitter::detect_usable_passband(
    const std::vector<double>& power,
    const std::vector<double>& freqs_mhz,
    const AstroConfig& config,
    std::vector<uint8_t>& out_mask,
    int& out_edge_left,
    int& out_edge_right
) {
    const int nfft = static_cast<int>(power.size());
    out_edge_left = 0;
    out_edge_right = 0;
    out_mask.assign(static_cast<size_t>(std::max(0, nfft)), 1);
    if (nfft == 0) return;

    const double safe_edge_frac = std::isfinite(config.passband_edge_fraction)
        ? std::clamp(config.passband_edge_fraction, 0.0, 0.40)
        : 0.08;
    const double min_edge_frac = (config.baseline_method == BaselineMethod::Auto && config.auto_skirt_trim)
        ? std::min(safe_edge_frac, 0.02)
        : safe_edge_frac;
    const int min_edge = static_cast<int>(static_cast<double>(nfft) * min_edge_frac);
    int edge_left = min_edge;
    int edge_right = min_edge;

    if (config.auto_skirt_trim && nfft >= 64) {
        std::vector<double> p_db(static_cast<size_t>(nfft));
        SimdDsp::power_to_db_f64(power.data(), p_db.data(), static_cast<size_t>(nfft), 1e-30);
        for (int i = 0; i < nfft; ++i) {
            if (!std::isfinite(p_db[static_cast<size_t>(i)])) {
                p_db[static_cast<size_t>(i)] = (p_db[static_cast<size_t>(i)] > 0.0) ? 3000.0 : -300.0;
            }
        }

        // Compact H I guard so skirt scan never enters the 21-cm line
        std::vector<uint8_t> hi_guard(static_cast<size_t>(nfft), 0);
        if (static_cast<int>(freqs_mhz.size()) == nfft) {
            const double hi_half_mhz = std::isfinite(config.hi_protection_half_width_khz)
                ? (std::max(0.0, config.hi_protection_half_width_khz) / 1e3)
                : 0.19;
            const double hi_lo = HYDROGEN_REST_FREQ_MHZ - hi_half_mhz;
            const double hi_hi = HYDROGEN_REST_FREQ_MHZ + hi_half_mhz;
            for (int i = 0; i < nfft; ++i) {
                const double f = freqs_mhz[static_cast<size_t>(i)];
                if (f >= hi_lo && f <= hi_hi) hi_guard[static_cast<size_t>(i)] = 1;
            }
        }

        // Robust block-median envelope across spectrum
        const int block_sz = std::clamp(nfft / 256, 4, 32);
        const int n_blocks = (nfft + block_sz - 1) / block_sz;
        std::vector<double> blk_med(static_cast<size_t>(n_blocks));
        std::vector<double> blk_ctr(static_cast<size_t>(n_blocks));
        std::vector<double> blk_u(static_cast<size_t>(n_blocks));
        std::vector<uint8_t> blk_is_hi(static_cast<size_t>(n_blocks), 0);
        std::vector<double> blk_tmp;
        blk_tmp.reserve(static_cast<size_t>(block_sz));

        const double half_n = 0.5 * static_cast<double>(std::max(1, nfft - 1));
        for (int b = 0; b < n_blocks; ++b) {
            const int i0 = b * block_sz;
            const int i1 = std::min(nfft, i0 + block_sz);
            blk_tmp.clear();
            int hi_cnt = 0;
            for (int i = i0; i < i1; ++i) {
                blk_tmp.push_back(p_db[static_cast<size_t>(i)]);
                if (hi_guard[static_cast<size_t>(i)]) ++hi_cnt;
            }
            blk_med[static_cast<size_t>(b)] = median_of_inplace(blk_tmp);
            blk_ctr[static_cast<size_t>(b)] = 0.5 * static_cast<double>(i0 + i1 - 1);
            blk_u[static_cast<size_t>(b)] = (blk_ctr[static_cast<size_t>(b)] - half_n) / half_n;
            blk_is_hi[static_cast<size_t>(b)] = (hi_cnt * 2 >= (i1 - i0)) ? 1 : 0;
        }

        // Interpolate block-median envelope to per-bin resolution
        std::vector<double> env(static_cast<size_t>(nfft));
        int b_cur = 0;
        for (int i = 0; i < nfft; ++i) {
            const double x = static_cast<double>(i);
            while (b_cur + 1 < n_blocks - 1 && x > blk_ctr[static_cast<size_t>(b_cur + 1)]) ++b_cur;
            if (x <= blk_ctr[0]) {
                env[static_cast<size_t>(i)] = blk_med[0];
            } else if (x >= blk_ctr[static_cast<size_t>(n_blocks - 1)]) {
                env[static_cast<size_t>(i)] = blk_med[static_cast<size_t>(n_blocks - 1)];
            } else {
                const double span = std::max(1e-9, blk_ctr[static_cast<size_t>(b_cur + 1)] - blk_ctr[static_cast<size_t>(b_cur)]);
                const double t = (x - blk_ctr[static_cast<size_t>(b_cur)]) / span;
                env[static_cast<size_t>(i)] = blk_med[static_cast<size_t>(b_cur)] +
                                              t * (blk_med[static_cast<size_t>(b_cur + 1)] - blk_med[static_cast<size_t>(b_cur)]);
            }
        }

        // Select interior blocks |u| <= 0.55 (excluding H I blocks when >= 6 non-HI blocks remain)
        std::vector<int> int_blks;
        int_blks.reserve(static_cast<size_t>(n_blocks));
        for (int b = 0; b < n_blocks; ++b) {
            if (std::abs(blk_u[static_cast<size_t>(b)]) <= 0.55 && !blk_is_hi[static_cast<size_t>(b)]) {
                int_blks.push_back(b);
            }
        }
        if (int_blks.size() < 6) {
            int_blks.clear();
            for (int b = 0; b < n_blocks; ++b) {
                if (std::abs(blk_u[static_cast<size_t>(b)]) <= 0.55) {
                    int_blks.push_back(b);
                }
            }
        }

        if (int_blks.size() >= 4) {
            // Fit asymmetric-lower robust quadratic trend T(u) = c0 + c1*u + c2*u^2 over |u| <= 0.55
            const size_t nb_int = int_blks.size();
            std::vector<double> w_int(nb_int, 1.0);
            std::vector<double> r_int(nb_int, 0.0);
            double tc[3] = {0.0, 0.0, 0.0};

            for (int iter = 0; iter < 5; ++iter) {
                double A[3][3] = {};
                double rhs_q[3] = {};
                double sum_w = 0.0;
                for (size_t k = 0; k < nb_int; ++k) {
                    const int bi = int_blks[k];
                    const double u = blk_u[static_cast<size_t>(bi)];
                    const double y = blk_med[static_cast<size_t>(bi)];
                    const double wk = w_int[k];
                    const double phi[3] = {1.0, u, u * u};
                    for (int r = 0; r < 3; ++r) {
                        rhs_q[r] += wk * phi[r] * y;
                        for (int c = 0; c < 3; ++c) {
                            A[r][c] += wk * phi[r] * phi[c];
                        }
                    }
                    sum_w += wk;
                }
                // Mild ridge on quadratic term so sparse interior blocks never blow up
                A[0][0] += 1e-12;
                A[1][1] += 1e-6 * std::max(1.0, sum_w);
                A[2][2] += 1e-3 * std::max(1.0, sum_w);
                if (!solve_3x3(A, rhs_q, tc)) {
                    std::vector<double> vals;
                    vals.reserve(nb_int);
                    for (int bi : int_blks) vals.push_back(blk_med[static_cast<size_t>(bi)]);
                    tc[0] = median_of_inplace(vals);
                    tc[1] = 0.0;
                    tc[2] = 0.0;
                    break;
                }

                if (iter + 1 >= 5) break;

                for (size_t k = 0; k < nb_int; ++k) {
                    const int bi = int_blks[k];
                    const double u = blk_u[static_cast<size_t>(bi)];
                    r_int[k] = blk_med[static_cast<size_t>(bi)] - (tc[0] + tc[1] * u + tc[2] * u * u);
                }
                std::vector<double> r_copy = r_int;
                const double med_r = median_of_inplace(r_copy);
                for (double& rv : r_copy) rv = std::abs(rv - med_r);
                const double mad_s = std::max(0.02, 1.4826 * median_of_inplace(r_copy));
                const double delta = 1.5 * mad_s;
                for (size_t k = 0; k < nb_int; ++k) {
                    const double rk = r_int[k];
                    const double ar = std::abs(rk);
                    const double hub = (ar <= delta) ? 1.0 : (delta / ar);
                    // Asymmetric-lower weighting so unmasked emission / FM spikes never pull trend upward
                    const double asym = (rk > 0.0) ? 0.35 : 0.65;
                    w_int[k] = hub * asym;
                }
            }

            // Clamp extrapolated quadratic curvature so an interior ripple valley cannot curve
            // upward toward the edges and false-trigger skirt trimming on flat passbands.
            const double c0 = tc[0];
            const double c1 = tc[1];
            const double c2 = std::clamp(tc[2], -2.5, 0.25);

            // Measure interior lower-envelope drop, block-to-block thermal scatter, and interior step slope
            // separately so bounded standing-wave ripples never blind IF skirt detection.
            std::vector<double> int_res;
            int_res.reserve(nb_int);
            std::vector<double> blk_diffs;
            blk_diffs.reserve(nb_int);
            for (size_t k = 0; k < nb_int; ++k) {
                const int bi = int_blks[k];
                const double u = blk_u[static_cast<size_t>(bi)];
                const double t_val = c0 + c1 * u + c2 * u * u;
                const double rv = blk_med[static_cast<size_t>(bi)] - t_val;
                int_res.push_back(rv);
                if (k > 0 && int_blks[k] == int_blks[k - 1] + 1) {
                    blk_diffs.push_back(std::abs(rv - int_res[k - 1]));
                }
            }
            std::vector<double> int_res_sorted = int_res;
            std::sort(int_res_sorted.begin(), int_res_sorted.end());
            const double q05_drop = std::max(0.0, -quantile_sorted(int_res_sorted, 0.05));
            const double sigma_blk_noise = blk_diffs.empty()
                ? 0.0
                : (1.4826 * median_of_inplace(blk_diffs) / std::sqrt(2.0));

            // Detrended envelope det[i] = env[i] - T(u_i) and drop D(i) = -det[i]
            std::vector<double> det(static_cast<size_t>(nfft));
            for (int i = 0; i < nfft; ++i) {
                const double u = (static_cast<double>(i) - half_n) / half_n;
                det[static_cast<size_t>(i)] = env[static_cast<size_t>(i)] - (c0 + c1 * u + c2 * u * u);
            }

            const int max_edge_cap = (nfft - std::max(16, nfft / 4)) / 2;
            const int max_edge = std::min(max_edge_cap, std::max(min_edge, static_cast<int>(static_cast<double>(nfft) * 0.30)));
            const int slope_step = std::max(block_sz, nfft / 48);

            // Measure actual 90th-percentile interior step slope over slope_step across |u| <= 0.55
            std::vector<double> int_slopes;
            int_slopes.reserve(nb_int);
            for (int bi : int_blks) {
                const int i_ctr = std::clamp(static_cast<int>(std::lround(blk_ctr[static_cast<size_t>(bi)])), 0, nfft - 1);
                const int i_next = i_ctr + slope_step;
                if (i_next < nfft && !hi_guard[static_cast<size_t>(i_ctr)] && !hi_guard[static_cast<size_t>(i_next)]) {
                    const double u_next = (static_cast<double>(i_next) - half_n) / half_n;
                    if (std::abs(u_next) <= 0.60) {
                        int_slopes.push_back(std::abs(det[static_cast<size_t>(i_next)] - det[static_cast<size_t>(i_ctr)]));
                    }
                }
            }
            double s_int_q90 = 0.0;
            if (!int_slopes.empty()) {
                std::sort(int_slopes.begin(), int_slopes.end());
                s_int_q90 = quantile_sorted(int_slopes, 0.90);
            }

            const double drop_thresh = std::max({0.85, 1.35 * q05_drop + 0.20, 3.2 * sigma_blk_noise});
            const double steep_drop_thresh = std::max({0.18, 1.15 * q05_drop + 0.08, 1.8 * sigma_blk_noise});
            const double steep_slope_thresh = std::max({0.20, 1.45 * s_int_q90 + 0.08, 2.2 * sigma_blk_noise});

            // Independently scan inward on left edge using detrended drop D(i) and relative inward slope S_loc(i)
            while (edge_left < max_edge && !hi_guard[static_cast<size_t>(edge_left)]) {
                const double d_drop = -det[static_cast<size_t>(edge_left)];
                const double s_loc = det[static_cast<size_t>(std::min(nfft - 1, edge_left + slope_step))] - det[static_cast<size_t>(edge_left)];
                if (d_drop > drop_thresh || (s_loc > steep_slope_thresh && d_drop > steep_drop_thresh)) {
                    ++edge_left;
                } else {
                    break;
                }
            }

            // Independently scan inward on right edge
            while (edge_right < max_edge) {
                const int idx = nfft - 1 - edge_right;
                if (idx <= edge_left || hi_guard[static_cast<size_t>(idx)]) break;
                const double d_drop = -det[static_cast<size_t>(idx)];
                const double s_loc = det[static_cast<size_t>(std::max(0, idx - slope_step))] - det[static_cast<size_t>(idx)];
                if (d_drop > drop_thresh || (s_loc > steep_slope_thresh && d_drop > steep_drop_thresh)) {
                    ++edge_right;
                } else {
                    break;
                }
            }

            // Apply proportional transition-knee shoulder margin when steep skirt trimming activates
            const int base_shoulder = std::max(1, nfft / 28);
            const int max_shoulder = std::max(base_shoulder, nfft / 16);
            if (edge_left > min_edge) {
                const int shoulder_l = std::clamp(std::max(base_shoulder, (edge_left - min_edge) / 2), base_shoulder, max_shoulder);
                const int target_l = std::min(max_edge, edge_left + shoulder_l);
                while (edge_left < target_l && !hi_guard[static_cast<size_t>(edge_left)]) {
                    ++edge_left;
                }
            }
            if (edge_right > min_edge) {
                const int shoulder_r = std::clamp(std::max(base_shoulder, (edge_right - min_edge) / 2), base_shoulder, max_shoulder);
                const int target_r = std::min(max_edge, edge_right + shoulder_r);
                while (edge_right < target_r) {
                    const int idx = nfft - 1 - edge_right;
                    if (idx <= edge_left + 16 || hi_guard[static_cast<size_t>(idx)]) break;
                    ++edge_right;
                }
            }
        }
    }

    out_edge_left = edge_left;
    out_edge_right = edge_right;
    out_mask.assign(static_cast<size_t>(nfft), 1);
    for (int i = 0; i < edge_left && i < nfft; ++i) {
        out_mask[static_cast<size_t>(i)] = 0;
    }
    for (int i = std::max(0, nfft - edge_right); i < nfft; ++i) {
        out_mask[static_cast<size_t>(i)] = 0;
    }
}

namespace {

// =========================================================================
// Solver 1: Whittaker / ALS (Quintic D3^T D3 default, Cubic D2^T D2 option)
// =========================================================================
std::vector<double> fit_als_impl(
    const std::vector<double>& p_db,
    const std::vector<double>& freqs_mhz,
    const std::vector<uint8_t>& passband_mask,
    const std::vector<uint8_t>& hi_window,
    const AstroConfig& config
) {
    const int n = static_cast<int>(p_db.size());
    if (n < 4) return p_db;

    int first_pass = -1, last_pass = -1;
    for (int i = 0; i < n; ++i) {
        if (passband_mask[static_cast<size_t>(i)]) {
            if (first_pass < 0) first_pass = i;
            last_pass = i;
        }
    }
    if (first_pass < 0 || last_pass - first_pass < 3) return p_db;

    const int valid_span = last_pass - first_pass + 1;
    const int m = compute_macro_bin_count(valid_span);
    const double passband_span_khz = compute_passband_span_khz(freqs_mhz, first_pass, last_pass, n, config.sample_rate_hz);

    const int diff_order = (config.als_diff_order == 2) ? 2 : 3;
    const double lam_scale = std::max(1e-3, config.als_lambda / 200.0);
    const bool use_huber = (std::abs(config.als_p - 0.5) < 0.005);
    const double p_asym = std::clamp(config.als_p, 1e-4, 0.9999);
    const double twicing_scale = use_huber ? 1.0 : std::clamp(1.0 - std::abs(1.0 - 2.0 * p_asym), 0.0, 1.0);
    const double lam = compute_whittaker_lambda(m, passband_span_khz, config.als_cutoff_khz, diff_order, lam_scale, twicing_scale);

    return solve_whittaker_d3_gap_bridge(p_db, passband_mask, hi_window, lam, config.als_p, use_huber, diff_order);
}

// =========================================================================
// Solver 2: Gap-Aware Orthogonal Chebyshev Polynomial via Householder QR + Huber IRLS
// =========================================================================
std::vector<double> fit_poly_impl(
    const std::vector<double>& p_db,
    const std::vector<double>& freqs_mhz,
    const std::vector<uint8_t>& passband_mask,
    const std::vector<uint8_t>& hi_window,
    const AstroConfig& config
) {
    const int n = static_cast<int>(p_db.size());
    if (n < 4) return p_db;

    int first_pass = -1, last_pass = -1;
    int clean_count = 0;
    for (int i = 0; i < n; ++i) {
        const size_t idx = static_cast<size_t>(i);
        if (passband_mask[idx]) {
            if (first_pass < 0) first_pass = i;
            last_pass = i;
            if (!hi_window[idx]) ++clean_count;
        }
    }
    if (first_pass < 0) return p_db;

    // Gap-aware dynamic degree cap & g^4 curvature regularization to prevent Runge blowup
    const int d_cfg = std::clamp(config.poly_degree, 2, 20);
    const double g = compute_gap_fraction(passband_mask, hi_window, first_pass, last_pass);
    const int d_gap_cap = std::max(3, static_cast<int>(std::floor(2.35 / std::max(g, 0.05))));
    const int deg = std::min(d_cfg, d_gap_cap);
    const int p = deg + 1;
    if (clean_count < p + 2) return p_db;

    const bool use_freq = (static_cast<int>(freqs_mhz.size()) == n) &&
                          (std::abs(freqs_mhz[static_cast<size_t>(last_pass)] -
                                    freqs_mhz[static_cast<size_t>(first_pass)]) > 1e-9);
    const double x_lo = use_freq ? freqs_mhz[static_cast<size_t>(first_pass)] : static_cast<double>(first_pass);
    const double x_hi = use_freq ? freqs_mhz[static_cast<size_t>(last_pass)] : static_cast<double>(last_pass);
    const double x_mid = 0.5 * (x_lo + x_hi);
    const double inv_half = 1.0 / (0.5 * (x_hi - x_lo));

    thread_local std::vector<double> u_vec, weights, res_scratch;
    u_vec.resize(static_cast<size_t>(n));
    weights.assign(static_cast<size_t>(n), 0.0);

    for (int i = 0; i < n; ++i) {
        const size_t idx = static_cast<size_t>(i);
        const double xv = use_freq ? freqs_mhz[idx] : static_cast<double>(i);
        u_vec[idx] = (xv - x_mid) * inv_half;
        if (passband_mask[idx] && !hi_window[idx]) {
            weights[idx] = 1.0;
        }
    }

    thread_local ChunkedHouseholderQR qr;
    double coeffs[21] = {};
    double phi[21] = {};

    const double g_clamped = std::clamp(g, 0.0, 0.85);
    const double g4 = g_clamped * g_clamped * g_clamped * g_clamped;
    const double reg_base = 2e-9 + 5e-6 * g4;

    // 5-iteration symmetric Huber MAD IRLS with gap-scaled curvature-regularized Householder QR
    constexpr int kIters = 5;
    for (int iter = 0; iter < kIters; ++iter) {
        qr.reset(p);
        double sum_w = 0.0;
        for (int i = first_pass; i <= last_pass; ++i) {
            const size_t idx = static_cast<size_t>(i);
            const double wi = weights[idx];
            if (wi <= 0.0) continue;
            eval_chebyshev_basis(u_vec[idx], deg, phi);
            qr.add_row(phi, p_db[idx], std::sqrt(wi));
            sum_w += wi;
        }

        // Gap-scaled curvature-regularization pseudo-rows: sqrt(gamma) * k^2 * c_k = 0 (k >= 2)
        const double sqrt_gamma = std::sqrt(reg_base * std::max(1.0, sum_w));
        for (int k = 2; k <= deg; ++k) {
            qr.add_reg_diag(k, sqrt_gamma * static_cast<double>(k * k));
        }
        qr.solve(coeffs);

        if (iter + 1 >= kIters) break;

        res_scratch.clear();
        if (res_scratch.capacity() < static_cast<size_t>(clean_count)) {
            res_scratch.reserve(static_cast<size_t>(clean_count));
        }
        for (int i = first_pass; i <= last_pass; ++i) {
            const size_t idx = static_cast<size_t>(i);
            if (passband_mask[idx] && !hi_window[idx]) {
                const double fitted = eval_chebyshev_clenshaw(u_vec[idx], coeffs, deg);
                res_scratch.push_back(p_db[idx] - fitted);
            }
        }
        const double med_r = median_of_inplace(res_scratch);
        for (double& r : res_scratch) r = std::abs(r - med_r);
        const double mad_sigma = std::max(1e-4, 1.4826 * median_of_inplace(res_scratch));
        const double delta = 1.345 * mad_sigma;

        for (int i = first_pass; i <= last_pass; ++i) {
            const size_t idx = static_cast<size_t>(i);
            if (passband_mask[idx] && !hi_window[idx]) {
                const double fitted = eval_chebyshev_clenshaw(u_vec[idx], coeffs, deg);
                const double a = std::abs(p_db[idx] - fitted);
                weights[idx] = (a <= delta) ? 1.0 : (delta / a);
            }
        }
    }

    // Evaluate smoothly: Clenshaw inside [-1, 1], bounded C1 tangent continuation on outer skirts
    const double y_left = eval_chebyshev_clenshaw(-1.0, coeffs, deg);
    const double y_right = eval_chebyshev_clenshaw(1.0, coeffs, deg);
    const double s_left = eval_chebyshev_endpoint_deriv(coeffs, deg, -1.0);
    const double s_right = eval_chebyshev_endpoint_deriv(coeffs, deg, 1.0);

    std::vector<double> baseline_db(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        const size_t idx = static_cast<size_t>(i);
        const double u = u_vec[idx];
        if (u < -1.0) {
            baseline_db[idx] = smooth_tangent_extrap(y_left, s_left, -1.0 - u, -1.0, 0.15, 6.0);
        } else if (u > 1.0) {
            baseline_db[idx] = smooth_tangent_extrap(y_right, s_right, u - 1.0, +1.0, 0.15, 6.0);
        } else {
            baseline_db[idx] = eval_chebyshev_clenshaw(u, coeffs, deg);
        }
    }

    return baseline_db;
}

// =========================================================================
// Solver 3: Ripple Filter (D3^T D3 Curvature Inpainting + Tukey Twicing)
// =========================================================================
std::vector<double> fit_filter_impl(
    const std::vector<double>& p_db,
    const std::vector<double>& freqs_mhz,
    const std::vector<uint8_t>& passband_mask,
    const std::vector<uint8_t>& hi_window,
    const AstroConfig& config
) {
    const int n = static_cast<int>(p_db.size());
    if (n < 4) return p_db;

    std::vector<double> work = build_inpainted_work_spectrum(p_db, freqs_mhz, passband_mask, hi_window, config);

    const double bin_res_hz = (config.sample_rate_hz > 0.0)
                                  ? (config.sample_rate_hz / static_cast<double>(n))
                                  : 1.0;
    const double sigma_bins = std::clamp(
        (config.filter_smoothing_sigma_khz * 1e3) / std::max(1e-6, bin_res_hz),
        3.0,
        std::max(3.0, 0.45 * static_cast<double>(n))
    );

    // Tukey twicing: B1 = G(work); B2 = B1 + G(work - B1)
    // Transfer function: 2*G - G^2 = 1 - (1 - G)^2 -> <0.2% attenuation on 0.75 MHz ripples
    std::vector<double> b1 = gaussian_smooth_1d(work, sigma_bins);
    std::vector<double> resid(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        resid[static_cast<size_t>(i)] = work[static_cast<size_t>(i)] - b1[static_cast<size_t>(i)];
    }
    std::vector<double> g_resid = gaussian_smooth_1d(resid, sigma_bins);
    std::vector<double> b2(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        b2[static_cast<size_t>(i)] = b1[static_cast<size_t>(i)] + g_resid[static_cast<size_t>(i)];
    }
    return b2;
}

// =========================================================================
// Solver 4: Moment-Preserving Degree-4 Savitzky-Golay Filter (O(N log N))
// =========================================================================
std::vector<double> fit_savgol_impl(
    const std::vector<double>& p_db,
    const std::vector<double>& freqs_mhz,
    const std::vector<uint8_t>& passband_mask,
    const std::vector<uint8_t>& hi_window,
    const AstroConfig& config
) {
    const int n = static_cast<int>(p_db.size());
    if (n < 8) return p_db;

    std::vector<double> work = build_inpainted_work_spectrum(p_db, freqs_mhz, passband_mask, hi_window, config);

    const double bin_res_hz = (config.sample_rate_hz > 0.0)
                                  ? (config.sample_rate_hz / static_cast<double>(n))
                                  : 1.0;
    const double safe_sig_khz = (std::isfinite(config.filter_smoothing_sigma_khz) && config.filter_smoothing_sigma_khz > 0.0)
        ? config.filter_smoothing_sigma_khz : 30.0;
    const double sigma_bins = std::max(3.0, (safe_sig_khz * 1e3) / std::max(1e-6, bin_res_hz));
    const double h_max_d = static_cast<double>(std::max(5, n / 6));
    const double raw_h = std::round(2.4 * sigma_bins);
    const int H = static_cast<int>(std::isfinite(raw_h) ? std::clamp(raw_h, 5.0, h_max_d) : h_max_d);

    // Exact degree-4 Savitzky-Golay weights at k=0 over [-H..H] via 3x3 even-moment Vandermonde system
    // Normalized coordinate u_k = k / H in [-1, 1] avoids H^8 conditioning blowup for large H.
    double S[5] = {}; // S[r] = sum_{k=-H}^H (k/H)^(2*r), r = 0..4
    S[0] = 1.0;       // k = 0 term
    const double inv_H = 1.0 / static_cast<double>(H);
    for (int k = 1; k <= H; ++k) {
        const double u = static_cast<double>(k) * inv_H;
        const double u2 = u * u;
        double pow_u = 1.0;
        for (int r = 0; r < 5; ++r) {
            S[r] += 2.0 * pow_u;
            pow_u *= u2;
        }
    }

    const double M[3][3] = {
        {S[0], S[1], S[2]},
        {S[1], S[2], S[3]},
        {S[2], S[3], S[4]}
    };
    const double rhs_sg[3] = {1.0, 0.0, 0.0};
    double a_sg[3] = {1.0 / S[0], 0.0, 0.0};
    solve_3x3(M, rhs_sg, a_sg);

    std::vector<double> hk(static_cast<size_t>(H) + 1);
    for (int k = 0; k <= H; ++k) {
        const double u = static_cast<double>(k) * inv_H;
        const double u2 = u * u;
        hk[static_cast<size_t>(k)] = a_sg[0] + a_sg[1] * u2 + a_sg[2] * (u2 * u2);
    }

    return convolve_symmetric_kernel_1d(work, hk, true);
}

// =========================================================================
// Solver 5: Coaxial Standing-Wave Reflection Solver (WLS Periodogram + QR)
// =========================================================================
std::vector<double> fit_standing_wave_impl(
    const std::vector<double>& p_db,
    const std::vector<double>& freqs_mhz,
    const std::vector<uint8_t>& passband_mask,
    const std::vector<uint8_t>& hi_window,
    const AstroConfig& config,
    int* out_components_used,
    double* out_period1_mhz,
    double* out_period2_mhz,
    const std::vector<double>* precomputed_taus = nullptr
) {
    if (out_components_used) *out_components_used = 0;
    if (out_period1_mhz) *out_period1_mhz = 0.0;
    if (out_period2_mhz) *out_period2_mhz = 0.0;

    const int n = static_cast<int>(p_db.size());
    if (n < 16) return p_db;

    const int d_c = std::clamp(config.poly_degree, 4, 6);
    const int p_poly = d_c + 1;

    int first_pass = -1, last_pass = -1;
    int hi_first = -1, hi_last = -1;
    int clean_count = 0;
    for (int i = 0; i < n; ++i) {
        const size_t idx = static_cast<size_t>(i);
        if (passband_mask[idx]) {
            if (first_pass < 0) first_pass = i;
            last_pass = i;
            if (hi_window[idx]) {
                if (hi_first < 0) hi_first = i;
                hi_last = i;
            } else {
                ++clean_count;
            }
        }
    }
    if (first_pass < 0 || clean_count < p_poly + 8) return p_db;

    const bool use_freq = (static_cast<int>(freqs_mhz.size()) == n) &&
                          (std::abs(freqs_mhz[static_cast<size_t>(last_pass)] -
                                    freqs_mhz[static_cast<size_t>(first_pass)]) > 1e-9);
    const double x_lo = use_freq ? freqs_mhz[static_cast<size_t>(first_pass)] : static_cast<double>(first_pass);
    const double x_hi = use_freq ? freqs_mhz[static_cast<size_t>(last_pass)] : static_cast<double>(last_pass);
    const double x_mid = 0.5 * (x_lo + x_hi);
    const double x_half = 0.5 * (x_hi - x_lo);
    const double inv_half = 1.0 / x_half;

    const double passband_span_mhz = compute_passband_span_khz(freqs_mhz, first_pass, last_pass, n, config.sample_rate_hz) * 1e-3;
    const double bin_width_mhz = passband_span_mhz / static_cast<double>(std::max(1, last_pass - first_pass));
    const double gap_mhz = (hi_first >= 0)
                               ? (use_freq
                                      ? (std::abs(freqs_mhz[static_cast<size_t>(hi_last)] -
                                                  freqs_mhz[static_cast<size_t>(hi_first)]) + bin_width_mhz)
                                      : (static_cast<double>(hi_last - hi_first + 1) * bin_width_mhz))
                               : 0.0;

    std::vector<double> u_vec(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        const double xv = use_freq ? freqs_mhz[static_cast<size_t>(i)] : static_cast<double>(i);
        u_vec[static_cast<size_t>(i)] = (xv - x_mid) * inv_half;
    }

    // Robust clean passband dynamic range for physical amplitude/gap-stability checks
    std::vector<double> clean_vals;
    clean_vals.reserve(static_cast<size_t>(clean_count));
    for (int i = first_pass; i <= last_pass; ++i) {
        const size_t idx = static_cast<size_t>(i);
        if (passband_mask[idx] && !hi_window[idx]) clean_vals.push_back(p_db[idx]);
    }
    std::sort(clean_vals.begin(), clean_vals.end());
    const double p05_db = clean_vals[clean_vals.size() / 20];
    const double p95_db = clean_vals[(clean_vals.size() * 19) / 20];
    const double clean_span_db = std::max(0.5, p95_db - p05_db);

    auto tau_to_omega_u = [&](double tau_cyc_per_mhz) -> double {
        return kPi * passband_span_mhz * tau_cyc_per_mhz;
    };

    auto eval_model = [&](double u, const double* coeffs, const std::vector<double>& taus) -> double {
        double val = eval_chebyshev_clenshaw(u, coeffs, d_c);
        for (size_t k = 0; k < taus.size(); ++k) {
            const double ang = tau_to_omega_u(taus[k]) * u;
            const int base = p_poly + 2 * static_cast<int>(k);
            val += coeffs[base] * std::cos(ang) + coeffs[base + 1] * std::sin(ang);
        }
        return val;
    };

    std::vector<double> accepted_taus;
    if (precomputed_taus != nullptr) {
        accepted_taus = *precomputed_taus;
    } else {
        // Build linear-averaged clean macro-bins strictly on passband_mask && !hi_window
        double ref_db = 0.0;
        thread_local std::vector<double> p_lin_slice;
        build_shifted_linear_slice(p_db, first_pass, last_pass, passband_mask, hi_window, ref_db, p_lin_slice);

        const int valid_span = last_pass - first_pass + 1;
        const int m_target = (valid_span <= 64) ? valid_span : std::clamp(valid_span / 16, 64, 240);
        std::vector<double> macro_u;
        std::vector<double> macro_y;
        std::vector<double> macro_w;
        macro_u.reserve(static_cast<size_t>(m_target));
        macro_y.reserve(static_cast<size_t>(m_target));
        macro_w.reserve(static_cast<size_t>(m_target));

        double total_macro_w = 0.0;
        for (int b = 0; b < m_target; ++b) {
            const int i0 = first_pass + static_cast<int>((static_cast<int64_t>(b) * valid_span) / m_target);
            int i1 = first_pass + static_cast<int>((static_cast<int64_t>(b + 1) * valid_span) / m_target);
            if (i1 <= i0) i1 = std::min(last_pass + 1, i0 + 1);

            double sum_u = 0.0, sum_lin = 0.0;
            int cnt = 0;
            for (int i = i0; i < i1; ++i) {
                const size_t idx = static_cast<size_t>(i);
                if (passband_mask[idx] && !hi_window[idx]) {
                    sum_u += u_vec[idx];
                    sum_lin += p_lin_slice[static_cast<size_t>(i - first_pass)];
                    ++cnt;
                }
            }
            if (cnt > 0) {
                macro_u.push_back(sum_u / static_cast<double>(cnt));
                macro_y.push_back(ref_db + 10.0 * std::log10(std::max(1e-30, sum_lin / static_cast<double>(cnt))));
                const double wb = static_cast<double>(cnt);
                macro_w.push_back(wb);
                total_macro_w += wb;
            }
        }
        const int m_clean = static_cast<int>(macro_u.size());
        if (m_clean < p_poly + 6) {
            AstroConfig fallback_cfg = config;
            fallback_cfg.poly_degree = d_c;
            return fit_poly_impl(p_db, freqs_mhz, passband_mask, hi_window, fallback_cfg);
        }

        StandingWaveDiscoveryResult disc = discover_standing_wave_modes(
            p_db, u_vec, passband_mask, hi_window, first_pass, last_pass, hi_first,
            clean_count, passband_span_mhz, gap_mhz, clean_span_db, d_c,
            macro_u, macro_y, macro_w, total_macro_w, config
        );
        accepted_taus = std::move(disc.accepted_taus);
    }

    // Stage C: Final full-resolution joint Householder QR + 3-iteration symmetric Huber IRLS
    // Precomputes cos/sin basis tables once per solve to avoid 6x redundant trig calls across IRLS & eval.
    thread_local ChunkedHouseholderQR qr;
    thread_local std::vector<double> tl_cos[2];
    thread_local std::vector<double> tl_sin[2];
    const int pb_len = last_pass - first_pass + 1;

    auto precompute_trig = [&](const std::vector<double>& taus) {
        const int n_modes = std::min(2, static_cast<int>(taus.size()));
        for (int k = 0; k < n_modes; ++k) {
            const double om = tau_to_omega_u(taus[static_cast<size_t>(k)]);
            tl_cos[k].resize(static_cast<size_t>(pb_len));
            tl_sin[k].resize(static_cast<size_t>(pb_len));
            for (int j = 0; j < pb_len; ++j) {
                const double ang = om * u_vec[static_cast<size_t>(first_pass + j)];
                tl_cos[k][static_cast<size_t>(j)] = std::cos(ang);
                tl_sin[k][static_cast<size_t>(j)] = std::sin(ang);
            }
        }
    };

    auto solve_full_irls = [&](const std::vector<double>& taus, double* out_coeffs) {
        const int n_modes = std::min(2, static_cast<int>(taus.size()));
        const int p_tot = p_poly + 2 * n_modes;
        precompute_trig(taus);

        std::vector<double> w_full(static_cast<size_t>(n), 0.0);
        for (int i = first_pass; i <= last_pass; ++i) {
            const size_t idx = static_cast<size_t>(i);
            if (passband_mask[idx] && !hi_window[idx]) w_full[idx] = 1.0;
        }

        std::vector<double> res_scratch;
        res_scratch.reserve(static_cast<size_t>(clean_count));
        double phi[16] = {};

        auto eval_cached = [&](int i, const double* c) -> double {
            const size_t idx = static_cast<size_t>(i);
            const size_t j = static_cast<size_t>(i - first_pass);
            double val = eval_chebyshev_clenshaw(u_vec[idx], c, d_c);
            for (int k = 0; k < n_modes; ++k) {
                const int base = p_poly + 2 * k;
                val += c[base] * tl_cos[k][j] + c[base + 1] * tl_sin[k][j];
            }
            return val;
        };

        constexpr int kIters = 3;
        for (int iter = 0; iter < kIters; ++iter) {
            qr.reset(p_tot);
            double sum_w = 0.0;
            for (int i = first_pass; i <= last_pass; ++i) {
                const size_t idx = static_cast<size_t>(i);
                const double wi = w_full[idx];
                if (wi <= 0.0) continue;
                const size_t j = static_cast<size_t>(i - first_pass);
                eval_chebyshev_basis(u_vec[idx], d_c, phi);
                for (int k = 0; k < n_modes; ++k) {
                    phi[p_poly + 2 * k] = tl_cos[k][j];
                    phi[p_poly + 2 * k + 1] = tl_sin[k][j];
                }
                qr.add_row(phi, p_db[idx], std::sqrt(wi));
                sum_w += wi;
            }

            const double sqrt_gamma = std::sqrt(1e-8 * std::max(1.0, sum_w));
            for (int k = 2; k <= d_c; ++k) {
                qr.add_reg_diag(k, sqrt_gamma * static_cast<double>(k * k));
            }
            const double sin_reg = std::sqrt(1e-12 * std::max(1.0, sum_w));
            for (int k = 0; k < 2 * n_modes; ++k) {
                qr.add_reg_diag(p_poly + k, sin_reg);
            }
            qr.solve(out_coeffs);

            if (iter + 1 >= kIters) break;

            res_scratch.clear();
            for (int i = first_pass; i <= last_pass; ++i) {
                const size_t idx = static_cast<size_t>(i);
                if (passband_mask[idx] && !hi_window[idx]) {
                    res_scratch.push_back(p_db[idx] - eval_cached(i, out_coeffs));
                }
            }
            const double med_r = median_of_inplace(res_scratch);
            for (double& r : res_scratch) r = std::abs(r - med_r);
            const double mad_sigma = std::max(1e-4, 1.4826 * median_of_inplace(res_scratch));
            const double delta = 1.345 * mad_sigma;

            for (int i = first_pass; i <= last_pass; ++i) {
                const size_t idx = static_cast<size_t>(i);
                if (passband_mask[idx] && !hi_window[idx]) {
                    const double a = std::abs(p_db[idx] - eval_cached(i, out_coeffs));
                    w_full[idx] = (a <= delta) ? 1.0 : (delta / a);
                }
            }
        }
    };

    double final_coeffs[16] = {};
    solve_full_irls(accepted_taus, final_coeffs);

    // Final safety check on amplitudes after full-resolution IRLS
    bool final_ok = true;
    const double max_allowed_amp_final = std::max(1.5, 1.5 * clean_span_db);
    for (size_t k = 0; k < accepted_taus.size(); ++k) {
        const int base = p_poly + 2 * static_cast<int>(k);
        const double amp = std::hypot(final_coeffs[base], final_coeffs[base + 1]);
        if (!std::isfinite(amp) || amp > max_allowed_amp_final) {
            final_ok = false;
            break;
        }
    }
    if (!final_ok) {
        accepted_taus.clear();
        solve_full_irls(accepted_taus, final_coeffs);
    }

    // Populate telemetry
    if (out_components_used) *out_components_used = static_cast<int>(accepted_taus.size());
    if (out_period1_mhz && accepted_taus.size() >= 1) *out_period1_mhz = 1.0 / accepted_taus[0];
    if (out_period2_mhz && accepted_taus.size() >= 2) *out_period2_mhz = 1.0 / accepted_taus[1];

    // Evaluate smoothly with exact C1 bounded tangent continuation on outer skirts
    auto eval_endpoint_deriv = [&](double u_edge) -> double {
        double d = eval_chebyshev_endpoint_deriv(final_coeffs, d_c, u_edge);
        for (size_t k = 0; k < accepted_taus.size(); ++k) {
            const double om = tau_to_omega_u(accepted_taus[k]);
            const double ang = om * u_edge;
            const int base = p_poly + 2 * static_cast<int>(k);
            d += om * (-final_coeffs[base] * std::sin(ang) + final_coeffs[base + 1] * std::cos(ang));
        }
        return d;
    };

    const double y_left = eval_model(-1.0, final_coeffs, accepted_taus);
    const double y_right = eval_model(1.0, final_coeffs, accepted_taus);
    const double s_left = eval_endpoint_deriv(-1.0);
    const double s_right = eval_endpoint_deriv(1.0);

    const int n_modes_final = std::min(2, static_cast<int>(accepted_taus.size()));
    std::vector<double> baseline_db(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        const size_t idx = static_cast<size_t>(i);
        const double u = u_vec[idx];
        if (u < -1.0) {
            baseline_db[idx] = smooth_tangent_extrap(y_left, s_left, -1.0 - u, -1.0, 0.15, 6.0);
        } else if (u > 1.0) {
            baseline_db[idx] = smooth_tangent_extrap(y_right, s_right, u - 1.0, +1.0, 0.15, 6.0);
        } else if (i >= first_pass && i <= last_pass) {
            const size_t j = static_cast<size_t>(i - first_pass);
            double val = eval_chebyshev_clenshaw(u, final_coeffs, d_c);
            for (int k = 0; k < n_modes_final; ++k) {
                const int base = p_poly + 2 * k;
                val += final_coeffs[base] * tl_cos[k][j] + final_coeffs[base + 1] * tl_sin[k][j];
            }
            baseline_db[idx] = val;
        } else {
            baseline_db[idx] = eval_model(u, final_coeffs, accepted_taus);
        }
    }

    return baseline_db;
}

// =========================================================================
// Automatic Background Capture Engine (BaselineMethod::Auto)
// Pass 0/1 H I Support -> Adaptive Candidate Pool + 4-Fold Blocked Gap-Holdout CV
// -> 1-SE Parsimony Selection -> Full-Res Fit -> Pass-2 Re-Check
// =========================================================================
struct AutoFitOutput {
    std::vector<double> baseline_db;
    std::vector<uint8_t> effective_hi_mask;
    bool auto_hi_detected = false;
    double detected_hi_vel_min_kms = 0.0;
    double detected_hi_vel_max_kms = 0.0;
    BaselineMethod resolved_method = BaselineMethod::Poly;
    double cv_gap_rmse_db = 0.0;
    double macro_lag1_autocorr = 0.0;
    int sw_components_used = 0;
    double sw_period1_mhz = 0.0;
    double sw_period2_mhz = 0.0;
    int poly_deg_used = 5;
    double cutoff_khz_used = 250.0;
    double sigma_khz_used = 35.0;
};

AutoFitOutput run_fit_auto(
    const std::vector<double>& p_db,
    const std::vector<double>& freqs_mhz,
    const std::vector<uint8_t>& passband_mask,
    const std::vector<uint8_t>* excluded_mask,
    int first_pass,
    int last_pass,
    const AstroConfig& config
) {
    AutoFitOutput out;
    const int n = static_cast<int>(p_db.size());
    out.effective_hi_mask.assign(static_cast<size_t>(n), 0);
    if (n < 16 || first_pass < 0 || last_pass - first_pass < 12) {
        out.resolved_method = BaselineMethod::Poly;
        out.baseline_db = p_db;
        return out;
    }

    const bool has_freqs = (static_cast<int>(freqs_mhz.size()) == n) &&
                           (std::abs(freqs_mhz[static_cast<size_t>(last_pass)] -
                                     freqs_mhz[static_cast<size_t>(first_pass)]) > 1e-9);
    const bool has_excl = (excluded_mask != nullptr && static_cast<int>(excluded_mask->size()) == n);

    const double passband_span_khz = compute_passband_span_khz(freqs_mhz, first_pass, last_pass, n, config.sample_rate_hz);
    const double passband_span_mhz = passband_span_khz * 1e-3;
    const int valid_span = last_pass - first_pass + 1;

    // Velocity axis & check whether H I 21-cm rest frequency lies in band
    std::vector<double> vel_kms(static_cast<size_t>(n), 0.0);
    bool hi_in_band = false;
    if (has_freqs) {
        const double f_lo = std::min(freqs_mhz[static_cast<size_t>(first_pass)], freqs_mhz[static_cast<size_t>(last_pass)]);
        const double f_hi = std::max(freqs_mhz[static_cast<size_t>(first_pass)], freqs_mhz[static_cast<size_t>(last_pass)]);
        hi_in_band = (HYDROGEN_REST_FREQ_MHZ >= f_lo && HYDROGEN_REST_FREQ_MHZ <= f_hi);
        for (int i = 0; i < n; ++i) {
            vel_kms[static_cast<size_t>(i)] =
                SPEED_OF_LIGHT_KMS * (HYDROGEN_REST_FREQ_MHZ - freqs_mhz[static_cast<size_t>(i)]) / HYDROGEN_REST_FREQ_MHZ;
        }
    }

    // Estimate unbiased single-bin thermal noise sigma_th_db on passband (excluding excluded_mask)
    std::vector<uint8_t> thermal_ok(static_cast<size_t>(n), 0);
    for (int i = first_pass; i <= last_pass; ++i) {
        const size_t idx = static_cast<size_t>(i);
        if (passband_mask[idx] && !(has_excl && (*excluded_mask)[idx])) {
            thermal_ok[idx] = 1;
        }
    }
    const double sigma_th_db = std::max(1e-4, estimate_lag_thermal_rms_db(p_db.data(), thermal_ok.data(), n, config, true));

    // -------------------------------------------------------------------------
    // Pass 0 + Pass 1: Data-Driven H I Support Detection
    // -------------------------------------------------------------------------
    if (hi_in_band && config.auto_hi_support) {
        const double usable_vel_span = std::abs(vel_kms[static_cast<size_t>(last_pass)] - vel_kms[static_cast<size_t>(first_pass)]);
        const double seed_half_v = std::min(25.0, 0.08 * usable_vel_span);
        std::vector<uint8_t> seed_mask(static_cast<size_t>(n), 0);
        for (int i = 0; i < n; ++i) {
            const size_t idx = static_cast<size_t>(i);
            if ((has_excl && (*excluded_mask)[idx]) ||
                (passband_mask[idx] && std::abs(vel_kms[idx]) <= seed_half_v)) {
                seed_mask[idx] = 1;
            }
        }

        // Asymmetric lower-envelope D3 Whittaker pilot (asym_p = 0.14)
        const int m_pilot = compute_macro_bin_count(valid_span);
        const double pilot_cutoff_khz = std::clamp(220.0, 110.0, std::max(120.0, 0.45 * passband_span_khz));
        const double p_pilot = 0.14;
        const double tw_pilot = std::clamp(1.0 - std::abs(1.0 - 2.0 * p_pilot), 0.0, 1.0);
        const double lam_pilot = compute_whittaker_lambda(m_pilot, passband_span_khz, pilot_cutoff_khz, 3, 1.0, tw_pilot);
        std::vector<double> b_pilot = solve_whittaker_d3_gap_bridge(
            p_db, passband_mask, seed_mask, lam_pilot, p_pilot, false, 3
        );

        // Re-center pilot residuals on clean continuum (excluding strong upward emission)
        std::vector<double> r_pilot(static_cast<size_t>(n), 0.0);
        std::vector<double> clean_rp;
        clean_rp.reserve(static_cast<size_t>(valid_span));
        for (int i = first_pass; i <= last_pass; ++i) {
            const size_t idx = static_cast<size_t>(i);
            const double r = p_db[idx] - b_pilot[idx];
            r_pilot[idx] = r;
            if (passband_mask[idx] && !seed_mask[idx] && std::isfinite(r)) {
                clean_rp.push_back(r);
            }
        }
        double offset_pilot = 0.0;
        if (!clean_rp.empty()) {
            std::vector<double> tmp = clean_rp;
            const double med0 = median_of_inplace(tmp);
            for (double& v : tmp) v = std::abs(v - med0);
            const double mad0 = std::max(1e-4, 1.4826 * median_of_inplace(tmp));
            std::vector<double> lower_rp;
            lower_rp.reserve(clean_rp.size());
            const double upper_cut = med0 + 2.5 * mad0;
            for (double v : clean_rp) {
                if (v <= upper_cut) lower_rp.push_back(v);
            }
            offset_pilot = lower_rp.empty() ? med0 : median_of_inplace(lower_rp);
        }
        for (int i = first_pass; i <= last_pass; ++i) {
            r_pilot[static_cast<size_t>(i)] -= offset_pilot;
        }

        HiSupportResult hi1 = detect_hi_support_from_residual(
            r_pilot, vel_kms, passband_mask, excluded_mask, first_pass, last_pass, sigma_th_db, config
        );
        out.effective_hi_mask = std::move(hi1.mask);
        out.auto_hi_detected = hi1.detected;
        out.detected_hi_vel_min_kms = hi1.vel_min_kms;
        out.detected_hi_vel_max_kms = hi1.vel_max_kms;
    } else if (hi_in_band) {
        // Static H I protection window when auto_hi_support == false
        const double hi_half_mhz = std::max(0.0, config.hi_protection_half_width_khz) / 1e3;
        const double hi_lo = HYDROGEN_REST_FREQ_MHZ - hi_half_mhz;
        const double hi_hi = HYDROGEN_REST_FREQ_MHZ + hi_half_mhz;
        for (int i = first_pass; i <= last_pass; ++i) {
            const size_t idx = static_cast<size_t>(i);
            if (passband_mask[idx] && freqs_mhz[idx] >= hi_lo && freqs_mhz[idx] <= hi_hi) {
                out.effective_hi_mask[idx] = 1;
            }
        }
    }
    // If !hi_in_band (FM/Airband/ADS-B/off-band), effective_hi_mask remains all-zero.

    // Build combined solver mask (H I mask | excluded_mask)
    auto build_solver_mask = [&](const std::vector<uint8_t>& hi_m) {
        std::vector<uint8_t> sm(static_cast<size_t>(n), 0);
        for (int i = 0; i < n; ++i) {
            const size_t idx = static_cast<size_t>(i);
            if (hi_m[idx] || (has_excl && (*excluded_mask)[idx])) sm[idx] = 1;
        }
        return sm;
    };

    std::vector<uint8_t> solver_mask = build_solver_mask(out.effective_hi_mask);

    // -------------------------------------------------------------------------
    // Shared Linear-Averaged Clean Macro-Bins (m ~ 128..160) for CV & Selection
    // -------------------------------------------------------------------------
    const double x_lo = has_freqs ? freqs_mhz[static_cast<size_t>(first_pass)] : static_cast<double>(first_pass);
    const double x_hi = has_freqs ? freqs_mhz[static_cast<size_t>(last_pass)] : static_cast<double>(last_pass);
    const double x_mid = 0.5 * (x_lo + x_hi);
    const double inv_half = 1.0 / std::max(1e-12, 0.5 * (x_hi - x_lo));

    std::vector<double> u_vec(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        const double xv = has_freqs ? freqs_mhz[static_cast<size_t>(i)] : static_cast<double>(i);
        u_vec[static_cast<size_t>(i)] = (xv - x_mid) * inv_half;
    }

    int clean_count = 0;
    int hi_first = -1, hi_last = -1;
    std::vector<double> clean_vals;
    clean_vals.reserve(static_cast<size_t>(valid_span));
    for (int i = first_pass; i <= last_pass; ++i) {
        const size_t idx = static_cast<size_t>(i);
        if (!passband_mask[idx]) continue;
        if (solver_mask[idx]) {
            if (out.effective_hi_mask[idx]) {
                if (hi_first < 0) hi_first = i;
                hi_last = i;
            }
        } else {
            ++clean_count;
            clean_vals.push_back(p_db[idx]);
        }
    }
    if (clean_count < 16) {
        out.resolved_method = BaselineMethod::Poly;
        AstroConfig fb = config;
        fb.poly_degree = 5;
        out.baseline_db = fit_poly_impl(p_db, freqs_mhz, passband_mask, solver_mask, fb);
        return out;
    }

    std::sort(clean_vals.begin(), clean_vals.end());
    const double clean_span_db = std::max(0.5, quantile_sorted(clean_vals, 0.95) - quantile_sorted(clean_vals, 0.05));
    const double bin_width_mhz = passband_span_mhz / static_cast<double>(std::max(1, last_pass - first_pass));
    const double gap_mhz = (hi_first >= 0)
        ? (has_freqs
               ? (std::abs(freqs_mhz[static_cast<size_t>(hi_last)] - freqs_mhz[static_cast<size_t>(hi_first)]) + bin_width_mhz)
               : (static_cast<double>(hi_last - hi_first + 1) * bin_width_mhz))
        : 0.0;

    double ref_db = 0.0;
    thread_local std::vector<double> p_lin_slice;
    build_shifted_linear_slice(p_db, first_pass, last_pass, passband_mask, solver_mask, ref_db, p_lin_slice);

    const int m = (valid_span <= 128) ? std::max(16, valid_span) : std::clamp(valid_span / 24, 128, 160);
    std::vector<double> m_u(static_cast<size_t>(m), 0.0);
    std::vector<double> m_y(static_cast<size_t>(m), 0.0);
    std::vector<double> m_w(static_cast<size_t>(m), 0.0);
    std::vector<uint8_t> m_clean_flag(static_cast<size_t>(m), 0);
    std::vector<uint8_t> m_gap_flag(static_cast<size_t>(m), 0);

    std::vector<double> clean_mu, clean_my, clean_mw;
    clean_mu.reserve(static_cast<size_t>(m));
    clean_my.reserve(static_cast<size_t>(m));
    clean_mw.reserve(static_cast<size_t>(m));
    double total_macro_w = 0.0;
    int m_clean_cnt = 0;

    for (int b = 0; b < m; ++b) {
        const int i0 = first_pass + static_cast<int>((static_cast<int64_t>(b) * valid_span) / m);
        int i1 = first_pass + static_cast<int>((static_cast<int64_t>(b + 1) * valid_span) / m);
        if (i1 <= i0) i1 = std::min(last_pass + 1, i0 + 1);
        const int b_cnt = std::max(1, i1 - i0);

        double sum_u = 0.0, sum_lin = 0.0;
        int cnt = 0;
        int hi_cnt = 0;
        for (int i = i0; i < i1; ++i) {
            const size_t idx = static_cast<size_t>(i);
            if (passband_mask[idx]) {
                if (out.effective_hi_mask[idx]) ++hi_cnt;
                if (!solver_mask[idx]) {
                    sum_u += u_vec[idx];
                    sum_lin += p_lin_slice[static_cast<size_t>(i - first_pass)];
                    ++cnt;
                }
            }
        }
        const double grid_u = 0.5 * (u_vec[static_cast<size_t>(i0)] + u_vec[static_cast<size_t>(i1 - 1)]);
        m_u[static_cast<size_t>(b)] = (cnt > 0) ? (sum_u / static_cast<double>(cnt)) : grid_u;
        if (hi_cnt > 0) m_gap_flag[static_cast<size_t>(b)] = 1;
        if (cnt == b_cnt || (cnt > 0 && hi_cnt == 0 && cnt * 2 >= b_cnt)) {
            m_y[static_cast<size_t>(b)] = ref_db + 10.0 * std::log10(std::max(1e-30, sum_lin / static_cast<double>(cnt)));
            m_w[static_cast<size_t>(b)] = 1.0;
            m_clean_flag[static_cast<size_t>(b)] = 1;
            clean_mu.push_back(m_u[static_cast<size_t>(b)]);
            clean_my.push_back(m_y[static_cast<size_t>(b)]);
            clean_mw.push_back(static_cast<double>(cnt));
            total_macro_w += static_cast<double>(cnt);
            ++m_clean_cnt;
        }
    }

    const double f_corr = std::max(1.0, window_corr_factor(config.window, config.enable_welch_overlap));
    const double bins_per_macro = static_cast<double>(valid_span) / static_cast<double>(std::max(1, m));
    const double sigma_macro_th = sigma_th_db * std::sqrt(std::min(1.0, f_corr / std::max(1.0, bins_per_macro)));

    // -------------------------------------------------------------------------
    // Place K = 2..4 Interior Contiguous Holdout Blocks of Width L_cv ~ gap_macro_bins
    // -------------------------------------------------------------------------
    int gap_macro_bins = 0;
    {
        int cur = 0;
        for (int b = 0; b < m; ++b) {
            if (m_gap_flag[static_cast<size_t>(b)]) {
                ++cur;
                if (cur > gap_macro_bins) gap_macro_bins = cur;
            } else {
                cur = 0;
            }
        }
    }

    int L_cv = (gap_macro_bins > 0)
        ? std::clamp(gap_macro_bins, 4, std::max(4, m / 5))
        : std::clamp(m / 12, 4, 16);

    const int margin = std::clamp(m / 20, 3, 8);
    struct HoldoutBlock {
        int lo = 0;
        int hi = 0; // inclusive
    };
    std::vector<HoldoutBlock> folds;

    // Find eligible clean interior start positions where [s, s + L_cv - 1] is clean
    // with >= 2 clean macro-bins buffering both sides.
    auto build_folds = [&](int block_len) -> std::vector<HoldoutBlock> {
        std::vector<int> valid_starts;
        for (int s = margin; s + block_len <= m - margin; ++s) {
            bool ok = true;
            for (int k = s - 2; k < s + block_len + 2; ++k) {
                if (k < 0 || k >= m || !m_clean_flag[static_cast<size_t>(k)]) {
                    ok = false;
                    break;
                }
            }
            if (ok) valid_starts.push_back(s);
        }
        std::vector<HoldoutBlock> res_folds;
        if (valid_starts.empty()) return res_folds;
        const int target_k = (valid_starts.size() >= 4) ? 4 : static_cast<int>(valid_starts.size());
        for (int f = 0; f < target_k; ++f) {
            const double frac = (target_k == 1) ? 0.5 : (static_cast<double>(f) / static_cast<double>(target_k - 1));
            const size_t pick = static_cast<size_t>(std::lround(frac * static_cast<double>(valid_starts.size() - 1)));
            const int s = valid_starts[pick];
            if (res_folds.empty() || s != res_folds.back().lo) {
                res_folds.push_back({s, s + block_len - 1});
            }
        }
        return res_folds;
    };

    for (int len = L_cv; len >= 3; len = std::max(3, (len * 3) / 4)) {
        folds = build_folds(len);
        if (folds.size() >= 2 || len == 3) break;
    }

    // -------------------------------------------------------------------------
    // Adaptive Candidate Pool
    // -------------------------------------------------------------------------
    enum class CandKind { SW, Poly, Whit, Ripple };
    struct Candidate {
        CandKind kind = CandKind::Poly;
        BaselineMethod method = BaselineMethod::Poly;
        int poly_deg = 5;
        double cutoff_khz = 250.0;
        double sigma_khz = 35.0;
        double lam = 100.0;
        std::vector<double> sw_taus;
        double df_eff = 6.0;
        double rmse_cv = 1e30;
        double bias_cv = 1e30;
        double q_fine = 1e30;
        double rho1_macro = 0.0;
        double score_j = 1e30;
        bool gate_passed = true;
    };

    std::vector<Candidate> cands;
    cands.reserve(8);

    const double gap_frac = compute_gap_fraction(passband_mask, solver_mask, first_pass, last_pass);
    const int d_gap_cap = std::max(3, static_cast<int>(std::floor(2.35 / std::max(gap_frac, 0.05))));

    // Conditional SW_4 & SW_6 (added only if periodogram finds >= 1 mode with delta-BIC > 12)
    for (int sw_deg : {4, 6}) {
        if (sw_deg > d_gap_cap) continue;
        StandingWaveDiscoveryResult swd = discover_standing_wave_modes(
            p_db, u_vec, passband_mask, solver_mask, first_pass, last_pass, hi_first,
            clean_count, passband_span_mhz, gap_mhz, clean_span_db, sw_deg,
            clean_mu, clean_my, clean_mw, total_macro_w, config
        );
        if (!swd.accepted_taus.empty()) {
            Candidate c;
            c.kind = CandKind::SW;
            c.method = BaselineMethod::StandingWave;
            c.poly_deg = sw_deg;
            c.sw_taus = std::move(swd.accepted_taus);
            c.df_eff = static_cast<double>(sw_deg + 1 + 3 * static_cast<int>(c.sw_taus.size()));
            cands.push_back(std::move(c));
        }
    }

    // Poly_5 and Poly_9 (respecting dynamic gap degree cap)
    {
        const int d5 = std::min(5, d_gap_cap);
        Candidate c5;
        c5.kind = CandKind::Poly;
        c5.method = BaselineMethod::Poly;
        c5.poly_deg = d5;
        c5.df_eff = static_cast<double>(d5 + 1);
        cands.push_back(c5);

        const int d9 = std::min(9, d_gap_cap);
        if (d9 > d5) {
            Candidate c9;
            c9.kind = CandKind::Poly;
            c9.method = BaselineMethod::Poly;
            c9.poly_deg = d9;
            c9.df_eff = static_cast<double>(d9 + 1);
            cands.push_back(c9);
        }
    }

    // Whit_Stiff, Whit_Med, Whit_Flex (D3 Whittaker with twicing)
    const double dm_khz = passband_span_khz / static_cast<double>(std::max(1, m - 1));
    const double gap_khz = gap_mhz * 1e3;
    const double whit_cutoffs[3] = {
        std::clamp(0.45 * passband_span_khz, 350.0, std::max(360.0, 0.90 * passband_span_khz)),
        std::clamp(0.20 * passband_span_khz, 200.0, std::max(210.0, 0.65 * passband_span_khz)),
        std::clamp(std::max(0.11 * passband_span_khz, 0.35 * gap_khz), 120.0, std::max(130.0, 0.45 * passband_span_khz))
    };

    const double clean_frac_m = static_cast<double>(m_clean_cnt) / static_cast<double>(std::max(1, m));
    for (double cut_khz : whit_cutoffs) {
        Candidate cw;
        cw.kind = CandKind::Whit;
        cw.method = BaselineMethod::ALS;
        cw.cutoff_khz = cut_khz;
        cw.lam = compute_whittaker_lambda(m, passband_span_khz, cut_khz, 3, 1.0, 1.0);
        // Analytical trace df_eff of twiced D3 Whittaker smoother on DCT modes
        double tr = 0.0;
        for (int k = 0; k < m; ++k) {
            const double s = 2.0 * std::sin(kPi * static_cast<double>(k) / (2.0 * static_cast<double>(m)));
            const double s2 = s * s;
            const double hk = 1.0 / (1.0 + cw.lam * s2 * s2 * s2);
            tr += (2.0 * hk - hk * hk);
        }
        cw.df_eff = std::max(3.0, tr * clean_frac_m);
        cands.push_back(cw);
    }

    // Ripple_Auto (D3 gap-bridge + twiced Gaussian smoothing)
    {
        Candidate cr;
        cr.kind = CandKind::Ripple;
        cr.method = BaselineMethod::RippleFilter;
        cr.sigma_khz = std::clamp(0.020 * passband_span_khz, 25.0, 55.0);
        const double bridge_cut = std::clamp(std::max(3.0 * cr.sigma_khz, 250.0), 100.0, std::max(120.0, 0.85 * passband_span_khz));
        cr.cutoff_khz = bridge_cut;
        cr.lam = compute_whittaker_lambda(m, passband_span_khz, bridge_cut, 3, 1.0, 1.0);
        const double sig_macro = std::max(1.0, cr.sigma_khz / std::max(1e-6, dm_khz));
        double tr = 0.0;
        for (int k = 0; k < m; ++k) {
            const double wk = kPi * static_cast<double>(k) * sig_macro / static_cast<double>(m);
            const double gk = std::exp(-0.5 * wk * wk);
            tr += (2.0 * gk - gk * gk);
        }
        cr.df_eff = std::max(4.0, tr * clean_frac_m);
        cands.push_back(cr);
    }

    // Pre-assemble D3 Whittaker stencil on grid size m once for all Whittaker/Ripple CV solves
    std::vector<double> s_d, s_e1, s_e2, s_e3;
    const bool use_d2_m = (m < 5);
    assemble_whittaker_stencil(m, use_d2_m, s_d, s_e1, s_e2, s_e3);

    // Helper: fit any candidate on macro-bins with given binary train mask train_w[0..m-1]
    thread_local ChunkedHouseholderQR qr;
    auto fit_cand_macro = [&](const Candidate& cand, const std::vector<double>& train_w, std::vector<double>& z_pred) {
        z_pred.assign(static_cast<size_t>(m), 0.0);
        if (cand.kind == CandKind::Poly || cand.kind == CandKind::SW) {
            const int deg = cand.poly_deg;
            const int p_poly = deg + 1;
            const int n_modes = (cand.kind == CandKind::SW) ? static_cast<int>(cand.sw_taus.size()) : 0;
            const int p_tot = p_poly + 2 * n_modes;
            double omegas[4] = {};
            for (int k = 0; k < n_modes; ++k) {
                omegas[k] = kPi * passband_span_mhz * cand.sw_taus[static_cast<size_t>(k)];
            }

            std::vector<double> w_irls = train_w;
            std::vector<double> r_scr;
            r_scr.reserve(static_cast<size_t>(m));
            double coeffs[21] = {};
            double phi[21] = {};

            const double g_c = std::clamp(gap_frac, 0.0, 0.85);
            const double g4 = g_c * g_c * g_c * g_c;
            const double reg_base = (cand.kind == CandKind::SW) ? 1e-8 : (2e-9 + 5e-6 * g4);

            for (int iter = 0; iter < 3; ++iter) {
                qr.reset(p_tot);
                double sum_w = 0.0;
                for (int b = 0; b < m; ++b) {
                    const double wb = w_irls[static_cast<size_t>(b)];
                    if (wb <= 0.0) continue;
                    const double ub = m_u[static_cast<size_t>(b)];
                    eval_chebyshev_basis(ub, deg, phi);
                    for (int k = 0; k < n_modes; ++k) {
                        const double ang = omegas[k] * ub;
                        phi[p_poly + 2 * k] = std::cos(ang);
                        phi[p_poly + 2 * k + 1] = std::sin(ang);
                    }
                    qr.add_row(phi, m_y[static_cast<size_t>(b)], std::sqrt(wb));
                    sum_w += wb;
                }
                const double sqrt_gamma = std::sqrt(reg_base * std::max(1.0, sum_w));
                for (int k = 2; k <= deg; ++k) {
                    qr.add_reg_diag(k, sqrt_gamma * static_cast<double>(k * k));
                }
                if (n_modes > 0) {
                    const double sin_reg = std::sqrt(1e-10 * std::max(1.0, sum_w));
                    for (int k = 0; k < 2 * n_modes; ++k) {
                        qr.add_reg_diag(p_poly + k, sin_reg);
                    }
                }
                qr.solve(coeffs);

                if (iter + 1 >= 3) break;
                r_scr.clear();
                for (int b = 0; b < m; ++b) {
                    if (train_w[static_cast<size_t>(b)] <= 0.0) continue;
                    const double ub = m_u[static_cast<size_t>(b)];
                    double pred = eval_chebyshev_clenshaw(ub, coeffs, deg);
                    for (int k = 0; k < n_modes; ++k) {
                        const double ang = omegas[k] * ub;
                        pred += coeffs[p_poly + 2 * k] * std::cos(ang) + coeffs[p_poly + 2 * k + 1] * std::sin(ang);
                    }
                    r_scr.push_back(m_y[static_cast<size_t>(b)] - pred);
                }
                const double med_r = median_of_inplace(r_scr);
                for (double& rv : r_scr) rv = std::abs(rv - med_r);
                const double mad_s = std::max(1e-4, 1.4826 * median_of_inplace(r_scr));
                const double delta = 1.345 * mad_s;
                for (int b = 0; b < m; ++b) {
                    if (train_w[static_cast<size_t>(b)] <= 0.0) continue;
                    const double ub = m_u[static_cast<size_t>(b)];
                    double pred = eval_chebyshev_clenshaw(ub, coeffs, deg);
                    for (int k = 0; k < n_modes; ++k) {
                        const double ang = omegas[k] * ub;
                        pred += coeffs[p_poly + 2 * k] * std::cos(ang) + coeffs[p_poly + 2 * k + 1] * std::sin(ang);
                    }
                    const double a = std::abs(m_y[static_cast<size_t>(b)] - pred);
                    w_irls[static_cast<size_t>(b)] = train_w[static_cast<size_t>(b)] * ((a <= delta) ? 1.0 : (delta / a));
                }
            }

            for (int b = 0; b < m; ++b) {
                const double ub = m_u[static_cast<size_t>(b)];
                double pred = eval_chebyshev_clenshaw(ub, coeffs, deg);
                for (int k = 0; k < n_modes; ++k) {
                    const double ang = omegas[k] * ub;
                    pred += coeffs[p_poly + 2 * k] * std::cos(ang) + coeffs[p_poly + 2 * k + 1] * std::sin(ang);
                }
                z_pred[static_cast<size_t>(b)] = pred;
            }
        } else if (cand.kind == CandKind::Whit) {
            solve_whittaker_on_macro(m, m_y.data(), train_w.data(), s_d, s_e1, s_e2, s_e3, cand.lam, 0.5, true, use_d2_m, 3, z_pred);
        } else {
            // Ripple_Auto on macro-bins: D3 gap-bridge inpainting + twiced Gaussian smoothing
            std::vector<double> br;
            solve_whittaker_on_macro(m, m_y.data(), train_w.data(), s_d, s_e1, s_e2, s_e3, cand.lam, 0.5, true, use_d2_m, 3, br);
            std::vector<double> work_m(static_cast<size_t>(m));
            std::vector<double> r_scr;
            r_scr.reserve(static_cast<size_t>(m));
            for (int b = 0; b < m; ++b) {
                if (train_w[static_cast<size_t>(b)] > 0.0) {
                    r_scr.push_back(m_y[static_cast<size_t>(b)] - br[static_cast<size_t>(b)]);
                }
            }
            const double med_r = median_of_inplace(r_scr);
            for (double& rv : r_scr) rv = std::abs(rv - med_r);
            const double clip_t = 3.5 * std::max(1e-4, 1.4826 * median_of_inplace(r_scr));
            for (int b = 0; b < m; ++b) {
                const size_t bu = static_cast<size_t>(b);
                if (train_w[bu] > 0.0 && std::abs((m_y[bu] - br[bu]) - med_r) <= clip_t) {
                    work_m[bu] = m_y[bu];
                } else {
                    work_m[bu] = br[bu];
                }
            }
            const double sig_macro = std::max(1.0, cand.sigma_khz / std::max(1e-6, dm_khz));
            std::vector<double> b1 = gaussian_smooth_1d(work_m, sig_macro, true);
            std::vector<double> res_m(static_cast<size_t>(m));
            for (int b = 0; b < m; ++b) res_m[static_cast<size_t>(b)] = work_m[static_cast<size_t>(b)] - b1[static_cast<size_t>(b)];
            std::vector<double> g_res = gaussian_smooth_1d(res_m, sig_macro, true);
            for (int b = 0; b < m; ++b) z_pred[static_cast<size_t>(b)] = b1[static_cast<size_t>(b)] + g_res[static_cast<size_t>(b)];
        }
    };

    // -------------------------------------------------------------------------
    // Evaluate All Candidates: Full Macro Fit + Gap-Stability Gate + K-Fold CV
    // -------------------------------------------------------------------------
    std::vector<double> z_full(static_cast<size_t>(m));
    std::vector<double> z_fold(static_cast<size_t>(m));
    std::vector<double> res_m(static_cast<size_t>(m));
    std::vector<double> fold_w(static_cast<size_t>(m));

    const double sigma_for_q = std::max(sigma_th_db, 1e-3);
    const double floor_s = std::max(1e-4, sigma_macro_th);

    for (auto& cand : cands) {
        fit_cand_macro(cand, m_w, z_full);

        // Hard gap-stability gate (value bounds + 2nd-difference curvature bounds)
        bool finite_ok = true;
        double min_clean_z = 1e300, max_clean_z = -1e300;
        double min_gap_z = 1e300, max_gap_z = -1e300;
        bool has_gap_m = false;
        double sum_r = 0.0;
        int cnt_c = 0;

        for (int b = 0; b < m; ++b) {
            const size_t bu = static_cast<size_t>(b);
            if (!std::isfinite(z_full[bu])) {
                finite_ok = false;
                break;
            }
            if (m_clean_flag[bu]) {
                min_clean_z = std::min(min_clean_z, z_full[bu]);
                max_clean_z = std::max(max_clean_z, z_full[bu]);
                res_m[bu] = m_y[bu] - z_full[bu];
                sum_r += res_m[bu];
                ++cnt_c;
            } else {
                res_m[bu] = 0.0;
                if (m_gap_flag[bu]) {
                    has_gap_m = true;
                    min_gap_z = std::min(min_gap_z, z_full[bu]);
                    max_gap_z = std::max(max_gap_z, z_full[bu]);
                }
            }
        }

        if (!finite_ok || cnt_c < 4) {
            cand.gate_passed = false;
            cand.score_j = 1e30;
            continue;
        }

        if (has_gap_m) {
            double max_d2_clean = 0.0;
            double max_d2_gap = 0.0;
            for (int b = 1; b < m - 1; ++b) {
                const double d2 = std::abs(z_full[static_cast<size_t>(b - 1)] - 2.0 * z_full[static_cast<size_t>(b)] + z_full[static_cast<size_t>(b + 1)]);
                if (m_clean_flag[static_cast<size_t>(b - 1)] && m_clean_flag[static_cast<size_t>(b)] && m_clean_flag[static_cast<size_t>(b + 1)]) {
                    max_d2_clean = std::max(max_d2_clean, d2);
                } else if (m_gap_flag[static_cast<size_t>(b - 1)] || m_gap_flag[static_cast<size_t>(b)] || m_gap_flag[static_cast<size_t>(b + 1)]) {
                    max_d2_gap = std::max(max_d2_gap, d2);
                }
            }
            const double span_z = std::max(0.3, max_clean_z - min_clean_z);
            const double val_pad = std::max(1.0, 0.75 * span_z);
            const double curv_cap = std::max({0.05, 4.0 * max_d2_clean, 4.0 * sigma_macro_th});
            if (min_gap_z < min_clean_z - val_pad || max_gap_z > max_clean_z + val_pad || max_d2_gap > curv_cap) {
                cand.gate_passed = false;
            }
        }

        // Mean-centered macro RMS, implied fine-scale Q, and window-independent macro lag-1 autocorr
        const double mean_r = sum_r / static_cast<double>(cnt_c);
        double sum_r2 = 0.0;
        for (int b = 0; b < m; ++b) {
            if (m_clean_flag[static_cast<size_t>(b)]) {
                const double d = res_m[static_cast<size_t>(b)] - mean_r;
                sum_r2 += d * d;
            }
        }
        const double rms_macro = std::sqrt(sum_r2 / static_cast<double>(cnt_c));
        const double var_excess = std::max(0.0, rms_macro * rms_macro - sigma_macro_th * sigma_macro_th);
        cand.q_fine = (sigma_th_db < 1e-4 && rms_macro < 1e-4)
            ? 1.0
            : std::sqrt(1.0 + var_excess / (sigma_for_q * sigma_for_q));
        cand.rho1_macro = compute_masked_lag1_autocorr(res_m.data(), m_clean_flag.data(), m);

        // K-Fold Blocked Gap-Holdout Cross-Validation
        if (!folds.empty()) {
            double sum_sq_cv = 0.0;
            int tot_cv = 0;
            double sum_bias_sq = 0.0;
            int valid_folds = 0;

            for (const auto& fd : folds) {
                fold_w = m_w;
                for (int b = fd.lo; b <= fd.hi; ++b) fold_w[static_cast<size_t>(b)] = 0.0;
                fit_cand_macro(cand, fold_w, z_fold);

                double fold_sum_e = 0.0;
                int fold_cnt = 0;
                for (int b = fd.lo; b <= fd.hi; ++b) {
                    const size_t bu = static_cast<size_t>(b);
                    if (!m_clean_flag[bu]) continue;
                    const double e = m_y[bu] - z_fold[bu];
                    if (std::isfinite(e)) {
                        sum_sq_cv += e * e;
                        fold_sum_e += e;
                        ++fold_cnt;
                        ++tot_cv;
                    }
                }
                if (fold_cnt > 0) {
                    const double mean_e = fold_sum_e / static_cast<double>(fold_cnt);
                    sum_bias_sq += mean_e * mean_e;
                    ++valid_folds;
                }
            }

            cand.rmse_cv = (tot_cv > 0) ? std::sqrt(sum_sq_cv / static_cast<double>(tot_cv)) : rms_macro;
            cand.bias_cv = (valid_folds > 0) ? std::sqrt(sum_bias_sq / static_cast<double>(valid_folds)) : 0.0;
        } else {
            // Degenerate fallback if passband too fragmented for blocked CV: GCV-style inflation
            const double denom_dof = std::max(0.25, 1.0 - cand.df_eff / static_cast<double>(std::max(1, cnt_c)));
            cand.rmse_cv = rms_macro / denom_dof;
            cand.bias_cv = 0.0;
        }

        const double rho_pos = std::max(0.0, cand.rho1_macro - 0.08);
        const double q_excess = std::max(0.0, cand.q_fine - 1.0);
        const double cv_err = std::hypot(cand.rmse_cv, 0.75 * cand.bias_cv);
        cand.score_j = cv_err * (1.0 + 0.35 * rho_pos + 0.25 * q_excess)
                     + 0.15 * floor_s * (rho_pos + q_excess);
    }

    // -------------------------------------------------------------------------
    // Model Selection with 1-SE Parsimony Tie-Break
    // (<= 1.03 * min_J, Q < 1.15, rho1_macro < 0.15 -> smallest df_eff)
    // -------------------------------------------------------------------------
    bool any_gate_passed = false;
    for (const auto& c : cands) {
        if (c.gate_passed) {
            any_gate_passed = true;
            break;
        }
    }

    double min_j = 1e300;
    size_t best_idx = 0;
    for (size_t idx = 0; idx < cands.size(); ++idx) {
        if (any_gate_passed && !cands[idx].gate_passed) continue;
        if (cands[idx].score_j < min_j) {
            min_j = cands[idx].score_j;
            best_idx = idx;
        }
    }

    size_t parsimony_idx = best_idx;
    bool found_parsimony = false;
    double best_df = 1e300;
    const double j_thresh = 1.03 * min_j;
    for (size_t idx = 0; idx < cands.size(); ++idx) {
        const auto& c = cands[idx];
        if (any_gate_passed && !c.gate_passed) continue;
        if (c.score_j <= j_thresh && c.q_fine < 1.15 && c.rho1_macro < 0.15) {
            if (!found_parsimony || c.df_eff < best_df - 1e-6 ||
                (std::abs(c.df_eff - best_df) <= 1e-6 && c.score_j < cands[parsimony_idx].score_j)) {
                found_parsimony = true;
                best_df = c.df_eff;
                parsimony_idx = idx;
            }
        }
    }
    const Candidate& win = found_parsimony ? cands[parsimony_idx] : cands[best_idx];

    // -------------------------------------------------------------------------
    // Full-Resolution Fit of Winning Model + Pass-2 Emission Re-Check
    // -------------------------------------------------------------------------
    AstroConfig win_cfg = config;
    win_cfg.baseline_method = win.method;
    if (win.kind == CandKind::SW || win.kind == CandKind::Poly) {
        win_cfg.poly_degree = win.poly_deg;
    } else if (win.kind == CandKind::Whit) {
        win_cfg.als_diff_order = 3;
        win_cfg.als_p = 0.50;
        win_cfg.als_lambda = 200.0;
        win_cfg.als_cutoff_khz = win.cutoff_khz;
    } else {
        win_cfg.filter_smoothing_sigma_khz = win.sigma_khz;
    }

    auto run_winner_full = [&](const std::vector<uint8_t>& smask, const std::vector<double>* reused_taus) -> std::vector<double> {
        out.sw_components_used = 0;
        out.sw_period1_mhz = 0.0;
        out.sw_period2_mhz = 0.0;
        if (win_cfg.baseline_method == BaselineMethod::StandingWave) {
            return fit_standing_wave_impl(
                p_db, freqs_mhz, passband_mask, smask, win_cfg,
                &out.sw_components_used, &out.sw_period1_mhz, &out.sw_period2_mhz,
                reused_taus
            );
        }
        if (win_cfg.baseline_method == BaselineMethod::Poly) {
            return fit_poly_impl(p_db, freqs_mhz, passband_mask, smask, win_cfg);
        }
        if (win_cfg.baseline_method == BaselineMethod::ALS) {
            return fit_als_impl(p_db, freqs_mhz, passband_mask, smask, win_cfg);
        }
        return fit_filter_impl(p_db, freqs_mhz, passband_mask, smask, win_cfg);
    };

    const std::vector<double>* pass1_taus = (win.kind == CandKind::SW) ? &win.sw_taus : nullptr;
    std::vector<double> b1_db = run_winner_full(solver_mask, pass1_taus);

    // Pass-2 Emission Re-Check: if a faint H I line hidden under a strong ripple emerges on p_db - B^(1)
    // (or a ripple-induced false positive clears), update effective_hi_mask and perform 1 fast refit.
    if (hi_in_band && config.auto_hi_support) {
        std::vector<double> r1(static_cast<size_t>(n), 0.0);
        std::vector<double> clean_r1;
        clean_r1.reserve(static_cast<size_t>(valid_span));
        for (int i = first_pass; i <= last_pass; ++i) {
            const size_t idx = static_cast<size_t>(i);
            const double r = p_db[idx] - b1_db[idx];
            r1[idx] = r;
            if (passband_mask[idx] && !solver_mask[idx] && std::isfinite(r)) {
                clean_r1.push_back(r);
            }
        }
        const double med_r1 = clean_r1.empty() ? 0.0 : median_of_inplace(clean_r1);
        for (int i = first_pass; i <= last_pass; ++i) {
            r1[static_cast<size_t>(i)] -= med_r1;
        }

        HiSupportResult hi2 = detect_hi_support_from_residual(
            r1, vel_kms, passband_mask, excluded_mask, first_pass, last_pass, sigma_th_db, config
        );

        int diff_bins = 0;
        int usable_bins = 0;
        for (int i = first_pass; i <= last_pass; ++i) {
            const size_t idx = static_cast<size_t>(i);
            if (!passband_mask[idx]) continue;
            ++usable_bins;
            if (hi2.mask[idx] != out.effective_hi_mask[idx]) ++diff_bins;
        }

        const bool state_changed = (hi2.detected != out.auto_hi_detected);
        const bool mask_changed = (diff_bins >= std::max(4, usable_bins / 100));
        if (state_changed || (hi2.detected && mask_changed)) {
            out.effective_hi_mask = std::move(hi2.mask);
            out.auto_hi_detected = hi2.detected;
            out.detected_hi_vel_min_kms = hi2.vel_min_kms;
            out.detected_hi_vel_max_kms = hi2.vel_max_kms;
            solver_mask = build_solver_mask(out.effective_hi_mask);
            const std::vector<double>* pass2_taus =
                (win.kind == CandKind::SW && !state_changed) ? &win.sw_taus : nullptr;
            b1_db = run_winner_full(solver_mask, pass2_taus);
        }
    }

    out.baseline_db = std::move(b1_db);
    out.resolved_method = win_cfg.baseline_method;
    out.cv_gap_rmse_db = win.rmse_cv;
    out.macro_lag1_autocorr = win.rho1_macro;
    out.poly_deg_used = win.poly_deg;
    out.cutoff_khz_used = win.cutoff_khz;
    out.sigma_khz_used = win.sigma_khz;
    return out;
}

// =========================================================================
// Internal Shared Stage-1 Pipeline (used by fit() and fit_with_reference())
// =========================================================================
BaselineResults fit_impl(
    const std::vector<double>& power,
    const std::vector<double>& freqs_mhz,
    const AstroConfig& config,
    const std::vector<uint8_t>* excluded_mask,
    const std::vector<uint8_t>* override_pb_mask,
    int override_edge_left,
    int override_edge_right
) {
    const int nfft = static_cast<int>(power.size());
    BaselineResults res;
    res.baseline_power.resize(static_cast<size_t>(nfft), 1.0);
    res.baseline_db.resize(static_cast<size_t>(nfft), 0.0);
    res.effective_passband_mask.assign(static_cast<size_t>(nfft), 1);
    res.effective_hi_mask.assign(static_cast<size_t>(nfft), 0);

    if (nfft == 0) return res;

    // 1. Static H I protection window (used directly in explicit modes)
    const double hi_half_mhz = std::isfinite(config.hi_protection_half_width_khz)
        ? (std::max(0.0, config.hi_protection_half_width_khz) / 1e3)
        : 0.19;
    const double hi_lo = HYDROGEN_REST_FREQ_MHZ - hi_half_mhz;
    const double hi_hi = HYDROGEN_REST_FREQ_MHZ + hi_half_mhz;
    std::vector<uint8_t> hi_window(static_cast<size_t>(nfft), 0);
    if (static_cast<int>(freqs_mhz.size()) == nfft) {
        for (int i = 0; i < nfft; ++i) {
            const double f = freqs_mhz[static_cast<size_t>(i)];
            if (f >= hi_lo && f <= hi_hi) {
                hi_window[static_cast<size_t>(i)] = 1;
            }
        }
    }

    // 2. Vectorized conversion from raw power to dB
    std::vector<double> p_db(static_cast<size_t>(nfft));
    SimdDsp::power_to_db_f64(power.data(), p_db.data(), static_cast<size_t>(nfft), 1e-30);
    for (int i = 0; i < nfft; ++i) {
        if (!std::isfinite(p_db[static_cast<size_t>(i)])) {
            p_db[static_cast<size_t>(i)] = (p_db[static_cast<size_t>(i)] > 0.0) ? 3000.0 : -300.0;
        }
    }

    // 3. Slope-invariant IF skirt detection (or use caller-supplied mask from fit_with_reference)
    if (override_pb_mask != nullptr && static_cast<int>(override_pb_mask->size()) == nfft) {
        res.effective_passband_mask = *override_pb_mask;
        res.effective_edge_left_bins = override_edge_left;
        res.effective_edge_right_bins = override_edge_right;
    } else {
        BaselineFitter::detect_usable_passband(
            power, freqs_mhz, config,
            res.effective_passband_mask,
            res.effective_edge_left_bins,
            res.effective_edge_right_bins
        );
    }

    const auto& passband_mask = res.effective_passband_mask;
    int first_pass = -1, last_pass = -1;
    for (int i = 0; i < nfft; ++i) {
        if (passband_mask[static_cast<size_t>(i)]) {
            if (first_pass < 0) first_pass = i;
            last_pass = i;
        }
    }

    const bool has_excl = (excluded_mask != nullptr && static_cast<int>(excluded_mask->size()) == nfft);

    // 4. Dispatch baseline solver
    int poly_deg_summary = std::clamp(config.poly_degree, 2, 20);
    double cutoff_summary = config.als_cutoff_khz;
    double sigma_summary = config.filter_smoothing_sigma_khz;
    bool is_auto_mode = (config.baseline_method == BaselineMethod::Auto);

    if (is_auto_mode) {
        AutoFitOutput aout = run_fit_auto(
            p_db, freqs_mhz, passband_mask, excluded_mask, first_pass, last_pass, config
        );
        res.baseline_db = std::move(aout.baseline_db);
        res.effective_hi_mask = std::move(aout.effective_hi_mask);
        res.auto_hi_detected = aout.auto_hi_detected;
        res.detected_hi_vel_min_kms = aout.detected_hi_vel_min_kms;
        res.detected_hi_vel_max_kms = aout.detected_hi_vel_max_kms;
        res.resolved_method = aout.resolved_method;
        res.cv_gap_rmse_db = aout.cv_gap_rmse_db;
        res.macro_lag1_autocorr = aout.macro_lag1_autocorr;
        res.standing_wave_components_used = aout.sw_components_used;
        res.standing_wave_period1_mhz = aout.sw_period1_mhz;
        res.standing_wave_period2_mhz = aout.sw_period2_mhz;
        poly_deg_summary = aout.poly_deg_used;
        cutoff_summary = aout.cutoff_khz_used;
        sigma_summary = aout.sigma_khz_used;
    } else {
        res.resolved_method = config.baseline_method;
        res.effective_hi_mask = hi_window;

        std::vector<uint8_t> solver_mask = hi_window;
        if (has_excl) {
            int rem_clean = 0;
            for (int i = 0; i < nfft; ++i) {
                const size_t idx = static_cast<size_t>(i);
                if (passband_mask[idx] && !hi_window[idx] && !(*excluded_mask)[idx]) ++rem_clean;
            }
            if (rem_clean >= 8) {
                for (int i = 0; i < nfft; ++i) {
                    if ((*excluded_mask)[static_cast<size_t>(i)]) solver_mask[static_cast<size_t>(i)] = 1;
                }
            }
        }

        if (config.baseline_method == BaselineMethod::Poly) {
            res.baseline_db = fit_poly_impl(p_db, freqs_mhz, passband_mask, solver_mask, config);
        } else if (config.baseline_method == BaselineMethod::ALS) {
            res.baseline_db = fit_als_impl(p_db, freqs_mhz, passband_mask, solver_mask, config);
        } else if (config.baseline_method == BaselineMethod::SavitzkyGolay) {
            res.baseline_db = fit_savgol_impl(p_db, freqs_mhz, passband_mask, solver_mask, config);
        } else if (config.baseline_method == BaselineMethod::StandingWave) {
            res.baseline_db = fit_standing_wave_impl(
                p_db, freqs_mhz, passband_mask, solver_mask, config,
                &res.standing_wave_components_used,
                &res.standing_wave_period1_mhz,
                &res.standing_wave_period2_mhz
            );
        } else {
            res.baseline_db = fit_filter_impl(p_db, freqs_mhz, passband_mask, solver_mask, config);
        }
    }

    // Build final clean mask (inside passband, outside effective_hi_mask and excluded_mask)
    std::vector<uint8_t> final_exclude(static_cast<size_t>(nfft), 0);
    int clean_check_cnt = 0;
    for (int i = 0; i < nfft; ++i) {
        const size_t idx = static_cast<size_t>(i);
        if (res.effective_hi_mask[idx] || (has_excl && (*excluded_mask)[idx])) {
            final_exclude[idx] = 1;
        } else if (passband_mask[idx]) {
            ++clean_check_cnt;
        }
    }
    if (clean_check_cnt < 4) {
        // Fallback if excluded_mask was overly aggressive
        final_exclude = res.effective_hi_mask;
    }

    // 5. Convert to linear power and eliminate Jensen bias via unbiased outlier-only clipped linear P/B mean
    for (int i = 0; i < nfft; ++i) {
        if (!std::isfinite(res.baseline_db[static_cast<size_t>(i)])) {
            res.baseline_db[static_cast<size_t>(i)] = p_db[static_cast<size_t>(i)];
        }
    }
    SimdDsp::db_to_power_f64(res.baseline_db.data(), res.baseline_power.data(), static_cast<size_t>(nfft));
    for (int i = 0; i < nfft; ++i) {
        const size_t idx = static_cast<size_t>(i);
        if (!std::isfinite(res.baseline_power[idx]) || res.baseline_power[idx] < 1e-30) {
            res.baseline_power[idx] = 1e-30;
            res.baseline_db[idx] = -300.0;
        }
    }

    std::vector<double> lin_ratios;
    lin_ratios.reserve(static_cast<size_t>(nfft));
    for (int i = 0; i < nfft; ++i) {
        const size_t idx = static_cast<size_t>(i);
        if (passband_mask[idx] && !final_exclude[idx]) {
            const double r = power[idx] / res.baseline_power[idx];
            if (std::isfinite(r) && r > 0.0) {
                lin_ratios.push_back(r);
            }
        }
    }

    if (!lin_ratios.empty()) {
        // Outlier-only clipped linear mean (rejecting only > 5.0 * sigma_mad_r or extreme 0.1% tails)
        // Accounting for right-skewed Gamma(K) upper tail via q90 so E[P/B] = 1.0000 even for K = 1..25.
        std::vector<double> sorted_r = lin_ratios;
        std::sort(sorted_r.begin(), sorted_r.end());
        const size_t m_r = sorted_r.size();
        const double med_r = quantile_sorted(sorted_r, 0.50);
        const double q90_r = quantile_sorted(sorted_r, 0.90);

        std::vector<double> abs_dev(m_r);
        for (size_t k = 0; k < m_r; ++k) abs_dev[k] = std::abs(sorted_r[k] - med_r);
        const double sigma_mad_r = 1.4826 * median_of_inplace(abs_dev);
        const double sigma_hi_r = std::max(sigma_mad_r, (q90_r - med_r) / 1.2815515655);

        const double lo_cut = med_r - 5.0 * std::max(sigma_mad_r, 1e-6);
        const double hi_cut = med_r + 5.0 * std::max(sigma_hi_r, 1e-6);

        // Trim at most extreme 0.1% tails when large sample, plus > 5-sigma outliers
        const size_t tail_trim = (m_r >= 1000) ? std::max<size_t>(1, m_r / 1000) : 0;
        const size_t k_lo = tail_trim;
        const size_t k_hi = m_r - tail_trim;

        double sum_r = 0.0;
        size_t keep_cnt = 0;
        for (size_t k = k_lo; k < k_hi; ++k) {
            const double rv = sorted_r[k];
            if (rv >= lo_cut && rv <= hi_cut) {
                sum_r += rv;
                ++keep_cnt;
            }
        }
        double scale = (keep_cnt > 0) ? (sum_r / static_cast<double>(keep_cnt)) : med_r;
        if (!std::isfinite(scale) || scale <= 0.0) scale = 1.0;
        scale = std::clamp(scale, 0.25, 4.0);
        const double delta_db = 10.0 * std::log10(scale);

        for (int i = 0; i < nfft; ++i) {
            const size_t idx = static_cast<size_t>(i);
            res.baseline_power[idx] *= scale;
            res.baseline_db[idx] += delta_db;
        }
    }

    // 6. Off-line continuum flatness & quality diagnostics (mean-centered RMS + lag-6/lag-1..4 autocorr fallback)
    std::vector<double> resid_db(static_cast<size_t>(nfft), 0.0);
    std::vector<uint8_t> diag_ok(static_cast<size_t>(nfft), 0);
    double sum_r = 0.0;
    int clean_cnt = 0;

    for (int i = 0; i < nfft; ++i) {
        const size_t idx = static_cast<size_t>(i);
        if (passband_mask[idx] && !final_exclude[idx]) {
            const double r = p_db[idx] - res.baseline_db[idx];
            if (std::isfinite(r)) {
                resid_db[idx] = r;
                diag_ok[idx] = 1;
                sum_r += r;
                ++clean_cnt;
            }
        }
    }

    if (clean_cnt > 0) {
        const double mean_r = sum_r / static_cast<double>(clean_cnt);
        double sum_r2 = 0.0;
        for (int i = 0; i < nfft; ++i) {
            const size_t idx = static_cast<size_t>(i);
            if (diag_ok[idx]) {
                const double d = resid_db[idx] - mean_r;
                sum_r2 += d * d;
            }
        }
        res.off_line_rms_db = std::sqrt(sum_r2 / static_cast<double>(clean_cnt));

        // Exact lag-6 MAD with lag-4..1 fallback divided by sqrt(2 * max(0.05, 1 - window_autocorr_lag))
        const double th_rms = estimate_lag_thermal_rms_db(resid_db.data(), diag_ok.data(), nfft, config, false);
        res.thermal_rms_db = (th_rms > 0.0) ? th_rms : res.off_line_rms_db;

        if (res.thermal_rms_db < 1e-9 && res.off_line_rms_db < 1e-9) {
            res.baseline_quality_ratio = 1.0;
        } else {
            res.baseline_quality_ratio = res.off_line_rms_db / std::max(1e-6, res.thermal_rms_db);
        }

        res.residual_lag1_autocorr = compute_masked_lag1_autocorr(resid_db.data(), diag_ok.data(), nfft);
        res.macro_lag1_autocorr = compute_macro_residual_lag1(
            p_db, res.baseline_db, passband_mask, final_exclude, first_pass, last_pass
        );
    }

    if (is_auto_mode) {
        res.auto_summary = format_auto_summary(
            res.resolved_method,
            poly_deg_summary,
            cutoff_summary,
            sigma_summary,
            res.standing_wave_components_used,
            res.standing_wave_period1_mhz,
            res.standing_wave_period2_mhz,
            res.baseline_quality_ratio
        );
    }

    return res;
}

} // anonymous namespace

std::vector<double> BaselineFitter::fit_als(
    const std::vector<double>& p_db,
    const std::vector<double>& freqs_mhz,
    const std::vector<uint8_t>& passband_mask,
    const std::vector<uint8_t>& hi_window,
    const AstroConfig& config
) {
    return fit_als_impl(p_db, freqs_mhz, passband_mask, hi_window, config);
}

std::vector<double> BaselineFitter::fit_poly(
    const std::vector<double>& p_db,
    const std::vector<double>& freqs_mhz,
    const std::vector<uint8_t>& passband_mask,
    const std::vector<uint8_t>& hi_window,
    const AstroConfig& config
) {
    return fit_poly_impl(p_db, freqs_mhz, passband_mask, hi_window, config);
}

std::vector<double> BaselineFitter::fit_filter(
    const std::vector<double>& p_db,
    const std::vector<double>& freqs_mhz,
    const std::vector<uint8_t>& passband_mask,
    const std::vector<uint8_t>& hi_window,
    const AstroConfig& config
) {
    return fit_filter_impl(p_db, freqs_mhz, passband_mask, hi_window, config);
}

std::vector<double> BaselineFitter::fit_savgol(
    const std::vector<double>& p_db,
    const std::vector<double>& freqs_mhz,
    const std::vector<uint8_t>& passband_mask,
    const std::vector<uint8_t>& hi_window,
    const AstroConfig& config
) {
    return fit_savgol_impl(p_db, freqs_mhz, passband_mask, hi_window, config);
}

std::vector<double> BaselineFitter::fit_standing_wave(
    const std::vector<double>& p_db,
    const std::vector<double>& freqs_mhz,
    const std::vector<uint8_t>& passband_mask,
    const std::vector<uint8_t>& hi_window,
    const AstroConfig& config,
    int* out_components_used,
    double* out_period1_mhz,
    double* out_period2_mhz
) {
    return fit_standing_wave_impl(
        p_db, freqs_mhz, passband_mask, hi_window, config,
        out_components_used, out_period1_mhz, out_period2_mhz
    );
}

// =========================================================================
// Stage 1 Entry Point: Automatic IF Skirt Trimming, Solver Dispatch,
// Unbiased Linear Re-Scaling & Continuum Quality Diagnostics
// =========================================================================
BaselineResults BaselineFitter::fit(
    const std::vector<double>& power,
    const std::vector<double>& freqs_mhz,
    const AstroConfig& config,
    const std::vector<uint8_t>* excluded_mask
) {
    return fit_impl(power, freqs_mhz, config, excluded_mask, nullptr, 0, 0);
}

// =========================================================================
// Stage 1 (Hybrid Reference Calibration):
// Noise-matched D3 Whittaker denoising of P_ref -> median-1.0 normalization ->
// Detrended RMS quality gate -> multiplicative composition with Stage-1 polish
// =========================================================================
BaselineResults BaselineFitter::fit_with_reference(
    const std::vector<double>& power_on,
    const std::vector<double>& ref_power_or_gain,
    bool ref_is_already_normalized_gain,
    const std::vector<double>& freqs_mhz,
    const AstroConfig& config,
    const std::vector<uint8_t>* excluded_mask
) {
    const int n = static_cast<int>(power_on.size());
    if (n == 0 || static_cast<int>(ref_power_or_gain.size()) != n) {
        BaselineResults fallback = fit(power_on, freqs_mhz, config, excluded_mask);
        fallback.used_reference_cal = false;
        fallback.reference_rejected = true;
        fallback.reference_status = "Reference size mismatch; fell back to self-calibration";
        return fallback;
    }

    // Detect usable passband on power_on before dividing out skirts
    std::vector<uint8_t> pb_mask;
    int edge_l = 0, edge_r = 0;
    detect_usable_passband(power_on, freqs_mhz, config, pb_mask, edge_l, edge_r);

    int first_pass = -1, last_pass = -1;
    int valid_ref_cnt = 0;
    for (int i = 0; i < n; ++i) {
        const size_t idx = static_cast<size_t>(i);
        if (pb_mask[idx]) {
            if (first_pass < 0) first_pass = i;
            last_pass = i;
            if (std::isfinite(ref_power_or_gain[idx]) && ref_power_or_gain[idx] > 0.0) {
                ++valid_ref_cnt;
            }
        }
    }
    if (first_pass < 0 || valid_ref_cnt < 16) {
        BaselineResults fallback = fit(power_on, freqs_mhz, config, excluded_mask);
        fallback.used_reference_cal = false;
        fallback.reference_rejected = true;
        fallback.reference_status = "Invalid reference power values; fell back to self-calibration";
        return fallback;
    }

    // Convert ON and REF to dB
    std::vector<double> on_db(static_cast<size_t>(n));
    std::vector<double> ref_db(static_cast<size_t>(n));
    SimdDsp::power_to_db_f64(power_on.data(), on_db.data(), static_cast<size_t>(n), 1e-30);
    SimdDsp::power_to_db_f64(ref_power_or_gain.data(), ref_db.data(), static_cast<size_t>(n), 1e-30);
    for (int i = 0; i < n; ++i) {
        const size_t idx = static_cast<size_t>(i);
        if (!std::isfinite(on_db[idx])) on_db[idx] = (on_db[idx] > 0.0) ? 3000.0 : -300.0;
        if (!std::isfinite(ref_db[idx])) ref_db[idx] = (ref_db[idx] > 0.0) ? 3000.0 : -300.0;
    }

    const bool has_excl = (excluded_mask != nullptr && static_cast<int>(excluded_mask->size()) == n);
    std::vector<uint8_t> on_clean_mask(static_cast<size_t>(n), 0);
    std::vector<uint8_t> ref_clean_mask(static_cast<size_t>(n), 0);
    const double hi_half_mhz = std::isfinite(config.hi_protection_half_width_khz)
        ? (std::max(0.0, config.hi_protection_half_width_khz) / 1e3)
        : 0.19;
    const bool has_freqs = (static_cast<int>(freqs_mhz.size()) == n);

    for (int i = first_pass; i <= last_pass; ++i) {
        const size_t idx = static_cast<size_t>(i);
        if (!pb_mask[idx]) continue;
        const bool is_excl = has_excl && ((*excluded_mask)[idx] != 0);
        const bool in_hi = has_freqs && (std::abs(freqs_mhz[idx] - HYDROGEN_REST_FREQ_MHZ) <= hi_half_mhz);
        if (!is_excl) {
            ref_clean_mask[idx] = 1;
            if (!in_hi) on_clean_mask[idx] = 1;
        }
    }

    const double sigma_th_on = estimate_lag_thermal_rms_db(on_db.data(), on_clean_mask.data(), n, config, true);
    const double sigma_th_ref = estimate_lag_thermal_rms_db(ref_db.data(), ref_clean_mask.data(), n, config, true);

    // 1. Noise-matched D3 Whittaker denoising of P_ref when raw OFF scan has significant thermal noise
    std::vector<double> g_ref(static_cast<size_t>(n), 1.0);
    if (!ref_is_already_normalized_gain && sigma_th_ref > 0.25 * std::max(1e-6, sigma_th_on)) {
        const int valid_span = last_pass - first_pass + 1;
        const int m_ref = compute_macro_bin_count(valid_span);
        const double span_khz = compute_passband_span_khz(freqs_mhz, first_pass, last_pass, n, config.sample_rate_hz);
        const double noise_ratio = sigma_th_ref / std::max(1e-5, sigma_th_on);
        const double denoise_cut_khz = std::clamp(
            80.0 * std::sqrt(noise_ratio),
            40.0,
            std::max(45.0, std::min(220.0, 0.35 * span_khz))
        );
        const double lam_ref = compute_whittaker_lambda(m_ref, span_khz, denoise_cut_khz, 3, 1.0, 1.0);
        std::vector<uint8_t> no_hi(static_cast<size_t>(n), 0);
        std::vector<double> ref_smooth_db = solve_whittaker_d3_gap_bridge(
            ref_db, pb_mask, no_hi, lam_ref, 0.5, true, 3
        );
        SimdDsp::db_to_power_f64(ref_smooth_db.data(), g_ref.data(), static_cast<size_t>(n));
    } else {
        for (int i = 0; i < n; ++i) {
            const size_t idx = static_cast<size_t>(i);
            const double v = ref_power_or_gain[idx];
            g_ref[idx] = (std::isfinite(v) && v > 0.0) ? v : 1e-30;
        }
    }

    // 2. Normalize G_ref to median 1.0 on usable passband (floored at 1e-6)
    std::vector<double> pb_g;
    pb_g.reserve(static_cast<size_t>(last_pass - first_pass + 1));
    for (int i = first_pass; i <= last_pass; ++i) {
        const size_t idx = static_cast<size_t>(i);
        if (pb_mask[idx] && std::isfinite(g_ref[idx]) && g_ref[idx] > 0.0) {
            pb_g.push_back(g_ref[idx]);
        }
    }
    const double med_g = pb_g.empty() ? 0.0 : median_of_inplace(pb_g);
    if (!std::isfinite(med_g) || med_g <= 0.0) {
        BaselineResults fallback = fit(power_on, freqs_mhz, config, excluded_mask);
        fallback.used_reference_cal = false;
        fallback.reference_rejected = true;
        fallback.reference_status = "Non-positive reference median; fell back to self-calibration";
        return fallback;
    }
    const double inv_med_g = 1.0 / med_g;
    for (int i = 0; i < n; ++i) {
        g_ref[static_cast<size_t>(i)] = std::max(1e-6, g_ref[static_cast<size_t>(i)] * inv_med_g);
    }

    // 3. Quality gate: compare detrended off-line RMS (dB) of P_on / G_ref vs P_on
    std::vector<double> p_flat(static_cast<size_t>(n));
    std::vector<double> flat_db(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        const size_t idx = static_cast<size_t>(i);
        p_flat[idx] = std::max(1e-30, power_on[idx] / g_ref[idx]);
    }
    SimdDsp::power_to_db_f64(p_flat.data(), flat_db.data(), static_cast<size_t>(n), 1e-30);

    const double rms_on = compute_detrended_rms_db(on_db, on_clean_mask, first_pass, last_pass);
    const double rms_flat = compute_detrended_rms_db(flat_db, on_clean_mask, first_pass, last_pass);

    if (rms_flat > 1.15 * rms_on + 0.02) {
        BaselineResults fallback = fit(power_on, freqs_mhz, config, excluded_mask);
        fallback.used_reference_cal = false;
        fallback.reference_rejected = true;
        char status_buf[160];
        std::snprintf(
            status_buf, sizeof(status_buf),
            "Reference rejected (flat RMS %.3f dB > 1.15*%.3f + 0.02 dB); used self-calibration",
            rms_flat, rms_on
        );
        fallback.reference_status = status_buf;
        return fallback;
    }

    // 4. Polish flattened spectrum P_flat while preserving ON passband skirt mask, then compose multiplicatively
    BaselineResults polish = fit_impl(
        p_flat, freqs_mhz, config, excluded_mask, &pb_mask, edge_l, edge_r
    );

    for (int i = 0; i < n; ++i) {
        const size_t idx = static_cast<size_t>(i);
        polish.baseline_power[idx] = std::max(1e-30, g_ref[idx] * polish.baseline_power[idx]);
        polish.baseline_db[idx] = 10.0 * std::log10(g_ref[idx]) + polish.baseline_db[idx];
    }

    polish.used_reference_cal = true;
    polish.reference_rejected = false;
    char status_buf[160];
    std::snprintf(
        status_buf, sizeof(status_buf),
        "Reference applied (detrended RMS %.3f -> %.3f dB)",
        rms_on, rms_flat
    );
    polish.reference_status = status_buf;
    if (!polish.auto_summary.empty()) {
        polish.auto_summary = "RefCal + " + polish.auto_summary;
    } else {
        polish.auto_summary = "RefCal + " + baseline_method_display_name(polish.resolved_method);
    }

    return polish;
}

// =========================================================================
// Stage 2: Local Line-Free Velocity Refinement
// Asymmetric positive-emission Tukey biweight (5 IRLS iters), optional BIC-gated
// auto_order (delta-BIC > 6.0 for order 0, > 8.0 for order 1 with >= 20 clean bins/wing),
// and optional multiplicative baseline_power / baseline_db algebraic consistency update.
// =========================================================================
void BaselineFitter::refine_local(
    const std::vector<double>& vel_kms,
    std::vector<double>& calibrated_k,
    std::vector<double>& calibrated_db,
    const AstroConfig& config,
    double& out_slope,
    double& out_intercept,
    const std::vector<uint8_t>* effective_passband_mask,
    const std::vector<uint8_t>* effective_hi_mask,
    bool auto_order,
    std::vector<double>* baseline_power,
    std::vector<double>* baseline_db
) {
    out_slope = 0.0;
    out_intercept = 0.0;
    if (config.local_baseline_order < 0) return;

    const size_t n = vel_kms.size();
    if (n == 0 || n != calibrated_k.size() || n != calibrated_db.size()) return;

    const double hi_half_kms =
        (std::max(0.0, config.hi_protection_half_width_khz) * 1e-3 / HYDROGEN_REST_FREQ_MHZ) *
        SPEED_OF_LIGHT_KMS;
    const double v_inner = std::max(std::max(0.0, config.line_free_velocity_kms), hi_half_kms);
    const double v_outer = std::max(std::max(v_inner, 40.0) + 20.0, config.local_baseline_outer_kms);

    const bool has_pb_mask = (effective_passband_mask != nullptr && effective_passband_mask->size() == n);
    const bool has_hi_mask = (effective_hi_mask != nullptr && effective_hi_mask->size() == n);
    const size_t fallback_edge = static_cast<size_t>(
        static_cast<double>(n) * std::clamp(config.passband_edge_fraction, 0.0, 0.45)
    );

    std::vector<double> sel_u;
    std::vector<double> sel_y;
    std::vector<double> sel_v;
    sel_u.reserve(n / 2);
    sel_y.reserve(n / 2);
    sel_v.reserve(n / 2);

    const double inv_v_outer = 1.0 / v_outer;
    size_t neg_cnt = 0;
    size_t pos_cnt = 0;

    for (size_t i = 0; i < n; ++i) {
        const bool in_passband = has_pb_mask
                                     ? ((*effective_passband_mask)[i] != 0)
                                     : (i >= fallback_edge && i + fallback_edge < n);
        if (!in_passband) continue;
        if (has_hi_mask && (*effective_hi_mask)[i] != 0) continue;

        const double v = vel_kms[i];
        const double av = std::abs(v);
        const bool vel_ok = has_hi_mask ? (av <= v_outer) : (av >= v_inner && av <= v_outer);
        if (vel_ok && std::isfinite(calibrated_k[i])) {
            sel_u.push_back(v * inv_v_outer);
            sel_y.push_back(calibrated_k[i]);
            sel_v.push_back(v);
            if (has_hi_mask) {
                if (v < 0.0) ++neg_cnt;
                if (v > 0.0) ++pos_cnt;
            } else {
                if (v <= -v_inner) ++neg_cnt;
                if (v >= v_inner) ++pos_cnt;
            }
        }
    }

    const size_t m_pts = sel_u.size();
    if (m_pts < 4) return;

    // Asymmetric positive-emission Tukey biweight weight function:
    // - Exact symmetric Tukey biweight (c = 4.685) for r <= 2.0 * sigma (zero bias on Gaussian noise)
    // - Redescending sharply to w = 0 at r >= 3.5 * sigma for positive emission (kills shifted spiral arms!)
    auto compute_asym_tukey_weight = [](double r, double sigma) -> double {
        const double z = r / std::max(1e-6, sigma);
        if (z <= 0.0) {
            const double t = -z / 4.685;
            if (t >= 1.0) return 0.0;
            const double q = 1.0 - t * t;
            return q * q;
        }
        if (z <= 2.0) {
            const double t = z / 4.685;
            const double q = 1.0 - t * t;
            return q * q;
        }
        if (z >= 3.5) return 0.0;
        const double t0 = 2.0 / 4.685;
        const double t = t0 + ((z - 2.0) / 1.5) * (1.0 - t0);
        const double q = 1.0 - t * t;
        return q * q;
    };

    thread_local ChunkedHouseholderQR qr;
    std::vector<double> res_scratch;
    res_scratch.reserve(m_pts);

    // Helper: 5-iteration asymmetric positive-emission Tukey biweight IRLS for a given order
    auto run_irls = [&](int fit_order, double out_c[3], std::vector<double>& out_w) {
        const int p_cols = fit_order + 1;
        out_c[0] = out_c[1] = out_c[2] = 0.0;

        // Robust initialization so a bright shifted spiral arm cannot tilt iter 0
        res_scratch = sel_y;
        const double init_med = median_of_inplace(res_scratch);
        for (double& rv : res_scratch) rv = std::abs(rv - init_med);
        const double init_sig = std::max(1e-4, 1.4826 * median_of_inplace(res_scratch));

        out_w.resize(m_pts);
        double w_sum_init = 0.0;
        for (size_t k = 0; k < m_pts; ++k) {
            out_w[k] = compute_asym_tukey_weight(sel_y[k] - init_med, std::max(init_sig, 1e-4) * 1.5);
            w_sum_init += out_w[k];
        }
        if (w_sum_init < 3.0) {
            std::fill(out_w.begin(), out_w.end(), 1.0);
        }

        constexpr int kIters = 5;
        for (int iter = 0; iter < kIters; ++iter) {
            if (fit_order == 0) {
                double sw = 0.0, swy = 0.0;
                for (size_t k = 0; k < m_pts; ++k) {
                    sw += out_w[k];
                    swy += out_w[k] * sel_y[k];
                }
                out_c[0] = (sw > 1e-12) ? (swy / sw) : 0.0;
                out_c[1] = 0.0;
                out_c[2] = 0.0;
            } else {
                qr.reset(p_cols);
                double sw = 0.0;
                for (size_t k = 0; k < m_pts; ++k) {
                    const double wk = out_w[k];
                    if (wk <= 1e-12) continue;
                    const double uk = sel_u[k];
                    const double phi[3] = {1.0, uk, uk * uk};
                    qr.add_row(phi, sel_y[k], std::sqrt(wk));
                    sw += wk;
                }
                if (sw < static_cast<double>(p_cols)) {
                    // Fallback to unweighted order 0 if extreme masking wiped out weights
                    out_c[0] = init_med;
                    out_c[1] = 0.0;
                    out_c[2] = 0.0;
                    break;
                }
                out_c[0] = out_c[1] = out_c[2] = 0.0;
                qr.solve(out_c);
            }

            if (iter + 1 >= kIters) break;

            res_scratch.clear();
            for (size_t k = 0; k < m_pts; ++k) {
                const double uk = sel_u[k];
                const double pred = out_c[0] + out_c[1] * uk + out_c[2] * uk * uk;
                res_scratch.push_back(sel_y[k] - pred);
            }
            const double med_r = median_of_inplace(res_scratch);
            for (double& r : res_scratch) r = std::abs(r - med_r);
            const double mad_sigma = std::max(1e-4, 1.4826 * median_of_inplace(res_scratch));

            double w_sum = 0.0;
            for (size_t k = 0; k < m_pts; ++k) {
                const double uk = sel_u[k];
                const double pred = out_c[0] + out_c[1] * uk + out_c[2] * uk * uk;
                out_w[k] = compute_asym_tukey_weight(sel_y[k] - pred, mad_sigma);
                w_sum += out_w[k];
            }
            if (w_sum < static_cast<double>(p_cols + 1)) {
                std::fill(out_w.begin(), out_w.end(), 1.0);
            }
        }
    };

    double coeffs[3] = {0.0, 0.0, 0.0};
    std::vector<double> w_final;

    if (auto_order) {
        // BIC-gated order selection: order 0 (delta-BIC > 6.0), order 1 (delta-BIC_1_vs_0 > 8.0, >= 20 clean bins/wing)
        const bool can_try_ord1 = (config.local_baseline_order >= 1) && (neg_cnt >= 20) && (pos_cnt >= 20);
        double c_probe[3] = {0.0, 0.0, 0.0};
        std::vector<double> w_clean;
        run_irls(can_try_ord1 ? 1 : 0, c_probe, w_clean);

        // Compute effective clean bin counts per wing and nested weighted RSS on common clean weights w_clean
        double sum_w = 0.0, swy = 0.0;
        size_t eff_neg = 0, eff_pos = 0;
        double rss_null = 0.0;
        for (size_t k = 0; k < m_pts; ++k) {
            const double wk = w_clean[k];
            sum_w += wk;
            swy += wk * sel_y[k];
            rss_null += wk * sel_y[k] * sel_y[k];
            if (wk > 0.1) {
                if (sel_v[k] < 0.0) ++eff_neg;
                if (sel_v[k] > 0.0) ++eff_pos;
            }
        }
        if (sum_w < 4.0 || rss_null <= 1e-30) return;

        const double c0_only = swy / sum_w;
        double rss_0 = 0.0;
        for (size_t k = 0; k < m_pts; ++k) {
            const double r = sel_y[k] - c0_only;
            rss_0 += w_clean[k] * r * r;
        }

        double rss_1 = rss_0;
        if (can_try_ord1 && eff_neg >= 20 && eff_pos >= 20) {
            rss_1 = 0.0;
            for (size_t k = 0; k < m_pts; ++k) {
                const double r = sel_y[k] - (c_probe[0] + c_probe[1] * sel_u[k]);
                rss_1 += w_clean[k] * r * r;
            }
        }

        const double f_corr = std::max(1.0, window_corr_factor(config.window, config.enable_welch_overlap));
        const double n_eff = std::max(4.0, sum_w / f_corr);
        const double log_neff = std::log(n_eff);

        const double dbic_0_vs_null = n_eff * std::log(std::max(1e-30, rss_null) / std::max(1e-30, rss_0)) - log_neff;
        const double dbic_1_vs_0 = (can_try_ord1 && eff_neg >= 20 && eff_pos >= 20)
            ? (n_eff * std::log(std::max(1e-30, rss_0) / std::max(1e-30, rss_1)) - log_neff)
            : -1e9;

        if (can_try_ord1 && eff_neg >= 20 && eff_pos >= 20 && dbic_1_vs_0 > 8.0) {
            coeffs[0] = c_probe[0];
            coeffs[1] = c_probe[1];
            coeffs[2] = 0.0;
        } else if (dbic_0_vs_null > 6.0) {
            run_irls(0, coeffs, w_final);
        } else {
            // Neither offset nor slope is statistically justified; preserve Stage-1 baseline untouched
            return;
        }
    } else {
        int order = std::clamp(config.local_baseline_order, 0, 2);
        if (order >= 1 && (neg_cnt < 10 || pos_cnt < 10)) {
            order = 0;
        }
        run_irls(order, coeffs, w_final);
    }

    if (!std::isfinite(coeffs[0]) || !std::isfinite(coeffs[1]) || !std::isfinite(coeffs[2])) {
        return;
    }

    out_intercept = coeffs[0];
    out_slope = coeffs[1] * inv_v_outer;

    // Multiplicative gain refinement inside the local velocity band, with smooth raised-cosine
    // tapering outside v_outer so outer passband skirts never blow up.
    const double tsys = std::max(1.0, config.system_temp_k);
    const double inv_tsys = 1.0 / tsys;
    const double v_taper = std::max(40.0, 0.35 * v_outer);
    const double inv_v_taper = 1.0 / v_taper;

    const bool update_bp = (baseline_power != nullptr && baseline_power->size() == n);
    const bool update_bdb = (baseline_db != nullptr && baseline_db->size() == n);

    thread_local std::vector<double> tl_ratio;
    tl_ratio.resize(n);

    for (size_t i = 0; i < n; ++i) {
        const double v = vel_kms[i];
        const double av = std::abs(v);
        double local_k = 0.0;

        if (av <= v_outer) {
            const double u = v * inv_v_outer;
            local_k = coeffs[0] + coeffs[1] * u + coeffs[2] * u * u;
        } else if (av < v_outer + v_taper) {
            const double u_clamped = std::clamp(v * inv_v_outer, -1.0, 1.0);
            const double raw_k = coeffs[0] + coeffs[1] * u_clamped + coeffs[2] * u_clamped * u_clamped;
            const double t = (av - v_outer) * inv_v_taper;
            const double taper = 0.5 * (1.0 + std::cos(kPi * t));
            local_k = raw_k * taper;
        }

        const double denom = std::max(0.5, 1.0 + local_k * inv_tsys);
        const double ratio = std::max(1e-6, (1.0 + calibrated_k[i] * inv_tsys) / denom);
        calibrated_k[i] = tsys * (ratio - 1.0);
        tl_ratio[i] = ratio;

        if (update_bp) {
            (*baseline_power)[i] = std::max(1e-30, (*baseline_power)[i] * denom);
        }
        if (update_bdb) {
            (*baseline_db)[i] += 10.0 * std::log10(denom);
        }
    }

    SimdDsp::power_to_db_f64(tl_ratio.data(), calibrated_db.data(), n, 1e-6);
}

} // namespace astro
