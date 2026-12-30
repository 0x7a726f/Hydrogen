# Hydrogen

C++17 RTL-SDR receiver, `CS16` I/Q recorder, and offline 21-cm Neutral Hydrogen (H I, 1420.40575 MHz) spectral analysis suite.

## Executables

- **`hydrogen_cli`** (Windows & Linux) — command-line recorder (`record`), offline calibration/fitting pipeline (`analyze`), and GPU backend probe (`gpu-info`).
- **`hydrogen`** (Windows x64, DirectX 11 + Dear ImGui) — desktop app with live spectrum/waterfall display, automatic live background flattening, timed CS16 recording, and interactive offline analysis.

## Features

- **Live SDR capture & background calibration**: RTL-SDR hardware support (plus a built-in virtual H I simulator), lock-free SPSC ring buffer between RX and DSP/disk threads, lossless `CS16` recording with `.json` / `.txt` / `.bgcal.json` sidecars, live `Raw` / `Flat dB` / `T_A (K)` views, passive off-band reference capture, and 1-click frequency-switch `Calibrate Bg`.
- **Automatic offline calibration**: Multi-threaded 50%-overlapped Welch FFT accumulation, window-aware DC notch excision, multi-scale MAD RFI mitigation, automatic continuum selection (`auto` default using adaptive H I support detection, standing-wave pre-scan, blocked cross-validation, and automatic `.bgcal.json` / OFF-source `.cs16` reference matching), plus explicit `ripple_filter`, `als`, `poly`, `savitzky_golay`, and `standing_wave` solvers.
- **GPU acceleration**: Dynamically loaded compute backends for **CUDA** (NVIDIA, embedded PTX), **Direct3D 11 Compute** (`cs_5_0` on Windows Intel/AMD/NVIDIA integrated and discrete GPUs), and **OpenCL 1.2**, with automatic **CPU AVX2/FMA** fallback and no external GPU SDK needed at build time. The Windows GUI also offloads waterfall rendering to D3D11 compute shaders.
- **21-cm line fitting**: Single/double/triple Gaussian, Pseudo-Voigt, Gauss-Hermite, spectral moments, and Busy Function models, with resolution-invariant matched-filter SNR, CMB-aware radiative transfer, column density ($N_{\text{HI}}$), optical depth, kinetic temperature upper bound, and $W_{50}/W_{20}$ width estimates.
- **Interactive GUI**: Cached Welch PSD so baseline and line-fit parameters update live without re-reading `.cs16` files, auto-analyze handoff after timed recordings, scroll/box zoom, pan, linked 2x2 dashboard axes, and one-click artifact export.
- **Exports**: Five diagnostic PNG plots (`1_hi_spectrum_calibrated.png` through `5_hi_master_dashboard.png`), `calibrated_spectrum.csv`, `analysis_report.json`, and `analysis_report.txt`.

## Building

Requires CMake >= 3.16 and a C++17 compiler (MSVC, GCC, or Clang). On Linux, `librtlsdr`, `libcuda`, and `libOpenCL` are optional and loaded at runtime. Windows GUI builds require the Windows SDK (DirectX 11).

```bash
cmake -S cpp_suite -B cpp_suite/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp_suite/build --parallel
ctest --test-dir cpp_suite/build --output-on-failure
```

Binaries are written to `cpp_suite/bin/`:
- `hydrogen_cli` (`hydrogen_cli.exe` on Windows)
- `hydrogen.exe` (Windows only)

Prebuilt Windows x64 binaries are attached to GitHub Releases.

## CLI Usage

### Record IQ data

```bash
# 60s capture from RTL-SDR hardware
./cpp_suite/bin/hydrogen_cli record --fc 1420.5M --fs 2.4M -d 60 -g 25.4 -o recordings/obs_001.cs16

# 5s capture from the built-in H I simulator
./cpp_suite/bin/hydrogen_cli record --virtual --fc 1420.5M --fs 2.4M -d 5 -o recordings/sim_test.cs16
```

### Analyze a recording

```bash
# Automatic baseline + sidecar/reference discovery + auto GPU selection
./cpp_suite/bin/hydrogen_cli analyze recordings/sim_test.cs16 -o output/sim_test

# Explicit OFF-source reference (.cs16 or .bgcal.json) and two-component Gaussian fit
./cpp_suite/bin/hydrogen_cli analyze recordings/on.cs16 --ref recordings/off.cs16 --line-method double_gaussian --tsys 100 -o output/on_cal

# Standing-wave baseline + three-component Gaussian fit (forcing CPU backend)
./cpp_suite/bin/hydrogen_cli analyze recordings/sim_test.cs16 --baseline standing_wave --line-method triple_gaussian --spin-temp 135 --no-gpu -o output/sim_test_3arm

# Probe available CUDA / Direct3D 11 / OpenCL compute backends
./cpp_suite/bin/hydrogen_cli gpu-info
```

## Layout

```text
Hydrogen/
├── README.md
└── cpp_suite/
    ├── CMakeLists.txt
    ├── bin/        # Windows RTL-SDR DLLs & build output
    ├── include/    # C++17 headers
    ├── lib/        # Vendored ImGui, KissFFT, librtlsdr headers, stb_image_write
    ├── src/        # DSP, astrophysics, SDR I/O, plotting, CLI, and DX11 GUI
    └── tests/      # Unit, CLI, E2E, and stress tests
```
