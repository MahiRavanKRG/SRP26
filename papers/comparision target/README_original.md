# Comparison Target Papers: Domain Representation vs. Dataset Alignment

This folder contains key papers that systematically evaluate different time-series representation domains (Time, Fourier, Wavelets, Multi-Scale, and Statistical) across diverse dataset taxonomies to discover which techniques align with which dataset properties.

---

## 1. Seeking SOTA: Time-Series Forecasting Must Adopt Taxonomy-Specific Evaluation to Dispel Illusory Gains
- **File**: [`Seeking_SOTA_Taxonomy_Specific_Evaluation_2024.pdf`](file:///d:/uni/SRP26/papers/comparision%20target/Seeking_SOTA_Taxonomy_Specific_Evaluation_2024.pdf)
- **Authors**: Raeid Saqur, Christoph Bergmeir, Blanka Horvath, Daniel Schmidt, Frank Rudzicz, Terry Lyons (University of Oxford, 2024)
- **arXiv**: `2406.18534`
- **Core Contribution**:
  - Exposes the "benchmark illusion": popular benchmarks (Electricity, Traffic) are dominated by rigid, persistent periodicities where simple linear and statistical baselines excel.
  - Proposes a structural taxonomy (seasonality, structural breaks, non-stationarity, time-varying volatility) to mandate taxonomy-specific evaluations.
  - Directly corroborates our paper's finding on why periodic recurrence (CycleNet) wins on Electricity/Traffic but fails when level drifts (ETTh2).

---

## 2. TFB: Towards Comprehensive and Fair Benchmarking of Time Series Forecasting Methods
- **File**: [`TFB_Comprehensive_Fair_Benchmarking_TSF_2024.pdf`](file:///d:/uni/SRP26/papers/comparision%20target/TFB_Comprehensive_Fair_Benchmarking_TSF_2024.pdf)
- **Authors**: Xiangfei Qiu et al. (*VLDB 2024 / PVLDB*)
- **arXiv**: `2403.20150`
- **Core Contribution**:
  - Massive empirical benchmark testing statistical, GBDT, linear, spectral, and Transformer methods across 10 distinct application domains.
  - Identifies clear dataset-technique alignments:
    - *Energy & Traffic*: Lightweight linear and frequency models are optimal; attention provides no meaningful gain.
    - *Nature & Weather*: Patching and multi-scale representations align with chaotic non-stationary dynamics.
    - *Economics & Finance*: Near-random-walk noise renders deep networks prone to severe overfitting; statistical models match or beat them.

---

## 3. FFORMA: Feature-Based Forecast Model Averaging
- **File**: [`FFORMA_Feature_Based_Model_Averaging_Hyndman_2020.pdf`](file:///d:/uni/SRP26/papers/comparision%20target/FFORMA_Feature_Based_Model_Averaging_Hyndman_2020.pdf)
- **Authors**: Pablo Montero-Manso, George Athanasopoulos, Rob J. Hyndman, Thiyanga S. Talagala (*International Journal of Forecasting*, 2020)
- **Source**: Monash University / M4 Competition (2nd place overall)
- **Core Contribution**:
  - Extracts 42 physical and spectral time-series features (spectral entropy, seasonal strength, trend strength, curvature, non-stationarity) to train an XGBoost meta-model that predicts optimal forecasting model combinations per time series.
  - Proves that data properties directly govern which model family is mathematically and empirically suited to forecast a given series.

---

## 4. WFTNet: Exploiting Global and Local Periodicity in Long-Term Time Series Forecasting
- **File**: [`WFTNet_Exploiting_Global_and_Local_Periodicity_2024.pdf`](file:///d:/uni/SRP26/papers/comparision%20target/WFTNet_Exploiting_Global_and_Local_Periodicity_2024.pdf)
- **Authors**: Peiyuan Liu et al. (*IEEE ICASSP 2024*)
- **arXiv**: `2309.11319`
- **Core Contribution**:
  - Directly compares Fourier vs. Wavelet domains across standard MTS benchmarks (Electricity, Traffic, Weather, ETT).
  - Demonstrates why Fourier models fail on Weather (global sinusoids cannot localize sharp meteorological fronts) while Wavelets succeed due to compact time-frequency support.

---

## 5. FITS: Modeling Time Series with 10k Parameters
- **File**: [`FITS_Modeling_Time_Series_with_10k_Parameters_2024.pdf`](file:///d:/uni/SRP26/papers/comparision%20target/FITS_Modeling_Time_Series_with_10k_Parameters_2024.pdf)
- **Authors**: Zhijian Xu et al. (*ICLR 2024 Spotlight*)
- **arXiv**: `2307.03757`
- **Core Contribution**:
  - Evaluates lightweight complex frequency interpolation using rFFT and a single complex linear layer with low-pass filtering.
  - Reaches SOTA on stationary periodic datasets with only ~10,000 parameters, directly demonstrating the boundaries of frequency-domain linear modeling.
