# 🚀 AI Startup Valuation Predictor

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/Streamlit-1.34%2B-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/badge/Scikit--Learn-1.3%2B-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="Scikit-Learn" />
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" alt="License" />
  <img src="https://img.shields.io/badge/Status-Production%20Ready-success?style=for-the-badge" alt="Status" />
</p>

<p align="center">
  <b>A SaaS-grade, mobile-first Machine Learning web application that predicts startup valuations in real time with venture capital data pipelines.</b>
</p>

---

## 📖 Table of Contents

- [✨ Key Features](#-key-features)
- [📐 Mathematical & ML Pipeline](#-mathematical--ml-pipeline)
- [🖥️ UI/UX Design System](#️-uiux-design-system)
- [🗂️ Project Structure](#️-project-structure)
- [⚙️ Installation & Setup](#️-installation--setup)
- [📱 Interactive Views & Navigation](#-interactive-views--navigation)
- [📊 Feature Engineering Breakdown](#-feature-engineering-breakdown)
- [🤝 Contributing](#-contributing)
- [📜 License](#-license)

---

## ✨ Key Features

- **⚡ Real-Time ML Valuation Engine**: End-to-end trained Multivariate Linear Regression pipeline with Scikit-Learn.
- **📱 Mobile-First SaaS Interface**: Designed with custom CSS injection, Google Fonts (*Inter* & *Plus Jakarta Sans*), rounded card containers, and glassmorphism styling.
- **🏷️ High-Contrast Crisp Labels**: Bold black labels (`#0f172a`) on all input bars, dropdowns, and expanders for maximum legibility.
- **⏱️ Deferred Prediction Execution**: The result card remains hidden on initial load and only renders when the user clicks **Recalculate / Predict**.
- **🔔 Popup Notification**: Integrated popup toast (`st.toast`) alerting the user with an instant confirmation when the valuation calculation completes.
- **🧭 Multi-View Interactive Dock**: Sticky mobile bottom navigation dock switching between **Predict**, **Methodology**, **Breakdown**, **Funding & Tech**, and **About**.
- **📈 Advanced Financial Multiples**: Computes implied EV/ARR multiples, capital efficiency ratios, and headcount valuation leverage.

---

## 📐 Mathematical & ML Pipeline

Venture capital transactions follow a **power-law distribution** rather than standard Gaussian normal distributions. Extreme valuation outcomes are normalized using natural logarithmic transformations.

```mermaid
flowchart LR
    A[User Inputs in Millions USD] --> B[Raw USD Conversion x 1,000,000]
    B --> C[Log Transform: np.log1p]
    C --> D[One-Hot Categorical Encoding]
    D --> E[Trained Linear Regression Model]
    E --> F[Inverse Transform: np.expm1]
    F --> G[Result in Millions USD]
    G --> H[Estimated Valuation Card + Multiples]
```

### 1. The Core Equation

$$\log(\text{Valuation}) = \beta_0 + \beta_1 \log(\text{Funding}) + \beta_2 \log(\text{ARR}) + \beta_3 \text{Employees} + \beta_4 \text{Age} + \sum_{j} \gamma_j C_j + \varepsilon$$

### 2. Feature Transformations

- **Logarithmic Input Scaling**:
  $$\text{log\_funding} = \ln(1 + \text{Funding USD})$$
  $$\text{log\_revenue} = \ln(1 + \text{ARR USD})$$
- **Categorical One-Hot Encoding**: Discrete attributes (`Region`, `Industry`, `Funding Round`, `Lead Investor`) encoded with `drop='first'` to prevent multicollinearity.
- **Inverse Exponential Output Scaling**:
  $$\text{Valuation USD} = \exp(\hat{y}_{\text{pred}}) - 1$$
- **Range & Confidence Intervals**:
  $$\text{Valuation Range} = \big[ \text{Valuation} \times 0.85, \; \text{Valuation} \times 1.15 \big]$$

---

## 🖥️ UI/UX Design System

| Element | Design Specification |
| :--- | :--- |
| **Background** | Clean light-gray SaaS canvas (`#f8f9fa`) |
| **Typography** | `Inter` (Body & Inputs) + `Plus Jakarta Sans` (Headings & Numbers) |
| **Primary Accent** | Deep Indigo Gradient (`#3728c7` $\to$ `#4338ca`) |
| **Success / Highlights** | Emerald Green (`#10b981`) & Soft Mint Badge (`#d1fae5`) |
| **Input Fields** | High-contrast bold black uppercase labels with `#ffffff` input boxes |
| **Mobile Width** | Constrained responsive container (`max-width: 440px`) |

---

## 🗂️ Project Structure

```bash
AI Startup Valuation Prediction/
├── 📄 app.py                     # Streamlit frontend & inference engine
├── 📄 requirements.txt           # Python dependencies
├── 📄 .gitignore                 # Git ignore rules for ML & Python
├── 📄 LICENSE                    # MIT open-source license
├── 📄 README.md                  # Project documentation
├── 📂 models/                    # Serialized Machine Learning models
│   └── 📦 startup_valuation_linear_model.pkl
├── 📂 data/                      # Dataset directories
│   ├── 📂 raw/                   # Raw venture financing data
│   └── 📂 preprocessed/          # Cleaned & feature-engineered data
├── 📂 notebooks/                 # Jupyter exploratory analysis & training
│   ├── 📓 data_exploration.ipynb
│   ├── 📓 data_preprocessing.ipynb
│   ├── 📓 train_model.ipynb
│   └── 📓 best_model.ipynb
└── 📂 outputs/                   # Exported visuals and reports
    ├── 📂 images/
    └── 📂 workflow/
```

---

## ⚙️ Installation & Setup

### Prerequisites
- **Python 3.10+**
- **pip** package manager

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/ai-startup-valuation-prediction.git
cd "AI Startup Valuation Prediction"
```

### 2. Create and Activate a Virtual Environment
```bash
# Windows (PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application
```bash
streamlit run app.py
```
Open **`http://localhost:8501`** in your browser.

---

## 📱 Interactive Views & Navigation

The application contains **5 dedicated interactive views**:

1. **📈 Predict (Main View)**:
   - AI Intelligence banner (*"Accurate Valuation Predictions Powered by Data"*).
   - Minimalist input form: Funding ($M), ARR ($M), Headcount, Sector.
   - Collapsible Advanced Settings (Region, Round, Lead Investor, Age).
   - Dynamic **Estimated Valuation** card with sector comparison badge.
2. **📐 Methodology**:
   - Step-by-step breakdown of logarithmic transformations, one-hot encoding, and feature weights.
3. **⏱️ Breakdown**:
   - Financial ratio metrics: Implied EV/ARR Multiple, Funding-to-Valuation Multiple, and Revenue per FTE.
4. **💳 Funding & Tech**:
   - Complete technical stack, Scikit-Learn pipeline architecture, and VC round valuation trajectories.
5. **ℹ️ About**:
   - Project mission, open-source contribution details, and investor due diligence disclaimer.

---

## 📊 Feature Engineering Breakdown

| Feature | Type | Transformation | Description |
| :--- | :--- | :--- | :--- |
| `TOTAL FUNDING ($M)` | Numerical | `np.log1p(X * 1e6)` | Total equity capital raised to date. |
| `ANNUAL REVENUE ($M)` | Numerical | `np.log1p(X * 1e6)` | Trailing 12-month ARR. |
| `EMPLOYEE COUNT` | Numerical | Direct Pass-through | Total full-time equivalent team size. |
| `INDUSTRY SECTOR` | Categorical | OneHotEncoder | SaaS, AI/ML, Fintech, Healthcare, E-commerce, etc. |
| `REGION` | Categorical | OneHotEncoder | North America, Europe, Asia, LATAM, MENA, Oceania. |
| `FUNDING ROUND` | Categorical | OneHotEncoder | Pre-Seed, Seed, Series A, Series B, Series C, IPO. |
| `LEAD INVESTOR` | Categorical | OneHotEncoder | Sequoia, a16z, Accel, SoftBank, Tiger Global, YC. |
| `STARTUP AGE` | Numerical | Direct Pass-through | Operational lifespan in years. |

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome!

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📜 License

Distributed under the **MIT License**. See [`LICENSE`](LICENSE) for more information.

<p align="center">
  Made with ❤️ for Founders, Investors, and Data Enthusiasts.
</p>
