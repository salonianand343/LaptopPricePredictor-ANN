
# 💻 LaptopPrice AI – Laptop Price Prediction Using ANN

## 📌 Project Overview

LaptopPrice AI is a Machine Learning-based web application that predicts the estimated price of a laptop based on its hardware and software specifications.

The project uses an **Artificial Neural Network (ANN)** built with TensorFlow and provides an interactive, user-friendly interface using Streamlit.

Users can select laptop specifications such as brand, processor, RAM, storage, graphics card, screen size, and operating system to get an estimated laptop price instantly.

## 🎯 Project Objectives

- Predict laptop prices using Artificial Neural Networks.
- Analyze the relationship between laptop specifications and prices.
- Build an interactive web application using Streamlit.
- Apply data preprocessing and feature scaling.
- Provide quick and user-friendly price estimation.

## 🚀 Features

- Interactive and responsive Streamlit interface.
- Laptop brand and type selection.
- Processor, RAM, and storage configuration.
- Screen resolution and display selection.
- Graphics card and operating system selection.
- ANN-based price prediction.
- Instant estimated price display.
- Laptop configuration summary.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming Language |
| Pandas | Data Manipulation |
| NumPy | Numerical Computation |
| Scikit-learn | Data Preprocessing |
| TensorFlow / Keras | ANN Model Development |
| Streamlit | Web Application |
| Matplotlib / Seaborn | Data Visualization |
| Pickle | Saving Preprocessing Objects |

## 🧠 Machine Learning Model

**Algorithm:** Artificial Neural Network (ANN)

The model uses laptop specifications as input features to predict the estimated laptop price.

### Input Features

- Company
- TypeName
- Inches
- ScreenResolution
- CPU
- RAM
- Memory
- GPU
- Operating System
- Weight

### Data Preprocessing

- Handling categorical variables using One-Hot Encoding.
- Feature scaling using StandardScaler.
- Matching input features with training columns.
- Converting input data into numerical format for ANN prediction.

### Target Variable

`Price_euros`

## 📂 Project Structure

```text
18ANN_LaptopPricePrediction/
│
├── ANN_LaptopPricePrediction.ipynb
├── app.py
├── laptop_data.csv
│
├── laptop_model.keras
├── columns.pkl
├── scaler.pkl
│
├── requirements.txt
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/LaptopPrice-AI.git
```

### 2. Navigate to the Project Folder

```bash
cd LaptopPrice-AI
```

### 3. Create a Virtual Environment (Optional)

```bash
python -m venv venv
```

Activate it:

**Windows:**
```bash
venv\Scripts\activate
```

**Mac/Linux:**
```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser at:

```text
http://localhost:8501
```

## 📊 Application Workflow

1. User selects laptop specifications.
2. Input data is converted into a DataFrame.
3. Categorical features are One-Hot Encoded.
4. Features are aligned with the original training columns.
5. Numerical features are scaled.
6. The trained ANN model processes the input.
7. The application displays the estimated laptop price.

## 📦 Model Files

| File | Description |
|---|---|
| `laptop_model.keras` | Trained ANN model |
| `scaler.pkl` | Saved StandardScaler |
| `columns.pkl` | Saved training feature columns |
| `laptop_data.csv` | Laptop dataset |

**Note:** Keep all model and preprocessing files in the project directory when running the application.

## 🔮 Future Enhancements

- Display laptop price comparisons across brands.
- Add interactive price analysis dashboards.
- Support additional laptop configurations.
- Deploy the application online.
- Improve prediction performance with model optimization.

## 👩‍💻 Author

**Saloni Anand**

B.Tech – Computer Science and Engineering

### ⭐ If you like this project, don't forget to star the repository!
