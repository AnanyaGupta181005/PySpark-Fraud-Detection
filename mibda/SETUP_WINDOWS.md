# Windows Setup Guide

## Prerequisites

### 1. Install Python 3.10+
- Download from: https://www.python.org/downloads/
- During installation, CHECK the box **"Add Python to PATH"** (important!)
- Verify: open Command Prompt and run:
  ```
  python --version
  ```

### 2. Install Java 11+
- Download from: https://adoptium.net/temurin/releases/ (pick Windows x64 .msi)
- During installation, CHECK **"Set JAVA_HOME variable"**
- Verify: open Command Prompt and run:
  ```
  java -version
  ```

---

## Project Setup

### Step 1: Extract the zip
Extract the zip file to any folder, e.g. `C:\Users\YourName\Desktop\mibda`

### Step 2: Download the dataset
- Go to https://www.kaggle.com/datasets/ealaxi/paysim1 (free Kaggle account needed)
- Download the CSV file
- Place it inside the `data` folder:
  ```
  mibda\data\PS_20174392719_1491204439457_log.csv
  ```

### Step 3: Open Command Prompt in project folder
- Open the `mibda` folder in File Explorer
- Click the address bar, type `cmd`, press Enter
- OR open Command Prompt and run:
  ```
  cd C:\Users\YourName\Desktop\mibda
  ```

### Step 4: Create virtual environment and install dependencies
```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```
Wait for everything to install (PySpark is ~300 MB, takes a few minutes).

---

## Running the Project

Every time you open a new Command Prompt, first activate the venv:
```
cd C:\Users\YourName\Desktop\mibda
venv\Scripts\activate
```

Then run any of these:

### Run EDA (Exploratory Data Analysis)
```
python -m scripts.run_eda
```
Prints fraud statistics and saves 4 charts to `outputs\eda_charts\`

### Train the Model
```
python -m scripts.run_training
```
Trains the Random Forest model, saves it to `models\`, saves metrics to `outputs\metrics.json`

### Launch the Web App
```
streamlit run app/app.py
```
Opens in browser at http://localhost:8501

### Try the Demo
1. Launch the app, go to **Predict** → **Batch (CSV)**
2. Upload `data\demo_sample.csv` (50 rows: 40 normal + 10 fraud)
3. See the scored results with fraud rows highlighted in red

If `demo_sample.csv` is missing, regenerate it:
```
python -c "import csv; f=open('data/PS_20174392719_1491204439457_log.csv'); r=csv.reader(f); h=next(r); fr=[]; nr=[];
for row in r:
    if row[9]=='1' and len(fr)<10: fr.append(row)
    elif row[9]=='0' and len(nr)<40: nr.append(row)
    if len(fr)>=10 and len(nr)>=40: break
w=csv.writer(open('data/demo_sample.csv','w',newline='')); w.writerow(h); w.writerows(nr+fr)"
```

### Run Tests
```
python -m pytest tests/ -v
```

---

## Troubleshooting

**"python is not recognized"**
→ Python wasn't added to PATH. Reinstall and check "Add to PATH".

**"java is not recognized" or Spark errors about Java**
→ Java not installed or JAVA_HOME not set. Reinstall Java from Adoptium and check "Set JAVA_HOME".

**"No module named pyspark"**
→ Virtual environment not activated. Run `venv\Scripts\activate` first.

**ModuleNotFoundError: No module named 'distutils'**
→ Run `pip install setuptools` inside the activated venv.

**Spark throws "Could not find or load main class"**
→ Usually a Java version mismatch. PySpark 3.5 works best with Java 11 or 17. Do NOT use Java 8 or Java 21+.

**`streamlit run` crashes with `No module named 'pyspark'` even though `pip list` shows it installed**
→ The venv's console scripts have hardcoded paths. This happens if the project folder was renamed or copied after the venv was created. Fix by rebuilding the venv in place:
```
deactivate
rmdir /s /q venv
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```
Quick workaround without rebuilding: `venv\Scripts\python.exe -m streamlit run app/app.py`
