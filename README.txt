# Campus Placement Prediction System

## Language and tools
- Python
- Pandas and NumPy for data handling
- Scikit-learn for preprocessing, Logistic Regression, Random Forest and evaluation
- Streamlit for the interactive web app
- Matplotlib for charts

## Dataset
Download `Placement_Data_Full_Class.csv` from:
https://www.kaggle.com/datasets/benroshan/factors-affecting-campus-placement

Place the CSV in the same folder as `app.py`.

## Run on Windows
1. Install Python 3.10 or newer from https://www.python.org/downloads/
2. Open the project folder.
3. Click the address bar in File Explorer, type `cmd`, and press Enter.
4. Create a virtual environment (recommended):
   `python -m venv venv`
5. Activate it:
   `venv\Scripts\activate`
6. Install libraries:
   `pip install -r requirements.txt`
7. Start the application:
   `python -m streamlit run app.py`
8. A browser tab should open. If not, copy the Local URL shown in Command Prompt (usually http://localhost:8501).

## What the application does
- Loads and cleans the Kaggle CSV.
- Excludes serial number, gender and salary from prediction.
- Uses an 80/20 stratified train/test split.
- Imputes missing values, scales numerical features and one-hot encodes categorical features.
- Trains Logistic Regression and Random Forest.
- Compares accuracy, precision, recall and F1 score.
- Displays placement distribution and a confusion matrix.
- Accepts student details and predicts placement status and estimated probability.

## Important limitation
The dataset has only 215 records. Test metrics may change with a different split and should not be presented as proof of real-world hiring performance. The app is an educational prototype, not a hiring decision tool.
