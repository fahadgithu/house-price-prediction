Project Title: House Price Prediction App

Overview:
This project predicts house prices based on the size (area), number of bedrooms, bathrooms, and the age of the house.
It uses a Linear Regression Machine Learning model to learn from data and make predictions.

Technologies Used:
- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

Files in this project:
1. house_app.py  -> Main application file (menu to train and predict)
2. HousePrice.csv  -> Training dataset
3. model.pkl  -> Saved trained model file
4. features.json  -> Stores feature information
5. actual_vs_predicted.png  -> Graph comparing actual vs predicted prices
6. new_houses.csv  -> Input file for testing multiple new houses
7. new_houses_with_predictions.csv  -> Output file showing predicted prices in ₹ format

How to Run:
1. Make sure all the above files are in the same folder.
2. Open Command Prompt or VS Code Terminal in that folder.
3. Install dependencies (only once):
   pip install numpy pandas matplotlib scikit-learn
4. Run the app:
   python house_app.py
5. Use the menu options:
   1 -> Train the model using HousePrice.csv
   2 -> Predict price of one house interactively
   3 -> Predict prices for multiple houses from CSV
   4 -> Exit the app

Example Result:
Predicted Price: ₹10,12,749

Project Workflow:
1. Load data from HousePrice.csv
2. Train Linear Regression model
3. Evaluate model performance using MSE and R²
4. Save model and plot results
5. Predict house prices based on user input or CSV file
6. Display price in Indian rupee format

Author:
Fahad Najeeb
