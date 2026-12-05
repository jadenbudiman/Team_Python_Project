import csv
import matplotlib.pyplot as plt

import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# The code below ensures that the file is detectable and readable.

def verify_data():
    try:
        file = open('enzyme_data.csv','r')
        reader = csv.reader(file)
        for row in reader:
            print(row)
        file.close()
    except FileNotFoundError:
        print("File not found")

# The code below processes the data, attributing data to new lists

def process_data(filename):
    untreated_conc = []
    untreated_rate = []
    treated_conc = []
    treated_rate = []

    with open(filename,'r') as file:
        reader = csv.reader(file)
        next(reader)
        for row in reader:
            if not row or len(row) < 4: # Check for missing columns and skip them
               continue
            if row[1].strip() == "" or row[2].strip() == "": # Check for empty cells
               continue
            if int(row[0]) <= 12:
                treated_conc.append(float(row[1]))
                treated_rate.append(float(row[2]))
            else:
                untreated_conc.append(float(row[1]))
                untreated_rate.append(float(row[2]))
    return untreated_conc,untreated_rate,treated_conc,treated_rate

def fit_linear_regression(untreated_concentration, untreated_reaction, treated_concentration, treated_reaction):
    plt.figure(figsize=(8, 6))

    # Untreated data Linear Regression Workflow
    if len(untreated_concentration) > 0:
        
        # 1- Preparing the data: Convert lists to NumPy arrays
        untreated_x = np.array(untreated_concentration)
        untreated_y = np.array(untreated_reaction)
        
        # 2- Preparing X for Scikit-learn: Reshape X to a two-dimensional array (-1 rows, 1 column)
        untreated_x = untreated_x.reshape(-1, 1)
        
        # 3- Create the model: Initialize the LinearRegression
        untreated_model = LinearRegression()

        # 4- Training the Model: Train using the fit() method
        untreated_model.fit(untreated_x, untreated_y)

        # 5- Making Predictions: Predict values for the original X data
        treated_y_predicted = treated_model.predict(treated_x)

        # 6- Visualizing the Regression Model: Plot actual scatter points and the regression line
        plt.scatter(treated_concentration, treated_reaction, color='red', label='Treated Data', s=50)
        plt.plot(treated_concentration, treated_y_predicted, color='red', label='Treated Linear Fit')

        # Plot labels, title, legend, and display the graph
        plt.title("Enzyme Reaction Rate (counts/min²) vs. Substrate Concentration (ppm)")
        plt.xlabel("Substrate Concentration (ppm)")
        plt.ylabel("Enzyme Reaction Rate (counts/min²)")
        plt.legend()
        plt.grid(True)
        plt.show()

def main():
    verify_data()
    untreated_conc, untreated_rate, treated_conc, treated_rate = process_data('enzyme_data.csv')
    fit_linear_regression(untreated_conc, untreated_rate, treated_conc, treated_rate)


# Running the full code
main()
        
        