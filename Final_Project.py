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

def untreated_polynomial_regression (untreated_conc, untreated_rate):
    #Prepare the untreated data
    untreated_c = np.array(untreated_conc).reshape(-1, 1)
    untreated_r = np.array(untreated_rate)

    #Train the model
    poly = PolynomialFeatures(degree=2, include_bias = False)
    untreated_c_poly = poly.fit_transform(untreated_c) # the untreated concentrations become squared

    #Fit the linear regression model on the new (transformed) features
    model = LinearRegression()
    model.fit(untreated_c_poly,untreated_r)

    #Make predictions and evaluate the model with the r^2 value
    predicted_rate = model.predict(untreated_c_poly)
    r2 = model.score(untreated_c_poly, untreated_r)
    print("The R-squared value for the untreated data is: ", r2)

    #Will allow to draw a smooth curve across the concentration range instead of straight line segments connecting scattered data points
    untreated_c_smooth = np.linspace(untreated_c.min(), untreated_c.max(), 100).reshape(-1,1)
    untreated_c_smooth_poly = poly.transform(untreated_c_smooth)
    untreated_r_smooth = model.predict(untreated_c_smooth_poly)

    return untreated_c, untreated_r, untreated_c_smooth, untreated_r_smooth

def untreated_data_plot (untreated_c, untreated_r, untreated_c_smooth, untreated_r_smooth):
    plt.scatter(untreated_c, untreated_r, color='pink', label='Untreated')
    plt.plot(untreated_c_smooth, untreated_r_smooth, color='blue', label = 'Rate of Reaction as a Function of Concentration of Substrate Untreated with Puromycin')
    plt.xlabel("Concentrations (ppm)")
    plt.ylabel("Rate (counts/min^2)")
    plt.legend()
    plt.show()

# The code below defines the main function

def main():
    verify_data()
    untreated_conc,untreated_rate,treated_conc,treated_rate = process_data('enzyme_data.csv')

    untreated_polynomial_regression(untreated_conc, untreated_rate)
    untreated_c, untreated_r, untreated_c_smooth, untreated_r_smooth = (untreated_polynomial_regression(untreated_conc, untreated_rate))

# Running the full code

main()
