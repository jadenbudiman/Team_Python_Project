import csv
import matplotlib.pyplot as plt

import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import seaborn as sns
import pandas as pd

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

    # 1- Preparing the data: Convert lists to NumPy arrays
    untreated_x = np.array(untreated_concentration)
    untreated_y = np.array(untreated_reaction)
    treated_x = np.array(treated_concentration)
    treated_y = np.array(treated_reaction)

    # 2- Preparing X for Scikit-learn: Reshape X to a two-dimensional array
    untreated_x = untreated_x.reshape(-1, 1)
    treated_x = treated_x.reshape(-1, 1)

    # 3- Create the model: Initialize the LinearRegression
    untreated_model = LinearRegression()
    treated_model = LinearRegression()

    # 4- Training the Model and Evaluating R² Score
    untreated_model.fit(untreated_x, untreated_y)
    untreated_r2 = untreated_model.score(untreated_x, untreated_y)
    print(f"R-squared: {untreated_r2:.3f}")

    treated_model.fit(treated_x, treated_y)
    treated_r2 = treated_model.score(treated_x, treated_y)
    print(f"R-squared: {treated_r2:.3f}")

    # 5- Making Predictions: Predict values for the original X data
    untreated_y_predict = untreated_model.predict(untreated_x)
    treated_y_predicted = treated_model.predict(treated_x)

    # 6- Visualizing the Regression Model: Plot scatter points and regression lines
    plt.scatter(untreated_concentration, untreated_reaction, color='blue', label='Untreated Data')
    plt.plot(untreated_concentration, untreated_y_predict, color='blue', label='Untreated Linear Fit')

    plt.scatter(treated_concentration, treated_reaction, color='red', label='Treated Data')
    plt.plot(treated_concentration, treated_y_predicted, color='red', label='Treated Linear Fit')

    # Plot labels, title, legend, and display the graph
    plt.title("Enzyme Reaction Rate (counts/min²) vs. Substrate Concentration (ppm)")
    plt.xlabel("Substrate Concentration (ppm)")
    plt.ylabel("Enzyme Reaction Rate (counts/min²)")
    plt.legend()
    plt.grid(True)
    plt.show()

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

    # Make predictions and evaluate the model with the r^2 value
    predicted_rate = model.predict(untreated_c_poly)
    r2 = model.score(untreated_c_poly, untreated_r)
    print("The R-squared value for the untreated data is: ", r2)

    # Will allow to draw a smooth curve across the concentration range instead of straight line segments connecting scattered data points
    untreated_c_smooth = np.linspace(untreated_c.min(), untreated_c.max(), 100).reshape(-1, 1)
    untreated_c_smooth_poly = poly.transform(untreated_c_smooth)
    untreated_r_smooth = model.predict(untreated_c_smooth_poly)

    return untreated_c, untreated_r, untreated_c_smooth, untreated_r_smooth

def untreated_data_plot (untreated_c, untreated_r, untreated_c_smooth, untreated_r_smooth):
    plt.scatter(untreated_c, untreated_r, color='pink', label='Untreated')
    plt.plot(untreated_c_smooth, untreated_r_smooth, color='blue', label="Polynomial Regression of the Untreated Data")
    plt.title("Rate of Reaction as a Function of Concentration of Substrate Untreated with Puromycin")
    plt.xlabel("Enzyme Concentration (ppm)")
    plt.ylabel("Rate of reaction (counts/min^2)")
    plt.legend()
    plt.show()

def treated_polynomial_regression (treated_conc, treated_rate):
    #Prepare the treated data
    treated_c = np.array(treated_conc).reshape(-1, 1)
    treated_r = np.array(treated_rate)

    #Train the model
    poly = PolynomialFeatures(degree=2, include_bias = False)
    treated_c_poly = poly.fit_transform(treated_c) # the treated concentrations become squared

    #Fit the linear regression model on the new (transformed) features
    model = LinearRegression()
    model.fit(treated_c_poly,treated_r)

    # Make predictions and evaluate the model with the r^2 value
    predicted_rate = model.predict(treated_c_poly)
    r2 = model.score(treated_c_poly, treated_r)
    print("The R-squared value for the treated data is: ", r2)

    # Will allow to draw a smooth curve across the concentration range instead of straight line segments connecting scattered data points
    treated_c_smooth = np.linspace(treated_c.min(), treated_c.max(), 100).reshape(-1, 1)
    treated_c_smooth_poly = poly.transform(treated_c_smooth)
    treated_r_smooth = model.predict(treated_c_smooth_poly)

    return treated_c, treated_r, treated_c_smooth, treated_r_smooth

def treated_data_plot (treated_c, treated_r, treated_c_smooth, treated_r_smooth):
    plt.scatter(treated_c, treated_r, color='pink', label='Treated')
    plt.plot(treated_c_smooth, treated_r_smooth, color='blue', label = 'Polynomial Regression of the Untreated Data')
    plt.title("Rate of Reaction as a Function of Concentration of Substrate Treated with Puromycin")
    plt.xlabel("Enzyme Concentration (ppm)")
    plt.ylabel("Rate (counts/min^2)")
    plt.legend()
    plt.show()

def combined_polynomial_regression_plot(untreated_conc, untreated_rate, treated_conc, treated_rate):
    plt.figure(figsize=(8, 6))

    #Prepare the untreated and treated data
    untreated_c = np.array(untreated_conc).reshape(-1,1)
    untreated_r = np.array(untreated_rate)

    treated_c = np.array(treated_conc).reshape(-1, 1)
    treated_r = np.array(treated_rate)

    #Train the model
    untreated_poly = PolynomialFeatures(degree=2, include_bias=False)
    untreated_c_poly = untreated_poly.fit_transform(untreated_c)
    untreated_model = LinearRegression()
    untreated_model.fit(untreated_c_poly, untreated_r)

    treated_poly = PolynomialFeatures(degree=2, include_bias=False)
    treated_c_poly = treated_poly.fit_transform(treated_c)
    treated_model = LinearRegression()
    treated_model.fit(treated_c_poly, treated_r)

    #R squared values for both sets of data
    r_squared = untreated_model.score(untreated_c_poly, untreated_r)
    print(f"The R-squared value for the untreated data is: {r_squared:.3f} ")
    r_2 = treated_model.score(treated_c_poly, treated_r)
    print(f"The R-squared value for the treated data is: {r_2:.3f} ")

    #Visualize the curve
    untreated_c_smooth = np.linspace(untreated_c.min(), untreated_c.max(), 100).reshape(-1,1)
    untreated_c_smooth_poly = untreated_poly.transform(untreated_c_smooth)
    untreated_r_smooth = untreated_model.predict(untreated_c_smooth_poly)

    treated_c_smooth = np.linspace(treated_c.min(), treated_c.max(), 100).reshape(-1,1)
    treated_c_smooth_poly = treated_poly.transform(treated_c_smooth)
    treated_r_smooth = treated_model.predict(treated_c_smooth_poly)

    #Adjust label and formatting, and displaying the graph
    plt.scatter(untreated_c, untreated_r, color='blue', label='Untreated Data')
    plt.plot(untreated_c_smooth, untreated_r_smooth, color='blue', label='Untreated Polynomial Fit')

    plt.scatter(treated_c, treated_r, color='red', label='Treated Data')
    plt.plot(treated_c_smooth, treated_r_smooth, color='red', label='Treated Polynomial Fit')

    plt.title("Rate of Reaction as a Function of Concentration of Substrate Treated and Untreated with Puromycin")
    plt.xlabel("Substrate Concentration (ppm)")
    plt.ylabel("Enzyme Reaction Rate (counts/min²)")
    plt.legend()
    plt.grid(True)
    plt.show()

#Line Plot
def line_plot (untreated_c, untreated_r, treated_r, treated_c):
    #Plot untreated experimental data
    plt.plot(untreated_c, untreated_r, marker = 'o', color = 'green', label = "Untreated")

    #Plot treated experimental data
    plt.plot(treated_c, treated_r, marker = 'o', color = 'purple', label = "Treated")

    #Add graph labels, title and formatting
    plt.xlabel("Concentration (ppm)")
    plt.ylabel("Rate of reaction (counts/min^2)")
    plt.grid(True)
    plt.legend()

    #Display the graph
    plt.show()

# Scatter Plot
def scatter_plot(untreated_concentration, untreated_reaction, treated_concentration, treated_reaction):
    plt.figure(figsize=(8, 6))
    plt.scatter(untreated_concentration, untreated_reaction, color='blue', label='Untreated Data')
    plt.scatter(treated_concentration, treated_reaction, color='red', label='Treated Data')
    plt.title("Enzyme Reaction Rate (counts/min²) vs. Substrate Concentration (ppm)")
    plt.xlabel("Substrate Concentration (ppm)")
    plt.ylabel("Enzyme Reaction Rate (counts/min²)")
    plt.legend()
    plt.grid(True)
    plt.show()

def plot_density(filename):
    raw_data = pd.read_csv(filename)
    plt.figure(figsize=(8, 5))

    # Generating the density plot
    sns.kdeplot(data=raw_data, x="rate", hue="state", fill=True)

    # Required plot formatting: descriptive title, labeled axes, and legend
    plt.title("Density Distribution of Enzyme Reaction Rates by Treatment State", fontsize=12)
    plt.xlabel("Reaction Rate (counts/min/min)", fontsize=10)
    plt.ylabel("Probability Density", fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.5)

    # Save the plot for your final report and display it
    plt.tight_layout()
    plt.savefig("enzyme_rate_density_plot.png", dpi=300)
    plt.show()


def main():
    verify_data()
    untreated_conc,untreated_rate,treated_conc,treated_rate = process_data('enzyme_data.csv')
    fit_linear_regression(untreated_conc, untreated_rate, treated_conc, treated_rate)
    scatter_plot(untreated_conc, untreated_rate, treated_conc, treated_rate)
    plot_density('enzyme_data.csv')

    untreated_polynomial_regression(untreated_conc, untreated_rate)
    untreated_c, untreated_r, untreated_c_smooth, untreated_r_smooth = (untreated_polynomial_regression(untreated_conc, untreated_rate))
    untreated_data_plot(untreated_c, untreated_r, untreated_c_smooth, untreated_r_smooth)

    treated_polynomial_regression(treated_conc, treated_rate)
    treated_c, treated_r, treated_c_smooth, treated_r_smooth = (treated_polynomial_regression(treated_conc, treated_rate))
    treated_data_plot(treated_c, treated_r, treated_c_smooth, treated_r_smooth)

    combined_polynomial_regression_plot(untreated_conc, untreated_rate, treated_conc, treated_rate)

    line_plot(untreated_c, untreated_r, treated_c, treated_r)

# Running the full code

main()
