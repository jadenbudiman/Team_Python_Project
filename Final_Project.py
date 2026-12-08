# @ authors: Nada El Ouardi, Jaden Budiman, Celina Akrour
# Learning Integration Assessment, Final Project

import csv
import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import seaborn as sns
import pandas as pd

# [1] DATA HANDLING AND PROCESSING

def read_file():
    '''Read 'enzyme_data_2.csv' into a pandas DataFrame and return it'''
    try:
        return pd.read_csv('enzyme_data_2.csv') 
    except FileNotFoundError:
        print("File not found")

""" The code below processes the data, attributing data to new lists:
untreated_conc: concentration of substrate that is untreated with puromycin
untreated_rate: enzyme reaction rates with substrate that is untreated with puromycin
treated_conc: concentration of substrate that is treated with puromycin
treated_rate: enzyme reaction rates with substrate that is treated with puromycin
All concentrations are given in ppm (parts per million) and all reaction rates, in counts/min² """

def process_data(filename):
    #Parse enzyme CSV data into separate concentration and rate lists by treatment group
    untreated_conc = []
    untreated_rate = []
    treated_conc = []
    treated_rate = []
    try:
        with open(filename,'r') as file:
            reader = csv.reader(file)
            next(reader)
            for row in reader:
                if not row or len(row) < 4: # Check for missing columns and skip them
                    continue
                if row[1].strip() == "" or row[2].strip() == "": # Check for empty cells
                    continue
                if int(row[0]) <= 32:
                    treated_conc.append(float(row[1]))
                    treated_rate.append(float(row[2]))
                else:
                    untreated_conc.append(float(row[1]))
                    untreated_rate.append(float(row[2]))
        return untreated_conc,untreated_rate,treated_conc,treated_rate
    except FileNotFoundError:
        print("File not found")

# [2] DATA MODELING AND REGRESSION TECHNIQUES

# a) Linear Regression

def fit_linear_regression(untreated_concentration, untreated_reaction, treated_concentration, treated_reaction):
    plt.figure(figsize=(8, 6))

    print("Linear Regression")
    
    # 1- Preparing the data: Convert lists to NumPy arrays
    untreated_concentration = np.array(untreated_concentration)
    untreated_reaction = np.array(untreated_reaction)
    treated_concentration = np.array(treated_concentration)
    treated_reaction = np.array(treated_reaction)

    # 2- Preparing X for Scikit-learn: Reshape X to a two-dimensional array
    untreated_concentration = untreated_concentration.reshape(-1, 1)
    treated_concentration = treated_concentration.reshape(-1, 1)

    # 3- Create the model: Initialize the LinearRegression
    untreated_model = LinearRegression()
    treated_model = LinearRegression()

    """ The following part of code calculates the R^2 score for the linear model:
    This score will tell the user what share of the variation of the dependent variable is due to the independent variable

    An R^2 score of 1 represents a perfect fit and the lower the score, the less the variation, in our case, of the reaction 
    rate can be attributed to the substrate concentration change"""

    # 4- Training the Model and Evaluating R² Score
    untreated_model.fit(untreated_concentration, untreated_reaction)
    untreated_r2 = untreated_model.score(untreated_concentration, untreated_reaction)
    print(f"Untreated - Slope: {untreated_model.coef_[0]:.3f}, Intercept: {untreated_model.intercept_:.3f}")
    print(f"Untreated Linear Equation: Reaction Rate = {untreated_model.coef_[0]:.3f} * Concentration + {untreated_model.intercept_:.3f}")
    print(f"The R-squared value for the Linear Regression of the untreated data is: {untreated_r2:.3f}")

    treated_model.fit(treated_concentration, treated_reaction)
    treated_r2 = treated_model.score(treated_concentration, treated_reaction)
    print(f"Treated - Slope: {treated_model.coef_[0]:.3f}, Intercept: {treated_model.intercept_:.3f}")
    print(f"Treated Linear Equation: Reaction Rate = {treated_model.coef_[0]:.3f} * Concentration + {treated_model.intercept_:.3f}")
    print(f"The R-squared value for the Linear Regression of the treated data is: {treated_r2:.3f}")

    """ Make a prediction for 2.5 ppm using the linear model 

        The predictions will allow the user to determine if the 
        model predicts values that align with the theoretical and 
        logical expectations"""
    untreated_pred_25 = untreated_model.predict([[2.5]])
    treated_pred_25 = treated_model.predict([[2.5]])

    print(f"Untreated Linear Prediction at 2.5 ppm: {untreated_pred_25[0]:.3f} counts/min²")
    print(f"Treated Linear Prediction at 2.5 ppm: {treated_pred_25[0]:.3f} counts/min²")

    # Generate predictions for plotting lines
    untreated_reaction_predict = untreated_model.predict(untreated_concentration)
    treated_reaction_predicted = treated_model.predict(treated_concentration)

    # 6- Visualizing the Regression Model: Plot scatter points and regression lines
    plt.scatter(untreated_concentration, untreated_reaction, color='blue', label='Untreated Data')
    plt.plot(untreated_concentration, untreated_reaction_predict, color='blue', label='Untreated Linear Fit')

    plt.scatter(treated_concentration, treated_reaction, color='red', label='Treated Data')
    plt.plot(treated_concentration, treated_reaction_predicted, color='red', label='Treated Linear Fit')

    # Plot labels, title, legend, and display the graph
    plt.title("Enzyme Reaction Rate (counts/min²) vs. Substrate Concentration (ppm)")
    plt.xlabel("Substrate Concentration (ppm)")
    plt.ylabel("Enzyme Reaction Rate (counts/min²)")
    plt.legend()
    plt.grid(True)
    plt.show()

    untreated_result = {
        "group": "untreated",
        "model": "linear",
        "intercept": untreated_model.intercept_,
        "b1": untreated_model.coef_[0],
        "b2": "",
        "r2": untreated_r2,
        "pred_2_5_ppm": untreated_pred_25[0],
    }
    treated_result = {
        "group": "treated",
        "model": "linear",
        "intercept": treated_model.intercept_,
        "b1": treated_model.coef_[0],
        "b2": "",
        "r2": treated_r2,
        "pred_2_5_ppm": treated_pred_25[0],
    }
    return [untreated_result, treated_result]

# b) Polynomial Regression 

def combined_polynomial_regression_plot(untreated_conc, untreated_rate, treated_conc, treated_rate):
    plt.figure(figsize=(12, 10))

    print("Polynomial Regression")
    
    # Prepare the untreated and treated data
    untreated_c = np.array(untreated_conc).reshape(-1,1)
    untreated_r = np.array(untreated_rate)

    treated_c = np.array(treated_conc).reshape(-1, 1)
    treated_r = np.array(treated_rate)

    # Train the model
    untreated_poly = PolynomialFeatures(degree=2, include_bias=False)
    untreated_c_poly = untreated_poly.fit_transform(untreated_c)
    untreated_model = LinearRegression()
    untreated_model.fit(untreated_c_poly, untreated_r)
    print(f"Untreated - Coefficients (b1, b2): {untreated_model.coef_[0]:.3f}, {untreated_model.coef_[1]:.3f}, Intercept (b0): {untreated_model.intercept_:.3f}")
    print(f"Untreated Polynomial Equation: Reaction Rate = {untreated_model.coef_[1]:.3f} * Concentration^2 + {untreated_model.coef_[0]:.3f} * Concentration + {untreated_model.intercept_:.3f}")

    treated_poly = PolynomialFeatures(degree=2, include_bias=False)
    treated_c_poly = treated_poly.fit_transform(treated_c)
    treated_model = LinearRegression()
    treated_model.fit(treated_c_poly, treated_r)
    print(f"Treated - Coefficients (b1, b2): {treated_model.coef_[0]:.3f}, {treated_model.coef_[1]:.3f}, Intercept (b0): {treated_model.intercept_:.3f}")
    print(f"Treated Polynomial Equation: Reaction Rate = {treated_model.coef_[1]:.3f} * Concentration^2 + {treated_model.coef_[0]:.3f} * Concentration + {treated_model.intercept_:.3f}")

    """ The following part of code calculates the R^2 score for the polynomial model:
    This score will tell the user what share of the variation of the dependent variable is due to the independent variable

    An R^2 score of 1 represents a perfect fit and the lower the score, the less the variation, in our case, of the reaction 
    rate can be attributed to the substrate concentration change"""

    # R squared values for both sets of data
    r_squared = untreated_model.score(untreated_c_poly, untreated_r)
    print(f"The R-squared value for the Polynomial Regression of the untreated data is: {r_squared:.3f} ")
    r_2 = treated_model.score(treated_c_poly, treated_r)
    print(f"The R-squared value for the Polynomial Regression of the treated data is: {r_2:.3f} ")

    """ Make a prediction for 2.5 ppm using the polynomial model 

        The predictions will allow the user to determine if the 
        model predicts values that align with the theoretical and 
        logical expectations """
    new_conc = np.array([[2.5]])
    untreated_poly_pred_25 = untreated_model.predict(untreated_poly.transform(new_conc))
    treated_poly_pred_25 = treated_model.predict(treated_poly.transform(new_conc))
    
    print(f"Untreated Polynomial Prediction at 2.5 ppm: {untreated_poly_pred_25[0]:.3f} counts/min²")
    print(f"Treated Polynomial Prediction at 2.5 ppm: {treated_poly_pred_25[0]:.3f} counts/min²")

    # Visualize the curve
    untreated_c_smooth = np.linspace(untreated_c.min(), untreated_c.max(), 100).reshape(-1,1)
    untreated_c_smooth_poly = untreated_poly.transform(untreated_c_smooth)
    untreated_r_smooth = untreated_model.predict(untreated_c_smooth_poly)

    treated_c_smooth = np.linspace(treated_c.min(), treated_c.max(), 100).reshape(-1,1)
    treated_c_smooth_poly = treated_poly.transform(treated_c_smooth)
    treated_r_smooth = treated_model.predict(treated_c_smooth_poly)

    # Adjust label and formatting, and displaying the graph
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

    untreated_result = {
        "group": "untreated",
        "model": "polynomial",
        "intercept": untreated_model.intercept_,
        "b1": untreated_model.coef_[0],
        "b2": untreated_model.coef_[1],
        "r2": r_squared,
        "pred_2_5_ppm": untreated_poly_pred_25[0],
    }
    treated_result = {
        "group": "treated",
        "model": "polynomial",
        "intercept": treated_model.intercept_,
        "b1": treated_model.coef_[0],
        "b2": treated_model.coef_[1],
        "r2": r_2,
        "pred_2_5_ppm": treated_poly_pred_25[0],
    }
    return [untreated_result, treated_result]

# c) Line Plot

def line_plot (untreated_c, untreated_r, treated_c, treated_r):
    # Plot untreated experimental data
    plt.plot(untreated_c, untreated_r, marker = 'o', color = 'blue', label = "Untreated")

    # Plot treated experimental data
    plt.plot(treated_c, treated_r, marker = 'o', color = 'red', label = "Treated")

    # Add graph labels, title and formatting
    plt.title("Rate of Reaction as a Function of Substrate Concentration")
    plt.xlabel("Concentration (ppm)")
    plt.ylabel("Rate of reaction (counts/min^2)")
    plt.grid(True)
    plt.legend()

    # Display the graph
    plt.show()

# d) Scatter Plot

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

# e) Density plot

def plot_density():
    '''Generate a density plot of reaction rates grouped by treatment state.'''
    # Reading the file
    raw_data = read_file()
    plt.figure(figsize=(8, 5))

    # Generating the density plot
    sns.kdeplot(data=raw_data, x="rate", hue="state", fill=True)

    # Required plot formatting: descriptive title, labeled axes, and legend
    plt.title("Density Distribution of Enzyme Reaction Rates by Treatment State", fontsize=12)
    plt.xlabel("Reaction Rate (counts/min/min)", fontsize=10)
    plt.ylabel("Probability Density", fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.5)

    # Saving and displaying plot
    plt.tight_layout()
    plt.savefig("enzyme_rate_density_plot.png", dpi=300)
    plt.show()

# [3] SAVE OUTPUT DATA

def save_results(results, filename="regression_summary.csv"):
    """Save regression summary results to a CSV file using Python text I/O."""
    header = "group,model,intercept,b1,b2,r2,pred_at_1_7_ppm\n"
    with open(filename, "w") as file:
        file.write(header)
        for row in results:
            line = (
                f"{row['group']},{row['model']},{row['intercept']:.4f},"
                f"{row['b1']:.4f},{row['b2']},{row['r2']:.4f},"
                f"{row['pred_2_5_ppm']:.4f}\n"
            )
            file.write(line)

# [4] MAIN FUNCTION

"""The main function calls the previously coded functions in a logical order 
   and in the order of preferred appearance:

    1. Verifies that ``enzyme_data_2.csv`` can be read and prints its rows
    2. Loads and splits concentration and reaction rate data into treated and
       untreated groups via ``process_data``
    3. Fits and plots linear and polynomial regressions for both groups
       printing model coefficients and R² scores
    4. Displays scatter, line, and density plots comparing the groups
    5. Saves the data in a CSV file titled 'regression_summary.csv'
    """

def main():

    # Attributing data from the CSV file to lists in the code
    untreated_conc,untreated_rate,treated_conc,treated_rate = process_data('enzyme_data_2.csv')
    print(" ")

    # Plotting graphs
    results = []
    results.extend(fit_linear_regression(untreated_conc, untreated_rate, treated_conc, treated_rate))
    print(" ")
    results.extend(combined_polynomial_regression_plot(untreated_conc, untreated_rate, treated_conc, treated_rate))
    scatter_plot(untreated_conc, untreated_rate, treated_conc, treated_rate)
    line_plot(untreated_conc, untreated_rate, treated_conc, treated_rate)
    plot_density()
    save_results(results)

# Running the full code

main()
