import csv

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

# The code below defines the main function

def main():
    verify_data()

# Running the full code

main()