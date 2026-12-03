import csv

try:
    file = open('enzyme_data.csv','r')
    reader = csv.reader(file)
    for row in reader:
        print(row)
    file.close()
except FileNotFoundError:
    print("File not found")