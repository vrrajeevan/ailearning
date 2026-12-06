import os

import sys


parent = os.path.dirname(os.path.dirname(__file__))
sys.path.append(parent)

from datavalidator import DataValidator as dv

dv1=dv()
print("is valid email: "+str(dv1.validateemail("rajeevan@gmail.com")) )  
print(sys.path)  # List of folders Python checks

print("Current Working Directory:", os.getcwd())    

if(os.path.exists( "data/sales.csv")):
    print("File 'data' exists.")
else:
    print("File 'data' does not exist.")

with open("data/sales.csv", "r") as file:
    content = file.read()
    print("File Content:")
    print(content)