import pandas as p 
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# Load and prepare data
data = p.read_csv("diabetes2.csv")
data = data.replace({"Yes":1 ,"No":0 ,"yes":1 ,"no":0})
data = data.dropna()

# Define features and target
x = data[["Glucose","BloodPressure","BMI","Insulin","DiabetesPedigreeFunction"]]
y = data["Outcome"]

# Train-test split
xtrain, xtest, ytrain, ytest = train_test_split(x, y, test_size=0.3, random_state=50)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(xtrain, ytrain)


Glucose = float(input("Enter Glucose : "))
BloodPressure = float(input("Enter BloodPressure : "))
BMI = float(input("Enter BMI : "))
Insulin = float(input("Enter Insulin : "))
DiabetesPedigreeFunction = float(input("Enter DiabetesPedigreeFunction : "))

# Put inputs in correct order and as a DataFrame
user_input = p.DataFrame([[Glucose, BloodPressure, BMI, Insulin, DiabetesPedigreeFunction]],
                         columns=["Glucose","BloodPressure","BMI","Insulin","DiabetesPedigreeFunction"])

# Predict
prediction = model.predict_proba(user_input)
chance_of_no_diabetes = prediction[0][0]
chance_of_diabetes = prediction[0][1]

# Show result
if chance_of_diabetes * 100 >= 50:
    print(f"aap ko sugar ke {chance_of_diabetes*100:.2f}% chances hain")
else:
    print(f"aap ko sugar nhi ho sakti, you are safe 😊")
