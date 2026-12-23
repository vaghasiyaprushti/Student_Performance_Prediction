




import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score



np.random.seed(42)

data_size = 500

study_hours = np.random.uniform(1, 10, data_size)

attendance = np.random.uniform(40, 100, data_size)

previous_marks = np.random.uniform(30, 95, data_size)

assignments = np.random.randint(1, 11, data_size)

# Generate sample student marks
marks = (
    study_hours * 5
    + attendance * 0.25
    + previous_marks * 0.35
    + assignments * 1.2
    + np.random.normal(0, 5, data_size)
)

marks = np.clip(marks, 0, 100)

# Create DataFrame

df = pd.DataFrame({
    "Study_Hours": study_hours,
    "Attendance": attendance,
    "Previous_Marks": previous_marks,
    "Assignments": assignments,
    "Final_Marks": marks
})

# Save Dataset

df.to_csv("student_data.csv", index=False)

print("\nDataset Created Successfully!")

print("\nFirst 5 Records:")
print(df.head())




X = df[
    [
        "Study_Hours",
        "Attendance",
        "Previous_Marks",
        "Assignments"
    ]
]

y = df["Final_Marks"]




X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)




model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

print("\nMachine Learning Model Trained Successfully!")




predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)

r2 = r2_score(y_test, predictions)

print("\n========== MODEL PERFORMANCE ==========")

print("Mean Absolute Error:", round(mae, 2))

print("R2 Score:", round(r2, 2))




print("\n========== STUDENT PERFORMANCE PREDICTION ==========")

hours = float(input("Enter Study Hours: "))

att = float(input("Enter Attendance Percentage: "))

previous = float(input("Enter Previous Marks: "))

assignment = int(input("Enter Completed Assignments (1-10): "))

new_student = pd.DataFrame(
    [[hours, att, previous, assignment]],
    columns=[
        "Study_Hours",
        "Attendance",
        "Previous_Marks",
        "Assignments"
    ]
)

predicted_marks = model.predict(new_student)[0]

predicted_marks = np.clip(predicted_marks, 0, 100)

print("\n========== PREDICTION RESULT ==========")

print("Predicted Student Marks:", round(predicted_marks, 2))

if predicted_marks >= 75:
    print("Performance: Excellent")

elif predicted_marks >= 60:
    print("Performance: Good")

elif predicted_marks >= 40:
    print("Performance: Average")

else:
    print("Performance: Needs Improvement")




plt.figure(figsize=(8, 5))

plt.scatter(
    y_test,
    predictions,
    alpha=0.7
)

plt.xlabel("Actual Marks")

plt.ylabel("Predicted Marks")

plt.title("Actual vs Predicted Student Performance")

plt.grid(True)

plt.savefig("performance_graph.png")

plt.show()


print("\nProject Completed Successfully!")