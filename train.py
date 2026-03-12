import mlflow
import mlflow.sklearn
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("Lab02_Zadanie2")

data = load_breast_cancer()
X = data.data
y = data.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

max_depth = 3

with mlflow.start_run():
    print(f"Trenowanie modelu dla max_depth={max_depth}...")

    #Inicjalizacja modelu
    model = RandomForestClassifier(max_depth=max_depth, random_state=42)

    #Trenowanie modelu
    model.fit(X_train, y_train)

    #Predykcje
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    mlflow.log_param("max_depth", max_depth)
    mlflow.log_metric("accuracy", acc)

    mlflow.sklearn.log_model(model, "model")

print("Zadanie 2 zakończone!.")