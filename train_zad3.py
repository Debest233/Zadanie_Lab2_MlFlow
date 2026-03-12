import mlflow
import mlflow.sklearn
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

mlflow.set_tracking_uri("http://127.0.0.1:5000")

mlflow.set_experiment("Lab02_Zadanie3_Petla")

data = load_breast_cancer()
X = data.data
y = data.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#Definiujemy listę wartości do przetestowania w pętli
depths_to_test = [3, 5, 7, 10]

for depth in depths_to_test:
    with mlflow.start_run():
        print(f"Trenowanie modelu dla max_depth={depth}...")

        model = RandomForestClassifier(max_depth=depth, random_state=42)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)

        mlflow.log_param("max_depth", depth)
        mlflow.log_metric("accuracy", acc)

        mlflow.sklearn.log_model(model, "model")

print("Zadanie 3 zakończone.")