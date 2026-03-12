import mlflow.sklearn
from sklearn.datasets import load_breast_cancer

mlflow.set_tracking_uri("http://127.0.0.1:5000")

run_id = "c686b5de36b2470783a7af9746ef16a9"

model_uri = f"runs:/{run_id}/model"
print(f"Pobieranie modelu z MLflow (URI: {model_uri})...")
loaded_model = mlflow.sklearn.load_model(model_uri)


data = load_breast_cancer()
X_sample = data.data[:5]
y_true = data.target[:5]

predictions = loaded_model.predict(X_sample)

print("-" * 40)
print(f"Rzeczywiste klasy:  {y_true}")
print(f"Przewidywane klasy: {predictions}")
print("-" * 40)
print("Zadanie 5 zakończone.")