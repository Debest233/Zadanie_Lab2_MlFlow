import mlflow

mlflow.set_tracking_uri("http://127.0.0.1:5000")

experiment_name = "Lab02_Zadanie3_Petla"
experiment = mlflow.get_experiment_by_name(experiment_name)

if experiment is None:
    print(f"Nie znaleziono eksperymentu o nazwie: {experiment_name}")
else:
    print(f"Znaleziono eksperyment: {experiment.name} (ID: {experiment.experiment_id})")
    print("-" * 60)

    runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])

    print("Zarejestrowane wersje modeli (Run'y) w MLflow:")
    # 4. Iterujemy przez wyniki i wyświetlamy najważniejsze informacje
    for index, row in runs.iterrows():
        run_id = row['run_id']
        acc = row.get('metrics.accuracy', 'Brak')
        depth = row.get('params.max_depth', 'Brak')

        print(f"Wersja (Run ID): {run_id} | max_depth: {depth} | accuracy: {acc:.4f}")

    print("-" * 60)