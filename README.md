# Laboratorium 02 - MLflow: Wersjonowanie modelu i logowanie hiperparametrów

Repozytorium zawiera rozwiązanie zadań z Laboratorium 2


## Wpływ parametru max_depth

**Do czego służy `max_depth`?**
Parametr ten określa, jak głęboko może rozrastać się pojedyncze drzewo decyzyjne. Mniejsze wartości tworzą prostsze modele, które mogą nie wyłapać wszystkich wzorców (underfitting). Większe wartości pozwalają modelowi uczyć się bardzo skomplikowanych zależności, ale niosą ryzyko "nauczenia się danych na pamięć" i słabego radzenia sobie z nowymi danymi.

**Dlaczego w moim przypadku zmiana parametru nie wpłynęła na wynik?**
Dla każdej testowanej głębokości (3, 5, 7, 10) model osiągnął identyczną skuteczność. Wydaje mi się, że wynika to z faktu:
1. Zbiór danych o raku piersi (`breast_cancer`) jest stosunkowo "czysty" i liniowo separowalny w wielu wymiarach.
2. Model lasu losowego (`RandomForestClassifier`) składa się domyślnie ze 100 drzew. Już przy głębokości 3 pojedyncze drzewa były w stanie wyodrębnić wystarczająco dużo kluczowych cech.
