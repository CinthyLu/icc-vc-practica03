# ADR-09 · Validación

**Responsable:** Cinthya Ramón · **Cuaderno:** `notebooks/c0_descriptores.ipynb`

| Opción | Accuracy (KNN k = 5, color) | Decisión | Por qué |
|---|---|---|---|
| StratifiedKFold (5) | 0,901 | Rechazada | Una foto real y sus aumentadas pueden caer en entrenamiento y validación a la vez; el modelo acierta por memoria. |
| StratifiedGroupKFold (5) por `archivo_origen` | 0,851 | **Aprobada** | Cada foto y sus copias quedan en el mismo pliegue. |

**Consecuencia:** todas las fases usan `evaluar()` de `src/utils.py`, sobre train + val. Las 18 fotos de test se usan una sola vez, con el modelo final de 3.3.
