# ADR-08 · Región de los descriptores

**Responsable:** Cinthya Ramón · **Cuaderno:** `notebooks/c0_descriptores.ipynb`

| Opción | Accuracy (KNN k = 5, color) | Decisión | Por qué |
|---|---|---|---|
| Imagen completa | 0,921 | Rechazada | Gana porque mide también la percha y el local donde se tomó cada fruta: aprende el fondo, no la fruta. |
| Dentro de la máscara | 0,851 | **Aprobada** | Describe solo la fruta segmentada en la Entrega 1. |

**Consecuencia:** el resultado depende de la segmentación (Dice 0,656). Hay máscaras invertidas, como la de 094, que marcan la percha; corregirlas es la mejora con más impacto.
