# Spike de descriptores y clasificación clásica

## Contexto

Esta fase convierte cada imagen del dataset en un vector de descriptores y busca el clasificador clásico con mejor accuracy para reconocer banano, mango y manzana. Se parte del pipeline de la Entrega 1 y se siguen las secciones 3.1, 3.2 y 3.3 del cuaderno de la unidad.

| Entrada | Valor |
| --- | --- |
| Imágenes | 300 en `02_estandarizada` (512 × 512), 100 por fruta |
| Máscaras | 300 en `04_mascaras` (Otsu en b\* + elipse 7×7 + componentes, Dice 0,656) |
| Reales / aumentadas | 116 / 184 (las aumentadas salen solo de train) |
| Split | train 266 (82 reales + 184 aumentadas), val 16, test 18 |
| Etiqueta | columna `fruta` de `anotaciones.csv` |

Referencia del cuaderno del docente (Grocery, 8 clases): KNN escalado con solo color 0,81; SVM con las 431 características 0,82; KNN con SelectKBest k = 60 llega a 0,863. La meta es reproducir ese recorrido con nuestras fotos y superar la mejor familia sola.

| Familia | Descriptor | Dimensión | Qué mide |
| --- | --- | --- | --- |
| Color | histograma HSV 18 × 4 | 72 | tono y saturación de la fruta |
| Textura | LBP P8R1 + P16R2 | 28 | patrón de la cáscara |
| Forma global | HOG 64 × 64, celda 16 | 324 | bordes y orientación |
| Forma de contorno | momentos de Hu (log) | 7 | silueta invariante a escala y rotación |
| Contorno (U4) | descriptores de Fourier, 16 coeficientes normalizados | 16 | curvatura del borde de la máscara |

Total: 447 características por imagen.

## Reglas comunes

Todos usan la misma tabla de descriptores, la misma validación y las mismas métricas, para que los números de cada fase se puedan comparar en una sola tabla final.

| Regla | Valor | Por qué |
| --- | --- | --- |
| Tabla única | `resultados/descriptores.csv`: 300 filas, 447 columnas + id, fruta, split, archivo\_origen | se extrae una vez y nadie repite el cálculo |
| Región | descriptores dentro de la máscara; HOG sobre el recorte de la fruta | el fondo de la percha no debe decidir la clase |
| Validación | `StratifiedGroupKFold(5)` agrupando por `archivo_origen`, sobre train + val | una foto real y sus aumentadas nunca quedan en entrenamiento y validación a la vez; sin esto el accuracy sale inflado |
| Test | las 18 fotos reales de test, una sola vez, solo con el modelo final | es la única medida honesta de fotos nunca vistas |
| Métricas | accuracy (la del docente) y F1 macro | mango tiene más fotos reales; F1 macro muestra si se descuida banano o manzana |
| Escalado | siempre dentro de un `Pipeline` | el escalador aprende solo de los pliegues de entrenamiento |
| Semilla | 42 | resultados repetibles |
| Desempate | si dos opciones difieren en menos de 0,02, se elige la más simple | misma regla del spike anterior: menos cómputo y más fácil de explicar |
| Línea base | KNN k = 5 con StandardScaler y solo color | es el 0,81 del cuaderno; todo experimento se compara contra ella |

## Imágenes de ejemplo

Los cuatro integrantes muestran sus pasos sobre las mismas 4 fotos reales: una sencilla por fruta y un caso difícil. Así las figuras de todas las fases se pueden comparar.

| id | Archivo | Fruta | Por qué se eligió |
| --- | --- | --- | --- |
| 009 | `banano_madura_S_2026-11-10_004.jpg` | banano | solo banano, 1 región, buena luz |
| 072 | `mango_madura_D_2026-11-10_036.jpg` | mango | solo mango, 1 región, buena luz |
| 094 | `manzana_fresca_C_2026-11-08_008.jpg` | manzana | solo manzana, 1 región, buena luz |
| 114 | `manzanaverde_fresca_S_2026-11-17_002.jpg` | manzana | caso difícil: manzana verde, 4 regiones; prueba si el color la confunde con mango o banano |

Las cuatro están en train, tienen calidad «conservar» y su máscara está en `04_mascaras/mascara_<id>.png`. Con ellas se muestra qué devuelve cada descriptor (histograma HSV, imagen HOG, histograma LBP, Hu, contorno de Fourier) y la distancia entre sus vectores. Los modelos de 3.2 y 3.3 se entrenan con la tabla de descriptores, porque con 4 vectores no se puede validar ni ajustar un clasificador.

## Fases y reparto

El Hito 0 deja lista la tabla de descriptores; después 3.1, 3.2a y 3.2b corren en paralelo, y 3.3 parte del mejor modelo de 3.2. Cada persona cierra su fase con su tabla, sus figuras, su ADR y sus conclusiones.

```mermaid
flowchart LR
    H0["Hito 0 · Descriptores<br/>Cinthya"] --> F31["3.1 Exploración y reducción<br/>Sebastián"]
    H0 --> F32a["3.2a KNN y SVM<br/>Daniel"]
    H0 --> F32b["3.2b Árbol, bosque, Bayes, MLP<br/>Fernando"]
    F31 --> F33["3.3 Selección y mezcla<br/>Cinthya"]
    F32a --> F33
    F32b --> F33
```

### Hito 0 — Extracción de descriptores (Cinthya)

1. Función `extraer(img, mascara)` en `src/utils.py` que devuelve las 447 características.
2. Recorrer las 300 imágenes y guardar `resultados/descriptores.csv`.
3. Función `evaluar(modelo, X, y, grupos)` con la validación por grupos, para que todos midan igual.
4. Calcular la línea base (KNN k = 5, StandardScaler, solo color).

### Fase 3.1 — Análisis exploratorio y reducción (Sebastián)

Pregunta: ¿qué familia separa mejor las tres frutas y cuánta información es redundante?

1. Tamaño y rango de cada familia (boxplot por familia sin escalar) para mostrar por qué hace falta escalar.
2. ANOVA F por característica y mediana de F por familia (como el cuaderno).
3. Correlación de Pearson dentro de HOG y entre familias (mapa de calor) para medir redundancia.
4. PCA: varianza explicada acumulada; número de componentes para 90 % y 95 %; dispersión 2D coloreada por fruta.
5. LDA: proyección a 2 componentes (con 3 clases LDA da como máximo 2) y dispersión 2D.
6. KNN k = 5 sobre: 447 escaladas, PCA 90 %, PCA 95 %, LDA 2D. Tabla con accuracy y F1 macro.

| Configuración | Componentes | Supervisada |
| --- | --- | --- |
| Sin reducción | 447 | — |
| PCA 90 % | según varianza | no |
| PCA 95 % | según varianza | no |
| LDA | 2 | sí |

### Fase 3.2a — Modelos de distancia y margen: KNN y SVM (Daniel)

Pregunta: ¿cuánto cambia el resultado con el escalado y dónde está el óptimo de los hiperparámetros?

1. Tres variantes de escalado: ninguno, MinMaxScaler (0 a 1) y StandardScaler (media 0, desviación 1).
2. KNN: mapa de calor k × pesos para cada escalado.
3. SVM RBF: mapa de calor C × gamma para cada escalado; SVM lineal con C.
4. Señalar en los mapas de calor las zonas de sobreajuste (C alto, gamma alto) y de subajuste (k alto, C bajo).

| Modelo | Parámetros | Valores |
| --- | --- | --- |
| KNN | k × weights | {1, 3, 5, 7, 9, 11} × {uniform, distance} |
| SVM RBF | C × gamma | {0,1, 1, 10, 100} × {scale, 0,001, 0,01, 0,1} |
| SVM lineal | C | {0,01, 0,1, 1, 10} |
| Escalado | — | ninguno, MinMax, Standard |

### Fase 3.2b — Árboles, bosques, Bayes y red neuronal estándar (Fernando)

Pregunta: ¿un modelo que no depende de distancias supera a KNN y SVM con estos descriptores?

1. Árbol de decisión: mapa de calor max\_depth × min\_samples\_leaf; dibujar el árbol ganador (explica qué característica decide primero).
2. Random Forest: mapa de calor n\_estimators × max\_depth; importancia de características por familia.
3. Naive Bayes gaussiano: var\_smoothing.
4. Red neuronal estándar (MLPClassifier): capas ocultas × alpha; curva de pérdida.
5. Probar con y sin StandardScaler: se espera que árboles y bosque no cambien y que MLP y Bayes sí.

| Modelo | Parámetros | Valores |
| --- | --- | --- |
| Decision Tree | max\_depth × min\_samples\_leaf | {3, 5, 10, None} × {1, 5, 10} |
| Random Forest | n\_estimators × max\_depth | {50, 100, 300} × {5, 10, None} |
| Gaussian NB | var\_smoothing | {1e-9, 1e-6, 1e-3} |
| MLP | hidden\_layer\_sizes × alpha | {(64), (128), (128, 64)} × {1e-4, 1e-2} |

### Fase 3.3 — Selección y mezcla de características (Cinthya)

Pregunta: ¿elegir las mejores características de cada familia y juntarlas supera al mejor modelo de 3.2?

1. Fijar el mejor modelo de 3.2 con sus parámetros (por ejemplo, k fijo en KNN) para que solo cambien las características.
2. SelectKBest (ANOVA F) dentro del Pipeline con k ∈ {10, 20, 40, 60, 100, 200, 447}.
3. Mezcla por familia: las mejores n de cada familia (color, LBP, HOG, Hu, Fourier) con n ∈ {5, 10, 20}.
4. Gráfica de comparación: línea naranja = mejor resultado hasta 3.2; curva = accuracy de cada k y de cada mezcla.
5. Matriz de confusión del ganador con `cross_val_predict` y después sobre las 18 fotos de test.
6. Tabla final de resultados de todo el grupo y conclusión general.

## Decisiones (ADR-08 a ADR-13)

Cada decisión se toma con el número que sale del experimento; la columna de hipótesis es lo que predice la teoría y sirve para comentar si se cumplió.

| ADR | Decisión | Opciones | Criterio | Hipótesis por teoría | Responsable |
| --- | --- | --- | --- | --- | --- |
| ADR-08 | Región donde se calculan los descriptores | imagen completa · dentro de la máscara | accuracy de la línea base | la máscara gana: quita el fondo de la percha | Cinthya |
| ADR-09 | Cómo validar | KFold simple · StratifiedGroupKFold por foto de origen | diferencia entre ambos | el KFold simple sale más alto porque ve copias aumentadas; se usa el de grupos | Cinthya |
| ADR-10 | Reducción de dimensión | ninguna · PCA 90 % · PCA 95 % · LDA | accuracy de KNN k = 5 | LDA separa mejor porque usa la etiqueta; PCA ayuda a HOG porque es redundante | Sebastián |
| ADR-11 | Escalado | ninguno · MinMax · Standard | accuracy por modelo | KNN y SVM necesitan Standard (miden distancias; HOG y Hu tienen rangos distintos); los árboles no cambian | Daniel y Fernando |
| ADR-12 | Modelo ganador | KNN · SVM · árbol · Random Forest · Naive Bayes · MLP | accuracy y F1 macro, luego regla de desempate | SVM o Random Forest; SVM suele ser el más fuerte con descriptores de imagen y pocas muestras | Daniel y Fernando |
| ADR-13 | Características finales | familia sola · SelectKBest k · mezcla por familia | accuracy contra la línea naranja | una mezcla pequeña de color + LBP supera al color solo, como el k = 60 del cuaderno | Cinthya |

Formato de cada ADR en `adr/`: tabla Opción · Resultado · Decisión · Por qué, más una línea de consecuencia. Sin fechas.

## Entregables y conclusiones

Cada fase entrega su cuaderno ejecutado con su .html, sus figuras, su tabla de resultados y su ADR, en una rama propia con PR a main.

| Fase | Responsable | Cuaderno | Figuras | ADR |
| --- | --- | --- | --- | --- |
| Hito 0 | Cinthya | `notebooks/c0_descriptores.ipynb` | ejemplo de cada descriptor sobre una fruta | ADR-08, ADR-09 |
| 3.1 | Sebastián | `notebooks/c1_exploratorio.ipynb` | boxplots, F por familia, correlación, PCA 2D, LDA 2D | ADR-10 |
| 3.2a | Daniel | `notebooks/c2a_knn_svm.ipynb` | mapas de calor KNN y SVM por escalado | ADR-11, ADR-12 |
| 3.2b | Fernando | `notebooks/c2b_arboles_bayes_mlp.ipynb` | mapas de calor árbol y bosque, árbol dibujado, importancias, curva MLP | ADR-11, ADR-12 |
| 3.3 | Cinthya | `notebooks/c3_seleccion_mezcla.ipynb` | curva con línea naranja, matriz de confusión | ADR-13 |

### Tabla final de resultados

| Fase | Modelo | Características | Escalado | Accuracy CV | F1 macro CV | Accuracy test |
| --- | --- | --- | --- | --- | --- | --- |
| Base | KNN k = 5 | color (72) | Standard |  |  |  |
| 3.1 | KNN k = 5 |  |  |  |  |  |
| 3.2a | KNN |  |  |  |  |  |
| 3.2a | SVM |  |  |  |  |  |
| 3.2b | Decision Tree |  |  |  |  |  |
| 3.2b | Random Forest |  |  |  |  |  |
| 3.2b | Naive Bayes |  |  |  |  |  |
| 3.2b | MLP |  |  |  |  |  |
| 3.3 | ganador de 3.2 |  |  |  |  |  |

### Preguntas que responde cada conclusión

- ¿Qué familia de descriptores separa mejor las frutas y por qué (qué diferencia física captura)?
- ¿Qué técnica dio el mejor accuracy, con qué parámetros y con qué escalado?
- ¿Qué problema de optimización mostró el mapa de calor (sobreajuste, subajuste o meseta)?
- ¿La teoría predijo bien el resultado? Si no, ¿qué explica la diferencia?
- ¿Qué fruta se confunde más y con cuál, según la matriz de confusión?

Conclusión general del grupo: el mejor accuracy es \_\_\_ con \_\_\_ sobre \_\_\_ características, frente a 0,\_\_\_ de la línea base.
