"""Funciones y configuración compartidas por todos los cuadernos."""
from pathlib import Path
import cv2, numpy as np, matplotlib.pyplot as plt

RAIZ = Path(__file__).resolve().parents[1]
DATA, FIG = RAIZ / 'data', RAIZ / 'figures'

LADO = 512
CANAL = 'b'
KERNEL = 7
NIVEL = 'baja'
NIVELES = {'baja': (20, 0.10, 5, 0.05, 0.05), 'media': (45, 0.20, 10, 0.08, 0.10), 'alta': (80, 0.35, 15, 0.10, 0.15)}


def leer(ruta, lado=None):
    """Lee una imagen en BGR; si se da `lado`, reduce su lado mayor a ese tamaño."""
    img = cv2.imread(str(ruta))
    if lado:
        escala = lado / max(img.shape[:2])
        if escala < 1:
            img = cv2.resize(img, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
    return img


def canal(img, nombre=CANAL):
    """Devuelve el canal gris, H o S (HSV), a o b (Lab)."""
    if nombre == 'gris':
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    espacio, i = {'H': (cv2.COLOR_BGR2HSV, 0), 'S': (cv2.COLOR_BGR2HSV, 1),
                  'a': (cv2.COLOR_BGR2LAB, 1), 'b': (cv2.COLOR_BGR2LAB, 2)}[nombre]
    return cv2.cvtColor(img, espacio)[..., i]


def otsu(x):
    """Umbral de Otsu; si el fondo (filas del borde) queda blanco, se invierte para que la fruta sea blanca."""
    _, m = cv2.threshold(x, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return 255 - m if m[[0, -1]].mean() > 127 else m


def preprocesar(img):
    """ADR-05: sin corrección de luz ni filtro de ruido."""
    return img


def mostrar(imgs, titulos, archivo=None, columnas=None):
    """Muestra imágenes lado a lado (original + transformaciones) y guarda la figura."""
    columnas = columnas or len(imgs)
    filas = int(np.ceil(len(imgs) / columnas))
    fig, ax = plt.subplots(filas, columnas, figsize=(3 * columnas, 3.2 * filas), squeeze=False)
    for a in ax.flat:
        a.axis('off')
    for a, im, t in zip(ax.flat, imgs, titulos):
        a.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB) if im.ndim == 3 else im, cmap='gray')
        a.set_title(t, fontsize=9)
    plt.tight_layout()
    if archivo:
        plt.savefig(FIG / archivo, dpi=200)
    plt.show()


def dice_iou(pred, real):
    """Dice e IoU entre una máscara predicha y la anotada."""
    p, r = pred > 0, real > 0
    inter, union = (p & r).sum(), (p | r).sum()
    return 2 * inter / (p.sum() + r.sum()), inter / union


def estandarizar(img, lado=LADO):
    """Rellena con negro una imagen ya reducida hasta un cuadrado lado×lado."""
    h, w = img.shape[:2]
    return cv2.copyMakeBorder(img, (lado - h) // 2, lado - h - (lado - h) // 2,
                              (lado - w) // 2, lado - w - (lado - w) // 2, cv2.BORDER_CONSTANT)


def mascara_canny(img, t1, t2):
    """Bordes de Canny engrosados y con sus contornos externos rellenos."""
    bordes = cv2.dilate(cv2.Canny(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), t1, t2), np.ones((3, 3), np.uint8))
    contornos, _ = cv2.findContours(bordes, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return cv2.drawContours(np.zeros_like(bordes), contornos, -1, 255, cv2.FILLED)


def segmentar(img, k=KERNEL, metodo='componentes', canny=None):
    """ADR-06: máscara inicial, apertura + cierre, regiones y cajas de las regiones mayores al 1 %."""
    umbral = mascara_canny(img, *canny) if canny else otsu(canal(img))
    ee = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    limpia = cv2.morphologyEx(cv2.morphologyEx(umbral, cv2.MORPH_OPEN, ee), cv2.MORPH_CLOSE, ee)
    if metodo == 'watershed':
        dist = cv2.distanceTransform(limpia, cv2.DIST_L2, 5)
        centros = np.uint8(dist > 0.5 * dist.max()) * 255
        _, marcas = cv2.connectedComponents(centros)
        marcas = marcas + 1
        marcas[(limpia > 0) & (centros == 0)] = 0
        regiones = cv2.watershed(img, marcas) - 1
        regiones[regiones < 1] = 0
    else:
        _, regiones = cv2.connectedComponents(limpia)
    minimo = 0.01 * limpia.size
    cajas = [cv2.boundingRect(np.uint8(regiones == r)) for r in range(1, regiones.max() + 1)
             if (regiones == r).sum() > minimo]
    return umbral, limpia, cajas


def aumentar(img, nivel=NIVEL, rng=None):
    """ADR-07: brillo y contraste, rotación, escala, oclusión y desenfoque gaussiano 3×3 en la mitad de los casos."""
    rng = rng or np.random.default_rng()
    brillo, contraste, angulo, escala, oclusion = NIVELES[nivel]
    h, w = img.shape[:2]
    out = cv2.convertScaleAbs(img, alpha=1 + rng.uniform(-contraste, contraste), beta=rng.uniform(-brillo, brillo))
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-angulo, angulo), 1 + rng.uniform(-escala, escala))
    out = cv2.warpAffine(out, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    ch, cw = int(h * np.sqrt(oclusion)), int(w * np.sqrt(oclusion))
    y, x = rng.integers(0, h - ch), rng.integers(0, w - cw)
    out[y:y + ch, x:x + cw] = out.mean(axis=(0, 1))
    return cv2.GaussianBlur(out, (3, 3), 0) if rng.random() < 0.5 else out


DATASET, RES = DATA, RAIZ / 'resultados'
FAMILIAS = ['color', 'lbp', 'hog', 'hu', 'fourier']
EJEMPLOS = ['009', '072', '094', '114']


def cargar(i):
    """Imagen estandarizada y máscara de un id del dataset."""
    return (cv2.imread(str(DATASET / '02_estandarizada' / f'{i}.jpg')),
            cv2.imread(str(DATASET / '04_mascaras' / f'mascara_{i}.png'), cv2.IMREAD_GRAYSCALE))


def hist_lbp(gris, mascara, p, r):
    """Histograma LBP uniforme de los píxeles dentro de la máscara."""
    from skimage.feature import local_binary_pattern
    codigos = local_binary_pattern(gris, p, r, method='uniform')[mascara > 0]
    return np.histogram(codigos, bins=p + 2, range=(0, p + 2), density=True)[0]


def contorno(mascara):
    """Contorno externo de la región más grande."""
    return max(cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)[:, 0]


def fourier(mascara, n=8):
    """Magnitudes de los n primeros armónicos positivos y negativos del contorno, divididas por el primero."""
    c = contorno(mascara)
    t = np.linspace(0, len(c), 128, endpoint=False)
    z = np.interp(t, np.arange(len(c)), c[:, 0], period=len(c)) + 1j * np.interp(t, np.arange(len(c)), c[:, 1], period=len(c))
    F = np.abs(np.fft.fft(z))
    return np.r_[[F[k] for k in range(2, n + 2)], [F[-k] for k in range(2, n + 2)]] / max(F[1], F[-1])


def extraer(img, mascara):
    """447 características por imagen: color 72, LBP 28, HOG 324, Hu 7 y Fourier 16."""
    from skimage.feature import hog
    if not mascara.any():
        mascara = np.full(mascara.shape, 255, np.uint8)
    hsv, gris = cv2.cvtColor(img, cv2.COLOR_BGR2HSV), cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    color = cv2.calcHist([hsv], [0, 1], mascara, [18, 4], [0, 180, 0, 256]).ravel()
    x, y, w, h = cv2.boundingRect(mascara)
    bordes = hog(cv2.resize(gris[y:y + h, x:x + w], (64, 64)), orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2))
    hu = cv2.HuMoments(cv2.moments(mascara, binaryImage=True)).ravel()
    return {'color': color / color.sum(),
            'lbp': np.r_[hist_lbp(gris, mascara, 8, 1), hist_lbp(gris, mascara, 16, 2)],
            'hog': bordes,
            'hu': -np.sign(hu) * np.log10(np.abs(hu) + 1e-30),
            'fourier': fourier(mascara)}


def tabla():
    """Tabla de descriptores con las columnas de anotaciones.csv."""
    import pandas as pd
    return pd.read_csv(RES / 'descriptores.csv', dtype={'id': str})


def columnas(d, familias):
    """Columnas de las familias pedidas."""
    familias = [familias] if isinstance(familias, str) else familias
    return [c for c in d.columns if c.split('_')[0] in familias]


def evaluar(modelo, d, cols, cv=None):
    """Accuracy y F1 macro con 5 pliegues agrupados por foto de origen, sobre train + val."""
    from sklearn.model_selection import StratifiedGroupKFold, cross_validate
    dev = d[d.split != 'test']
    cv = cv or StratifiedGroupKFold(5, shuffle=True, random_state=42)
    r = cross_validate(modelo, dev[cols], dev.fruta, groups=dev.archivo_origen, cv=cv, scoring=['accuracy', 'f1_macro'])
    return r['test_accuracy'].mean(), r['test_f1_macro'].mean()
