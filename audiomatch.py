"""
AudioMatch - Recomendador de canciones con vectores y similitud del coseno
Proyecto: Funciones y Matrices (MTFM01)

Usa SOLO las canciones del archivo "dataset.csv" (dataset de Spotify).

Instalación (Git Bash):   py -m pip install -r requirements.txt
Ejecución:                py audiomatch.py

Necesitas el archivo dataset.csv en la misma carpeta que este programa:
  1) Entra a https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset
  2) Pestaña "Files and versions" -> descarga el archivo CSV
  3) Guárdalo junto a este programa con el nombre dataset.csv
"""

import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------
# Configuración
# ----------------------------------------------------------------------
CARPETA = Path(__file__).resolve().parent
ARCHIVO_DATASET = CARPETA / "dataset.csv"

ATRIBUTOS = ["tempo", "energia", "acustica", "saltabilidad", "valencia"]
ETIQUETAS = ["Tempo", "Energía", "Acústica", "Saltabilidad", "Valencia"]

# Columnas del dataset de Spotify -> columnas de AudioMatch
COLUMNAS_SPOTIFY = {
    "tempo": "tempo",
    "energy": "energia",
    "acousticness": "acustica",
    "danceability": "saltabilidad",
    "valence": "valencia",
}

# El tempo (BPM) se lleva a la escala 0-1 con límites fijos.
BPM_MIN, BPM_MAX = 40, 220


# ----------------------------------------------------------------------
# Carga del dataset y construcción de la matriz del catálogo
# ----------------------------------------------------------------------
def sin_tildes(serie):
    """Minúsculas y sin tildes, para que 'cancion' encuentre 'Canción'."""
    return (serie.astype(str).str.normalize("NFKD").str.encode("ascii", "ignore")
            .str.decode("ascii").str.lower())


def cargar_dataset():
    if not ARCHIVO_DATASET.exists():
        print("No se encontró el archivo dataset.csv en la carpeta del programa:")
        print(f"  {CARPETA}")
        print("\nCómo conseguirlo:")
        print("  1) Entra a https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset")
        print("  2) Pestaña 'Files and versions' -> descarga el archivo CSV")
        print("  3) Guárdalo junto a este programa con el nombre dataset.csv")
        sys.exit(1)

    print("Cargando dataset...")
    necesarias = ["track_name", "artists"] + list(COLUMNAS_SPOTIFY)
    usar = necesarias + ["track_genre"]
    ds = pd.read_csv(ARCHIVO_DATASET, usecols=lambda c: c in usar)

    faltan = [c for c in necesarias if c not in ds.columns]
    if faltan:
        sys.exit(f"Al dataset le faltan las columnas: {faltan}")
    if "track_genre" not in ds.columns:
        ds["track_genre"] = ""

    ds = ds.dropna(subset=necesarias).rename(columns=COLUMNAS_SPOTIFY)
    ds = ds[ds["tempo"] > 0].reset_index(drop=True)        # tempo 0 = dato inválido
    ds["artists"] = ds["artists"].astype(str).str.replace(";", ", ", regex=False)
    ds["nombre"] = ds["track_name"].astype(str) + " - " + ds["artists"]
    ds["clave"] = ds["nombre"].str.lower()                 # identifica una canción
    ds["busqueda"] = sin_tildes(ds["nombre"])

    # Matriz del catálogo: una fila por canción, una columna por atributo (todo entre 0 y 1)
    matriz = ds[ATRIBUTOS].to_numpy(dtype=float).copy()
    matriz[:, 0] = np.clip((matriz[:, 0] - BPM_MIN) / (BPM_MAX - BPM_MIN), 0, 1)

    print(f"Listo: {ds['clave'].nunique()} canciones disponibles.")
    return ds, matriz


# ----------------------------------------------------------------------
# Entradas del usuario
# ----------------------------------------------------------------------
def leer_indices(texto, cantidad):
    """Convierte '1,4' en posiciones desde 0. Devuelve None si la entrada no es válida."""
    try:
        idx = sorted({int(x) - 1 for x in texto.replace(" ", "").split(",") if x})
    except ValueError:
        return None
    return idx if idx and all(0 <= i < cantidad for i in idx) else None


def pedir_indices(texto, cantidad):
    """Pide números separados por coma (ej: 1,4) y devuelve posiciones desde 0."""
    while True:
        idx = leer_indices(input(texto), cantidad)
        if idx is not None:
            return idx
        print("  Entrada no válida. Usa números de la lista separados por coma (ej: 1,4).")


# ----------------------------------------------------------------------
# Mis canciones (las que le gustan al usuario)
# ----------------------------------------------------------------------
def buscar_y_agregar(ds, mis):
    texto = input("\nEscribe parte del nombre de la canción o del artista: ").strip()
    if not texto:
        return
    patron = sin_tildes(pd.Series([texto])).iloc[0]
    res = ds[ds["busqueda"].str.contains(patron, regex=False)].drop_duplicates("clave")
    if res.empty:
        print("  No se encontraron canciones.")
        return

    por_pagina = 10
    total = len(res)
    paginas = (total + por_pagina - 1) // por_pagina
    pagina = 0
    claves = {ds["clave"][i] for i in mis}

    while True:
        inicio = pagina * por_pagina
        print(f"\nResultados {inicio + 1} a {min(inicio + por_pagina, total)} de {total} "
              f"(página {pagina + 1} de {paginas}):")
        for n in range(inicio, min(inicio + por_pagina, total)):
            print(f"  {n + 1:>3}. {ds['nombre'][res.index[n]]}")

        orden = input("Números a agregar (ej: 11,12) | S = siguiente | A = anterior | "
                      "Enter = terminar: ").strip().lower()
        if orden == "":
            return
        if orden == "s":
            if pagina + 1 < paginas:
                pagina += 1
            else:
                print("  Ya estás en la última página.")
        elif orden == "a":
            if pagina > 0:
                pagina -= 1
            else:
                print("  Ya estás en la primera página.")
        else:
            elegidas = leer_indices(orden, total)
            if elegidas is None:
                print(f"  Entrada no válida. Usa números entre 1 y {total}, separados por coma.")
                continue
            for pos in elegidas:
                idx = res.index[pos]
                if ds["clave"][idx] in claves:
                    print(f"  Ya estaba: {ds['nombre'][idx]}")
                else:
                    mis.append(idx)
                    claves.add(ds["clave"][idx])
                    print(f"  Agregada: {ds['nombre'][idx]}")


def ver_mis_canciones(ds, mis):
    print(f"\nTus canciones ({len(mis)}):")
    if not mis:
        print("  (aún no has agregado ninguna; usa la opción 1)")
        return
    tabla = ds.loc[mis, ["nombre", "tempo", "energia", "acustica", "saltabilidad", "valencia"]].copy()
    tabla.index = range(1, len(mis) + 1)
    tabla.columns = ["Canción", "Tempo (BPM)", "Energía", "Acústica", "Saltabilidad", "Valencia"]
    print(tabla.to_string())


def quitar(ds, mis):
    ver_mis_canciones(ds, mis)
    if not mis:
        return
    for pos in sorted(pedir_indices("Números a quitar (ej: 2,3): ", len(mis)), reverse=True):
        print(f"  Quitada: {ds['nombre'][mis[pos]]}")
        del mis[pos]


# ----------------------------------------------------------------------
# Matemática: perfil, producto punto, norma y similitud del coseno
# ----------------------------------------------------------------------
def similitud_coseno(perfil, matriz):
    producto_punto = matriz @ perfil                    # Σ uᵢ·cᵢ
    normas = np.linalg.norm(matriz, axis=1)             # ‖c‖
    cos = producto_punto / (normas * np.linalg.norm(perfil))
    return producto_punto, normas, cos


def graficar_radar(perfil, recomendadas, archivo="radar_audiomatch.png"):
    angulos = np.linspace(0, 2 * np.pi, len(ATRIBUTOS), endpoint=False).tolist()
    angulos += angulos[:1]
    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))

    ax.plot(angulos, list(perfil) + [perfil[0]], color="#0F766E", lw=3, label="Perfil del usuario")
    ax.fill(angulos, list(perfil) + [perfil[0]], color="#0F766E", alpha=0.18)

    colores = ["#C2410C", "#6D28D9", "#64748B", "#B45309", "#0369A1"]
    estilos = ["--", "-.", ":", "--", "-."]
    for (nombre, vector, cos), c, e in zip(recomendadas, colores, estilos):
        ax.plot(angulos, list(vector) + [vector[0]], color=c, ls=e, lw=2,
                label=f"{nombre[:40]} (coseno {cos:.3f})")

    ax.set_xticks(angulos[:-1])
    ax.set_xticklabels(ETIQUETAS, fontsize=12)
    ax.set_ylim(0, 1)
    ax.set_title("AudioMatch: perfil vs. recomendaciones", fontsize=14, pad=20)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), frameon=False)
    plt.tight_layout()
    ruta = CARPETA / archivo
    plt.savefig(ruta, dpi=150)
    print(f"\nGráfico guardado en: {ruta}")
    try:
        plt.show()
    except Exception:
        pass
    plt.close(fig)


def recomendar(ds, matriz, mis, top=3):
    if not mis:
        print("\nPrimero agrega al menos una canción que te guste (opción 1).")
        return
    ver_mis_canciones(ds, mis)

    genero = ""
    if ds["track_genre"].astype(bool).any():
        generos = sorted(ds["track_genre"].dropna().astype(str).unique())
        while True:
            genero = input("\nGénero para filtrar las recomendaciones "
                           "(Enter = todos, ? = ver lista): ").strip()
            if genero == "?":
                print("  " + ", ".join(generos))
            else:
                break

    perfil = matriz[mis].mean(axis=0)                       # perfil = promedio de las elegidas
    punto, normas, cos = similitud_coseno(perfil, matriz)

    res = ds[["nombre", "track_genre", "clave"]].copy()
    res["Producto punto"] = punto
    res["Norma"] = normas
    res["Coseno"] = cos
    res = res[~res["clave"].isin({ds["clave"][i] for i in mis})]       # sin las ya elegidas
    if genero:
        res = res[sin_tildes(res["track_genre"]).str.contains(
            sin_tildes(pd.Series([genero])).iloc[0], regex=False)]
    res = res.sort_values("Coseno", ascending=False).drop_duplicates("clave").head(top)

    if res.empty:
        print("  No hay canciones para recomendar con ese filtro.")
        return

    mostrar = res[["nombre", "track_genre", "Producto punto", "Norma", "Coseno"]].round(3)
    mostrar.columns = ["Canción", "Género", "Producto punto", "Norma", "Coseno"]
    mostrar.index = range(1, len(mostrar) + 1)

    print("\nPerfil u (tempo, energía, acústica, saltabilidad, valencia):", np.round(perfil, 3).tolist())
    print("Norma del perfil ‖u‖ =", round(float(np.linalg.norm(perfil)), 3))
    print(f"\nTop {len(mostrar)} recomendadas:")
    print(mostrar.to_string())

    recomendadas = [(ds["nombre"][i], matriz[i], cos[i]) for i in res.index]
    graficar_radar(perfil, recomendadas)


# ----------------------------------------------------------------------
# Menú principal
# ----------------------------------------------------------------------
def main():
    ds, matriz = cargar_dataset()
    mis = []                                                # posiciones de "mis canciones"
    while True:
        print("\n===== AudioMatch =====")
        print("1. Buscar canciones y agregarlas a mis canciones")
        print("2. Ver mis canciones")
        print("3. Quitar canciones de mi lista")
        print("4. Recomendar canciones")
        print("5. Salir")
        opcion = input("Elige una opción: ").strip()
        if opcion == "1":
            buscar_y_agregar(ds, mis)
        elif opcion == "2":
            ver_mis_canciones(ds, mis)
        elif opcion == "3":
            quitar(ds, mis)
        elif opcion == "4":
            recomendar(ds, matriz, mis)
        elif opcion == "5":
            print("¡Hasta luego!")
            break
        else:
            print("Opción no válida.")


if __name__ == "__main__":
    main()
