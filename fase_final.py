
from pathlib import Path

import nbformat
from nbclient import NotebookClient


# ==========================================
# CONFIGURACIÓN DEL PROYECTO
# ==========================================

ROOT = Path(__file__).resolve().parent

CARPETA_NOTEBOOKS = ROOT / "referencias" / "descargas"

ARCHIVO_DATOS = ROOT / "data" / "00_source" / "titanic.csv"


# ==========================================
# PREPARAR NOTEBOOKS
# ==========================================

def preparar_notebook(ruta):

    nb = nbformat.read(ruta, as_version=4)

    for celda in nb.cells:

        if celda.cell_type != "code":
            continue

        # Corregir rutas del archivo Titanic.
        celda.source = (
            celda.source
            .replace(
                "data/00_source/titanic3.csv",
                "data/00_source/titanic.csv"
            )
            .replace(
                "data\\00_source\\titanic3.csv",
                "data\\00_source\\titanic.csv"
            )
            .replace(
                "data/pasajeros.csv",
                "data/00_source/titanic.csv"
            )
            .replace(
                "data\\pasajeros.csv",
                "data\\00_source\\titanic.csv"
            )
        )

        # Corregir ROOT en los notebooks.
        lineas = celda.source.splitlines()

        for i, linea in enumerate(lineas):

            if linea.strip().startswith("ROOT ="):

                lineas[i] = f"ROOT = Path(r'{ROOT}')"

        celda.source = "\n".join(lineas)

    # Configuración inicial.
    configuracion = (
        "from pathlib import Path\n"
        f"ROOT = Path(r'{ROOT}')"
    )

    nb.cells.insert(
        0,
        nbformat.v4.new_code_cell(configuracion)
    )

    return nb


# ==========================================
# EJECUTAR NOTEBOOKS
# ==========================================

def ejecutar_notebooks():

    if not CARPETA_NOTEBOOKS.exists():

        raise FileNotFoundError(
            f"No se encontró la carpeta: {CARPETA_NOTEBOOKS}"
        )

    if not ARCHIVO_DATOS.exists():

        raise FileNotFoundError(
            f"No se encontró el archivo: {ARCHIVO_DATOS}"
        )

    notebooks = sorted(
        CARPETA_NOTEBOOKS.glob("*.ipynb"),
        key=lambda ruta: ruta.name.lower()
    )

    if not notebooks:

        print("No se encontraron notebooks.")

        return

    print("=" * 55)
    print("PROYECTO DE CIENCIA DE DATOS - TITANIC")
    print("=" * 55)

    print(f"Proyecto: {ROOT}")
    print(f"Datos: {ARCHIVO_DATOS}")
    print(f"Notebooks encontrados: {len(notebooks)}")

    for numero, ruta in enumerate(notebooks, start=1):

        print("\n" + "-" * 55)
        print(f"[{numero}/{len(notebooks)}] {ruta.name}")
        print("-" * 55, flush=True)

        try:

            nb = preparar_notebook(ruta)

            cliente = NotebookClient(
                nb,
                timeout=1800,
                kernel_name="python3",
                resources={
                    "metadata": {
                        "path": str(ROOT)
                    }
                },
                allow_errors=False
            )

            cliente.execute()

            # Guardar solamente después de ejecutar correctamente.
            nbformat.write(nb, ruta)

            print(
                f"Notebook completado: {ruta.name}",
                flush=True
            )

        except Exception as error:

            print("\nERROR AL EJECUTAR EL NOTEBOOK:")
            print(ruta.name)
            print(error)

            raise

    print("\n" + "=" * 55)
    print("TODOS LOS NOTEBOOKS SE EJECUTARON CORRECTAMENTE")
    print("=" * 55)


# ==========================================
# INICIO
# ==========================================

if __name__ == "__main__":

    ejecutar_notebooks()
