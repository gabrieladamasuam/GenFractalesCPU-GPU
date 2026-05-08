# Generación de Fractales: CPU vs GPU

Comparativa de rendimiento en la generación del conjunto de Mandelbrot utilizando diferentes enfoques: ejecución secuencial, paralelización en CPU multicore y aceleración en GPU.

Proyecto desarrollado para la asignatura **Computación de Altas Prestaciones** del Grado en Ciencia e Ingeniería de Datos de la Universidad Autónoma de Madrid.

## Descripción

Este proyecto implementa tres versiones para generar el conjunto de Mandelbrot:

1. **Versión secuencial** (`mandelbrot_secuencial.py`): implementación básica mediante bucles anidados.
2. **Versión paralela en CPU** (`mandelbrot_paralelo.py`): paralelización utilizando múltiples procesos en CPU.
3. **Versión GPU** (`mandelbrot_gpu.py`): aceleración mediante PyTorch, compatible con CUDA y MPS.

El objetivo es comparar el rendimiento de las distintas implementaciones mediante métricas como el tiempo de ejecución, el speedup y la eficiencia.

## Estructura del proyecto

```text
├── src/
│   ├── mandelbrot_secuencial.py
│   ├── mandelbrot_paralelo.py
│   ├── mandelbrot_gpu.py
│   └── __init__.py
│
├── notebooks/
│   ├── 01_resultados_cpu.ipynb
│   ├── 02_resultados_gpu.ipynb
│   └── 03_comparacion_cpu_gpu.ipynb
│
├── resultados/
│   ├── cpu/
│   │   ├── df_cpu.csv
│   │   └── metadata_cpu.csv
│   ├── gpu/
│   │   ├── df_gpu.csv
│   │   └── metadata_gpu.csv
│   ├── graficas/
│   └── imagenes/
│
├── docs/
│   ├── memoria.pdf
│   └── presentacion.pdf
│
├── requirements.txt
└── README.md
````

## Requisitos

* Python 3.8+
* NumPy
* Matplotlib
* pandas
* PyTorch
* Jupyter Notebook

Para más detalles, consultar el archivo `requirements.txt`.

## Instalación

Clonar o descargar el repositorio e instalar las dependencias:

```bash
pip install -r requirements.txt
```

## Uso

### Versión secuencial

```python
from src.mandelbrot_secuencial import mandelbrot
import matplotlib.pyplot as plt

image = mandelbrot(800, 600, 500, -2.0, 1.0, -1.5, 1.5)

plt.imshow(image, cmap="turbo")
plt.axis("off")
plt.show()
```

### Versión paralela en CPU

```python
from src.mandelbrot_paralelo import mandelbrot_parallel

image = mandelbrot_parallel(
    800, 600, 500,
    -2.0, 1.0, -1.5, 1.5,
    num_processes=4
)
```

### Versión GPU

```python
from src.mandelbrot_gpu import mandelbrot_gpu

image = mandelbrot_gpu(
    800, 600, 500,
    -2.0, 1.0, -1.5, 1.5
)
```

## Notebooks

Los experimentos se organizan en tres notebooks:

* `01_resultados_cpu.ipynb`: análisis de tiempos de ejecución, speedup y eficiencia en CPU.
* `02_resultados_gpu.ipynb`: ejecución y análisis de la versión GPU.
* `03_comparacion_cpu_gpu.ipynb`: comparación global entre CPU secuencial, CPU paralela y GPU.

## Resultados principales

Para la configuración utilizada en los experimentos:

* Resolución: `800 x 600`
* Iteraciones máximas: `500`
* Región del plano complejo: `x ∈ [-2, 1]`, `y ∈ [-1.5, 1.5]`

| Versión                   | Tiempo (s) | Speedup vs secuencial |
| ------------------------- | ---------: | --------------------: |
| CPU secuencial            |      3.215 |                 1.000 |
| CPU paralela (4 procesos) |      2.544 |                 1.264 |
| GPU CUDA                  |      0.029 |               111.677 |

La implementación en GPU obtiene una aceleración significativamente superior, ya que el cálculo de cada píxel del conjunto de Mandelbrot es independiente y se adapta bien al paralelismo masivo de la GPU.

## Documentación

La memoria y la presentación del proyecto se encuentran en la carpeta `docs/`.

También se puede acceder a la presentación en Canva:

```text
https://canva.link/dk9damb1n518vts
```

## Autoras

* Eva Blázquez
* Gabriela Damas

Proyecto propuesto por el profesor Iván González Martínez.

## Licencia

Este proyecto tiene fines académicos y educativos.