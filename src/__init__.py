"""
Módulo principal del proyecto de generación paralela del conjunto de Mandelbrot.
"""

from .mandelbrot_secuencial import mandelbrot
from .mandelbrot_paralelo import mandelbrot_parallel
from .mandelbrot_gpu import mandelbrot_gpu, get_device, synchronize