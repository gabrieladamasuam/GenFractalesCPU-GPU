import numpy as np
import matplotlib.pyplot as plt
import time

def mandelbrot(width, height, max_iter, x_min, x_max, y_min, y_max):
    image = np.zeros((height, width))

    for py in range(height):
        for px in range(width):
            x0 = x_min + (px / width) * (x_max - x_min)
            y0 = y_min + (py / height) * (y_max - y_min)

            c = complex(x0, y0)
            z = 0
            iteration = 0

            while abs(z) <= 2 and iteration < max_iter:
                z = z * z + c
                iteration += 1

            image[py, px] = iteration

    return image


if __name__ == "__main__":
    width, height = 800, 600
    max_iter = 500
    x_min, x_max = -2.0, 1.0
    y_min, y_max = -1.5, 1.5

    start = time.perf_counter()
    image = mandelbrot(width, height, max_iter, x_min, x_max, y_min, y_max)
    end = time.perf_counter()

    print(f"Tiempo secuencial: {end - start:.4f} segundos")

    plt.imshow(image, cmap="hot", extent=[x_min, x_max, y_min, y_max])
    plt.colorbar()
    plt.title("Conjunto de Mandelbrot - Secuencial")
    plt.savefig("resultados/imagenes/mandelbrot_secuencial.png", dpi=300)
    plt.show()