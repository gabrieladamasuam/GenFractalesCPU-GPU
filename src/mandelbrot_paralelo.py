import numpy as np
import matplotlib.pyplot as plt
import time
from multiprocessing import Pool, cpu_count


def compute_rows(args):
    start_row, end_row, width, height, max_iter, x_min, x_max, y_min, y_max = args

    block = np.zeros((end_row - start_row, width))

    for py in range(start_row, end_row):
        for px in range(width):
            x0 = x_min + (px / width) * (x_max - x_min)
            y0 = y_min + (py / height) * (y_max - y_min)

            c = complex(x0, y0)
            z = 0
            iteration = 0

            while abs(z) <= 2 and iteration < max_iter:
                z = z * z + c
                iteration += 1

            block[py - start_row, px] = iteration

    return block


def mandelbrot_parallel(width, height, max_iter, x_min, x_max, y_min, y_max, num_processes):
    rows_per_process = height // num_processes
    tasks = []

    for i in range(num_processes):
        start_row = i * rows_per_process
        end_row = (i + 1) * rows_per_process if i != num_processes - 1 else height

        tasks.append(
            (start_row, end_row, width, height, max_iter, x_min, x_max, y_min, y_max)
        )

    with Pool(processes=num_processes) as pool:
        results = pool.map(compute_rows, tasks)

    image = np.vstack(results)
    return image


if __name__ == "__main__":
    width, height = 800, 600
    max_iter = 500
    x_min, x_max = -2.0, 1.0
    y_min, y_max = -1.5, 1.5

    num_processes = 2

    start = time.perf_counter()
    image = mandelbrot_parallel(
        width, height, max_iter, x_min, x_max, y_min, y_max, num_processes
    )
    end = time.perf_counter()

    print(f"Tiempo paralelo con {num_processes} procesos: {end - start:.4f} segundos")

    plt.imshow(image, cmap="hot", extent=[x_min, x_max, y_min, y_max])
    plt.colorbar()
    plt.title(f"Conjunto de Mandelbrot - Paralelo ({num_processes} procesos)")
    plt.savefig("resultados/imagenes/mandelbrot_paralelo.png", dpi=300)
    plt.show()