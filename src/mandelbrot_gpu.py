import time
import numpy as np
import matplotlib.pyplot as plt
import torch


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def mandelbrot_gpu(width, height, max_iter, x_min, x_max, y_min, y_max):
    device = get_device()

    x = torch.linspace(x_min, x_max, width, device=device)
    y = torch.linspace(y_min, y_max, height, device=device)

    yy, xx = torch.meshgrid(y, x, indexing="ij")

    z_real = torch.zeros((height, width), device=device)
    z_imag = torch.zeros((height, width), device=device)

    c_real = xx
    c_imag = yy

    image = torch.zeros((height, width), dtype=torch.int32, device=device)
    active = torch.ones((height, width), dtype=torch.bool, device=device)

    for i in range(max_iter):
        z_real_new = z_real * z_real - z_imag * z_imag + c_real
        z_imag_new = 2 * z_real * z_imag + c_imag

        z_real = z_real_new
        z_imag = z_imag_new

        magnitude = z_real * z_real + z_imag * z_imag
        still_active = magnitude <= 4.0

        escaped_now = active & (~still_active)
        image[escaped_now] = i

        active = active & still_active

    image[active] = max_iter

    synchronize(device)

    return image.cpu().numpy(), device.type


if __name__ == "__main__":
    width, height = 800, 600
    max_iter = 500
    x_min, x_max = -2.0, 1.0
    y_min, y_max = -1.5, 1.5

    device = get_device()
    print(f"Dispositivo usado: {device}")

    # Warm-up para no medir inicialización/compilaciones internas
    mandelbrot_gpu(width, height, max_iter, x_min, x_max, y_min, y_max)

    start = time.perf_counter()
    image, device_name = mandelbrot_gpu(width, height, max_iter, x_min, x_max, y_min, y_max)
    end = time.perf_counter()

    print(f"Tiempo GPU ({device_name}): {end - start:.4f} segundos")

    plt.imshow(image, cmap="hot", extent=[x_min, x_max, y_min, y_max])
    plt.colorbar()
    plt.title(f"Conjunto de Mandelbrot - GPU ({device_name})")
    plt.savefig("resultados/imagenes/mandelbrot_gpu.png", dpi=300)
    plt.show()