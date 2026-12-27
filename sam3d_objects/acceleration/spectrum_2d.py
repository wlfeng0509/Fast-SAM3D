import cv2
import numpy as np


def preprocess_for_fft_masked(image_path, target_size=256):
    img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)

    if img is None:
        raise ValueError(f"{image_path}")

    if img.ndim == 3 and img.shape[2] == 4:
        bgr = img[:, :, :3]
        alpha = img[:, :, 3]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = img if img.ndim == 2 and img.dtype == np.uint8 else cv2.imread(image_path, 0)
        if gray is None:
            raise ValueError("Image read error")
        _, alpha = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)

    coords = cv2.findNonZero(alpha)
    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        pad = 2
        x = max(0, x - pad)
        y = max(0, y - pad)
        w = min(gray.shape[1] - x, w + 2 * pad)
        h = min(gray.shape[0] - y, h + 2 * pad)
        crop_gray = gray[y : y + h, x : x + w]
        crop_alpha = alpha[y : y + h, x : x + w]
    else:
        crop_gray = gray
        crop_alpha = np.ones_like(gray) * 255

    resized_gray = cv2.resize(crop_gray, (target_size, target_size), interpolation=cv2.INTER_AREA)
    resized_alpha = cv2.resize(crop_alpha, (target_size, target_size), interpolation=cv2.INTER_AREA)

    object_pixels = resized_gray[resized_alpha > 0]

    if object_pixels.size > 0:
        mean_val = np.mean(object_pixels)
    else:
        mean_val = 128.0

    img_filled = np.ones_like(resized_gray, dtype=np.float32) * mean_val
    np.copyto(img_filled, resized_gray.astype(np.float32), where=(resized_alpha > 0))
    row_win = np.hanning(target_size)
    col_win = np.hanning(target_size)
    window2d = np.outer(row_win, col_win)

    processed_img = img_filled * window2d

    return processed_img


def calculate_hfer_robust(image_path, radius_ratio=0.15):
    try:
        img = preprocess_for_fft_masked(image_path)
    except Exception as e:
        print(f"Error (HFER): {e}")
        return 0.0

    rows, cols = img.shape
    crow, ccol = rows // 2, cols // 2

    f = np.fft.fft2(img)
    fshift = np.fft.fftshift(f)
    magnitude = np.abs(fshift)
    magnitude[crow, ccol] = 0

    total_energy = np.sum(magnitude) + 1e-8
    r = int(min(rows, cols) * radius_ratio)
    y, x = np.ogrid[:rows, :cols]
    mask_area = (x - ccol) ** 2 + (y - crow) ** 2
    mask_low = mask_area <= r * r

    high_freq_energy = np.sum(magnitude[~mask_low])
    return high_freq_energy / total_energy
