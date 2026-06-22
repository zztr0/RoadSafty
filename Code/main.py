from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox

import cv2
import numpy as np
from PIL import Image, ImageTk


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT.parent / "Pictures"
RESULTS_DIR = ROOT.parent / "Pictures"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}

HSV_RANGES = {
    "vegetation": ((35, 35, 35), (90, 255, 255)),
    "sky_blue": ((85, 25, 80), (135, 255, 255)),
    "shadow": ((0, 0, 0), (180, 255, 45)),
}


# ---------- 基础读写 ----------

def read_image(path: Path):
    """兼容中文路径读取图片。"""
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"无法读取图片：{path}")
    return image


def write_image(path: Path, image):
    """兼容中文路径保存图片。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode(path.suffix, image)
    if not ok:
        raise ValueError(f"无法保存图片：{path}")
    data.tofile(str(path))


def resize_to_width(image, width=640):
    h, w = image.shape[:2]
    scale = width / w
    return cv2.resize(image, (width, int(h * scale)), interpolation=cv2.INTER_AREA)


# ---------- 图像处理算法 ----------

def preprocess(image):
    """尺寸统一 + 高斯滤波 + 亮度增强。"""
    resized = resize_to_width(image, 640)
    filtered = cv2.GaussianBlur(resized, (5, 5), 0)

    # CLAHE 只增强亮度通道，可以减小阴影对分类的影响。
    lab = cv2.cvtColor(filtered, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced_l = clahe.apply(l_channel)
    enhanced = cv2.merge((enhanced_l, a_channel, b_channel))
    enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
    return resized, filtered, enhanced


def hsv_mask(hsv, name):
    lower, upper = HSV_RANGES[name]
    return cv2.inRange(hsv, np.array(lower, np.uint8), np.array(upper, np.uint8))


def clean_mask(mask, kernel_size=5, min_area=250, close_times=2):
    """形态学去噪，并去除面积太小的连通域。"""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=close_times)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    result = np.zeros_like(mask)
    for label in range(1, num_labels):
        if stats[label, cv2.CC_STAT_AREA] >= min_area:
            result[labels == label] = 255
    return result


def focus_area_mask(shape, start_ratio=0.30):
    """只关注图像下方的地面区域，减少天空和远处背景干扰。"""
    h, w = shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[int(h * start_ratio):, :] = 255
    return mask


def get_edge_and_texture(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 70, 170)
    texture = cv2.blur(edges, (21, 21))
    return gray, edges, texture


def remove_mask(source, remove):
    return cv2.bitwise_and(source, cv2.bitwise_not(remove))


def make_color_mask(mask, color, shape):
    output = np.zeros(shape, dtype=np.uint8)
    output[mask > 0] = color
    return output


def hue_distance(hsv, hue_value):
    h = hsv[:, :, 0].astype(np.int16)
    diff = np.abs(h - int(hue_value))
    return np.minimum(diff, 180 - diff)


def get_bottom_seed(mask):
    """底部中心区域作为车辆前方道路入口。"""
    h, w = mask.shape[:2]
    seed = np.zeros_like(mask)
    seed[int(h * 0.76):, int(w * 0.24):int(w * 0.76)] = 255
    return seed


def keep_seed_connected(mask, min_area=900):
    """只保留与底部道路入口连通的大色块。"""
    h, w = mask.shape[:2]
    seed = get_bottom_seed(mask)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    result = np.zeros_like(mask)
    best_label = 0
    best_score = -1

    for label in range(1, num_labels):
        area = stats[label, cv2.CC_STAT_AREA]
        if area < min_area:
            continue
        component = (labels == label).astype(np.uint8) * 255
        seed_overlap = np.count_nonzero(cv2.bitwise_and(component, seed))
        cx, cy = centroids[label]
        center_score = 1.0 - abs(cx - w / 2) / (w / 2)
        score = seed_overlap * 20 + area * 0.02 + center_score * 1000

        if seed_overlap > 0:
            result[labels == label] = 255
        elif score > best_score and cy > h * 0.55:
            best_label = label
            best_score = score

    # 如果底部中心没有直接命中，保留最靠近底部中心的大块区域，避免无输出。
    if np.count_nonzero(result) == 0 and best_label > 0:
        result[labels == best_label] = 255
    return result


def road_by_bottom_color(hsv, focus_mask, vegetation, sky):
    """核心思路：下方大面积连通色块视为道路。"""
    h, w = focus_mask.shape[:2]
    seed = get_bottom_seed(focus_mask)
    valid = cv2.bitwise_and(focus_mask, cv2.bitwise_not(vegetation))
    valid = cv2.bitwise_and(valid, cv2.bitwise_not(sky))
    valid = cv2.bitwise_and(valid, cv2.bitwise_not(hsv_mask(hsv, "shadow")))

    seed_pixels = hsv[(seed > 0) & (valid > 0)]
    if len(seed_pixels) < 80:
        seed_pixels = hsv[(focus_mask > 0) & (valid > 0)]
    if len(seed_pixels) < 80:
        return np.zeros_like(focus_mask)

    median_h, median_s, median_v = np.median(seed_pixels, axis=0)
    s = hsv[:, :, 1].astype(np.int16)
    v = hsv[:, :, 2].astype(np.int16)
    hd = hue_distance(hsv, median_h)
    sd = np.abs(s - int(median_s))
    vd = np.abs(v - int(median_v))

    # 灰白砂石路主要看饱和度和亮度；土路/落叶路再看色调。
    if median_s < 55:
        similar = (sd < 58) & (vd < 90)
    else:
        similar = (hd < 24) & (sd < 75) & (vd < 95)

    road = np.zeros_like(focus_mask)
    road[(valid > 0) & similar] = 255
    road = clean_mask(road, 9, 700, close_times=3)
    road = keep_seed_connected(road, 900)

    # 让道路区域更连续，但不凭空向两侧扩张太多。
    road = cv2.morphologyEx(
        road,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)),
        iterations=2,
    )
    road = keep_seed_connected(road, 900)
    return road


def get_road_blockages(road):
    """道路内部的断裂/空洞视为阻碍连通的障碍候选。"""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    expected = cv2.morphologyEx(road, cv2.MORPH_CLOSE, kernel, iterations=2)
    blockages = cv2.bitwise_and(expected, cv2.bitwise_not(road))
    blockages = clean_mask(blockages, 7, 500, close_times=1)
    return expected, blockages


def detect_intruders_on_road(image, road, expected_road):
    """检测道路内部的人、动物、石块等独立异物。"""
    h, w = road.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    local_edges = cv2.Canny(gray, 35, 110)
    local_texture = cv2.blur(local_edges, (17, 17))
    road_band = cv2.dilate(
        expected_road,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)),
        iterations=1,
    )

    edge_dense = cv2.dilate(local_edges, np.ones((5, 5), dtype=np.uint8), iterations=1)
    texture_dense = cv2.inRange(local_texture, 8, 255)
    candidate = cv2.bitwise_and(edge_dense, texture_dense)
    candidate = cv2.bitwise_and(candidate, road_band)

    # 道路本身的纹理通常细碎且铺满一片；独立目标会形成面积适中的连通域。
    candidate = cv2.morphologyEx(
        candidate,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)),
        iterations=2,
    )
    candidate = cv2.morphologyEx(
        candidate,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        iterations=1,
    )

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(candidate, connectivity=8)
    intruders = np.zeros_like(road)

    # 轮廓分支保留小型独立目标，避免羊、人被粗糙路面纹理吞并。
    strict_edges = cv2.Canny(gray, 70, 170)
    contours, _ = cv2.findContours(strict_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, box_w, box_h = cv2.boundingRect(contour)
        contour_area = cv2.contourArea(contour)
        if y < h * 0.30 or contour_area < 70:
            continue
        if box_w < 10 or box_h < 50 or box_w > w * 0.25 or box_h > h * 0.35:
            continue
        if box_w > box_h * 3.2:
            continue
        center_x = min(x + box_w // 2, w - 1)
        center_y = min(y + box_h // 2, h - 1)
        if road[center_y, center_x] == 0:
            continue
        roi = road[y:y + box_h, x:x + box_w]
        if np.count_nonzero(roi) / max(box_w * box_h, 1) < 0.45:
            continue
        contour_mask = np.zeros_like(road)
        if box_h > 70 and box_w < 110:
            pad = 6
            x1, y1 = max(x - pad, 0), max(y - pad, 0)
            x2, y2 = min(x + box_w + pad, w), min(y + box_h + pad, h)
            contour_mask[y1:y2, x1:x2] = 255
        else:
            cv2.drawContours(contour_mask, [contour], -1, 255, thickness=cv2.FILLED)
            contour_mask = cv2.dilate(
                contour_mask,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
                iterations=1,
            )
        intruders = cv2.bitwise_or(intruders, contour_mask)

    min_area = max(120, int(h * w * 0.0008))
    max_area = int(h * w * 0.055)

    for label in range(1, num_labels):
        x = stats[label, cv2.CC_STAT_LEFT]
        y = stats[label, cv2.CC_STAT_TOP]
        box_w = stats[label, cv2.CC_STAT_WIDTH]
        box_h = stats[label, cv2.CC_STAT_HEIGHT]
        area = stats[label, cv2.CC_STAT_AREA]

        if area < min_area or area > max_area:
            continue
        if box_w > w * 0.45 or box_h > h * 0.55:
            continue
        if y < h * 0.28:
            continue
        if x <= 2 or x + box_w >= w - 2:
            continue

        fill_ratio = area / max(box_w * box_h, 1)
        if fill_ratio < 0.08:
            continue

        component = np.zeros_like(road)
        component[labels == label] = 255
        component = cv2.dilate(
            component,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)),
            iterations=2,
        )
        contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(intruders, contours, -1, 255, thickness=cv2.FILLED)

    intruders = cv2.morphologyEx(
        intruders,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)),
        iterations=1,
    )
    return cv2.bitwise_and(intruders, road_band)


def analyze_image(path: Path):
    """处理单张图片，返回每个阶段图像和量化指标。"""
    original = read_image(path)
    resized, filtered, enhanced = preprocess(original)

    hsv = cv2.cvtColor(enhanced, cv2.COLOR_BGR2HSV)
    focus_mask = focus_area_mask(enhanced.shape, 0.30)
    gray, edges, texture = get_edge_and_texture(enhanced)

    vegetation = clean_mask(hsv_mask(hsv, "vegetation"), 5, 350)
    sky = hsv_mask(hsv, "sky_blue")

    road = road_by_bottom_color(hsv, focus_mask, vegetation, sky)
    expected_road, blockages = get_road_blockages(road)

    # 道路断裂和道路内部独立目标，都会影响实际通行。
    intruders = detect_intruders_on_road(enhanced, road, expected_road)
    obstacle = cv2.bitwise_or(blockages, intruders)
    safe_area = cv2.bitwise_and(road, cv2.bitwise_not(obstacle))
    safe_area = clean_mask(safe_area, 9, 800, close_times=2)

    # HSV分类显示：蓝色=道路，绿色=植被，红色=阻碍连通区域。
    hsv_class = np.zeros_like(enhanced)
    hsv_class[vegetation > 0] = (30, 210, 30)
    hsv_class[road > 0] = (255, 150, 0)
    hsv_class[obstacle > 0] = (0, 0, 255)

    overlay = make_overlay(enhanced, hsv_class, obstacle, safe_area)
    metrics = get_area_metrics(road, obstacle, safe_area, focus_mask, expected_road)

    save_results(path, {
        "filtered": filtered,
        "hsv_class": hsv_class,
        "edges": cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR),
        "obstacle": cv2.cvtColor(obstacle, cv2.COLOR_GRAY2BGR),
        "safe_area": cv2.cvtColor(safe_area, cv2.COLOR_GRAY2BGR),
        "overlay": overlay,
    })

    return {
        "原始图": resized,
        "高斯滤波后": filtered,
        "HSV地形分类": hsv_class,
        "灰度边缘检测": cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR),
        "障碍物区域": make_color_mask(obstacle, (0, 0, 255), enhanced.shape),
        "安全区域Mask": make_color_mask(safe_area, (0, 255, 180), enhanced.shape),
        "最终叠加结果": overlay,
        "judgment": metrics,
    }


def make_overlay(image, terrain_color, obstacle, safe_area):
    terrain_overlay = cv2.addWeighted(image, 0.62, terrain_color, 0.48, 0)
    safe_layer = make_color_mask(safe_area, (0, 255, 180), image.shape)
    obstacle_layer = make_color_mask(obstacle, (0, 0, 255), image.shape)

    overlay = cv2.addWeighted(terrain_overlay, 0.78, safe_layer, 0.58, 0)
    overlay = cv2.addWeighted(overlay, 0.82, obstacle_layer, 0.58, 0)
    return overlay


def get_area_metrics(road, obstacle, safe_area, focus_mask, expected_road):
    total = max(np.count_nonzero(focus_mask), 1)
    expected_total = max(np.count_nonzero(expected_road), 1)
    road_ratio = np.count_nonzero(cv2.bitwise_and(road, focus_mask)) / total
    obstacle_ratio = np.count_nonzero(obstacle) / expected_total
    safe_ratio = np.count_nonzero(cv2.bitwise_and(safe_area, focus_mask)) / total

    h, w = focus_mask.shape[:2]
    ys = np.where(road > 0)[0]
    if len(ys) > 0:
        road_top = int(np.min(ys))
        start_y = int(h * 0.30)
        vertical_connect = (h - road_top) / max(h - start_y, 1)
    else:
        vertical_connect = 0

    center_mask = np.zeros_like(focus_mask)
    center_mask[int(h * 0.50):, int(w * 0.25):int(w * 0.75)] = 255
    center_total = max(np.count_nonzero(center_mask), 1)
    center_safe = np.count_nonzero(cv2.bitwise_and(safe_area, center_mask)) / center_total

    return (
        f"道路占比：{road_ratio:.1%}    "
        f"纵向连通度：{vertical_connect:.1%}    "
        f"阻断占比：{obstacle_ratio:.1%}    "
        f"安全通行区域占比：{safe_ratio:.1%}    "
        f"中心通道安全占比：{center_safe:.1%}"
    )


def save_results(path, images):
    stem = path.stem
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for name, image in images.items():
        write_image(RESULTS_DIR / f"result_{stem}_{name}.png", image)


# ---------- GUI 显示 ----------

class TerrainApp:
    def __init__(self, root):
        self.root = root
        self.root.title("自然地形安全可通行区域仿真系统")
        self.root.geometry("1380x880")
        self.root.minsize(1100, 760)

        self.image_paths = []
        self.current_index = 0
        self.photo_refs = []
        self.image_labels = []

        self.build_ui()
        self.load_folder(DATA_DIR)

    def build_ui(self):
        top = tk.Frame(self.root)
        top.pack(fill="x", padx=10, pady=8)

        tk.Button(top, text="选择图片文件夹", command=self.choose_folder, width=16).pack(side="left")
        tk.Button(top, text="上一张", command=self.previous_image, width=10).pack(side="left", padx=(12, 4))
        tk.Button(top, text="下一张", command=self.next_image, width=10).pack(side="left", padx=4)

        self.status_var = tk.StringVar(value="未选择图片文件夹")
        tk.Label(top, textvariable=self.status_var, anchor="w", font=("Microsoft YaHei", 10)).pack(side="left", fill="x", expand=True, padx=14)

        self.grid_frame = tk.Frame(self.root)
        self.grid_frame.pack(fill="both", expand=True, padx=10, pady=4)
        self.build_image_grid()

        bottom = tk.Frame(self.root)
        bottom.pack(fill="x", padx=10, pady=8)

        self.judgment_var = tk.StringVar(value="请选择图片文件夹后进行仿真。底部将显示道路占比、纵向连通度、阻断占比等量化指标。")
        tk.Label(
            bottom,
            textvariable=self.judgment_var,
            wraplength=1320,
            justify="left",
            font=("Microsoft YaHei", 12),
            fg="#12355B",
        ).pack(anchor="w")

    def build_image_grid(self):
        titles = ["原始图", "高斯滤波后", "HSV地形分类", "灰度边缘检测", "障碍物区域", "安全区域Mask", "最终叠加结果"]
        positions = [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 2)]

        for row in range(2):
            self.grid_frame.rowconfigure(row, weight=1, uniform="image_rows")
        for col in range(4):
            self.grid_frame.columnconfigure(col, weight=1, uniform="image_cols")

        for title, (row, col) in zip(titles, positions):
            item = tk.Frame(self.grid_frame, bd=1, relief="solid", bg="#F8FAFC")
            item.grid(row=row, column=col, padx=5, pady=5, sticky="nsew")
            item.rowconfigure(1, weight=1)
            item.columnconfigure(0, weight=1)

            tk.Label(item, text=title, font=("Microsoft YaHei", 10, "bold"), bg="#E8EEF5").grid(row=0, column=0, sticky="ew")
            image_label = tk.Label(item, bg="#FFFFFF")
            image_label.grid(row=1, column=0, sticky="nsew", padx=3, pady=3)
            self.image_labels.append((title, image_label))

    def choose_folder(self):
        folder = filedialog.askdirectory(initialdir=str(DATA_DIR), title="选择包含图片的文件夹")
        if folder:
            self.load_folder(Path(folder))

    def load_folder(self, folder: Path):
        if not folder.exists():
            return
        self.image_paths = [p for p in sorted(folder.iterdir()) if p.suffix.lower() in IMAGE_SUFFIXES and not p.name.startswith("result_")]
        self.current_index = 0

        if not self.image_paths:
            self.status_var.set("该文件夹中没有可处理图片")
            self.judgment_var.set("请选择包含 jpg、png 或 bmp 图片的文件夹。")
            return

        self.process_current_image()

    def previous_image(self):
        if not self.image_paths:
            return
        self.current_index = (self.current_index - 1) % len(self.image_paths)
        self.process_current_image()

    def next_image(self):
        if not self.image_paths:
            return
        self.current_index = (self.current_index + 1) % len(self.image_paths)
        self.process_current_image()

    def process_current_image(self):
        path = self.image_paths[self.current_index]
        try:
            result = analyze_image(path)
        except Exception as exc:
            messagebox.showerror("处理失败", str(exc))
            return

        self.show_images(result)
        self.status_var.set(f"当前图片：{self.current_index + 1}/{len(self.image_paths)}  {path.name}")
        self.judgment_var.set(result["judgment"])

    def show_images(self, result):
        self.photo_refs.clear()
        for title, label in self.image_labels:
            photo = self.to_photo_image(result[title], label)
            self.photo_refs.append(photo)
            label.config(image=photo)

    @staticmethod
    def to_photo_image(bgr_image, label):
        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb)

        label.update_idletasks()
        max_w = max(label.winfo_width() - 8, 260)
        max_h = max(label.winfo_height() - 8, 180)
        pil_image.thumbnail((max_w, max_h))
        return ImageTk.PhotoImage(pil_image)


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    root = tk.Tk()
    TerrainApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()











