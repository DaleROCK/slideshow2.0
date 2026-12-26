
import os, sys, math, random, subprocess, threading, time, glob
import numpy as np, cv2
from PIL import Image, ImageOps, ImageDraw, ImageFilter
try:
    import pillow_heif; pillow_heif.register_heif_opener()
except Exception:
    pass

EXT = (".jpg", ".jpeg", ".png", ".webp", ".heic", ".bmp", ".tif", ".tiff")
RES = {"1280x720": (1280, 720), "1920x1080": (1920, 1080), "3840x2160": (3840, 2160)}


def base_dir():
    if getattr(sys, "frozen", False):
        d = os.path.dirname(sys.executable)
        for _ in range(3):
            d = os.path.dirname(d)
        return d
    return os.path.dirname(os.path.abspath(__file__))

def smooth(u):
    u = min(1.0, max(0.0, u))
    return 0.3 * u + 0.7 * (u * u * (3 - 2 * u))

def photo_size(path):
    im = Image.open(path)
    w, h = im.size
    try:
        if im.getexif().get(274) in (5, 6, 7, 8):
            w, h = h, w
    except Exception:
        pass
    return w, h

def tile_dims(aspect, L):
    aspect = min(1.5, max(2 / 3.0, aspect))
    if aspect >= 1:
        pw, ph = L, L / aspect
    else:
        pw, ph = L * aspect, L
    b = 0.028 * L
    return aspect, int(pw), int(ph), int(b), int(b * 2.8)

class Tile:
    def __init__(self, path, L, zmin):
        im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        asp, pw, ph, b, bot = tile_dims(im.width / im.height, L)
        im = ImageOps.fit(im, (pw, ph), Image.LANCZOS)
        sp = int(0.045 * L)
        ow, oh = pw + 2 * b, ph + b + bot
        w, h = ow + 2 * sp, oh + 2 * sp
        t = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        sh = Image.new("L", (w, h), 0)
        ImageDraw.Draw(sh).rectangle([sp + int(.008 * L), sp + int(.016 * L), sp + ow + int(.008 * L), sp + oh + int(.016 * L)], fill=170)
        sh = sh.filter(ImageFilter.GaussianBlur(0.017 * L))
        t.paste((0, 0, 0, 255), (0, 0), sh)
        paper = Image.new("RGBA", (ow, oh), (248, 246, 240, 255))
        t.alpha_composite(paper, (sp, sp))
        m = Image.new("L", (pw, ph), 0)
        ImageDraw.Draw(m).rounded_rectangle([0, 0, pw - 1, ph - 1], radius=int(0.012 * L), fill=255)
        t.paste(im, (sp + b, sp + b), m)
        a = np.asarray(t).copy()
        a[..., :3] = (a[..., :3].astype(np.uint16) * a[..., 3:4] // 255).astype(np.uint8)
        self.lv = [(1.0, a)]
        s = 1.0
        while s / 2 >= zmin / 1.5 and min(self.lv[-1][1].shape[:2]) > 80:
            s /= 2
            self.lv.append((s, cv2.resize(a, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)))
        self.soft = {}
    def pick(self, z, soft):
        cand = [i for i, (s, _) in enumerate(self.lv) if s >= z]
        i = cand[-1] if cand else 0
        s, a = self.lv[i]
        if soft:
            if i not in self.soft:
                h, w = a.shape[:2]
                sm = cv2.resize(a, (max(2, w // 8), max(2, h // 8)), interpolation=cv2.INTER_AREA)
                self.soft[i] = cv2.resize(sm, (w, h), interpolation=cv2.INTER_LINEAR)
            a = self.soft[i]
        return s, a

def tile_matrix(dimw, dimh, pos, rot, cam, W, H):
    cx, cy, z = cam
    cs, sn = math.cos(rot), math.sin(rot)
    return z, cs, sn

def draw_tile(frame, tile, meta, pos, rot, cam, blur):
    W, H = frame.shape[1], frame.shape[0]
    cx, cy, z = cam
    cs, sn = math.cos(rot), math.sin(rot)
    def bbox(s, w, h):
        k = z / s
        A = np.array([[cs, -sn], [sn, cs]]) * k
        c = np.array([w / 2.0, h / 2.0])
        t = np.array([W / 2.0 + z * (pos[0] - cx), H / 2.0 + z * (pos[1] - cy)]) - A @ c
        co = np.array([[0, 0], [w, 0], [w, h], [0, h]]) @ A.T + t
        return A, t, co
    s0 = 1.0
    A, t, co = bbox(s0, meta["w"], meta["h"])
    x0, y0 = np.floor(co.min(0)).astype(int); x1, y1 = np.ceil(co.max(0)).astype(int)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 <= x0 or y1 <= y0:
        return
    if tile[0] is None:
        tile[0] = Tile(meta["path"], meta["L"], meta["zmin"])
    T = tile[0]
    def patch(soft):
        s, arr = T.pick(z, soft)
        h, w = arr.shape[:2]
        A2, t2, _ = bbox(s, w, h)
        M = np.float32([[A2[0, 0], A2[0, 1], t2[0] - x0], [A2[1, 0], A2[1, 1], t2[1] - y0]])
        return cv2.warpAffine(arr, M, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0)).astype(np.float32)
    if blur < 0.03:
        p = patch(False)
    elif blur > 0.97:
        p = patch(True)
    else:
        p = patch(False) * (1 - blur) + patch(True) * blur
    a = p[..., 3:4] / 255.0
    roi = frame[y0:y1, x0:x1]
    roi *= (1 - a)
    roi += p[..., :3]

def make_bg(W, H, style, paths, rng):
    q = 4
    sw, sh = W // q, H // q
    Cw, Ch = int(sw * 1.9), int(sh * 1.9)
    canvas = Image.new("RGB", (3 * Cw, 3 * Ch), (30, 24, 28))
    cols = []
    if style == "photos":
        pick = [rng.choice(paths) for _ in range(14)]
        for p in pick:
            try:
                im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
            except Exception:
                continue
            im.thumbnail((int(sw * rng.uniform(.4, .65)), int(sw * rng.uniform(.4, .65))))
            cols.append(np.asarray(im.resize((1, 1))).reshape(3))
            bw = max(2, int(im.width * 0.05))
            fr = Image.new("RGB", (im.width + 2 * bw, im.height + 2 * bw), (245, 243, 236))
            fr.paste(im, (bw, bw))
            fr = fr.convert("RGBA").rotate(rng.uniform(-28, 28), expand=True, resample=Image.BICUBIC)
            x, y = rng.randint(0, Cw), rng.randint(0, Ch)
            for i in range(3):
                for j in range(3):
                    canvas.paste(fr, (x + i * Cw - fr.width // 2 + Cw // 2 * 0, y + j * Ch - fr.height // 2), fr)
    base = np.mean(cols, 0) * 0.30 if cols else np.array([28, 30, 40])
    arr = np.asarray(canvas).astype(np.float32)
    mask = (arr.sum(2) == (30 + 24 + 28))[..., None]
    arr = np.where(mask, base[None, None, :], arr)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(sw * 0.03))
    arr = np.asarray(img).astype(np.float32) * 0.62 + base[None, None, :] * 0.38
    return np.clip(arr, 0, 255).astype(np.uint8), Cw, Ch, q

def build_plan(paths, W, H, hold, move, rng, shuffle):
    P = list(paths)
    if shuffle:
        rng.shuffle(P)
    L = int(W * 0.75)
    meta = []
    for p in P:
        try:
            w, h = photo_size(p)
        except Exception:
            continue
        asp, pw, ph, b, bot = tile_dims(w / h, L)
        sp = int(0.045 * L)
        ow, oh = pw + 2 * b, ph + b + bot
        meta.append(dict(path=p, L=L, w=ow + 2 * sp, h=oh + 2 * sp, ow=ow, oh=oh, zmin=0.2))
    n = len(meta)
    ang = rng.uniform(0, 6.28)
    pos = [(0.0, 0.0)]
    for i in range(1, n):
        ang += rng.uniform(-1.1, 1.1)
        mm = 0.5 * ((meta[i]["ow"] + meta[i]["oh"]) / 2 + (meta[i - 1]["ow"] + meta[i - 1]["oh"]) / 2)
        st = mm * rng.uniform(0.62, 0.8)
        pos.append((pos[-1][0] + math.cos(ang) * st * 1.15, pos[-1][1] + math.sin(ang) * st * 0.9))
    for i, m in enumerate(meta):
        m["pos"] = pos[i]
        m["rot"] = math.radians(rng.uniform(-8, 8))
        m["zf"] = min(0.72 * W / m["ow"], 0.82 * H / m["oh"])
        m["leave"] = None
        m["extra"] = math.radians(rng.uniform(-9, 9))
    segs = []
    t = 0.0
    z0 = meta[0]["zf"]
    start = (pos[0][0], pos[0][1], z0 * 0.42)
    fcs = (pos[0][0], pos[0][1], z0)
    segs.append(dict(t0=0, t1=2.2, kind="move", a=start, b=fcs, k=0, dip=0))
    t = 2.2
    for i in range(n):
        f = (pos[i][0], pos[i][1], meta[i]["zf"])
        segs.append(dict(t0=t, t1=t + hold, kind="hold", a=f, b=f, k=i, dip=0, drift=0.04))
        t += hold
        if i < n - 1:
            big = (i % 6 == 5) or rng.random() < 0.12
            d = move + (0.6 if big else 0)
            nx = (pos[i + 1][0], pos[i + 1][1], meta[i + 1]["zf"])
            segs.append(dict(t0=t, t1=t + d, kind="move", a=f, b=nx, k=i, dip=1.0 if big else 0.42))
            dx, dy = pos[i][0] - pos[i + 1][0], pos[i][1] - pos[i + 1][1]
            r = math.hypot(dx, dy) or 1
            a = math.atan2(dy, dx) + rng.uniform(-0.5, 0.5)
            meta[i]["leave"] = (t, d * 0.85, math.cos(a), math.sin(a), 1.15 * meta[i]["ow"])
            t += d
    f = (pos[-1][0], pos[-1][1], meta[-1]["zf"])
    end = (pos[-1][0], pos[-1][1], meta[-1]["zf"] * 0.4)
    segs.append(dict(t0=t, t1=t + 2.5, kind="move", a=f, b=end, k=n - 1, dip=0))
    t += 2.5
    segs.append(dict(t0=t, t1=t + 1.2, kind="hold", a=end, b=end, k=n - 1, dip=0, drift=0))
    t += 1.2
    return meta, segs, t

def cam_at(seg, t):
    u = (t - seg["t0"]) / max(1e-6, seg["t1"] - seg["t0"])
    u = min(1, max(0, u))
    if seg["kind"] == "hold":
        x, y, z = seg["a"]
        return (x, y, z * (1 + seg.get("drift", 0) * u))
    e = smooth(u)
    ax, ay, az = seg["a"]; bx, by, bz = seg["b"]
    lz = math.log(az) + (math.log(bz) - math.log(az)) * e - seg["dip"] * math.sin(math.pi * e)
    return (ax + (bx - ax) * e, ay + (by - ay) * e, math.exp(lz))

def render(folder, outdir, res, fps, hold, move, bgstyle, shuffle, seed, music, progress, log):
    paths = sorted(p for p in glob.glob(os.path.join(folder, "*")) if p.lower().endswith(EXT))
    if len(paths) < 2:
        raise RuntimeError("В папке нужно минимум 2 фото")
    W, H = RES[res]
    rng = random.Random(seed if seed else None)
    meta, segs, total = build_plan(paths, W, H, hold, move, rng, shuffle)
    n = len(meta)
    nframes = int(total * fps)
    log("Фото: %d, длина: %.1f с, кадров: %d" % (n, total, nframes))
    try:
        import imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        ff = "ffmpeg"
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, "slideshow_%s.mp4" % time.strftime("%Y%m%d_%H%M%S"))
    cmd = [ff, "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "%dx%d" % (W, H), "-r", str(fps), "-i", "-"]
    if music:
        cmd += ["-i", music, "-map", "0:v", "-map", "1:a", "-shortest", "-c:a", "aac", "-b:a", "192k",
                "-af", "afade=t=out:st=%.2f:d=2" % max(0, total - 2)]
    cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    bg, Cw, Ch, q = make_bg(W, H, bgstyle, [m["path"] for m in meta], rng)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    vig = (1 - 0.5 * (((xx / W - .5) ** 2 + (yy / H - .5) ** 2) * 2.2))[..., None].astype(np.float32)
    cache = {}
    si = 0
    for f in range(nframes):
        t = f / fps
        while si < len(segs) - 1 and t >= segs[si]["t1"]:
            si += 1
        seg = segs[si]
        cam = cam_at(seg, t)
        k = seg["k"]
        ox = (cam[0] * 0.08 / q + t * 1.2) % Cw
        oy = (cam[1] * 0.08 / q + t * 0.6) % Ch
        M = np.float32([[q, 0, -(Cw + ox) * q], [0, q, -(Ch + oy) * q]])
        frame = cv2.warpAffine(bg, M, (W, H), flags=cv2.INTER_LINEAR).astype(np.float32)
        lo, hi = max(0, k - 3), min(n - 1, k + 10)
        for j in range(hi, lo - 1, -1):
            m = meta[j]
            px, py = m["pos"]
            rot = m["rot"]
            lv = m["leave"]
            if lv and t > lv[0]:
                e = smooth((t - lv[0]) / lv[1])
                px += lv[2] * lv[4] * e
                py += lv[3] * lv[4] * e
                rot += m["extra"] * e
            sx = W / 2 + cam[2] * (px - cam[0]); sy = H / 2 + cam[2] * (py - cam[1])
            dn = math.hypot((sx - W / 2) / W, (sy - H / 2) / W)
            blur = 0.92 * smooth((dn - 0.40) / 0.55)
            slot = cache.setdefault(j, [None])
            draw_tile(frame, slot, m, (px, py), rot, cam, blur)
        for j in [x for x in cache if x < k - 4 or x > k + 12]:
            del cache[j]
        frame *= vig
        fade = min(1.0, t / 0.6, (total - t) / 1.0)
        frame *= max(0.0, fade)
        proc.stdin.write(np.clip(frame, 0, 255).astype(np.uint8)[..., ::-1].tobytes())
        if f % 5 == 0:
            progress(f / nframes)
    proc.stdin.close(); proc.wait()
    progress(1.0)
    log("Готово: " + out)
    return out

def gui():
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    r = tk.Tk(); r.title("Photo Album Zoom Slideshow")
    B = base_dir()
    for n in ("Фото", "Результат"):
        try: os.makedirs(os.path.join(B, n), exist_ok=True)
        except Exception: pass
    v = dict(folder=tk.StringVar(value=os.path.join(B, "Фото")), out=tk.StringVar(value=os.path.join(B, "Результат")),
             res=tk.StringVar(value="1920x1080"), fps=tk.StringVar(value="30"),
             hold=tk.DoubleVar(value=1.5), move=tk.DoubleVar(value=1.6), bg=tk.StringVar(value="photos"),
             shuffle=tk.BooleanVar(value=True), seed=tk.StringVar(value=""), music=tk.StringVar())
    def row(i, label, w):
        ttk.Label(r, text=label).grid(row=i, column=0, sticky="w", padx=8, pady=4); w.grid(row=i, column=1, sticky="we", padx=8)
    def pick(var, d=True):
        p = filedialog.askdirectory() if d else filedialog.askopenfilename()
        if p: var.set(p)
    f1 = ttk.Frame(r); ttk.Entry(f1, textvariable=v["folder"], width=40).pack(side="left"); ttk.Button(f1, text="Выбрать", command=lambda: pick(v["folder"])).pack(side="left")
    row(0, "Папка с фото", f1)
    f2 = ttk.Frame(r); ttk.Entry(f2, textvariable=v["out"], width=40).pack(side="left"); ttk.Button(f2, text="Выбрать", command=lambda: pick(v["out"])).pack(side="left")
    row(1, "Куда сохранить", f2)
    row(2, "Разрешение", ttk.Combobox(r, textvariable=v["res"], values=list(RES), state="readonly"))
    row(3, "FPS", ttk.Combobox(r, textvariable=v["fps"], values=["24", "30", "60"], state="readonly"))
    row(4, "Пауза на фото, сек", ttk.Spinbox(r, from_=0.2, to=10, increment=0.1, textvariable=v["hold"]))
    row(5, "Переезд между фото, сек", ttk.Spinbox(r, from_=0.5, to=6, increment=0.1, textvariable=v["move"]))
    row(6, "Фон (photos = из фото)", ttk.Combobox(r, textvariable=v["bg"], values=["photos", "plain"], state="readonly"))
    row(7, "Случайный порядок", ttk.Checkbutton(r, variable=v["shuffle"]))
    row(8, "Seed (пусто = каждый раз новый)", ttk.Entry(r, textvariable=v["seed"]))
    f3 = ttk.Frame(r); ttk.Entry(f3, textvariable=v["music"], width=40).pack(side="left"); ttk.Button(f3, text="Файл", command=lambda: pick(v["music"], False)).pack(side="left")
    row(9, "Музыка (необязательно)", f3)
    pb = ttk.Progressbar(r, maximum=1.0); pb.grid(row=10, column=0, columnspan=2, sticky="we", padx=8, pady=6)
    st = tk.StringVar(value="Готов"); ttk.Label(r, textvariable=st).grid(row=11, column=0, columnspan=2, padx=8)
    btn = ttk.Button(r, text="Генерировать")
    btn.grid(row=12, column=0, columnspan=2, pady=10)
    def work():
        try:
            seed = int(v["seed"].get()) if v["seed"].get().strip() else None
            render(v["folder"].get(), v["out"].get(), v["res"].get(), int(v["fps"].get()), float(v["hold"].get()), float(v["move"].get()),
                   v["bg"].get(), v["shuffle"].get(), seed, v["music"].get() or None,
                   lambda x: r.after(0, pb.configure, {"value": x}), lambda s: r.after(0, st.set, s))
        except Exception as e:
            r.after(0, messagebox.showerror, "Ошибка", str(e)); r.after(0, st.set, "Ошибка")
        finally:
            r.after(0, btn.state, ["!disabled"])
    def go():
        if not v["folder"].get(): messagebox.showwarning("", "Выбери папку с фото"); return
        btn.state(["disabled"]); st.set("Генерация..."); threading.Thread(target=work, daemon=True).start()
    btn.configure(command=go)
    r.mainloop()

if __name__ == "__main__":
    gui()
