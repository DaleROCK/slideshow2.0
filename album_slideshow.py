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

def photo_info(path):
    im = Image.open(path)
    try:
        im.draft("RGB", (512, 512))
    except Exception:
        pass
    im = ImageOps.exif_transpose(im).convert("RGB")
    im.thumbnail((256, 256))
    return dict(path=path, aspect=im.width / im.height, thumb=im)

def box_dims(a, bw, bh, H):
    b = 0.022 * H
    bot = 2.4 * b
    pw = min(bw - 2 * b, a * (bh - b - bot))
    return int(pw), int(pw / a), int(b), int(bot)

class Tile:
    def __init__(self, m):
        im = ImageOps.exif_transpose(Image.open(m["path"])).convert("RGB")
        pw, ph, b, bot, sp = m["pw"], m["ph"], m["b"], m["bot"], m["sp"]
        im = ImageOps.fit(im, (pw, ph), Image.LANCZOS)
        ow, oh = m["ow"], m["oh"]
        w, h = ow + 2 * sp, oh + 2 * sp
        t = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        sh = Image.new("L", (w, h), 0)
        ImageDraw.Draw(sh).rectangle([sp + sp // 6, sp + sp // 3, sp + ow + sp // 6, sp + oh + sp // 3], fill=170)
        sh = sh.filter(ImageFilter.GaussianBlur(sp / 2.2))
        t.paste((0, 0, 0, 255), (0, 0), sh)
        t.alpha_composite(Image.new("RGBA", (ow, oh), (248, 246, 240, 255)), (sp, sp))
        mk = Image.new("L", (pw, ph), 0)
        ImageDraw.Draw(mk).rounded_rectangle([0, 0, pw - 1, ph - 1], radius=max(2, b // 2), fill=255)
        t.paste(im, (sp + b, sp + b), mk)
        a = np.asarray(t).copy()
        a[..., :3] = (a[..., :3].astype(np.uint16) * a[..., 3:4] // 255).astype(np.uint8)
        self.lv = [(1.0, a)]
        s = 1.0
        while s / 2 >= 0.15 and min(self.lv[-1][1].shape[:2]) > 80:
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

def draw_tile(frame, slot, m, pos, rot, cam, blur):
    H, W = frame.shape[:2]
    cx, cy, z = cam
    cs, sn = math.cos(rot), math.sin(rot)
    def geo(s, w, h):
        A = np.array([[cs, -sn], [sn, cs]]) * (z / s)
        c = np.array([w / 2.0, h / 2.0])
        t = np.array([W / 2.0 + z * (pos[0] - cx), H / 2.0 + z * (pos[1] - cy)]) - A @ c
        return A, t
    A, t = geo(1.0, m["w"], m["h"])
    co = np.array([[0, 0], [m["w"], 0], [m["w"], m["h"]], [0, m["h"]]]) @ A.T + t
    x0, y0 = np.floor(co.min(0)).astype(int); x1, y1 = np.ceil(co.max(0)).astype(int)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 <= x0 or y1 <= y0:
        return
    if slot[0] is None:
        slot[0] = Tile(m)
    T = slot[0]
    def patch(soft):
        s, arr = T.pick(z, soft)
        h, w = arr.shape[:2]
        A2, t2 = geo(s, w, h)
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

def make_photo_table(W, H, thumbs, rng):
    q = 4
    sw, sh = W // q, H // q
    Cw, Ch = int(sw * 1.9), int(sh * 1.9)
    base = np.mean([np.asarray(t.resize((1, 1))).reshape(3) for t in thumbs], 0) * 0.3
    canvas = Image.new("RGB", (3 * Cw, 3 * Ch), tuple(int(x) for x in base))
    for _ in range(46):
        im = rng.choice(thumbs)
        tw = int(sw * rng.uniform(0.28, 0.5))
        im = im.resize((tw, max(2, int(tw * im.height / im.width))))
        bw = max(2, int(tw * 0.04))
        fr = Image.new("RGB", (im.width + 2 * bw, im.height + 2 * bw), (240, 238, 232))
        fr.paste(im, (bw, bw))
        fr = fr.convert("RGBA").rotate(rng.uniform(-30, 30), expand=True, resample=Image.BICUBIC)
        x, y = rng.randint(0, Cw), rng.randint(0, Ch)
        for i in range(3):
            for j in range(3):
                canvas.paste(fr, (x + i * Cw - fr.width // 2, y + j * Ch - fr.height // 2), fr)
    img = canvas.filter(ImageFilter.GaussianBlur(sw * 0.012))
    arr = np.asarray(img).astype(np.float32) * 0.62
    return np.clip(arr, 0, 255).astype(np.uint8), Cw, Ch, q

def amb_image(thumbs):
    parts = []
    for t in thumbs:
        parts.append(np.asarray(ImageOps.fit(t, (64 // len(thumbs), 36), Image.BILINEAR)).astype(np.float32))
    return np.concatenate(parts, 1) if len(parts) > 1 else np.asarray(ImageOps.fit(thumbs[0], (64, 36), Image.BILINEAR)).astype(np.float32)

def build_plan(paths, W, H, hold, move, rng, shuffle, pairs, bgstyle):
    infos = []
    for p in paths:
        try:
            infos.append(photo_info(p))
        except Exception:
            pass
    if shuffle:
        rng.shuffle(infos)
    groups, pend = [], None
    for inf in infos:
        if pairs and inf["aspect"] < 0.9:
            if pend is None:
                pend = inf
            else:
                groups.append([pend, inf]); pend = None
        else:
            groups.append([inf])
    if pend:
        groups.append([pend])
    gap = int(0.02 * W)
    tiles, slides = [], []
    for g in groups:
        idx = []
        if len(g) == 2:
            bw = (0.94 * W - gap) / 2
        else:
            bw = 0.94 * W
        for inf in g:
            a = min(0.95, max(0.6, inf["aspect"])) if len(g) == 2 else min(1.78, max(0.56, inf["aspect"]))
            pw, ph, b, bot = box_dims(a, bw, 0.94 * H, H)
            sp = int(0.03 * H)
            m = dict(path=inf["path"], pw=pw, ph=ph, b=b, bot=bot, sp=sp, ow=pw + 2 * b, oh=ph + b + bot)
            m["w"], m["h"] = m["ow"] + 2 * sp, m["oh"] + 2 * sp
            idx.append(len(tiles)); tiles.append(m)
        sw_ = sum(tiles[i]["ow"] for i in idx) + gap * (len(idx) - 1)
        sh_ = max(tiles[i]["oh"] for i in idx)
        slides.append(dict(tiles=idx, w=sw_ * 1.03, h=sh_ * 1.03, pair=len(idx) == 2, amb=amb_image([x["thumb"] for x in g])))
    n = len(slides)
    ang = 0.0
    pos = [(0.0, 0.0)]
    for i in range(1, n):
        a, bsl = slides[i - 1], slides[i]
        my, mx = H - a["h"], W - a["w"]
        vert = my <= mx
        if rng.random() < 0.15:
            vert = not vert
        sign = rng.choice([-1, 1])
        base = (math.pi / 2 * sign) if vert else (0 if sign > 0 else math.pi)
        ang = base + rng.uniform(-0.45, 0.45)
        c, s_ = math.cos(ang), math.sin(ang)
        d = min((a["w"] / 2 + bsl["w"] / 2) / max(abs(c), 1e-3), (a["h"] / 2 + bsl["h"] / 2) / max(abs(s_), 1e-3)) * 0.94
        pos.append((pos[-1][0] + c * d, pos[-1][1] + s_ * d))
    for i, sl in enumerate(slides):
        sl["pos"] = pos[i]
        sl["leave"] = None
        sl["extra"] = math.radians(rng.uniform(-10, 10))
        idx = sl["tiles"]
        rot = math.radians(rng.uniform(-1.5, 1.5) if len(idx) == 2 else rng.uniform(-4, 4))
        if len(idx) == 2:
            A, B = tiles[idx[0]], tiles[idx[1]]
            tot = A["ow"] + gap + B["ow"]
            A["pos"] = (pos[i][0] - tot / 2 + A["ow"] / 2, pos[i][1] + rng.uniform(-.012, .012) * H)
            B["pos"] = (pos[i][0] + tot / 2 - B["ow"] / 2, pos[i][1] + rng.uniform(-.012, .012) * H)
            A["rot"], B["rot"] = rot, -rot * rng.uniform(.5, 1.5)
        else:
            tiles[idx[0]]["pos"] = pos[i]
            tiles[idx[0]]["rot"] = rot
        for j in idx:
            tiles[j]["slide"] = i
    segs = []
    t = 0.0
    f0 = (pos[0][0], pos[0][1], 1.0)
    segs.append(dict(t0=0, t1=2.0, kind="move", a=(pos[0][0], pos[0][1], 0.55 if bgstyle == "photos" else 0.85), b=f0, k=0, dip=0))
    t = 2.0
    for i in range(n):
        f = (pos[i][0], pos[i][1], 1.0)
        h_ = hold * (1.4 if slides[i]["pair"] else 1.0)
        segs.append(dict(t0=t, t1=t + h_, kind="hold", a=f, b=f, k=i, dip=0, drift=0.035))
        t += h_
        if i < n - 1:
            big = bgstyle == "photos" and (i % 8 == 7)
            d = move + (0.7 if big else 0)
            nx = (pos[i + 1][0], pos[i + 1][1], 1.0)
            segs.append(dict(t0=t, t1=t + d, kind="move", a=f, b=nx, k=i, dip=0.95 if big else 0.0))
            dx, dy = pos[i][0] - pos[i + 1][0], pos[i][1] - pos[i + 1][1]
            a = math.atan2(dy, dx) + rng.uniform(-0.5, 0.5)
            slides[i]["leave"] = (t, d * 0.85, math.cos(a), math.sin(a), 0.6 * W)
            t += d
    f = (pos[-1][0], pos[-1][1], 1.0)
    end = (pos[-1][0], pos[-1][1], 0.9)
    segs.append(dict(t0=t, t1=t + 1.8, kind="move", a=f, b=end, k=n - 1, dip=0))
    t += 1.8
    segs.append(dict(t0=t, t1=t + 0.8, kind="hold", a=end, b=end, k=n - 1, dip=0, drift=0))
    t += 0.8
    return tiles, slides, segs, t, infos

def cam_at(seg, t):
    u = (t - seg["t0"]) / max(1e-6, seg["t1"] - seg["t0"])
    u = min(1, max(0, u))
    if seg["kind"] == "hold":
        x, y, z = seg["a"]
        return (x, y, z * (1 + seg.get("drift", 0) * u)), 0.0
    e = smooth(u)
    ax, ay, az = seg["a"]; bx, by, bz = seg["b"]
    lz = math.log(az) + (math.log(bz) - math.log(az)) * e - seg["dip"] * math.sin(math.pi * e)
    return (ax + (bx - ax) * e, ay + (by - ay) * e, math.exp(lz)), e

def render(folder, outdir, res, fps, hold, move, bgstyle, shuffle, seed, music, progress, log, pairs=True):
    paths = sorted(p for p in glob.glob(os.path.join(folder, "*")) if p.lower().endswith(EXT) and not os.path.basename(p).startswith("."))
    if len(paths) < 2:
        raise RuntimeError("В папке нужно минимум 2 фото")
    W, H = RES[res]
    rng = random.Random(seed if seed else None)
    log("Читаю фото...")
    tiles, slides, segs, total, infos = build_plan(paths, W, H, hold, move, rng, shuffle, pairs, bgstyle)
    n = len(slides)
    nframes = int(total * fps)
    log("Фото: %d, слайдов: %d, длина: %.1f с" % (len(infos), n, total))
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
    if bgstyle == "photos":
        bg, Cw, Ch, q = make_photo_table(W, H, [i["thumb"] for i in infos], rng)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    vs = 0.0 if bgstyle == "white" else 0.35
    vig = (1 - vs * (((xx / W - .5) ** 2 + (yy / H - .5) ** 2) * 2.2))[..., None].astype(np.float32)
    cache = {}
    si = 0
    for f in range(nframes):
        t = f / fps
        while si < len(segs) - 1 and t >= segs[si]["t1"]:
            si += 1
        seg = segs[si]
        cam, e = cam_at(seg, t)
        k = seg["k"]
        if bgstyle == "photos":
            ox = (cam[0] * 0.08 / q + t * 1.2) % Cw
            oy = (cam[1] * 0.08 / q + t * 0.6) % Ch
            M = np.float32([[q, 0, -(Cw + ox) * q], [0, q, -(Ch + oy) * q]])
            frame = cv2.warpAffine(bg, M, (W, H), flags=cv2.INTER_LINEAR).astype(np.float32)
        elif bgstyle == "ambilight":
            a = slides[k]["amb"]
            if seg["kind"] == "move" and k < n - 1 and seg["b"][2] == 1.0 and seg["t1"] - seg["t0"] > 0.5 and seg["a"][:2] != seg["b"][:2]:
                a = a * (1 - e) + slides[k + 1]["amb"] * e
            frame = cv2.resize(a.astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC) * 0.8
        else:
            c = 14.0 if bgstyle == "black" else 238.0
            frame = np.full((H, W, 3), c, np.float32)
        lo, hi = max(0, k - 3), min(n - 1, k + 8)
        for j in range(hi, lo - 1, -1):
            sl = slides[j]
            ox_ = oy_ = 0.0
            ex = 0.0
            lv = sl["leave"]
            if lv and t > lv[0]:
                u = smooth((t - lv[0]) / lv[1])
                ox_, oy_ = lv[2] * lv[4] * u, lv[3] * lv[4] * u
                ex = sl["extra"] * u
            for ti in sl["tiles"]:
                m = tiles[ti]
                px, py = m["pos"][0] + ox_, m["pos"][1] + oy_
                sx = W / 2 + cam[2] * (px - cam[0]); sy = H / 2 + cam[2] * (py - cam[1])
                dn = math.hypot((sx - W / 2) / W, (sy - H / 2) / W)
                blur = 0.92 * smooth((dn - 0.36) / 0.5)
                draw_tile(frame, cache.setdefault(ti, [None]), m, (px, py), m["rot"] + ex, cam, blur)
        for ti in [x for x in cache if tiles[x]["slide"] < k - 4 or tiles[x]["slide"] > k + 9]:
            del cache[ti]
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
             hold=tk.DoubleVar(value=1.5), move=tk.DoubleVar(value=1.6), bg=tk.StringVar(value="ambilight"),
             shuffle=tk.BooleanVar(value=True), pairs=tk.BooleanVar(value=True), seed=tk.StringVar(value=""), music=tk.StringVar())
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
    row(6, "Фон", ttk.Combobox(r, textvariable=v["bg"], values=["ambilight", "photos", "black", "white"], state="readonly"))
    f7 = ttk.Frame(r); ttk.Checkbutton(f7, text="Случайный порядок", variable=v["shuffle"]).pack(side="left"); ttk.Checkbutton(f7, text="Пары вертикальных фото", variable=v["pairs"]).pack(side="left"); row(7, "Опции", f7)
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
                   lambda x: r.after(0, pb.configure, {"value": x}), lambda s: r.after(0, st.set, s), pairs=v["pairs"].get())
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
