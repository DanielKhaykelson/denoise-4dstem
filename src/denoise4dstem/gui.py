"""A small viewer to try the denoisers on a scan and compare one frame before and after.

    python -m denoise4dstem.gui [scan.h5]

Left: the data.  Right: the same frame denoised.  Open a file, set the radial range that holds the reflections (the two
circles on the left image), click a method; when it has run, the right window shows the denoised frame and the left one
is cropped to the same field.  Move the slider or click "Random" to compare other frames; "Save" writes the denoised
cube.  Uses tkinter and matplotlib only.  The denoised frame is flattened (the azimuthal median of each radius is
subtracted) and Friedel-averaged, so it has no direct beam and no diffuse rings.
"""

from __future__ import annotations

import queue
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.colors import LogNorm, Normalize
from matplotlib.figure import Figure

from .api import centre_of, denoise
from .io import FORMATS, as_counts, load_cube, save_cube

METHODS = [
    ("auto", "Auto"),
    ("gaussian", "Gaussian"),
    ("n2n", "N2N"),
    ("blind_patch", "Blind patch"),
    ("n2n_neighbours", "N2N + neighbours"),
    ("n2v", "Noise2Void"),
    ("pca", "PCA"),
    ("nmf", "NMF"),
    ("nlm", "NLM"),
    ("tv", "TV"),
]
CMAPS = ["magma", "viridis", "inferno", "gray", "gray_r", "turbo"]


class App:
    """The viewer window: data and denoised frame side by side, one button per method."""

    def __init__(self, root: tk.Tk, path: str = None):
        self.root, self.frames, self.out, self.centre, self.busy = root, None, None, None, False
        self.q = queue.Queue()  # messages from the worker thread, read by poll()
        root.title("denoise4dstem")
        top = ttk.Frame(root, padding=4)
        top.pack(fill="x")
        ttk.Button(top, text="Open...", command=self.open).pack(side="left")
        self.info = ttk.Label(top, text="no file")
        self.info.pack(side="left", padx=8)
        self.rmin, self.rmax = tk.IntVar(value=36), tk.IntVar(value=103)
        for lab, var in (("r min", self.rmin), ("r max", self.rmax)):
            ttk.Label(top, text=lab).pack(side="left", padx=(8, 2))
            e = ttk.Spinbox(top, from_=1, to=4096, width=5, textvariable=var, command=self.draw)
            e.pack(side="left")
            e.bind("<Return>", lambda _e: self.draw())
        ttk.Button(top, text="Save denoised...", command=self.save).pack(side="right")

        mb = ttk.LabelFrame(root, text="Denoise with", padding=4)
        mb.pack(fill="x", padx=4)
        self.buttons = [ttk.Button(mb, text=lab, command=lambda m=m: self.run(m)) for m, lab in METHODS]
        for b in self.buttons:
            b.pack(side="left", padx=2)

        self.fig = Figure(figsize=(9, 4.6), dpi=100)
        self.axs = self.fig.subplots(1, 2)
        self.fig.subplots_adjust(0.01, 0.01, 0.99, 0.93, 0.02)
        self.canvas = FigureCanvasTkAgg(self.fig, root)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        bot = ttk.Frame(root, padding=4)
        bot.pack(fill="x")
        ttk.Label(bot, text="frame").pack(side="left")
        self.idx = tk.IntVar(value=0)
        self.slider = ttk.Scale(
            bot,
            from_=0,
            to=0,
            orient="horizontal",
            command=lambda v: (self.idx.set(int(float(v))), self.draw()),
        )
        self.slider.pack(side="left", fill="x", expand=True, padx=4)
        self.idx_lab = ttk.Label(bot, text="0", width=12)
        self.idx_lab.pack(side="left")
        ttk.Button(bot, text="Random", command=self.random).pack(side="left", padx=4)

        view = ttk.Frame(root, padding=4)
        view.pack(fill="x")
        ttk.Label(view, text="max (% of brightest)").pack(side="left")
        self.vmax = tk.DoubleVar(value=100.0)
        ttk.Scale(
            view, from_=1, to=100, orient="horizontal", variable=self.vmax, command=lambda _v: self.draw()
        ).pack(side="left", fill="x", expand=True, padx=4)
        self.log = tk.BooleanVar(value=False)
        ttk.Checkbutton(view, text="log", variable=self.log, command=self.draw).pack(side="left", padx=4)
        self.cmap = tk.StringVar(value=CMAPS[0])
        cb = ttk.Combobox(view, values=CMAPS, textvariable=self.cmap, width=8, state="readonly")
        cb.pack(side="left")
        cb.bind("<<ComboboxSelected>>", lambda _e: self.draw())
        self.status = ttk.Label(root, text="Open a 4D-STEM file to start.", padding=4, anchor="w")
        self.status.pack(fill="x")
        self.draw()
        self.poll()
        if path:
            self.load(path)

    # ---- data -------------------------------------------------------------------------------------------------------
    def open(self) -> None:
        """Ask for a file and load it."""
        p = filedialog.askopenfilename(
            filetypes=[("4D-STEM data", " ".join("*" + e for e in FORMATS)), ("all files", "*.*")]
        )
        if p:
            self.load(p)

    def load(self, path: str, scan_shape=None) -> None:
        """Read a scan; asks for the scan shape if the file holds a stack of frames."""
        try:
            f = load_cube(path, scan_shape)
        except ValueError as e:
            if "scan_shape" not in str(e):
                messagebox.showerror("Cannot read file", str(e))
                return
            s = self.ask("Scan shape", "%s\n\nScan shape as  ny, nx :" % e)
            if s:
                try:
                    self.load(path, tuple(int(v) for v in s.replace("x", ",").split(",")))
                except Exception as e2:
                    messagebox.showerror("Cannot read file", str(e2))
            return
        except Exception as e:
            messagebox.showerror("Cannot read file", str(e))
            return
        self.frames, self.out, self.path = f, None, path
        ny, nx, H, W = f.shape
        self.centre = centre_of(f)
        self.rmax.set(int(min(self.rmax.get(), min(H, W) // 2 - 2, min(self.centre) - 1)))
        self.rmin.set(int(min(self.rmin.get(), self.rmax.get() - 12)))
        self.slider.configure(to=ny * nx - 1)
        self.idx.set(0)
        self.slider.set(0)
        self.info.configure(
            text="%s   scan %d x %d, frames %d x %d, %s"
            % (path.replace("\\", "/").split("/")[-1], ny, nx, H, W, f.dtype)
        )
        self.say("Loaded.  Set r min / r max so the circles enclose the reflections, then click a method.")
        self.draw()

    def ask(self, title: str, text: str):
        """Ask the user for a line of text."""
        from tkinter import simpledialog

        return simpledialog.askstring(title, text, parent=self.root)

    def random(self) -> None:
        """Show a random frame."""
        if self.frames is not None:
            i = int(np.random.randint(self.frames.shape[0] * self.frames.shape[1]))
            self.idx.set(i)
            self.slider.set(i)
            self.draw()

    # ---- denoising --------------------------------------------------------------------------------------------------
    def run(self, method: str, wait: bool = False) -> None:
        """Denoise the whole scan with one method in a background thread."""
        if self.frames is None or self.busy:
            return
        rmin, rmax = self.rmin.get(), self.rmax.get()
        if rmax - rmin < 12:
            messagebox.showerror("Radial range", "r max must be at least 12 px larger than r min.")
            return
        self.busy = True
        for b in self.buttons:
            b.state(["disabled"])
        self.say("%s: preparing ..." % method)

        def work():
            try:
                out = denoise(
                    as_counts(np.asarray(self.frames)),
                    method=method,
                    rmin=rmin,
                    rmax=rmax,
                    centre=self.centre,
                    sigma=3.0 if method == "gaussian" else 0.0,
                    log=lambda s: self.q.put(("say", "%s: %s" % (method, s))),
                )
                self.q.put(("done", out, None))
            except Exception as e:  # shown to the user, the window stays usable
                self.q.put(("done", None, e))

        t = threading.Thread(target=work, daemon=True)
        t.start()
        if wait:  # used by the test: block until the result is in
            while self.busy:
                self.root.update()
                t.join(0.05)
                self.poll(again=False)

    def poll(self, again: bool = True) -> None:
        """Tk is not thread-safe: the worker only writes to the queue, the main thread acts on it here."""
        try:
            while True:
                m = self.q.get_nowait()
                self.say(m[1]) if m[0] == "say" else self.done(m[1], m[2])
        except queue.Empty:
            pass
        if again:
            self.root.after(100, self.poll)

    def done(self, out, err) -> None:
        """Show the result of a finished run, or its error."""
        self.busy = False
        for b in self.buttons:
            b.state(["!disabled"])
        if err is not None:
            self.say("failed: %s" % err)
            messagebox.showerror("Denoising failed", str(err))
            return
        self.out = out
        self.say(
            "Done: %s.  Compare frames with the slider; 'Save denoised...' writes the cube."
            % dict(METHODS).get(out["method"], out["method"])
        )
        self.draw()

    def save(self) -> None:
        """Ask for a file name and save the denoised cube."""
        if self.out is None:
            messagebox.showinfo("Save", "Run a method first.")
            return
        p = filedialog.asksaveasfilename(
            defaultextension=".h5",
            filetypes=[("HDF5", "*.h5"), ("numpy", "*.npy"), ("numpy, compressed", "*.npz")],
        )
        if p:
            self.write(p)

    def write(self, p: str) -> None:
        """Save the denoised cube (scan order) with the method and geometry as attributes."""
        ny, nx = self.frames.shape[:2]
        c = self.out["cartesian"]
        save_cube(
            p,
            c.reshape(ny, nx, *c.shape[1:]),
            method=self.out["method"],
            rmin=self.out["rmin"],
            centre=self.out["centre"],
        )
        self.say("Saved %s  (%d x %d x %d x %d)" % (p, ny, nx, c.shape[1], c.shape[2]))

    # ---- drawing ----------------------------------------------------------------------------------------------------
    def say(self, s: str) -> None:
        """Show a message in the status line."""
        self.status.configure(text=s)

    def show(self, ax, im, title: str) -> None:
        """Draw one image with the current contrast, log scale and colour map."""
        hi = float(np.nanmax(im)) * self.vmax.get() / 100 or 1.0
        if self.log.get():
            lo = max(hi * 1e-3, 1e-3)
            norm = LogNorm(lo, max(hi, 2 * lo))
            im = np.clip(im, lo, None)
        else:
            norm = Normalize(min(0.0, float(np.nanmin(im))) if im.min() < 0 else 0.0, hi)
        ax.imshow(im, cmap=self.cmap.get(), norm=norm, interpolation="nearest")
        ax.set_title(title, fontsize=9)

    def draw(self) -> None:
        """Redraw both windows for the current frame."""
        for ax in self.axs:
            ax.clear()
            ax.set_xticks([])
            ax.set_yticks([])
        if self.frames is None:
            self.axs[0].set_title("data", fontsize=9)
            self.axs[1].set_title("denoised", fontsize=9)
            self.canvas.draw_idle()
            return
        i = int(self.idx.get())
        ny, nx = self.frames.shape[:2]
        f = np.asarray(self.frames[i // nx, i % nx], np.float32)
        cy, cx = self.centre
        self.idx_lab.configure(text="%d  (%d, %d)" % (i, i // nx, i % nx))
        if self.out is None:
            self.show(self.axs[0], f, "data")
            t = np.linspace(0, 2 * np.pi, 200)
            for r in (self.rmin.get(), self.rmax.get()):
                self.axs[0].plot(cx + r * np.cos(t), cy + r * np.sin(t), color="c", lw=0.8)
            self.axs[1].set_title("denoised (click a method)", fontsize=9)
        else:
            d = self.out["cartesian"][i]
            R = d.shape[0] // 2
            y0, x0 = int(round(cy)) - R, int(round(cx)) - R
            crop = np.zeros_like(d)
            ys, xs = slice(max(y0, 0), y0 + 2 * R), slice(max(x0, 0), x0 + 2 * R)
            c = f[ys, xs]
            crop[ys.start - y0 : ys.start - y0 + c.shape[0], xs.start - x0 : xs.start - x0 + c.shape[1]] = c
            yy, xx = np.mgrid[: 2 * R, : 2 * R] - R
            crop[np.hypot(yy, xx) < self.out["rmin"]] = 0  # hide the direct beam, as on the right
            self.show(self.axs[0], crop, "data (same field, direct beam hidden)")
            self.show(
                self.axs[1], d, "denoised: %s" % dict(METHODS).get(self.out["method"], self.out["method"])
            )
        self.canvas.draw_idle()


def main() -> None:
    """Start the viewer (optional argument: a file to open)."""
    root = tk.Tk()
    App(root, sys.argv[1] if len(sys.argv) > 1 else None)
    root.mainloop()


if __name__ == "__main__":
    main()
