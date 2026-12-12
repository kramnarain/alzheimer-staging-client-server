"""
Draws the five diagrams of the paper with matplotlib.

Every label is measured after drawing. A label that does not fit inside its shape is
reported, so overlapping or clipped text cannot slip through unnoticed.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Polygon, Circle

OUT = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "mathtext.fontset": "dejavusans"})

PROBLEMS = []


class Canvas:
    """A drawing in which one unit is 1/100 inch and y runs downwards."""

    def __init__(self, width, height):
        self.w, self.h = width, height
        self.fig = plt.figure(figsize=(width / 100, height / 100))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, width)
        self.ax.set_ylim(height, 0)
        self.ax.axis("off")
        self.checks = []

    def text(self, x, y, s, size, color="black", bold=False, fit=None, z=5, ha="center"):
        t = self.ax.text(x, y, s, fontsize=size, color=color, ha=ha, va="center", zorder=z,
                         fontweight="bold" if bold else "normal", linespacing=1.25)
        self.checks.append((t, fit))
        return t

    def box(self, x, y, w, h, s="", fill="white", edge="black", size=9, color="black", bold=False,
            radius=0, lw=1.0, dashed=False, shadow=False, z=2, pad=6):
        style = f"round,pad=0,rounding_size={radius}" if radius else "square,pad=0"
        if shadow:
            self.ax.add_patch(FancyBboxPatch((x + 3, y + 4), w, h, boxstyle=style, fc="#000000", ec="none",
                                             alpha=0.16, zorder=z - 0.5))
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, fc=fill, ec=edge, lw=lw,
                                         ls="--" if dashed else "-", zorder=z))
        if s:
            self.text(x + w / 2, y + h / 2, s, size, color, bold, fit=(x + pad, y + 3, x + w - pad, y + h - 3), z=z + 2)

    def diamond(self, cx, cy, w, h, s, fill, size=9, color="black", shadow=True):
        pts = [(cx, cy - h / 2), (cx + w / 2, cy), (cx, cy + h / 2), (cx - w / 2, cy)]
        if shadow:
            self.ax.add_patch(Polygon([(x + 3, y + 4) for x, y in pts], closed=True, fc="black", ec="none", alpha=0.16, zorder=1.5))
        self.ax.add_patch(Polygon(pts, closed=True, fc=fill, ec="none", zorder=2))
        # the inner rectangle of a diamond is half its width and half its height
        self.text(cx, cy, s, size, color, True, fit=(cx - w * 0.33, cy - h * 0.34, cx + w * 0.33, cy + h * 0.34), z=4)

    def arrow(self, *points, color="black", lw=1.0, head=9, dashed=False, z=3):
        if len(points) > 2:
            self.ax.plot([p[0] for p in points[:-1]], [p[1] for p in points[:-1]], color=color, lw=lw,
                         ls="--" if dashed else "-", solid_capstyle="round", zorder=z)
        self.ax.annotate("", xy=points[-1], xytext=points[-2], zorder=z,
                         arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=head, shrinkA=0, shrinkB=0,
                                         ls="--" if dashed else "-"))

    def save(self, name, dpi=400):
        self.fig.canvas.draw()
        renderer = self.fig.canvas.get_renderer()
        inv = self.ax.transData.inverted()
        for t, fit in self.checks:
            bb = t.get_window_extent(renderer).transformed(inv)
            x0, x1 = sorted((bb.x0, bb.x1))
            y0, y1 = sorted((bb.y0, bb.y1))
            limit = fit or (0, 0, self.w, self.h)
            if x0 < limit[0] - 0.5 or y0 < limit[1] - 0.5 or x1 > limit[2] + 0.5 or y1 > limit[3] + 0.5:
                PROBLEMS.append((name, t.get_text(), (round(x0), round(y0), round(x1), round(y1)), limit))
        self.fig.savefig(os.path.join(OUT, name), dpi=dpi, facecolor="white")
        plt.close(self.fig)


# ---------------------------------------------------------------------------
# The two author diagrams, redrawn at the original positions and colours
# ---------------------------------------------------------------------------
def architecture():
    c = Canvas(651, 413)
    cyan = "#33FFFF"
    s = 10.6
    c.text(327, 17, "Flask Server", s, bold=True)
    c.box(191, 31, 273, 376, fill="#FFFF00", dashed=True, z=1)
    for y, h, label in [(43, 51, "Automatic Cleaning"), (117, 51, "View Detection\n(Image Geometry)"),
                        (192, 51, "Coronal-plane Scoring\nMambAD Ensemble"), (269, 52, "Confidence and out-\nof-distribution gate"),
                        (344, 52, "Result: CN, MCI, AD or\nUncertain")]:
        c.box(248, y, 159, h, label, fill=cyan, size=s, pad=3)
    c.box(8, 121, 159, 61, "Client: Browser\n(Uploads an MRI\nImage)", fill="#FF3333", size=s)
    c.box(8, 344, 159, 52, "Station 1\n(Local Indicator)", fill="#9933FF", size=s)
    c.box(483, 344, 159, 52, "Station 2\n(Caregiver Alert)", fill="#66FFB3", size=s)
    c.arrow((167, 151), (207, 151), (207, 68), (248, 68))
    for y0, y1 in [(94, 117), (168, 192), (243, 269), (321, 344)]:
        c.arrow((327, y0), (327, y1))
    c.arrow((248, 370), (167, 370))
    c.arrow((407, 370), (483, 370))
    c.save("fig_architecture.png")


def alert_stations():
    c = Canvas(789, 413)
    s = 11
    c.box(2, 210, 150, 75, "Server (PC)\nImage Result", fill="#FF0000", size=s)
    c.text(563, 33, "Station 1 - Arduino Nano (Local Indicator)", s, bold=True)
    c.box(344, 45, 437, 165, fill="#000099", z=1)
    for x, y, w, h, label in [(350, 64, 134, 51, "Status LED\n(G/A/R)"), (495, 64, 134, 51, "Buzzer"),
                              (640, 64, 134, 51, "LCD\nDisplay"), (470, 136, 177, 60, "Stage and Confidence")]:
        c.box(x, y, w, h, label, fill="#00CC00", size=s)
    c.text(563, 275, "Station 2 - Arduino Nano (Caregiver Alert)", s, bold=True)
    c.box(344, 287, 437, 119, fill="#FFFF00", z=1)
    c.box(374, 300, 159, 51, "LED Alert", fill="#33FFFF", size=s)
    c.box(586, 300, 170, 51, "Buzzer", fill="#33FFFF", size=s)
    c.text(153, 82, "USB-Serial/\nWireless", s)
    c.text(153, 389, "USB-Serial/\nWireless", s)
    c.arrow((77, 210), (77, 127), (344, 127))
    c.arrow((77, 285), (77, 347), (344, 347))
    c.save("fig_alert_stations.png")


# ---------------------------------------------------------------------------
# The three further diagrams (drawn at their printed width, so 8 to 9 pt type)
# ---------------------------------------------------------------------------
NAVY, BLUE, TEAL, CYAN = "#14365C", "#1D6FD8", "#0E9AA7", "#0891B2"
VIOLET, PURPLE, ORANGE, AMBER = "#6D4AE0", "#9D3FC7", "#E8710A", "#F2A30F"
GREEN, EMERALD, RED, ROSE = "#1E9E5A", "#0F7B45", "#D93A4A", "#C2255C"
INK = "#23303F"


def badge(c, x, y, n, colour):
    c.ax.add_patch(Circle((x, y), 11, fc="white", ec=colour, lw=1.8, zorder=6))
    c.text(x, y + 0.5, str(n), 8, colour, True, z=7)


def training_pipeline():
    c = Canvas(726, 300)
    # group bands
    c.box(4, 4, 718, 128, fill="#EAF3FE", edge="none", radius=12, z=0)
    c.box(4, 160, 718, 136, fill="#F5F0FE", edge="none", radius=12, z=0)
    c.text(16, 18, "VOLUME PREPARATION", 8.5, BLUE, True, ha="left")
    c.text(710, 282, "SLICE PREPARATION", 8.5, VIOLET, True, ha="right")
    c.text(16, 282, "MODEL TRAINING", 8.5, EMERALD, True, ha="left")
    w, h, gap = 120, 80, 22
    xs = [18 + i * (w + gap) for i in range(5)]
    top = [("ADNI-1 DICOM\nseries\n(295 subjects)", NAVY), ("N4 bias-field\ncorrection", BLUE),
           ("Reorientation\nto RAS", CYAN), ("Foreground\nz-score", TEAL), ("Linear\nresampling\nto 128³", "#12857A")]
    for i, (label, colour) in enumerate(top):
        c.box(xs[i], 36, w, h, label, fill=colour, edge="none", color="white", bold=True, size=8.8, radius=10, shadow=True)
        badge(c, xs[i] + 6, 38, i + 1, colour)
        if i:
            c.arrow((xs[i] - gap + 2, 76), (xs[i] - 2, 76), color=INK, lw=1.6, head=12)
    bottom = [("Three slices\nper plane\n(0.45, 0.50, 0.55)", VIOLET), ("Percentile\n8-bit mapping,\n224 × 224", PURPLE),
              ("Subject-level\nsplit\n70/15/15", ORANGE), ("Training with\nvalidation-based\nselection", GREEN),
              ("Checkpoints:\n9 classifiers\nand ViewNet", EMERALD)]
    for i, (label, colour) in enumerate(bottom):
        x = xs[4 - i]
        c.box(x, 180, w, h, label, fill=colour, edge="none", color="white", bold=True, size=8.8, radius=10, shadow=True, pad=4)
        badge(c, x + 6, 182, 6 + i, colour)
        if i:
            c.arrow((x + w + gap - 2, 220), (x + w + 2, 220), color=INK, lw=1.6, head=12)
    c.arrow((xs[4] + w / 2, 118), (xs[4] + w / 2, 168), color=INK, lw=1.6, head=12)
    c.save("fig_training_pipeline.png")


def mambad():
    c = Canvas(726, 372)
    w, h, gap = 120, 72, 22
    xs = [18 + i * (w + gap) for i in range(5)]
    top = [("Input slice\n224 × 224 × 3", NAVY), ("Patch embedding\n32 × 32\n49 × 192", BLUE),
           ("Add position\nembedding", CYAN), ("Bidirectional\nblock × 4", VIOLET), ("Normalise, mean,\nlinear head\n(3 classes)", EMERALD)]
    for i, (label, colour) in enumerate(top):
        c.box(xs[i], 12, w, h, label, fill=colour, edge="none", color="white", bold=True, size=8.8, radius=10, shadow=True, pad=3)
        if i:
            c.arrow((xs[i] - gap + 2, 48), (xs[i] - 2, 48), color=INK, lw=1.6, head=12)
    # detail panel with a wedge from the block that it expands
    c.ax.add_patch(Polygon([(xs[3] + 6, 88), (xs[3] + w - 6, 88), (718, 134), (8, 134)], closed=True, fc=VIOLET, alpha=0.13, ec="none", zorder=0))
    c.box(8, 134, 710, 230, fill="#F5F0FE", edge=VIOLET, radius=14, lw=1.4, z=1)
    c.text(24, 152, "ONE BIDIRECTIONAL BLOCK", 9, VIOLET, True, ha="left")
    mid = 246
    c.box(22, mid - 25, 82, 50, "Tokens in\n49 × 192", fill=NAVY, edge="none", color="white", bold=True, size=8.5, radius=9, shadow=True, pad=3)
    c.box(142, mid - 25, 92, 50, "Layer\nnormalisation", fill=BLUE, edge="none", color="white", bold=True, size=8.5, radius=9, shadow=True, pad=3)
    c.box(274, 176, 214, 48, "Selective state-space scan\nforward order", fill=ORANGE, edge="none", color="white", bold=True, size=8.8, radius=9, shadow=True)
    c.box(274, 268, 214, 48, "Selective state-space scan\nreversed order", fill=ROSE, edge="none", color="white", bold=True, size=8.8, radius=9, shadow=True)
    c.ax.add_patch(Circle((552, mid), 19, fc=TEAL, ec="none", zorder=3))
    c.text(552, mid, "+", 17, "white", True)
    c.box(612, mid - 25, 92, 50, "Tokens out\n49 × 192", fill=EMERALD, edge="none", color="white", bold=True, size=8.5, radius=9, shadow=True, pad=3)
    c.arrow((104, mid), (140, mid), color=INK, lw=1.6, head=12)
    c.arrow((234, mid), (254, mid), (254, 200), (272, 200), color=INK, lw=1.6, head=12)
    c.arrow((234, mid), (254, mid), (254, 292), (272, 292), color=INK, lw=1.6, head=12)
    c.arrow((488, 200), (552, 200), (552, mid - 21), color=INK, lw=1.6, head=12)
    c.arrow((488, 292), (552, 292), (552, mid + 21), color=INK, lw=1.6, head=12)
    c.arrow((573, mid), (610, mid), color=INK, lw=1.6, head=12)
    # residual path: branches before normalisation and runs under both scans
    c.ax.add_patch(Circle((122, mid), 3.6, fc=TEAL, ec="none", zorder=4))
    c.arrow((122, mid), (122, 340), (578, 340), (578, 276), (566, mid + 14), color=TEAL, lw=1.9, head=12)
    c.text(381, 352, "residual connection", 8.5, TEAL, True)
    c.save("fig_mambad.png")


def plane_and_gate():
    c = Canvas(560, 640)
    cx = 205
    c.box(cx - 130, 10, 260, 46, "Uploaded slice: head mask\nand symmetry scores", fill=NAVY, edge="none", color="white", bold=True, size=9, radius=10, shadow=True)
    c.diamond(cx, 122, 270, 92, "Top-bottom score\n≥ 0.82?", BLUE, color="white")
    c.diamond(cx, 242, 300, 106, "Left-right < 0.73 and\ntop-bottom < 0.70?", BLUE, color="white")
    c.box(cx - 120, 330, 240, 46, "Plane taken as coronal", fill=TEAL, edge="none", color="white", bold=True, size=9, radius=10, shadow=True)
    c.box(cx - 120, 402, 240, 46, "Score with the coronal model", fill=VIOLET, edge="none", color="white", bold=True, size=9, radius=10, shadow=True)
    c.diamond(cx, 522, 340, 116, "Coronal plane,\np max ≥ 0.45 and\nmargin ≥ 0.10?", ORANGE, color="white")
    c.box(410, 99, 118, 46, "Axial", fill=ROSE, edge="none", color="white", bold=True, size=9.5, radius=10, shadow=True)
    c.box(410, 219, 118, 46, "Sagittal", fill=ROSE, edge="none", color="white", bold=True, size=9.5, radius=10, shadow=True)
    c.box(412, 497, 130, 50, "Uncertain\n(code UNK)", fill=RED, edge="none", color="white", bold=True, size=9.5, radius=10, shadow=True)
    c.box(cx - 110, 592, 220, 40, "Report CN, MCI or AD", fill=GREEN, edge="none", color="white", bold=True, size=9.5, radius=10, shadow=True)
    a = dict(color=INK, lw=1.5, head=12)
    c.arrow((cx, 56), (cx, 76), **a)
    c.arrow((cx, 168), (cx, 189), **a)
    c.arrow((cx, 295), (cx, 329), **a)
    c.arrow((cx, 376), (cx, 401), **a)
    c.arrow((cx, 448), (cx, 464), **a)
    c.arrow((cx, 580), (cx, 591), **a)
    c.arrow((cx + 135, 122), (409, 122), **a)
    c.arrow((cx + 150, 242), (409, 242), **a)
    c.arrow((cx + 170, 522), (411, 522), **a)
    # off-plane uploads are also scored, and then fail the plane condition of the gate
    c.arrow((528, 122), (546, 122), (546, 425), (cx + 121, 425), **a)
    c.ax.plot([528, 546], [242, 242], color=INK, lw=1.5, zorder=3)
    for x, y, label, colour in [(374, 111, "yes", ROSE), (382, 231, "yes", ROSE), (cx + 18, 178, "no", INK),
                                (cx + 18, 311, "no", INK), (393, 511, "no", RED), (cx + 20, 585, "yes", GREEN)]:
        c.text(x, y, label, 9, colour, True)
    c.text(462, 440, "off-plane uploads", 8.5, INK)
    c.save("fig_decision.png", dpi=400)


for draw in (architecture, alert_stations, training_pipeline, mambad, plane_and_gate):
    draw()
print("labels that do not fit:", len(PROBLEMS))
for p in PROBLEMS:
    print("  ", p)
