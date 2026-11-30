"""Render the spatial BreakHis model schematic as a PNG and a vector PDF."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle


OUTPUT = Path(__file__).resolve().parents[1] / 'outputs' / 'hybrid-image'
INK = '#172e3a'
MUTED = '#465f69'
LINE = '#69808b'
TEAL = '#14565a'
PURPLE = '#563e79'
RUST = '#8b4829'


def render():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})
    fig = plt.figure(figsize=(12, 12), facecolor='white')
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1200), ylim=(1200, 0), aspect='equal')
    ax.axis('off')

    def label(x, y, value, size=12, color=INK, bold=False, align='left'):
        ax.text(x, y, value, fontsize=size, color=color, ha=align, va='center',
                fontweight='bold' if bold else 'normal', zorder=4)

    def box(x, y, width, height, face='white', edge='#bdcbd0'):
        ax.add_patch(FancyBboxPatch((x, y), width, height,
                     boxstyle='round,pad=0,rounding_size=9', facecolor=face,
                     edgecolor=edge, linewidth=1.15, zorder=2))

    def line(points, color=LINE):
        xs, ys = zip(*points)
        ax.plot(xs, ys, color=color, linewidth=1.35, zorder=1, solid_capstyle='round')

    def arrow(a, b, color=LINE):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=12,
                     color=color, linewidth=1.35, shrinkA=0, shrinkB=1, zorder=1))

    def downward_fork(center, y_top, y_joint, y_end, centers):
        line([(center, y_top), (center, y_joint)])
        line([(min(centers), y_joint), (max(centers), y_joint)])
        for horizontal in centers:
            arrow((horizontal, y_joint), (horizontal, y_end))

    def downward_join(centers, y_top, y_joint, center, y_end):
        for horizontal in centers:
            line([(horizontal, y_top), (horizontal, y_joint)])
        line([(min(centers), y_joint), (max(centers), y_joint)])
        arrow((center, y_joint), (center, y_end))

    def field_icon(x, y, mode):
        # Geometry only. The tinted rectangle represents the extent of the photo.
        w, h = 84, 56
        if mode == 'overview':
            ax.add_patch(Rectangle((x, y - 14), w, w, facecolor='white',
                                   edgecolor=LINE, linewidth=1, zorder=3))
        ax.add_patch(Rectangle((x, y), w, h, facecolor='#c6dadd',
                               edgecolor=TEAL, linewidth=1, zorder=3))
        if mode == 'details':
            for left, top, edge, style in ((0, 0, TEAL, '-'), (42, 0, TEAL, '-'),
                                         (0, 14, RUST, '--'), (42, 14, RUST, '--')):
                ax.add_patch(Rectangle((x + left, y + top), 42, 42, fill=False,
                                       edgecolor=edge, linewidth=1.4,
                                       linestyle=style, zorder=4))

    label(46, 45, 'Spatial dual-step histopathology classifier', 24, bold=True)
    label(46, 83, 'One BreakHis field produces one of five predicted labels.', 14, MUTED)
    line([(46, 113), (1154, 113)], '#c9d4d7')

    box(46, 139, 264, 146, '#f5f8f8')
    label(64, 168, 'One microscope field', 13, bold=True)
    label(64, 203, 'Image at one magnification', 11)
    label(64, 235, '40×, 100×, 200× or 400×', 11, MUTED)
    arrow((310, 212), (341, 212))

    box(341, 139, 813, 146, '#f5f8f8')
    field_icon(361, 181, 'overview')
    label(462, 174, 'One overview', 13, TEAL, True)
    label(462, 205, 'Full aspect ratio', 11)
    label(462, 230, 'White square padding', 11)
    line([(662, 155), (662, 268)], '#c9d4d7')
    field_icon(680, 181, 'details')
    label(781, 174, 'Four corner crops', 13, TEAL, True)
    label(781, 205, 'Fixed overlapping square views', 11)
    label(781, 230, 'Side = ⌈max(width, height) / 2⌉', 11)

    downward_fork(747, 285, 312, 338, (328, 872))
    box(70, 338, 516, 94, '#ebf4f3', '#7ca7a5')
    box(614, 338, 516, 94, '#f1eef7', '#a496b7')
    label(328, 366, 'Frozen UNI2-h', 15, TEAL, True, 'center')
    label(328, 399, 'Each view → 224 × 224 px → 1,536 features', 12, align='center')
    label(872, 366, 'Frozen CONCH', 15, PURPLE, True, 'center')
    label(872, 399, 'Each view → 448 × 448 px → 512 preprojection features', 11.6, align='center')

    downward_join((328, 872), 432, 455, 600, 477)
    box(124, 477, 952, 110, '#f6f7f9')
    label(600, 504, 'Combine both encoders for each view, separately for each stage', 14, bold=True, align='center')
    label(600, 536, 'Standardize each branch using that stage’s fitting data, then scale each feature row to unit length.', 11.5, align='center')
    label(600, 563, 'Multiply each branch by 1/√2 and concatenate → one 2,048-dimensional vector per view.', 11.5, align='center')

    downward_fork(600, 587, 611, 633, (328, 872))
    box(70, 633, 516, 104, '#eef5f3', '#8daea5')
    box(614, 633, 516, 104, '#f9f1eb', '#c5a084')
    label(328, 664, 'Overview logits', 14, TEAL, True, 'center')
    label(328, 701, 'One linear head scores the full field.', 12, align='center')
    label(872, 661, 'Local logits', 14, RUST, True, 'center')
    label(872, 692, 'One shared linear head scores each of the four crops.', 11.4, align='center')
    label(872, 716, 'Pool each class with log-mean-exp (τ = 1).', 11.4, align='center')

    downward_join((328, 872), 737, 760, 600, 783)
    box(170, 783, 860, 91, '#f6f7f9')
    label(600, 811, 'Stage logits = ½ overview logits + ½ pooled local logits + bias', 14, bold=True, align='center')
    label(600, 848, 'Routing and subtyping learn separate classifier weights for both encoders.', 11.6, align='center')

    arrow((600, 874), (600, 905))
    box(312, 905, 576, 73, '#eaf2f5', '#8ba8b3')
    label(600, 930, 'Stage 1  •  Benign or malignant?', 14, bold=True, align='center')
    label(600, 956, 'Two-way softmax trained on all fitting fields', 11, align='center')

    downward_fork(600, 978, 1000, 1053, (256, 830))
    label(277, 1027, 'P(malignant) < 0.5', 11, MUTED)
    label(851, 1027, 'P(malignant) ≥ 0.5', 11, MUTED)
    box(74, 1053, 364, 113, '#eaf2f5', '#8ba8b3')
    label(256, 1094, 'Benign', 16, TEAL, True, 'center')
    label(256, 1128, 'Final label', 11, align='center')
    box(505, 1053, 650, 113, '#f1eef7', '#a496b7')
    label(830, 1080, 'Stage 2  •  Which carcinoma subtype?', 14, PURPLE, True, 'center')
    label(830, 1110, 'Four-way classifier trained on malignant fitting fields only', 11, align='center')
    label(830, 1141, 'Argmax → ductal, lobular, mucinous or papillary carcinoma', 11.4, bold=True, align='center')

    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT / 'architecture.png', dpi=220, facecolor='white')
    fig.savefig(OUTPUT / 'architecture.pdf', facecolor='white', metadata={
        'Title': 'Spatial dual-step histopathology classifier',
        'Subject': 'BreakHis field-level UNI2-h and CONCH classifier',
    })
    plt.close(fig)


if __name__ == '__main__':
    render()
