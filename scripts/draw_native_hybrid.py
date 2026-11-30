"""Render the native H1 fixed-probability-fusion classifier, as PNG and vector PDF."""
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


OUTPUT = Path(__file__).resolve().parents[1] / 'outputs' / 'hybrid-image'
INK, MUTED, LINE = '#172e3a', '#465f69', '#627c85'
UNI, CONCH = '#14565a', '#563e79'
UNI_FILL, CONCH_FILL = '#edf5f3', '#f3eff7'


def render():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})
    fig = plt.figure(figsize=(12, 8.5), facecolor='white')
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1200), ylim=(850, 0), aspect='equal')
    ax.axis('off')

    def label(x, y, value, size=12, color=INK, bold=False, align='center'):
        ax.text(x, y, value, fontsize=size, color=color, ha=align, va='center',
                fontweight='bold' if bold else 'normal', zorder=4)

    def box(x, y, width, height, face, edge):
        ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle='round,pad=0,rounding_size=9',
                                   facecolor=face, edgecolor=edge, linewidth=1.2, zorder=2))

    def line(points, color=LINE):
        xs, ys = zip(*points)
        ax.plot(xs, ys, color=color, linewidth=1.4, zorder=1, solid_capstyle='round')

    def arrow(a, b, color=LINE):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=12,
                                     color=color, linewidth=1.4, shrinkA=0, shrinkB=1, zorder=1))

    label(45, 45, 'Native H1  |  Dual-step probability fusion', 24, bold=True, align='left')
    label(45, 83, 'Two frozen encoders read the center of one microscope field.', 14, MUTED, align='left')
    line([(45, 111), (1155, 111)], '#c9d4d7')

    box(330, 133, 540, 65, '#f6f8f8', '#aebdc1')
    label(600, 155, 'One BreakHis microscope field', 14, bold=True)
    label(600, 182, '40×, 100×, 200× or 400×', 12)
    line([(600, 198), (600, 218)])
    line([(238, 218), (962, 218)])
    centers = (238, 962)
    for x, name, desc, color, face, edge in [
            (centers[0], 'Frozen UNI2-h', '224 × 224 px  →  1,536 features', UNI, UNI_FILL, '#7ca7a5'),
            (centers[1], 'Frozen CONCH', '448 × 448 px  →  512 preprojection features', CONCH, CONCH_FILL, '#a496b7')]:
        arrow((x, 218), (x, 236))
        box(x - 195, 236, 390, 119, face, edge)
        label(x, 261, name, 15, color, True)
        label(x, 289, desc, 11.6)
        label(x, 318, 'Standardize using the fitting fold.', 11.5)
        label(x, 339, 'L2-normalize each field vector.', 11.5)

    # Each encoder sends its vector independently to both trained probes.
    for x, outer, inner, color, side in [(238, 32, 68, UNI, 'UNI2-h'), (962, 1168, 1132, CONCH, 'CONCH')]:
        line([(x, 355), (x, 370), (outer, 370), (outer, 634)], color)
        for y, title, detail in [(407, 'Binary probe', 'Fit on all training fields'),
                                 (587, 'Four-type probe', 'Fit on malignant training fields')]:
            if side == 'UNI2-h':
                left, right, bg, edge = inner, 350, UNI_FILL, '#7ca7a5'
                arrow((outer, y + 47), (left, y + 47), color)
                arrow((right, y + 47), (405, y + 47), color)
            else:
                left, right, bg, edge = 850, inner, CONCH_FILL, '#a496b7'
                arrow((outer, y + 47), (right, y + 47), color)
                arrow((left, y + 47), (795, y + 47), color)
            box(left, y, right-left, 94, bg, edge)
            label((left+right)/2, y+32, f'{side} {title.lower()}', 12.8, color, True)
            label((left+right)/2, y+65, detail, 11)

    box(405, 391, 390, 125, '#eff4f5', '#8ba8b3')
    label(600, 418, 'Stage 1  •  Malignancy probability', 13.5, bold=True)
    label(600, 453, '80% UNI2-h  +  20% CONCH', 14, bold=True)
    label(600, 489, 'Below 0.5  →  benign (stop)', 12, UNI, True)
    arrow((600, 516), (600, 575))
    label(613, 547, 'At least 0.5', 11, MUTED, align='left')
    box(405, 575, 390, 119, '#f5f2f8', '#a496b7')
    label(600, 600, 'Stage 2  •  Subtype probabilities', 13.5, bold=True)
    label(600, 634, '65% UNI2-h  +  35% CONCH', 14, bold=True)
    label(600, 671, 'Blend each of the four probabilities.', 11.6)

    arrow((600, 694), (600, 735))
    box(200, 735, 800, 78, '#f6f8f8', '#aebdc1')
    label(600, 760, 'Choose the most probable carcinoma subtype', 14, bold=True)
    label(600, 790, 'Ductal carcinoma   •   Lobular carcinoma   •   Mucinous carcinoma   •   Papillary carcinoma', 11.8)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT / 'native-architecture.png', dpi=220, facecolor='white')
    fig.savefig(OUTPUT / 'native-architecture.pdf', facecolor='white',
                metadata={'Title': 'Native H1 dual-step probability fusion'})
    plt.close(fig)


if __name__ == '__main__':
    render()
