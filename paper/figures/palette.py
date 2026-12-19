"""The figures' palette and Matplotlib style.

- Five hues: INDIGO, BLUE, GREEN, YELLOW, RED. A lighter version of one is that hue at partial alpha (tint() for a fill
  under other marks, or the alpha argument).
- One colour per family of inputs, never one per model (MODEL): indigo the foundation features with the RDF (our
  models) and the absorber; light blue the features alone; light green the explicit geometry without the features (the
  RDF, the paths); greys the baselines; ink FEFF; slate measured spectra.
- Inside a family, models are told apart by label, by filled (has the paths) or hollow marks, and by marker shape.
  Untrained weights: their model's colour, dashed; the broad RDF beside the sharp one, dotted (BROAD_LS).
- A line that carries markers is drawn at LINE_ALPHA under full-colour markers.
- Text INK, secondary text GREY, guides GREY_LIGHT dotted, zero lines RULE.
- Structures: the absorber indigo, its element at other sites indigo at partial alpha, other atoms neutral greys
  (element_colors), drawn with RENDER_STYLE by render.py under Pretty Crystal's Python."""
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

INDIGO = '#6465E9'          # ours: our model's family, its predictions, the absorber
BLUE = '#4BA3E3'            # the foundation features alone
GREEN = '#95CA42'           # explicit geometry without the features: the RDF alone, RDF + paths; Fig. 1's RDF and paths
YELLOW = '#E8A23B'          # sparingly: one band or marker, never a series or a large area
RED = '#B14434'             # mostly as a light wash (alpha 0.1 to 0.3); the positive side of a signed map
INK = '#1F2937'             # text, axes, FEFF
SLATE = '#3F4A5C'           # measured spectra
GREY_DARK = '#5D6678'       # the descriptor
GREY = '#7A8190'            # the from-scratch network, references, secondary labels
GREY_LIGHT = '#B3B9C3'      # guides (dotted), arrows, the photon
RULE = '#DDE1E6'            # zero lines, dividers
WASH = '#F2F3F5'            # a neutral wash
WHITE = '#FFFFFF'
LINE_ALPHA = 0.55
RED_MAP_ALPHA = 0.7         # the red end of a signed map (the shared module's value)


def tint(hue, a):
    """The hue at alpha a over white, as one opaque colour: the same colour a translucent mark shows, for renders,
    colour maps and fills drawn under other marks (the shared module's helper, xas-joint)."""
    c = [int(hue[i:i + 2], 16) for i in (1, 3, 5)]
    return '#' + ''.join(f'{round(255 - a * (255 - v)):02X}' for v in c)


INDIGO_TINT = tint(INDIGO, 0.35)    # a fill inside one of our marks (polyhedron, node)
INDIGO_WASH = tint(INDIGO, 0.09)    # a wash behind one of our groups
RED_WASH = tint(RED, 0.15)          # a red wash, for at most one idea per figure


MODEL = dict(ours=INDIGO, features=BLUE, geometry=GREEN, scratch=GREY, descriptor=GREY_DARK, feff=INK,
             measured=SLATE)
MARKER = dict(ours='o', features='o', geometry='s', scratch='^', descriptor='D')  # from scratch a triangle
UNTRAINED_LS = (0, (3.0, 1.6))
BROAD_LS = (0, (0.8, 1.2))   # the broad RDF (0.25 A) beside the sharp one, in its family's indigo: dotted
LINES = dict(ours=dict(color=INDIGO, ls='-'), ours_second=dict(color=INDIGO, ls=UNTRAINED_LS),
             reference=dict(color=GREY, ls='-'), measured=dict(ls='none', marker='o', mfc=WHITE, mec=SLATE))

DIVERGE = LinearSegmentedColormap.from_list(       # indigo through white to red, both ends of about equal weight
    'diverging', [INDIGO, tint(INDIGO, 0.5), WHITE, tint(RED, RED_MAP_ALPHA / 2), tint(RED, RED_MAP_ALPHA)])
SEQUENTIAL = LinearSegmentedColormap.from_list('sequential', [WHITE, INDIGO_WASH, tint(INDIGO, 0.55), INDIGO])

# Structures: element colour by role, never by the element's usual hue
ELEMENT_ROLE = dict(absorber=INDIGO, absorber_other=tint(INDIGO, 0.55), cation=GREY_DARK, cation2='#9AA1AC',
                    anion='#CDD2DA', anion2='#EBEDF0')
RENDER_STYLE = {
    'style': {'materialPreset': 'tachyon-soft', 'colorScheme': 'vesta-soft', 'distinguishSimilarColors': False,
              'atomRadiusModel': 'uniform', 'atomRadius': 42, 'bondThickness': 40, 'bondColorMode': 'unicolor',
              'bondColor': '#E2E5E9', 'fogEnabled': True, 'fogAmount': 32, 'fogStart': 45,
              'fogAffectsUnitCell': False},
    'componentVisibility': {'atoms': True, 'bonds': True, 'unitCell': False, 'polyhedra': True,
                            'boundaryAtoms': False, 'oneHopBondedAtoms': False},
    'componentOpacity': {'atoms': 100, 'bonds': 100, 'unitCell': 100, 'polyhedra': 30},
    'lightStrength': 1.0,
    'export': {'width': 2400, 'format': 'png', 'background': 'transparent', 'supersampling': 2,
               'meshQuality': 'high', 'combineComponents': True,
               'components': {'structure': True, 'crystalAxes': False, 'legend': False}},
}

MINUS = '\N{MINUS SIGN}'
FONT_DIRS = [Path('/usr/share/fonts/lato'), Path.home() / '.local/share/fonts/lato']


def element_colors(absorber, cations=(), anions=()):
    """Element -> colour for a structure: the absorber's element indigo, the first cation dark grey, any further
    cation mid grey, the first anion light grey, any further anion paler grey. The absorber's element at its other
    sites takes ELEMENT_ROLE['absorber_other'] (render's job key 'others')."""
    out = {absorber: ELEMENT_ROLE['absorber']}
    for k, e in enumerate(cations):
        out.setdefault(e, ELEMENT_ROLE['cation' if k == 0 else 'cation2'])
    for k, e in enumerate(anions):
        out.setdefault(e, ELEMENT_ROLE['anion' if k == 0 else 'anion2'])
    return out


def apply_style() -> None:
    """Lato 7 pt, 0.5 pt axes in INK, 2.5 pt ticks, no grid, no frame on legends."""
    for d in FONT_DIRS:
        for name in ('Lato-Regular.ttf', 'Lato-Bold.ttf', 'Lato-Italic.ttf'):
            if (d / name).exists():
                font_manager.fontManager.addfont(d / name)
    plt.rcParams.update({
        'font.family': 'Lato', 'font.size': 7.0, 'axes.labelsize': 7.0, 'axes.titlesize': 7.0,
        'xtick.labelsize': 7.0, 'ytick.labelsize': 7.0, 'legend.fontsize': 7.0,
        'mathtext.default': 'regular', 'mathtext.fontset': 'custom', 'mathtext.rm': 'Lato',
        'mathtext.it': 'Lato:italic', 'mathtext.bf': 'Lato:bold', 'svg.fonttype': 'none', 'pdf.fonttype': 42,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': INK, 'axes.labelcolor': INK,
        'xtick.color': INK, 'ytick.color': INK, 'text.color': INK, 'axes.linewidth': 0.5,
        'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
        'xtick.major.pad': 2.0, 'ytick.major.pad': 2.0, 'axes.labelpad': 3.0, 'axes.grid': False,
        'lines.linewidth': 1.0, 'legend.frameon': False, 'legend.handlelength': 1.4, 'legend.labelspacing': 0.3,
        'axes.unicode_minus': True, 'figure.dpi': 110, 'savefig.dpi': 600, 'figure.facecolor': 'white',
        'savefig.facecolor': 'white', 'axes.prop_cycle': matplotlib.cycler(color=[INDIGO, SLATE, GREY]),
    })
