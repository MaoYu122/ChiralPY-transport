"""ChiralPY band plots."""

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, SymLogNorm

from library import nk_p


def plot_component(ax, lenk, symbol, energy, title, ylabel):
    ticks = np.r_[0., lenk[nk_p - 1::nk_p]]
    for start in range(0, len(lenk), nk_p):
        path = slice(start, start + nk_p)
        ax.plot(lenk[path], energy[:, path].T, color='black', linewidth=.4)
    for x in ticks[1:-1]:
        ax.axvline(x, color='black')
    ax.set(xlim=(0, lenk[-1]), ylim=(energy.min() - 1, energy.max() + 1), title=title)
    ax.set_xticks(ticks, symbol, fontsize=8 if len(symbol) > 8 else 10)
    if ylabel:
        ax.set_ylabel('Frequency (meV)')


def plot_band(filename, lenk, symbol, energy, am, helicity, pam):
    layout = ['ab', 'cd'] if pam is None else ['ab.', 'abe', 'cde', 'cd.']
    fig, axes = plt.subplot_mosaic([list(row) for row in layout], figsize=(8, 8) if pam is None else (10, 6))
    x = np.broadcast_to(lenk, energy.shape)
    for key, title, values in zip('abcd', ('J$_x$', 'J$_y$', 'J$_z$', 'Helicity'),
                                  (*np.moveaxis(am, 2, 0), helicity)):
        ax = axes[key]
        plot_component(ax, lenk, symbol, energy, title, key in 'ac')
        colors = np.where(values > 0, 'red', 'blue')
        ax.scatter(x, energy, c=colors.ravel(), s=3 * abs(values.ravel()), alpha=.5 if key == 'd' else 1.)
    if pam is not None:
        ax = axes['e']
        plot_component(ax, lenk, symbol, energy, 'PAM', False)
        order = np.maximum(np.ceil(pam).astype(int) - 1, 0)
        colors = np.array(['orange', 'blue', 'red', 'green'])[order]
        ax.scatter(x, energy, c=colors.ravel(), s=5 * (pam - order).ravel())
    fig.tight_layout()
    fig.savefig(filename, bbox_inches='tight', dpi=300)
    plt.close(fig)


def plot_vector(filename, lenk, symbol, energy, vector, name):
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    magnitude = np.linalg.norm(vector, axis=2)
    limit = abs(vector).max() or 1.
    cmap = LinearSegmentedColormap.from_list('signed', ['blue', 'white', 'red'])
    norm = SymLogNorm(.1 * limit, vmin=-limit, vmax=limit)
    x = np.broadcast_to(lenk, energy.shape)
    for i, (ax, component) in enumerate(zip(axes.flat, ('x', 'y', 'z', 'abs'))):
        plot_component(ax, lenk, symbol, energy, name + '$_{' + component + '}$', i % 2 == 0)
        if i == 3:
            cmap, norm = plt.cm.Oranges, Normalize(0., magnitude.max() or 1.)
        points = ax.scatter(x, energy, c=vector[:, :, i] if i < 3 else magnitude,
                            s=6, cmap=cmap, norm=norm, edgecolors='none')
        if i in (1, 3):
            bar = fig.add_axes([.92, .52 if i == 1 else .12, .015, .35])
            ticks = [-limit, 0., limit] if i == 1 else [0., norm.vmax]
            fig.colorbar(points, cax=bar, ticks=ticks)
            bar.set_yticklabels([f'{t:.3f}' if t else '0' for t in ticks], fontsize=9)
    fig.savefig(filename, bbox_inches='tight', dpi=300)
    plt.close(fig)
