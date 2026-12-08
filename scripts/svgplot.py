"""Tiny dependency-free SVG plotting (for environments without matplotlib).
Render to PNG with scripts/svg2png.js (Playwright) or open the .svg directly."""
import math

PAL = ['#2a6fdb', '#e8590c', '#2f9e44', '#9c36b5', '#c92a2a', '#0c8599', '#5f3dc4', '#868e96']


def _fmt(v):
    if v == 0:
        return '0'
    e = math.log10(abs(v))
    if abs(e - round(e)) < 1e-9 and (e < -2 or e > 3):
        return f'1e{int(round(e))}'
    return f'{v:g}'


class Axes:
    def __init__(self, fig, x, y, w, h, xlim, ylim, xlog=False, ylog=False, title='', xlabel='', ylabel=''):
        self.f, self.x, self.y, self.w, self.h = fig, x, y, w, h
        self.xlim, self.ylim, self.xlog, self.ylog = xlim, ylim, xlog, ylog
        self.items = []
        self.title, self.xlabel, self.ylabel = title, xlabel, ylabel
        self.legend = []

    def tx(self, v):
        a, b = self.xlim
        if self.xlog:
            v, a, b = math.log10(max(v, 1e-300)), math.log10(a), math.log10(b)
        return self.x + (v - a) / (b - a) * self.w

    def ty(self, v):
        a, b = self.ylim
        if self.ylog:
            v, a, b = math.log10(max(v, 1e-300)), math.log10(a), math.log10(b)
        return self.y + self.h - (v - a) / (b - a) * self.h

    def plot(self, xs, ys, color='#000', lw=1.5, dash=None, opacity=1.0, label=None, marker=None):
        pts = [(self.tx(a), self.ty(b)) for a, b in zip(xs, ys) if a == a and b == b]
        if len(pts) > 1:
            d = 'M' + ' L'.join(f'{a:.1f},{b:.1f}' for a, b in pts)
            da = f' stroke-dasharray="{dash}"' if dash else ''
            self.items.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{lw}"'
                              f' stroke-opacity="{opacity}"{da} stroke-linejoin="round"/>')
        if marker:
            for a, b in pts:
                self.items.append(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="{marker}" fill="{color}" fill-opacity="{opacity}"/>')
        if label:
            self.legend.append((label, color, dash))

    def vspan(self, a, b, color='#000', opacity=0.08):
        x0, x1 = self.tx(a), self.tx(b)
        self.items.append(f'<rect x="{x0:.1f}" y="{self.y}" width="{x1 - x0:.1f}" height="{self.h}" fill="{color}" fill-opacity="{opacity}"/>')

    def vline(self, v, color='#888', dash='3,3', lw=1):
        X = self.tx(v)
        self.items.append(f'<line x1="{X:.1f}" x2="{X:.1f}" y1="{self.y}" y2="{self.y + self.h}" stroke="{color}" stroke-width="{lw}" stroke-dasharray="{dash}"/>')

    def hline(self, v, color='#888', dash='3,3', lw=1):
        Y = self.ty(v)
        self.items.append(f'<line x1="{self.x}" x2="{self.x + self.w}" y1="{Y:.1f}" y2="{Y:.1f}" stroke="{color}" stroke-width="{lw}" stroke-dasharray="{dash}"/>')

    def bar(self, xc, width, v, color, base=0.0):
        x0, x1 = self.tx(xc - width / 2), self.tx(xc + width / 2)
        y0, y1 = self.ty(base), self.ty(v)
        self.items.append(f'<rect x="{x0:.1f}" y="{min(y0, y1):.1f}" width="{x1 - x0:.1f}" height="{abs(y1 - y0):.1f}" fill="{color}"/>')

    def rect(self, x0, y0, x1, y1, color, text=None, tcolor='#000'):
        X0, X1, Y0, Y1 = self.tx(x0), self.tx(x1), self.ty(y0), self.ty(y1)
        self.items.append(f'<rect x="{min(X0, X1):.1f}" y="{min(Y0, Y1):.1f}" width="{abs(X1 - X0):.1f}" height="{abs(Y1 - Y0):.1f}" fill="{color}" stroke="#fff"/>')
        if text is not None:
            self.items.append(f'<text x="{(X0 + X1) / 2:.1f}" y="{(Y0 + Y1) / 2 + 4:.1f}" font-size="11" text-anchor="middle" fill="{tcolor}">{text}</text>')

    def text(self, xv, yv, s, size=10, anchor='start', color='#333'):
        self.items.append(f'<text x="{self.tx(xv):.1f}" y="{self.ty(yv):.1f}" font-size="{size}" text-anchor="{anchor}" fill="{color}">{s}</text>')

    def _ticks(self, lim, log, n=5):
        a, b = lim
        if log:
            return [10 ** e for e in range(math.ceil(math.log10(a) - 1e-9), math.floor(math.log10(b) + 1e-9) + 1)]
        step = (b - a) / n
        mag = 10 ** math.floor(math.log10(step))
        step = min((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= step), default=step)
        t = math.ceil(a / step) * step
        out = []
        while t <= b + 1e-9:
            out.append(round(t, 10)); t += step
        return out

    def render(self, xticks=None, yticks=None, xticklabels=None, yticklabels=None, legend_loc='ur'):
        o = [f'<rect x="{self.x}" y="{self.y}" width="{self.w}" height="{self.h}" fill="#fff" stroke="#bbb"/>']
        xt = xticks if xticks is not None else self._ticks(self.xlim, self.xlog)
        yt = yticks if yticks is not None else self._ticks(self.ylim, self.ylog)
        for i, t in enumerate(xt):
            X = self.tx(t)
            o.append(f'<line x1="{X:.1f}" x2="{X:.1f}" y1="{self.y}" y2="{self.y + self.h}" stroke="#eee"/>')
            lab = xticklabels[i] if xticklabels else _fmt(t)
            o.append(f'<text x="{X:.1f}" y="{self.y + self.h + 14}" font-size="10" text-anchor="middle" fill="#444">{lab}</text>')
        for i, t in enumerate(yt):
            Y = self.ty(t)
            o.append(f'<line x1="{self.x}" x2="{self.x + self.w}" y1="{Y:.1f}" y2="{Y:.1f}" stroke="#eee"/>')
            lab = yticklabels[i] if yticklabels else _fmt(t)
            o.append(f'<text x="{self.x - 5}" y="{Y + 3:.1f}" font-size="10" text-anchor="end" fill="#444">{lab}</text>')
        o.append(f'<svg x="{self.x}" y="{self.y}" width="{self.w}" height="{self.h}" overflow="hidden"><g transform="translate({-self.x},{-self.y})">')
        o += self.items
        o.append('</g></svg>')
        o.append(f'<text x="{self.x + self.w / 2}" y="{self.y - 8}" font-size="12" font-weight="600" text-anchor="middle" fill="#222">{self.title}</text>')
        o.append(f'<text x="{self.x + self.w / 2}" y="{self.y + self.h + 30}" font-size="11" text-anchor="middle" fill="#333">{self.xlabel}</text>')
        o.append(f'<text transform="translate({self.x - 38},{self.y + self.h / 2}) rotate(-90)" font-size="11" text-anchor="middle" fill="#333">{self.ylabel}</text>')
        if self.legend:
            lx = self.x + self.w - 8 if legend_loc[1] == 'r' else self.x + 8
            ly = self.y + 14 if legend_loc[0] == 'u' else self.y + self.h - 8 - 14 * (len(self.legend) - 1)
            for i, (lab, c, d) in enumerate(self.legend):
                yy = ly + 14 * i
                da = f' stroke-dasharray="{d}"' if d else ''
                if legend_loc[1] == 'r':
                    o.append(f'<line x1="{lx - 20}" x2="{lx}" y1="{yy - 4}" y2="{yy - 4}" stroke="{c}" stroke-width="2"{da}/>')
                    o.append(f'<text x="{lx - 24}" y="{yy}" font-size="10" text-anchor="end" fill="#222">{lab}</text>')
                else:
                    o.append(f'<line x1="{lx}" x2="{lx + 20}" y1="{yy - 4}" y2="{yy - 4}" stroke="{c}" stroke-width="2"{da}/>')
                    o.append(f'<text x="{lx + 24}" y="{yy}" font-size="10" fill="#222">{lab}</text>')
        self.f.parts += o


class Figure:
    def __init__(self, w, h, title=''):
        self.w, self.h, self.title, self.parts = w, h, title, []

    def axes(self, *a, **k):
        return Axes(self, *a, **k)

    def note(self, x, y, s, size=11, anchor='start', color='#333', weight='normal'):
        self.parts.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" fill="{color}" font-weight="{weight}">{s}</text>')

    def save(self, path):
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
                f'font-family="Helvetica, Arial, sans-serif"><rect width="100%" height="100%" fill="#fff"/>')
        if self.title:
            head += f'<text x="{self.w / 2}" y="22" font-size="14" font-weight="700" text-anchor="middle" fill="#111">{self.title}</text>'
        open(path, 'w').write(head + ''.join(self.parts) + '</svg>')
