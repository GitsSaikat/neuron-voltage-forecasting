def draw_workflow(syn_trace, real_trace, save_fig):
    """Workflow of the forecasting networks, trust gate and pre-use checks, drawn with plain shapes (no icon files)."""
    W, H, UX, UY = 7.0, 5.2, 100, 74
    fig = plt.figure(figsize=(W, H))
    bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, UX); bg.set_ylim(0, UY); bg.axis('off')
    top = fig.add_axes([0, 0, 1, 1], facecolor='none'); top.set_xlim(0, UX); top.set_ylim(0, UY); top.axis('off')
    top.set_zorder(10)

    def panel(x, y, w, h, letter, title, fc=LIGHT):
        bg.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.2', fc=fc, ec='#D5DBDB', lw=0.8))
        top.text(x + 1.1, y + h - 1.2, letter, weight='bold', fontsize=8.5, color=NAVY, va='top')
        top.text(x + 4.2, y + h - 1.4, title, weight='bold', fontsize=7.0, color=NAVY, va='top')

    def note(x, y, s, **kw):
        kw.setdefault('color', NAVY); kw.setdefault('linespacing', 1.15); kw.setdefault('fontsize', 5.9)
        top.text(x, y, s, **kw)

    def arrow(p, q, color=NAVY, rad=0.0, lw=1.0, ms=7, ls='-'):
        top.add_patch(FancyArrowPatch(p, q, connectionstyle=f'arc3,rad={rad}', arrowstyle='-|>', mutation_scale=ms,
                                      color=color, lw=lw, linestyle=ls))

    def trace(x, y, w, h, v, col, lw=0.6, ls='-'):
        v = np.asarray(v, float)
        z = (v - v.min()) / (v.max() - v.min() + 1e-9)
        top.plot(x + w * np.linspace(0, 1, len(v)), y + h * z, color=col, lw=lw, ls=ls)

    def mini_cube(x, y, s, col):
        d = 0.45 * s
        for poly, f in (([(x, y), (x + s, y), (x + s, y + s), (x, y + s)], 0.35),
                        ([(x, y + s), (x + s, y + s), (x + s + d, y + s + d * 0.75), (x + d, y + s + d * 0.75)], 0.6),
                        ([(x + s, y), (x + s + d, y + d * 0.75), (x + s + d, y + s + d * 0.75), (x + s, y + s)], 0.05)):
            top.add_patch(Polygon(poly, closed=True, fc=shade(col, f), ec=NAVY, lw=0.4))

    y1, h1, w1, gap = 49.0, 24.0, 22.8, 2.6
    xs = [0.6 + i * (w1 + gap) for i in range(4)]

    panel(xs[0], y1, w1, h1, 'A', 'Signals')
    trace(xs[0] + 2.0, y1 + 15.0, w1 - 4.0, 3.8, syn_trace, NAVY)
    trace(xs[0] + 2.0, y1 + 8.4, w1 - 4.0, 4.4, real_trace, ORANGE)
    note(xs[0] + 2.0, y1 + 19.2, 'simulated', fontsize=5.0, color=GREY)
    note(xs[0] + 2.0, y1 + 13.1, 'recorded', fontsize=5.0, color=GREY, va='bottom')
    note(xs[0] + w1 / 2, y1 + 6.6, 'Seven Izhikevich phenotypes\nand 16 Allen mouse cortex\ncells under step currents',
         ha='center', va='top')

    panel(xs[1], y1, w1, h1, 'B', 'Split by current')
    split_col = {'train': NAVY, 'val': SKY, 'test_interp': ORANGE, 'test_extrap': RUST, 'test_far': PURPLE}
    cur = sorted((a, s) for s, v in S.SPLITS.items() for a in v)
    cw = (w1 - 4.0) / len(cur)
    for k, (a, s) in enumerate(cur):
        top.add_patch(Rectangle((xs[1] + 2.0 + k * cw, y1 + 12.0), cw * 0.82, 4.2, fc=split_col[s], ec='none'))
        note(xs[1] + 2.0 + (k + 0.41) * cw, y1 + 11.3, str(a), ha='center', va='top', fontsize=4.6, color=GREY)
    for k, (s, lab) in enumerate((('train', 'train'), ('val', 'validate'), ('test_interp', 'test inside'),
                                  ('test_extrap', 'test outside'))):
        xx = xs[1] + 2.0 + (k % 2) * 10.0
        yy = y1 + 18.8 - (k // 2) * 1.7
        top.add_patch(Rectangle((xx, yy - 0.5), 1.0, 1.0, fc=split_col[s], ec='none'))
        note(xx + 1.4, yy, lab, va='center', fontsize=4.8)
    note(xs[1] + w1 / 2, y1 + 6.6, 'Every test current is\nunseen in training; real\ncells split the same way',
         ha='center', va='top')

    panel(xs[2], y1, w1, h1, 'C', 'Forecasting engine')
    for k in range(4):
        mini_cube(xs[2] + 2.4 + k * 4.7, y1 + 10.6, 2.4, BLUE if k < 3 else SKY)
        if k < 3:
            arrow((xs[2] + 6.0 + k * 4.7, y1 + 11.8), (xs[2] + 6.9 + k * 4.7, y1 + 11.8), lw=0.6, ms=4)
    note(xs[2] + 2.6, y1 + 16.4, 'V, I window (5 ms)', fontsize=5.0, color=GREY)
    note(xs[2] + w1 - 2.0, y1 + 16.4, r'$\hat V_{t+1}$', fontsize=6.4, ha='right', color=ORANGE, weight='bold')
    note(xs[2] + w1 / 2, y1 + 6.6, 'Recurrent network reads\nthe last 50 samples and\npredicts the next one', ha='center',
         va='top')

    panel(xs[3], y1, w1, h1, 'D', 'Trust gate')
    rr = np.abs(np.random.default_rng(4).normal(0, 0.35, 120))
    rr[70:80] += np.array([1.0, 2.2, 2.8, 2.5, 2.0, 1.6, 1.2, 0.8, 0.5, 0.3])
    gx, gy, gw, gh = xs[3] + 2.0, y1 + 10.0, w1 - 4.0, 7.0
    top.add_patch(Rectangle((gx + gw * 70 / 120, gy), gw * 12 / 120, gh, fc=shade(ORANGE, 0.6), ec='none'))
    top.plot(gx + gw * np.linspace(0, 1, 120), gy + gh * rr / rr.max(), color=NAVY, lw=0.5)
    top.plot([gx, gx + gw], [gy + gh * 1.25 / rr.max()] * 2, color=RUST, lw=0.7, ls='--')
    note(gx + gw, gy + gh * 1.25 / rr.max() + 0.4, 'threshold', fontsize=4.8, color=RUST, ha='right', va='bottom')
    note(gx + gw * 76 / 120, gy + gh + 0.4, 'flag', fontsize=5.0, color=ORANGE, ha='center', weight='bold')
    note(xs[3] + w1 / 2, y1 + 6.6, 'Residual against a conformal\nthreshold from clean\nvalidation traces', ha='center',
         va='top')

    for i in range(3):
        arrow((xs[i] + w1 + 0.3, y1 + h1 / 2 + 2), (xs[i + 1] - 0.3, y1 + h1 / 2 + 2), lw=1.1)
    arrow((xs[3] + w1 / 2, y1 - 0.4), (xs[2] + w1 / 2, y1 - 0.4), color=ORANGE, rad=-0.22, lw=1.2, ms=8)
    note((xs[2] + xs[3]) / 2 + w1 / 2, y1 - 4.4, 'each sample is accepted or flagged', ha='center', va='top',
         color=ORANGE, weight='bold', fontsize=6.0)

    gy = 33.4
    bg.add_patch(FancyBboxPatch((0.6, gy), 98.8, 6.6, boxstyle='round,pad=0,rounding_size=1.0', fc='white', ec=NAVY, lw=0.9))
    note(2.2, gy + 3.3, 'Experiments', weight='bold', fontsize=7.0, va='center')
    for r in range(5):
        for c in range(6):
            bg.add_patch(Rectangle((17.0 + c * 1.5, gy + 0.6 + r * 1.1), 1.25, 0.85, fc=[NAVY, BLUE, SKY, '#AED6F1', '#D6EAF8'][r],
                                   ec='none'))
    note(27.0, gy + 3.3, '6 models x 5 seeds on simulated and recorded data, 6 artifact types at 4 sizes,\n'
         '12 design ablations x 3 seeds, latency on GPU and CPU', va='center', fontsize=6.0)
    arrow((50, gy - 0.2), (50, 30.6), lw=0.9)

    y3, h3 = 8.6, 21.6
    panel(xs[0], y3, w1, h3, 'E', 'Offline verification')
    for k, ok in enumerate((True, True, True, False)):
        yy = y3 + 15.4 - k * 2.3
        top.add_patch(Rectangle((xs[0] + 3.0, yy - 0.8), 1.6, 1.6, fc='white', ec=NAVY, lw=0.5))
        if ok:
            top.plot([xs[0] + 3.3, xs[0] + 3.8, xs[0] + 4.4], [yy, yy - 0.5, yy + 0.6], color=GREEN, lw=1.0)
        else:
            top.plot([xs[0] + 3.3, xs[0] + 4.3], [yy - 0.5, yy + 0.5], color=RUST, lw=1.0)
            top.plot([xs[0] + 3.3, xs[0] + 4.3], [yy + 0.5, yy - 0.5], color=RUST, lw=1.0)
        top.plot([xs[0] + 5.6, xs[0] + 5.6 + [12, 9, 13, 10][k]], [yy, yy], color=GREY, lw=1.6, solid_capstyle='round')
    note(xs[0] + w1 / 2, y3 + 6.0, 'Pass or fail checks: accuracy,\nspike timing, closed loop\nrates, false alarms', ha='center',
         va='top')

    panel(xs[1], y3, w1, h3, 'F', 'Recorded cells')
    trace(xs[1] + 2.0, y3 + 9.0, w1 - 4.0, 5.0, real_trace, NAVY, lw=0.55)
    trace(xs[1] + 2.0, y3 + 10.0, w1 - 4.0, 5.0, real_trace, ORANGE, lw=0.5, ls=(0, (2, 1.2)))
    note(xs[1] + 2.0, y3 + 16.0, 'recorded', fontsize=4.8, color=NAVY)
    note(xs[1] + w1 - 2.0, y3 + 16.0, 'one-step forecast', fontsize=4.8, color=ORANGE, ha='right')
    note(xs[1] + w1 / 2, y3 + 6.0, 'Same engine and gate on\nAllen Cell Types patch\nclamp sweeps', ha='center', va='top')

    panel(xs[2], y3, w1, h3, 'G', 'Design guidelines')
    hb = [3.0, 4.6, 5.8, 6.2, 6.3]
    for k, hh in enumerate(hb):
        top.add_patch(Rectangle((xs[2] + 4.0 + k * 3.2, y3 + 8.8), 2.2, hh, fc=ORANGE if k == 2 else shade(BLUE, 0.35),
                                ec=NAVY, lw=0.4))
    top.plot([xs[2] + 3.4, xs[2] + 20.0], [y3 + 8.8, y3 + 8.8], color=NAVY, lw=0.6)
    note(xs[2] + w1 / 2, y3 + 6.0, 'Window, width, depth and\nnumber of training currents\nagainst accuracy and cost',
         ha='center', va='top')

    panel(xs[3], y3, w1, h3, 'H', 'Deployment')
    cx, cy, rad = xs[3] + w1 / 2, y3 + 9.6, 5.4
    th = np.linspace(np.pi, 0, 60)
    top.plot(cx + rad * np.cos(th), cy + rad * np.sin(th), color=NAVY, lw=1.0)
    th2 = np.linspace(np.pi * 0.35, 0, 20)
    top.plot(cx + rad * np.cos(th2), cy + rad * np.sin(th2), color=GREEN, lw=2.2)
    top.plot([cx, cx + 0.8 * rad * np.cos(0.8)], [cy, cy + 0.8 * rad * np.sin(0.8)], color=RUST, lw=1.1)
    top.add_patch(plt.Circle((cx, cy), 0.45, fc=NAVY, ec='none'))
    note(cx + rad + 0.3, cy, 'real\ntime', fontsize=4.8, color=GREEN, va='bottom')
    note(xs[3] + w1 / 2, y3 + 6.0, 'Latency per sample and\nchannels served in real\ntime on GPU and CPU', ha='center',
         va='top')
    for i in range(3):
        arrow((xs[i] + w1 + 0.3, y3 + h3 / 2 + 1.5), (xs[i + 1] - 0.3, y3 + h3 / 2 + 1.5), lw=1.1)

    ty = 2.0
    note(2.2, ty + 1.6, 'Reported', weight='bold', fontsize=7.0, va='center')
    chips = ['RMSE, MAE, R2', 'spike coincidence', 'van Rossum', 'ISI and CV', 'AUROC', 'false alarms per s', 'latency']
    x = 14.0
    for k, c in enumerate(chips):
        w = 0.72 * len(c) + 1.8
        bg.add_patch(FancyBboxPatch((x, ty + 0.3), w, 2.6, boxstyle='round,pad=0,rounding_size=0.6',
                                    fc=[NAVY, BLUE, BLUE, BLUE, ORANGE, ORANGE, GREEN][k], ec='none'))
        note(x + w / 2, ty + 1.6, c, ha='center', va='center', color='white', weight='bold', fontsize=5.4)
        x += w + 0.8
    save_fig(fig, 'fig01_workflow')


def draw_architecture(engine, save_fig):
    """Engine and trust gate drawn as tensors and layers, in the same style as the workflow figure."""
    net = S.make_model(engine)[0]
    rnn_p = [sum(p.numel() for n, p in net.rnn.named_parameters() if n.endswith(f'_l{l}')) for l in range(2)]
    head_p = S.n_params(net.head)
    total = sum(rnn_p) + head_p
    macs = S.macs(engine)
    rng = np.random.default_rng(3)
    fig = plt.figure(figsize=(7.0, 3.3))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100); ax.set_ylim(-3.4, 46.0); ax.axis('off')
    DX, DY, FS = 0.55, 0.42, 5.6

    def cuboid(x, y, w, h, d, col, alpha=1.0, z=3, lw=0.5):
        dx, dy = d * DX, d * DY
        for poly, f in (([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], 0.35),
                        ([(x, y + h), (x + w, y + h), (x + w + dx, y + h + dy), (x + dx, y + h + dy)], 0.6),
                        ([(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w, y + h)], 0.05)):
            ax.add_patch(Polygon(poly, closed=True, fc=shade(col, f), ec=NAVY, lw=lw, alpha=alpha, zorder=z))
        return x + w + dx, y + h / 2

    def arrow(x0, y0, x1, y1, col=NAVY, lw=0.7, z=2, ls='-'):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=6, lw=lw, color=col, zorder=z,
                                     shrinkA=0, shrinkB=0, linestyle=ls))

    def head_title(x, s, sub=None, sub2=None):
        ax.text(x, 44.0, s, fontsize=6.6, fontweight='bold', ha='center')
        if sub:
            ax.text(x, 41.8, sub, fontsize=FS, ha='center', color=GREY)
        if sub2:
            ax.text(x, 40.2, sub2, fontsize=FS, ha='center', color=GREY)

    # input window
    x0 = 0.8
    demo = S.make_traces('demo', [10])[0]
    k0 = int(np.argmax(demo['V'][300:]) + 300) - 40
    v = demo['V'][k0:k0 + 50]
    vz = (v - v.min()) / (v.max() - v.min())
    t = np.linspace(0, 1, 50)
    for k in range(50):
        ax.add_patch(Rectangle((x0 + 1.0 + k * 0.22, 24.5), 0.2, 9.0 * vz[k] + 0.3, fc=shade(NAVY, 0.45), ec='none'))
    ax.plot(x0 + 1.0 + 11.0 * t, 24.5 + 9.0 * vz + 0.3, color=NAVY, lw=0.7)
    ax.add_patch(Rectangle((x0 + 1.0, 17.0), 11.0, 4.0, fc=shade(ORANGE, 0.55), ec=NAVY, lw=0.35))
    ax.text(x0 + 0.6, 29.0, 'V', fontsize=6.2, ha='right', va='center', fontweight='bold')
    ax.text(x0 + 0.6, 19.0, 'I', fontsize=6.2, ha='right', va='center', fontweight='bold', color=RUST)
    ax.text(x0 + 6.5, 44.0, 'Input', fontsize=6.6, fontweight='bold', ha='center')
    ax.text(x0 + 6.5, 41.8, 'last 50 samples', fontsize=FS, ha='center', color=GREY)
    ax.text(x0 + 6.5, 6.4, r'$x\in\mathbb{R}^{50\times 2}$', fontsize=6.4, ha='center')
    ax.text(x0 + 6.5, 4.2, '5 ms at 10 kHz', fontsize=FS, ha='center', color=GREY)
    ax.text(x0 + 6.5, 14.6, 'scaled to [-1, 1]\non training currents', fontsize=5.0, ha='center', va='top', color=RUST,
            linespacing=1.15)

    # recurrent engine, two stacked layers unrolled over time (ghost copies)
    ex, eh, ew, ed = 19.0, 20.0, 1.4, 3.0
    yb = 13.0
    arrow(x0 + 12.6, 25.0, ex - 0.4, yb + eh / 2)
    xe = ex
    for li in range(2):
        xl = ex + li * 11.0
        for k, a in ((3, 0.15), (2, 0.25), (1, 0.4)):
            cuboid(xl + k * 0.8, yb + k * 0.95, ew, eh, ed, BLUE if li == 0 else SKY, alpha=a, z=1)
        xe, ym = cuboid(xl, yb, ew, eh, ed, BLUE if li == 0 else SKY)
        ax.text(xl + 1.4, yb - 1.0, f'layer {li + 1}\n{2 if li == 0 else 256} to 256', fontsize=4.9, ha='center',
                va='top', linespacing=1.15)
        if li == 0:
            arrow(xe + 0.3, ym, xe + 7.6, ym)
            ax.text(xe + 5.3, ym - 0.8, 'dropout\n0.2', fontsize=4.6, ha='center', va='top', color=GREY)
    enx = (ex + xe + 3.0) / 2
    head_title(enx, f'Recurrent engine ({engine})', 'same weights at each', 'of the 50 time steps')
    ax.text(enx, 6.4, r'$h_t=\mathrm{' + engine + r'}(x_t, h_{t-1})$', fontsize=6.4, ha='center')
    ax.text(enx, 4.2, f'{sum(rnn_p):,} parameters', fontsize=FS, ha='center', color=BLUE)

    # last hidden state
    hx, hy0, hh = xe + 4.4, 12.0, 22.0
    arrow(xe + 0.3, ym, hx - 0.3, ym)
    cmap = plt.get_cmap('Blues')
    for j in range(16):
        ax.add_patch(Rectangle((hx, hy0 + j * hh / 16), 1.4, hh / 16, fc=cmap(rng.uniform(0.15, 0.9)), ec='none', zorder=3))
    ax.add_patch(Rectangle((hx, hy0), 1.4, hh, fc='none', ec=NAVY, lw=0.4, zorder=4))
    ax.text(hx + 0.7, hy0 + hh + 0.8, r'$h_{50}$', fontsize=6.2, ha='center')
    ax.text(hx + 0.7, hy0 - 1.0, '256', fontsize=4.9, ha='center', va='top')

    # head
    def nodes(x, n, yc, span, col):
        ys = np.linspace(yc - span / 2, yc + span / 2, n) if n > 1 else [yc]
        for y in ys:
            ax.add_patch(Circle((x, y), 0.6, fc=shade(col, 0.4), ec=NAVY, lw=0.35, zorder=4))
        return list(ys)

    yc = hy0 + hh / 2
    n1x, n2x, n3x = hx + 7.0, hx + 13.0, hx + 18.5
    l1 = nodes(n1x, 8, yc, 16.0, GREEN)
    l2 = nodes(n2x, 6, yc, 11.0, GREEN)
    l3 = nodes(n3x, 1, yc, 0, ORANGE)
    for j in range(16):
        for y1 in l1[::2]:
            ax.plot([hx + 1.4, n1x - 0.6], [hy0 + (j + 0.5) * hh / 16, y1], color=GREY, lw=0.12, alpha=0.5, zorder=2)
    for y1 in l1:
        for y2 in l2:
            ax.plot([n1x + 0.6, n2x - 0.6], [y1, y2], color=GREY, lw=0.18, alpha=0.6, zorder=2)
    for y2 in l2:
        ax.plot([n2x + 0.6, n3x - 0.6], [y2, l3[0]], color=GREY, lw=0.25, alpha=0.8, zorder=2)
    ax.text(n1x, yc + 9.2, '128', fontsize=5.4, ha='center')
    ax.text(n2x, yc + 6.6, '64', fontsize=5.4, ha='center')
    ax.text(n1x, hy0 - 1.0, 'LayerNorm\nReLU', fontsize=4.9, ha='center', va='top', linespacing=1.15)
    ax.text(n2x, hy0 - 1.0, 'ReLU', fontsize=4.9, ha='center', va='top')
    hdx = (hx + n3x) / 2 + 2.0
    head_title(hdx, 'Head', 'two hidden layers')
    ax.text(hdx, 6.4, r'$256\rightarrow 128\rightarrow 64\rightarrow 1$', fontsize=6.4, ha='center')
    ax.text(hdx, 4.2, f'{head_p:,} parameters', fontsize=FS, ha='center', color=BLUE)

    # output
    ox = n3x + 2.4
    arrow(n3x + 0.7, yc, ox, yc)
    ax.text(ox + 0.3, yc + 1.6, r'$\hat V_{t+1}$', fontsize=7.0, ha='left', color=ORANGE, fontweight='bold')
    ax.text(ox + 0.3, yc - 1.2, 'next sample', fontsize=5.2, ha='left', color=NAVY)
    ax.text(ox + 0.3, yc - 2.8, 'back to mV', fontsize=5.2, ha='left', color=GREY)

    # trust gate panel
    gx0, gw = 71.5, 28.0
    ax.add_patch(FancyBboxPatch((gx0, 3.0), gw, 39.0, boxstyle='round,pad=0,rounding_size=1.2', fc=LIGHT, ec='#D5DBDB',
                                lw=0.8, zorder=0))
    ax.text(gx0 + gw / 2, 44.0, 'Trust gate', fontsize=6.6, fontweight='bold', ha='center')
    ax.text(gx0 + gw / 2, 39.4, r'$r_t=|V_{t+1}-\hat V_{t+1}|$', fontsize=6.2, ha='center')
    ax.text(gx0 + gw / 2, 37.2, r'$s_t=\max(r_{t-9},\dots,r_t)$', fontsize=6.0, ha='center')
    ax.text(gx0 + gw / 2, 35.2, '1 ms causal max', fontsize=5.0, ha='center', color=GREY)
    arrow(ox + 5.2, yc, gx0 - 0.3, yc)
    rr = np.abs(rng.normal(0, 0.35, 90))
    rr[52:60] += np.array([1.2, 2.4, 2.9, 2.5, 1.9, 1.3, 0.8, 0.4])
    px, py, pw, ph = gx0 + 3.0, 21.0, gw - 6.0, 11.0
    ax.add_patch(Rectangle((px + pw * 52 / 90, py), pw * 10 / 90, ph, fc=shade(ORANGE, 0.6), ec='none', zorder=1))
    ax.plot(px + pw * np.linspace(0, 1, 90), py + ph * rr / rr.max(), color=NAVY, lw=0.5, zorder=2)
    thr_y = py + ph * 1.3 / rr.max()
    ax.plot([px, px + pw], [thr_y, thr_y], color=RUST, lw=0.7, ls='--', zorder=2)
    ax.text(px + pw, thr_y + 0.4, r'$q_{1-\alpha}$', fontsize=5.6, color=RUST, ha='right', va='bottom')
    ax.plot([px, px], [py, py + ph], color=NAVY, lw=0.4); ax.plot([px, px + pw], [py, py], color=NAVY, lw=0.4)
    ax.text(gx0 + gw / 2, 18.4, 'threshold: conformal quantile', fontsize=5.0, ha='center', color=RUST)
    ax.text(gx0 + gw / 2, 16.8, 'of s on clean validation traces', fontsize=5.0, ha='center', color=RUST)
    for k, (lab, c) in enumerate((('accept if s below', GREEN), ('flag if s above', ORANGE))):
        yy = 12.6 - k * 3.0
        ax.add_patch(FancyBboxPatch((gx0 + 6.0, yy - 1.0), gw - 12.0, 2.1, boxstyle='round,pad=0,rounding_size=0.5', fc=c,
                                    ec='none', zorder=2))
        ax.text(gx0 + gw / 2, yy, lab, fontsize=5.4, ha='center', va='center', color='white', fontweight='bold', zorder=3)
    ax.text(gx0 + gw / 2, 4.2, 'no labels or retraining', fontsize=5.0, ha='center', color=GREY)
    ax.plot([x0 + 13.4, x0 + 13.4, gx0 + 2.0], [21.5, 1.0, 1.0], color=GREY, lw=0.5, ls=(0, (2, 2)))
    arrow(gx0 + 2.0, 1.0, gx0 + 2.0, 3.2, col=GREY, lw=0.5)
    ax.text(gx0 - 6.0, 1.4, r'observed $V_{t+1}$', fontsize=5.0, ha='center', va='bottom', color=GREY)

    # parameter budget
    bx, by, bw, bh = 19.0, -3.0, 22.0, 1.0
    x = bx
    for nm, n, c in (('layer 1', rnn_p[0], BLUE), ('layer 2', rnn_p[1], SKY), ('head', head_p, GREEN)):
        w = bw * n / total
        ax.add_patch(Rectangle((x, by), w, bh, fc=shade(c, 0.35), ec='white', lw=0.5))
        x += w
    share = ', '.join(f'{nm} {100 * n / total:.0f}%' for nm, n in (('layer 1', rnn_p[0]), ('layer 2', rnn_p[1]), ('head', head_p)))
    ax.text(bx + bw + 0.8, by + bh / 2, f'{total:,} parameters: {share}; {macs / 1e6:.1f} M MACs per sample',
            fontsize=4.9, ha='left', va='center')
    save_fig(fig, 'fig02_architecture')
    return dict(layer1=rnn_p[0], layer2=rnn_p[1], head=head_p, total=total, macs=macs)
