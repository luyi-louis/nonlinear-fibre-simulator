"""Static plotting orchestration from the pinned GPL ``pyofss`` source."""

from __future__ import annotations

from matplotlib import cm
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import subprocess


labels = {
    "t": "Time, $t \\, (ps)$",
    "nu": r"Frequency, $\nu \, (THz)$",
    "Lambda": r"Wavelength, $\lambda \, (nm)$",
    "P_t": "Power, $|A(z, t)|^2 \\, (W)$",
    "P_nu": r"Power, $|\tilde{A}(z, \nu)|^2 \, (a.u.)$",
    "P_lambda": r"Power, $|\tilde{A}(z, \lambda|^2 \, (a.u.)$",
    "z": "Fibre length, $z \\, (km)$",
    "phi": "Phase, $\phi(t) \\, (rad)$",
    "chirp": "Frequency chirp, $\delta \omega \\, (rad / ps)$",
    "t_normal": r"Normalised time, $\frac{t}{T_0}$",
    "xi": r"Normalised distance, $\xi = \frac{z}{L_D}$",
    "xi_prime": r"Normalised distance, $\xi' = \frac{z}{L_D'}$",
}


def map_plot(
    x,
    y,
    z,
    x_label="",
    y_label="",
    z_label="",
    interpolation="lanczos",
    use_colour=True,
    filename="",
    y_range=None,
):
    print("\nGenerating map_plot...")
    plt.clf()

    plt.xlabel(x_label)
    plt.ylabel(z_label)

    if use_colour:
        cmap = cm.jet
    else:
        cmap = cm.gray

    im = plt.imshow(
        y,
        interpolation=interpolation,
        origin="lower",
        aspect="auto",
        cmap=cmap,
        extent=(x[0], x[-1], z[0], z[-1]),
    )

    cb = plt.colorbar(im, use_gridspec=True)
    cb.set_label(y_label)

    if y_range is not None:
        im.set_clim(y_range)

    plt.tight_layout()

    if filename:
        plt.savefig(filename)
        print("Wrote file", filename)
    else:
        plt.show()


def waterfall_plot(
    x,
    y,
    z,
    x_label="",
    y_label="",
    z_label="",
    use_poly=True,
    alpha=0.2,
    filename="",
    y_range=None,
    x_range=None,
):
    print("\nGenerating waterfall_plot...")
    plt.clf()

    fig = plt.figure()
    ax = fig.gca(projection="3d")

    data = [list(zip(x, y[n])) for n, z_n in enumerate(z)]

    if use_poly:
        from matplotlib.collections import PolyCollection

        curves = PolyCollection(data, closed=False)
    else:
        from matplotlib.collections import LineCollection

        curves = LineCollection(data)

    curves.set_alpha(alpha)

    ax.add_collection3d(curves, zs=z, zdir="y")

    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_zlabel(z_label)

    if x_range is None:
        ax.set_xlim3d(x[0], x[-1])
    else:
        ax.set_xlim3d(x_range)

    ax.set_ylim3d(z[0], z[-1])

    if y_range is not None:
        ax.set_zlim3d(y_range)

    plt.tight_layout()

    if filename:
        plt.savefig(filename)
        print("Wrote file", filename)
    else:
        plt.show()


def single_plot(
    x,
    y,
    x_label="",
    y_label="",
    label="",
    x_range=None,
    y_range=None,
    use_fill=True,
    alpha=0.2,
    filename="",
    style="b-",
    fill_colour="b",
):
    print("\nGenerating single_plot...")
    plt.clf()

    plt.plot(x, y, style, label=label)

    if use_fill:
        plt.fill_between(x, y, color=fill_colour, alpha=alpha)

    plt.xlabel(x_label)
    plt.ylabel(y_label)

    if x_range is not None:
        plt.xlim(x_range)
    if y_range is not None:
        plt.ylim(y_range)

    if label is not "":
        plt.legend()

    if filename:
        plt.savefig(filename)
        print("Wrote file", filename)
    else:
        plt.show()


def double_plot(
    x,
    y,
    X,
    Y,
    x_label="",
    y_label="",
    X_label="",
    Y_label="",
    x_range=None,
    y_range=None,
    X_range=None,
    Y_range=None,
    use_fill=True,
    alpha=0.2,
    filename="",
):
    print("\nGenerating double_plot...")

    plt.clf()

    ax1 = plt.subplot(211)
    ax2 = plt.subplot(212)

    ax1.plot(x, y)
    ax2.plot(X, Y)

    if use_fill:
        ax1.fill_between(x, y, alpha=alpha)
        ax2.fill_between(X, Y, alpha=alpha)

    ax1.set_xlabel(x_label)
    ax1.set_ylabel(y_label)

    ax2.set_xlabel(X_label)
    ax2.set_ylabel(Y_label)

    if x_range is not None:
        ax1.set_xlim(x_range)
    if y_range is not None:
        ax1.set_ylim(y_range)

    if X_range is not None:
        ax2.set_xlim(X_range)
    if Y_range is not None:
        ax2.set_ylim(Y_range)

    plt.tight_layout()

    if filename:
        plt.savefig(filename)
        print("Wrote file", filename)
    else:
        plt.show()


def multi_plot(
    x,
    ys,
    zs=[],
    x_label="",
    y_label="",
    z_labels=[""],
    x_range=None,
    y_range=None,
    use_fill=True,
    alpha=0.2,
    filename="",
):
    print("\nGenerating multi_plot...")
    plt.clf()

    if len(zs) < 6:
        colours = ["blue", "green", "red", "orange", "purple"]
    else:
        colours = ["blue" for z in zs]

    for n, y in enumerate(ys):
        if len(z_labels) > 1:
            plt.plot(x, y, label=z_labels[n])
        else:
            plt.plot(x, y, label=z_labels[0].format(zs[n]))

        if use_fill:
            plt.fill_between(x, y, alpha=alpha, color=colours[n])

        plt.xlabel(x_label)
        plt.ylabel(y_label)

    if x_range is not None:
        plt.xlim(x_range)
    if y_range is not None:
        plt.ylim(y_range)

    leg = plt.legend(loc="best", fancybox=True)
    leg.get_frame().set_alpha(0.5)

    if filename:
        plt.savefig(filename)
        print("Wrote file", filename)
    else:
        plt.show()


def quad_plot(
    x,
    ys,
    zs,
    x_label="",
    y_label="",
    z_labels=[""],
    x_range=None,
    y_range=None,
    use_fill=True,
    alpha=0.2,
    filename="",
):
    print("\nGenerating quad_plot...")
    plt.clf()

    colours = ["blue", "green", "red", "orange"]

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(
        2, 2, sharex=True, sharey=True
    )
    axs = [ax1, ax2, ax3, ax4]

    for n, y in enumerate(ys):
        if len(z_labels) > 1:
            axs[n].plot(x, y, label=z_labels[n], color=colours[n])
        else:
            axs[n].plot(
                x, y, label=z_labels[0].format(zs[n]), color=colours[n]
            )

        if use_fill:
            axs[n].fill_between(x, y, alpha=alpha, color=colours[n])

        if x_range is not None:
            axs[n].set_xlim(x_range)
        if y_range is not None:
            axs[n].set_ylim(y_range)

        leg = axs[n].legend(loc="best", fancybox=True)
        leg.get_frame().set_alpha(0.5)

    ax1.set_ylabel(y_label)
    ax3.set_ylabel(y_label)
    ax3.set_xlabel(x_label)
    ax4.set_xlabel(x_label)

    plt.tight_layout()

    if filename:
        plt.savefig(filename)
        print("Wrote file", filename)
    else:
        plt.show()


def animated_plot(
    x,
    y,
    z,
    x_label="",
    y_label="",
    z_label="",
    x_range=None,
    y_range=None,
    alpha=0.2,
    fps=5,
    clear_temp=True,
    frame_prefix="_tmp",
    filename="",
):
    print("\nGenerating animated_plot...")

    fig = plt.figure()

    plt.xlabel(x_label)
    plt.ylabel(y_label)

    if x_range is not None:
        plt.xlim(x_range)
    if y_range is not None:
        plt.ylim(y_range)

    ax = fig.add_subplot(111)

    images = []
    for i in range(len(y)):
        line, = plt.plot(x, y[i], "b-")
        label = plt.legend([line], [z_label.format(z[i])])
        ax.add_artist(label)
        fill = plt.fill_between(x, y[i], facecolor="blue", alpha=alpha)
        images.append((line, label, fill))

    ani = animation.ArtistAnimation(
        fig, images, blit=True, interval=1e3 / fps
    )

    if filename:
        ani.save(
            filename,
            fps=fps,
            clear_temp=clear_temp,
            frame_prefix=frame_prefix,
        )
        print("Wrote file", filename)
    else:
        plt.show()


def convert_video(filename, output="ogv"):
    import os

    out_file = os.path.splitext(filename)[0]

    if output == "ogv":
        command = ("ffmpeg2theora", "{0}".format(filename))
    elif output == "webm":
        command = (
            "ffmpeg",
            "-i",
            "{0}".format(filename),
            "-b",
            "1500k",
            "-vcodec",
            "libvpx",
            "-acodec",
            "libvorbis",
            "-ab",
            "160000",
            "-f",
            "webm",
            "-g",
            "30",
            "{0}".format(".".join([out_file, output])),
        )
    elif output == "mp4":
        command = (
            "ffmpeg",
            "-i",
            "{0}".format(filename),
            "-b",
            "1500k",
            "-vcodec",
            "libx264",
            "-vpre",
            "slow",
            "-vpre",
            "baseline",
            "-g",
            "30",
            "{0}".format(".".join([out_file, output])),
        )

    print("\n\nConverting video using command:\n%s\n\n" % " ".join(command))
    subprocess.check_call(command)

    print("\nWrote file", ".".join([out_file, output]))


__all__ = [
    "labels",
    "map_plot",
    "waterfall_plot",
    "single_plot",
    "double_plot",
    "multi_plot",
    "quad_plot",
    "animated_plot",
    "convert_video",
]
