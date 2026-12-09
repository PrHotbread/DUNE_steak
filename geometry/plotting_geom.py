import numpy as np


def plot_2d_nodes(plane, step, title="2D Geometry (nodes)", s=10):
    import matplotlib.pyplot as plt
    """
    Plot a 2D geometry where each mesh node is displayed as a point.

    Parameters
    ----------
    plane : ndarray (ny, nz)
        2D geometry array
    step : float
        Spatial resolution
    title : str
        Plot title
    s : float
        Marker size
    """

    ny, nz = plane.shape

    # Physical coordinates of the nodes
    Y, Z = np.meshgrid(
        np.arange(ny) * step,
        np.arange(nz) * step,
        indexing="ij"
    )

    plt.figure(figsize=(5, 5))

    # Plot empty nodes
    mask_empty = plane == np.min(plane)
    plt.scatter(
        Y[mask_empty],
        Z[mask_empty],
        s=s,
        c="orange",
        marker=".",
        label="Cu"
    )

    # Plot hole nodes
    mask_hole = plane == np.max(plane)
    plt.scatter(
        Y[mask_hole],
        Z[mask_hole],
        s=s,
        c="royalblue",
        marker=".",
        label="LAr"
    )

    plt.xlabel("z [mm]")
    plt.ylabel("y [mm]")
    plt.title(title)
    plt.axis("equal")
    plt.legend(markerscale=2)
    plt.tight_layout()
    plt.show()


def plot_2d_field_nodes(field, step, title="2D Field"):
    import numpy as np
    import matplotlib.pyplot as plt

    ny, nz = field.shape

    # Physical coordinates of the nodes
    Y, Z = np.meshgrid(
        np.arange(ny) * step,
        np.arange(nz) * step,
        indexing="ij"
    )

    fig, ax = plt.subplots(figsize=(7, 6))

    # Plot each node, colored according to its field value
    sc = ax.scatter(
        Z.flatten(),
        Y.flatten(),
        c=field.flatten(),
        cmap="viridis",
        s=10,
        marker=".",
    )

    # Colorbar
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label("Potential [V]")



    ax.set_xlabel("z [mm]")
    ax.set_ylabel("y [mm]")
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.grid(alpha=0.2)

    plt.tight_layout()
    plt.show()



def plot_2d_field(field, step, title="2D Field"):
    import numpy as np
    import matplotlib.pyplot as plt

    ny, nz = field.shape

    # Physical coordinates
    y = np.arange(ny) * step
    z = np.arange(nz) * step
    Z, Y = np.meshgrid(z, y)

    fig, ax = plt.subplots(figsize=(7, 6))

    # Continuous potential map
    pcm = ax.pcolormesh(
        Y,
        Z,
        field,
        cmap="viridis",
        shading="auto"
    )

    # Colorbar
    cbar = fig.colorbar(pcm, ax=ax)
    cbar.set_label("Potential [V]")

    ax.set_xlabel("y [mm]")
    ax.set_ylabel("z [mm]")
    ax.set_title(title)
    ax.set_aspect("equal")

    plt.tight_layout()
    plt.show()
