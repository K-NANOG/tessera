"""Model adapters that plug external perturbation models into the CES harness.

Each adapter implements the :class:`tessera.ces.PerturbationModel` protocol. They are
intentionally **not** imported here: an adapter may depend on a heavy ML stack (torch,
torch-geometric, scanpy, squidpy, the ``spatial_gnn`` clone) that is absent on the bare
host. Import the specific adapter module directly where its environment is available, e.g.::

    from tessera.adapters.spatialprop import SpatialPropAdapter

so that ``import tessera`` stays lightweight and dependency-free.
"""
