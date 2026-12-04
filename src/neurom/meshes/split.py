"""Split mesh nodes so that a continuous field may jump there."""

import torch


def split_nodes(positions, elements, nodes="all"):
    """Give every element touching a split node its own copy of that node.

    A Lagrange field (e.g. P1) on the returned mesh is continuous across the
    nodes left as they are and may jump across the split ones: the elements
    on either side no longer share a node, hence no DOF. Splitting every node
    gives the discontinuous space of the same degree (DG1 from P1). The
    discontinuity comes from the topology alone: no new element, no new DOF
    numbering.

    The copies of a node sit at the same position, so the mesh is no longer
    conforming. Point location returns one of the elements sharing the
    position, so a field is single-valued only away from the split nodes.

    Numbering: elements are scanned in order, and their nodes in local order;
    each node, or copy of a split node, gets the next index the first time it
    is met. With nothing split, this gives back the input mesh when its nodes
    are numbered in that order (e.g. a 1-D mesh from left to right).

    Warning:
        - Node indices change: translate any index given on the input mesh
          (e.g. Dirichlet nodes) through ``parent``, e.g.
          ``(parent == v).nonzero()`` for the copies of node ``v``. A condition
          meant for a split node must be imposed on all its copies.
        - In 2-D, splitting a vertex also splits the edges ending there: with
          DOFs on edges (P2, ...), the field may jump along those edges, not
          only at the vertex. A topology that counts the facets seen once
          sees these edges (or, in 1-D, the copies) as boundary.
        - A node that no element references is dropped.

    Args:
        positions (torch.Tensor): Node positions, shape ``(N_nodes, dim)``.
        elements (torch.Tensor): Node indices of each element, shape
            ``(N_elements, N_simplex)``.
        nodes (str or Sequence[int] or torch.Tensor): Indices of the nodes to
            split (integers, duplicates ignored), or ``"all"``. A node touched
            by a single element (e.g. a boundary node in 1-D) keeps a single
            copy.

    Returns:
        tuple: ``(positions, elements, parent)``: the new positions
        ``(N_new, dim)``, the new elements ``(N_elements, N_simplex)`` and
        ``parent`` ``(N_new,)``, the input node of each new node, on the
        device of ``elements``.

    Raises:
        ValueError: If ``nodes`` is a string other than ``"all"``, is not a
            collection of integers (booleans and floats are refused), or
            holds an index outside ``[0, N_nodes)``.

    Example:
        Three bars on four nodes, node 1 split: the bars ``[0, 1]`` and
        ``[1, 2]`` get distinct copies of it.

        >>> positions = torch.tensor([[0.0], [1.0], [2.0], [3.0]])
        >>> elements = torch.tensor([[0, 1], [1, 2], [2, 3]])
        >>> _, new_elements, parent = split_nodes(positions, elements, [1])
        >>> new_elements.tolist()
        [[0, 1], [2, 3], [3, 4]]
        >>> parent.tolist()
        [0, 1, 1, 2, 3]
    """
    split = _split_set(nodes, positions.shape[0])

    new_index = {}  # (node, element or None) -> new node index
    parent = []
    new_elements = torch.empty_like(elements)
    for e, row in enumerate(elements.tolist()):
        for j, node in enumerate(row):
            key = (node, e if node in split else None)
            if key not in new_index:
                new_index[key] = len(parent)
                parent.append(node)
            new_elements[e, j] = new_index[key]

    parent = torch.tensor(parent, dtype=torch.long, device=elements.device)
    return positions[parent], new_elements, parent


def _split_set(nodes, n_nodes):
    """The set of node indices to split, checked (see `split_nodes`)."""
    if isinstance(nodes, str):
        if nodes != "all":
            raise ValueError(
                f'nodes must be "all" or a sequence of indices, got {nodes!r}'
            )
        return set(range(n_nodes))
    try:
        indices = torch.as_tensor(nodes).reshape(-1)
    except (TypeError, ValueError, RuntimeError) as error:
        raise ValueError(
            f"nodes must be a sequence of integer indices, got {nodes!r}"
        ) from error
    if indices.numel() > 0 and (
        indices.dtype == torch.bool
        or indices.is_floating_point()
        or indices.is_complex()
    ):
        raise ValueError(f"nodes must hold integer indices, got dtype {indices.dtype}")
    split = set(indices.tolist())
    outside = sorted(i for i in split if not 0 <= i < n_nodes)
    if outside:
        raise ValueError(f"node indices outside [0, {n_nodes}): {outside}")
    return split
