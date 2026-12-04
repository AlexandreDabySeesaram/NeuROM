import numpy as np
import pytest
import torch

from neurom.fields import Field
from neurom.geometry import IsoparametricMapping1D
from neurom.interpolation import PointWiseInterpolator
from neurom.meshes import Connectivity, Mesh, split_nodes
from neurom.shape_functions import LinearBar

torch.set_default_dtype(torch.float32)


def bars(n_elements):
    """Uniform 1-D mesh on [0, n_elements], nodes numbered from left to right."""
    positions = torch.arange(n_elements + 1, dtype=torch.float32).unsqueeze(-1)
    elements = torch.vstack(
        [torch.arange(0, n_elements), torch.arange(1, n_elements + 1)]
    ).T
    return positions, elements


def test_nothing_split_gives_back_the_mesh():
    positions, elements = bars(3)

    new_positions, new_elements, parent = split_nodes(positions, elements, ())

    assert torch.equal(new_elements, elements)
    assert torch.equal(parent, torch.arange(4))
    assert torch.equal(new_positions, positions)


def test_one_interior_node_split_in_1d():
    """Node 1 gets one copy per bar touching it; the others are unchanged."""
    positions, elements = bars(3)

    new_positions, new_elements, parent = split_nodes(positions, elements, [1])

    assert new_elements.tolist() == [[0, 1], [2, 3], [3, 4]]
    assert parent.tolist() == [0, 1, 1, 2, 3]
    assert new_positions.reshape(-1).tolist() == pytest.approx(
        [0.0, 1.0, 1.0, 2.0, 3.0], rel=1e-12
    )


def test_all_split_in_1d_gives_two_nodes_per_element():
    """DG1 from P1: no node shared, boundary nodes keep a single copy."""
    positions, elements = bars(3)

    new_positions, new_elements, parent = split_nodes(positions, elements, "all")

    assert new_elements.tolist() == [[0, 1], [2, 3], [4, 5]]
    assert parent.tolist() == [0, 1, 1, 2, 2, 3]
    assert torch.equal(new_positions, positions[parent])


def test_boundary_node_split_changes_nothing_in_1d():
    positions, elements = bars(3)

    _, new_elements, parent = split_nodes(positions, elements, [0, 3])

    assert torch.equal(new_elements, elements)
    assert torch.equal(parent, torch.arange(4))


def test_shared_vertex_split_in_2d():
    """Two triangles sharing the edge (1, 2): splitting vertex 1 only gives
    each triangle its own copy of 1, vertex 2 stays shared."""
    positions = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    elements = torch.tensor([[0, 1, 2], [1, 3, 2]])

    new_positions, new_elements, parent = split_nodes(positions, elements, [1])

    assert new_elements.tolist() == [[0, 1, 2], [3, 4, 2]]
    assert parent.tolist() == [0, 1, 2, 1, 3]
    assert torch.equal(new_positions, positions[parent])


def test_p1_field_jumps_at_a_split_node():
    """A P1 field on the split mesh takes one value on each side of the split
    node, and is unchanged inside the elements away from it."""
    positions, elements = bars(3)
    positions, elements, parent = split_nodes(positions, elements, [1])
    connectivity = Connectivity(torch.arange(parent.numel()), elements)
    mesh = Mesh(
        connectivity, Field(name="x", connectivity=connectivity, values=positions)
    )
    # u = 1 left of x = 1, u = -2 right of it (copies 1 and 2 of node 1)
    values = torch.tensor([[1.0], [1.0], [-2.0], [-2.0], [-2.0]])
    u = Field(name="u", connectivity=connectivity, values=values)
    sf = LinearBar()
    interpolator = PointWiseInterpolator(mesh, sf, u, IsoparametricMapping1D(sf, mesh))

    out = interpolator.at_position(
        torch.tensor([[0.5], [1.0 - 1e-4], [1.0 + 1e-4], [2.5]])
    )

    assert out.reshape(-1).tolist() == pytest.approx([1.0, 1.0, -2.0, -2.0], rel=1e-6)


@pytest.mark.parametrize(
    "nodes", [torch.tensor([1]), np.array([1]), (1, 1), torch.tensor(1), 1]
)
def test_accepts_integer_collections(nodes):
    """Tensors, arrays, duplicates and a single index all split node 1."""
    positions, elements = bars(3)

    _, new_elements, parent = split_nodes(positions, elements, nodes)

    assert new_elements.tolist() == [[0, 1], [2, 3], [3, 4]]
    assert parent.tolist() == [0, 1, 1, 2, 3]


@pytest.mark.parametrize("nodes", [[], torch.tensor([]), np.array([])])
def test_empty_nodes_split_nothing(nodes):
    """An empty collection splits nothing, even with the float dtype that an
    empty tensor or array gets by default."""
    positions, elements = bars(3)

    _, new_elements, parent = split_nodes(positions, elements, nodes)

    assert torch.equal(new_elements, elements)
    assert torch.equal(parent, torch.arange(4))


def test_unreferenced_node_is_dropped():
    """Node 4 belongs to no element: it does not appear in the output."""
    positions = torch.arange(5, dtype=torch.float32).unsqueeze(-1)
    _, elements = bars(3)

    new_positions, _, parent = split_nodes(positions, elements, ())

    assert parent.tolist() == [0, 1, 2, 3]
    assert new_positions.reshape(-1).tolist() == pytest.approx(
        [0.0, 1.0, 2.0, 3.0], rel=1e-12
    )


def test_gradient_flows_to_parent_positions():
    """The new positions stay in the autograd graph: each copy sends its
    gradient back to its parent (interior nodes have two copies)."""
    positions, elements = bars(3)
    positions.requires_grad_()

    new_positions, _, _ = split_nodes(positions, elements, "all")
    (grad,) = torch.autograd.grad(new_positions.sum(), positions)

    assert grad.reshape(-1).tolist() == pytest.approx([1.0, 2.0, 2.0, 1.0], rel=1e-12)


def test_nodes_numbered_in_order_of_first_appearance():
    """The output numbering follows the elements, not the input numbering:
    indices given on the input mesh must go through `parent`."""
    positions = torch.tensor([[1.0], [3.0], [0.0], [2.0]])
    elements = torch.tensor([[2, 0], [0, 3], [3, 1]])

    new_positions, new_elements, parent = split_nodes(positions, elements, ())

    assert new_elements.tolist() == [[0, 1], [1, 2], [2, 3]]
    assert parent.tolist() == [2, 0, 3, 1]
    assert new_positions.reshape(-1).tolist() == pytest.approx(
        [0.0, 1.0, 2.0, 3.0], rel=1e-12
    )


@pytest.mark.parametrize(
    ("nodes", "message"),
    [
        ("none", '"all" or a sequence'),
        ([4], "outside"),
        ([-1], "outside"),
        (torch.tensor([False, True, False, False]), "integer indices"),  # a mask
        (np.array([False, True, False, False]), "integer indices"),
        ([1.7], "integer indices"),
        (None, "sequence of integer indices"),
    ],
)
def test_rejects_bad_nodes(nodes, message):
    positions, elements = bars(3)

    with pytest.raises(ValueError, match=message):
        split_nodes(positions, elements, nodes)
