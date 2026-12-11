import numpy as np
import pytest

from jepa_maze_topology.data import generate, load_dataset, save_dataset
from jepa_maze_topology.env import (
    MAPS,
    Dynamics,
    angle_around,
    build_walk_graph,
    maze_from_ascii,
    render,
    sample_free_positions,
    simulate,
)

DYN = Dynamics()


def test_maze_from_ascii_parses_and_rejects():
    maze = maze_from_ascii("###\n#.#\n###\n", "tiny")
    assert maze.walls.shape == (3, 3)
    assert not maze.walls[1, 1] and maze.walls[0, 0]
    assert maze_from_ascii(maze.to_ascii(), "again").walls.tolist() == maze.walls.tolist()
    with pytest.raises(ValueError):
        maze_from_ascii("###\n##\n", "ragged")
    with pytest.raises(ValueError):
        maze_from_ascii("#x#\n", "bad char")


def test_pillar_has_a_hole_and_u_is_open_at_the_bottom():
    pillar, u = MAPS["pillar"], MAPS["u"]
    assert pillar.walls[3:5, 3:5].all() and not pillar.walls[5:7, 3:5].any()
    assert u.walls[3:7, 3:5].all()
    assert (pillar.walls != u.walls).sum() == 4


@pytest.mark.parametrize("name", list(MAPS))
def test_no_wall_crossing(name):
    maze = MAPS[name]
    rng = np.random.default_rng(1)
    # Strong, persistent actions push the mass into walls often.
    traj = simulate(maze, DYN, n_traj=300, steps=200, rng=rng, persistence=0.98)
    pos = traj["positions"]
    assert not maze.collides(pos, DYN.radius).any()
    # The move between two states, the short way around on the torus.
    move = maze.displacement(pos[:, :-1], pos[:, 1:])
    # No tunnelling: the center never passes through a wall cell between two states. (The
    # body may graze a corner on the straight chord, since the real move is axis by axis.)
    for f in np.linspace(0.0, 1.0, 9):
        mid = pos[:, :-1] + f * move
        assert not maze.wall_at(mid[..., 0], mid[..., 1]).any()
    assert np.linalg.norm(move, axis=-1).max() <= DYN.max_speed + 1e-9
    # Positions stay in the grid (wrapped on the torus).
    assert (pos >= 0).all() and (pos < maze.period).all()


def test_pushing_into_the_pillar_stops_at_its_face():
    maze = MAPS["pillar"]
    pos = np.array([[2.0, 4.0]])  # left of the pillar, which starts at x = 3
    vel = np.zeros((1, 2))
    for _ in range(50):
        pos, vel = DYN.step(maze, pos, vel, np.array([[1.0, 0.0]]))
    assert 3.0 - DYN.radius - DYN.max_speed / DYN.substeps <= pos[0, 0] <= 3.0 - DYN.radius
    assert vel[0, 0] == 0.0


@pytest.mark.parametrize("name", list(MAPS))
def test_walking_distance_at_least_euclidean(name):
    maze = MAPS[name]
    graph = build_walk_graph(maze, DYN.radius)
    rng = np.random.default_rng(2)
    pts = sample_free_positions(maze, DYN.radius, 200, rng)
    walk = graph.distances(pts)
    nodes = graph.nodes[graph.nearest(pts)]
    # Straight-line distance, the short way around on the torus.
    euclid_nodes = np.linalg.norm(maze.displacement(nodes[:, None], nodes[None]), axis=-1)
    assert np.isfinite(walk).all()  # the free space is connected
    assert (walk >= euclid_nodes - 1e-5).all()
    # Raw positions sit within half a fine-cell diagonal of their node.
    slack = 2 * np.sqrt(2) / (2 * graph.resolution)
    euclid = np.linalg.norm(maze.displacement(pts[:, None], pts[None]), axis=-1)
    assert (walk >= euclid - slack).all()


def test_u_arms_are_far_apart_on_foot_but_pillar_sides_are_not():
    a, b = np.array([[2.0, 6.0]]), np.array([[6.0, 6.0]])  # bottom of each side
    u = build_walk_graph(MAPS["u"], DYN.radius).distances(a, b)[0, 0]
    pillar = build_walk_graph(MAPS["pillar"], DYN.radius).distances(a, b)[0, 0]
    assert u > 2.0 * 4.0  # around the inner wall: about 9.2 cells
    assert pillar < 1.2 * 4.0  # straight under the pillar


def test_render_draws_walls_and_agent():
    maze = MAPS["pillar"]
    frames = render(maze, np.array([[[1.5, 1.5], [6.5, 6.5]]]), DYN.radius)
    assert frames.shape == (1, 2, 64, 64) and frames.dtype == np.uint8
    assert frames[0, 0, 0, 0] == 100 and frames[0, 0, 32, 32] == 100  # border, pillar
    assert frames[0, 0, 12, 12] == 255 and frames[0, 0, 52, 52] == 0
    assert frames[0, 1, 52, 52] == 255


def test_angle_around_center():
    c = np.array([4.0, 4.0])
    pts = np.array([[5.0, 4.0], [4.0, 5.0], [3.0, 4.0]])
    assert np.allclose(angle_around(pts, c), [0.0, np.pi / 2, np.pi])


def test_generation_is_deterministic_and_roundtrips(tmp_path):
    a = generate(MAPS["u"], seed=3, n_traj=5, steps=20)
    b = generate(MAPS["u"], seed=3, n_traj=5, steps=20)
    c = generate(MAPS["u"], seed=4, n_traj=5, steps=20)
    assert np.array_equal(a.frames, b.frames) and np.array_equal(a.positions, b.positions)
    assert np.array_equal(a.actions, b.actions)
    assert not np.array_equal(a.positions, c.positions)
    assert a.frames.shape == (5, 21, 64, 64) and a.actions.shape == (5, 20, 2)
    save_dataset(a, tmp_path / "u")
    save_dataset(a, tmp_path / "u")  # overwrite in place of an existing dataset
    loaded = load_dataset(tmp_path / "u")
    assert loaded.meta == a.meta and loaded.maze.walls.tolist() == a.maze.walls.tolist()
    assert np.array_equal(loaded.frames, a.frames)
    assert np.array_equal(
        loaded.walk_graph().distances(a.positions[0]),
        a.walk_dist[np.ix_(*(2 * [a.walk_graph().nearest(a.positions[0])]))],
    )
    assert sorted(p.name for p in tmp_path.iterdir()) == ["u"]


def test_two_pillars_and_torus_maps():
    two = MAPS["twopillar"]
    assert two.walls.shape == (8, 12) and not two.periodic
    assert two.walls[3:5, 3:5].all() and two.walls[3:5, 7:9].all()
    assert two.walls[1:7, 1:11].sum() == 8  # the room holds the two pillars and nothing else
    torus = MAPS["torus"]
    assert torus.periodic and torus.walls.shape == (8, 8) and not torus.walls.any()
    assert not torus.wall_at(np.array([-0.5, 8.5]), np.array([9.0, -3.0])).any()
    with pytest.raises(ValueError):
        maze_from_ascii("...\n...\n", "flat", periodic=True)  # not square


def test_walking_around_each_pillar_and_across_the_torus_edge():
    # Points off the half-way marks between fine nodes (multiples of 1/8 of a cell), so the
    # nearest node is unique and the distances do not depend on how ties are broken.
    two = build_walk_graph(MAPS["twopillar"], DYN.radius)
    # Above and below the left pillar, then the right one: around it on either side.
    a, b = np.array([[4.1, 2.1], [8.1, 2.1]]), np.array([[4.1, 5.9], [8.1, 5.9]])
    d = two.distances(a, b)
    # About 4 cells straight through the pillar, about 6 around it.
    assert 5.0 < d[0, 0] < 7.0 and 5.0 < d[1, 1] < 7.0
    torus = build_walk_graph(MAPS["torus"], DYN.radius)
    edge = torus.distances(np.array([[0.4, 4.1]]), np.array([[7.6, 4.1], [4.4, 4.1]]))[0]
    assert abs(edge[0] - 0.75) < 1e-5  # nodes 0.375 and 7.625: across the glued edges
    assert abs(edge[1] - 4.0) < 1e-5  # nodes 0.375 and 4.375: half a period, the farthest
    assert torus.dist.max() <= 4.0 * np.sqrt(2) + 1e-4  # nothing farther than half a period


def test_the_mass_crosses_the_torus_edge():
    torus = MAPS["torus"]
    pos, vel = np.array([[7.5, 4.0]]), np.zeros((1, 2))
    xs = []
    for _ in range(20):
        pos, vel = DYN.step(torus, pos, vel, np.array([[1.0, 0.0]]))
        xs.append(pos[0, 0])
    assert min(xs) < 1.0 and max(xs) > 7.5  # went out on the right, came back on the left
    assert vel[0, 0] > 0 and (np.array(xs) < 8.0).all()


def test_torus_frames_are_continuous_across_the_edge():
    torus = MAPS["torus"]
    frames = render(torus, np.array([[0.001, 4.0], [7.999, 4.0], [4.0, 4.0]]), DYN.radius)
    left, right, middle = frames.astype(int)
    assert left[32, 0] == 255 and left[32, 63] == 255  # half a disk on each side
    # The same frame, 0.016 pixel apart: anti-aliased edges move by a few gray levels.
    assert np.abs(left - right).max() <= 8
    assert middle.sum() == left.sum()  # the whole disk, split or not, same amount of white
    assert middle[0, 0] == 0  # no walls


def test_state_coordinates_follow_the_torus():
    torus = MAPS["torus"]
    a, b = np.array([0.1, 4.0]), np.array([7.9, 4.0])
    chord = np.linalg.norm(torus.state_coordinates(a) - torus.state_coordinates(b))
    assert abs(chord - 0.2) < 1e-3  # short range: the chord is the walking distance
    pillar = MAPS["pillar"]
    assert np.array_equal(pillar.state_coordinates(a), a)


def test_periodic_dataset_roundtrips(tmp_path):
    ds = generate(MAPS["torus"], seed=0, n_traj=4, steps=10)
    assert ds.meta["periodic"] is True
    save_dataset(ds, tmp_path / "torus")
    loaded = load_dataset(tmp_path / "torus")
    assert loaded.maze.periodic and loaded.maze.walls.tolist() == ds.maze.walls.tolist()
    # Datasets written before periodic maps (no "periodic" key) all have walls.
    old = generate(MAPS["pillar"], seed=0, n_traj=3, steps=5)
    del old.meta["periodic"]
    save_dataset(old, tmp_path / "pillar")
    assert not load_dataset(tmp_path / "pillar").maze.periodic
