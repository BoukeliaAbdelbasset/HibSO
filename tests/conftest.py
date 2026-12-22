import numpy as np
import pytest
from shapely.geometry import Point, Polygon

from hibso.geometry.polygon import Domain
from hibso.geometry.triangulation import triangulate_domain


def make_domain():
    shell = Polygon([(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)])  # non-convex (L shape)
    h1 = Point(0.5, 0.5).buffer(0.2, 16).exterior
    h2 = Point(1.5, 0.4).buffer(0.15, 16).exterior
    return Domain([Polygon(shell.exterior, [h1, h2])])


@pytest.fixture(scope="session")
def domain():
    return make_domain()


@pytest.fixture(scope="session")
def mesh(domain):
    return triangulate_domain(domain, max_area=0.02)
