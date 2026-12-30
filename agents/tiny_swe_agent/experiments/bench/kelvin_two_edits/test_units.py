import pytest

from units import c_to_f, c_to_k, k_to_c


def test_c_to_k():
    assert c_to_k(0) == pytest.approx(273.15)


def test_k_to_c():
    assert k_to_c(273.15) == pytest.approx(0)


def test_roundtrip():
    assert k_to_c(c_to_k(25)) == pytest.approx(25)


def test_f():
    assert c_to_f(100) == 212
