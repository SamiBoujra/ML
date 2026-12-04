import pytest

from ovdbench.data.cars_meta import parse_car_name


@pytest.mark.parametrize("name,expected", [
    ("Chevrolet Silverado 1500 Hybrid Crew Cab 2012",
     {"make": "Chevrolet", "model": "Silverado 1500 Hybrid", "body": "Crew Cab", "body_coarse": "Pickup", "year": 2012}),
    ("AM General Hummer SUV 2000", {"make": "AM General", "model": "Hummer", "body": "SUV", "country": "USA"}),
    ("Aston Martin V8 Vantage Convertible 2012", {"make": "Aston Martin", "model": "V8 Vantage", "country": "UK"}),
    ("Chevrolet Corvette ZR1 2012", {"model": "Corvette ZR1", "body": "Unspecified"}),
    ("Chevrolet Express Cargo Van 2007", {"model": "Express", "body": "Cargo Van", "body_coarse": "Van / Minivan"}),
    ("Ram C/V Cargo Van Minivan 2012", {"make": "Ram", "model": "C/V Cargo Van", "body": "Minivan"}),
    ("smart fortwo Convertible 2012", {"make": "smart", "country": "Germany"}),
    ("Mercedes-Benz SL-Class Coupe 2009", {"make": "Mercedes-Benz", "model": "SL-Class", "model_family": "SL-Class"}),
])
def test_parse_car_name(name, expected):
    out = parse_car_name(name)
    for k, v in expected.items():
        assert out[k] == v, (k, out)


def test_rejects_name_without_year():
    with pytest.raises(ValueError):
        parse_car_name("Audi TT")
