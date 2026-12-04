"""Parse Stanford Cars class names into structured metadata.

A class name looks like  "<Make> <Model ...> [<Body type>] <Year>", e.g.
    "Chevrolet Silverado 1500 Hybrid Crew Cab 2012"
    -> make=Chevrolet, model="Silverado 1500 Hybrid", body="Crew Cab", year=2012

Caveats (documented, not hidden):
  * Some names carry no body type ("Chevrolet Corvette ZR1 2012") -> body="Unspecified".
  * `country` is the brand's country of origin (heritage), NOT the owner group's
    country nor the assembly plant: Bentley -> UK although owned by VW (Germany);
    Geo -> USA although the cars were built by Suzuki/Toyota/Isuzu.
"""

from __future__ import annotations

import re

MULTIWORD_MAKES = ["AM General", "Aston Martin", "Land Rover"]

# Longest suffixes first so "Crew Cab" wins over "Cab", "Cargo Van" over "Van".
BODY_SUFFIXES = [
    "Extended Cab", "Regular Cab", "Crew Cab", "Quad Cab", "Club Cab", "Cargo Van",
    "Passenger Van", "Convertible", "Hatchback", "Minivan", "Sedan", "Coupe", "Wagon",
    "SUV", "Van", "Cab",
]

BODY_COARSE = {
    "Sedan": "Sedan", "Coupe": "Coupe", "Convertible": "Convertible", "Hatchback": "Hatchback",
    "Wagon": "Wagon", "SUV": "SUV", "Minivan": "Van / Minivan", "Van": "Van / Minivan",
    "Cargo Van": "Van / Minivan", "Passenger Van": "Van / Minivan",
    "Cab": "Pickup", "Crew Cab": "Pickup", "Extended Cab": "Pickup", "Regular Cab": "Pickup",
    "Quad Cab": "Pickup", "Club Cab": "Pickup", "Unspecified": "Unspecified",
}

MAKE_COUNTRY = {
    "AM General": "USA", "Acura": "Japan", "Aston Martin": "UK", "Audi": "Germany",
    "BMW": "Germany", "Bentley": "UK", "Bugatti": "France", "Buick": "USA",
    "Cadillac": "USA", "Chevrolet": "USA", "Chrysler": "USA", "Daewoo": "South Korea",
    "Dodge": "USA", "Eagle": "USA", "FIAT": "Italy", "Ferrari": "Italy", "Fisker": "USA",
    "Ford": "USA", "GMC": "USA", "Geo": "USA", "HUMMER": "USA", "Honda": "Japan",
    "Hyundai": "South Korea", "Infiniti": "Japan", "Isuzu": "Japan", "Jaguar": "UK",
    "Jeep": "USA", "Lamborghini": "Italy", "Land Rover": "UK", "Lincoln": "USA",
    "MINI": "UK", "Maybach": "Germany", "Mazda": "Japan", "McLaren": "UK",
    "Mercedes-Benz": "Germany", "Mitsubishi": "Japan", "Nissan": "Japan",
    "Plymouth": "USA", "Porsche": "Germany", "Ram": "USA", "Rolls-Royce": "UK",
    "Scion": "Japan", "Spyker": "Netherlands", "Suzuki": "Japan", "Tesla": "USA",
    "Toyota": "Japan", "Volkswagen": "Germany", "Volvo": "Sweden", "smart": "Germany",
}

COUNTRY_REGION = {
    "USA": "North America", "Japan": "Asia", "South Korea": "Asia", "Germany": "Europe",
    "UK": "Europe", "Italy": "Europe", "France": "Europe", "Sweden": "Europe",
    "Netherlands": "Europe",
}


def parse_car_name(name: str) -> dict:
    tokens = name.split()
    if not tokens or not re.fullmatch(r"(19|20)\d\d", tokens[-1]):
        raise ValueError(f"No trailing year in {name!r}")
    year = int(tokens[-1])
    rest = " ".join(tokens[:-1])

    make = next((m for m in MULTIWORD_MAKES if rest.startswith(m + " ")), tokens[0])
    rest = rest[len(make):].strip()

    body = "Unspecified"
    for suffix in BODY_SUFFIXES:
        if rest == suffix or rest.endswith(" " + suffix):
            body = suffix
            rest = rest[: -len(suffix)].strip()
            break

    model = rest
    if make not in MAKE_COUNTRY:
        raise KeyError(f"Unknown make {make!r} in {name!r}: add it to MAKE_COUNTRY")
    country = MAKE_COUNTRY[make]
    return {
        "make": make,
        "model": model,
        "model_family": model.split()[0] if model else "",
        "body": body,
        "body_coarse": BODY_COARSE[body],
        "year": year,
        "country": country,
        "region": COUNTRY_REGION[country],
    }
