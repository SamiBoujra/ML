# Stanford Cars: dataset analysis


## Overview

|                  | value     |
|:-----------------|:----------|
| classes          | 195       |
| makes (brands)   | 48        |
| model families   | 158       |
| countries        | 9         |
| train images     | 8103      |
| test images      | 8000      |
| years covered    | 1991-2012 |
| grayscale images | 34        |


## Brands (makes)

| make          |   classes |   images | country     |
|:--------------|----------:|---------:|:------------|
| Chevrolet     |        22 |     1799 | USA         |
| Dodge         |        15 |     1253 | USA         |
| Audi          |        14 |     1169 | Germany     |
| BMW           |        13 |     1055 | Germany     |
| Ford          |        12 |     1035 | USA         |
| Hyundai       |        11 |      871 | South Korea |
| Mercedes-Benz |         6 |      518 | Germany     |
| Chrysler      |         6 |      516 | USA         |
| Acura         |         6 |      482 | Japan       |
| GMC           |         5 |      473 | USA         |
| Bentley       |         6 |      472 | UK          |
| Jeep          |         5 |      438 | USA         |
| Nissan        |         4 |      341 | Japan       |
| Suzuki        |         4 |      333 | Japan       |
| Toyota        |         4 |      332 | Japan       |
| Ferrari       |         4 |      326 | Italy       |
| Honda         |         4 |      321 | Japan       |
| Lamborghini   |         4 |      319 | Italy       |
| Buick         |         4 |      314 | USA         |
| Aston Martin  |         4 |      314 | UK          |
| Volkswagen    |         3 |      263 | Germany     |
| Volvo         |         3 |      260 | Sweden      |
| Cadillac      |         3 |      257 | USA         |
| Rolls-Royce   |         3 |      226 | UK          |
| Spyker        |         2 |      175 | Netherlands |
| Land Rover    |         2 |      170 | UK          |
| HUMMER        |         2 |      165 | USA         |
| Bugatti       |         2 |      152 | France      |
| Infiniti      |         2 |      133 | Japan       |
| FIAT          |         2 |      122 | Italy       |
| Mitsubishi    |         1 |       95 | Japan       |
| Jaguar        |         1 |       93 | UK          |
| Eagle         |         1 |       92 | USA         |
| Daewoo        |         1 |       90 | South Korea |
| AM General    |         1 |       89 | USA         |
| Geo           |         1 |       89 | USA         |
| McLaren       |         1 |       88 | UK          |
| Plymouth      |         1 |       88 | USA         |
| Fisker        |         1 |       87 | USA         |
| Porsche       |         1 |       87 | Germany     |
| Scion         |         1 |       83 | Japan       |
| smart         |         1 |       80 | Germany     |
| Isuzu         |         1 |       80 | Japan       |
| Lincoln       |         1 |       78 | USA         |
| Tesla         |         1 |       77 | USA         |
| MINI          |         1 |       73 | UK          |
| Mazda         |         1 |       72 | Japan       |
| Maybach       |         1 |       58 | Germany     |


## Countries (brand origin)

| country     |   makes |   classes |   images |   share_of_images_% |
|:------------|--------:|----------:|---------:|--------------------:|
| USA         |      16 |        81 |     6850 |                42.5 |
| Germany     |       7 |        39 |     3230 |                20.1 |
| Japan       |      10 |        28 |     2272 |                14.1 |
| UK          |       7 |        18 |     1436 |                 8.9 |
| South Korea |       2 |        12 |      961 |                 6   |
| Italy       |       3 |        10 |      767 |                 4.8 |
| Sweden      |       1 |         3 |      260 |                 1.6 |
| Netherlands |       1 |         2 |      175 |                 1.1 |
| France      |       1 |         2 |      152 |                 0.9 |


## Body types (classes)

| body_coarse   |   classes |
|:--------------|----------:|
| Sedan         |        46 |
| SUV           |        34 |
| Convertible   |        26 |
| Coupe         |        25 |
| Pickup        |        17 |
| Unspecified   |        16 |
| Hatchback     |        13 |
| Van / Minivan |        12 |
| Wagon         |         6 |


## Model years (classes)

|   year |   classes |
|-------:|----------:|
|   1991 |         1 |
|   1993 |         3 |
|   1994 |         3 |
|   1997 |         1 |
|   1998 |         2 |
|   1999 |         1 |
|   2000 |         1 |
|   2001 |         2 |
|   2002 |         1 |
|   2006 |         1 |
|   2007 |        25 |
|   2008 |         7 |
|   2009 |        13 |
|   2010 |        10 |
|   2011 |         8 |
|   2012 |       116 |


## Images per class

|       |   min |   25% |   50% |   75% |   max |
|:------|------:|------:|------:|------:|------:|
| train |    24 |  39.5 |    42 |    44 |    68 |
| test  |    24 |  39   |    42 |    44 |    68 |


## Fewest / most training images

| name                                                |   train |   test |
|:----------------------------------------------------|--------:|-------:|
| Hyundai Accent Sedan 2012                           |      24 |     24 |
| FIAT 500 Abarth 2012                                |      28 |     27 |
| Maybach Landaulet Convertible 2012                  |      29 |     29 |
| Chevrolet Express Cargo Van 2007                    |      30 |     29 |
| Rolls-Royce Phantom Drophead Coupe Convertible 2012 |      31 |     30 |
| GMC Savana Van 2012                                 |      68 |     68 |
| Chrysler 300 SRT-8 2010                             |      49 |     48 |
| Mercedes-Benz 300-Class Convertible 1993            |      48 |     48 |
| Mitsubishi Lancer Sedan 2012                        |      48 |     47 |
| Chevrolet Corvette ZR1 2012                         |      47 |     46 |


31 model families contain several classes (68 of 195 classes): these are the hardest to tell apart.


## Confusable sibling classes (same make + model family)

|                            |   n_classes | classes                                                                                                                                                                                                                                   |
|:---------------------------|------------:|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| ('Chevrolet', 'Silverado') |           5 | Chevrolet Silverado 1500 Hybrid Crew Cab 2012 | Chevrolet Silverado 2500HD Regular Cab 2012 | Chevrolet Silverado 1500 Classic Extended Cab 2007 | Chevrolet Silverado 1500 Extended Cab 2012 | Chevrolet Silverado 1500 Regular Cab 2012 |
| ('Bentley', 'Continental') |           4 | Bentley Continental Supersports Conv. Convertible 2012 | Bentley Continental GT Coupe 2012 | Bentley Continental GT Coupe 2007 | Bentley Continental Flying Spur Sedan 2007                                                               |
| ('Chevrolet', 'Corvette')  |           3 | Chevrolet Corvette Convertible 2012 | Chevrolet Corvette ZR1 2012 | Chevrolet Corvette Ron Fellows Edition Z06 2007                                                                                                                       |
| ('Audi', '100')            |           2 | Audi 100 Sedan 1994 | Audi 100 Wagon 1994                                                                                                                                                                                                 |
| ('Acura', 'TL')            |           2 | Acura TL Sedan 2012 | Acura TL Type-S 2008                                                                                                                                                                                                |
| ('Aston Martin', 'V8')     |           2 | Aston Martin V8 Vantage Convertible 2012 | Aston Martin V8 Vantage Coupe 2012                                                                                                                                                             |
| ('Aston Martin', 'Virage') |           2 | Aston Martin Virage Convertible 2012 | Aston Martin Virage Coupe 2012                                                                                                                                                                     |
| ('Audi', 'TT')             |           2 | Audi TT Hatchback 2011 | Audi TT RS Coupe 2012                                                                                                                                                                                            |
| ('Audi', 'S5')             |           2 | Audi S5 Convertible 2012 | Audi S5 Coupe 2012                                                                                                                                                                                             |
| ('Audi', 'S4')             |           2 | Audi S4 Sedan 2012 | Audi S4 Sedan 2007                                                                                                                                                                                                   |
| ('BMW', '1')               |           2 | BMW 1 Series Convertible 2012 | BMW 1 Series Coupe 2012                                                                                                                                                                                   |
| ('Bugatti', 'Veyron')      |           2 | Bugatti Veyron 16.4 Convertible 2009 | Bugatti Veyron 16.4 Coupe 2009                                                                                                                                                                     |
| ('BMW', '3')               |           2 | BMW 3 Series Sedan 2012 | BMW 3 Series Wagon 2012                                                                                                                                                                                         |
| ('Chevrolet', 'Express')   |           2 | Chevrolet Express Cargo Van 2007 | Chevrolet Express Van 2007                                                                                                                                                                             |
| ('Chevrolet', 'Malibu')    |           2 | Chevrolet Malibu Hybrid Sedan 2010 | Chevrolet Malibu Sedan 2007                                                                                                                                                                          |
| ('Dodge', 'Caliber')       |           2 | Dodge Caliber Wagon 2012 | Dodge Caliber Wagon 2007                                                                                                                                                                                       |
| ('Dodge', 'Charger')       |           2 | Dodge Charger Sedan 2012 | Dodge Charger SRT-8 2009                                                                                                                                                                                       |
| ('Dodge', 'Dakota')        |           2 | Dodge Dakota Crew Cab 2010 | Dodge Dakota Club Cab 2007                                                                                                                                                                                   |
| ('Dodge', 'Durango')       |           2 | Dodge Durango SUV 2012 | Dodge Durango SUV 2007                                                                                                                                                                                           |
| ('Dodge', 'Ram')           |           2 | Dodge Ram Pickup 3500 Crew Cab 2010 | Dodge Ram Pickup 3500 Quad Cab 2009                                                                                                                                                                 |
| ('FIAT', '500')            |           2 | FIAT 500 Abarth 2012 | FIAT 500 Convertible 2012                                                                                                                                                                                          |
| ('Ferrari', '458')         |           2 | Ferrari 458 Italia Convertible 2012 | Ferrari 458 Italia Coupe 2012                                                                                                                                                                       |
| ('Ford', 'F-150')          |           2 | Ford F-150 Regular Cab 2012 | Ford F-150 Regular Cab 2007                                                                                                                                                                                 |
| ('Honda', 'Accord')        |           2 | Honda Accord Coupe 2012 | Honda Accord Sedan 2012                                                                                                                                                                                         |
| ('Honda', 'Odyssey')       |           2 | Honda Odyssey Minivan 2012 | Honda Odyssey Minivan 2007                                                                                                                                                                                   |
| ('Hyundai', 'Elantra')     |           2 | Hyundai Elantra Sedan 2007 | Hyundai Elantra Touring Hatchback 2012                                                                                                                                                                       |
| ('Hyundai', 'Sonata')      |           2 | Hyundai Sonata Hybrid Sedan 2012 | Hyundai Sonata Sedan 2012                                                                                                                                                                              |
| ('Rolls-Royce', 'Phantom') |           2 | Rolls-Royce Phantom Drophead Coupe Convertible 2012 | Rolls-Royce Phantom Sedan 2012                                                                                                                                                      |
| ('Spyker', 'C8')           |           2 | Spyker C8 Convertible 2009 | Spyker C8 Coupe 2009                                                                                                                                                                                         |
| ('Suzuki', 'SX4')          |           2 | Suzuki SX4 Hatchback 2012 | Suzuki SX4 Sedan 2012                                                                                                                                                                                         |
| ('Volkswagen', 'Golf')     |           2 | Volkswagen Golf Hatchback 2012 | Volkswagen Golf Hatchback 1991                                                                                                                                                                           |


## Image size and box geometry

|               |   count |    mean |     std |    min |      5% |     50% |      95% |      max |
|:--------------|--------:|--------:|--------:|-------:|--------:|--------:|---------:|---------:|
| width         |   16103 | 701.821 | 453.268 | 78     | 259     | 640     | 1600     | 7800     |
| height        |   16103 | 484.209 | 318.388 | 41     | 182     | 426     | 1074.9   | 5400     |
| box_area_frac |   16103 |   0.546 |   0.169 |  0.031 |   0.271 |   0.543 |    0.833 |    0.996 |
| box_aspect    |   16103 |   1.947 |   0.485 |  0.559 |   1.284 |   1.864 |    2.865 |    4.151 |
