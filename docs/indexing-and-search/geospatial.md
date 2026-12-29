# Geospatial Data

Fluree stores points, lines and areas as `geo:wktLiteral` values, and answers "near", "contains", "within" and "intersects" over them with the standard GeoSPARQL functions. Geometries are indexed by place as part of the main index, so there's nothing to configure and no separate query syntax.

## Storing Geographic Data

### WKT Literal Format

Geographic data uses the Well-Known Text (WKT) format with the `geo:wktLiteral` datatype:

```json
{
  "@context": {
    "ex": "http://example.org/",
    "geo": "http://www.opengis.net/ont/geosparql#"
  },
  "@graph": [
    {
      "@id": "ex:eiffel-tower",
      "@type": "ex:Landmark",
      "ex:name": "Eiffel Tower",
      "ex:location": {
        "@value": "POINT(2.2945 48.8584)",
        "@type": "geo:wktLiteral"
      }
    }
  ]
}
```

**Important**: WKT uses `POINT(longitude latitude)` order (X, Y), which is the opposite of common lat/lng conventions.

### Coordinate Order

| Format | Order | Example |
|--------|-------|---------|
| WKT | longitude, latitude | `POINT(2.2945 48.8584)` |
| Common conventions | latitude, longitude | `48.8584, 2.2945` |

Fluree handles the conversion internally.

### Valid POINT Syntax

Fluree recognizes these POINT formats:

```
POINT(2.2945 48.8584)           # Standard 2D point
POINT( 2.2945  48.8584 )        # Whitespace is flexible
POINT(-122.4194 37.7749)        # Negative coordinates (San Francisco)
```

The following are **not** supported for native GeoPoint storage (stored as strings instead):

```
POINT EMPTY                      # Empty point
POINT Z(2.2945 48.8584 100)     # 3D point with altitude
POINT M(2.2945 48.8584 1.0)     # Point with measure
POINT ZM(2.2945 48.8584 100 1)  # 3D point with measure
<http://...>POINT(...)          # SRID prefix
point(2.2945 48.8584)           # Lowercase (case-sensitive)
```

### Coordinate Validation

Coordinates must be within valid ranges:

- **Latitude**: -90.0 to 90.0 (degrees)
- **Longitude**: -180.0 to 180.0 (degrees)
- **Finite values only**: NaN and infinity are rejected

Invalid coordinates cause the value to be stored as a plain string rather than a native GeoPoint.

## Querying Geographic Data

### Basic Retrieval

GeoPoints are returned in WKT format in query results:

```json
{
  "@context": {
    "ex": "http://example.org/",
    "geo": "http://www.opengis.net/ont/geosparql#"
  },
  "from": "places:main",
  "where": [
    { "@id": "?place", "@type": "ex:Landmark" },
    { "@id": "?place", "ex:location": "?loc" }
  ],
  "select": ["?place", "?loc"]
}
```

Result:

```json
[
  ["ex:eiffel-tower", "POINT(2.2945 48.8584)"]
]
```

### SPARQL Queries

```sparql
PREFIX ex: <http://example.org/>
PREFIX geo: <http://www.opengis.net/ont/geosparql#>

SELECT ?place ?location
WHERE {
  ?place a ex:Landmark ;
         ex:location ?location .
}
```

### Output Formats

GeoPoints appear differently based on output format:

**JSON-LD (default):**
```json
{
  "@id": "ex:eiffel-tower",
  "ex:location": {
    "@value": "POINT(2.2945 48.8584)",
    "@type": "geo:wktLiteral"
  }
}
```

**SPARQL JSON:**
```json
{
  "type": "literal",
  "value": "POINT(2.2945 48.8584)",
  "datatype": "http://www.opengis.net/ont/geosparql#wktLiteral"
}
```

**Typed JSON:**
```json
{
  "@value": "POINT(2.2945 48.8584)",
  "@type": "geo:wktLiteral"
}
```

## Storage Encoding

### Binary Format

GeoPoints are stored using a compact 60-bit encoding:

- **Upper 30 bits**: Latitude scaled from [-90, 90] to [0, 2^30-1]
- **Lower 30 bits**: Longitude scaled from [-180, 180] to [0, 2^30-1]

This provides:

- **8 bytes total storage** per point (vs ~25+ bytes for WKT string)
- **~0.3mm precision** at the equator

### Index Structure

Every geometry also has rows in the **map order** of the index, one for each square of the map it lies in. See [Spatial Index Design](../design/spatial-index.md).

## Distance Queries

Fluree supports the `geof:distance` function (OGC GeoSPARQL) for calculating haversine distances between geographic points.

### geof:distance Function

Calculate the distance between two points in meters:

**JSON-LD Query (bind + filter):**
```json
{
  "@context": {
    "ex": "http://example.org/",
    "geo": "http://www.opengis.net/ont/geosparql#"
  },
  "from": "places:main",
  "where": [
    { "@id": "?place", "ex:location": "?loc" },
    { "@id": "ex:paris", "ex:location": "?parisLoc" },
    ["bind", "?distance", "(geof:distance ?loc ?parisLoc)"],
    ["filter", "(< ?distance 500000)"]
  ],
  "select": ["?place", "?distance"]
}
```

**SPARQL:**
```sparql
PREFIX ex: <http://example.org/>
PREFIX geo: <http://www.opengis.net/ont/geosparql#>
PREFIX geof: <http://www.opengis.net/def/function/geosparql/>

SELECT ?place ?distance
WHERE {
  ?place ex:location ?loc .
  ex:paris ex:location ?parisLoc .
  BIND(geof:distance(?loc, ?parisLoc) AS ?distance)
  FILTER(?distance < 500000)
}
ORDER BY ?distance
```

**Function aliases:** `geof:distance`, `geo_distance`, `geodistance`

**Arguments:**
- Two points: stored `geo:wktLiteral` values, or WKT written in the query

A value that is no point (a polygon, plain text) has no distance: the row is left out of a filter, and the query goes on.

**Returns:** Distance in meters (Double)

**Calculation:** Uses the haversine formula with Earth's mean radius (6,371 km), accurate to within 0.3% for typical distances.

## Proximity Search

Fluree supports index-accelerated proximity queries that find points within a given distance of a center point.

### Finding What Is Near

Filter by `geof:distance`, directly or through a bind. It works the same in JSON-LD and SPARQL, and reads only the part of the map within the radius.

**JSON-LD Query (find restaurants within 5km, include distance, limit to 10):**
```json
{
  "@context": {
    "ex": "http://example.org/",
    "geo": "http://www.opengis.net/ont/geosparql#"
  },
  "from": "places:main",
  "where": [
    { "@id": "?place", "@type": "ex:Restaurant" },
    { "@id": "?place", "ex:location": "?loc" },
    ["bind", "?distance", "(geof:distance ?loc \"POINT(2.35 48.85)\")"],
    ["filter", "(<= ?distance 5000)"]
  ],
  "select": ["?place", "?distance"],
  "orderBy": ["?distance"],
  "limit": 10
}
```

**SPARQL (same pattern, same acceleration):**
```sparql
PREFIX ex: <http://example.org/>
PREFIX geo: <http://www.opengis.net/ont/geosparql#>
PREFIX geof: <http://www.opengis.net/def/function/geosparql/>

SELECT ?station ?distance
WHERE {
  ?station a ex:GasStation ;
           ex:location ?loc .
  BIND(geof:distance(?loc, "POINT(2.35 48.85)"^^geo:wktLiteral) AS ?distance)
  FILTER(?distance < 10000)
}
ORDER BY ?distance
LIMIT 10
```

### Time Travel Support

Point proximity queries support time travel via the `from` ledger selector.

**JSON-LD with time travel:**
```json
{
  "@context": {
    "ex": "http://example.org/",
    "geo": "http://www.opengis.net/ont/geosparql#"
  },
  "from": "places:main@t:100",
  "where": [
    { "@id": "?place", "ex:location": "?loc" },
    ["bind", "?dist", "(geof:distance ?loc \"POINT(2.35 48.85)\")"],
    ["filter", "(<= ?dist 5000)"]
  ],
  "select": ["?place"]
}
```

**SPARQL with time travel:**
```sparql
PREFIX ex: <http://example.org/>
PREFIX fluree: <https://ns.flur.ee/ledger#>

SELECT ?place ?loc
FROM <places:main@t:100>
WHERE {
  ?place ex:location ?loc .
}
```

Time travel correctly handles:
- Points that existed at time `t` but were later retracted
- Points added after time `t` (excluded from results)
- Overlay novelty merging for recent uncommitted data

### Graph Scoping

Point proximity queries respect graph context. When used inside a GRAPH pattern, the query scans only the specified named graph:

```json
{
  "@context": {
    "ex": "http://example.org/",
    "geo": "http://www.opengis.net/ont/geosparql#"
  },
  "from": "world:main",
  "where": [
    ["graph", "http://example.org/france", [
      { "@id": "?city", "ex:location": "?loc" },
      ["bind", "?dist", "(geof:distance ?loc \"POINT(2.35 48.85)\")"],
      ["filter", "(<= ?dist 50000)"]
    ]]
  ],
  "select": ["?city"]
}
```

This returns only cities from the France graph within 50km of Paris, not cities from other named graphs.

## Containment and Intersection

| Function | True when |
|----------|-----------|
| `geof:sfContains(?a, ?b)` | `?b` lies in `?a`, and not only along its edge |
| `geof:sfWithin(?a, ?b)` | `?a` lies in `?b`: the same, the other way round |
| `geof:sfIntersects(?a, ?b)` | they have any point in common |

These are the OGC Simple Features relations, on coordinates in degrees. Either argument can be a stored value or WKT written in the query.

**Which district is this address in?**
```sparql
PREFIX ex: <http://example.org/>
PREFIX geo: <http://www.opengis.net/ont/geosparql#>
PREFIX geof: <http://www.opengis.net/def/function/geosparql/>

SELECT ?district
WHERE {
  ?district ex:boundary ?boundary .
  FILTER(geof:sfContains(?boundary, "POINT(2.3376 48.8606)"^^geo:wktLiteral))
}
```

**JSON-LD:**
```json
{
  "@context": { "ex": "http://example.org/" },
  "from": "places:main",
  "where": [
    { "@id": "?district", "ex:boundary": "?boundary" },
    ["filter", "(geof:sfContains ?boundary \"POINT(2.3376 48.8606)\")"]
  ],
  "select": ["?district"]
}
```

**Every landmark with its district:**
```sparql
SELECT ?landmark ?district
WHERE {
  ?landmark a ex:Landmark ; ex:location ?location .
  ?district a ex:District ; ex:boundary ?boundary .
  FILTER(geof:sfContains(?boundary, ?location))
}
```

These filters use the index inside `GRAPH`, `OPTIONAL` and `UNION`, with time travel, and over data committed since the last index build. [Spatial Index Design](../design/spatial-index.md#when-a-filter-is-evaluated-as-written) lists the cases that read every geometry of the property instead. The answer is the same.

### MULTIPOLYGON Example

Store regions with multiple disjoint areas (e.g., archipelagos, non-contiguous territories):

```json
{
  "@context": {
    "ex": "http://example.org/",
    "geo": "http://www.opengis.net/ont/geosparql#"
  },
  "@id": "ex:hawaii",
  "@type": "ex:State",
  "ex:name": "Hawaii",
  "ex:territory": {
    "@value": "MULTIPOLYGON(((-160 22, -159 22, -159 21, -160 21, -160 22)), ((-156 20, -155 20, -155 19, -156 19, -156 20)))",
    "@type": "geo:wktLiteral"
  }
}
```

**Find states that contain a coordinate:**
```sparql
SELECT ?state WHERE {
  ?state ex:territory ?territory .
  FILTER(geof:sfContains(?territory, "POINT(-155.5 19.5)"^^geo:wktLiteral))
}
```

### LINESTRING Example

Store routes, roads, or boundaries:

```json
{
  "@context": {
    "ex": "http://example.org/",
    "geo": "http://www.opengis.net/ont/geosparql#"
  },
  "@id": "ex:route-66",
  "@type": "ex:Highway",
  "ex:name": "Route 66",
  "ex:path": {
    "@value": "LINESTRING(-118.2 34.1, -112.0 35.2, -106.6 35.1, -97.5 35.5, -90.2 38.6, -87.6 41.9)",
    "@type": "geo:wktLiteral"
  }
}
```

**Find highways that cross a region:**
```sparql
SELECT ?highway WHERE {
  ?highway ex:path ?path .
  FILTER(geof:sfIntersects(?path, "POLYGON((-100 34, -95 34, -95 37, -100 37, -100 34))"^^geo:wktLiteral))
}
```

## Examples

### Storing Multiple Locations

```json
{
  "@context": {
    "ex": "http://example.org/",
    "geo": "http://www.opengis.net/ont/geosparql#"
  },
  "@graph": [
    {
      "@id": "ex:paris",
      "@type": "ex:City",
      "ex:name": "Paris",
      "ex:center": { "@value": "POINT(2.3522 48.8566)", "@type": "geo:wktLiteral" }
    },
    {
      "@id": "ex:london",
      "@type": "ex:City",
      "ex:name": "London",
      "ex:center": { "@value": "POINT(-0.1278 51.5074)", "@type": "geo:wktLiteral" }
    },
    {
      "@id": "ex:tokyo",
      "@type": "ex:City",
      "ex:name": "Tokyo",
      "ex:center": { "@value": "POINT(139.6917 35.6895)", "@type": "geo:wktLiteral" }
    }
  ]
}
```

### Turtle Format

```turtle
@prefix ex: <http://example.org/> .
@prefix geo: <http://www.opengis.net/ont/geosparql#> .

ex:sensor-1 a ex:WeatherStation ;
    ex:name "Central Park Station" ;
    ex:location "POINT(-73.9654 40.7829)"^^geo:wktLiteral .

ex:sensor-2 a ex:WeatherStation ;
    ex:name "Times Square Station" ;
    ex:location "POINT(-73.9855 40.7580)"^^geo:wktLiteral .
```

### Mixed Geometry Types

Any geometry can be the value of any property:

```json
{
  "@context": {
    "ex": "http://example.org/",
    "geo": "http://www.opengis.net/ont/geosparql#"
  },
  "@graph": [
    {
      "@id": "ex:central-park",
      "@type": "ex:Park",
      "ex:name": "Central Park",
      "ex:entrance": {
        "@value": "POINT(-73.9654 40.7829)",
        "@type": "geo:wktLiteral"
      },
      "ex:boundary": {
        "@value": "POLYGON((-73.9819 40.7681, -73.9580 40.8006, -73.9493 40.7969, -73.9732 40.7644, -73.9819 40.7681))",
        "@type": "geo:wktLiteral"
      }
    }
  ]
}
```

## What Two Geometries Share

| Function | Answers |
|----------|---------|
| `geof:intersection(?a, ?b)` | the part of `?a` that is also in `?b`: two areas, or a line and an area |
| `geof:metricArea(?a)` | how much of the earth it covers, in square meters |
| `geof:metricLength(?a)` | how long its lines are, in meters |

Areas and lengths are measured on the WGS 84 ellipsoid. Two places that only border each other also intersect; compare the size of what they share to tell the two apart.

**Which cities does each street run through, and not only touch?**
```sparql
SELECT ?street ?city
WHERE {
  ?street ex:line ?line .
  ?city ex:boundary ?boundary .
  FILTER(geof:sfIntersects(?boundary, ?line))
  FILTER(geof:metricLength(geof:intersection(?line, ?boundary)) > 0.05 * geof:metricLength(?line))
}
```

## GeoSPARQL Support

| Feature | Status |
|---------|--------|
| `geo:wktLiteral`: points, lines, polygons, multi-geometries, collections | Supported, indexed |
| `geof:distance` between points, in meters | Supported, indexed (haversine, about 0.3% accuracy) |
| `geof:sfContains`, `geof:sfWithin`, `geof:sfIntersects` | Supported, indexed |
| `geof:intersection` of two areas, or of a line and an area | Supported. Of two lines: not supported |
| `geof:metricArea`, `geof:metricLength` | Supported (WGS 84 ellipsoid) |
| Nearest K | `ORDER BY` the distance, with `LIMIT`; give a radius to use the index |
| Distance to a line or polygon | Not supported |
| Coordinate systems | CRS84 (longitude, latitude). A geometry named in another one matches nothing |

## Best Practices

### Use geo:wktLiteral for All Geometry

Always declare the datatype explicitly:

```json
// Correct
{ "@value": "POINT(2.3522 48.8566)", "@type": "geo:wktLiteral" }

// Incorrect - stored as plain string
{ "@value": "POINT(2.3522 48.8566)" }
```

### Coordinate Precision

While Fluree stores ~0.3mm precision, consider your source data accuracy:

```json
// Excessive precision (GPS typically ±3-5m)
"POINT(2.352219834765 48.856614892341)"

// Appropriate precision for most applications
"POINT(2.3522 48.8566)"
```

### Coordinate Validation

Validate coordinates before insertion:

- Latitude: -90 to 90
- Longitude: -180 to 180
- No NaN or infinity values

A geometry with coordinates out of range is stored as written, and matches no geometry filter.

## Troubleshooting

### Query returns no results

**Check the coordinate order.** WKT uses `POINT(longitude latitude)`, not `POINT(latitude longitude)`:
```json
// Correct: Paris (lng=2.35, lat=48.86)
"POINT(2.35 48.86)"

// Wrong: coordinates swapped
"POINT(48.86 2.35)"
```

**Check the datatype.** Geometry values must use `geo:wktLiteral`:
```json
// Correct
{ "@value": "POINT(2.35 48.86)", "@type": "geo:wktLiteral" }

// Wrong - no datatype, stored as plain string
{ "@value": "POINT(2.35 48.86)" }
```

**Check the predicate.** The property in the triple pattern must match the data exactly:
```json
// If data uses ex:location, the triple must use ex:location
{ "@id": "?place", "ex:location": "?loc" }    // Correct
{ "@id": "?place", "ex:geo": "?loc" }         // Wrong - different predicate
```

### Shapes across the antimeridian

Coordinates are planar: a polygon from 179° to -179° is read as the long way round. Split it at ±180° into a MULTIPOLYGON.

## Related Documentation

- [Spatial Index Design](../design/spatial-index.md) - How geometries are indexed
- [Datatypes](../concepts/datatypes.md) - Type system overview
- [Vector Search](vector-search.md) - Similarity search
- [BM25](bm25.md) - Full-text search
