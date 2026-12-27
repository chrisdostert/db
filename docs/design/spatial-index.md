# Spatial Index Design

Geometries are indexed by place in the **map order**: one more sort order of the main binary index, beside SPOT, PSOT, POST and OPST. It isn't a separate store. It's written by the same builds, holds the same history, and is cached, merged and garbage-collected with the rest.

## Map cells

The map is the grid stored points already sit on (`GeoPointBits`): 30 bits of longitude by 30 bits of latitude, linear in degrees. A **cell** is a square of it whose side is a power of two. Its id interleaves the bits of its corner, so all the cells inside a cell have ids in one range, and any two cells are either nested or disjoint.

The cells are planar in degrees, as the Simple Features relations are. Whether a cell lies inside a shape is therefore decided exactly.

`fluree-db-spatial/src/cells.rs` has the cells, the covering of a shape, and the cells near a point. A shape's covering is a function of the shape alone.

## Rows

The order is laid out as POST: `(predicate, type, cell, o_i, subject)`. Its rows are derived from the facts (`fluree-db-binary-index/src/format/shape_cells.rs`):

| Fact | Rows |
|------|------|
| A point | One, of type `GEO_POINT`. The cell is the point. |
| Any other `geo:wktLiteral` | One per cell of its covering (8 to 128, by its number of corners), of type `MAP_CELL`. `o_i` has the string id of its text, and whether the shape contains all of the cell. |
| Text that is no geometry | None |

A retraction derives the rows its assertion wrote, so time travel, supersession and garbage collection need no rule of their own. The order exists per graph; small named graphs share the pooled tree (`CellG`), as in the other orders.

## Queries

There is no search syntax. The planner's `map_rewrite` pass finds a triple with a GeoSPARQL filter over its object, and makes one `MapSearch` of the two. The rows are the same either way.

`MapSearch` (`fluree-db-query/src/map_search.rs`) takes the cells of the place the geometry is compared with. Two geometries with a point in common have cells where one lies in the other, so it reads:

1. the rows of the place's cells and of all cells inside them, as key ranges
2. the rows of the larger cells around them, by id

What contains a place contains each of its points. To find that, one point is looked up: at most 31 ids.

A row of a cell all inside its shape often settles the test. Any other shape is read and tested exactly. Several rows of a subquery or join are searched for together, and each shape is read once for all of them.

When the subject is already bound, its geometry is read and tested directly instead.

Facts not yet indexed are laid over the index as rows derived in the same way. The cells of a shape in novelty are kept by the hash of its text, so that a commit doesn't compute them again.

View policies are applied to each fact found.

## When a filter is evaluated as written

- The ledger has no binary index yet, the query's `t` is before the index's base, or the index is of the format before 5.0, until its next build.
- The scope reads several graphs as one.
- The property is a variable, or another triple joins on the geometry.
- The test is under `||` or `!`, or is a distance *greater* than something.
