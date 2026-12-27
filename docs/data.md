# Where the data comes from

| Source | What for |
| --- | --- |
| [FastF1](https://docs.fastf1.dev/) | Laps, tyres and gaps, from Formula 1's timing archive |
| [OpenF1](https://openf1.org/) | The same feed from 2023 on, when FastF1 has nothing, and the cars' positions on track |
| [Jolpica](https://github.com/jolpica/jolpica-f1) | Results, qualifying times and the calendar |
| [MultiViewer](https://multiviewer.app/) | Corner numbers and older track maps |

## Laps

Formula 1 put part of its archive behind an F1TV login on 15 October 2026. When FastF1 has no data for a race,
`src/data/openf1.py` gets it from OpenF1: free and without a key. It repairs the holes in that feed (lost laps, tyre
changes logged on the wrong lap, red flags logged as text) and returns the same columns.

Races already in `data/parquet/` are never downloaded again. That folder is not in git, but `training/` is: one small
file per race with the inputs of the model, so it can be trained anywhere without downloading five seasons first.

## Overtakes

OpenF1 logs when a place changed hands, not where, and mixes real passes with places won in the pits.
`src/data/overtakes.py` draws the lap from the cars' positions, follows both cars along it and finds the point where
one goes by the other. It leaves out lap 1, safety cars and red flags, pit stops, cars that were barely moving, and two
cars that swapped back within 8 seconds.

Positions arrive about four times a second, so a pass is right to the corner, not to the metre, and totals can differ
from published counts, which use other rules. When the feed has good positions for under 90% of the laps (Monaco and
Hungary 2026), the race gets its track from qualifying and no list of passes.

## Time lost by a stop

`src/data/pit_times.py` measures it at every circuit from the laps around each stop, and gives recent years more weight.
On average it is within a second of the figures Formula 1 publishes. It decides where a car would rejoin, which is
exactly right for 82% of 3,367 real stops. The pit model does not use it: in tests it did not help.
