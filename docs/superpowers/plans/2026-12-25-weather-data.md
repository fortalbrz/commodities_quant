# Weather and ENSO (D4): plan

Executed inline. **Spec:** [roadmap 1.2.0, D4](../specs/2026-12-25-roadmap-1-2-0-design.md)

**Goal:** download temperature, rain and the Oceanic Nino Index, keep them point in time, and show degree days, rain and
their anomaly per producing or consuming region.

## Decisions

- Points and groups are data: `weather.toml` in the package, replaced or extended by `[weather.<group>]` in `config.toml`.
- A stored series is named by its place, `<lat>,<lon>:<tmax|tmin|rain>`, not by the point's name: moving a point in the
  configuration starts a new series instead of mixing two places.
- NASA POWER is a reanalysis. Recent days are replaced by a better version some months later, so each download reads the
  last 120 days again. Older history is today's version of the past (`reconstructed`).
- A day is usable 3 days later; the ONI of a season on the 10th of the month after it.
- One request per point. A point that fails is reported and the others are stored: exit code 1, nothing lost.
- Degree days are computed per point and then averaged. A day counts only when every point of the group has it.
- The anomaly is a trailing sum minus the mean of the same sum on the same calendar day of the `years` years before. All of
  them are needed.
- `weather enso` prints the index and the confirmed regime.

## Review focus

- The fill value (-999) must never enter a mean.
- 29 February; a missing year; a group with one failed point.
- A point moved in the configuration; a malformed `[weather]` table.
- The anomaly must not change when later days change.

## Tasks

- [x] 1. `weather.py`: groups, `degree_day_frame`, `anomaly`.
- [x] 2. `fetch_weather` and `fetch_oni` in `public_data.py`.
- [x] 3. Sources `weather` and `enso` in `fetch_public`; `weather_run`, `enso_frame`; command `weather`.
- [x] 4. Seed extract, notebook 17 sections, documents.
