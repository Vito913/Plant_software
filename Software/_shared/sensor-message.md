# Sensor message - what the board sends, and the simulator too

JSON on MQTT topic `sensors`. **The real board sends the keys up to `light_status`, and nothing after them.** The
rest is optional: the simulator may send it, and everything must work without it.

| Key | Meaning |
|---|---|
| `plant_id` | number of the plant |
| `temperature`, `humidity`, `soil_moisture` | C, %, %; `null` when not measured |
| `light_lux`, `color_temperature` | lux, kelvin |
| `light_rgb` | `{"red", "green", "blue", "clear"}`, raw counts |
| `dominant_color`, `light_status` | text, not used by the inner life |
| `time` | seconds since 1970, UTC; `null` until the board knows the time |
| `uptime_ms` | milliseconds since the board started |
| `seq` | message number, starts at 1 after each restart |
| `boot` | restart number, kept in flash |
| `shocks` | taps or shakes since the previous message |
| `status` | per sensor key `ok`, `failed`, `out_of_range` or `missing`; a key left out means `ok` when it has a value, else `missing` |

- `boot` and `seq` together identify a message, so one that is sent twice counts once.
- Without `time`, the time of arrival counts, for good: a later message that has a time does not correct earlier
  ones, and `uptime_ms` is not used. So a message that waited on the board needs its own `time`.
- The real board reports a tap at once on topic `shock`, payload `shock`. The receiver counts it in the next reading.
- The real board does not keep unsent messages: while it is offline, readings are lost.
