# Data provenance and handling

## Intended source

Binance Spot historical OHLCV (klines), hourly interval (`1h`), for:

- BTCUSDT
- ETHUSDT
- BNBUSDT
- SOLUSDT

Target coverage: 2024-01-01 00:00:00 UTC through 2025-12-31 23:00:00 UTC.

Binance public historical data is available from the Binance public data portal:
https://data.binance.vision/

The public Spot klines endpoint is also documented at:
https://developers.binance.com/docs/binance-spot-api-docs/rest-api/market-data-endpoints

## Expected CSV format

One CSV per symbol, with at least these columns:

`open_time, open, high, low, close, volume`

`open_time` should be parseable as UTC timestamps. The loader also accepts Binance's common raw kline CSV format without a header, in which case it assigns the standard kline column names.

## Data integrity

The full target interval contains 17,544 hourly timestamps per asset if every hour is present (2024 is a leap year). This is an expected calendar count, **not a claim that downloaded files have already passed validation**. The notebook checks the actual row count, duplicate timestamps, missing hours and null values.

Keep raw data out of Git unless the instructor explicitly requests it. Record:
- download date and source;
- symbol and interval;
- start/end timestamps;
- row count and missing-hour count;
- checksum (for example SHA-256);
- any cleaning or exclusion rule.

Do not interpolate missing market prices without a documented justification. Never fill a missing hour with a future observation.
