# API testing evidence

GET /health -> `{"status": "ok", "model_loaded": true}`

## Valid: 600 ml cola, product only

Request:
```json
{
  "product": "CO-600"
}
```
Response (HTTP 200):
```json
{
  "predicted_duration_minutes": 93.7,
  "likely_range_minutes": [
    61.2,
    122.6
  ],
  "min_batch_time_minutes": 60.0,
  "predicted_excess_minutes": 33.7,
  "predicted_efficiency_pct": 64.1,
  "inputs_used": [
    "product"
  ],
  "inputs_accepted_but_not_used": [],
  "model_name": "Linear Regression (A_min_batch_time)",
  "model_version": "1.0.0",
  "warnings": [
    "Likely range is an empirical 80% band from cross-validated errors; individual batches can fall outside it."
  ],
  "disclaimer": "Educational proof of concept trained on 38 batches from one 6-day period (29 Aug - 3 Sep 2024). Not validated for production use. Use only as a rough planning estimate; do not use it to judge individual operators."
}
```

## Valid: 2 L cola with all optional fields

Request:
```json
{
  "product": "CO-2L",
  "operator": "Mac",
  "planned_start_time": "22:55",
  "production_date": "2024-09-02"
}
```
Response (HTTP 200):
```json
{
  "predicted_duration_minutes": 153.4,
  "likely_range_minutes": [
    120.9,
    182.3
  ],
  "min_batch_time_minutes": 98.0,
  "predicted_excess_minutes": 55.4,
  "predicted_efficiency_pct": 63.9,
  "inputs_used": [
    "product"
  ],
  "inputs_accepted_but_not_used": [
    "operator",
    "planned_start_time",
    "production_date"
  ],
  "model_name": "Linear Regression (A_min_batch_time)",
  "model_version": "1.0.0",
  "warnings": [
    "Likely range is an empirical 80% band from cross-validated errors; individual batches can fall outside it."
  ],
  "disclaimer": "Educational proof of concept trained on 38 batches from one 6-day period (29 Aug - 3 Sep 2024). Not validated for production use. Use only as a rough planning estimate; do not use it to judge individual operators."
}
```

## Valid: product with one training batch (expect warning)

Request:
```json
{
  "product": "OR-600"
}
```
Response (HTTP 200):
```json
{
  "predicted_duration_minutes": 93.7,
  "likely_range_minutes": [
    61.2,
    122.6
  ],
  "min_batch_time_minutes": 60.0,
  "predicted_excess_minutes": 33.7,
  "predicted_efficiency_pct": 64.1,
  "inputs_used": [
    "product"
  ],
  "inputs_accepted_but_not_used": [],
  "model_name": "Linear Regression (A_min_batch_time)",
  "model_version": "1.0.0",
  "warnings": [
    "Only 1 training batch(es) for OR-600: the estimate is driven by the product's size group, not by this product's own history.",
    "Likely range is an empirical 80% band from cross-validated errors; individual batches can fall outside it."
  ],
  "disclaimer": "Educational proof of concept trained on 38 batches from one 6-day period (29 Aug - 3 Sep 2024). Not validated for production use. Use only as a rough planning estimate; do not use it to judge individual operators."
}
```

## Invalid: missing product

Request:
```json
{}
```
Response (HTTP 422):
```json
{
  "error": "Invalid input - no prediction was made",
  "details": [
    {
      "field": "product",
      "problem": "required by the current model and missing"
    }
  ]
}
```

## Invalid: unknown product

Request:
```json
{
  "product": "XX-9"
}
```
Response (HTTP 422):
```json
{
  "error": "Invalid input - no prediction was made",
  "details": [
    {
      "field": "product",
      "problem": "unknown product 'XX-9'; allowed: OR-600, LE-600, CO-600, DC-600, RB-600, CO-2L"
    }
  ]
}
```

## Invalid: unknown operator

Request:
```json
{
  "product": "CO-600",
  "operator": "Zed"
}
```
Response (HTTP 422):
```json
{
  "error": "Invalid input - no prediction was made",
  "details": [
    {
      "field": "operator",
      "problem": "unknown operator 'Zed'; allowed: Charlie, Dee, Dennis, Mac"
    }
  ]
}
```

## Invalid: impossible time

Request:
```json
{
  "product": "CO-600",
  "planned_start_time": "25:99"
}
```
Response (HTTP 422):
```json
{
  "error": "Invalid input - no prediction was made",
  "details": [
    {
      "field": "planned_start_time",
      "problem": "'25:99' is not a valid 24-hour time; use HH:MM, e.g. '14:30'"
    }
  ]
}
```

## Invalid: wrong date format

Request:
```json
{
  "product": "CO-600",
  "production_date": "31/12/2024"
}
```
Response (HTTP 422):
```json
{
  "error": "Invalid input - no prediction was made",
  "details": [
    {
      "field": "production_date",
      "problem": "'31/12/2024' is not a valid date; use YYYY-MM-DD, e.g. '2024-09-02'"
    }
  ]
}
```

## Invalid: wrong type

Request:
```json
{
  "product": 600
}
```
Response (HTTP 422):
```json
{
  "error": "Invalid input - no prediction was made",
  "details": [
    {
      "field": "product",
      "problem": "Input should be a valid string"
    }
  ]
}
```

## Invalid: leakage field (downtime is only known after the batch)

Request:
```json
{
  "product": "CO-600",
  "downtime_minutes": 40
}
```
Response (HTTP 422):
```json
{
  "error": "Invalid input - no prediction was made",
  "details": [
    {
      "field": "downtime_minutes",
      "problem": "Extra inputs are not permitted"
    }
  ]
}
```
