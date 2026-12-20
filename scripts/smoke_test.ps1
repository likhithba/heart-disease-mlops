<#
  Exercise a running API (Docker or Kubernetes) and print real responses.
  .\scripts\smoke_test.ps1                      # http://localhost:8000 (Docker)
  .\scripts\smoke_test.ps1 -BaseUrl http://localhost:30080   # Kubernetes NodePort
#>
param([string]$BaseUrl = "http://localhost:8000")
$ErrorActionPreference = "Stop"
$body = '{"age":63,"sex":1,"cp":1,"trestbps":145,"chol":233,"fbs":1,"restecg":2,"thalach":150,"exang":0,"oldpeak":2.3,"slope":3,"ca":0,"thal":6}'

Write-Host "`n== GET $BaseUrl/health" -ForegroundColor Cyan
Invoke-RestMethod "$BaseUrl/health" | ConvertTo-Json

Write-Host "`n== POST $BaseUrl/predict (valid)" -ForegroundColor Cyan
Invoke-RestMethod -Method Post -Uri "$BaseUrl/predict" -ContentType "application/json" -Body $body | ConvertTo-Json

Write-Host "`n== POST $BaseUrl/predict (invalid: age=-5, cp=9)" -ForegroundColor Cyan
try {
  Invoke-RestMethod -Method Post -Uri "$BaseUrl/predict" -ContentType "application/json" `
    -Body '{"age":-5,"sex":1,"cp":9}'
} catch {
  Write-Host ("HTTP " + $_.Exception.Response.StatusCode.value__ + " (expected 422)")
  $_.ErrorDetails.Message
}

Write-Host "`n== GET $BaseUrl/metrics (excerpt)" -ForegroundColor Cyan
(Invoke-WebRequest "$BaseUrl/metrics" -UseBasicParsing).Content -split "`n" |
  Select-String -Pattern "^(api_requests_total|model_predictions_total)"
